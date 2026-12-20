package fusedops

import (
	"fmt"
	"sync"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

// NewBackend returns a "go" backend (*compute/internal/gobackend.Backend) for test.
// It returns an error if the backend is not a "go" backend.
func NewBackend() (*gobackend.Backend, error) {
	return gobackend.NewBackend()
}

func TestQKVProjectionConstantCaching(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	const inFeatures = 16
	const qDim = 16
	const kvDim = 8
	const totalOut = qDim + 2*kvDim

	wData := make([]float32, inFeatures*totalOut)
	for i := range wData {
		wData[i] = float32((i%7)-3) * 0.25
	}
	biasQData := make([]float32, qDim)
	biasKData := make([]float32, kvDim)
	biasVData := make([]float32, kvDim)
	for i := range biasQData {
		biasQData[i] = float32(i) * 0.1
	}
	for i := range biasKData {
		biasKData[i] = float32(i) * -0.1
		biasVData[i] = float32(i) * 0.05
	}

	buildAndRun := func(sharedW compute.Value, batch int) (compute.Value, []float32, []float32, []float32) {
		builder := b.Builder("qkv_const")
		fn := builder.Main()
		xShape := shapes.Make(dtypes.Float32, batch, inFeatures)
		xParam, err := fn.Parameter("x", xShape, nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		var wConst compute.Value
		if sharedW == nil {
			wConst, err = fn.Constant(wData, inFeatures, totalOut)
			if err != nil {
				t.Fatalf("Constant w: %+v", err)
			}
		} else {
			wConst = sharedW
		}
		bQ, _ := fn.Constant(biasQData, qDim)
		bK, _ := fn.Constant(biasKData, kvDim)
		bV, _ := fn.Constant(biasVData, kvDim)
		qOut, kOut, vOut, err := fn.FusedAttentionQKVProjection(xParam, wConst, bQ, bK, bV, qDim, kvDim)
		if err != nil {
			t.Fatalf("FusedAttentionQKVProjection: %+v", err)
		}
		if err := fn.Return([]compute.Value{qOut, kOut, vOut}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		t.Cleanup(exec.Finalize)

		xData := make([]float32, batch*inFeatures)
		for i := range xData {
			xData[i] = float32((i%5)+1) * 0.5
		}
		xBuf, err := b.BufferFromFlatData(0, xData, xShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}

		// Execute twice: first populates cache and evicts raw wQKV buffer, second uses cached form.
		for run := range 2 {
			outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatalf("Execute run %d: %+v", run, err)
			}
			if run == 0 {
				continue
			}
			gotQ := make([]float32, batch*qDim)
			gotK := make([]float32, batch*kvDim)
			gotV := make([]float32, batch*kvDim)
			_ = outs[0].ToFlatData(gotQ)
			_ = outs[1].ToFlatData(gotK)
			_ = outs[2].ToFlatData(gotV)
			return wConst, gotQ, gotK, gotV
		}
		return wConst, nil, nil, nil
	}

	wConst, gotQ1, gotK1, gotV1 := buildAndRun(nil, 4)
	wNode := wConst.(*gobackend.Node)
	cd := wNode.Data.(*gobackend.ConstantData)
	if cd.CachedForm() == nil {
		t.Fatalf("expected wQKV ConstantData.CachedForm() to be populated after execution")
	}
	if cd.Buffer() != nil {
		t.Fatalf("expected wQKV ConstantData raw buffer to be released after caching")
	}

	// Second compilation with different batch size reusing the already-packed SharedConstant.
	_, gotQ2, gotK2, gotV2 := buildAndRun(wConst, 8)
	if ok, diff := testutil.IsInDelta(gotQ1, gotQ2[:4*qDim], 1e-5); !ok {
		t.Errorf("Q mismatch on shared constant recompilation:\n%s", diff)
	}
	if ok, diff := testutil.IsInDelta(gotK1, gotK2[:4*kvDim], 1e-5); !ok {
		t.Errorf("K mismatch on shared constant recompilation:\n%s", diff)
	}
	if ok, diff := testutil.IsInDelta(gotV1, gotV2[:4*kvDim], 1e-5); !ok {
		t.Errorf("V mismatch on shared constant recompilation:\n%s", diff)
	}
}

// TestConcurrentLayerNormFallbackAndConstantCaching verifies that concurrent
// first-time executions of a non-trailing FusedLayerNorm (falling back from SIMD
// to generic) and a Constant -> Transpose -> DotGeneral subgraph (releasing the
// raw constant buffer on first cache population) run race-free and consistently.
func TestConcurrentLayerNormFallbackAndConstantCaching(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	const (
		batch = 2
		seq   = 4
		feat  = 8
		numWorkers = 8
	)

	xShape := shapes.Make(dtypes.Float32, batch, seq, feat)
	xData := make([]float32, xShape.Size())
	for i := range xData {
		xData[i] = float32((i%11)-5) * 0.25
	}
	wData := make([]float32, feat*feat)
	for i := range wData {
		wData[i] = float32((i%7)-3) * 0.125
	}

	for iter := range 10 {
		builder := b.Builder("concurrent_ln_const")
		fn := builder.Main()

		x, err := fn.Parameter("x", xShape, nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		// Axis 0 (non-trailing, non-middle-contiguous when batch*seq*feat has d=seq*feat>1)
		// triggers FusedLayerNorm SIMD fallback to generic.
		ln, err := fn.FusedLayerNorm(x, nil, nil, compute.FusedLayerNormConfig{Axes: []int{0}, Epsilon: 1e-5})
		if err != nil {
			t.Fatalf("FusedLayerNorm: %+v", err)
		}
		wConst, err := fn.Constant(wData, feat, feat)
		if err != nil {
			t.Fatalf("Constant: %+v", err)
		}
		wT, err := fn.Transpose(wConst, 1, 0)
		if err != nil {
			t.Fatalf("Transpose: %+v", err)
		}
		out, err := fn.DotGeneral(ln, []int{2}, nil, wT, []int{0}, nil, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral: %+v", err)
		}
		if err := fn.Return([]compute.Value{out}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}

		// Compute reference result on a fresh single run of an equivalent graph.
		var startWG, doneWG sync.WaitGroup
		startWG.Add(1)
		results := make([][]float32, numWorkers)
		errs := make(chan error, numWorkers)

		for w := range numWorkers {
			doneWG.Add(1)
			go func(workerIdx int) {
				defer doneWG.Done()
				xBuf, bufErr := b.BufferFromFlatData(0, xData, xShape)
				if bufErr != nil {
					errs <- bufErr
					return
				}
				defer func() { _ = xBuf.Finalize() }()

				startWG.Wait()
				outs, execErr := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if execErr != nil {
					errs <- execErr
					return
				}
				got := make([]float32, xShape.Size())
				if copyErr := outs[0].ToFlatData(got); copyErr != nil {
					errs <- copyErr
					return
				}
				_ = outs[0].Finalize()
				results[workerIdx] = got
			}(w)
		}

		startWG.Done()
		doneWG.Wait()
		close(errs)
		for execErr := range errs {
			exec.Finalize()
			t.Fatalf("iter %d concurrent Execute failed: %+v", iter, execErr)
		}
		exec.Finalize()

		for w := 1; w < numWorkers; w++ {
			if ok, diff := testutil.IsInDelta(results[0], results[w], 1e-5); !ok {
				t.Fatalf("iter %d worker %d output mismatch:\n%s", iter, w, diff)
			}
		}
	}
}

func TestQKVProjectionParameterWeights(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	type testCase struct {
		name      string
		m, k      int
		qDim      int
		kvDim     int
		withBias  bool
		dtype     dtypes.DType
		tolerance float64
	}
	cases := []testCase{
		// M < K fast path (combined x @ wQKV + output split/bias).
		{name: "f32_m1_bias", m: 1, k: 64, qDim: 64, kvDim: 32, withBias: true, dtype: dtypes.Float32, tolerance: 1e-4},
		{name: "f32_m2_nobias", m: 2, k: 64, qDim: 64, kvDim: 64, withBias: false, dtype: dtypes.Float32, tolerance: 1e-4},
		{name: "f32_m8_bias", m: 8, k: 64, qDim: 96, kvDim: 48, withBias: true, dtype: dtypes.Float32, tolerance: 1e-4},
		{name: "f64_m2_bias", m: 2, k: 32, qDim: 32, kvDim: 16, withBias: true, dtype: dtypes.Float64, tolerance: 1e-10},
		{name: "f16_m1_bias", m: 1, k: 64, qDim: 64, kvDim: 32, withBias: true, dtype: dtypes.Float16, tolerance: 5e-2},
		{name: "f16_m4_bias", m: 4, k: 64, qDim: 48, kvDim: 24, withBias: true, dtype: dtypes.Float16, tolerance: 5e-2},
		{name: "bf16_m1_bias", m: 1, k: 64, qDim: 64, kvDim: 32, withBias: true, dtype: dtypes.BFloat16, tolerance: 2e-1},
		{name: "bf16_m4_nobias", m: 4, k: 64, qDim: 64, kvDim: 32, withBias: false, dtype: dtypes.BFloat16, tolerance: 2e-1},
		// M >= K fallback path (weight split + Multi-RHS).
		{name: "f32_m32_ge_k16_bias", m: 32, k: 16, qDim: 32, kvDim: 16, withBias: true, dtype: dtypes.Float32, tolerance: 1e-4},
		{name: "bf16_m24_ge_k16_bias", m: 24, k: 16, qDim: 32, kvDim: 16, withBias: true, dtype: dtypes.BFloat16, tolerance: 2e-1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			totalOut := tc.qDim + 2*tc.kvDim
			xF32 := make([]float32, tc.m*tc.k)
			for i := range xF32 {
				xF32[i] = float32((i%9)-4) * 0.25
			}
			wF32 := make([]float32, tc.k*totalOut)
			for i := range wF32 {
				wF32[i] = float32((i%7)-3) * 0.125
			}
			bqF32 := make([]float32, tc.qDim)
			bkF32 := make([]float32, tc.kvDim)
			bvF32 := make([]float32, tc.kvDim)
			if tc.withBias {
				for i := range bqF32 {
					bqF32[i] = float32(i%5-2) * 0.1
				}
				for i := range bkF32 {
					bkF32[i] = float32(i%5-1) * -0.1
					bvF32[i] = float32(i%7-3) * 0.05
				}
			}

			// Compute reference in float64.
			refQ := make([]float64, tc.m*tc.qDim)
			refK := make([]float64, tc.m*tc.kvDim)
			refV := make([]float64, tc.m*tc.kvDim)
			for r := range tc.m {
				for c := range tc.qDim {
					var sum float64
					for kk := range tc.k {
						sum += float64(xF32[r*tc.k+kk]) * float64(wF32[kk*totalOut+c])
					}
					if tc.withBias {
						sum += float64(bqF32[c])
					}
					refQ[r*tc.qDim+c] = sum
				}
				for c := range tc.kvDim {
					var sumK, sumV float64
					for kk := range tc.k {
						sumK += float64(xF32[r*tc.k+kk]) * float64(wF32[kk*totalOut+tc.qDim+c])
						sumV += float64(xF32[r*tc.k+kk]) * float64(wF32[kk*totalOut+tc.qDim+tc.kvDim+c])
					}
					if tc.withBias {
						sumK += float64(bkF32[c])
						sumV += float64(bvF32[c])
					}
					refK[r*tc.kvDim+c] = sumK
					refV[r*tc.kvDim+c] = sumV
				}
			}

			makeBuf := func(vals []float32, dims ...int) compute.Buffer {
				s := shapes.Make(tc.dtype, dims...)
				var flat any
				switch tc.dtype {
				case dtypes.Float32:
					flat = vals
				case dtypes.Float64:
					out := make([]float64, len(vals))
					for i, v := range vals {
						out[i] = float64(v)
					}
					flat = out
				case dtypes.Float16:
					out := make([]float16.Float16, len(vals))
					for i, v := range vals {
						out[i] = float16.FromFloat32(v)
					}
					flat = out
				case dtypes.BFloat16:
					out := make([]bfloat16.BFloat16, len(vals))
					for i, v := range vals {
						out[i] = bfloat16.FromFloat32(v)
					}
					flat = out
				default:
					t.Fatalf("unexpected dtype %s", tc.dtype)
				}
				buf, err := b.BufferFromFlatData(0, flat, s)
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				t.Cleanup(func() { _ = buf.Finalize() })
				return buf
			}

			readF64 := func(buf compute.Buffer, n int) []float64 {
				out := make([]float64, n)
				switch tc.dtype {
				case dtypes.Float32:
					tmp := make([]float32, n)
					_ = buf.ToFlatData(tmp)
					for i, v := range tmp {
						out[i] = float64(v)
					}
				case dtypes.Float64:
					_ = buf.ToFlatData(out)
				case dtypes.Float16:
					tmp := make([]float16.Float16, n)
					_ = buf.ToFlatData(tmp)
					for i, v := range tmp {
						out[i] = float64(v.Float32())
					}
				case dtypes.BFloat16:
					tmp := make([]bfloat16.BFloat16, n)
					_ = buf.ToFlatData(tmp)
					for i, v := range tmp {
						out[i] = float64(v.Float32())
					}
				}
				return out
			}

			builder := b.Builder(fmt.Sprintf("qkv_param_%s", tc.name))
			fn := builder.Main()
			xP, err := fn.Parameter("x", shapes.Make(tc.dtype, tc.m, tc.k), nil)
			if err != nil {
				t.Fatalf("Parameter x: %+v", err)
			}
			wP, err := fn.Parameter("w", shapes.Make(tc.dtype, tc.k, totalOut), nil)
			if err != nil {
				t.Fatalf("Parameter w: %+v", err)
			}
			params := []compute.Buffer{
				makeBuf(xF32, tc.m, tc.k),
				makeBuf(wF32, tc.k, totalOut),
			}
			var bqP, bkP, bvP compute.Value
			if tc.withBias {
				bqP, _ = fn.Parameter("bq", shapes.Make(tc.dtype, tc.qDim), nil)
				bkP, _ = fn.Parameter("bk", shapes.Make(tc.dtype, tc.kvDim), nil)
				bvP, _ = fn.Parameter("bv", shapes.Make(tc.dtype, tc.kvDim), nil)
				params = append(params, makeBuf(bqF32, tc.qDim), makeBuf(bkF32, tc.kvDim), makeBuf(bvF32, tc.kvDim))
			}
			qOut, kOut, vOut, err := fn.FusedAttentionQKVProjection(xP, wP, bqP, bkP, bvP, tc.qDim, tc.kvDim)
			if err != nil {
				t.Fatalf("FusedAttentionQKVProjection: %+v", err)
			}
			if err := fn.Return([]compute.Value{qOut, kOut, vOut}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			donate := make([]bool, len(params))
			outs, err := exec.Execute(params, donate, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			for _, o := range outs {
				defer func(buf compute.Buffer) { _ = buf.Finalize() }(o)
			}
			gotQ := readF64(outs[0], tc.m*tc.qDim)
			gotK := readF64(outs[1], tc.m*tc.kvDim)
			gotV := readF64(outs[2], tc.m*tc.kvDim)
			if ok, diff := testutil.IsInDelta(refQ, gotQ, tc.tolerance); !ok {
				t.Errorf("Q mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsInDelta(refK, gotK, tc.tolerance); !ok {
				t.Errorf("K mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsInDelta(refV, gotV, tc.tolerance); !ok {
				t.Errorf("V mismatch:\n%s", diff)
			}
		})
	}
}
