// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

// refLinearAttention computes the exact sequential reference in float64 for BSHD/BHSD inputs.
func refLinearAttention(
	q, k, v []float64,
	g, beta, initState []float64,
	B, S, numKHeads, numVHeads, Dk, Dv int,
	layout compute.AttentionAxesLayout,
	channelDecay, useQKL2Norm, tiledKVHeads bool,
	queryScale float64,
) (out, finalState []float64) {
	if queryScale == 0 {
		queryScale = 1.0 / math.Sqrt(float64(Dk))
	} else if queryScale < 0 {
		queryScale = 1.0
	}
	isBSHD := layout == compute.AttentionAxesLayoutBSHD
	rep := numVHeads / numKHeads
	out = make([]float64, B*S*numVHeads*Dv)
	finalState = make([]float64, B*numVHeads*Dk*Dv)

	for b := range B {
		for h := range numVHeads {
			hk := h / rep
			if tiledKVHeads {
				hk = h % numKHeads
			}
			st := make([]float64, Dk*Dv)
			if initState != nil {
				base := ((b*numVHeads + h) * Dk) * Dv
				copy(st, initState[base:base+Dk*Dv])
			}
			qVec := make([]float64, Dk)
			kVec := make([]float64, Dk)
			kvMem := make([]float64, Dv)

			for t := range S {
				var qOff, vOff, gbOff int
				if isBSHD {
					qOff = ((b*S+t)*numKHeads + hk) * Dk
					vOff = ((b*S+t)*numVHeads + h) * Dv
					gbOff = (b*S+t)*numVHeads + h
				} else {
					qOff = ((b*numKHeads+hk)*S + t) * Dk
					vOff = ((b*numVHeads+h)*S + t) * Dv
					gbOff = (b*numVHeads+h)*S + t
				}
				copy(qVec, q[qOff:qOff+Dk])
				copy(kVec, k[qOff:qOff+Dk])
				if useQKL2Norm {
					var qSq, kSq float64
					for i := range Dk {
						qSq += qVec[i] * qVec[i]
						kSq += kVec[i] * kVec[i]
					}
					invQ := 1.0 / math.Sqrt(qSq+1e-6)
					invK := 1.0 / math.Sqrt(kSq+1e-6)
					for i := range Dk {
						qVec[i] *= invQ
						kVec[i] *= invK
					}
				}
				for i := range Dk {
					qVec[i] *= queryScale
				}

				if g != nil {
					if channelDecay {
						for i := range Dk {
							dec := math.Exp(g[gbOff*Dk+i])
							for j := range Dv {
								st[i*Dv+j] *= dec
							}
						}
					} else {
						dec := math.Exp(g[gbOff])
						for idx := range st {
							st[idx] *= dec
						}
					}
				}

				if beta != nil {
					bVal := beta[gbOff]
					clear(kvMem)
					for i := range Dk {
						for j := range Dv {
							kvMem[j] += kVec[i] * st[i*Dv+j]
						}
					}
					for j := range Dv {
						kvMem[j] = (v[vOff+j] - kvMem[j]) * bVal
					}
					for i := range Dk {
						for j := range Dv {
							st[i*Dv+j] += kVec[i] * kvMem[j]
						}
					}
				} else {
					for i := range Dk {
						for j := range Dv {
							st[i*Dv+j] += kVec[i] * v[vOff+j]
						}
					}
				}

				for j := range Dv {
					var sum float64
					for i := range Dk {
						sum += qVec[i] * st[i*Dv+j]
					}
					out[vOff+j] = sum
				}
			}

			base := ((b*numVHeads + h) * Dk) * Dv
			copy(finalState[base:base+Dk*Dv], st)
		}
	}
	return out, finalState
}

func linAttnMakeBuf(t *testing.T, b compute.Backend, dt dtypes.DType, vals []float64, dims ...int) compute.Buffer {
	t.Helper()
	shape := shapes.Make(dt, dims...)
	var flat any
	switch dt {
	case dtypes.Float32:
		s := make([]float32, len(vals))
		for i, v := range vals {
			s[i] = float32(v)
		}
		flat = s
	case dtypes.Float64:
		s := make([]float64, len(vals))
		copy(s, vals)
		flat = s
	case dtypes.Float16:
		s := make([]float16.Float16, len(vals))
		for i, v := range vals {
			s[i] = float16.FromFloat32(float32(v))
		}
		flat = s
	case dtypes.BFloat16:
		s := make([]bfloat16.BFloat16, len(vals))
		for i, v := range vals {
			s[i] = bfloat16.FromFloat32(float32(v))
		}
		flat = s
	default:
		t.Fatalf("unsupported dtype %s", dt)
	}
	buf, err := b.BufferFromFlatData(0, flat, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(%s): %+v", shape, err)
	}
	return buf
}

func linAttnReadBuf(t *testing.T, buf compute.Buffer) []float64 {
	t.Helper()
	shape, err := buf.Shape()
	if err != nil {
		t.Fatalf("Shape: %+v", err)
	}
	out := make([]float64, shape.Size())
	switch shape.DType {
	case dtypes.Float32:
		s := make([]float32, shape.Size())
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v)
		}
	case dtypes.Float64:
		if err := buf.ToFlatData(out); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
	case dtypes.Float16:
		s := make([]float16.Float16, shape.Size())
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v.Float32())
		}
	case dtypes.BFloat16:
		s := make([]bfloat16.BFloat16, shape.Size())
		if err := buf.ToFlatData(s); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		for i, v := range s {
			out[i] = float64(v.Float32())
		}
	default:
		t.Fatalf("unsupported dtype %s", shape.DType)
	}
	return out
}

func testFusedLinearAttention(t *testing.T, b compute.Backend) {
	t.Run("FusedLinearAttention", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedLinearAttention)

		type tc struct {
			name             string
			dt               dtypes.DType
			B, S             int
			numKHeads        int
			numVHeads        int
			Dk, Dv           int
			layout           compute.AttentionAxesLayout
			hasDecay         bool
			channelDecay     bool
			hasBeta          bool
			hasInitState     bool
			useQKL2Norm      bool
			queryScale       float64
			tiledKVHeads     bool
			returnFinalState bool
			quantizedMatmuls bool
		}
		cases := []tc{
			{
				name: "Simple_BSHD_F32", dt: dtypes.Float32,
				B: 2, S: 5, numKHeads: 2, numVHeads: 2, Dk: 8, Dv: 8,
				layout: compute.AttentionAxesLayoutBSHD, returnFinalState: true,
			},
			{
				name: "Mamba2_ScalarDecay_BHSD_F32", dt: dtypes.Float32,
				B: 2, S: 7, numKHeads: 2, numVHeads: 4, Dk: 16, Dv: 12,
				layout: compute.AttentionAxesLayoutBHSD, hasDecay: true, returnFinalState: true,
			},
			{
				name: "GLA_ChannelDecay_BSHD_F32", dt: dtypes.Float32,
				B: 1, S: 6, numKHeads: 2, numVHeads: 2, Dk: 16, Dv: 16,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, channelDecay: true, returnFinalState: true,
			},
			{
				name: "DeltaNet_NoDecay_BSHD_F32", dt: dtypes.Float32,
				B: 2, S: 8, numKHeads: 2, numVHeads: 4, Dk: 16, Dv: 16,
				layout: compute.AttentionAxesLayoutBSHD, hasBeta: true, useQKL2Norm: true, returnFinalState: true,
			},
			{
				name: "GatedDeltaNet_Qwen35_D128_Tiled_F32", dt: dtypes.Float32,
				B: 1, S: 19, numKHeads: 2, numVHeads: 4, Dk: 128, Dv: 128,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, hasBeta: true,
				hasInitState: true, useQKL2Norm: true, tiledKVHeads: true, returnFinalState: true,
			},
			{
				name: "GatedDeltaNet_D128_NoState_BF16", dt: dtypes.BFloat16,
				B: 2, S: 12, numKHeads: 2, numVHeads: 4, Dk: 128, Dv: 128,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, hasBeta: true,
				useQKL2Norm: true, tiledKVHeads: true, returnFinalState: false, quantizedMatmuls: true,
			},
			{
				name: "GatedDeltaNet_D64_F16_BHSD", dt: dtypes.Float16,
				B: 1, S: 9, numKHeads: 2, numVHeads: 4, Dk: 64, Dv: 64,
				layout: compute.AttentionAxesLayoutBHSD, hasDecay: true, hasBeta: true,
				hasInitState: true, useQKL2Norm: true, returnFinalState: true,
			},
			{
				name: "KDA_D64_F32", dt: dtypes.Float32,
				B: 1, S: 10, numKHeads: 2, numVHeads: 2, Dk: 64, Dv: 64,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, channelDecay: true,
				hasBeta: true, useQKL2Norm: true, queryScale: 0.25, returnFinalState: true,
			},
			{
				name: "GatedDeltaNet_SingleStep_F32", dt: dtypes.Float32,
				B: 2, S: 1, numKHeads: 2, numVHeads: 4, Dk: 128, Dv: 128,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, hasBeta: true,
				hasInitState: true, useQKL2Norm: true, tiledKVHeads: true, returnFinalState: true,
			},
			{
				name: "GatedDeltaNet_OddDim_F64", dt: dtypes.Float64,
				B: 1, S: 6, numKHeads: 2, numVHeads: 4, Dk: 10, Dv: 14,
				layout: compute.AttentionAxesLayoutBSHD, hasDecay: true, hasBeta: true,
				hasInitState: true, useQKL2Norm: true, queryScale: -1, returnFinalState: true,
			},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, c.dt)

				isBSHD := c.layout == compute.AttentionAxesLayoutBSHD
				qDims := []int{c.B, c.S, c.numKHeads, c.Dk}
				vDims := []int{c.B, c.S, c.numVHeads, c.Dv}
				g3Dims := []int{c.B, c.S, c.numVHeads}
				g4Dims := []int{c.B, c.S, c.numVHeads, c.Dk}
				if !isBSHD {
					qDims = []int{c.B, c.numKHeads, c.S, c.Dk}
					vDims = []int{c.B, c.numVHeads, c.S, c.Dv}
					g3Dims = []int{c.B, c.numVHeads, c.S}
					g4Dims = []int{c.B, c.numVHeads, c.S, c.Dk}
				}
				stDims := []int{c.B, c.numVHeads, c.Dk, c.Dv}

				fillDet := func(n int, seed int, scale, bias float64) []float64 {
					res := make([]float64, n)
					for i := range res {
						res[i] = float64(((i*17+seed*31)%29)-14)*scale + bias
					}
					return res
				}
				qData := fillDet(c.B*c.S*c.numKHeads*c.Dk, 1, 0.04, 0)
				kData := fillDet(c.B*c.S*c.numKHeads*c.Dk, 2, 0.04, 0)
				vData := fillDet(c.B*c.S*c.numVHeads*c.Dv, 3, 0.05, 0)

				var gData, betaData, initStData []float64
				if c.hasDecay {
					if c.channelDecay {
						gData = fillDet(c.B*c.S*c.numVHeads*c.Dk, 4, 0.02, -0.35)
					} else {
						gData = fillDet(c.B*c.S*c.numVHeads, 4, 0.02, -0.35)
					}
				}
				if c.hasBeta {
					betaData = fillDet(c.B*c.S*c.numVHeads, 5, 0.015, 0.3)
				}
				if c.hasInitState {
					initStData = fillDet(c.B*c.numVHeads*c.Dk*c.Dv, 6, 0.02, 0)
				}

				bld := b.Builder("linattn_" + c.name)
				fn := bld.Main()
				pq, _ := fn.Parameter("q", shapes.Make(c.dt, qDims...), nil)
				pk, _ := fn.Parameter("k", shapes.Make(c.dt, qDims...), nil)
				pv, _ := fn.Parameter("v", shapes.Make(c.dt, vDims...), nil)
				cfg := &compute.FusedLinearAttentionConfig{
					UseQKL2Norm:      c.useQKL2Norm,
					QueryScale:       c.queryScale,
					TiledKVHeads:     c.tiledKVHeads,
					ReturnFinalState: c.returnFinalState,
					QuantizedMatmuls: c.quantizedMatmuls,
				}
				auxDT := dtypes.Float32
				if c.dt == dtypes.Float64 {
					auxDT = dtypes.Float64
				}
				var bufs []compute.Buffer
				bufs = append(bufs,
					linAttnMakeBuf(t, b, c.dt, qData, qDims...),
					linAttnMakeBuf(t, b, c.dt, kData, qDims...),
					linAttnMakeBuf(t, b, c.dt, vData, vDims...),
				)
				if c.hasDecay {
					dims := g3Dims
					if c.channelDecay {
						dims = g4Dims
					}
					pg, _ := fn.Parameter("g", shapes.Make(auxDT, dims...), nil)
					cfg.LogDecay = pg
					bufs = append(bufs, linAttnMakeBuf(t, b, auxDT, gData, dims...))
				}
				if c.hasBeta {
					pb, _ := fn.Parameter("beta", shapes.Make(auxDT, g3Dims...), nil)
					cfg.Beta = pb
					bufs = append(bufs, linAttnMakeBuf(t, b, auxDT, betaData, g3Dims...))
				}
				if c.hasInitState {
					ps, _ := fn.Parameter("state", shapes.Make(auxDT, stDims...), nil)
					cfg.InitialState = ps
					bufs = append(bufs, linAttnMakeBuf(t, b, auxDT, initStData, stDims...))
				}
				defer func() {
					for _, buf := range bufs {
						_ = buf.Finalize()
					}
				}()

				outVal, stateVal, err := fn.FusedLinearAttention(pq, pk, pv, c.layout, cfg)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("not implemented for %s: %v", c.name, err)
					}
					t.Fatalf("FusedLinearAttention: %+v", err)
				}
				if !c.returnFinalState && stateVal != nil {
					t.Fatalf("expected nil finalState when ReturnFinalState=false")
				}
				rets := []compute.Value{outVal}
				if c.returnFinalState {
					rets = append(rets, stateVal)
				}
				if err := fn.Return(rets, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := bld.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				outs, err := exec.Execute(bufs, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer func() {
					for _, o := range outs {
						_ = o.Finalize()
					}
				}()

				// Round reference inputs through target dtype for fair half-precision comparison.
				qRef := linAttnReadBuf(t, bufs[0])
				kRef := linAttnReadBuf(t, bufs[1])
				vRef := linAttnReadBuf(t, bufs[2])
				wantOut, wantSt := refLinearAttention(
					qRef, kRef, vRef, gData, betaData, initStData,
					c.B, c.S, c.numKHeads, c.numVHeads, c.Dk, c.Dv,
					c.layout, c.channelDecay, c.useQKL2Norm, c.tiledKVHeads, c.queryScale,
				)

				tol := 1e-4
				switch c.dt {
				case dtypes.Float64:
					tol = 1e-10
				case dtypes.Float16:
					tol = 3e-3
				case dtypes.BFloat16:
					tol = 2e-2
				}
				gotOut := linAttnReadBuf(t, outs[0])
				for i := range wantOut {
					if math.IsNaN(gotOut[i]) || math.Abs(gotOut[i]-wantOut[i]) > tol+tol*math.Abs(wantOut[i]) {
						t.Fatalf("out[%d] = %v, want %v (tol=%v)", i, gotOut[i], wantOut[i], tol)
					}
				}
				if c.returnFinalState {
					gotSt := linAttnReadBuf(t, outs[1])
					for i := range wantSt {
						if math.IsNaN(gotSt[i]) || math.Abs(gotSt[i]-wantSt[i]) > tol+tol*math.Abs(wantSt[i]) {
							t.Fatalf("finalState[%d] = %v, want %v (tol=%v)", i, gotSt[i], wantSt[i], tol)
						}
					}
				}
			})
		}

		t.Run("DynamicSeqLen", func(t *testing.T) {
			testutil.SkipIfMissingDynamicShapes(t, b)
			const (
				numKHeads = 2
				numVHeads = 4
				Dk        = 64
				Dv        = 64
			)
			bld := b.Builder("linattn_dyn")
			fn := bld.Main()
			pq, _ := fn.Parameter("q", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, numKHeads, Dk}, []string{"B", "S", "", ""}), nil)
			pk, _ := fn.Parameter("k", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, numKHeads, Dk}, []string{"B", "S", "", ""}), nil)
			pv, _ := fn.Parameter("v", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, numVHeads, Dv}, []string{"B", "S", "", ""}), nil)
			pg, _ := fn.Parameter("g", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, numVHeads}, []string{"B", "S", ""}), nil)
			pb, _ := fn.Parameter("beta", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, numVHeads}, []string{"B", "S", ""}), nil)
			outVal, stVal, err := fn.FusedLinearAttention(pq, pk, pv, compute.AttentionAxesLayoutBSHD, &compute.FusedLinearAttentionConfig{
				LogDecay:         pg,
				Beta:             pb,
				UseQKL2Norm:      true,
				TiledKVHeads:     true,
				ReturnFinalState: true,
			})
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("not implemented: %v", err)
				}
				t.Fatalf("FusedLinearAttention(dynamic): %+v", err)
			}
			_ = fn.Return([]compute.Value{outVal, stVal}, nil)
			exec, err := bld.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			for _, bs := range [][2]int{{1, 5}, {2, 13}} {
				B, S := bs[0], bs[1]
				fill := func(n, seed int, sc, bias float64) []float64 {
					r := make([]float64, n)
					for i := range r {
						r[i] = float64(((i*13+seed*19)%23)-11)*sc + bias
					}
					return r
				}
				qData := fill(B*S*numKHeads*Dk, 1, 0.05, 0)
				kData := fill(B*S*numKHeads*Dk, 2, 0.05, 0)
				vData := fill(B*S*numVHeads*Dv, 3, 0.05, 0)
				gData := fill(B*S*numVHeads, 4, 0.02, -0.3)
				bData := fill(B*S*numVHeads, 5, 0.02, 0.3)
				bufs := []compute.Buffer{
					linAttnMakeBuf(t, b, dtypes.Float32, qData, B, S, numKHeads, Dk),
					linAttnMakeBuf(t, b, dtypes.Float32, kData, B, S, numKHeads, Dk),
					linAttnMakeBuf(t, b, dtypes.Float32, vData, B, S, numVHeads, Dv),
					linAttnMakeBuf(t, b, dtypes.Float32, gData, B, S, numVHeads),
					linAttnMakeBuf(t, b, dtypes.Float32, bData, B, S, numVHeads),
				}
				outs, err := exec.Execute(bufs, nil, 0)
				for _, buf := range bufs {
					_ = buf.Finalize()
				}
				if err != nil {
					t.Fatalf("Execute(B=%d,S=%d): %+v", B, S, err)
				}
				wantOut, wantSt := refLinearAttention(
					qData, kData, vData, gData, bData, nil,
					B, S, numKHeads, numVHeads, Dk, Dv,
					compute.AttentionAxesLayoutBSHD, false, true, true, 0,
				)
				gotOut := linAttnReadBuf(t, outs[0])
				gotSt := linAttnReadBuf(t, outs[1])
				_ = outs[0].Finalize()
				_ = outs[1].Finalize()
				for i := range wantOut {
					if math.Abs(gotOut[i]-wantOut[i]) > 1e-4+1e-4*math.Abs(wantOut[i]) {
						t.Fatalf("B=%d,S=%d out[%d]=%v want %v", B, S, i, gotOut[i], wantOut[i])
					}
				}
				for i := range wantSt {
					if math.Abs(gotSt[i]-wantSt[i]) > 1e-4+1e-4*math.Abs(wantSt[i]) {
						t.Fatalf("B=%d,S=%d state[%d]=%v want %v", B, S, i, gotSt[i], wantSt[i])
					}
				}
			}
		})
	})
}
