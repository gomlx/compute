// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

// TestGGMLAllFormatsVecDotVsDequant verifies that every GGML block-integer dot product
// (Mode B: Q8_0 / Q8_K) matches float dequantization + dot product (Mode A) on identical quantized inputs.
func TestGGMLAllFormatsVecDotVsDequant(t *testing.T) {
	allTypes := []compute.GGMLQuantType{
		compute.GGMLQ4_0,
		compute.GGMLQ4_1,
		compute.GGMLQ5_0,
		compute.GGMLQ5_1,
		compute.GGMLQ8_0,
		compute.GGMLIQ4NL,
		compute.GGMLQ2_K,
		compute.GGMLQ3_K,
		compute.GGMLQ4_K,
		compute.GGMLQ5_K,
		compute.GGMLQ6_K,
		compute.GGMLQ8_K,
	}

	for _, wType := range allTypes {
		t.Run(wType.String(), func(t *testing.T) {
			vpb := wType.ValuesPerBlock()
			bpb := wType.BytesPerBlock()
			const numBlocks = 2
			K := numBlocks * vpb

			// Build deterministic valid block bytes (avoiding NaN/Inf fp16 headers).
			wRow := make([]uint8, numBlocks*bpb)
			for i := range wRow {
				wRow[i] = uint8((i*37 + 13) & 0xFF)
			}
			dF16 := float16.FromFloat32(0.05)
			dminF16 := float16.FromFloat32(0.02)
			for blk := range numBlocks {
				off := blk * bpb
				switch wType {
				case compute.GGMLQ4_0, compute.GGMLQ5_0, compute.GGMLQ8_0, compute.GGMLIQ4NL:
					binary.LittleEndian.PutUint16(wRow[off:off+2], dF16.Bits())
				case compute.GGMLQ4_1, compute.GGMLQ5_1:
					binary.LittleEndian.PutUint16(wRow[off:off+2], dF16.Bits())
					binary.LittleEndian.PutUint16(wRow[off+2:off+4], dminF16.Bits())
				case compute.GGMLQ2_K:
					binary.LittleEndian.PutUint16(wRow[off+80:off+82], dF16.Bits())
					binary.LittleEndian.PutUint16(wRow[off+82:off+84], dminF16.Bits())
				case compute.GGMLQ3_K:
					binary.LittleEndian.PutUint16(wRow[off+108:off+110], dF16.Bits())
				case compute.GGMLQ4_K, compute.GGMLQ5_K:
					binary.LittleEndian.PutUint16(wRow[off:off+2], dF16.Bits())
					binary.LittleEndian.PutUint16(wRow[off+2:off+4], dminF16.Bits())
				case compute.GGMLQ6_K:
					binary.LittleEndian.PutUint16(wRow[off+208:off+210], dF16.Bits())
				case compute.GGMLQ8_K:
					var tmp [256]float32
					for j := range 256 {
						tmp[j] = float32(((blk*31+j*7)%29)-14) * 0.1
					}
					quantizeRowQ8_K(tmp[:], wRow[off:off+bpb])
				}
			}

			// Prepare float x -> quantize to Q8_0 or Q8_K -> dequantize xQ8 back to float32.
			xSrc := make([]float32, K)
			for i := range xSrc {
				xSrc[i] = float32(((i*17+5)%23)-11) * 0.15
			}
			var xType compute.GGMLQuantType
			if vpb == 32 {
				xType = compute.GGMLQ8_0
			} else {
				xType = compute.GGMLQ8_K
			}
			xQ8 := make([]uint8, numBlocks*xType.BytesPerBlock())
			xDeq := make([]float32, K)
			if xType == compute.GGMLQ8_0 {
				quantizeRowQ8_0(xSrc, xQ8)
				dequantQ8_0Row(xQ8, xDeq)
			} else {
				quantizeRowQ8_K(xSrc, xQ8)
				dequantQ8_KRow(xQ8, xDeq)
			}

			wDeqFn, err := ggmlDequantFunc(wType)
			if err != nil {
				t.Fatalf("ggmlDequantFunc(%s): %+v", wType, err)
			}
			wDeq := make([]float32, K)
			wDeqFn(wRow, wDeq)

			var want float32
			for k := range K {
				want += wDeq[k] * xDeq[k]
			}

			dotFn, err := ggmlVecDotFunc(wType)
			if err != nil {
				t.Fatalf("ggmlVecDotFunc(%s): %+v", wType, err)
			}
			got := dotFn(wRow, xQ8)

			if ok, diff := testutil.IsInDelta(want, got, 1e-2); !ok {
				t.Errorf("%s vecDot mismatch: want=%f got=%f\n%s", wType, want, got, diff)
			}
		})
	}
}

func TestQuantizedDenseDynamicBatchAndParallelTiles(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	// Use K=128, N=64 so M=1 triggers N/K column tiling (1*128*64 = 8192 > 4096)
	// and M=6 triggers M-row parallelization, both via a single dynamic-batch Executable!
	const K, N, G = 128, 64, 32
	wData := make([]int8, K*N)
	for i := range wData {
		wData[i] = int8((i % 15) - 7)
	}
	scalesData := make([]float32, (K/G)*N)
	for i := range scalesData {
		scalesData[i] = 0.02 + float32(i%7)*0.01
	}
	biasData := make([]float32, N)
	for n := range N {
		biasData[n] = float32(n-32) * 0.05
	}

	builder := b.Builder("dyn_qd_vjp")
	fn := builder.Main()
	dynXShape := shapes.Shape{
		DType:      dtypes.Float32,
		Dimensions: []int{shapes.DynamicDim, K},
		AxisNames:  []string{"batch", ""},
	}
	dynDOutShape := shapes.Shape{
		DType:      dtypes.Float32,
		Dimensions: []int{shapes.DynamicDim, N},
		AxisNames:  []string{"batch", ""},
	}
	xParam, err := fn.Parameter("x", dynXShape, nil)
	if err != nil {
		t.Fatalf("Parameter x: %+v", err)
	}
	dOutParam, err := fn.Parameter("dOut", dynDOutShape, nil)
	if err != nil {
		t.Fatalf("Parameter dOut: %+v", err)
	}
	wConst, _ := fn.Constant(wData, K, N)
	sConst, _ := fn.Constant(scalesData, K/G, N)
	bConst, _ := fn.Constant(biasData, N)

	cfg := compute.FusedQuantizedDenseConfig{
		WeightQuantization: &compute.Quantization{
			Scheme:    compute.QuantLinear,
			Scale:     sConst,
			BlockAxis: 0,
			BlockSize: G,
		},
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
		WeightLayout: compute.DenseLayoutInputOutputs,
	}
	y, err := fn.FusedQuantizedDense(xParam, wConst, bConst, cfg)
	if err != nil {
		t.Fatalf("FusedQuantizedDense: %+v", err)
	}
	dx, dBias, err := fn.FusedQuantizedDenseVJP(nil, wConst, bConst, y, dOutParam, cfg)
	if err != nil {
		t.Fatalf("FusedQuantizedDenseVJP: %+v", err)
	}
	if err := fn.Return([]compute.Value{y, dx, dBias}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	for _, M := range []int{1, 6} {
		xData := make([]float32, M*K)
		for i := range xData {
			xData[i] = float32((i%13)-6) * 0.1
		}
		dOutData := make([]float32, M*N)
		for i := range dOutData {
			dOutData[i] = float32((i%9)-4) * 0.2
		}
		xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
		dOutBuf, _ := b.BufferFromFlatData(0, dOutData, shapes.Make(dtypes.Float32, M, N))

		outs, err := exec.Execute([]compute.Buffer{xBuf, dOutBuf}, []bool{true, true}, 0)
		if err != nil {
			t.Fatalf("Execute(M=%d): %+v", M, err)
		}

		gotY := make([]float32, M*N)
		gotDx := make([]float32, M*K)
		gotDBias := make([]float32, N)
		_ = outs[0].ToFlatData(gotY)
		_ = outs[1].ToFlatData(gotDx)
		_ = outs[2].ToFlatData(gotDBias)

		wantY := make([]float32, M*N)
		wantDx := make([]float32, M*K)
		wantDBias := make([]float32, N)
		for m := range M {
			dZ := make([]float32, N)
			for n := range N {
				sum := biasData[n]
				for k := range K {
					sum += xData[m*K+k] * float32(wData[k*N+n]) * scalesData[(k/G)*N+n]
				}
				if sum > 0 {
					wantY[m*N+n] = sum
					dZ[n] = dOutData[m*N+n]
				}
				wantDBias[n] += dZ[n]
			}
			for k := range K {
				var g float32
				for n := range N {
					g += dZ[n] * float32(wData[k*N+n]) * scalesData[(k/G)*N+n]
				}
				wantDx[m*K+k] = g
			}
		}

		if ok, diff := testutil.IsInDelta(wantY, gotY, 1e-4); !ok {
			t.Errorf("M=%d y mismatch:\n%s", M, diff)
		}
		if ok, diff := testutil.IsInDelta(wantDx, gotDx, 1e-4); !ok {
			t.Errorf("M=%d dx mismatch:\n%s", M, diff)
		}
		if ok, diff := testutil.IsInDelta(wantDBias, gotDBias, 1e-4); !ok {
			t.Errorf("M=%d dBias mismatch:\n%s", M, diff)
		}
	}
}

func TestQuantizedDenseVJPFiniteDifference(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	const M, K, N = 2, 6, 4
	x := [][]float32{
		{0.3, -0.4, 0.7, -0.2, 0.5, -0.6},
		{-0.5, 0.8, -0.1, 0.4, -0.3, 0.2},
	}
	w := [][]int8{
		{3, -2, 5, -4},
		{-1, 4, -3, 2},
		{2, -5, 1, 3},
		{-4, 1, 4, -2},
		{5, 2, -1, 4},
		{-2, -3, 2, -5},
	}
	scale := []float32{0.1, 0.15, 0.2, 0.12}
	zp := []int8{1, -1, 0, 2}
	bias := []float32{0.2, -0.1, 0.05, 0.3}
	dOut := [][]float32{
		{0.5, -0.3, 0.8, -0.2},
		{-0.4, 0.6, -0.1, 0.7},
	}

	evalLoss := func(xIn [][]float32, biasIn []float32) float64 {
		gotY, err := testutil.Exec1(b, []any{xIn, w, scale, zp, biasIn},
			func(f compute.Function, p []compute.Value) (compute.Value, error) {
				return f.FusedQuantizedDense(p[0], p[1], p[4], compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:    compute.QuantLinear,
						Scale:     p[2],
						ZeroPoint: p[3],
					},
					Activation:   compute.ActivationConfig{Type: compute.ActivationTanh},
					WeightLayout: compute.DenseLayoutInputOutputs,
				})
			})
		if err != nil {
			t.Fatalf("evalLoss failed: %+v", err)
		}
		yMat := gotY.([][]float32)
		var loss float64
		for m := range M {
			for n := range N {
				loss += float64(yMat[m][n]) * float64(dOut[m][n])
			}
		}
		return loss
	}

	gotDxAny, gotDBiasAny, err := testutil.Exec2(b, []any{x, w, scale, zp, bias, dOut},
		func(f compute.Function, p []compute.Value) (compute.Value, compute.Value, error) {
			cfg := compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     p[2],
					ZeroPoint: p[3],
				},
				Activation:   compute.ActivationConfig{Type: compute.ActivationTanh},
				WeightLayout: compute.DenseLayoutInputOutputs,
			}
			y, err := f.FusedQuantizedDense(p[0], p[1], p[4], cfg)
			if err != nil {
				return nil, nil, err
			}
			return f.FusedQuantizedDenseVJP(p[0], p[1], p[4], y, p[5], cfg)
		})
	if err != nil {
		t.Fatalf("FusedQuantizedDenseVJP failed: %+v", err)
	}
	gotDx := gotDxAny.([][]float32)
	gotDBias := gotDBiasAny.([]float32)

	const eps = 1e-3
	for m := range M {
		for k := range K {
			orig := x[m][k]
			x[m][k] = orig + eps
			lp := evalLoss(x, bias)
			x[m][k] = orig - eps
			lm := evalLoss(x, bias)
			x[m][k] = orig
			numGrad := float32((lp - lm) / (2 * eps))
			if ok, diff := testutil.IsInDelta(numGrad, gotDx[m][k], 2e-3); !ok {
				t.Errorf("finite-diff dx[%d,%d]: num=%f analytic=%f\n%s", m, k, numGrad, gotDx[m][k], diff)
			}
		}
	}
	for n := range N {
		orig := bias[n]
		bias[n] = orig + eps
		lp := evalLoss(x, bias)
		bias[n] = orig - eps
		lm := evalLoss(x, bias)
		bias[n] = orig
		numGrad := float32((lp - lm) / (2 * eps))
		if ok, diff := testutil.IsInDelta(numGrad, gotDBias[n], 2e-3); !ok {
			t.Errorf("finite-diff dBias[%d]: num=%f analytic=%f\n%s", n, numGrad, gotDBias[n], diff)
		}
	}
}

func makeTestGGMLWeightMatrix(N, K int, wType compute.GGMLQuantType, seed int) []uint8 {
	vpb := wType.ValuesPerBlock()
	bpb := wType.BytesPerBlock()
	numBlocks := K / vpb
	bytesPerRow := numBlocks * bpb
	out := make([]uint8, N*bytesPerRow)
	dF16 := float16.FromFloat32(0.04)
	dminF16 := float16.FromFloat32(0.015)
	for n := range N {
		wRow := out[n*bytesPerRow : (n+1)*bytesPerRow]
		for i := range wRow {
			wRow[i] = uint8((i*37 + n*19 + seed) & 0xFF)
		}
		for blk := range numBlocks {
			off := blk * bpb
			switch wType {
			case compute.GGMLQ4_0, compute.GGMLQ5_0, compute.GGMLQ8_0, compute.GGMLIQ4NL:
				binary.LittleEndian.PutUint16(wRow[off:off+2], dF16.Bits())
			case compute.GGMLQ4_1, compute.GGMLQ5_1, compute.GGMLQ4_K, compute.GGMLQ5_K:
				binary.LittleEndian.PutUint16(wRow[off:off+2], dF16.Bits())
				binary.LittleEndian.PutUint16(wRow[off+2:off+4], dminF16.Bits())
			case compute.GGMLQ6_K:
				binary.LittleEndian.PutUint16(wRow[off+208:off+210], dF16.Bits())
			}
		}
	}
	return out
}

func TestSiblingSharedQuantActGGMLAndLinear(t *testing.T) {
	b, err := NewBackend()
	if err != nil {
		t.Fatalf("NewBackend: %+v", err)
	}
	defer b.Finalize()

	t.Run("GGML_QKV_DynamicAndConcurrent", func(t *testing.T) {
		const K, N = 64, 48
		wQ := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ4_0, 1)
		wK := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ5_0, 2)
		wV := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ8_0, 3)

		dynXShape := shapes.Shape{DType: dtypes.Float32, Dimensions: []int{shapes.DynamicDim, K}, AxisNames: []string{"M", ""}}
		compileSingle := func(wBytes []uint8, wType compute.GGMLQuantType) compute.Executable {
			builder := b.Builder("single_" + wType.String())
			fn := builder.Main()
			xParam, err := fn.Parameter("x", dynXShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
			wConst, err := fn.Constant(wBytes, N, bpr)
			if err != nil {
				t.Fatal(err)
			}
			y, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
				QuantizedMatmul:    true,
				WeightLayout:       compute.DenseLayoutOutputsInput,
			})
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				t.Fatal(err)
			}
			ex, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			return ex
		}

		refQ := compileSingle(wQ, compute.GGMLQ4_0)
		defer refQ.Finalize()
		refK := compileSingle(wK, compute.GGMLQ5_0)
		defer refK.Finalize()
		refV := compileSingle(wV, compute.GGMLQ8_0)
		defer refV.Finalize()

		builder := b.Builder("shared_qkv_ggml")
		fn := builder.Main()
		xParam, err := fn.Parameter("x", dynXShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		makeProj := func(wBytes []uint8, wType compute.GGMLQuantType) compute.Value {
			bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
			wConst, cErr := fn.Constant(wBytes, N, bpr)
			if cErr != nil {
				t.Fatal(cErr)
			}
			y, dErr := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
				QuantizedMatmul:    true,
				WeightLayout:       compute.DenseLayoutOutputsInput,
			})
			if dErr != nil {
				t.Fatal(dErr)
			}
			return y
		}
		yQ := makeProj(wQ, compute.GGMLQ4_0)
		yK := makeProj(wK, compute.GGMLQ5_0)
		yV := makeProj(wV, compute.GGMLQ8_0)
		if err := fn.Return([]compute.Value{yQ, yK, yV}, nil); err != nil {
			t.Fatal(err)
		}
		sharedExec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer sharedExec.Finalize()

		for _, M := range []int{1, 7, 64} {
			xData := make([]float32, M*K)
			for i := range xData {
				xData[i] = float32(((i*13+M)%29)-14) * 0.12
			}
			runRef := func(ex compute.Executable) []float32 {
				xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
				outs, exErr := ex.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
				if exErr != nil {
					t.Fatal(exErr)
				}
				defer outs[0].Finalize()
				res := make([]float32, M*N)
				_ = outs[0].ToFlatData(res)
				return res
			}
			wantQ := runRef(refQ)
			wantK := runRef(refK)
			wantV := runRef(refV)

			var wg sync.WaitGroup
			for g := range 8 {
				wg.Add(1)
				go func(gIdx int) {
					defer wg.Done()
					xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
					outs, exErr := sharedExec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
					if exErr != nil {
						t.Errorf("goroutine %d Execute(M=%d): %+v", gIdx, M, exErr)
						return
					}
					defer func() {
						for _, o := range outs {
							o.Finalize()
						}
					}()
					gotQ := make([]float32, M*N)
					gotK := make([]float32, M*N)
					gotV := make([]float32, M*N)
					_ = outs[0].ToFlatData(gotQ)
					_ = outs[1].ToFlatData(gotK)
					_ = outs[2].ToFlatData(gotV)
					// Allow small FP32 reassociation delta (~1-2 ULPs at magnitude ~25): on ARM64 SME2
					// hosts, single-threaded reference runs acquire SME (separate FMOPA offset
					// accumulator) while concurrent goroutines may fall back to NEON (interleaved
					// per-sub-block FMLA), differing by up to ~2e-6 on Q8_0 outputs.
					const tolerance = 1e-4
					if ok, diff := testutil.IsInDelta(wantQ, gotQ, tolerance); !ok {
						t.Errorf("M=%d Q mismatch:\n%s", M, diff)
					}
					if ok, diff := testutil.IsInDelta(wantK, gotK, tolerance); !ok {
						t.Errorf("M=%d K mismatch:\n%s", M, diff)
					}
					if ok, diff := testutil.IsInDelta(wantV, gotV, tolerance); !ok {
						t.Errorf("M=%d V mismatch:\n%s", M, diff)
					}
				}(g)
			}
			wg.Wait()
		}
	})

	t.Run("GGML_MixedSubBlockSizes_Q4K_Q5K_Q6K", func(t *testing.T) {
		const M, K, N = 16, 256, 32
		w4K := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ4_K, 11)
		w5K := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ5_K, 22)
		w6K := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ6_K, 33)

		builder := b.Builder("mixed_kquants")
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		addProj := func(wBytes []uint8, wType compute.GGMLQuantType) compute.Value {
			bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
			wConst, cErr := fn.Constant(wBytes, N, bpr)
			if cErr != nil {
				t.Fatal(cErr)
			}
			y, dErr := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
				QuantizedMatmul:    true,
				WeightLayout:       compute.DenseLayoutOutputsInput,
			})
			if dErr != nil {
				t.Fatal(dErr)
			}
			return y
		}
		y4 := addProj(w4K, compute.GGMLQ4_K)
		y5 := addProj(w5K, compute.GGMLQ5_K)
		y6 := addProj(w6K, compute.GGMLQ6_K)
		if err := fn.Return([]compute.Value{y4, y5, y6}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		xData := make([]float32, M*K)
		for i := range xData {
			xData[i] = float32(((i*7+3)%19)-9) * 0.1
		}
		xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, o := range outs {
			o.Finalize()
		}
	})

	t.Run("QuantLinear_ConcurrentSiblings", func(t *testing.T) {
		const M, K, N, G = 32, 64, 32, 32
		xData := make([]float32, M*K)
		for i := range xData {
			xData[i] = float32(((i*11+5)%23)-11) * 0.1
		}
		makeLinearWeights := func(seed int) ([]int8, []float32) {
			w := make([]int8, K*N)
			for i := range w {
				w[i] = int8(((i*17 + seed) % 15) - 7)
			}
			sc := make([]float32, (K/G)*N)
			for i := range sc {
				sc[i] = 0.03 + float32((i+seed)%5)*0.01
			}
			return w, sc
		}
		w1, sc1 := makeLinearWeights(1)
		w2, sc2 := makeLinearWeights(2)

		builder := b.Builder("shared_linear")
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		addLin := func(w []int8, sc []float32) compute.Value {
			wC, _ := fn.Constant(w, K, N)
			scC, _ := fn.Constant(sc, K/G, N)
			y, dErr := fn.FusedQuantizedDense(xParam, wC, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     scC,
					BlockAxis: 0,
					BlockSize: G,
				},
				QuantizedMatmul: true,
				WeightLayout:    compute.DenseLayoutInputOutputs,
			})
			if dErr != nil {
				t.Fatal(dErr)
			}
			return y
		}
		y1 := addLin(w1, sc1)
		y2 := addLin(w2, sc2)
		if err := fn.Return([]compute.Value{y1, y2}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		var wg sync.WaitGroup
		for range 8 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
				outs, exErr := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
				if exErr != nil {
					t.Errorf("Execute: %+v", exErr)
					return
				}
				for _, o := range outs {
					o.Finalize()
				}
			}()
		}
		wg.Wait()
	})
}

func TestQuantizedCacheOption(t *testing.T) {
	const M, K, N = 8, 64, 32
	wBytes := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ4_0, 7)
	bpr := (K / compute.GGMLQ4_0.ValuesPerBlock()) * compute.GGMLQ4_0.BytesPerBlock()
	xData := make([]float32, M*K)
	for i := range xData {
		xData[i] = float32(((i*13+3)%19)-9) * 0.1
	}

	runWithConfig := func(t *testing.T, cfgStr string, wantPolicy gobackend.QuantizedCachePolicy, wantCached bool) []float32 {
		t.Helper()
		bRaw, err := gobackend.New(cfgStr)
		if err != nil {
			t.Fatalf("gobackend.New(%q): %+v", cfgStr, err)
		}
		defer bRaw.Finalize()
		be := bRaw.(*gobackend.Backend)
		if be.QuantizedCache != wantPolicy {
			t.Fatalf("config %q: got QuantizedCache=%v, want %v", cfgStr, be.QuantizedCache, wantPolicy)
		}

		builder := bRaw.Builder("qcache_" + cfgStr)
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		wConst, err := fn.Constant(wBytes, N, bpr)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_0},
			QuantizedMatmul:    true,
			WeightLayout:       compute.DenseLayoutOutputsInput,
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		qdNode := y.(*gobackend.Node)
		qdData := qdNode.Data.(*nodeFusedQuantizedDense)
		if (qdData.wConstantData != nil) != wantCached {
			t.Fatalf("config %q after Compile: got wConstantData!=nil == %v, want %v", cfgStr, qdData.wConstantData != nil, wantCached)
		}

		// Run 8 concurrent executions to verify cold-start caching race safety when wantCached==true.
		var wg sync.WaitGroup
		results := make([][]float32, 8)
		for g := range 8 {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				xBuf, _ := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
				outs, exErr := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
				if exErr != nil {
					t.Errorf("Execute: %+v", exErr)
					return
				}
				defer outs[0].Finalize()
				res := make([]float32, M*N)
				_ = outs[0].ToFlatData(res)
				results[idx] = res
			}(g)
		}
		wg.Wait()

		if gotCached := qdData.IsInputCached(1); gotCached != wantCached {
			t.Fatalf("config %q after Execute: IsInputCached(1)=%v, want %v", cfgStr, gotCached, wantCached)
		}
		for g := 1; g < 8; g++ {
			if ok, diff := testutil.IsInDelta(results[0], results[g], 1e-6); !ok {
				t.Fatalf("config %q goroutine %d mismatch:\n%s", cfgStr, g, diff)
			}
		}
		return results[0]
	}

	gotNever := runWithConfig(t, "quantized_cache=never", gobackend.QuantizedCacheNever, false)
	for _, tc := range []struct {
		cfg        string
		wantPolicy gobackend.QuantizedCachePolicy
		wantCached bool
	}{
		{"", gobackend.QuantizedCacheBalanced, true},
		{"quantized_cache=balanced", gobackend.QuantizedCacheBalanced, true},
		{"quantized_cache", gobackend.QuantizedCacheAlways, true},
		{"quantized_cache=always", gobackend.QuantizedCacheAlways, true},
		{"quantized_cache=true", gobackend.QuantizedCacheAlways, true},
		{"quantized_cache=1", gobackend.QuantizedCacheAlways, true},
		{"quantized_cache=none", gobackend.QuantizedCacheNever, false},
		{"quantized_cache=false", gobackend.QuantizedCacheNever, false},
		{"quantized_cache=0", gobackend.QuantizedCacheNever, false},
	} {
		got := runWithConfig(t, tc.cfg, tc.wantPolicy, tc.wantCached)
		if ok, diff := testutil.IsInDelta(gotNever, got, 1e-6); !ok {
			t.Fatalf("never vs %q mismatch:\n%s", tc.cfg, diff)
		}
	}
}

func TestQuantizedFloatChunkedMatmul(t *testing.T) {
	bRaw, err := gobackend.New("")
	if err != nil {
		t.Fatal(err)
	}
	defer bRaw.Finalize()
	be := bRaw.(*gobackend.Backend)

	for _, M := range []int{1, 37} {
		const K, N = 64, 100 // 64*100 = 6400 > maxScratchFloats(256), forcing multi-chunk N and M!
		xData := make([]float32, M*K)
		for i := range xData {
			xData[i] = float32(((i*13+5)%23)-11) * 0.05
		}
		biasData := make([]float32, N)
		for i := range biasData {
			biasData[i] = float32((i%9)-4) * 0.1
		}

		// 1. QuantGGML (Q4_0) single-chunk vs multi-chunk (maxScratchFloats=256)
		wGGML := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ4_0, 11)
		bpr := (K / compute.GGMLQ4_0.ValuesPerBlock()) * compute.GGMLQ4_0.BytesPerBlock()
		dataGGML := &nodeFusedQuantizedDense{
			weightScheme:   compute.QuantGGML,
			weightGGMLType: compute.GGMLQ4_0,
			weightLayout:   compute.DenseLayoutOutputsInput,
			activation:     compute.ActivationConfig{Type: compute.ActivationGelu},
		}
		outSingle := make([]float32, M*N)
		outChunked := make([]float32, M*N)
		actSingle, err := execQuantizedDenseGGMLFloatMatmul(be, dataGGML, xData, wGGML, biasData, outSingle, M, K, N, bpr, compute.GGMLQ4_0, 0)
		if err != nil || !actSingle {
			t.Fatalf("M=%d single GGML float matmul: act=%v, err=%+v", M, actSingle, err)
		}
		actChunked, err := execQuantizedDenseGGMLFloatMatmul(be, dataGGML, xData, wGGML, biasData, outChunked, M, K, N, bpr, compute.GGMLQ4_0, 256)
		if err != nil || !actChunked {
			t.Fatalf("M=%d chunked GGML float matmul: act=%v, err=%+v", M, actChunked, err)
		}
		if ok, diff := testutil.IsInDelta(outSingle, outChunked, 1e-3); !ok {
			t.Fatalf("M=%d GGML single vs chunked mismatch:\n%s", M, diff)
		}

		// 2. QuantLinear (Int4, InputOutputs & OutputsInput), QuantNF4, and QuantFP4 single vs multi-chunk
		for _, layout := range []compute.DenseLayout{compute.DenseLayoutInputOutputs, compute.DenseLayoutOutputsInput} {
			for _, scheme := range []compute.QuantizationScheme{compute.QuantLinear, compute.QuantNF4, compute.QuantFP4} {
				var d0, d1, blockAxis int
				if layout == compute.DenseLayoutInputOutputs {
					d0, d1, blockAxis = K, N, 0
				} else {
					d0, d1, blockAxis = N, K, 1
				}
				const G = 16
				dt := dtypes.Int4
				if scheme == compute.QuantNF4 || scheme == compute.QuantFP4 {
					dt = dtypes.Uint4
				}
				packedBytes := make([]byte, (d0*d1+1)/2)
				for i := range packedBytes {
					packedBytes[i] = byte((i*37 + 19) & 0xFF)
				}
				wBuf := gobackend.NewBuffer(shapes.Make(dt, d0, d1))
				copy(wBuf.Flat.([]byte), packedBytes)

				var sShape shapes.Shape
				if layout == compute.DenseLayoutInputOutputs {
					sShape = shapes.Make(dtypes.Float32, K/G, N)
				} else {
					sShape = shapes.Make(dtypes.Float32, N, K/G)
				}
				scales := make([]float32, sShape.Size())
				for i := range scales {
					scales[i] = 0.02 + float32(i%7)*0.01
				}
				var zps []float32
				var zpShape shapes.Shape
				if scheme == compute.QuantLinear {
					zpShape = sShape
					zps = make([]float32, zpShape.Size())
					for i := range zps {
						zps[i] = float32((i % 5) - 2)
					}
				}
				info, err := shapeinference.FusedQuantizedDenseWithInfo(
					shapes.Make(dtypes.Float32, M, K),
					wBuf.RawShape,
					shapes.Make(dtypes.Float32, N),
					shapeinference.QuantizedDenseConfigShapes{
						WeightQuantization: &shapeinference.QuantizationShapes{
							Scheme:         scheme,
							Scale:          sShape,
							ZeroPoint:      zpShape,
							BlockAxis:      blockAxis,
							BlockSize:      G,
							QuantizedDType: dt,
						},
						Activation:   compute.ActivationConfig{Type: compute.ActivationGelu},
						WeightLayout: layout,
					},
				)
				if err != nil {
					t.Fatal(err)
				}
				nd := &nodeFusedQuantizedDense{
					weightScheme: scheme,
					weightDType:  dt,
					weightLayout: layout,
					activation:   compute.ActivationConfig{Type: compute.ActivationGelu},
					info:         info,
				}
				linSingle := make([]float32, M*N)
				linChunked := make([]float32, M*N)
				if _, err := execQuantizedDenseLinearOrNF4FloatMatmul(be, nd, xData, wBuf, nil, scales, zps, biasData, linSingle, M, K, N, 0); err != nil {
					t.Fatal(err)
				}
				if _, err := execQuantizedDenseLinearOrNF4FloatMatmul(be, nd, xData, wBuf, nil, scales, zps, biasData, linChunked, M, K, N, 256); err != nil {
					t.Fatal(err)
				}
				if ok, diff := testutil.IsInDelta(linSingle, linChunked, 1e-3); !ok {
					t.Fatalf("M=%d layout=%v scheme=%v single vs chunked mismatch:\n%s", M, layout, scheme, diff)
				}

				// 3. VJP chunked vs single-chunk
				if M >= 2 {
					dZ := make([]float32, M*N)
					for i := range dZ {
						dZ[i] = float32(((i*7+3)%19)-9) * 0.04
					}
					dxSingle := make([]float32, M*K)
					dxChunked := make([]float32, M*K)
					sL := info.WeightScaleLayout
					zpL := info.WeightZeroPointLayout
					if layout == compute.DenseLayoutInputOutputs {
						if err := execQuantizedVJPInputOutputsMatmul(be, dZ, dxSingle, M, K, N, 0, func(k0, k1 int, dst []float32) {
							dequantLinearOrNF4RowsChunk(be, scheme, wBuf, wBuf.RawShape.DType, nil, scales, zps, k0, k1, N, sL, zpL, dst)
						}); err != nil {
							t.Fatal(err)
						}
						if err := execQuantizedVJPInputOutputsMatmul(be, dZ, dxChunked, M, K, N, 256, func(k0, k1 int, dst []float32) {
							dequantLinearOrNF4RowsChunk(be, scheme, wBuf, wBuf.RawShape.DType, nil, scales, zps, k0, k1, N, sL, zpL, dst)
						}); err != nil {
							t.Fatal(err)
						}
					} else {
						if err := execQuantizedVJPOutputsInputMatmul(be, dZ, dxSingle, M, K, N, 0, func(n0, n1 int, dst []float32) {
							dequantLinearOrNF4RowsChunk(be, scheme, wBuf, wBuf.RawShape.DType, nil, scales, zps, n0, n1, K, sL, zpL, dst)
						}); err != nil {
							t.Fatal(err)
						}
						if err := execQuantizedVJPOutputsInputMatmul(be, dZ, dxChunked, M, K, N, 256, func(n0, n1 int, dst []float32) {
							dequantLinearOrNF4RowsChunk(be, scheme, wBuf, wBuf.RawShape.DType, nil, scales, zps, n0, n1, K, sL, zpL, dst)
						}); err != nil {
							t.Fatal(err)
						}
					}
					if ok, diff := testutil.IsInDelta(dxSingle, dxChunked, 1e-3); !ok {
						t.Fatalf("VJP M=%d layout=%v scheme=%v single vs chunked mismatch:\n%s", M, layout, scheme, diff)
					}
				}
			}
		}
	}
}

func TestQuantizedFloatModeACacheAndDynamic(t *testing.T) {
	const kQ4K, N = 256, 48
	wQ4K := makeTestGGMLWeightMatrix(N, kQ4K, compute.GGMLQ4_K, 23)
	bpr := (kQ4K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()
	biasData := make([]float32, N)
	for i := range biasData {
		biasData[i] = float32((i%7)-3) * 0.05
	}

	runModeA := func(t *testing.T, cfgStr string, batchSizes []int) [][]float32 {
		t.Helper()
		bRaw, err := gobackend.New(cfgStr)
		if err != nil {
			t.Fatal(err)
		}
		defer bRaw.Finalize()

		builder := bRaw.Builder("modea_" + cfgStr)
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, kQ4K}, []string{"batch", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		wConst, err := fn.Constant(wQ4K, N, bpr)
		if err != nil {
			t.Fatal(err)
		}
		bConst, err := fn.Constant(biasData, N)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.FusedQuantizedDense(xParam, wConst, bConst, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: compute.GGMLQ4_K},
			QuantizedMatmul:    false,
			Activation:         compute.ActivationConfig{Type: compute.ActivationGelu},
			WeightLayout:       compute.DenseLayoutOutputsInput,
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		outByBatch := make([][]float32, len(batchSizes))
		for bIdx, M := range batchSizes {
			xData := make([]float32, M*kQ4K)
			for i := range xData {
				xData[i] = float32(((i*17+3)%29)-14) * 0.03
			}

			// Execute concurrently on cold start + warm path across changing dynamic M.
			var wg sync.WaitGroup
			results := make([][]float32, 6)
			for g := range 6 {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					xBuf, _ := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, kQ4K))
					outs, exErr := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
					if exErr != nil {
						t.Errorf("Execute: %+v", exErr)
						return
					}
					defer outs[0].Finalize()
					res := make([]float32, M*N)
					_ = outs[0].ToFlatData(res)
					results[idx] = res
				}(g)
			}
			wg.Wait()
			// Concurrent executions may dynamically switch between LargeMatMul and SmallMatMul
			// (or SME and NEON) as NumLiveExecutions changes EffectiveParallelism(), shifting
			// FP32 FMA accumulation order over K=256 by a few ULPs (~3e-5 at magnitude ~50).
			for g := 1; g < 6; g++ {
				if ok, diff := testutil.IsInDelta(results[0], results[g], 1e-3); !ok {
					t.Fatalf("cfg=%q M=%d goroutine %d mismatch:\n%s", cfgStr, M, g, diff)
				}
			}
			outByBatch[bIdx] = results[0]
		}
		return outByBatch
	}

	batchSizes := []int{1, 19, 64}
	off := runModeA(t, "quantized_cache=never", batchSizes)
	bal := runModeA(t, "quantized_cache=balanced", batchSizes)
	on := runModeA(t, "quantized_cache=always", batchSizes)
	for i, M := range batchSizes {
		if ok, diff := testutil.IsInDelta(off[i], bal[i], 1e-3); !ok {
			t.Fatalf("Mode A M=%d never vs balanced mismatch:\n%s", M, diff)
		}
		if ok, diff := testutil.IsInDelta(off[i], on[i], 1e-3); !ok {
			t.Fatalf("Mode A M=%d never vs always mismatch:\n%s", M, diff)
		}
	}
}

func TestQuantizedCacheBalancedPolicy(t *testing.T) {
	checkGGML := func(t *testing.T, cfg string, wType compute.GGMLQuantType, K, N int, quantMatmul, donate bool, wantCached, wantRawReleased bool) {
		t.Helper()
		bRaw, err := gobackend.New(cfg)
		if err != nil {
			t.Fatalf("gobackend.New(%q): %+v", cfg, err)
		}
		defer bRaw.Finalize()

		bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
		wBytes := makeTestGGMLWeightMatrix(N, K, wType, 5)
		wBuf, err := bRaw.BufferFromFlatData(0, wBytes, shapes.Make(dtypes.Uint8, N, bpr))
		if err != nil {
			t.Fatal(err)
		}
		if !donate {
			defer wBuf.Finalize()
		}

		builder := bRaw.Builder("balanced_check")
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 2, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		wConst, err := fn.ConstantFromBuffer(wBuf, donate)
		if err != nil {
			t.Fatal(err)
		}
		wCD := wConst.(*gobackend.Node).Data.(*gobackend.ConstantData)
		y, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
			QuantizedMatmul:    quantMatmul,
			WeightLayout:       compute.DenseLayoutOutputsInput,
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		qdData := y.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
		if got := qdData.weightIsCached(); got != wantCached {
			t.Fatalf("cfg=%q type=%s K=%d N=%d qmm=%v donate=%v: weightIsCached=%v, want %v",
				cfg, wType, K, N, quantMatmul, donate, got, wantCached)
		}

		xData := make([]float32, 2*K)
		for i := range xData {
			xData[i] = float32((i%11)-5) * 0.05
		}
		xBuf, err := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 2, K))
		if err != nil {
			t.Fatal(err)
		}
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		outs[0].Finalize()

		if got := qdData.IsInputCached(1); got != wantCached {
			t.Fatalf("cfg=%q type=%s: IsInputCached(1)=%v, want %v", cfg, wType, got, wantCached)
		}
		gotRawReleased := wCD.Buffer() == nil
		if gotRawReleased != wantRawReleased {
			t.Fatalf("cfg=%q type=%s donate=%v: rawReleased=%v, want %v", cfg, wType, donate, gotRawReleased, wantRawReleased)
		}
	}

	t.Run("RatioCap_Q2K_ModeB", func(t *testing.T) {
		// Q2_K in compact Uint4F16 is 2.29x raw:
		// - non-donated (+2.29x extra > 2.0x): skipped in balanced, cached (raw kept) in always.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ2_K, 256, 32, true, false, false, false)
		checkGGML(t, "quantized_cache=always", compute.GGMLQ2_K, 256, 32, true, false, true, false)
		checkGGML(t, "quantized_cache=never", compute.GGMLQ2_K, 256, 32, true, true, false, false)
		// - small donated (+1.29x extra <= 2.0x and <= 4 MiB): cached and raw released in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ2_K, 256, 32, true, true, true, true)
		// - large donated (K=1024, N=8192 -> 6.0 MiB > 4 MiB and +1.29x extra > 0.5x compact threshold): skipped in balanced, cached in always.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ2_K, 1024, 8192, true, true, false, false)
		checkGGML(t, "quantized_cache=always", compute.GGMLQ2_K, 1024, 8192, true, true, true, true)
	})

	t.Run("RatioCap_ModeA_Float32", func(t *testing.T) {
		// Mode A Q4_K (+6.11x extra) exceeds 2.0x ratio: skipped in balanced, cached & raw freed in always.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ4_K, 256, 32, false, true, false, false)
		checkGGML(t, "quantized_cache=always", compute.GGMLQ4_K, 256, 32, false, true, true, true)
		checkGGML(t, "quantized_cache=never", compute.GGMLQ4_K, 256, 32, false, true, false, false)
	})

	t.Run("CompactLargeDonatedVsNonDonated", func(t *testing.T) {
		// Large donated Q8_0 (K=1024, N=4608 -> ~5.0 MiB > 4 MiB) is 1.00x raw in Uint8F16Sym (<= 1.75x):
		// cached and raw released in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ8_0, 1024, 4608, true, true, true, true)
		// Large donated Q4_K (K=1024, N=8192 -> ~5.2 MiB > 4 MiB) is 1.11x raw in Uint4F16 (<= 1.75x):
		// cached and raw released in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ4_K, 1024, 8192, true, true, true, true)
		// Large non-donated Q4_K (e.g. tied token_embd/lm_head, 1.11x raw <= 1.75x):
		// cached (raw kept for gather) in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ4_K, 1024, 8192, true, false, true, false)
		// Large non-donated Q8_0 (1.00x raw <= 1.75x): cached (raw kept) in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ8_0, 1024, 4608, true, false, true, false)
		checkGGML(t, "quantized_cache=never", compute.GGMLQ8_0, 1024, 4608, true, false, false, false)
	})

	t.Run("DonatedVsNonDonated", func(t *testing.T) {
		// Small Q4_0 donated (+0.11x extra): cached and raw released in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ4_0, 64, 32, true, true, true, true)
		// Small Q4_0 non-donated (+1.11x extra <= 2.0x and <= 4 MiB): cached (raw kept) in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ4_0, 64, 32, true, false, true, false)
		// Small Q8_0 non-donated (+1.00x extra <= 2.0x and <= 4 MiB): cached (raw kept) in balanced.
		checkGGML(t, "quantized_cache=balanced", compute.GGMLQ8_0, 64, 32, true, false, true, false)
	})
}

func TestQuantizedCacheQuantLinearAndSupportConstants(t *testing.T) {
	const K, N, G = 64, 32, 32
	packedBytes := make([]byte, (N*K)/2)
	for i := range packedBytes {
		packedBytes[i] = byte((i*37 + 11) & 0xFF)
	}
	scaleF16 := make([]float16.Float16, N*(K/G))
	for i := range scaleF16 {
		scaleF16[i] = float16.FromFloat32(0.02 + float32(i%5)*0.01)
	}
	zpI8 := make([]int8, N*(K/G))
	for i := range zpI8 {
		zpI8[i] = int8((i % 5) - 2)
	}
	biasF16 := make([]float16.Float16, N)
	for i := range biasF16 {
		biasF16[i] = float16.FromFloat32(float32((i%7)-3) * 0.05)
	}

	runTwoGraphs := func(t *testing.T, cfg string, quantMatmul bool) (
		outM1, outM2 []float32,
		wRawFreed, scaleRawFreed, zpRawFreed, biasRawFreed bool,
		wCached, scaleCached, zpCached, biasCached bool,
	) {
		t.Helper()
		bRaw, err := gobackend.New(cfg)
		if err != nil {
			t.Fatalf("gobackend.New(%q): %+v", cfg, err)
		}
		defer bRaw.Finalize()

		wBuf, _ := bRaw.BufferFromFlatData(0, packedBytes, shapes.Make(dtypes.Int4, N, K))
		sBuf, _ := bRaw.BufferFromFlatData(0, scaleF16, shapes.Make(dtypes.Float16, N, K/G))
		zpBuf, _ := bRaw.BufferFromFlatData(0, zpI8, shapes.Make(dtypes.Int8, N, K/G))
		biasBuf, _ := bRaw.BufferFromFlatData(0, biasF16, shapes.Make(dtypes.Float16, N))

		// Graph 1 (static M=4, Float16 x + Float16 bias): creates donated shared constants.
		b1 := bRaw.Builder("g1")
		fn1 := b1.Main()
		x1, _ := fn1.Parameter("x", shapes.Make(dtypes.Float16, 4, K), nil)
		wC1, err := fn1.ConstantFromBuffer(wBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		sC1, err := fn1.ConstantFromBuffer(sBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		zpC1, err := fn1.ConstantFromBuffer(zpBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		biasC1, err := fn1.ConstantFromBuffer(biasBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		qCfg1 := compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:         compute.QuantLinear,
				Scale:          sC1,
				ZeroPoint:      zpC1,
				BlockAxis:      1,
				BlockSize:      G,
				QuantizedDType: dtypes.Int4,
			},
			QuantizedMatmul: quantMatmul,
			WeightLayout:    compute.DenseLayoutOutputsInput,
		}
		y1, err := fn1.FusedQuantizedDense(x1, wC1, biasC1, qCfg1)
		if err != nil {
			t.Fatal(err)
		}
		_ = fn1.Return([]compute.Value{y1}, nil)
		exec1, err := b1.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec1.Finalize()

		makeXF16 := func(M int) []float16.Float16 {
			x := make([]float16.Float16, M*K)
			for i := range x {
				x[i] = float16.FromFloat32(float32(((i*13 + 7) % 19) - 9) * 0.04)
			}
			return x
		}
		readOutF32 := func(buf compute.Buffer, n int) []float32 {
			f16 := make([]float16.Float16, n)
			_ = buf.ToFlatData(f16)
			out := make([]float32, n)
			for i, v := range f16 {
				out[i] = v.Float32()
			}
			return out
		}

		// Execute Graph 1 concurrently on cold start.
		x1Data := makeXF16(4)
		var wg sync.WaitGroup
		res1 := make([][]float32, 6)
		for g := range 6 {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				xb, _ := bRaw.BufferFromFlatData(0, x1Data, shapes.Make(dtypes.Float16, 4, K))
				outs, exErr := exec1.Execute([]compute.Buffer{xb}, []bool{true}, 0)
				if exErr != nil {
					t.Errorf("exec1: %+v", exErr)
					return
				}
				defer outs[0].Finalize()
				res1[idx] = readOutF32(outs[0], 4*N)
			}(g)
		}
		wg.Wait()
		for g := 1; g < 6; g++ {
			if ok, diff := testutil.IsInDelta(res1[0], res1[g], 1e-3); !ok {
				t.Fatalf("cfg=%q g1 goroutine %d mismatch:\n%s", cfg, g, diff)
			}
		}

		qd1 := y1.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
		wCD := wC1.(*gobackend.Node).Data.(*gobackend.ConstantData)
		sCD := sC1.(*gobackend.Node).Data.(*gobackend.ConstantData)
		zpCD := zpC1.(*gobackend.Node).Data.(*gobackend.ConstantData)
		biasCD := biasC1.(*gobackend.Node).Data.(*gobackend.ConstantData)

		wCached = qd1.IsInputCached(1)
		scaleCached = qd1.IsInputCached(qd1.wScaleIdx)
		zpCached = qd1.IsInputCached(qd1.wZPIdx)
		biasCached = qd1.IsInputCached(qd1.biasIdx)
		wRawFreed = wCD.Buffer() == nil
		scaleRawFreed = sCD.Buffer() == nil
		zpRawFreed = zpCD.Buffer() == nil
		biasRawFreed = biasCD.Buffer() == nil

		// Graph 2 (different static M=9): shares the EXACT SAME donated constants across graphs!
		b2 := bRaw.Builder("g2")
		fn2 := b2.Main()
		x2, _ := fn2.Parameter("x", shapes.Make(dtypes.Float16, 9, K), nil)
		qCfg2 := compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:         compute.QuantLinear,
				Scale:          sC1,
				ZeroPoint:      zpC1,
				BlockAxis:      1,
				BlockSize:      G,
				QuantizedDType: dtypes.Int4,
			},
			QuantizedMatmul: quantMatmul,
			WeightLayout:    compute.DenseLayoutOutputsInput,
		}
		y2, err := fn2.FusedQuantizedDense(x2, wC1, biasC1, qCfg2)
		if err != nil {
			t.Fatal(err)
		}
		_ = fn2.Return([]compute.Value{y2}, nil)
		exec2, err := b2.Compile()
		if err != nil {
			t.Fatalf("cfg=%q g2 Compile failed (cross-graph shared constant reuse): %+v", cfg, err)
		}
		defer exec2.Finalize()

		x2Buf, _ := bRaw.BufferFromFlatData(0, makeXF16(9), shapes.Make(dtypes.Float16, 9, K))
		outs2, err := exec2.Execute([]compute.Buffer{x2Buf}, []bool{true}, 0)
		if err != nil {
			t.Fatalf("cfg=%q g2 Execute failed: %+v", cfg, err)
		}
		defer outs2[0].Finalize()
		out2 := readOutF32(outs2[0], 9*N)

		return res1[0], out2, wRawFreed, scaleRawFreed, zpRawFreed, biasRawFreed, wCached, scaleCached, zpCached, biasCached
	}

	t.Run("QuantLinear_ModeB2_BalancedAndAlways_CrossGraph", func(t *testing.T) {
		neverM1, neverM2, wF, sF, zpF, bF, wC, sC, zpC, bC := runTwoGraphs(t, "quantized_cache=never", true)
		if wC || sC || zpC || bC || wF || sF || zpF || bF {
			t.Fatalf("never: expected nothing cached/freed, got cached=(%v,%v,%v,%v) freed=(%v,%v,%v,%v)",
				wC, sC, zpC, bC, wF, sF, zpF, bF)
		}

		for _, cfg := range []string{"quantized_cache=balanced", "quantized_cache=always"} {
			m1, m2, wF, sF, zpF, bF, wC, sC, zpC, bC := runTwoGraphs(t, cfg, true)
			if !wC || !sC || !zpC || !bC || !wF || !sF || !zpF || !bF {
				t.Fatalf("%s: expected weight+scale+zp+bias all cached & raw freed, got cached=(%v,%v,%v,%v) freed=(%v,%v,%v,%v)",
					cfg, wC, sC, zpC, bC, wF, sF, zpF, bF)
			}
			if ok, diff := testutil.IsInDelta(neverM1, m1, 1e-4); !ok {
				t.Fatalf("%s M1 mismatch:\n%s", cfg, diff)
			}
			if ok, diff := testutil.IsInDelta(neverM2, m2, 1e-4); !ok {
				t.Fatalf("%s M2 cross-graph mismatch:\n%s", cfg, diff)
			}
		}
	})

	t.Run("QuantLinear_ModeA_BalancedSkipsWeightCachesF16Support_AlwaysCachesAll", func(t *testing.T) {
		neverM1, neverM2, _, _, _, _, _, _, _, _ := runTwoGraphs(t, "quantized_cache=never", false)

		// Under balanced: Mode A weight (Float32 = +6x extra) and Int8->F32 zp (+3x extra) stay uncached,
		// while Float16 scale and Float16 bias (+1x extra) ARE cached & their donated raw buffers freed!
		balM1, balM2, wF, sF, zpF, bF, wC, sC, zpC, bC := runTwoGraphs(t, "quantized_cache=balanced", false)
		if wC || wF || zpC || zpF || !sC || !sF || !bC || !bF {
			t.Fatalf("Mode A balanced: expected w/zp uncached and f16 scale/bias cached+freed, got cached=(%v,%v,%v,%v) freed=(%v,%v,%v,%v)",
				wC, sC, zpC, bC, wF, sF, zpF, bF)
		}
		if ok, diff := testutil.IsInDelta(neverM1, balM1, 1e-3); !ok {
			t.Fatalf("Mode A balanced M1 mismatch:\n%s", diff)
		}
		if ok, diff := testutil.IsInDelta(neverM2, balM2, 1e-3); !ok {
			t.Fatalf("Mode A balanced M2 mismatch:\n%s", diff)
		}

		// Under always: Mode A weight, baked scale & zp, and f16 bias ALL cache, release raw, and share across graphs!
		allM1, allM2, wF, sF, zpF, bF, wC, sC, zpC, bC := runTwoGraphs(t, "quantized_cache=always", false)
		if !wC || !sC || !zpC || !bC || !wF || !sF || !zpF || !bF {
			t.Fatalf("Mode A always: expected all cached & raw freed, got cached=(%v,%v,%v,%v) freed=(%v,%v,%v,%v)",
				wC, sC, zpC, bC, wF, sF, zpF, bF)
		}
		if ok, diff := testutil.IsInDelta(neverM1, allM1, 1e-3); !ok {
			t.Fatalf("Mode A always M1 mismatch:\n%s", diff)
		}
		if ok, diff := testutil.IsInDelta(neverM2, allM2, 1e-3); !ok {
			t.Fatalf("Mode A always M2 cross-graph mismatch:\n%s", diff)
		}
	})

	t.Run("QuantLinear_PerGraphScalarZP_CrossGraph", func(t *testing.T) {
		// Regression test: two separate graphs (e.g. prefill & decode) sharing a donated
		// packed Uint4 weight + Float16 scale, each constructing a fresh per-graph scalar
		// zero-point Constant(uint8(8)), must produce identical ConstantIdentitySignature.
		bRaw, err := gobackend.New("quantized_cache=balanced")
		if err != nil {
			t.Fatalf("gobackend.New failed: %+v", err)
		}
		defer bRaw.Finalize()

		const (
			K2     = 128
			N2     = 64
			groupK = 32
		)
		wPacked := make([]uint8, N2*(K2/2))
		for i := range wPacked {
			wPacked[i] = uint8(((i*7 + 3) & 0x0F) | (((i*11 + 5) & 0x0F) << 4))
		}
		wBuf, _ := bRaw.BufferFromFlatData(0, wPacked, shapes.Make(dtypes.Uint8, N2, K2/2))
		sData := make([]float16.Float16, N2*(K2/groupK))
		for i := range sData {
			sData[i] = float16.FromFloat32(0.05)
		}
		sBuf, _ := bRaw.BufferFromFlatData(0, sData, shapes.Make(dtypes.Float16, N2, K2/groupK))

		var wShared, sShared compute.Value
		var execs []compute.Executable
		defer func() {
			for _, ex := range execs {
				ex.Finalize()
			}
		}()
		compileAndRun := func(M int) []float32 {
			bldr := bRaw.Builder(fmt.Sprintf("scalar_zp_M%d", M))
			fn := bldr.Main()
			px, _ := fn.Parameter("x", shapes.Make(dtypes.Float16, M, K2), nil)
			if wShared == nil {
				wShared, err = fn.ConstantFromBuffer(wBuf, true)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(w): %+v", err)
				}
				sShared, err = fn.ConstantFromBuffer(sBuf, true)
				if err != nil {
					t.Fatalf("ConstantFromBuffer(s): %+v", err)
				}
			}
			cwBit, _ := fn.Bitcast(wShared, dtypes.Uint4)
			cw, _ := fn.Reshape(cwBit, N2, K2)
			// Fresh per-graph scalar constant (distinct *ConstantData pointer each time).
			czp, _ := fn.Constant([]uint8{8})
			out, err := fn.FusedQuantizedDense(px, cw, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     sShared,
					ZeroPoint: czp,
					BlockAxis: 1,
					BlockSize: groupK,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
			})
			if err != nil {
				t.Fatalf("M=%d FusedQuantizedDense: %+v", M, err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := bldr.Compile()
			if err != nil {
				t.Fatalf("M=%d Compile failed: %+v", M, err)
			}
			execs = append(execs, exec)

			xData := make([]float16.Float16, M*K2)
			for i := range xData {
				xData[i] = float16.FromFloat32(float32((i%11)-5) * 0.1)
			}
			xb, _ := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float16, M, K2))
			outs, err := exec.Execute([]compute.Buffer{xb}, []bool{true}, 0)
			if err != nil {
				t.Fatalf("M=%d Execute: %+v", M, err)
			}
			defer outs[0].Finalize()
			f16Out := make([]float16.Float16, M*N2)
			_ = outs[0].ToFlatData(f16Out)
			res := make([]float32, len(f16Out))
			for i, v := range f16Out {
				res[i] = v.Float32()
			}
			return res
		}

		outPrefill := compileAndRun(4)
		outDecode := compileAndRun(1)
		if ok, diff := testutil.IsInDelta(outPrefill[:N2], outDecode, 1e-2); !ok {
			t.Fatalf("prefill row 0 vs decode mismatch:\n%s", diff)
		}
	})

	t.Run("QuantLinear_ModeB1_NoWeightCacheAndNoF32ScaleCache", func(t *testing.T) {
		bRaw, err := gobackend.New("quantized_cache=always")
		if err != nil {
			t.Fatal(err)
		}
		defer bRaw.Finalize()

		wI8 := make([]int8, K*N)
		for i := range wI8 {
			wI8[i] = int8((i % 15) - 7)
		}
		wScaleF32 := make([]float32, N)
		for i := range wScaleF32 {
			wScaleF32[i] = 0.05
		}
		xScaleF16 := []float16.Float16{float16.FromFloat32(0.1)}

		wBuf, _ := bRaw.BufferFromFlatData(0, wI8, shapes.Make(dtypes.Int8, K, N))
		wsBuf, _ := bRaw.BufferFromFlatData(0, wScaleF32, shapes.Make(dtypes.Float32, 1, N))
		xsBuf, _ := bRaw.BufferFromFlatData(0, xScaleF16, shapes.Make(dtypes.Float16, 1))
		bBuf, _ := bRaw.BufferFromFlatData(0, biasF16, shapes.Make(dtypes.Float16, N))

		builder := bRaw.Builder("b1")
		fn := builder.Main()
		xParam, _ := fn.Parameter("x", shapes.Make(dtypes.Int8, 2, K), nil)
		wC, _ := fn.ConstantFromBuffer(wBuf, true)
		wsC, _ := fn.ConstantFromBuffer(wsBuf, true)
		xsC, _ := fn.ConstantFromBuffer(xsBuf, true)
		bC, _ := fn.ConstantFromBuffer(bBuf, true)

		y, err := fn.FusedQuantizedDense(xParam, wC, bC, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:         compute.QuantLinear,
				Scale:          wsC,
				QuantizedDType: dtypes.Int8,
			},
			XQuantization: &compute.Quantization{
				Scheme:         compute.QuantLinear,
				Scale:          xsC,
				QuantizedDType: dtypes.Int8,
			},
			WeightLayout: compute.DenseLayoutInputOutputs,
		})
		if err != nil {
			t.Fatal(err)
		}
		_ = fn.Return([]compute.Value{y}, nil)
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		xData := make([]int8, 2*K)
		for i := range xData {
			xData[i] = int8((i % 9) - 4)
		}
		xBuf, _ := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Int8, 2, K))
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
		if err != nil {
			t.Fatal(err)
		}
		outs[0].Finalize()

		qd := y.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
		if !qd.IsInputCached(1) {
			t.Errorf("Mode B1: weight should be repacked and cached into K4 pre-quantized panel")
		}
		if !qd.IsInputCached(qd.wScaleIdx) {
			t.Errorf("Mode B1: wScale should be baked into cached K4 pre-quantized panel")
		}
		if !qd.IsInputCached(qd.xScaleIdx) || !qd.IsInputCached(qd.biasIdx) {
			t.Errorf("Mode B1: Float16 xScale and bias should be cached, got xScale=%v bias=%v",
				qd.IsInputCached(qd.xScaleIdx), qd.IsInputCached(qd.biasIdx))
		}
		if wC.(*gobackend.Node).Data.(*gobackend.ConstantData).Buffer() != nil {
			t.Errorf("Mode B1: donated weight raw buffer should be released after panel caching")
		}
		if wsC.(*gobackend.Node).Data.(*gobackend.ConstantData).Buffer() != nil {
			t.Errorf("Mode B1: donated wScale raw buffer should be released after baking into panel")
		}
		if bC.(*gobackend.Node).Data.(*gobackend.ConstantData).Buffer() != nil {
			t.Errorf("Mode B1: donated Float16 bias raw buffer should be released after caching")
		}
	})
}

// TestFusedMultiQuantizedDenseSiblingFusion verifies compile-time sibling fusion for
// OpTypeFusedQuantizedDense across mixed activations (e.g., gate+SiLU & up), mixed GGML
// formats with identical activation quantization keys, optional biases, donated raw buffer
// release under balanced caching, dynamic batch sizes (M=1/4 single-wave vs M=16 prefill),
// uncached fallback (quantized_cache=never), and Float16/BFloat16 inputs.
func TestFusedMultiQuantizedDenseSiblingFusion(t *testing.T) {
	type sibSpec struct {
		N       int
		wType   compute.GGMLQuantType
		hasBias bool
		act     compute.ActivationType
		postAct bool // fuse via trailing FusedActivation node (mirrors SwiGLU gate)
		seed    int
	}
	cases := []struct {
		name     string
		cfg      string
		K        int
		dtype    dtypes.DType
		siblings []sibSpec
		ms       []int
	}{
		{
			name:  "SwiGLU_Q4K_Q5K_Balanced_F32",
			cfg:   "quantized_cache=balanced",
			K:     256,
			dtype: dtypes.Float32,
			siblings: []sibSpec{
				{N: 192, wType: compute.GGMLQ4_K, hasBias: false, postAct: true, act: compute.ActivationSilu, seed: 11},
				{N: 160, wType: compute.GGMLQ5_K, hasBias: true, act: compute.ActivationNone, seed: 22},
			},
			ms: []int{1, 4, 16},
		},
		{
			name:  "InProj_Q40_Q50_Q80_Balanced_F32",
			cfg:   "quantized_cache=balanced",
			K:     256,
			dtype: dtypes.Float32,
			siblings: []sibSpec{
				{N: 160, wType: compute.GGMLQ4_0, hasBias: true, act: compute.ActivationNone, seed: 31},
				{N: 96, wType: compute.GGMLQ5_0, hasBias: false, act: compute.ActivationGelu, seed: 32},
				{N: 32, wType: compute.GGMLQ8_0, hasBias: true, act: compute.ActivationNone, seed: 33},
				{N: 19, wType: compute.GGMLQ8_0, hasBias: false, act: compute.ActivationNone, seed: 34},
			},
			ms: []int{1, 5, 16},
		},
		{
			name:  "SwiGLU_Q4K_Uncached_Never_F32",
			cfg:   "quantized_cache=never",
			K:     256,
			dtype: dtypes.Float32,
			siblings: []sibSpec{
				{N: 96, wType: compute.GGMLQ4_K, hasBias: true, act: compute.ActivationSilu, seed: 41},
				{N: 80, wType: compute.GGMLQ4_K, hasBias: false, act: compute.ActivationNone, seed: 42},
			},
			ms: []int{1, 12},
		},
		{
			name:  "Q80_Balanced_Float16",
			cfg:   "quantized_cache=balanced",
			K:     256,
			dtype: dtypes.Float16,
			siblings: []sibSpec{
				{N: 96, wType: compute.GGMLQ8_0, hasBias: true, act: compute.ActivationSilu, seed: 51},
				{N: 64, wType: compute.GGMLQ8_0, hasBias: false, act: compute.ActivationNone, seed: 52},
			},
			ms: []int{1, 10},
		},
		{
			name:  "Q80_Balanced_BFloat16",
			cfg:   "quantized_cache=balanced",
			K:     256,
			dtype: dtypes.BFloat16,
			siblings: []sibSpec{
				{N: 96, wType: compute.GGMLQ8_0, hasBias: false, act: compute.ActivationNone, seed: 61},
				{N: 64, wType: compute.GGMLQ8_0, hasBias: true, act: compute.ActivationSilu, seed: 62},
			},
			ms: []int{1, 10},
		},
	}

	makeTypedX := func(vals []float32, dt dtypes.DType) any {
		switch dt {
		case dtypes.Float32:
			return vals
		case dtypes.Float16:
			out := make([]float16.Float16, len(vals))
			for i, v := range vals {
				out[i] = float16.FromFloat32(v)
			}
			return out
		case dtypes.BFloat16:
			out := make([]bfloat16.BFloat16, len(vals))
			for i, v := range vals {
				out[i] = bfloat16.FromFloat32(v)
			}
			return out
		default:
			panic(dt)
		}
	}
	readAsF32 := func(t *testing.T, buf compute.Buffer, n int) []float32 {
		t.Helper()
		dt := buf.(*gobackend.Buffer).RawShape.DType
		switch dt {
		case dtypes.Float32:
			out := make([]float32, n)
			if err := buf.ToFlatData(out); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			return out
		case dtypes.Float16:
			raw := make([]float16.Float16, n)
			if err := buf.ToFlatData(raw); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			out := make([]float32, n)
			for i, v := range raw {
				out[i] = v.Float32()
			}
			return out
		case dtypes.BFloat16:
			raw := make([]bfloat16.BFloat16, n)
			if err := buf.ToFlatData(raw); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			out := make([]float32, n)
			for i, v := range raw {
				out[i] = v.Float32()
			}
			return out
		default:
			t.Fatalf("unexpected dtype %s", dt)
			return nil
		}
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bRaw, err := gobackend.New(tc.cfg)
			if err != nil {
				t.Fatalf("gobackend.New(%q): %+v", tc.cfg, err)
			}
			defer bRaw.Finalize()

			wRawSlices := make([][]uint8, len(tc.siblings))
			biasSlices := make([][]float32, len(tc.siblings))
			for i, s := range tc.siblings {
				wRawSlices[i] = makeTestGGMLWeightMatrix(s.N, tc.K, s.wType, s.seed)
				if s.hasBias {
					biasSlices[i] = make([]float32, s.N)
					for j := range biasSlices[i] {
						biasSlices[i][j] = float32((j%11)-5) * 0.03
					}
				}
			}

			// Build fused graph (all siblings share xParam).
			builder := bRaw.Builder(tc.name)
			fn := builder.Main()
			xParam, err := fn.Parameter("x", shapes.MakeDynamic(tc.dtype, []int{shapes.DynamicDim, tc.K}, []string{"M", ""}), nil)
			if err != nil {
				t.Fatal(err)
			}
			wNodes := make([]*gobackend.Node, len(tc.siblings))
			sibNodes := make([]*gobackend.Node, len(tc.siblings))
			outVals := make([]compute.Value, len(tc.siblings))
			for i, s := range tc.siblings {
				bytesPerRow := (tc.K / s.wType.ValuesPerBlock()) * s.wType.BytesPerBlock()
				wBuf, bErr := bRaw.BufferFromFlatData(0, append([]uint8(nil), wRawSlices[i]...), shapes.Make(dtypes.Uint8, s.N, bytesPerRow))
				if bErr != nil {
					t.Fatal(bErr)
				}
				wConst, cErr := fn.ConstantFromBuffer(wBuf, true)
				if cErr != nil {
					t.Fatal(cErr)
				}
				wNodes[i] = wConst.(*gobackend.Node)

				var biasVal compute.Value
				if s.hasBias {
					bBuf, bErr := bRaw.BufferFromFlatData(0, makeTypedX(biasSlices[i], tc.dtype), shapes.Make(tc.dtype, s.N))
					if bErr != nil {
						t.Fatal(bErr)
					}
					biasVal, cErr = fn.ConstantFromBuffer(bBuf, true)
					if cErr != nil {
						t.Fatal(cErr)
					}
				}

				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:   compute.QuantGGML,
						GGMLType: s.wType,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: true,
				}
				if !s.postAct {
					cfg.Activation = compute.ActivationConfig{Type: s.act}
				}
				y, yErr := fn.FusedQuantizedDense(xParam, wConst, biasVal, cfg)
				if yErr != nil {
					t.Fatal(yErr)
				}
				sibNodes[i] = y.(*gobackend.Node)
				if s.postAct {
					y, yErr = fn.FusedActivation(y, compute.ActivationConfig{Type: s.act})
					if yErr != nil {
						t.Fatal(yErr)
					}
				}
				outVals[i] = y
			}
			if err := fn.Return(outVals, nil); err != nil {
				t.Fatal(err)
			}
			fusedExec, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer fusedExec.Finalize()

			// Verify compile-time sibling fusion created one multi-output leader node.
			var leader *gobackend.Node
			for i, sn := range sibNodes {
				if !sn.IsNodeSelectOutput || len(sn.Inputs) != 1 {
					t.Fatalf("sibling %d was not converted to select-output node", i)
				}
				if i == 0 {
					leader = sn.Inputs[0]
				} else if sn.Inputs[0] != leader {
					t.Fatalf("sibling %d points to different leader than sibling 0", i)
				}
			}
			if leader == nil || leader.OpType != compute.OpTypeFusedQuantizedDense || !leader.IsMultiOutputs() {
				t.Fatalf("expected multi-output OpTypeFusedQuantizedDense leader, got %+v", leader)
			}
			if _, ok := leader.Data.(*nodeFusedMultiQuantizedDense); !ok {
				t.Fatalf("expected leader.Data to be *nodeFusedMultiQuantizedDense, got %T", leader.Data)
			}

			// Build independent single-sibling reference executables (no sibling fusion possible).
			refExecs := make([]compute.Executable, len(tc.siblings))
			for i, s := range tc.siblings {
				rb := bRaw.Builder(fmt.Sprintf("%s_ref_%d", tc.name, i))
				rfn := rb.Main()
				rx, _ := rfn.Parameter("x", shapes.MakeDynamic(tc.dtype, []int{shapes.DynamicDim, tc.K}, []string{"M", ""}), nil)
				bytesPerRow := (tc.K / s.wType.ValuesPerBlock()) * s.wType.BytesPerBlock()
				rwBuf, _ := bRaw.BufferFromFlatData(0, append([]uint8(nil), wRawSlices[i]...), shapes.Make(dtypes.Uint8, s.N, bytesPerRow))
				rwConst, _ := rfn.ConstantFromBuffer(rwBuf, true)
				var rBias compute.Value
				if s.hasBias {
					rbBuf, _ := bRaw.BufferFromFlatData(0, makeTypedX(biasSlices[i], tc.dtype), shapes.Make(tc.dtype, s.N))
					rBias, _ = rfn.ConstantFromBuffer(rbBuf, true)
				}
				ry, yErr := rfn.FusedQuantizedDense(rx, rwConst, rBias, compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:   compute.QuantGGML,
						GGMLType: s.wType,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: true,
					Activation:      compute.ActivationConfig{Type: s.act},
				})
				if yErr != nil {
					t.Fatal(yErr)
				}
				_ = rfn.Return([]compute.Value{ry}, nil)
				re, cErr := rb.Compile()
				if cErr != nil {
					t.Fatal(cErr)
				}
				refExecs[i] = re
				defer re.Finalize()
			}

			tol := 1e-4
			if tc.dtype == dtypes.Float16 {
				tol = 5e-3
			} else if tc.dtype == dtypes.BFloat16 {
				tol = 2e-2
			}

			for _, M := range tc.ms {
				xF32 := make([]float32, M*tc.K)
				for idx := range xF32 {
					xF32[idx] = float32(((idx*7+13)%23)-11) * 0.05
				}
				xBuf, err := bRaw.BufferFromFlatData(0, makeTypedX(xF32, tc.dtype), shapes.Make(tc.dtype, M, tc.K))
				if err != nil {
					t.Fatal(err)
				}
				fusedOuts, err := fusedExec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					xBuf.Finalize()
					t.Fatalf("M=%d fused Execute: %+v", M, err)
				}
				for i, s := range tc.siblings {
					got := readAsF32(t, fusedOuts[i], M*s.N)
					fusedOuts[i].Finalize()

					refOuts, err := refExecs[i].Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
					if err != nil {
						t.Fatalf("M=%d ref[%d] Execute: %+v", M, i, err)
					}
					want := readAsF32(t, refOuts[0], M*s.N)
					refOuts[0].Finalize()

					if ok, diff := testutil.IsInDelta(want, got, tol); !ok {
						t.Fatalf("M=%d sibling %d (%s) mismatch:\n%s", M, i, s.wType, diff)
					}
				}
				xBuf.Finalize()
			}

			// Under balanced caching, all donated raw weight buffers should have been released.
			if tc.cfg == "quantized_cache=balanced" {
				for i, wn := range wNodes {
					cd := wn.Data.(*gobackend.ConstantData)
					if cd.CachedForm() == nil {
						t.Errorf("sibling %d: expected cached panel under balanced policy", i)
					}
					if cd.Buffer() != nil {
						t.Errorf("sibling %d: expected donated raw weight buffer to be freed after panel caching", i)
					}
				}
			}
		})
	}
}

// TestFusedQuantizedDenseReshapeActivationFusion verifies that compile-time
// single-consumer activation fusion walks through intermediate Reshape views
// (e.g., in_proj_z -> Reshape -> SiLU) and preserves parameterized activations
// such as Softplus with custom Beta.
func TestFusedQuantizedDenseReshapeActivationFusion(t *testing.T) {
	bRaw, err := gobackend.New("quantized_cache=balanced")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer bRaw.Finalize()

	const (
		K = 256
		N = 64
	)
	wRaw := makeTestGGMLWeightMatrix(N, K, compute.GGMLQ4_K, 77)
	bytesPerRow := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()

	cases := []struct {
		name      string
		cfg       compute.ActivationConfig
		unaryOp   compute.OpType // if non-zero, emit unary Logistic/Tanh instead of FusedActivation
	}{
		{name: "SiluThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationSilu}},
		{name: "SigmoidThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationSigmoid}},
		{name: "LogisticOpThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationSigmoid}, unaryOp: compute.OpTypeLogistic},
		{name: "TanhOpThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationTanh}, unaryOp: compute.OpTypeTanh},
		{name: "SoftplusDefaultThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationSoftplus}},
		{name: "SoftplusBeta2_5ThroughReshape", cfg: compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: 2.5}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Graph under test: FusedQuantizedDense -> Reshape([M, 4, 16]) -> FusedActivation.
			builder := bRaw.Builder(tc.name)
			fn := builder.Main()
			xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 3, K), nil)
			if err != nil {
				t.Fatal(err)
			}
			wBuf, err := bRaw.BufferFromFlatData(0, append([]uint8(nil), wRaw...), shapes.Make(dtypes.Uint8, N, bytesPerRow))
			if err != nil {
				t.Fatal(err)
			}
			wConst, err := fn.ConstantFromBuffer(wBuf, true)
			if err != nil {
				t.Fatal(err)
			}
			denseOut, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:   compute.QuantGGML,
					GGMLType: compute.GGMLQ4_K,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			reshaped, err := fn.Reshape(denseOut, 3, 4, 16)
			if err != nil {
				t.Fatal(err)
			}
			var activated compute.Value
			switch tc.unaryOp {
			case compute.OpTypeLogistic:
				activated, err = fn.Logistic(reshaped)
			case compute.OpTypeTanh:
				activated, err = fn.Tanh(reshaped)
			default:
				activated, err = fn.FusedActivation(reshaped, tc.cfg)
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := fn.Return([]compute.Value{activated}, nil); err != nil {
				t.Fatal(err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			// Verify activation was absorbed into FusedQuantizedDense and the
			// FusedActivation node became an alias to Reshape.
			denseNode := denseOut.(*gobackend.Node)
			qd := denseNode.Data.(*nodeFusedQuantizedDense)
			if qd.activation != tc.cfg {
				t.Fatalf("expected FusedQuantizedDense activation to be fused as %+v, got %+v", tc.cfg, qd.activation)
			}

			// Reference graph: FusedQuantizedDense(Activation: tc.cfg) -> Reshape([3, 4, 16]).
			rb := bRaw.Builder(tc.name + "_ref")
			rfn := rb.Main()
			rx, _ := rfn.Parameter("x", shapes.Make(dtypes.Float32, 3, K), nil)
			rwBuf, _ := bRaw.BufferFromFlatData(0, append([]uint8(nil), wRaw...), shapes.Make(dtypes.Uint8, N, bytesPerRow))
			rwConst, _ := rfn.ConstantFromBuffer(rwBuf, true)
			rDense, err := rfn.FusedQuantizedDense(rx, rwConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:   compute.QuantGGML,
					GGMLType: compute.GGMLQ4_K,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
				Activation:      tc.cfg,
			})
			if err != nil {
				t.Fatal(err)
			}
			rReshaped, err := rfn.Reshape(rDense, 3, 4, 16)
			if err != nil {
				t.Fatal(err)
			}
			_ = rfn.Return([]compute.Value{rReshaped}, nil)
			refExec, err := rb.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer refExec.Finalize()

			xData := make([]float32, 3*K)
			for i := range xData {
				xData[i] = float32(((i*11+5)%29)-14) * 0.05
			}
			xBuf, err := bRaw.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 3, K))
			if err != nil {
				t.Fatal(err)
			}
			defer xBuf.Finalize()

			gotOuts, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer gotOuts[0].Finalize()
			refOuts, err := refExec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer refOuts[0].Finalize()

			got := make([]float32, 3*N)
			want := make([]float32, 3*N)
			if err := gotOuts[0].ToFlatData(got); err != nil {
				t.Fatal(err)
			}
			if err := refOuts[0].ToFlatData(want); err != nil {
				t.Fatal(err)
			}
			if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
				t.Fatalf("fused output mismatch:\n%s", diff)
			}
		})
	}
}

// TestQuantLinearCompactPanelFormats verifies that QuantLinear selects compact
// F16-scale panel formats (QuantizedPanelUint4F16 for 4/2-bit, QuantizedPanelUint8F16Sym
// for symmetric 8-bit, QuantizedPanelUint8F16 for asymmetric 8-bit) and matches
// reference dequantized float32 matmul across both M=1 and M>1, Layouts, and tail shapes.
func TestQuantLinearCompactPanelFormats(t *testing.T) {
	b, err := gobackend.New("quantized_cache=always")
	if err != nil {
		t.Fatalf("gobackend.New: %v", err)
	}
	defer b.Finalize()

	runCase := func(
		t *testing.T,
		dt dtypes.DType,
		layout compute.DenseLayout,
		M, K, N, kBlock int,
		withZP bool,
		scalarZP bool,
		wantFmt gobackend.QuantizedPanelFormat,
	) {
		t.Helper()
		numBlocks := (K + kBlock - 1) / kBlock
		isIO := layout == compute.DenseLayoutInputOutputs

		// Build deterministic quantized weights + float32 reference weights [N, K] or [K, N].
		var wFlat any
		var wShape shapes.Shape
		wF32Ref := make([]float32, K*N) // indexed [k*N + n]

		scaleCount := N * numBlocks
		scales := make([]float32, scaleCount)
		for i := range scales {
			scales[i] = 0.02 + float32((i*7)%13)*0.005
		}
		var zpU8 []uint8
		if withZP {
			if scalarZP {
				zpU8 = []uint8{8}
			} else {
				zpU8 = make([]uint8, scaleCount)
				for i := range zpU8 {
					if dt == dtypes.Uint4 {
						zpU8[i] = uint8(5 + (i % 7))
					} else {
						zpU8[i] = uint8(110 + (i % 35))
					}
				}
			}
		}

		getScale := func(k, n int) float32 {
			blk := k / kBlock
			if isIO {
				return scales[blk*N+n]
			}
			return scales[n*numBlocks+blk]
		}
		getZP := func(k, n int) float32 {
			if !withZP {
				return 0
			}
			if scalarZP {
				return float32(zpU8[0])
			}
			blk := k / kBlock
			if isIO {
				return float32(zpU8[blk*N+n])
			}
			return float32(zpU8[n*numBlocks+blk])
		}

		switch dt {
		case dtypes.Uint4, dtypes.Int4:
			var totalElems int
			if isIO {
				wShape = shapes.Make(dt, K, N)
				totalElems = K * N
			} else {
				wShape = shapes.Make(dt, N, K)
				totalElems = N * K
			}
			packed := make([]uint8, (totalElems+1)/2)
			for idx := range totalElems {
				var qVal int
				var nib uint8
				if dt == dtypes.Uint4 {
					qVal = (idx*11 + 3) % 16
					nib = uint8(qVal)
				} else {
					qVal = ((idx*11 + 3) % 16) - 8
					nib = uint8(qVal) & 0x0F
				}
				if idx&1 == 0 {
					packed[idx>>1] |= nib
				} else {
					packed[idx>>1] |= nib << 4
				}
				var k, n int
				if isIO {
					k, n = idx/N, idx%N
				} else {
					n, k = idx/K, idx%K
				}
				wF32Ref[k*N+n] = (float32(qVal) - getZP(k, n)) * getScale(k, n)
			}
			wFlat = packed

		case dtypes.Uint8:
			if isIO {
				wShape = shapes.Make(dt, K, N)
			} else {
				wShape = shapes.Make(dt, N, K)
			}
			raw := make([]uint8, K*N)
			for idx := range raw {
				qVal := uint8((idx*17 + 5) % 251)
				raw[idx] = qVal
				var k, n int
				if isIO {
					k, n = idx/N, idx%N
				} else {
					n, k = idx/K, idx%K
				}
				wF32Ref[k*N+n] = (float32(qVal) - getZP(k, n)) * getScale(k, n)
			}
			wFlat = raw

		case dtypes.Int8:
			if isIO {
				wShape = shapes.Make(dt, K, N)
			} else {
				wShape = shapes.Make(dt, N, K)
			}
			raw := make([]int8, K*N)
			for idx := range raw {
				qVal := int8(((idx*19 + 7) % 251) - 125)
				raw[idx] = qVal
				var k, n int
				if isIO {
					k, n = idx/N, idx%N
				} else {
					n, k = idx/K, idx%K
				}
				wF32Ref[k*N+n] = (float32(qVal) - getZP(k, n)) * getScale(k, n)
			}
			wFlat = raw
		}

		builder := b.Builder("compact_linear")
		fn := builder.Main()
		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
		if err != nil {
			t.Fatal(err)
		}
		wBuf, err := b.BufferFromFlatData(0, wFlat, wShape)
		if err != nil {
			t.Fatal(err)
		}
		wConst, err := fn.ConstantFromBuffer(wBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		var scShape shapes.Shape
		var blockAxis int
		if isIO {
			scShape = shapes.Make(dtypes.Float32, numBlocks, N)
			blockAxis = 0
		} else {
			scShape = shapes.Make(dtypes.Float32, N, numBlocks)
			blockAxis = 1
		}
		scBuf, err := b.BufferFromFlatData(0, scales, scShape)
		if err != nil {
			t.Fatal(err)
		}
		scConst, err := fn.ConstantFromBuffer(scBuf, true)
		if err != nil {
			t.Fatal(err)
		}
		var zpConst compute.Value
		if withZP {
			var zpShape shapes.Shape
			if scalarZP {
				zpShape = shapes.Make(dtypes.Uint8)
			} else {
				zpShape = shapes.Make(dtypes.Uint8, scShape.Dimensions...)
			}
			zpBuf, zErr := b.BufferFromFlatData(0, zpU8, zpShape)
			if zErr != nil {
				t.Fatal(zErr)
			}
			zpConst, err = fn.ConstantFromBuffer(zpBuf, true)
			if err != nil {
				t.Fatal(err)
			}
		}

		y, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:    compute.QuantLinear,
				Scale:     scConst,
				ZeroPoint: zpConst,
				BlockAxis: blockAxis,
				BlockSize: kBlock,
			},
			WeightLayout:    layout,
			QuantizedMatmul: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		yNode := y.(*gobackend.Node)
		qd := yNode.Data.(*nodeFusedQuantizedDense)
		_, gotFmt, _, ok := linearPanelSpec(qd)
		if !ok || gotFmt != wantFmt {
			t.Fatalf("linearPanelSpec: got (fmt=%v, ok=%v), want (fmt=%v, ok=true)", gotFmt, ok, wantFmt)
		}

		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		xData := make([]float32, M*K)
		for i := range xData {
			xData[i] = float32(((i*13+5)%31)-15) * 0.05
		}
		xBuf, err := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
		if err != nil {
			t.Fatal(err)
		}
		defer xBuf.Finalize()

		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, M*N)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}

		want := make([]float32, M*N)
		for m := range M {
			for n := range N {
				var sum float64
				for k := range K {
					sum += float64(xData[m*K+k]) * float64(wF32Ref[k*N+n])
				}
				want[m*N+n] = float32(sum)
			}
		}

		// Allow dynamic int8 activation quantization + float16 scale tolerance.
		var maxAbs, maxErr float64
		for i := range want {
			if a := math.Abs(float64(want[i])); a > maxAbs {
				maxAbs = a
			}
			if e := math.Abs(float64(want[i] - got[i])); e > maxErr {
				maxErr = e
			}
		}
		tol := 0.03*maxAbs + 0.05
		if maxErr > tol {
			t.Fatalf("maxErr=%g exceeds tol=%g (maxAbs=%g)", maxErr, tol, maxAbs)
		}
	}

	t.Run("Uint4_OI_FastPacked_M1_ScalarZP", func(t *testing.T) {
		runCase(t, dtypes.Uint4, compute.DenseLayoutOutputsInput, 1, 128, 48, 32, true, true, gobackend.QuantizedPanelUint4F16Sym)
	})
	t.Run("Uint4_OI_FastPacked_M9_BlockZP", func(t *testing.T) {
		runCase(t, dtypes.Uint4, compute.DenseLayoutOutputsInput, 9, 128, 37, 32, true, false, gobackend.QuantizedPanelUint4F16)
	})
	t.Run("Int4_OI_FastPacked_M1", func(t *testing.T) {
		runCase(t, dtypes.Int4, compute.DenseLayoutOutputsInput, 1, 128, 48, 32, false, false, gobackend.QuantizedPanelUint4F16Sym)
	})
	t.Run("Int4_OI_FastPacked_M7", func(t *testing.T) {
		runCase(t, dtypes.Int4, compute.DenseLayoutOutputsInput, 7, 128, 35, 32, false, false, gobackend.QuantizedPanelUint4F16Sym)
	})
	t.Run("Uint4_OI_TailK_NonMultiple", func(t *testing.T) {
		runCase(t, dtypes.Uint4, compute.DenseLayoutOutputsInput, 3, 82, 21, 32, true, true, gobackend.QuantizedPanelUint4F16)
	})
	t.Run("Uint4_IO_Generic_M4", func(t *testing.T) {
		runCase(t, dtypes.Uint4, compute.DenseLayoutInputOutputs, 4, 128, 33, 32, true, true, gobackend.QuantizedPanelUint4F16Sym)
	})
	t.Run("Int8_OI_Sym_M5", func(t *testing.T) {
		runCase(t, dtypes.Int8, compute.DenseLayoutOutputsInput, 5, 128, 36, 32, false, false, gobackend.QuantizedPanelUint8F16Sym)
	})
	t.Run("Uint8_OI_Sym_M1", func(t *testing.T) {
		runCase(t, dtypes.Uint8, compute.DenseLayoutOutputsInput, 1, 128, 32, 32, false, false, gobackend.QuantizedPanelUint8F16Sym)
	})
	t.Run("Uint8_OI_Asym_M4", func(t *testing.T) {
		runCase(t, dtypes.Uint8, compute.DenseLayoutOutputsInput, 4, 128, 36, 32, true, false, gobackend.QuantizedPanelUint8F16)
	})

	t.Run("BalancedCache_AdmitsLargeUint4Linear", func(t *testing.T) {
		// K=2560, N=3584 -> raw Uint4 weight is 4.59 MB (> 4 MiB balanced threshold).
		// With QuantizedPanelUint4F16 (1.11x raw <= 1.75x), balanced mode must cache it.
		bBal, bErr := gobackend.New("quantized_cache=balanced")
		if bErr != nil {
			t.Fatalf("gobackend.New: %v", bErr)
		}
		defer bBal.Finalize()
		const K, N, kBlock = 2560, 3584, 32
		numBlocks := K / kBlock
		builder := bBal.Builder("balanced_uint4")
		fn := builder.Main()
		xParam, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, K), nil)
		wBuf, _ := bBal.BufferFromFlatData(0, make([]uint8, N*K/2), shapes.Make(dtypes.Uint4, N, K))
		scBuf, _ := bBal.BufferFromFlatData(0, make([]float32, N*numBlocks), shapes.Make(dtypes.Float32, N, numBlocks))
		zpBuf, _ := bBal.BufferFromFlatData(0, []uint8{8}, shapes.Make(dtypes.Uint8))
		wConst, _ := fn.ConstantFromBuffer(wBuf, true)
		scConst, _ := fn.ConstantFromBuffer(scBuf, true)
		zpConst, _ := fn.ConstantFromBuffer(zpBuf, true)
		y, yErr := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:    compute.QuantLinear,
				Scale:     scConst,
				ZeroPoint: zpConst,
				BlockAxis: 1,
				BlockSize: kBlock,
			},
			WeightLayout:    compute.DenseLayoutOutputsInput,
			QuantizedMatmul: true,
		})
		if yErr != nil {
			t.Fatal(yErr)
		}
		_ = fn.Return([]compute.Value{y}, nil)
		exec, cErr := builder.Compile()
		if cErr != nil {
			t.Fatal(cErr)
		}
		defer exec.Finalize()

		qd := y.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
		if qd.wConstantData == nil {
			t.Fatalf("expected balanced cache to admit 4.59 MB Uint4 QuantLinear panel (ratio 1.11x <= 1.75x)")
		}
	})
}

// TestQuantLinearSiblingFusion verifies compile-time sibling fusion for QuantLinear
// (e.g., Q+K+V sharing x and a scalar zero-point) in both M=1 (unified parallel wave +
// in-wave F16 output conversion) and M=10 (prefill) paths, for both cached and uncached weights.
func TestQuantLinearSiblingFusion(t *testing.T) {
	for _, cacheMode := range []string{"quantized_cache=always", "quantized_cache=never"} {
		t.Run(cacheMode, func(t *testing.T) {
			b, err := gobackend.New(cacheMode)
			if err != nil {
				t.Fatalf("gobackend.New(%q): %v", cacheMode, err)
			}
			defer b.Finalize()

			const (
				K      = 128
				kBlock = 32
				numBlk = K / kBlock
			)
			ns := []int{64, 32, 48}

			for _, M := range []int{1, 10} {
				t.Run(fmt.Sprintf("M%d", M), func(t *testing.T) {
					builder := b.Builder(fmt.Sprintf("qlin_multi_%s_M%d", cacheMode, M))
					fn := builder.Main()
					xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float16, M, K), nil)
					if err != nil {
						t.Fatal(err)
					}
					zpBuf, _ := b.BufferFromFlatData(0, []uint8{8}, shapes.Make(dtypes.Uint8))
					zpConst, _ := fn.ConstantFromBuffer(zpBuf, true)

					wRefs := make([][]float32, len(ns))
					outsVal := make([]compute.Value, len(ns))
					for s, N := range ns {
						packed := make([]uint8, N*K/2)
						scales := make([]float16.Float16, N*numBlk)
						for i := range scales {
							scales[i] = float16.FromFloat32(0.02 + float32((i+s*5)%11)*0.004)
						}
						wRef := make([]float32, N*K)
						for n := range N {
							for k := range K {
								idx := n*K + k
								q := (idx*7 + s*3 + 1) % 16
								if idx&1 == 0 {
									packed[idx>>1] |= uint8(q)
								} else {
									packed[idx>>1] |= uint8(q) << 4
								}
								wRef[idx] = (float32(q) - 8.0) * scales[n*numBlk+k/kBlock].Float32()
							}
						}
						wRefs[s] = wRef

						wBuf, _ := b.BufferFromFlatData(0, packed, shapes.Make(dtypes.Uint4, N, K))
						scBuf, _ := b.BufferFromFlatData(0, scales, shapes.Make(dtypes.Float16, N, numBlk))
						wConst, _ := fn.ConstantFromBuffer(wBuf, true)
						scConst, _ := fn.ConstantFromBuffer(scBuf, true)

						y, yErr := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
							WeightQuantization: &compute.Quantization{
								Scheme:    compute.QuantLinear,
								Scale:     scConst,
								ZeroPoint: zpConst,
								BlockAxis: 1,
								BlockSize: kBlock,
							},
							WeightLayout:    compute.DenseLayoutOutputsInput,
							QuantizedMatmul: true,
						})
						if yErr != nil {
							t.Fatal(yErr)
						}
						outsVal[s] = y
					}
					if err := fn.Return(outsVal, nil); err != nil {
						t.Fatal(err)
					}
					exec, err := builder.Compile()
					if err != nil {
						t.Fatal(err)
					}
					defer exec.Finalize()

					// Verify that the 3 siblings were fused into a single multi-output node.
					for s, y := range outsVal {
						n := y.(*gobackend.Node)
						if !n.IsNodeSelectOutput || n.SelectOutputIdx != s {
							t.Fatalf("sibling %d was not fused into multi-output node (IsNodeSelectOutput=%v, idx=%d)", s, n.IsNodeSelectOutput, n.SelectOutputIdx)
						}
					}

					xF16 := make([]float16.Float16, M*K)
					xF32 := make([]float32, M*K)
					for i := range xF16 {
						v := float32(((i*13+5)%29)-14) * 0.05
						xF16[i] = float16.FromFloat32(v)
						xF32[i] = xF16[i].Float32()
					}
					xBuf, _ := b.BufferFromFlatData(0, xF16, shapes.Make(dtypes.Float16, M, K))
					defer xBuf.Finalize()

					// Execute twice to exercise both first-run cache build and cached steady-state.
					for run := range 2 {
						gotBufs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
						if err != nil {
							t.Fatalf("run %d: Execute: %v", run, err)
						}
						for s, N := range ns {
							gotF16 := make([]float16.Float16, M*N)
							if err := gotBufs[s].ToFlatData(gotF16); err != nil {
								t.Fatal(err)
							}
							gotBufs[s].Finalize()
							var maxAbs, maxErr float64
							for m := range M {
								for n := range N {
									var sum float64
									for k := range K {
										sum += float64(xF32[m*K+k]) * float64(wRefs[s][n*K+k])
									}
									if a := math.Abs(sum); a > maxAbs {
										maxAbs = a
									}
									if e := math.Abs(sum - float64(gotF16[m*N+n].Float32())); e > maxErr {
										maxErr = e
									}
								}
							}
							tol := 0.03*maxAbs + 0.05
							if maxErr > tol {
								t.Fatalf("run %d sibling %d: maxErr=%g > tol=%g (maxAbs=%g)", run, s, maxErr, tol, maxAbs)
							}
						}
					}
				})
			}
		})
	}
}

// TestFusedQuantizedDenseDecomposedSiLUFusion verifies that ONNX-style decomposed SiLU
// patterns Mul(x, Logistic(x)) and Mul(Logistic(x), x) (including through Reshape and
// combined with gate+up sibling fusion) are absorbed into FusedQuantizedDense as ActivationSilu.
func TestFusedQuantizedDenseDecomposedSiLUFusion(t *testing.T) {
	b, err := gobackend.New("quantized_cache=always")
	if err != nil {
		t.Fatalf("gobackend.New: %v", err)
	}
	defer b.Finalize()

	const (
		M      = 4
		K      = 128
		N      = 64
		kBlock = 32
		numBlk = K / kBlock
	)

	packed := make([]uint8, N*K/2)
	scales := make([]float32, N*numBlk)
	for i := range scales {
		scales[i] = 0.02 + float32(i%9)*0.004
	}
	for i := range packed {
		packed[i] = uint8((i*7+3)&0x0F) | (uint8((i*11+5)&0x0F) << 4)
	}

	for _, reverseOrder := range []bool{false, true} {
		name := "Mul_x_Logistic"
		if reverseOrder {
			name = "Mul_Logistic_x"
		}
		t.Run(name, func(t *testing.T) {
			builder := b.Builder(name)
			fn := builder.Main()
			xParam, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
			wBuf, _ := b.BufferFromFlatData(0, append([]uint8(nil), packed...), shapes.Make(dtypes.Uint4, N, K))
			scBuf, _ := b.BufferFromFlatData(0, append([]float32(nil), scales...), shapes.Make(dtypes.Float32, N, numBlk))
			zpBuf, _ := b.BufferFromFlatData(0, []uint8{8}, shapes.Make(dtypes.Uint8))
			wConst, _ := fn.ConstantFromBuffer(wBuf, true)
			scConst, _ := fn.ConstantFromBuffer(scBuf, true)
			zpConst, _ := fn.ConstantFromBuffer(zpBuf, true)

			denseOut, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     scConst,
					ZeroPoint: zpConst,
					BlockAxis: 1,
					BlockSize: kBlock,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			reshaped, err := fn.Reshape(denseOut, 2, 2, N)
			if err != nil {
				t.Fatal(err)
			}
			sig, err := fn.Logistic(reshaped)
			if err != nil {
				t.Fatal(err)
			}
			var mul compute.Value
			if reverseOrder {
				mul, err = fn.Mul(sig, reshaped)
			} else {
				mul, err = fn.Mul(reshaped, sig)
			}
			if err != nil {
				t.Fatal(err)
			}
			_ = fn.Return([]compute.Value{mul}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			qd := denseOut.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
			if qd.activation.Type != compute.ActivationSilu {
				t.Fatalf("expected decomposed SiLU to be fused into FusedQuantizedDense, got %v", qd.activation.Type)
			}

			// Reference graph using explicit ActivationSilu.
			rb := b.Builder(name + "_ref")
			rfn := rb.Main()
			rx, _ := rfn.Parameter("x", shapes.Make(dtypes.Float32, M, K), nil)
			rwBuf, _ := b.BufferFromFlatData(0, append([]uint8(nil), packed...), shapes.Make(dtypes.Uint4, N, K))
			rscBuf, _ := b.BufferFromFlatData(0, append([]float32(nil), scales...), shapes.Make(dtypes.Float32, N, numBlk))
			rzpBuf, _ := b.BufferFromFlatData(0, []uint8{8}, shapes.Make(dtypes.Uint8))
			rwC, _ := rfn.ConstantFromBuffer(rwBuf, true)
			rscC, _ := rfn.ConstantFromBuffer(rscBuf, true)
			rzpC, _ := rfn.ConstantFromBuffer(rzpBuf, true)
			rDense, err := rfn.FusedQuantizedDense(rx, rwC, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:    compute.QuantLinear,
					Scale:     rscC,
					ZeroPoint: rzpC,
					BlockAxis: 1,
					BlockSize: kBlock,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
				Activation:      compute.ActivationConfig{Type: compute.ActivationSilu},
			})
			if err != nil {
				t.Fatal(err)
			}
			rReshaped, _ := rfn.Reshape(rDense, 2, 2, N)
			_ = rfn.Return([]compute.Value{rReshaped}, nil)
			refExec, err := rb.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer refExec.Finalize()

			xData := make([]float32, M*K)
			for i := range xData {
				xData[i] = float32(((i*13+7)%29)-14) * 0.05
			}
			xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, M, K))
			defer xBuf.Finalize()

			gotOuts, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer gotOuts[0].Finalize()
			refOuts, err := refExec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer refOuts[0].Finalize()

			got := make([]float32, M*N)
			want := make([]float32, M*N)
			_ = gotOuts[0].ToFlatData(got)
			_ = refOuts[0].ToFlatData(want)
			if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
				t.Fatalf("decomposed SiLU output mismatch:\n%s", diff)
			}
		})
	}
}

func TestQuantFP4InlineScalesAndM1GEMV(t *testing.T) {
	bRaw, err := gobackend.New("quantized_cache=never")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer bRaw.Finalize()
	be := bRaw.(*gobackend.Backend)

	for _, tc := range []struct {
		name      string
		K, N, blk int
		scaleDT   dtypes.DType
		act       compute.ActivationConfig
	}{
		{"BF16_Block16_Silu", 64, 32, 16, dtypes.BFloat16, compute.ActivationConfig{Type: compute.ActivationSilu}},
		{"F16_Block16_None", 48, 24, 16, dtypes.Float16, compute.ActivationConfig{Type: compute.ActivationNone}},
		{"F32_Block16_Relu", 32, 16, 16, dtypes.Float32, compute.ActivationConfig{Type: compute.ActivationRelu}},
		{"BF16_Block8_NonBlock16", 24, 12, 8, dtypes.BFloat16, compute.ActivationConfig{Type: compute.ActivationNone}},
		{"BF16_Block16_TailK", 24, 10, 16, dtypes.BFloat16, compute.ActivationConfig{Type: compute.ActivationNone}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			numBlks := (tc.K + tc.blk - 1) / tc.blk
			bytesPerRow := tc.K / 2
			packed := make([]uint8, tc.N*bytesPerRow)
			for i := range packed {
				packed[i] = uint8((i*37 + 13) & 0xFF)
			}
			scalesF32 := make([]float32, tc.N*numBlks)
			for i := range scalesF32 {
				scalesF32[i] = 0.125 * float32(1+(i%7))
			}
			bias := make([]float32, tc.N)
			for n := range tc.N {
				bias[n] = float32((n%5)-2) * 0.05
			}

			var scaleBuf *gobackend.Buffer
			var scaleActualF32 []float32
			switch tc.scaleDT {
			case dtypes.BFloat16:
				bf := make([]bfloat16.BFloat16, len(scalesF32))
				scaleActualF32 = make([]float32, len(scalesF32))
				for i, v := range scalesF32 {
					bf[i] = bfloat16.FromFloat32(v)
					scaleActualF32[i] = bf[i].Float32()
				}
				scaleBuf = gobackend.NewBuffer(shapes.Make(dtypes.BFloat16, tc.N, numBlks))
				copy(scaleBuf.Flat.([]bfloat16.BFloat16), bf)
			case dtypes.Float16:
				f16 := make([]float16.Float16, len(scalesF32))
				scaleActualF32 = make([]float32, len(scalesF32))
				for i, v := range scalesF32 {
					f16[i] = float16.FromFloat32(v)
					scaleActualF32[i] = f16[i].Float32()
				}
				scaleBuf = gobackend.NewBuffer(shapes.Make(dtypes.Float16, tc.N, numBlks))
				copy(scaleBuf.Flat.([]float16.Float16), f16)
			default:
				scaleActualF32 = scalesF32
				scaleBuf = gobackend.NewBuffer(shapes.Make(dtypes.Float32, tc.N, numBlks))
				copy(scaleBuf.Flat.([]float32), scalesF32)
			}

			for _, M := range []int{1, 4} {
				x := make([]float32, M*tc.K)
				for i := range x {
					x[i] = float32(((i*11+5)%19)-9) * 0.1
				}
				want := make([]float32, M*tc.N)
				for m := range M {
					for n := range tc.N {
						var acc float32
						for k := range tc.K {
							b := packed[n*bytesPerRow+k/2]
							nib := b & 0x0F
							if k&1 == 1 {
								nib = b >> 4
							}
							acc += x[m*tc.K+k] * compute.FP4E2M1LookupTable[nib] * scaleActualF32[n*numBlks+k/tc.blk]
						}
						v := acc + bias[n]
						switch tc.act.Type {
						case compute.ActivationSilu:
							v = v / (1 + float32(math.Exp(float64(-v))))
						case compute.ActivationRelu:
							if v < 0 {
								v = 0
							}
						}
						want[m*tc.N+n] = v
					}
				}

				builder := be.Builder(fmt.Sprintf("fp4_%s_M%d", tc.name, M))
				fn := builder.Main()
				xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, M, tc.K), nil)
				if err != nil {
					t.Fatalf("Parameter x failed: %+v", err)
				}
				wConst, err := fn.Constant(packed, tc.N, bytesPerRow)
				if err != nil {
					t.Fatalf("Constant w failed: %+v", err)
				}
				scConst, err := fn.Constant(scaleBuf.Flat, tc.N, numBlks)
				if err != nil {
					t.Fatalf("Constant scale failed: %+v", err)
				}
				biasConst, err := fn.Constant(bias, tc.N)
				if err != nil {
					t.Fatalf("Constant bias failed: %+v", err)
				}
				outVal, err := fn.FusedQuantizedDense(xParam, wConst, biasConst, compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:      compute.QuantFP4,
						Scale:       scConst,
						BlockAxis:   1,
						BlockSize:   tc.blk,
						PackedDType: dtypes.Uint4,
					},
					Activation:   tc.act,
					WeightLayout: compute.DenseLayoutOutputsInput,
				})
				if err != nil {
					t.Fatalf("FusedQuantizedDense failed: %+v", err)
				}
				qd := outVal.(*gobackend.Node).Data.(*nodeFusedQuantizedDense)
				if qd.wScaleCacheKind != supportCacheNone {
					t.Fatalf("QuantFP4 must not cache Float32 copy of scales, got wScaleCacheKind=%v", qd.wScaleCacheKind)
				}
				if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
					t.Fatalf("Return failed: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile failed: %+v", err)
				}
				xBuf, err := be.BufferFromFlatData(0, x, shapes.Make(dtypes.Float32, M, tc.K))
				if err != nil {
					exec.Finalize()
					t.Fatalf("BufferFromFlatData failed: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				xBuf.Finalize()
				exec.Finalize()
				if err != nil {
					t.Fatalf("Execute M=%d failed: %+v", M, err)
				}
				got := make([]float32, M*tc.N)
				if err := outs[0].ToFlatData(got); err != nil {
					outs[0].Finalize()
					t.Fatalf("ToFlatData failed: %+v", err)
				}
				outs[0].Finalize()
				if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
					t.Errorf("M=%d mismatch:\n%s", M, diff)
				}
			}
		})
	}

	t.Run("ZeroK_NoPanic", func(t *testing.T) {
		wBuf := gobackend.NewBuffer(shapes.Make(dtypes.Uint8, 4, 0))
		scBuf := gobackend.NewBuffer(shapes.Make(dtypes.BFloat16, 4, 0))
		bias := []float32{1, 2, 3, 4}
		out := make([]float32, 4)
		execQuantizedDenseLUT4BitM1(
			be, compute.QuantFP4, nil, wBuf, scBuf, bias, out, 0, 4,
			shapeinference.BlockParamLayout{RowBlockSize: 1, ColBlockSize: 16, NumColBlocks: 0}, nil,
		)
		if ok, diff := testutil.IsEqual(bias, out); !ok {
			t.Errorf("ZeroK output mismatch:\n%s", diff)
		}
	})
}

func TestFusedMultiQuantizedDenseGatedMul(t *testing.T) {
	bPar, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer bPar.Finalize()

	bSeq, err := gobackend.New("parallelism=1")
	if err != nil {
		t.Fatalf("gobackend.New(parallelism=1): %+v", err)
	}
	defer bSeq.Finalize()

	const K = 256
	bytesPerRow := (K / compute.GGMLQ4_K.ValuesPerBlock()) * compute.GGMLQ4_K.BytesPerBlock()

	cases := []struct {
		name  string
		M, N  int
		dtype dtypes.DType
	}{
		{"M1_N256_F32", 1, 256, dtypes.Float32},
		{"M1_N100_BF16", 1, 100, dtypes.BFloat16},
		{"M3_N192_F32", 3, 192, dtypes.Float32},
		{"M17_N256_F32", 17, 256, dtypes.Float32},
		{"M130_N100_F32", 130, 100, dtypes.Float32},
		{"M130_N128_BF16", 130, 128, dtypes.BFloat16},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wGate := makeTestGGMLWeightMatrix(tc.N, K, compute.GGMLQ4_K, 101+tc.N)
			wUp := makeTestGGMLWeightMatrix(tc.N, K, compute.GGMLQ4_K, 202+tc.N)

			xF32 := make([]float32, tc.M*K)
			for i := range xF32 {
				xF32[i] = float32(math.Sin(float64(i)*0.11+0.3) * 0.5)
			}

			buildAndRun := func(b compute.Backend, fuse bool) []float32 {
				builder := b.Builder(tc.name)
				fn := builder.Main()
				xParam, err := fn.Parameter("x", shapes.Make(tc.dtype, tc.M, K), nil)
				if err != nil {
					t.Fatalf("Parameter: %+v", err)
				}
				wgBuf, _ := b.BufferFromFlatData(0, append([]uint8(nil), wGate...), shapes.Make(dtypes.Uint8, tc.N, bytesPerRow))
				wuBuf, _ := b.BufferFromFlatData(0, append([]uint8(nil), wUp...), shapes.Make(dtypes.Uint8, tc.N, bytesPerRow))
				wgConst, _ := fn.ConstantFromBuffer(wgBuf, true)
				wuConst, _ := fn.ConstantFromBuffer(wuBuf, true)

				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{
						Scheme:   compute.QuantGGML,
						GGMLType: compute.GGMLQ4_K,
					},
					WeightLayout:    compute.DenseLayoutOutputsInput,
					QuantizedMatmul: true,
				}
				gate, err := fn.FusedQuantizedDense(xParam, wgConst, nil, cfg)
				if err != nil {
					t.Fatalf("gate dense: %+v", err)
				}
				gateAct, err := fn.FusedActivation(gate, compute.ActivationConfig{Type: compute.ActivationSilu})
				if err != nil {
					t.Fatalf("FusedActivation: %+v", err)
				}
				up, err := fn.FusedQuantizedDense(xParam, wuConst, nil, cfg)
				if err != nil {
					t.Fatalf("up dense: %+v", err)
				}
				prod, err := fn.Mul(gateAct, up)
				if err != nil {
					t.Fatalf("Mul: %+v", err)
				}
				var retVals []compute.Value
				if fuse {
					retVals = []compute.Value{prod}
				} else {
					// Return up as a second output to prevent gatedMul fusion (reference).
					retVals = []compute.Value{prod, up}
				}
				if err := fn.Return(retVals, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				if fuse {
					foundGated := false
					for _, n := range fn.(*gobackend.Function).Nodes {
						if md, ok := n.Data.(*nodeFusedMultiQuantizedDense); ok && md.gatedMul {
							foundGated = true
						}
					}
					if !foundGated {
						t.Fatalf("expected Mul(SiLU(gate), up) to fuse into nodeFusedMultiQuantizedDense.gatedMul")
					}
				}

				var xBuf compute.Buffer
				if tc.dtype == dtypes.Float32 {
					xBuf, _ = b.BufferFromFlatData(0, xF32, shapes.Make(tc.dtype, tc.M, K))
				} else {
					xBF := make([]bfloat16.BFloat16, len(xF32))
					for i, v := range xF32 {
						xBF[i] = bfloat16.FromFloat32(v)
					}
					xBuf, _ = b.BufferFromFlatData(0, xBF, shapes.Make(tc.dtype, tc.M, K))
				}
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{true}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				for _, o := range outs[1:] {
					o.Finalize()
				}
				defer outs[0].Finalize()
				if tc.dtype == dtypes.Float32 {
					res := make([]float32, tc.M*tc.N)
					_ = outs[0].ToFlatData(res)
					return res
				}
				raw := make([]bfloat16.BFloat16, tc.M*tc.N)
				_ = outs[0].ToFlatData(raw)
				res := make([]float32, len(raw))
				for i, v := range raw {
					res[i] = v.Float32()
				}
				return res
			}

			got := buildAndRun(bPar, true)
			gotSeq := buildAndRun(bSeq, true)
			want := buildAndRun(bPar, false)
			for i := range want {
				tol := 1e-4 + 1e-5*math.Abs(float64(want[i]))
				if tc.dtype == dtypes.BFloat16 {
					tol = 2e-2 + 2e-2*math.Abs(float64(want[i]))
				}
				if math.Abs(float64(got[i]-want[i])) > tol {
					t.Fatalf("parallel gatedMul mismatch at %d: got=%v want=%v (tol=%v)", i, got[i], want[i], tol)
				}
				if math.Abs(float64(gotSeq[i]-want[i])) > tol {
					t.Fatalf("sequential gatedMul mismatch at %d: got=%v want=%v (tol=%v)", i, gotSeq[i], want[i], tol)
				}
			}
		})
	}
}
