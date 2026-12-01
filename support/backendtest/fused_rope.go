// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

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

// ropeReference computes exact float64 RoPE on flat data for test verification.
func ropeReference(x []float64, xDims []int, cos, sin []float64, cosDims []int, cfg compute.FusedRoPEConfig) []float64 {
	rank := len(xDims)
	seqAxis := cfg.SeqAxis
	if seqAxis < 0 {
		seqAxis += rank
	}
	headDim := xDims[rank-1]
	rotaryHalfDim := cosDims[len(cosDims)-1]
	rotEnd := cfg.DimStart + 2*rotaryHalfDim

	// Build expanded cos shape aligned to x's outer axes (0..rank-2).
	outerRank := rank - 1
	cosOuterDims := make([]int, outerRank)
	for i := range cosOuterDims {
		cosOuterDims[i] = 1
	}
	switch len(cosDims) {
	case 2:
		cosOuterDims[seqAxis] = cosDims[0]
	case rank:
		copy(cosOuterDims, cosDims[:outerRank])
	default:
		// (seqAxis+2)D: [b_0, ..., b_{seqAxis-1}, seqLen, rotaryHalfDim]
		copy(cosOuterDims[:seqAxis+1], cosDims[:seqAxis+1])
	}

	// Row strides in cos/sin (in units of rotaryHalfDim).
	cosRowStrides := make([]int, outerRank)
	stride := 1
	for i := outerRank - 1; i >= 0; i-- {
		if cosOuterDims[i] > 1 {
			cosRowStrides[i] = stride
		}
		stride *= cosOuterDims[i]
	}

	totalRows := 1
	for i := range outerRank {
		totalRows *= xDims[i]
	}

	out := make([]float64, len(x))
	copy(out, x)

	coords := make([]int, outerRank)
	for row := range totalRows {
		rem := row
		cosRow := 0
		for i := outerRank - 1; i >= 0; i-- {
			coords[i] = rem % xDims[i]
			rem /= xDims[i]
			cosRow += coords[i] * cosRowStrides[i]
		}

		xBase := row * headDim
		cBase := cosRow * rotaryHalfDim

		for j := range rotaryHalfDim {
			var idx1, idx2 int
			if cfg.Interleaved {
				idx1 = xBase + cfg.DimStart + 2*j
				idx2 = idx1 + 1
			} else {
				idx1 = xBase + cfg.DimStart + j
				idx2 = idx1 + rotaryHalfDim
			}
			x1, x2 := x[idx1], x[idx2]
			c, s := cos[cBase+j], sin[cBase+j]
			if cfg.Inverse {
				s = -s
			}
			out[idx1] = x1*c - x2*s
			out[idx2] = x1*s + x2*c
		}
		_ = rotEnd
	}
	return out
}

func makeRoPETestData(xDims, cosDims []int) (xF64, cosF64, sinF64 []float64) {
	xSize := 1
	for _, d := range xDims {
		xSize *= d
	}
	cosSize := 1
	for _, d := range cosDims {
		cosSize *= d
	}
	xF64 = make([]float64, xSize)
	for i := range xF64 {
		xF64[i] = float64((i%19)-9) * 0.25
	}
	cosF64 = make([]float64, cosSize)
	sinF64 = make([]float64, cosSize)
	for i := range cosSize {
		angle := float64(i+1) * 0.17
		cosF64[i] = math.Cos(angle)
		sinF64[i] = math.Sin(angle)
	}
	return xF64, cosF64, sinF64
}

func f64ToF32(in []float64) []float32 {
	out := make([]float32, len(in))
	for i, v := range in {
		out[i] = float32(v)
	}
	return out
}

func f64ToF16(in []float64) []float16.Float16 {
	out := make([]float16.Float16, len(in))
	for i, v := range in {
		out[i] = float16.FromFloat32(float32(v))
	}
	return out
}

func readFlatBuffer(t *testing.T, b compute.Backend, buf compute.Buffer) any {
	t.Helper()
	nested, err := testutil.FromBuffer(b, buf)
	if err != nil {
		t.Fatalf("FromBuffer failed: %+v", err)
	}
	return testutil.FlattenSlice(nested)
}

func f64ToBF16(in []float64) []bfloat16.BFloat16 {
	out := make([]bfloat16.BFloat16, len(in))
	for i, v := range in {
		out[i] = bfloat16.FromFloat32(float32(v))
	}
	return out
}

func f16ToF64(in []float16.Float16) []float64 {
	out := make([]float64, len(in))
	for i, v := range in {
		out[i] = float64(v.Float32())
	}
	return out
}

func bf16ToF64(in []bfloat16.BFloat16) []float64 {
	out := make([]float64, len(in))
	for i, v := range in {
		out[i] = float64(v.Float32())
	}
	return out
}

func execRoPE(t *testing.T, b compute.Backend, xFlat any, xShape shapes.Shape, cosFlat, sinFlat any, cosShape shapes.Shape, cfg compute.FusedRoPEConfig) any {
	t.Helper()
	builder := b.Builder("test_fused_rope")
	mainFn := builder.Main()
	px, err := mainFn.Parameter("x", xShape, nil)
	if err != nil {
		t.Fatalf("Parameter(x) failed: %+v", err)
	}
	pcos, err := mainFn.Parameter("cos", cosShape, nil)
	if err != nil {
		t.Fatalf("Parameter(cos) failed: %+v", err)
	}
	psin, err := mainFn.Parameter("sin", cosShape, nil)
	if err != nil {
		t.Fatalf("Parameter(sin) failed: %+v", err)
	}
	out, err := mainFn.FusedRoPE(px, pcos, psin, cfg)
	skipIfFusedNotImplemented(t, b, err)
	if err != nil {
		t.Fatalf("FusedRoPE failed: %+v", err)
	}
	if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	exec, err := builder.Compile()
	skipIfFusedNotImplemented(t, b, err)
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	xBuf, err := b.BufferFromFlatData(0, xFlat, xShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(x) failed: %+v", err)
	}
	defer xBuf.Finalize()
	cosBuf, err := b.BufferFromFlatData(0, cosFlat, cosShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(cos) failed: %+v", err)
	}
	defer cosBuf.Finalize()
	sinBuf, err := b.BufferFromFlatData(0, sinFlat, cosShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(sin) failed: %+v", err)
	}
	defer sinBuf.Finalize()

	outputs, err := exec.Execute([]compute.Buffer{xBuf, cosBuf, sinBuf}, nil, 0)
	skipIfFusedNotImplemented(t, b, err)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer outputs[0].Finalize()

	return readFlatBuffer(t, b, outputs[0])
}

func checkFloat32Slice(t *testing.T, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("length mismatch: want %d, got %d", len(want), len(got))
	}
	for i := range want {
		diff := math.Abs(float64(want[i]) - float64(got[i]))
		if diff > tol || math.IsNaN(diff) {
			t.Fatalf("mismatch at index %d: want %v, got %v (diff=%v > tol=%v)", i, want[i], got[i], diff, tol)
		}
	}
}

func checkFloat64Slice(t *testing.T, want, got []float64, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("length mismatch: want %d, got %d", len(want), len(got))
	}
	for i := range want {
		diff := math.Abs(want[i] - got[i])
		if diff > tol || math.IsNaN(diff) {
			t.Fatalf("mismatch at index %d: want %v, got %v (diff=%v > tol=%v)", i, want[i], got[i], diff, tol)
		}
	}
}

func testFusedRoPE(t *testing.T, b compute.Backend) {
	t.Run("FusedRoPE", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedRoPE)

		runF32Case := func(t *testing.T, xDims, cosDims []int, cfg compute.FusedRoPEConfig) {
			t.Helper()
			testutil.SkipIfMissingDType(t, b, dtypes.Float32)
			xF64, cosF64, sinF64 := makeRoPETestData(xDims, cosDims)
			want := f64ToF32(ropeReference(xF64, xDims, cosF64, sinF64, cosDims, cfg))
			got := execRoPE(t, b,
				f64ToF32(xF64), shapes.Make(dtypes.Float32, xDims...),
				f64ToF32(cosF64), f64ToF32(sinF64), shapes.Make(dtypes.Float32, cosDims...),
				cfg,
			).([]float32)
			checkFloat32Slice(t, want, got, 1e-5)
		}

		t.Run("SplitHalf_BSHD_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 3, 8}, []int{4, 4}, compute.FusedRoPEConfig{SeqAxis: 1})
		})

		t.Run("SplitHalf_BHSD_NegativeSeqAxis_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 3, 4, 8}, []int{4, 4}, compute.FusedRoPEConfig{SeqAxis: -2})
		})

		t.Run("Interleaved_BSHD_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 3, 8}, []int{4, 4}, compute.FusedRoPEConfig{SeqAxis: 1, Interleaved: true})
		})

		t.Run("BatchedPositions_BSHD_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 3, 8}, []int{2, 4, 4}, compute.FusedRoPEConfig{SeqAxis: 1})
		})

		t.Run("FullRankBroadcast_BSHD_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 3, 8}, []int{1, 4, 1, 4}, compute.FusedRoPEConfig{SeqAxis: 1})
		})

		t.Run("PartialRoPE_DimStart_SplitHalf_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 2, 12}, []int{4, 3}, compute.FusedRoPEConfig{SeqAxis: 1, DimStart: 2})
		})

		t.Run("PartialRoPE_DimStart_Interleaved_F32", func(t *testing.T) {
			runF32Case(t, []int{2, 4, 2, 12}, []int{4, 3}, compute.FusedRoPEConfig{SeqAxis: 1, DimStart: 2, Interleaved: true})
		})

		t.Run("LargeVectorized_F32", func(t *testing.T) {
			// headDim=256 (rotaryHalfDim=128) exercises 128-bit vectorized paths on GPU backends.
			runF32Case(t, []int{2, 5, 4, 256}, []int{5, 128}, compute.FusedRoPEConfig{SeqAxis: 1})
		})

		t.Run("Inverse_RoundTrip_F32", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.Float32)
			for _, tc := range []struct {
				name    string
				xDims   []int
				cosDims []int
				cfg     compute.FusedRoPEConfig
			}{
				{"SplitHalf", []int{2, 4, 3, 16}, []int{4, 8}, compute.FusedRoPEConfig{SeqAxis: 1}},
				{"Interleaved", []int{2, 4, 3, 16}, []int{4, 8}, compute.FusedRoPEConfig{SeqAxis: 1, Interleaved: true}},
				{"PartialDimStart", []int{2, 4, 2, 12}, []int{4, 3}, compute.FusedRoPEConfig{SeqAxis: 1, DimStart: 2}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					xF64, cosF64, sinF64 := makeRoPETestData(tc.xDims, tc.cosDims)
					xIn := f64ToF32(xF64)
					cosIn := f64ToF32(cosF64)
					sinIn := f64ToF32(sinF64)
					xShape := shapes.Make(dtypes.Float32, tc.xDims...)
					cosShape := shapes.Make(dtypes.Float32, tc.cosDims...)

					builder := b.Builder("test_fused_rope_roundtrip")
					mainFn := builder.Main()
					px, _ := mainFn.Parameter("x", xShape, nil)
					pcos, _ := mainFn.Parameter("cos", cosShape, nil)
					psin, _ := mainFn.Parameter("sin", cosShape, nil)
					y, err := mainFn.FusedRoPE(px, pcos, psin, tc.cfg)
					skipIfFusedNotImplemented(t, b, err)
					if err != nil {
						t.Fatalf("forward FusedRoPE failed: %+v", err)
					}
					invCfg := tc.cfg
					invCfg.Inverse = true
					xRec, err := mainFn.FusedRoPE(y, pcos, psin, invCfg)
					skipIfFusedNotImplemented(t, b, err)
					if err != nil {
						t.Fatalf("inverse FusedRoPE failed: %+v", err)
					}
					if err := mainFn.Return([]compute.Value{xRec}, nil); err != nil {
						t.Fatalf("Return failed: %+v", err)
					}
					exec, err := builder.Compile()
					skipIfFusedNotImplemented(t, b, err)
					if err != nil {
						t.Fatalf("Compile failed: %+v", err)
					}
					defer exec.Finalize()

					xBuf, _ := b.BufferFromFlatData(0, xIn, xShape)
					defer xBuf.Finalize()
					cosBuf, _ := b.BufferFromFlatData(0, cosIn, cosShape)
					defer cosBuf.Finalize()
					sinBuf, _ := b.BufferFromFlatData(0, sinIn, cosShape)
					defer sinBuf.Finalize()
					outs, err := exec.Execute([]compute.Buffer{xBuf, cosBuf, sinBuf}, nil, 0)
					if err != nil {
						t.Fatalf("Execute failed: %+v", err)
					}
					defer outs[0].Finalize()
					gotFlat := readFlatBuffer(t, b, outs[0])
					checkFloat32Slice(t, xIn, gotFlat.([]float32), 1e-5)
				})
			}
		})

		t.Run("Float64", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.Float64)
			xDims, cosDims := []int{2, 3, 2, 8}, []int{3, 4}
			cfg := compute.FusedRoPEConfig{SeqAxis: 1}
			xF64, cosF64, sinF64 := makeRoPETestData(xDims, cosDims)
			want := ropeReference(xF64, xDims, cosF64, sinF64, cosDims, cfg)
			got := execRoPE(t, b,
				xF64, shapes.Make(dtypes.Float64, xDims...),
				cosF64, sinF64, shapes.Make(dtypes.Float64, cosDims...),
				cfg,
			).([]float64)
			checkFloat64Slice(t, want, got, 1e-12)
		})

		t.Run("Float16", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.Float16)
			xDims, cosDims := []int{2, 4, 2, 256}, []int{4, 128}
			cfg := compute.FusedRoPEConfig{SeqAxis: 1}
			xF64, cosF64, sinF64 := makeRoPETestData(xDims, cosDims)
			xF16 := f64ToF16(xF64)
			cosF16 := f64ToF16(cosF64)
			sinF16 := f64ToF16(sinF64)

			t.Run("MatchingTables", func(t *testing.T) {
				want := ropeReference(f16ToF64(xF16), xDims, f16ToF64(cosF16), f16ToF64(sinF16), cosDims, cfg)
				got := execRoPE(t, b,
					xF16, shapes.Make(dtypes.Float16, xDims...),
					cosF16, sinF16, shapes.Make(dtypes.Float16, cosDims...),
					cfg,
				).([]float16.Float16)
				checkFloat64Slice(t, want, f16ToF64(got), 5e-3)
			})

			t.Run("Float32Tables", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.Float32)
				want := ropeReference(f16ToF64(xF16), xDims, cosF64, sinF64, cosDims, cfg)
				got := execRoPE(t, b,
					xF16, shapes.Make(dtypes.Float16, xDims...),
					f64ToF32(cosF64), f64ToF32(sinF64), shapes.Make(dtypes.Float32, cosDims...),
					cfg,
				).([]float16.Float16)
				checkFloat64Slice(t, want, f16ToF64(got), 5e-3)
			})
		})

		t.Run("BFloat16", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.BFloat16)
			xDims, cosDims := []int{2, 4, 2, 256}, []int{4, 128}
			cfg := compute.FusedRoPEConfig{SeqAxis: 1}
			xF64, cosF64, sinF64 := makeRoPETestData(xDims, cosDims)
			xBF16 := f64ToBF16(xF64)
			cosBF16 := f64ToBF16(cosF64)
			sinBF16 := f64ToBF16(sinF64)

			t.Run("MatchingTables", func(t *testing.T) {
				want := ropeReference(bf16ToF64(xBF16), xDims, bf16ToF64(cosBF16), bf16ToF64(sinBF16), cosDims, cfg)
				got := execRoPE(t, b,
					xBF16, shapes.Make(dtypes.BFloat16, xDims...),
					cosBF16, sinBF16, shapes.Make(dtypes.BFloat16, cosDims...),
					cfg,
				).([]bfloat16.BFloat16)
				checkFloat64Slice(t, want, bf16ToF64(got), 3e-2)
			})

			t.Run("Float32Tables", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.Float32)
				want := ropeReference(bf16ToF64(xBF16), xDims, cosF64, sinF64, cosDims, cfg)
				got := execRoPE(t, b,
					xBF16, shapes.Make(dtypes.BFloat16, xDims...),
					f64ToF32(cosF64), f64ToF32(sinF64), shapes.Make(dtypes.Float32, cosDims...),
					cfg,
				).([]bfloat16.BFloat16)
				checkFloat64Slice(t, want, bf16ToF64(got), 3e-2)
			})
		})

		t.Run("DynamicShape", func(t *testing.T) {
			testutil.SkipIfMissingDynamicShapes(t, b)
			testutil.SkipIfMissingDType(t, b, dtypes.Float32)

			const heads, headDim, halfDim = 4, 16, 8
			cfg := compute.FusedRoPEConfig{SeqAxis: 1}

			builder := b.Builder("test_fused_rope_dynamic")
			mainFn := builder.Main()
			xParamShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, heads, headDim}, []string{"batch", "seq", "", ""})
			cosParamShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, halfDim}, []string{"seq", ""})
			px, err := mainFn.Parameter("x", xParamShape, nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}
			pcos, err := mainFn.Parameter("cos", cosParamShape, nil)
			if err != nil {
				t.Fatalf("Parameter(cos) failed: %+v", err)
			}
			psin, err := mainFn.Parameter("sin", cosParamShape, nil)
			if err != nil {
				t.Fatalf("Parameter(sin) failed: %+v", err)
			}
			out, err := mainFn.FusedRoPE(px, pcos, psin, cfg)
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedRoPE failed: %+v", err)
			}
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("Return failed: %+v", err)
			}
			exec, err := builder.Compile()
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			// Execute the same compiled executable with two different dynamic (batch, seq) sizes.
			for _, dims := range [][2]int{{2, 3}, {3, 5}} {
				batch, seq := dims[0], dims[1]
				xDims := []int{batch, seq, heads, headDim}
				cosDims := []int{seq, halfDim}
				xF64, cosF64, sinF64 := makeRoPETestData(xDims, cosDims)
				want := f64ToF32(ropeReference(xF64, xDims, cosF64, sinF64, cosDims, cfg))

				xBuf, _ := b.BufferFromFlatData(0, f64ToF32(xF64), shapes.Make(dtypes.Float32, xDims...))
				cosBuf, _ := b.BufferFromFlatData(0, f64ToF32(cosF64), shapes.Make(dtypes.Float32, cosDims...))
				sinBuf, _ := b.BufferFromFlatData(0, f64ToF32(sinF64), shapes.Make(dtypes.Float32, cosDims...))
				outs, err := exec.Execute([]compute.Buffer{xBuf, cosBuf, sinBuf}, nil, 0)
				xBuf.Finalize()
				cosBuf.Finalize()
				sinBuf.Finalize()
				if err != nil {
					t.Fatalf("Execute(%dx%d) failed: %+v", batch, seq, err)
				}
				gotFlat := readFlatBuffer(t, b, outs[0])
				outs[0].Finalize()
				checkFloat32Slice(t, want, gotFlat.([]float32), 1e-5)
			}
		})
	})
}
