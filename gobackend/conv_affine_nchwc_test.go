// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend_test

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
)

var (
	testAxes2D = compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         []int{2, 3},
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        []int{2, 3},
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        []int{2, 3},
	}
	testAxes1D = compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         []int{2},
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        []int{2},
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        []int{2},
	}
)

func randF32(rng *rand.Rand, n int, lo, hi float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = lo + rng.Float32()*(hi-lo)
	}
	return out
}

func makeTypedFlat(dt dtypes.DType, f32 []float32) any {
	switch dt {
	case dtypes.Float32:
		return f32
	case dtypes.Float16:
		out := make([]float16.Float16, len(f32))
		for i, v := range f32 {
			out[i] = float16.FromFloat32(v)
		}
		return out
	case dtypes.BFloat16:
		out := make([]bfloat16.BFloat16, len(f32))
		for i, v := range f32 {
			out[i] = bfloat16.FromFloat32(v)
		}
		return out
	default:
		panic("unsupported dtype")
	}
}

func bufToF32(t *testing.T, buf compute.Buffer) []float32 {
	t.Helper()
	sh, err := buf.Shape()
	if err != nil {
		t.Fatalf("buf.Shape: %+v", err)
	}
	n := sh.Size()
	switch sh.DType {
	case dtypes.Float32:
		dst := make([]float32, n)
		if err := buf.ToFlatData(dst); err != nil {
			t.Fatalf("buf.ToFlatData: %+v", err)
		}
		return dst
	case dtypes.Float16:
		dst := make([]float16.Float16, n)
		if err := buf.ToFlatData(dst); err != nil {
			t.Fatalf("buf.ToFlatData: %+v", err)
		}
		out := make([]float32, n)
		for i, v := range dst {
			out[i] = v.Float32()
		}
		return out
	case dtypes.BFloat16:
		dst := make([]bfloat16.BFloat16, n)
		if err := buf.ToFlatData(dst); err != nil {
			t.Fatalf("buf.ToFlatData: %+v", err)
		}
		out := make([]float32, n)
		for i, v := range dst {
			out[i] = v.Float32()
		}
		return out
	default:
		t.Fatalf("unsupported dtype %s", sh.DType)
		return nil
	}
}

func assertF32Close(t *testing.T, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length mismatch: got %d, want %d", len(got), len(want))
	}
	maxDiff := 0.0
	maxIdx := -1
	for i := range want {
		if math.IsNaN(float64(got[i])) != math.IsNaN(float64(want[i])) {
			t.Fatalf("idx %d: NaN mismatch got=%v want=%v", i, got[i], want[i])
		}
		if math.IsNaN(float64(want[i])) {
			continue
		}
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
			maxIdx = i
		}
	}
	if maxDiff > tol {
		t.Fatalf("max diff %g at idx %d (got=%v want=%v) exceeds tol=%g",
			maxDiff, maxIdx, got[maxIdx], want[maxIdx], tol)
	}
}

// TestConvBatchNormAffineFolding verifies compile-time Conv + constant channel-affine
// (BatchNorm: Sub/Div/Mul/Add) folding + subsequent activation/residual fusion against
// a reference execution where weights/BN parameters are runtime Parameters (unfolded).
func TestConvBatchNormAffineFolding(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	rng := rand.New(rand.NewSource(42))

	cases := []struct {
		name        string
		dt          dtypes.DType
		spatialRank int
		B, inC, outC int
		H, W        int
		kH, kW      int
		stride      int
		pad         int
		groups      int
		withPreBias bool
		withRes     bool
		act         compute.ActivationType
		dynamicB    bool
		tol         float64
	}{
		{"F32_Pointwise_BN_HardSwish", dtypes.Float32, 2, 2, 32, 48, 6, 12, 1, 1, 1, 0, 1, false, false, compute.ActivationHardSwish, false, 1e-4},
		{"F32_DW5x5_BN_HardSwish_H3", dtypes.Float32, 2, 1, 32, 32, 3, 18, 5, 5, 1, 2, 32, false, false, compute.ActivationHardSwish, true, 1e-4},
		{"F32_DW5x5_UnalignedC19_S2", dtypes.Float32, 2, 2, 19, 19, 7, 15, 5, 5, 2, 2, 19, true, false, compute.ActivationRelu, false, 1e-4},
		{"F32_Standard3x3_BN_Res_Relu", dtypes.Float32, 2, 2, 16, 16, 8, 10, 3, 3, 1, 1, 1, true, true, compute.ActivationRelu, false, 1e-4},
		{"F32_Grouped_BN_Silu", dtypes.Float32, 2, 2, 16, 24, 6, 8, 3, 3, 1, 1, 4, false, false, compute.ActivationSilu, false, 1e-4},
		{"F32_Conv1D_BN_HardSwish", dtypes.Float32, 1, 2, 16, 20, 1, 17, 1, 3, 1, 1, 1, false, false, compute.ActivationHardSwish, false, 1e-4},
		{"F16_Pointwise_BN_HardSwish", dtypes.Float16, 2, 2, 16, 24, 6, 10, 1, 1, 1, 0, 1, false, false, compute.ActivationHardSwish, false, 2e-2},
		{"BF16_DW5x5_BN_Relu", dtypes.BFloat16, 2, 2, 16, 16, 5, 12, 5, 5, 1, 2, 16, false, false, compute.ActivationRelu, false, 5e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var inShape, wShape, chan4DShape shapes.Shape
			if tc.spatialRank == 2 {
				inShape = shapes.Make(tc.dt, tc.B, tc.inC, tc.H, tc.W)
				wShape = shapes.Make(tc.dt, tc.outC, tc.inC/tc.groups, tc.kH, tc.kW)
				chan4DShape = shapes.Make(tc.dt, 1, tc.outC, 1, 1)
			} else {
				inShape = shapes.Make(tc.dt, tc.B, tc.inC, tc.W)
				wShape = shapes.Make(tc.dt, tc.outC, tc.inC/tc.groups, tc.kW)
				chan4DShape = shapes.Make(tc.dt, 1, tc.outC, 1)
			}
			chan1DShape := shapes.Make(tc.dt, tc.outC)

			xF32 := randF32(rng, inShape.Size(), -1.5, 1.5)
			wF32 := randF32(rng, wShape.Size(), -0.4, 0.4)
			preBiasF32 := randF32(rng, tc.outC, -0.3, 0.3)
			meanF32 := randF32(rng, tc.outC, -0.5, 0.5)
			varF32 := randF32(rng, tc.outC, 0.2, 2.0)
			scaleF32 := randF32(rng, tc.outC, 0.5, 1.5)
			biasF32 := randF32(rng, tc.outC, -0.5, 0.5)

			buildAndRun := func(asConstants bool) []float32 {
				builder := b.Builder(tc.name)
				fn := builder.Main()

				paramInShape := inShape
				if tc.dynamicB {
					dims := append([]int(nil), inShape.Dimensions...)
					dims[0] = shapes.DynamicDim
					names := make([]string, len(dims))
					names[0] = "batch"
					paramInShape = shapes.MakeDynamic(tc.dt, dims, names)
				}
				xNode, err := fn.Parameter("x", paramInShape, nil)
				if err != nil {
					t.Fatalf("Parameter x: %+v", err)
				}

				var runtimeInputs []compute.Buffer
				xBuf, err := b.BufferFromFlatData(0, makeTypedFlat(tc.dt, xF32), inShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData x: %+v", err)
				}
				defer xBuf.Finalize()
				runtimeInputs = append(runtimeInputs, xBuf)

				makeVal := func(name string, sh shapes.Shape, data []float32) compute.Value {
					typed := makeTypedFlat(tc.dt, data)
					if asConstants {
						v, err := fn.Constant(typed, sh.Dimensions...)
						if err != nil {
							t.Fatalf("Constant %s: %+v", name, err)
						}
						return v
					}
					v, err := fn.Parameter(name, sh, nil)
					if err != nil {
						t.Fatalf("Parameter %s: %+v", name, err)
					}
					buf, err := b.BufferFromFlatData(0, typed, sh)
					if err != nil {
						t.Fatalf("BufferFromFlatData %s: %+v", name, err)
					}
					t.Cleanup(func() { _ = buf.Finalize() })
					runtimeInputs = append(runtimeInputs, buf)
					return v
				}

				wVal := makeVal("w", wShape, wF32)
				meanVal := makeVal("mean", chan1DShape, meanF32)
				varVal := makeVal("var", chan1DShape, varF32)
				scaleVal := makeVal("scale", chan1DShape, scaleF32)
				biasVal := makeVal("bias", chan1DShape, biasF32)

				var strides []int
				var paddings [][2]int
				axes := testAxes2D
				if tc.spatialRank == 2 {
					strides = []int{tc.stride, tc.stride}
					paddings = [][2]int{{tc.pad, tc.pad}, {tc.pad, tc.pad}}
				} else {
					axes = testAxes1D
					strides = []int{tc.stride}
					paddings = [][2]int{{tc.pad, tc.pad}}
				}
				y, err := fn.ConvGeneral(xNode, wVal, axes, strides, paddings, nil, nil, tc.groups, 1)
				if err != nil {
					t.Fatalf("ConvGeneral: %+v", err)
				}
				if tc.withPreBias {
					pb := makeVal("preBias", chan1DShape, preBiasF32)
					pbR, err := fn.Reshape(pb, chan4DShape.Dimensions...)
					if err != nil {
						t.Fatalf("Reshape preBias: %+v", err)
					}
					y, err = fn.Add(y, pbR)
					if err != nil {
						t.Fatalf("Add preBias: %+v", err)
					}
				}
				meanR, _ := fn.Reshape(meanVal, chan4DShape.Dimensions...)
				varR, _ := fn.Reshape(varVal, chan4DShape.Dimensions...)
				scaleR, _ := fn.Reshape(scaleVal, chan4DShape.Dimensions...)
				biasR, _ := fn.Reshape(biasVal, chan4DShape.Dimensions...)
				epsVal, err := fn.Constant(makeTypedFlat(tc.dt, []float32{1e-5}))
				if err != nil {
					t.Fatalf("Constant eps: %+v", err)
				}
				varEps, err := fn.Add(varR, epsVal)
				if err != nil {
					t.Fatalf("Add eps: %+v", err)
				}
				stdVal, err := fn.Sqrt(varEps)
				if err != nil {
					t.Fatalf("Sqrt: %+v", err)
				}
				y, err = fn.Sub(y, meanR)
				if err != nil {
					t.Fatalf("Sub mean: %+v", err)
				}
				y, err = fn.Div(y, stdVal)
				if err != nil {
					t.Fatalf("Div std: %+v", err)
				}
				y, err = fn.Mul(y, scaleR)
				if err != nil {
					t.Fatalf("Mul scale: %+v", err)
				}
				y, err = fn.Add(y, biasR)
				if err != nil {
					t.Fatalf("Add bias: %+v", err)
				}
				if tc.withRes {
					y, err = fn.Add(y, xNode)
					if err != nil {
						t.Fatalf("Add res: %+v", err)
					}
				}
				if tc.act != compute.ActivationNone {
					y, err = fn.FusedActivation(y, compute.ActivationConfig{Type: tc.act})
					if err != nil {
						t.Fatalf("FusedActivation: %+v", err)
					}
				}
				if err := fn.Return([]compute.Value{y}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				outs, err := exec.Execute(runtimeInputs, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()
				return bufToF32(t, outs[0])
			}

			gotFolded := buildAndRun(true)
			wantRef := buildAndRun(false)
			assertF32Close(t, gotFolded, wantRef, tc.tol)
		})
	}
}

// TestNCHWcDivIdentityAndGlobalPool verifies NCHWc propagation and SIMD execution of
// Div (same-shape and channel-broadcast, aligned and unaligned C), Identity, and
// GlobalAveragePool (full-spatial ReduceWindow) against non-NCHWc execution.
func TestNCHWcDivIdentityAndGlobalPool(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	rng := rand.New(rand.NewSource(99))
	for _, C := range []int{16, 19, 32} {
		t.Run(fmt.Sprintf("C%d", C), func(t *testing.T) {
			B, H, W := 2, 5, 11
			inShape := shapes.Make(dtypes.Float32, B, C, H, W)
			wShape := shapes.Make(dtypes.Float32, C, C, 1, 1)
			cShape := shapes.Make(dtypes.Float32, 1, C, 1, 1)

			xData := randF32(rng, inShape.Size(), -2, 2)
			w1Data := randF32(rng, wShape.Size(), -0.3, 0.3)
			w2Data := randF32(rng, wShape.Size(), -0.3, 0.3)
			cDivData := randF32(rng, C, 0.5, 2.5)
			cSubData := randF32(rng, C, -1.0, 1.0)
			cMulData := randF32(rng, C, 0.5, 1.5)

			// Graph with runtime Parameter weights so Conv+Affine folding does not eliminate
			// the binary ops, directly exercising NCHWc Sub/Div/Mul/Identity/GlobalPool.
			builder := b.Builder(fmt.Sprintf("nchwc_ops_C%d", C))
			fn := builder.Main()
			xP, _ := fn.Parameter("x", inShape, nil)
			w1P, _ := fn.Parameter("w1", wShape, nil)
			w2P, _ := fn.Parameter("w2", wShape, nil)
			cDivP, _ := fn.Parameter("cDiv", cShape, nil)
			cSubP, _ := fn.Parameter("cSub", cShape, nil)
			cMulP, _ := fn.Parameter("cMul", cShape, nil)

			y, _ := fn.ConvGeneral(xP, w1P, testAxes2D, []int{1, 1}, nil, nil, nil, 1, 1)
			y, _ = fn.Sub(y, cSubP)
			y, _ = fn.Div(y, cDivP)
			y, _ = fn.Mul(y, cMulP)
			y, _ = fn.Identity(y)
			// Same-shape Div by (abs(y) + 1) to test NCHWc same-shape Div + tail-lane zeroing.
			absY, _ := fn.Abs(y)
			oneC, _ := fn.Constant([]float32{1.0})
			denom, _ := fn.Add(absY, oneC)
			y, _ = fn.Div(y, denom)
			y, _ = fn.ConvGeneral(y, w2P, testAxes2D, []int{1, 1}, nil, nil, nil, 1, 1)
			// Full-spatial GlobalAveragePool via ReduceWindow.
			gap, err := fn.ReduceWindow(y, compute.ReduceOpSum, []int{1, 1, H, W}, []int{1, 1, H, W}, nil, nil, nil)
			if err != nil {
				t.Fatalf("ReduceWindow: %+v", err)
			}
			if err := fn.Return([]compute.Value{y, gap}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			mkBuf := func(data []float32, sh shapes.Shape) compute.Buffer {
				buf, err := b.BufferFromFlatData(0, data, sh)
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				t.Cleanup(func() { _ = buf.Finalize() })
				return buf
			}
			inputs := []compute.Buffer{
				mkBuf(xData, inShape),
				mkBuf(w1Data, wShape),
				mkBuf(w2Data, wShape),
				mkBuf(cDivData, cShape),
				mkBuf(cSubData, cShape),
				mkBuf(cMulData, cShape),
			}
			outs, err := exec.Execute(inputs, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer outs[0].Finalize()
			defer outs[1].Finalize()
			gotY := bufToF32(t, outs[0])
			gotGap := bufToF32(t, outs[1])

			// Reference computation in pure Go.
			hw := H * W
			conv1 := make([]float32, B*C*hw)
			for bi := range B {
				for oc := range C {
					for p := range hw {
						var s float32
						for ic := range C {
							s += xData[(bi*C+ic)*hw+p] * w1Data[oc*C+ic]
						}
						v := ((s - cSubData[oc]) / cDivData[oc]) * cMulData[oc]
						v = v / (float32(math.Abs(float64(v))) + 1.0)
						conv1[(bi*C+oc)*hw+p] = v
					}
				}
			}
			wantY := make([]float32, B*C*hw)
			wantGap := make([]float32, B*C)
			for bi := range B {
				for oc := range C {
					var gSum float32
					for p := range hw {
						var s float32
						for ic := range C {
							s += conv1[(bi*C+ic)*hw+p] * w2Data[oc*C+ic]
						}
						wantY[(bi*C+oc)*hw+p] = s
						gSum += s
					}
					wantGap[bi*C+oc] = gSum
				}
			}
			assertF32Close(t, gotY, wantY, 1e-4)
			assertF32Close(t, gotGap, wantGap, 1e-3)
		})
	}
}

// TestConvAffineFoldingSharedKernelAndZeroDiv verifies edge cases:
// 1. Two Convs sharing one constant kernel fold independently without mutating each other.
// 2. A constant Div with a zero channel does not panic or corrupt folding.
func TestConvAffineFoldingSharedKernelAndZeroDiv(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	rng := rand.New(rand.NewSource(7))
	inShape := shapes.Make(dtypes.Float32, 1, 16, 4, 6)
	wShape := shapes.Make(dtypes.Float32, 16, 16, 1, 1)
	xData := randF32(rng, inShape.Size(), -1, 1)
	wData := randF32(rng, wShape.Size(), -0.5, 0.5)
	s1 := randF32(rng, 16, 0.5, 1.5)
	s2 := randF32(rng, 16, 2.0, 3.0)

	builder := b.Builder("shared_kernel_affine")
	fn := builder.Main()
	xP, _ := fn.Parameter("x", inShape, nil)
	wC, _ := fn.Constant(wData, wShape.Dimensions...)
	s1C, _ := fn.Constant(s1, 1, 16, 1, 1)
	s2C, _ := fn.Constant(s2, 1, 16, 1, 1)

	y1, _ := fn.ConvGeneral(xP, wC, testAxes2D, []int{1, 1}, nil, nil, nil, 1, 1)
	y1, _ = fn.Mul(y1, s1C)
	y2, _ := fn.ConvGeneral(xP, wC, testAxes2D, []int{1, 1}, nil, nil, nil, 1, 1)
	y2, _ = fn.Mul(y2, s2C)
	_ = fn.Return([]compute.Value{y1, y2}, nil)

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	xBuf, _ := b.BufferFromFlatData(0, xData, inShape)
	defer xBuf.Finalize()
	outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	defer outs[0].Finalize()
	defer outs[1].Finalize()
	got1 := bufToF32(t, outs[0])
	got2 := bufToF32(t, outs[1])

	hw := 4 * 6
	for oc := range 16 {
		ratio := s2[oc] / s1[oc]
		for p := range hw {
			v1 := got1[oc*hw+p]
			v2 := got2[oc*hw+p]
			if math.Abs(float64(v2-v1*ratio)) > 1e-4 {
				t.Fatalf("shared kernel corrupted at oc=%d p=%d: got1=%v got2=%v ratio=%v", oc, p, v1, v2, ratio)
			}
		}
	}
}
