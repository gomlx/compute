// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestQuantizedDensePreQuantPanelMatchesScalar(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	backend := beAny.(*gobackend.Backend)
	defer backend.Finalize()

	rng := rand.New(rand.NewSource(20261217))

	type testCase struct {
		name         string
		M, K, N      int
		xDType       dtypes.DType
		wDType       dtypes.DType
		layout       compute.DenseLayout
		xPerRow      bool
		hasXZP       bool
		wZPMode      string // "none", "scalar", "per_col"
		biasMode     string // "none", "f32", "i32"
		act          compute.ActivationType
		constWeights bool
	}

	cases := []testCase{
		// ConvNeXt-style Uint8 x Uint8 with per-channel wZP, scalar xScale/xZP, f32 bias, GELU.
		{"U8xU8_IO_PerColWZP_F32Bias_GELU_Cached", 19, 96, 384, dtypes.Uint8, dtypes.Uint8, compute.DenseLayoutInputOutputs, false, true, "per_col", "f32", compute.ActivationGelu, true},
		// Multi-sub-block K > 512 (triggers kBlock=256 splitting) with non-multiple-of-16 N.
		{"U8xU8_IO_LargeK771_TailN53_Cached", 11, 771, 53, dtypes.Uint8, dtypes.Uint8, compute.DenseLayoutInputOutputs, false, true, "per_col", "f32", compute.ActivationNone, true},
		// Uint8 x Int8 without wZP (ConvNeXt int8 variant).
		{"U8xI8_IO_NoWZP_F32Bias_Cached", 17, 130, 67, dtypes.Uint8, dtypes.Int8, compute.DenseLayoutInputOutputs, false, true, "none", "f32", compute.ActivationNone, true},
		// Int8 x Int8 OutputsInput layout with scalar wZP and Int32 bias (wScale must stay alive for Int32 bias).
		{"I8xI8_OI_ScalarWZP_I32Bias_Cached", 9, 65, 37, dtypes.Int8, dtypes.Int8, compute.DenseLayoutOutputsInput, false, true, "scalar", "i32", compute.ActivationNone, true},
		// Per-row xScale and xZP (non-scalar path, cannot fold into cfg.Bias).
		{"U8xU8_IO_PerRowX_PerColWZP_GELU_Uncached", 13, 128, 49, dtypes.Uint8, dtypes.Uint8, compute.DenseLayoutInputOutputs, true, true, "per_col", "f32", compute.ActivationGelu, false},
		// Int8 x Uint8 with no xZP, per-row xScale, Int32 bias.
		{"I8xU8_OI_PerRowX_NoXZP_I32Bias", 7, 73, 35, dtypes.Int8, dtypes.Uint8, compute.DenseLayoutOutputsInput, true, false, "per_col", "i32", compute.ActivationNone, true},
		// M == 1 decode with boundary values (-128, 0, 127, 255).
		{"U8xI8_M1_ExtremeValues", 1, 260, 33, dtypes.Uint8, dtypes.Int8, compute.DenseLayoutInputOutputs, false, true, "scalar", "f32", compute.ActivationNone, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			M, K, N := tc.M, tc.K, tc.N

			// Build x data including extreme values (-128/127 or 0/255).
			var xFlat any
			xVals := make([]int32, M*K)
			if tc.xDType == dtypes.Uint8 {
				u := make([]uint8, M*K)
				for i := range u {
					switch i {
					case 0:
						u[i] = 0
					case 1:
						u[i] = 255
					case 2:
						u[i] = 128
					default:
						u[i] = uint8(rng.Intn(256))
					}
					xVals[i] = int32(u[i])
				}
				xFlat = u
			} else {
				s := make([]int8, M*K)
				for i := range s {
					switch i {
					case 0:
						s[i] = -128
					case 1:
						s[i] = 127
					case 2:
						s[i] = 0
					default:
						s[i] = int8(rng.Intn(256) - 128)
					}
					xVals[i] = int32(s[i])
				}
				xFlat = s
			}

			// Build weight data.
			wShape := shapes.Make(tc.wDType, K, N)
			if tc.layout == compute.DenseLayoutOutputsInput {
				wShape = shapes.Make(tc.wDType, N, K)
			}
			var wFlat any
			wVals := make([]int32, K*N)
			if tc.wDType == dtypes.Uint8 {
				u := make([]uint8, K*N)
				for i := range u {
					switch i {
					case 0:
						u[i] = 255
					case 1:
						u[i] = 0
					default:
						u[i] = uint8(rng.Intn(256))
					}
					wVals[i] = int32(u[i])
				}
				wFlat = u
			} else {
				s := make([]int8, K*N)
				for i := range s {
					switch i {
					case 0:
						s[i] = -128
					case 1:
						s[i] = 127
					default:
						s[i] = int8(rng.Intn(256) - 128)
					}
					wVals[i] = int32(s[i])
				}
				wFlat = s
			}

			// Build wScale [1, N] (IO) or [N, 1] (OI).
			wScaleData := make([]float32, N)
			for i := range N {
				wScaleData[i] = 0.005 + rng.Float32()*0.02
			}
			wScaleShape := shapes.Make(dtypes.Float32, 1, N)
			if tc.layout == compute.DenseLayoutOutputsInput {
				wScaleShape = shapes.Make(dtypes.Float32, N, 1)
			}

			// Build wZP.
			var wZPFlat any
			var wZPShape shapes.Shape
			wZPVals := make([]int32, N)
			switch tc.wZPMode {
			case "scalar":
				if tc.wDType == dtypes.Uint8 {
					wZPFlat = []uint8{127}
					wZPShape = shapes.Make(dtypes.Uint8, 1)
					for i := range N {
						wZPVals[i] = 127
					}
				} else {
					wZPFlat = []int8{-3}
					wZPShape = shapes.Make(dtypes.Int8, 1)
					for i := range N {
						wZPVals[i] = -3
					}
				}
			case "per_col":
				if tc.wDType == dtypes.Uint8 {
					u := make([]uint8, N)
					for i := range N {
						u[i] = uint8(100 + rng.Intn(55))
						wZPVals[i] = int32(u[i])
					}
					wZPFlat = u
				} else {
					s := make([]int8, N)
					for i := range N {
						s[i] = int8(rng.Intn(21) - 10)
						wZPVals[i] = int32(s[i])
					}
					wZPFlat = s
				}
				if tc.layout == compute.DenseLayoutInputOutputs {
					wZPShape = shapes.Make(tc.wDType, 1, N)
				} else {
					wZPShape = shapes.Make(tc.wDType, N, 1)
				}
			}

			// Build xScale and xZP.
			var xScaleData []float32
			var xScaleShape shapes.Shape
			if tc.xPerRow {
				xScaleData = make([]float32, M)
				for i := range M {
					xScaleData[i] = 0.01 + rng.Float32()*0.03
				}
				xScaleShape = shapes.Make(dtypes.Float32, M, 1)
			} else {
				xScaleData = []float32{0.0175}
				xScaleShape = shapes.Make(dtypes.Float32)
			}

			var xZPFlat any
			var xZPShape shapes.Shape
			xZPVals := make([]int32, M)
			if tc.hasXZP {
				if tc.xPerRow {
					if tc.xDType == dtypes.Uint8 {
						u := make([]uint8, M)
						for i := range M {
							u[i] = uint8(110 + rng.Intn(35))
							xZPVals[i] = int32(u[i])
						}
						xZPFlat = u
					} else {
						s := make([]int8, M)
						for i := range M {
							s[i] = int8(rng.Intn(17) - 8)
							xZPVals[i] = int32(s[i])
						}
						xZPFlat = s
					}
					xZPShape = shapes.Make(tc.xDType, M, 1)
				} else {
					if tc.xDType == dtypes.Uint8 {
						xZPFlat = []uint8{123}
						for i := range M {
							xZPVals[i] = 123
						}
					} else {
						xZPFlat = []int8{-5}
						for i := range M {
							xZPVals[i] = -5
						}
					}
					xZPShape = shapes.Make(tc.xDType)
				}
			}

			// Build bias.
			var biasF32 []float32
			var biasI32 []int32
			switch tc.biasMode {
			case "f32":
				biasF32 = make([]float32, N)
				for i := range N {
					biasF32[i] = (rng.Float32()*2 - 1) * 0.5
				}
			case "i32":
				biasI32 = make([]int32, N)
				for i := range N {
					biasI32[i] = int32(rng.Intn(200) - 100)
				}
			}

			// Compute exact reference in Float64.
			want := make([]float32, M*N)
			for m := range M {
				xSc := float64(xScaleData[0])
				if tc.xPerRow {
					xSc = float64(xScaleData[m])
				}
				xZP := xZPVals[m]
				for n := range N {
					var acc int64
					for k := range K {
						xv := int64(xVals[m*K+k] - xZP)
						var wv int64
						if tc.layout == compute.DenseLayoutInputOutputs {
							wv = int64(wVals[k*N+n] - wZPVals[n])
						} else {
							wv = int64(wVals[n*K+k] - wZPVals[n])
						}
						acc += xv * wv
					}
					if biasI32 != nil {
						acc += int64(biasI32[n])
					}
					v := float64(acc) * xSc * float64(wScaleData[n])
					if biasF32 != nil {
						v += float64(biasF32[n])
					}
					if tc.act == compute.ActivationGelu {
						v = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
					}
					want[m*N+n] = float32(v)
				}
			}

			// Compile and execute twice (verifies both cold build and hot cached panel path!).
			builder := backend.Builder(fmt.Sprintf("prequant_%s", tc.name))
			fn := builder.Main()
			xParam, err := fn.Parameter("x", shapes.Make(tc.xDType, M, K), nil)
			if err != nil {
				t.Fatal(err)
			}
			var runInputs []compute.Buffer
			xBuf, _ := backend.BufferFromFlatData(0, xFlat, shapes.Make(tc.xDType, M, K))
			defer xBuf.Finalize()
			runInputs = append(runInputs, xBuf)

			var wVal, wScaleVal, wZPVal, xScaleVal, xZPVal, biasVal compute.Value
			if tc.constWeights {
				wBuf, _ := backend.BufferFromFlatData(0, wFlat, wShape)
				wVal, err = fn.ConstantFromBuffer(wBuf, true)
				if err != nil {
					t.Fatal(err)
				}
				wsBuf, _ := backend.BufferFromFlatData(0, wScaleData, wScaleShape)
				wScaleVal, err = fn.ConstantFromBuffer(wsBuf, true)
				if err != nil {
					t.Fatal(err)
				}
				if wZPFlat != nil {
					wzpBuf, _ := backend.BufferFromFlatData(0, wZPFlat, wZPShape)
					wZPVal, err = fn.ConstantFromBuffer(wzpBuf, true)
					if err != nil {
						t.Fatal(err)
					}
				}
			} else {
				wVal, _ = fn.Parameter("w", wShape, nil)
				wBuf, _ := backend.BufferFromFlatData(0, wFlat, wShape)
				defer wBuf.Finalize()
				runInputs = append(runInputs, wBuf)

				wScaleVal, _ = fn.Parameter("wScale", wScaleShape, nil)
				wsBuf, _ := backend.BufferFromFlatData(0, wScaleData, wScaleShape)
				defer wsBuf.Finalize()
				runInputs = append(runInputs, wsBuf)

				if wZPFlat != nil {
					wZPVal, _ = fn.Parameter("wZP", wZPShape, nil)
					wzpBuf, _ := backend.BufferFromFlatData(0, wZPFlat, wZPShape)
					defer wzpBuf.Finalize()
					runInputs = append(runInputs, wzpBuf)
				}
			}

			xScaleVal, _ = fn.Parameter("xScale", xScaleShape, nil)
			xsBuf, _ := backend.BufferFromFlatData(0, xScaleData, xScaleShape)
			defer xsBuf.Finalize()
			runInputs = append(runInputs, xsBuf)

			if xZPFlat != nil {
				xZPVal, _ = fn.Parameter("xZP", xZPShape, nil)
				xzpBuf, _ := backend.BufferFromFlatData(0, xZPFlat, xZPShape)
				defer xzpBuf.Finalize()
				runInputs = append(runInputs, xzpBuf)
			}
			if biasF32 != nil {
				biasVal, _ = fn.Parameter("bias", shapes.Make(dtypes.Float32, N), nil)
				bBuf, _ := backend.BufferFromFlatData(0, biasF32, shapes.Make(dtypes.Float32, N))
				defer bBuf.Finalize()
				runInputs = append(runInputs, bBuf)
			} else if biasI32 != nil {
				biasVal, _ = fn.Parameter("bias", shapes.Make(dtypes.Int32, N), nil)
				bBuf, _ := backend.BufferFromFlatData(0, biasI32, shapes.Make(dtypes.Int32, N))
				defer bBuf.Finalize()
				runInputs = append(runInputs, bBuf)
			}

			y, err := fn.FusedQuantizedDense(xParam, wVal, biasVal, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:         compute.QuantLinear,
					Scale:          wScaleVal,
					ZeroPoint:      wZPVal,
					QuantizedDType: tc.wDType,
				},
				XQuantization: &compute.Quantization{
					Scheme:         compute.QuantLinear,
					Scale:          xScaleVal,
					ZeroPoint:      xZPVal,
					QuantizedDType: tc.xDType,
				},
				Activation:   compute.ActivationConfig{Type: tc.act},
				WeightLayout: tc.layout,
			})
			if err != nil {
				t.Fatalf("FusedQuantizedDense failed: %+v", err)
			}
			_ = fn.Return([]compute.Value{y}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			for run := range 2 {
				outs, err := exec.Execute(runInputs, nil, 0)
				if err != nil {
					t.Fatalf("Execute run %d failed: %+v", run, err)
				}
				got := outs[0].(*gobackend.Buffer).Flat.([]float32)
				if ok, diff := testutil.IsInDelta(want, got, 1e-3); !ok {
					outs[0].Finalize()
					t.Fatalf("run %d mismatch:\n%s", run, diff)
				}
				outs[0].Finalize()
			}
		})
	}
}
