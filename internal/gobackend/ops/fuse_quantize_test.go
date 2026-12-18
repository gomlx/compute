// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/shapes"
)

func TestQuantizeLinearFusion(t *testing.T) {
	lengths := []int{0, 1, 7, 15, 16, 17, 63, 64, 65, 100000}

	for _, dstDT := range []dtypes.DType{dtypes.Uint8, dtypes.Int8} {
		for _, withZP := range []bool{true, false} {
			for _, useMul := range []bool{false, true} {
				name := fmt.Sprintf("%s_zp=%v_mul=%v", dstDT, withZP, useMul)
				t.Run(name, func(t *testing.T) {
					for _, n := range lengths {
						t.Run(fmt.Sprintf("N%d", n), func(t *testing.T) {
							shape := shapes.Make(dtypes.Float32, n)
							builder := backend.Builder("ql_" + name).(*gobackend.Builder)
							main := builder.Main().(*gobackend.Function)

							xNode, _ := main.Parameter("x", shape, nil)
							scaleNode, _ := main.Parameter("scale", shapes.Make(dtypes.Float32), nil)
							var zpNode compute.Value
							if withZP {
								zpNode, _ = main.Parameter("zp", shapes.Make(dtypes.Float32), nil)
							}
							loVal, hiVal := float32(0), float32(255)
							if dstDT == dtypes.Int8 {
								loVal, hiVal = -128, 127
							}
							loNode, _ := main.Constant([]float32{loVal}, 1)
							hiNode, _ := main.Constant([]float32{hiVal}, 1)
							loScalar, _ := ops.Reshape(main, loNode)
							hiScalar, _ := ops.Reshape(main, hiNode)

							var scaled compute.Value
							var err error
							if useMul {
								scaled, err = ops.Mul(main, xNode, scaleNode)
							} else {
								scaled, err = ops.Div(main, xNode, scaleNode)
							}
							if err != nil {
								t.Fatalf("scale op failed: %+v", err)
							}
							rounded, err := ops.Round(main, scaled)
							if err != nil {
								t.Fatalf("Round failed: %+v", err)
							}
							mid := rounded
							if withZP {
								mid, err = ops.Add(main, rounded, zpNode)
								if err != nil {
									t.Fatalf("Add failed: %+v", err)
								}
							}
							clamped, err := ops.Clamp(main, loScalar, mid, hiScalar)
							if err != nil {
								t.Fatalf("Clamp failed: %+v", err)
							}
							outNode, err := ops.ConvertDType(main, clamped, dstDT)
							if err != nil {
								t.Fatalf("ConvertDType failed: %+v", err)
							}
							if err := main.Return([]compute.Value{outNode}, nil); err != nil {
								t.Fatalf("Return failed: %+v", err)
							}
							exec, err := builder.Compile()
							if err != nil {
								t.Fatalf("Compile failed: %+v", err)
							}
							defer exec.Finalize()

							// Verify fusion actually triggered on the ConvertDType node.
							if outNode.(*gobackend.Node).CustomExecutor == nil {
								t.Fatalf("expected QuantizeFusion to install CustomExecutor")
							}

							xData := make([]float32, n)
							for i := range xData {
								xData[i] = float32((i%1023)-511) * 0.13
							}
							scale := float32(0.25)
							zp := float32(0)
							if withZP {
								if dstDT == dtypes.Uint8 {
									zp = 128
								} else {
									zp = -7
								}
							}

							xBuf, _ := backend.BufferFromFlatData(0, xData, shape)
							defer xBuf.Finalize()
							sBuf, _ := backend.BufferFromFlatData(0, []float32{scale}, shapes.Make(dtypes.Float32))
							defer sBuf.Finalize()
							inputs := []compute.Buffer{xBuf, sBuf}
							if withZP {
								zBuf, _ := backend.BufferFromFlatData(0, []float32{zp}, shapes.Make(dtypes.Float32))
								defer zBuf.Finalize()
								inputs = append(inputs, zBuf)
							}

							outputs, err := exec.Execute(inputs, nil, 0)
							if err != nil {
								t.Fatalf("Execute failed: %+v", err)
							}
							defer outputs[0].Finalize()

							for i, x := range xData {
								var v float32
								if useMul {
									v = x * scale
								} else {
									v = x / scale
								}
								v = float32(math.RoundToEven(float64(v))) + zp
								v = min(max(v, loVal), hiVal)
								if dstDT == dtypes.Uint8 {
									got := outputs[0].(*gobackend.Buffer).Flat.([]uint8)[i]
									if got != uint8(v) {
										t.Fatalf("idx %d (x=%v): got %d, want %d", i, x, got, uint8(v))
									}
								} else {
									got := outputs[0].(*gobackend.Buffer).Flat.([]int8)[i]
									if got != int8(v) {
										t.Fatalf("idx %d (x=%v): got %d, want %d", i, x, got, int8(v))
									}
								}
							}
						})
					}
				})
			}
		}
	}
}

func TestConvertSubInt32Fusion(t *testing.T) {
	lengths := []int{0, 1, 7, 15, 16, 17, 63, 64, 65, 100000}
	for _, srcDT := range []dtypes.DType{dtypes.Uint8, dtypes.Int8} {
		t.Run(srcDT.String(), func(t *testing.T) {
			for _, n := range lengths {
				t.Run(fmt.Sprintf("N%d", n), func(t *testing.T) {
					shape := shapes.Make(srcDT, n)
					builder := backend.Builder("convsub").(*gobackend.Builder)
					main := builder.Main().(*gobackend.Function)
					xNode, _ := main.Parameter("x", shape, nil)
					zpNode, _ := main.Parameter("zp", shapes.Make(dtypes.Int32), nil)
					xI32, err := ops.ConvertDType(main, xNode, dtypes.Int32)
					if err != nil {
						t.Fatalf("ConvertDType failed: %+v", err)
					}
					outNode, err := ops.Sub(main, xI32, zpNode)
					if err != nil {
						t.Fatalf("Sub failed: %+v", err)
					}
					_ = main.Return([]compute.Value{outNode}, nil)
					exec, err := builder.Compile()
					if err != nil {
						t.Fatalf("Compile failed: %+v", err)
					}
					defer exec.Finalize()

					if outNode.(*gobackend.Node).CustomExecutor == nil {
						t.Fatalf("expected ConvertSubInt32 fusion to install CustomExecutor")
					}

					zp := int32(128)
					zpBuf, _ := backend.BufferFromFlatData(0, []int32{zp}, shapes.Make(dtypes.Int32))
					defer zpBuf.Finalize()

					var xBuf compute.Buffer
					var u8 []uint8
					var i8 []int8
					if srcDT == dtypes.Uint8 {
						u8 = make([]uint8, n)
						for i := range u8 {
							u8[i] = uint8((i*37 + 11) & 0xFF)
						}
						xBuf, _ = backend.BufferFromFlatData(0, u8, shape)
					} else {
						i8 = make([]int8, n)
						for i := range i8 {
							i8[i] = int8(int((i*41+3)&0xFF) - 128)
						}
						xBuf, _ = backend.BufferFromFlatData(0, i8, shape)
					}
					defer xBuf.Finalize()

					outputs, err := exec.Execute([]compute.Buffer{xBuf, zpBuf}, nil, 0)
					if err != nil {
						t.Fatalf("Execute failed: %+v", err)
					}
					defer outputs[0].Finalize()

					got := outputs[0].(*gobackend.Buffer).Flat.([]int32)
					for i := range n {
						var want int32
						if srcDT == dtypes.Uint8 {
							want = int32(u8[i]) - zp
						} else {
							want = int32(i8[i]) - zp
						}
						if got[i] != want {
							t.Fatalf("idx %d: got %d, want %d", i, got[i], want)
						}
					}
				})
			}
		})
	}
}

func TestDequantizeInt32AffineFusion(t *testing.T) {
	cases := []struct {
		name      string
		dims      []int
		scaleDims []int // nil => scalar
		biasDims  []int // nil => scalar when hasBias
		hasBias   bool
		dynamicB  bool
	}{
		{"Scalar_NoBias", []int{4, 16, 14, 14}, nil, nil, false, false},
		{"Scalar_WithBias", []int{4, 16, 14, 14}, nil, nil, true, false},
		{"NCHW_PerChannel_ScaleAndBias", []int{4, 24, 28, 28}, []int{1, 24, 1, 1}, []int{1, 24, 1, 1}, true, true},
		{"NCHW_ScalarScale_PerChannelBias", []int{4, 16, 35, 35}, nil, []int{1, 16, 1, 1}, true, true},
		{"Inner1_2D_PerChannel", []int{128, 67}, []int{1, 67}, []int{1, 67}, true, true},
		{"Inner1_2D_NoBias", []int{128, 67}, []int{1, 67}, nil, false, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(dtypes.Int32, tc.dims...)
			paramShape := inShape
			if tc.dynamicB {
				dynDims := append([]int(nil), tc.dims...)
				dynDims[0] = shapes.DynamicDim
				names := make([]string, len(dynDims))
				names[0] = "batch"
				paramShape = shapes.MakeDynamic(dtypes.Int32, dynDims, names)
			}
			scaleShape := shapes.Make(dtypes.Float32)
			if tc.scaleDims != nil {
				scaleShape = shapes.Make(dtypes.Float32, tc.scaleDims...)
			}
			biasShape := shapes.Make(dtypes.Float32)
			if tc.biasDims != nil {
				biasShape = shapes.Make(dtypes.Float32, tc.biasDims...)
			}

			builder := backend.Builder("dequant_" + tc.name).(*gobackend.Builder)
			main := builder.Main().(*gobackend.Function)
			xNode, _ := main.Parameter("x", paramShape, nil)
			sNode, _ := main.Parameter("s", scaleShape, nil)
			var bNode compute.Value
			if tc.hasBias {
				bNode, _ = main.Parameter("b", biasShape, nil)
			}

			xF32, err := ops.ConvertDType(main, xNode, dtypes.Float32)
			if err != nil {
				t.Fatalf("ConvertDType failed: %+v", err)
			}
			outNode, err := ops.Mul(main, xF32, sNode)
			if err != nil {
				t.Fatalf("Mul failed: %+v", err)
			}
			if tc.hasBias {
				outNode, err = ops.Add(main, outNode, bNode)
				if err != nil {
					t.Fatalf("Add failed: %+v", err)
				}
			}
			_ = main.Return([]compute.Value{outNode}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			if outNode.(*gobackend.Node).CustomExecutor == nil {
				t.Fatalf("expected DequantizeInt32Affine fusion to install CustomExecutor")
			}

			xData := make([]int32, inShape.Size())
			for i := range xData {
				xData[i] = int32((i%2001)-1000) * 3
			}
			sData := make([]float32, scaleShape.Size())
			for i := range sData {
				sData[i] = float32(i+1) * 0.00125
			}
			xBuf, _ := backend.BufferFromFlatData(0, xData, inShape)
			defer xBuf.Finalize()
			sBuf, _ := backend.BufferFromFlatData(0, sData, scaleShape)
			defer sBuf.Finalize()
			inputs := []compute.Buffer{xBuf, sBuf}

			var bData []float32
			if tc.hasBias {
				bData = make([]float32, biasShape.Size())
				for i := range bData {
					bData[i] = float32(i-7) * 0.1
				}
				bBuf, _ := backend.BufferFromFlatData(0, bData, biasShape)
				defer bBuf.Finalize()
				inputs = append(inputs, bBuf)
			}

			outputs, err := exec.Execute(inputs, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer outputs[0].Finalize()

			got := outputs[0].(*gobackend.Buffer).Flat.([]float32)

			// Compute reference using exact elementwise float32(x)*s + b.
			chAxis := -1
			for ax, d := range tc.scaleDims {
				if d > 1 {
					chAxis = ax
				}
			}
			if chAxis < 0 {
				for ax, d := range tc.biasDims {
					if d > 1 {
						chAxis = ax
					}
				}
			}
			inner := 1
			C := 1
			if chAxis >= 0 {
				C = tc.dims[chAxis]
				for ax := chAxis + 1; ax < len(tc.dims); ax++ {
					inner *= tc.dims[ax]
				}
			}
			for i, xv := range xData {
				c := 0
				if chAxis >= 0 {
					c = (i / inner) % C
				}
				sv := sData[0]
				if len(sData) > 1 {
					sv = sData[c]
				}
				want := float32(float32(xv) * sv)
				if tc.hasBias {
					bv := bData[0]
					if len(bData) > 1 {
						bv = bData[c]
					}
					want = float32(want) + bv
				}
				if got[i] != want {
					t.Fatalf("idx %d: got %v, want %v", i, got[i], want)
				}
			}
		})
	}
}
