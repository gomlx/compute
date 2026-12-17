// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestConv2DDepthwiseMatchesGeneric(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("failed to create gobackend: %+v", err)
	}
	backend := beAny.(*gobackend.Backend)
	defer backend.Finalize()

	axesNHWC := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  2,
		KernelOutputChannels: 3,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}
	axesNCHW := compute.ConvolveAxesConfig{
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

	testCases := []struct {
		name              string
		B, inH, inW, C    int
		kH, kW            int
		strideH, strideW  int
		padTop, padBottom int
		padLeft, padRight int
		dilH, dilW        int
	}{
		{"Small_K1x1_OddC", 1, 7, 9, 13, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1},
		{"Small_K3x3_OddC_NoPad", 2, 10, 11, 19, 3, 3, 1, 1, 0, 0, 0, 0, 1, 1},
		{"Small_K3x3_Padded_Tail", 2, 11, 13, 35, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"Small_K3x3_Stride2_AsymPad", 2, 14, 15, 29, 3, 3, 2, 2, 0, 1, 1, 2, 1, 1},
		{"Small_K3x5_Dilated", 1, 12, 17, 21, 3, 5, 1, 1, 2, 2, 4, 4, 2, 2},
		{"Small_AllPadBorder", 1, 3, 3, 17, 5, 5, 1, 1, 6, 6, 6, 6, 1, 1},
		{"Narrow_7x7_K7x7", 2, 7, 7, 48, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"Narrow_14x14_K7x7", 2, 14, 14, 64, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"MobileNetV2_28x28_K3x3_S1", 2, 28, 28, 73, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
		{"MobileNetV2_56x56_K3x3_S2", 2, 56, 56, 48, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1},
		{"ConvNeXt_28x28_K7x7_Parallel", 2, 28, 28, 96, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1},
		{"PPHGNet_24x24_K5x5_Parallel", 2, 24, 24, 128, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"MobileNetV3_7x7_K5x5_S1", 2, 7, 7, 64, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"MobileNetV3_14x14_K5x5_S1", 2, 14, 14, 64, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1},
		{"MobileNetV3_14x14_K5x5_S2", 2, 14, 14, 64, 5, 5, 2, 2, 2, 2, 2, 2, 1, 1},
		{"MobileNetV3_28x28_K5x5_S2", 2, 28, 28, 48, 5, 5, 2, 2, 2, 2, 2, 2, 1, 1},
		{"MobileNetV3_112x112_K3x3_S2", 2, 112, 112, 16, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1},
	}

	rng := rand.New(rand.NewSource(67890))
	for _, layout := range []string{"NHWC", "NCHW"} {
		t.Run(layout, func(t *testing.T) {
			for _, tc := range testCases {
				t.Run(tc.name, func(t *testing.T) {
					var inShape, kerShape shapes.Shape
					var axes compute.ConvolveAxesConfig
					if layout == "NHWC" {
						inShape = shapes.Make(dtypes.Float32, tc.B, tc.inH, tc.inW, tc.C)
						kerShape = shapes.Make(dtypes.Float32, tc.kH, tc.kW, 1, tc.C)
						axes = axesNHWC
					} else {
						inShape = shapes.Make(dtypes.Float32, tc.B, tc.C, tc.inH, tc.inW)
						kerShape = shapes.Make(dtypes.Float32, tc.C, 1, tc.kH, tc.kW)
						axes = axesNCHW
					}

					inData := make([]float32, inShape.Size())
					for i := range inData {
						inData[i] = rng.Float32()*2 - 1
					}
					kerData := make([]float32, kerShape.Size())
					for i := range kerData {
						kerData[i] = rng.Float32()*2 - 1
					}

					builder := backend.Builder(layout + "_" + tc.name)
					mainFn := builder.Main()
					pIn, err := mainFn.Parameter("in", inShape, nil)
					if err != nil {
						t.Fatalf("Parameter(in): %+v", err)
					}
					pKer, err := mainFn.Parameter("ker", kerShape, nil)
					if err != nil {
						t.Fatalf("Parameter(ker): %+v", err)
					}
					outVal, err := mainFn.ConvGeneral(
						pIn, pKer, axes,
						[]int{tc.strideH, tc.strideW},
						[][2]int{{tc.padTop, tc.padBottom}, {tc.padLeft, tc.padRight}},
						nil,
						[]int{tc.dilH, tc.dilW},
						tc.C, 1,
					)
					if err != nil {
						t.Fatalf("ConvGeneral: %+v", err)
					}
					node := outVal.(*gobackend.Node)

					inBufAny, err := backend.BufferFromFlatData(0, inData, inShape)
					if err != nil {
						t.Fatalf("BufferFromFlatData(in): %+v", err)
					}
					defer inBufAny.Finalize()
					kerBufAny, err := backend.BufferFromFlatData(0, kerData, kerShape)
					if err != nil {
						t.Fatalf("BufferFromFlatData(ker): %+v", err)
					}
					defer kerBufAny.Finalize()

					inputs := []*gobackend.Buffer{inBufAny.(*gobackend.Buffer), kerBufAny.(*gobackend.Buffer)}

					gotBuf, err := execConv2DDepthwise(backend, node, inputs, nil)
					if err != nil {
						t.Fatalf("execConv2DDepthwise failed: %+v", err)
					}
					defer gotBuf.Finalize()

					wantBuf, err := ExecConvGeneral(backend, node, inputs, nil)
					if err != nil {
						t.Fatalf("ExecConvGeneral failed: %+v", err)
					}
					defer wantBuf.Finalize()

					got := gotBuf.Flat.([]float32)
					want := wantBuf.Flat.([]float32)
					if len(got) != len(want) {
						t.Fatalf("length mismatch: got %d, want %d", len(got), len(want))
					}
					var maxDiff float64
					maxIdx := -1
					for i := range want {
						diff := math.Abs(float64(got[i] - want[i]))
						if diff > maxDiff {
							maxDiff = diff
							maxIdx = i
						}
					}
					if maxDiff > 1e-4 {
						t.Fatalf("%s/%s: max diff %g at index %d (got=%g, want=%g)",
							layout, fmt.Sprintf("%+v", tc), maxDiff, maxIdx, got[maxIdx], want[maxIdx])
					}
				})
			}
		})
	}
}
