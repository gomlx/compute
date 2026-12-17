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

func TestConvNCHWMatchesGeneric(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("failed to create gobackend: %+v", err)
	}
	backend := beAny.(*gobackend.Backend)
	defer backend.Finalize()

	axes1D := compute.ConvolveAxesConfig{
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
	axes2D := compute.ConvolveAxesConfig{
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
		spatialRank       int
		B, inC, outC      int
		inH, inW          int
		kH, kW            int
		strideH, strideW  int
		padTop, padBottom int
		padLeft, padRight int
		dilH, dilW        int
		groups            int
	}{
		{"1D_NCW_K3_Pad", 1, 2, 8, 12, 1, 25, 1, 3, 1, 1, 0, 0, 1, 1, 1, 1, 1},
		{"1D_NCW_K1_Direct", 1, 2, 16, 32, 1, 40, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"1D_NCW_Grouped_Stride2", 1, 2, 12, 18, 1, 23, 1, 5, 1, 2, 0, 0, 2, 1, 1, 1, 3},
		{"2D_1x1_Direct", 2, 2, 32, 64, 14, 14, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"2D_1x1_Stride2", 2, 2, 16, 24, 15, 17, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1},
		{"2D_3x3_Padded", 2, 2, 16, 32, 18, 20, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		{"2D_3x3_GrayscaleInC1", 2, 2, 1, 16, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		{"2D_3x3_Stride2_AsymPad", 2, 2, 12, 24, 19, 21, 3, 3, 2, 2, 0, 1, 1, 2, 1, 1, 1},
		{"2D_4x4_ConvNeXtStem", 2, 2, 3, 48, 32, 32, 4, 4, 4, 4, 0, 0, 0, 0, 1, 1, 1},
		{"2D_3x5_Dilated", 2, 1, 8, 16, 15, 19, 3, 5, 1, 1, 2, 2, 4, 4, 2, 2, 1},
		{"2D_Grouped_G4", 2, 2, 16, 32, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 4},
		{"2D_AllPadBorder", 2, 1, 4, 8, 3, 3, 3, 3, 1, 1, 5, 5, 5, 5, 1, 1, 1},
		{"2D_1x1_Spatial1x1_SE_B1", 2, 1, 96, 24, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"2D_1x1_Spatial1x1_SE_B16", 2, 16, 96, 144, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"2D_1x1_BatchedSmall_B8", 2, 8, 48, 96, 7, 7, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"2D_1x1_BatchedLarge_MultiRHS", 2, 4, 144, 64, 28, 28, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"2D_1x1_SingleBatchGrouped", 2, 1, 32, 48, 14, 14, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 8},
		{"2D_3x3_Stride2_TiledStem", 2, 4, 3, 16, 112, 112, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1},
		{"2D_4x4_Stride4_TiledStem", 2, 4, 3, 32, 112, 112, 4, 4, 4, 4, 0, 0, 0, 0, 1, 1, 1},
	}

	rng := rand.New(rand.NewSource(24680))
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var inShape, kerShape shapes.Shape
			var axes compute.ConvolveAxesConfig
			var strides, kernelDilations []int
			var paddings [][2]int
			if tc.spatialRank == 1 {
				inShape = shapes.Make(dtypes.Float32, tc.B, tc.inC, tc.inW)
				kerShape = shapes.Make(dtypes.Float32, tc.outC, tc.inC/tc.groups, tc.kW)
				axes = axes1D
				strides = []int{tc.strideW}
				paddings = [][2]int{{tc.padLeft, tc.padRight}}
				kernelDilations = []int{tc.dilW}
			} else {
				inShape = shapes.Make(dtypes.Float32, tc.B, tc.inC, tc.inH, tc.inW)
				kerShape = shapes.Make(dtypes.Float32, tc.outC, tc.inC/tc.groups, tc.kH, tc.kW)
				axes = axes2D
				strides = []int{tc.strideH, tc.strideW}
				paddings = [][2]int{{tc.padTop, tc.padBottom}, {tc.padLeft, tc.padRight}}
				kernelDilations = []int{tc.dilH, tc.dilW}
			}

			inData := make([]float32, inShape.Size())
			for i := range inData {
				inData[i] = rng.Float32()*2 - 1
			}
			kerData := make([]float32, kerShape.Size())
			for i := range kerData {
				kerData[i] = rng.Float32()*2 - 1
			}

			builder := backend.Builder(tc.name)
			mainFn := builder.Main()
			pIn, err := mainFn.Parameter("in", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter(in): %+v", err)
			}
			pKer, err := mainFn.Parameter("ker", kerShape, nil)
			if err != nil {
				t.Fatalf("Parameter(ker): %+v", err)
			}
			outVal, err := mainFn.ConvGeneral(pIn, pKer, axes, strides, paddings, nil, kernelDilations, tc.groups, 1)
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

			gotBuf, err := execConvNCHW(backend, node, inputs, nil)
			if err != nil {
				t.Fatalf("execConvNCHW failed: %+v", err)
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
			if maxDiff > 1e-3 {
				t.Fatalf("%s: max diff %g at index %d (got=%g, want=%g)",
					fmt.Sprintf("%+v", tc), maxDiff, maxIdx, got[maxIdx], want[maxIdx])
			}
		})
	}
}
