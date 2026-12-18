// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestConvNCHWInt32MatchesGeneric(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	backend := beAny.(*gobackend.Backend)
	defer backend.Finalize()

	axes1D := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2},
	}
	axes2D := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	cases := []struct {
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
		{"DW_3x3_S1_Pad1", 2, 3, 20, 20, 19, 37, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 20},
		{"DW_3x3_S2_Pad1", 2, 2, 17, 17, 15, 21, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 17},
		{"DW_3x3_S1_Narrow7x7", 2, 4, 24, 24, 7, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 24},
		{"DW_5x5_S1_Narrow7x7", 2, 4, 24, 24, 7, 7, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1, 24},
		{"DW_5x5_S1_Narrow14x14", 2, 3, 16, 16, 14, 14, 5, 5, 1, 1, 2, 2, 2, 2, 1, 1, 16},
		{"DW_3x3_S2_Even112x112", 2, 2, 8, 8, 112, 112, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 8},
		{"DW_5x5_S2_AsymPad", 2, 2, 12, 12, 28, 28, 5, 5, 2, 2, 1, 2, 1, 2, 1, 1, 12},
		{"DW_5x5_S2_OddInW", 2, 2, 12, 12, 27, 29, 5, 5, 2, 2, 2, 2, 2, 2, 1, 1, 12},
		{"DW_7x7_S2_Pad3", 2, 2, 8, 8, 32, 32, 7, 7, 2, 2, 3, 3, 3, 3, 1, 1, 8},
		{"DW_3x3_S2_NoPad", 2, 2, 8, 8, 17, 18, 3, 3, 2, 2, 0, 0, 0, 0, 1, 1, 8},
		{"DW_3x3_S2_LargePlane", 2, 1, 4, 4, 96, 160, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 4},
		{"DW_7x7_S1_ConvNeXt", 2, 2, 16, 16, 28, 39, 7, 7, 1, 1, 3, 3, 3, 3, 1, 1, 16},
		{"DW_3x3_Dilated", 2, 2, 9, 9, 13, 13, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, 9},
		{"PW_1x1_Spatial1", 2, 4, 33, 19, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"PW_1x1_TailChannelsAndHW", 2, 3, 35, 37, 7, 11, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1},
		{"PW_1x1_Grouped", 2, 2, 12, 18, 9, 9, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 3},
		{"Std_Stem_3x3_S2", 2, 2, 3, 19, 25, 25, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1},
		{"Std_Stem_4x4_S4", 2, 2, 3, 16, 32, 32, 4, 4, 4, 4, 0, 0, 0, 0, 1, 1, 1},
		{"Std_Downsample_2x2_S2", 2, 2, 16, 21, 14, 14, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1, 1},
		{"Std_Grouped_3x3_Dilated", 2, 2, 12, 18, 13, 15, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, 3},
		{"NCW_1D_K3_Pad1", 1, 2, 11, 15, 1, 35, 1, 3, 1, 1, 0, 0, 1, 1, 1, 1, 1},
	}

	rng := rand.New(rand.NewSource(98765))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var inShape, kerShape shapes.Shape
			var axes compute.ConvolveAxesConfig
			var strides, kerDil []int
			var pads [][2]int
			inCPerGroup := tc.inC / tc.groups
			if tc.spatialRank == 1 {
				inShape = shapes.Make(dtypes.Int32, tc.B, tc.inC, tc.inW)
				kerShape = shapes.Make(dtypes.Int32, tc.outC, inCPerGroup, tc.kW)
				axes = axes1D
				strides = []int{tc.strideW}
				pads = [][2]int{{tc.padLeft, tc.padRight}}
				kerDil = []int{tc.dilW}
			} else {
				inShape = shapes.Make(dtypes.Int32, tc.B, tc.inC, tc.inH, tc.inW)
				kerShape = shapes.Make(dtypes.Int32, tc.outC, inCPerGroup, tc.kH, tc.kW)
				axes = axes2D
				strides = []int{tc.strideH, tc.strideW}
				pads = [][2]int{{tc.padTop, tc.padBottom}, {tc.padLeft, tc.padRight}}
				kerDil = []int{tc.dilH, tc.dilW}
			}

			inData := make([]int32, inShape.Size())
			for i := range inData {
				inData[i] = int32(rng.Intn(511) - 255)
			}
			kerData := make([]int32, kerShape.Size())
			for i := range kerData {
				kerData[i] = int32(rng.Intn(511) - 255)
			}

			b := backend.Builder(tc.name)
			f := b.Main()
			inP, _ := f.Parameter("x", inShape, nil)
			kerP, _ := f.Parameter("k", kerShape, nil)
			yVal, err := f.ConvGeneral(inP, kerP, axes, strides, pads, nil, kerDil, tc.groups, 1)
			if err != nil {
				t.Fatalf("ConvGeneral failed: %+v", err)
			}
			yNode := yVal.(*gobackend.Node)

			inBufAny, _ := backend.BufferFromFlatData(0, inData, inShape)
			kerBufAny, _ := backend.BufferFromFlatData(0, kerData, kerShape)
			inBuf := inBufAny.(*gobackend.Buffer)
			kerBuf := kerBufAny.(*gobackend.Buffer)
			defer inBuf.Finalize()
			defer kerBuf.Finalize()

			gotBuf, err := execConvNCHWInt32(backend, yNode, []*gobackend.Buffer{inBuf, kerBuf}, nil)
			if err != nil {
				t.Fatalf("execConvNCHWInt32 failed: %+v", err)
			}
			defer backend.PutBuffer(gotBuf)

			wantBuf, err := ExecConvGeneral(backend, yNode, []*gobackend.Buffer{inBuf, kerBuf}, nil)
			if err != nil {
				t.Fatalf("ExecConvGeneral failed: %+v", err)
			}
			defer backend.PutBuffer(wantBuf)

			got := gotBuf.Flat.([]int32)
			want := wantBuf.Flat.([]int32)
			if !slices.Equal(got, want) {
				for i := range got {
					if got[i] != want[i] {
						t.Fatalf("mismatch at index %d: got %d, want %d", i, got[i], want[i])
					}
				}
			}
		})
	}
}
