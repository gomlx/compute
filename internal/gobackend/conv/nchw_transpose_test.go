// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestConvNCHWInputDilatedMatchesGeneric(t *testing.T) {
	bIface, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer bIface.Finalize()
	b := bIface.(*gobackend.Backend)

	cases := []struct {
		name                         string
		inDims                       []int
		kerDims                      []int
		paddings                     [][2]int
		inDils                       []int
		groups                       int
	}{
		{
			name:     "2D_PPOCR_2x2_inDil2_pad1",
			inDims:   []int{4, 24, 28, 28},
			kerDims:  []int{24, 24, 2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			inDils:   []int{2, 2},
			groups:   1,
		},
		{
			name:     "2D_PPOCR_Head_2x2_inDil2_pad1",
			inDims:   []int{4, 24, 56, 56},
			kerDims:  []int{1, 24, 2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			inDils:   []int{2, 2},
			groups:   1,
		},
		{
			name:     "2D_Overlapping_4x4_inDil2_pad2",
			inDims:   []int{2, 16, 15, 17},
			kerDims:  []int{12, 16, 4, 4},
			paddings: [][2]int{{2, 2}, {2, 2}},
			inDils:   []int{2, 2},
			groups:   1,
		},
		{
			name:     "2D_AsymPad_3x3_inDil3_Grouped",
			inDims:   []int{2, 8, 9, 11},
			kerDims:  []int{12, 4, 3, 3},
			paddings: [][2]int{{1, 2}, {2, 1}},
			inDils:   []int{3, 2},
			groups:   2,
		},
		{
			name:     "2D_SingleBatch_TiledInH",
			inDims:   []int{1, 32, 64, 64},
			kerDims:  []int{32, 32, 3, 3},
			paddings: [][2]int{{1, 1}, {1, 1}},
			inDils:   []int{2, 2},
			groups:   1,
		},
		{
			name:     "1D_ConvTranspose_k4_inDil2",
			inDims:   []int{3, 8, 19},
			kerDims:  []int{6, 8, 4},
			paddings: [][2]int{{2, 2}},
			inDils:   []int{2},
			groups:   1,
		},
	}

	rng := rand.New(rand.NewPCG(77, 88))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rank := len(tc.inDims)
			var axes compute.ConvolveAxesConfig
			if rank == 3 {
				axes = compute.ConvolveAxesConfig{
					InputBatch: 0, InputChannels: 1, InputSpatial: []int{2},
					KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2},
					OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2},
				}
			} else {
				axes = compute.ConvolveAxesConfig{
					InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
					KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
					OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
				}
			}

			builder := b.Builder(tc.name)
			f := builder.Main().(*gobackend.Function)
			inShape := shapes.Make(dtypes.Float32, tc.inDims...)
			kerShape := shapes.Make(dtypes.Float32, tc.kerDims...)
			pIn, err := f.Parameter("in", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter in failed: %+v", err)
			}
			pKer, err := f.Parameter("ker", kerShape, nil)
			if err != nil {
				t.Fatalf("Parameter ker failed: %+v", err)
			}
			outVal, err := ConvGeneral(f, pIn, pKer, axes, nil, tc.paddings, tc.inDils, nil, tc.groups, 1)
			if err != nil {
				t.Fatalf("ConvGeneral build failed: %+v", err)
			}
			convNodeVal := outVal.(*gobackend.Node)

			inData := make([]float32, inShape.Size())
			for i := range inData {
				inData[i] = (rng.Float32() - 0.5) * 2
			}
			kerData := make([]float32, kerShape.Size())
			for i := range kerData {
				kerData[i] = (rng.Float32() - 0.5) * 0.5
			}
			inBuf := &gobackend.Buffer{RawShape: inShape, Flat: inData}
			kerBuf := &gobackend.Buffer{RawShape: kerShape, Flat: kerData}

			gotBuf, err := execConvNCHW(b, convNodeVal, []*gobackend.Buffer{inBuf, kerBuf}, []bool{false, false})
			if err != nil {
				t.Fatalf("execConvNCHW failed: %+v", err)
			}
			defer b.PutBuffer(gotBuf)

			wantBuf, err := ExecConvGeneral(b, convNodeVal, []*gobackend.Buffer{inBuf, kerBuf}, []bool{false, false})
			if err != nil {
				t.Fatalf("ExecConvGeneral failed: %+v", err)
			}
			defer b.PutBuffer(wantBuf)

			got := gotBuf.Flat.([]float32)
			want := wantBuf.Flat.([]float32)
			if len(got) != len(want) {
				t.Fatalf("len mismatch: got %d, want %d", len(got), len(want))
			}
			maxDiff := 0.0
			for i := range got {
				diff := math.Abs(float64(got[i] - want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				if diff > 1e-4 || math.IsNaN(float64(got[i])) {
					t.Fatalf("idx %d: got %v, want %v (diff=%v)", i, got[i], want[i], diff)
				}
			}
			t.Logf("%s: maxDiff=%.2e", tc.name, maxDiff)
		})
	}
}
