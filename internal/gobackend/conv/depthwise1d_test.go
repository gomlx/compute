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

func TestConv1DDepthwiseMatchesGeneric(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("failed to create gobackend: %+v", err)
	}
	backend := beAny.(*gobackend.Backend)
	defer backend.Finalize()

	axes := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1},
		InputChannels:        2,
		KernelSpatial:        []int{0},
		KernelInputChannels:  1,
		KernelOutputChannels: 2,
		OutputBatch:          0,
		OutputSpatial:        []int{1},
		OutputChannels:       2,
	}

	testCases := []struct {
		name              string
		B, inS, C, K      int
		stride            int
		padLeft, padRight int
	}{
		{"Small_K1_OddC", 1, 16, 17, 1, 1, 0, 0},
		{"Small_K3_Padded", 2, 15, 33, 3, 1, 1, 1},
		{"Small_K4_Unpadded", 2, 20, 64, 4, 1, 0, 0},
		{"Small_K4_CausalPad", 1, 32, 64, 4, 1, 3, 0},
		{"Small_K4_Stride2", 3, 21, 51, 4, 2, 1, 2},
		{"Small_AllPadRow", 1, 2, 19, 5, 1, 5, 5},
		{"Med_K7_Parallel", 1, 192, 48, 7, 1, 3, 3},
		{"Med_K15_Parallel", 1, 192, 48, 15, 1, 7, 7},
		{"Med_K4_Parallel", 1, 16, 2048, 4, 1, 3, 0},
		{"Batched_K4_OutS1", 8, 4, 512, 4, 1, 0, 0},
		{"Batched_K7_NonMultC", 4, 96, 73, 7, 1, 3, 3},
	}

	rng := rand.New(rand.NewSource(12345))
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(dtypes.Float32, tc.B, tc.inS, tc.C)
			kerShape := shapes.Make(dtypes.Float32, tc.K, 1, tc.C)

			inData := make([]float32, inShape.Size())
			for i := range inData {
				inData[i] = rng.Float32()*2 - 1
			}
			kerData := make([]float32, kerShape.Size())
			for i := range kerData {
				kerData[i] = rng.Float32()*2 - 1
			}

			// Build node via ConvGeneral so convNode metadata matches production execution.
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
			outVal, err := mainFn.ConvGeneral(pIn, pKer, axes, []int{tc.stride}, [][2]int{{tc.padLeft, tc.padRight}}, nil, nil, tc.C, 1)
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

			gotBuf, err := execConv1DDepthwise(backend, node, inputs, nil)
			if err != nil {
				t.Fatalf("execConv1DDepthwise failed: %+v", err)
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
				t.Fatalf("%s: max diff %g at index %d (got=%g, want=%g)", fmt.Sprintf("%+v", tc), maxDiff, maxIdx, got[maxIdx], want[maxIdx])
			}
		})
	}
}
