// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

func reduceWindowNCHWRef(
	in []float32,
	inDims, outDims, winDims, strides []int,
	paddings [][2]int,
	redOp compute.ReduceOpType,
) []float32 {
	rank := len(inDims)
	bSize, cSize := inDims[0], inDims[1]
	inH, inW := 1, inDims[rank-1]
	outH, outW := 1, outDims[rank-1]
	winH, winW := 1, winDims[rank-1]
	strH, strW := 1, strides[rank-1]
	padT, padL := 0, paddings[rank-1][0]
	if rank == 4 {
		inH, outH = inDims[2], outDims[2]
		winH, strH, padT = winDims[2], strides[2], paddings[2][0]
	}

	var initVal float32
	switch redOp { //nolint:exhaustive
	case compute.ReduceOpMax:
		initVal = dtypes.Float32.LowestValue().(float32)
	case compute.ReduceOpMin:
		initVal = dtypes.Float32.HighestValue().(float32)
	default:
		initVal = 0
	}

	out := make([]float32, bSize*cSize*outH*outW)
	for bc := range bSize * cSize {
		inBase := bc * inH * inW
		outBase := bc * outH * outW
		for oy := range outH {
			for ox := range outW {
				acc := initVal
				hasAny := false
				for wy := range winH {
					iy := oy*strH - padT + wy
					if iy < 0 || iy >= inH {
						continue
					}
					for wx := range winW {
						ix := ox*strW - padL + wx
						if ix < 0 || ix >= inW {
							continue
						}
						v := in[inBase+iy*inW+ix]
						switch redOp { //nolint:exhaustive
						case compute.ReduceOpMax:
							if !hasAny || v > acc || v != v {
								acc = v
							}
						case compute.ReduceOpMin:
							if !hasAny || v < acc || v != v {
								acc = v
							}
						default:
							acc += v
						}
						hasAny = true
					}
				}
				out[outBase+oy*outW+ox] = acc
			}
		}
	}
	return out
}

func TestReduceWindowNCHWMatchesReference(t *testing.T) {
	type testCase struct {
		name     string
		inDims   []int
		winDims  []int
		strides  []int
		paddings [][2]int
		withNaN  bool
	}

	cases := []testCase{
		{
			name:     "2D_HGNet_MaxPool_2x2_s1",
			inDims:   []int{2, 8, 37, 41},
			winDims:  []int{1, 1, 2, 2},
			strides:  []int{1, 1, 1, 1},
			paddings: [][2]int{{0, 0}, {0, 0}, {0, 0}, {0, 0}},
		},
		{
			name:     "2D_PPOCR_MaxPool_2x2_s1_asymPad",
			inDims:   []int{2, 6, 33, 35},
			winDims:  []int{1, 1, 2, 2},
			strides:  []int{1, 1, 1, 1},
			paddings: [][2]int{{0, 0}, {0, 0}, {0, 1}, {0, 1}},
		},
		{
			name:     "2D_MaxPool_3x3_s2_pad1",
			inDims:   []int{2, 4, 39, 43},
			winDims:  []int{1, 1, 3, 3},
			strides:  []int{1, 1, 2, 2},
			paddings: [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}},
		},
		{
			name:     "2D_MaxPool_2x2_s2_noPad",
			inDims:   []int{2, 4, 34, 38},
			winDims:  []int{1, 1, 2, 2},
			strides:  []int{1, 1, 2, 2},
			paddings: [][2]int{{0, 0}, {0, 0}, {0, 0}, {0, 0}},
		},
		{
			name:     "2D_LargePad_AllOOBRow",
			inDims:   []int{1, 2, 5, 19},
			winDims:  []int{1, 1, 3, 3},
			strides:  []int{1, 1, 1, 1},
			paddings: [][2]int{{0, 0}, {0, 0}, {3, 3}, {3, 3}},
		},
		{
			name:     "2D_Stride3_5x5",
			inDims:   []int{2, 3, 25, 29},
			winDims:  []int{1, 1, 5, 5},
			strides:  []int{1, 1, 3, 3},
			paddings: [][2]int{{0, 0}, {0, 0}, {2, 1}, {1, 2}},
		},
		{
			name:     "2D_WithNaNs_s2",
			inDims:   []int{1, 2, 11, 39},
			winDims:  []int{1, 1, 3, 3},
			strides:  []int{1, 1, 2, 2},
			paddings: [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}},
			withNaN:  true,
		},
		{
			name:     "2D_WithNaNs_s1",
			inDims:   []int{1, 2, 11, 39},
			winDims:  []int{1, 1, 2, 2},
			strides:  []int{1, 1, 1, 1},
			paddings: [][2]int{{0, 0}, {0, 0}, {0, 1}, {0, 1}},
			withNaN:  true,
		},
		{
			name:     "1D_NCW_w3_s1",
			inDims:   []int{2, 4, 37},
			winDims:  []int{1, 1, 3},
			strides:  []int{1, 1, 1},
			paddings: [][2]int{{0, 0}, {0, 0}, {1, 1}},
		},
		{
			name:     "1D_NCW_w3_s2",
			inDims:   []int{2, 4, 41},
			winDims:  []int{1, 1, 3},
			strides:  []int{1, 1, 2},
			paddings: [][2]int{{0, 0}, {0, 0}, {1, 1}},
		},
	}

	redOps := []compute.ReduceOpType{
		compute.ReduceOpMax,
		compute.ReduceOpMin,
		compute.ReduceOpSum,
	}

	bIface, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer bIface.Finalize()
	b := bIface.(*gobackend.Backend)

	rng := rand.New(rand.NewPCG(1234, 5678))
	for _, tc := range cases {
		inShape := shapes.Make(dtypes.Float32, tc.inDims...)
		outShape, err := shapeinference.ReduceWindow(inShape, tc.winDims, tc.strides, nil, nil, tc.paddings)
		if err != nil {
			t.Fatalf("%s: shapeinference failed: %+v", tc.name, err)
		}
		inData := make([]float32, inShape.Size())
		for i := range inData {
			inData[i] = rng.Float32()*20 - 10
		}
		if tc.withNaN {
			for i := 0; i < len(inData); i += 17 {
				inData[i] = float32(math.NaN())
			}
		}
		inBuf := &gobackend.Buffer{RawShape: inShape, Flat: inData}

		for _, redOp := range redOps {
			t.Run(fmt.Sprintf("%s/%s", tc.name, redOp), func(t *testing.T) {
				gotData := make([]float32, outShape.Size())
				gotBuf := &gobackend.Buffer{RawShape: outShape, Flat: gotData}
				execReduceWindowChannelsFirstFloat32(b, inBuf, gotBuf, redOp, tc.winDims, tc.strides, tc.paddings)

				wantData := reduceWindowNCHWRef(inData, tc.inDims, outShape.Dimensions, tc.winDims, tc.strides, tc.paddings, redOp)

				for i := range gotData {
					g, w := gotData[i], wantData[i]
					if math.IsNaN(float64(w)) {
						if !math.IsNaN(float64(g)) {
							t.Fatalf("idx %d: got %v, want NaN", i, g)
						}
						continue
					}
					diff := math.Abs(float64(g - w))
					tol := 1e-5
					if redOp == compute.ReduceOpSum {
						tol = 1e-4
					}
					if diff > tol || math.IsNaN(float64(g)) {
						t.Fatalf("idx %d: got %v, want %v (diff=%v)", i, g, w, diff)
					}
				}
			})
		}
	}
}
