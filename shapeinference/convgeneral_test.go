// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

func TestConvGeneralOp(t *testing.T) {
	type testCase struct {
		name                               string
		input, kernel                      shapes.Shape
		axes                               compute.ConvolveAxesConfig
		strides                            []int
		paddings                           [][2]int
		inputDilations, kernelDilations    []int
		channelGroupCount, batchGroupCount int

		expectedError string
		output        shapes.Shape
	}
	testCases := []testCase{
		{
			name:   "1D with padding",
			input:  S(F32, 2, 3, 5),
			kernel: S(F32, 3, 4, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{2},
			paddings:          [][2]int{{0, 1}},
			inputDilations:    []int{1},
			kernelDilations:   []int{1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 2, 4, 3),
		},
		{
			name:   "1D with stride 2",
			input:  S(F32, 1, 2, 6),
			kernel: S(F32, 2, 3, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{2},
			paddings:          [][2]int{{0, 0}},
			inputDilations:    []int{1},
			kernelDilations:   []int{1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 1, 3, 3),
		},
		{
			name:   "1D with input dilation",
			input:  S(F32, 1, 2, 4),
			kernel: S(F32, 2, 3, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			inputDilations:    []int{2},
			kernelDilations:   []int{1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 1, 3, 6),
		},
		{
			name:   "1D with kernel dilation",
			input:  S(F32, 1, 2, 6),
			kernel: S(F32, 2, 3, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			inputDilations:    []int{1},
			kernelDilations:   []int{2},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 1, 3, 4),
		},
		{
			name:   "1D with feature groups",
			input:  S(F32, 1, 6, 5),
			kernel: S(F32, 3, 4, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			inputDilations:    []int{1},
			kernelDilations:   []int{1},
			channelGroupCount: 2,
			batchGroupCount:   1,

			output: S(F32, 1, 4, 4),
		},
		{
			name:   "1D with batch groups",
			input:  S(F32, 4, 2, 5),
			kernel: S(F32, 2, 4, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2},
			},
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			inputDilations:    []int{1},
			kernelDilations:   []int{1},
			channelGroupCount: 1,
			batchGroupCount:   2,
			output:            S(F32, 2, 4, 4),
		},
		{
			name:   "2D convolution",
			input:  S(F32, 1, 3, 4, 4),
			kernel: S(F32, 3, 2, 2, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2, 3},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2, 3},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2, 3},
			},
			strides:           []int{1, 1},
			paddings:          [][2]int{{0, 0}, {0, 0}},
			inputDilations:    []int{1, 1},
			kernelDilations:   []int{1, 1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 1, 2, 3, 3),
		},
		{
			name:   "3D convolution",
			input:  S(F32, 1, 2, 4, 4, 4),
			kernel: S(F32, 2, 2, 2, 2, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2, 3, 4},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2, 3, 4},
				OutputBatch:          0,
				OutputChannels:       1,
				OutputSpatial:        []int{2, 3, 4},
			},
			strides:           []int{1, 1, 1},
			paddings:          [][2]int{{0, 0}, {0, 0}, {0, 0}},
			inputDilations:    []int{1, 1, 1},
			kernelDilations:   []int{1, 1, 1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 1, 2, 3, 3, 3),
		},
		{
			name:   "2D convolution with transposed output",
			input:  S(F32, 1, 3, 4, 5),
			kernel: S(F32, 3, 2, 2, 2),
			axes: compute.ConvolveAxesConfig{
				InputBatch:           0,
				InputChannels:        1,
				InputSpatial:         []int{2, 3},
				KernelInputChannels:  0,
				KernelOutputChannels: 1,
				KernelSpatial:        []int{2, 3},
				OutputBatch:          2,
				OutputChannels:       0,
				OutputSpatial:        []int{3, 1},
			},
			strides:           []int{1, 1},
			paddings:          [][2]int{{0, 0}, {0, 0}},
			inputDilations:    []int{1, 1},
			kernelDilations:   []int{1, 1},
			channelGroupCount: 1,
			batchGroupCount:   1,

			output: S(F32, 2, 4, 1, 3),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			output, err := ConvGeneral(tc.input, tc.kernel, tc.axes,
				tc.strides, tc.paddings, tc.inputDilations, tc.kernelDilations,
				tc.channelGroupCount, tc.batchGroupCount)
			if tc.expectedError != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, but got no error", tc.expectedError)
				}
				if !strings.Contains(err.Error(), tc.expectedError) {
					t.Errorf("expected error containing %q, but got %q", tc.expectedError, err.Error())
				}
				return
			}
			if err != nil {
				t.Fatalf("ConvGeneralOp failed: %+v", err)
			}
			if !tc.output.Equal(output) {
				t.Errorf("expected output shape %s, got %s", tc.output, output)
			}
		})
	}
}

func TestConvGeneralOp_AxisNames(t *testing.T) {
	nchwAxes := compute.ConvolveAxesConfig{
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

	t.Run("ClearsStaleInputChannelAxisName", func(t *testing.T) {
		// Regression test for HGNet stages: input has a generated axis name on its
		// channel axis; ConvGeneral must not leak it onto OutputChannels.
		inferredCh := shapes.UniqueAxisName("#inferred")
		input := SD(F32, []int{shapes.DynamicDim, 3, 16, 16}, []string{"batch", inferredCh, "", ""})
		kernel := S(F32, 32, 3, 3, 3)

		out1, err := ConvGeneral(input, kernel, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		want := SD(F32, []int{shapes.DynamicDim, 32, 16, 16}, []string{"batch", "", "", ""})
		if !out1.Equal(want) {
			t.Fatalf("out1 = %s, want %s", out1, want)
		}

		// Follow-up Conv -> Concatenate across stages -> residual Add must not build
		// conflicting "=#inferred+..." symbolic names on static channel axes.
		k2 := S(F32, 32, 32, 3, 3)
		out2, err := ConvGeneral(out1, k2, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral #2: %+v", err)
		}
		cat, err := Concatenate([]shapes.Shape{out1, out2}, 1)
		if err != nil {
			t.Fatalf("Concatenate: %+v", err)
		}
		if cat.AxisName(1) != "" {
			t.Fatalf("Concatenate produced unexpected channel axis name %q (shape=%s)", cat.AxisName(1), cat)
		}
		kProj := S(F32, 32, 64, 1, 1)
		proj, err := ConvGeneral(cat, kProj, nchwAxes, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral proj: %+v", err)
		}
		res, err := BinaryOp(compute.OpTypeAdd, out1, proj)
		if err != nil {
			t.Fatalf("residual Add failed: %+v", err)
		}
		if !res.Equal(want) {
			t.Fatalf("res = %s, want %s", res, want)
		}
	})

	t.Run("PropagatesKernelOutputChannelAxisName", func(t *testing.T) {
		input := SD(F32, []int{shapes.DynamicDim, 3, 8, 8}, []string{"batch", "in_ch", "", ""})
		kernel := S(F32, 16, 3, 3, 3).WithAxisNames("out_ch", "", "", "")

		out, err := ConvGeneral(input, kernel, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		want := SD(F32, []int{shapes.DynamicDim, 16, 8, 8}, []string{"batch", "out_ch", "", ""})
		if !out.Equal(want) {
			t.Fatalf("out = %s, want %s", out, want)
		}
	})

	t.Run("RemapsAxisNamesWhenOutputLayoutDiffers", func(t *testing.T) {
		input := SD(F32, []int{shapes.DynamicDim, 3, shapes.DynamicDim, 8}, []string{"batch", "in_ch", "h", "w"})
		kernel := S(F32, 16, 3, 3, 3).WithAxisNames("out_ch", "", "", "")
		transposedAxes := compute.ConvolveAxesConfig{
			InputBatch:           0,
			InputChannels:        1,
			InputSpatial:         []int{2, 3},
			KernelOutputChannels: 0,
			KernelInputChannels:  1,
			KernelSpatial:        []int{2, 3},
			OutputBatch:          2,
			OutputChannels:       0,
			OutputSpatial:        []int{3, 1},
		}

		// Same-size spatial padding on axis 2 (dynamic "h") and stride 2 on axis 3 (static "w": 8 -> 4).
		out, err := ConvGeneral(input, kernel, transposedAxes, []int{1, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		want := SD(F32, []int{16, 4, shapes.DynamicDim, shapes.DynamicDim}, []string{"out_ch", "", "batch", "h"})
		if !out.Equal(want) {
			t.Fatalf("out = %s, want %s", out, want)
		}
	})

	t.Run("DynamicBatchWithBatchGroupCountGetsFreshName", func(t *testing.T) {
		input := SD(F32, []int{shapes.DynamicDim, 2, 5, 5}, []string{"batch", "", "", ""})
		kernel := S(F32, 4, 2, 3, 3)

		out, err := ConvGeneral(input, kernel, nchwAxes, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 2)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		if out.Dim(0) != shapes.DynamicDim {
			t.Fatalf("expected dynamic output batch, got %s", out)
		}
		if out.AxisName(0) == "batch" || !shapes.IsGeneratedAxisName(out.AxisName(0)) {
			t.Fatalf("expected fresh generated axis name for batchGroupCount=2, got %q (shape=%s)", out.AxisName(0), out)
		}
	})
}
