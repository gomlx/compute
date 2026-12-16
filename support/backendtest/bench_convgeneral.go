// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"errors"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

// BenchmarkConvGeneral runs standard 1D and 2D convolution benchmarks (forward, VJP wrt input, and VJP wrt kernel).
func BenchmarkConvGeneral(b *testing.B, backend compute.Backend) {
	type convGeneralCase struct {
		name              string
		model             string // model if set groups subsequent cases under a sub-benchmark.
		inputShape        shapes.Shape
		kernelShape       shapes.Shape
		axes              compute.ConvolveAxesConfig
		strides           []int
		paddings          [][2]int
		inputDilations    []int
		kernelDilations   []int
		channelGroupCount int // defaults to 1 if <= 0
	}

	axes1DFwd := compute.ConvolveAxesConfig{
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
	axes2DFwd := compute.ConvolveAxesConfig{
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
	axes2DFwdNCHW := compute.ConvolveAxesConfig{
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
	axes2DVJPInput := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  3,
		KernelOutputChannels: 2,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}
	axes2DVJPKernel := compute.ConvolveAxesConfig{
		InputBatch:           3,
		InputSpatial:         []int{1, 2},
		InputChannels:        0,
		KernelSpatial:        []int{1, 2},
		KernelInputChannels:  0,
		KernelOutputChannels: 3,
		OutputBatch:          2,
		OutputSpatial:        []int{0, 1},
		OutputChannels:       3,
	}

	benchCases := []convGeneralCase{
		{
			model: "Small1D",
		},
		{
			name:        "Fwd:4x64x16_k3x16x32",
			inputShape:  shapes.Make(dtypes.Float32, 4, 64, 16),
			kernelShape: shapes.Make(dtypes.Float32, 3, 16, 32),
			axes:        axes1DFwd,
			strides:     []int{1},
			paddings:    [][2]int{{1, 1}},
		},
		{
			name:        "FwdStrided:8x128x32_k5x32x64_s2",
			inputShape:  shapes.Make(dtypes.Float32, 8, 128, 32),
			kernelShape: shapes.Make(dtypes.Float32, 5, 32, 64),
			axes:        axes1DFwd,
			strides:     []int{2},
			paddings:    [][2]int{{2, 2}},
		},

		{
			model: "Small2D",
		},
		{
			name:        "Fwd1x1:4x14x14x32_k1x1x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 4, 14, 14, 32),
			kernelShape: shapes.Make(dtypes.Float32, 1, 1, 32, 64),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{0, 0}, {0, 0}},
		},
		{
			name:        "Fwd3x3:4x28x28x1_k3x3x1x32",
			inputShape:  shapes.Make(dtypes.Float32, 4, 28, 28, 1),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 1, 32),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Fwd3x3:4x14x14x32_k3x3x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 4, 14, 14, 32),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 64),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Fwd3x3Strided:4x28x28x16_k3x3x16x32_s2",
			inputShape:  shapes.Make(dtypes.Float32, 4, 28, 28, 16),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 16, 32),
			axes:        axes2DFwd,
			strides:     []int{2, 2},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPInput3x3:4x14x14x64_k3x3x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 4, 14, 14, 64),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 64),
			axes:        axes2DVJPInput,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:4x14x14x32_v4x14x14x64",
			inputShape:  shapes.Make(dtypes.Float32, 4, 14, 14, 32),
			kernelShape: shapes.Make(dtypes.Float32, 4, 14, 14, 64),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},

		{
			model: "MNIST-CNN",
		},
		{
			name:        "Conv1Fwd:32x28x28x1_k3x3x1x32",
			inputShape:  shapes.Make(dtypes.Float32, 32, 28, 28, 1),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 1, 32),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Conv2Fwd:32x14x14x32_k3x3x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 32, 14, 14, 32),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 64),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Conv2VJPInput:32x14x14x64_k3x3x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 32, 14, 14, 64),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 64),
			axes:        axes2DVJPInput,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Conv1VJPKernel:32x28x28x1_v32x28x28x32",
			inputShape:  shapes.Make(dtypes.Float32, 32, 28, 28, 1),
			kernelShape: shapes.Make(dtypes.Float32, 32, 28, 28, 32),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Conv2VJPKernel:32x14x14x32_v32x14x14x64",
			inputShape:  shapes.Make(dtypes.Float32, 32, 14, 14, 32),
			kernelShape: shapes.Make(dtypes.Float32, 32, 14, 14, 64),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},

		{
			model: "Diffusion-LargeBatch",
		},
		{
			name:        "Fwd3x3:32x64x64x32_k3x3x32x32",
			inputShape:  shapes.Make(dtypes.Float32, 32, 64, 64, 32),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 32),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Fwd3x3:32x32x32x64_k3x3x64x64",
			inputShape:  shapes.Make(dtypes.Float32, 32, 32, 32, 64),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 64, 64),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPInput3x3:32x64x64x32_k3x3x32x32",
			inputShape:  shapes.Make(dtypes.Float32, 32, 64, 64, 32),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 32),
			axes:        axes2DVJPInput,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:32x64x64x32_v32x64x64x32",
			inputShape:  shapes.Make(dtypes.Float32, 32, 64, 64, 32),
			kernelShape: shapes.Make(dtypes.Float32, 32, 64, 64, 32),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:32x32x32x64_v32x32x32x64",
			inputShape:  shapes.Make(dtypes.Float32, 32, 32, 32, 64),
			kernelShape: shapes.Make(dtypes.Float32, 32, 32, 32, 64),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:32x16x16x96_v32x16x16x96",
			inputShape:  shapes.Make(dtypes.Float32, 32, 16, 16, 96),
			kernelShape: shapes.Make(dtypes.Float32, 32, 16, 16, 96),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},

		{
			model: "SmallBatch-LargeSpatial",
		},
		{
			name:        "Fwd3x3:1x256x256x32_k3x3x32x32",
			inputShape:  shapes.Make(dtypes.Float32, 1, 256, 256, 32),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 32, 32),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Fwd3x3:2x128x128x64_k3x3x64x64",
			inputShape:  shapes.Make(dtypes.Float32, 2, 128, 128, 64),
			kernelShape: shapes.Make(dtypes.Float32, 3, 3, 64, 64),
			axes:        axes2DFwd,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:1x256x256x32_v1x256x256x32",
			inputShape:  shapes.Make(dtypes.Float32, 1, 256, 256, 32),
			kernelShape: shapes.Make(dtypes.Float32, 1, 256, 256, 32),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "VJPKernel3x3:2x128x128x64_v2x128x128x64",
			inputShape:  shapes.Make(dtypes.Float32, 2, 128, 128, 64),
			kernelShape: shapes.Make(dtypes.Float32, 2, 128, 128, 64),
			axes:        axes2DVJPKernel,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},

		{
			model: "Depthwise1D",
		},
		{
			name:              "Small:1x32x64_k4",
			inputShape:        shapes.Make(dtypes.Float32, 1, 32, 64),
			kernelShape:       shapes.Make(dtypes.Float32, 4, 1, 64),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 0}},
			channelGroupCount: 64,
		},
		{
			name:              "Small:1x24x96_k7",
			inputShape:        shapes.Make(dtypes.Float32, 1, 24, 96),
			kernelShape:       shapes.Make(dtypes.Float32, 7, 1, 96),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 3}},
			channelGroupCount: 96,
		},
		{
			name:              "Med:1x192x48_k7",
			inputShape:        shapes.Make(dtypes.Float32, 1, 192, 48),
			kernelShape:       shapes.Make(dtypes.Float32, 7, 1, 48),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 3}},
			channelGroupCount: 48,
		},
		{
			name:              "MedLargeK:1x192x48_k15",
			inputShape:        shapes.Make(dtypes.Float32, 1, 192, 48),
			kernelShape:       shapes.Make(dtypes.Float32, 15, 1, 48),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{7, 7}},
			channelGroupCount: 48,
		},
		{
			name:              "Med:1x312x96_k7",
			inputShape:        shapes.Make(dtypes.Float32, 1, 312, 96),
			kernelShape:       shapes.Make(dtypes.Float32, 7, 1, 96),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 3}},
			channelGroupCount: 96,
		},
		{
			name:              "Med:1x16x2048_k4",
			inputShape:        shapes.Make(dtypes.Float32, 1, 16, 2048),
			kernelShape:       shapes.Make(dtypes.Float32, 4, 1, 2048),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 0}},
			channelGroupCount: 2048,
		},
		{
			name:              "Batched:16x192x48_k7",
			inputShape:        shapes.Make(dtypes.Float32, 16, 192, 48),
			kernelShape:       shapes.Make(dtypes.Float32, 7, 1, 48),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 3}},
			channelGroupCount: 48,
		},
		{
			name:              "LLMDecodeB1:1x1x6144_k4",
			inputShape:        shapes.Make(dtypes.Float32, 1, 4, 6144),
			kernelShape:       shapes.Make(dtypes.Float32, 4, 1, 6144),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			channelGroupCount: 6144,
		},
		{
			name:              "LLMDecodeB8:8x1x6144_k4",
			inputShape:        shapes.Make(dtypes.Float32, 8, 4, 6144),
			kernelShape:       shapes.Make(dtypes.Float32, 4, 1, 6144),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{0, 0}},
			channelGroupCount: 6144,
		},
		{
			name:              "LLMPrefill:1x360x6144_k4",
			inputShape:        shapes.Make(dtypes.Float32, 1, 360, 6144),
			kernelShape:       shapes.Make(dtypes.Float32, 4, 1, 6144),
			axes:              axes1DFwd,
			strides:           []int{1},
			paddings:          [][2]int{{3, 0}},
			channelGroupCount: 6144,
		},

		{
			model: "Depthwise2D",
		},
		{
			name:              "MobileNetV2_NHWC:1x56x56x144_k3x3",
			inputShape:        shapes.Make(dtypes.Float32, 1, 56, 56, 144),
			kernelShape:       shapes.Make(dtypes.Float32, 3, 3, 1, 144),
			axes:              axes2DFwd,
			strides:           []int{1, 1},
			paddings:          [][2]int{{1, 1}, {1, 1}},
			channelGroupCount: 144,
		},
		{
			name:              "MobileNetV2_NCHW:1x144x56x56_k3x3",
			inputShape:        shapes.Make(dtypes.Float32, 1, 144, 56, 56),
			kernelShape:       shapes.Make(dtypes.Float32, 144, 1, 3, 3),
			axes:              axes2DFwdNCHW,
			strides:           []int{1, 1},
			paddings:          [][2]int{{1, 1}, {1, 1}},
			channelGroupCount: 144,
		},
		{
			name:              "ConvNeXt_NHWC:1x56x56x96_k7x7",
			inputShape:        shapes.Make(dtypes.Float32, 1, 56, 56, 96),
			kernelShape:       shapes.Make(dtypes.Float32, 7, 7, 1, 96),
			axes:              axes2DFwd,
			strides:           []int{1, 1},
			paddings:          [][2]int{{3, 3}, {3, 3}},
			channelGroupCount: 96,
		},
		{
			name:              "ConvNeXt_NCHW:1x96x56x56_k7x7",
			inputShape:        shapes.Make(dtypes.Float32, 1, 96, 56, 56),
			kernelShape:       shapes.Make(dtypes.Float32, 96, 1, 7, 7),
			axes:              axes2DFwdNCHW,
			strides:           []int{1, 1},
			paddings:          [][2]int{{3, 3}, {3, 3}},
			channelGroupCount: 96,
		},
		{
			name:              "PPHGNet_NHWC:1x48x48x256_k5x5",
			inputShape:        shapes.Make(dtypes.Float32, 1, 48, 48, 256),
			kernelShape:       shapes.Make(dtypes.Float32, 5, 5, 1, 256),
			axes:              axes2DFwd,
			strides:           []int{1, 1},
			paddings:          [][2]int{{2, 2}, {2, 2}},
			channelGroupCount: 256,
		},
		{
			name:              "PPHGNet_NHWC:1x24x24x512_k5x5",
			inputShape:        shapes.Make(dtypes.Float32, 1, 24, 24, 512),
			kernelShape:       shapes.Make(dtypes.Float32, 5, 5, 1, 512),
			axes:              axes2DFwd,
			strides:           []int{1, 1},
			paddings:          [][2]int{{2, 2}, {2, 2}},
			channelGroupCount: 512,
		},
		{
			name:              "MobileNetV3_NCHW:16x576x7x7_k5x5",
			inputShape:        shapes.Make(dtypes.Float32, 16, 576, 7, 7),
			kernelShape:       shapes.Make(dtypes.Float32, 576, 1, 5, 5),
			axes:              axes2DFwdNCHW,
			strides:           []int{1, 1},
			paddings:          [][2]int{{2, 2}, {2, 2}},
			channelGroupCount: 576,
		},
		{
			name:              "MobileNetV3_NCHW:16x240x14x14_k5x5",
			inputShape:        shapes.Make(dtypes.Float32, 16, 240, 14, 14),
			kernelShape:       shapes.Make(dtypes.Float32, 240, 1, 5, 5),
			axes:              axes2DFwdNCHW,
			strides:           []int{1, 1},
			paddings:          [][2]int{{2, 2}, {2, 2}},
			channelGroupCount: 240,
		},
		{
			name:              "MobileNetV3_NCHW:16x72x56x56_k3x3_s2",
			inputShape:        shapes.Make(dtypes.Float32, 16, 72, 56, 56),
			kernelShape:       shapes.Make(dtypes.Float32, 72, 1, 3, 3),
			axes:              axes2DFwdNCHW,
			strides:           []int{2, 2},
			paddings:          [][2]int{{1, 1}, {1, 1}},
			channelGroupCount: 72,
		},

		{
			model: "Standard2D_NCHW",
		},
		{
			name:        "Pointwise1x1:16x144x56x56_k24x144",
			inputShape:  shapes.Make(dtypes.Float32, 16, 144, 56, 56),
			kernelShape: shapes.Make(dtypes.Float32, 24, 144, 1, 1),
			axes:        axes2DFwdNCHW,
			strides:     []int{1, 1},
			paddings:    [][2]int{{0, 0}, {0, 0}},
		},
		{
			name:        "Conv3x3:16x128x72x72_k128x128",
			inputShape:  shapes.Make(dtypes.Float32, 16, 128, 72, 72),
			kernelShape: shapes.Make(dtypes.Float32, 128, 128, 3, 3),
			axes:        axes2DFwdNCHW,
			strides:     []int{1, 1},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
		{
			name:        "Stem4x4_S4:16x3x224x224_k96x3",
			inputShape:  shapes.Make(dtypes.Float32, 16, 3, 224, 224),
			kernelShape: shapes.Make(dtypes.Float32, 96, 3, 4, 4),
			axes:        axes2DFwdNCHW,
			strides:     []int{4, 4},
			paddings:    [][2]int{{0, 0}, {0, 0}},
		},
		{
			name:        "Pointwise1x1_Small:16x96x7x7_k576x96",
			inputShape:  shapes.Make(dtypes.Float32, 16, 96, 7, 7),
			kernelShape: shapes.Make(dtypes.Float32, 576, 96, 1, 1),
			axes:        axes2DFwdNCHW,
			strides:     []int{1, 1},
			paddings:    [][2]int{{0, 0}, {0, 0}},
		},
		{
			name:        "Stem3x3_S2:16x3x224x224_k16x3",
			inputShape:  shapes.Make(dtypes.Float32, 16, 3, 224, 224),
			kernelShape: shapes.Make(dtypes.Float32, 16, 3, 3, 3),
			axes:        axes2DFwdNCHW,
			strides:     []int{2, 2},
			paddings:    [][2]int{{1, 1}, {1, 1}},
		},
	}

	var benchIdx int
outerLoop:
	for benchIdx < len(benchCases) {
		benchCase := benchCases[benchIdx]
		for benchCase.model == "" {
			benchIdx++
			if benchIdx >= len(benchCases) {
				break outerLoop
			}
			benchCase = benchCases[benchIdx]
		}
		benchIdx++

		b.Run(benchCase.model, func(b *testing.B) {
			for innerBenchIdx := benchIdx; innerBenchIdx < len(benchCases); innerBenchIdx++ {
				tc := benchCases[innerBenchIdx]
				if tc.model != "" {
					break
				}

				inData := randomFloat32(tc.inputShape.Size())
				kerData := randomFloat32(tc.kernelShape.Size())

				channelGroupCount := max(tc.channelGroupCount, 1)

				b.Run(tc.name, func(b *testing.B) {
					be, err := newBenchExec(
						backend,
						[]shapes.Shape{tc.inputShape, tc.kernelShape},
						[]any{inData, kerData},
						func(f compute.Function, params []compute.Value) (compute.Value, error) {
							return f.ConvGeneral(
								params[0], params[1], tc.axes,
								tc.strides, tc.paddings,
								tc.inputDilations, tc.kernelDilations,
								channelGroupCount, 1,
							)
						},
					)
					if err != nil {
						if errors.Is(err, compute.ErrNotImplemented) {
							b.Skipf("Skipping benchmark %s: %+v", tc.name, err)
						}
						b.Fatalf("Failed to create benchmark %s: %+v", tc.name, err)
					}

					outShape, err := shapeinference.ConvGeneral(
						tc.inputShape, tc.kernelShape, tc.axes,
						tc.strides, tc.paddings,
						tc.inputDilations, tc.kernelDilations,
						channelGroupCount, 1,
					)
					var flops float64
					if err == nil {
						kernelSpatialSize := 1
						for _, axis := range tc.axes.KernelSpatial {
							kernelSpatialSize *= tc.kernelShape.Dimensions[axis]
						}
						contractingChannels := tc.kernelShape.Dimensions[tc.axes.KernelInputChannels]
						flops = float64(2 * outShape.Size() * kernelSpatialSize * contractingChannels)
					}

					be.run(b)

					elapsed := b.Elapsed()
					if flops > 0 && elapsed > 0 && b.N > 0 {
						gflops := (flops * float64(b.N)) / (elapsed.Seconds() * 1e9)
						b.ReportMetric(gflops, "GFlops/s")
					}
				})
			}
		})
	}

	benchmarkConvGeneralVisionNCHW(b, backend, axes2DFwdNCHW)
}

type visionConvAct uint8

const (
	visionActNone visionConvAct = iota
	visionActRelu
	visionActRelu6
)

// visionConvBuilder tracks cumulative convolution FLOPs and builds realistic NCHW
// inference layers with constant weights/biases, optional residual adds, and ReLU/ReLU6.
type visionConvBuilder struct {
	f          compute.Function
	axes       compute.ConvolveAxesConfig
	zeroScalar compute.Value
	sixScalar  compute.Value
	totalFlops float64
}

func (vb *visionConvBuilder) initScalars() error {
	if vb.zeroScalar != nil {
		return nil
	}
	var err error
	vb.zeroScalar, err = vb.f.Constant([]float32{0})
	if err != nil {
		return err
	}
	vb.sixScalar, err = vb.f.Constant([]float32{6})
	return err
}

func scaledRandomFloat32(n int, scale float32) []float32 {
	data := randomFloat32(n)
	for i := range data {
		data[i] *= scale
	}
	return data
}

func (vb *visionConvBuilder) convLayer(
	x compute.Value, inShape shapes.Shape,
	outC, kH, kW, stride, pad, groups int,
	act visionConvAct, residual compute.Value,
) (compute.Value, shapes.Shape, error) {
	inC := inShape.Dimensions[1]
	inCPerGroup := inC / groups
	kernelShape := shapes.Make(dtypes.Float32, outC, inCPerGroup, kH, kW)
	fanIn := float64(inCPerGroup * kH * kW)
	scale := float32(1.0 / math.Sqrt(fanIn))

	w, err := vb.f.Constant(scaledRandomFloat32(kernelShape.Size(), scale), kernelShape.Dimensions...)
	if err != nil {
		return nil, shapes.Shape{}, err
	}
	bias, err := vb.f.Constant(scaledRandomFloat32(outC, 0.05), 1, outC, 1, 1)
	if err != nil {
		return nil, shapes.Shape{}, err
	}

	strides := []int{stride, stride}
	paddings := [][2]int{{pad, pad}, {pad, pad}}
	y, err := vb.f.ConvGeneral(x, w, vb.axes, strides, paddings, nil, nil, groups, 1)
	if err != nil {
		return nil, shapes.Shape{}, err
	}
	outShape, err := shapeinference.ConvGeneral(inShape, kernelShape, vb.axes, strides, paddings, nil, nil, groups, 1)
	if err != nil {
		return nil, shapes.Shape{}, err
	}
	vb.totalFlops += float64(2 * outShape.Size() * kH * kW * inCPerGroup)

	y, err = vb.f.Add(y, bias)
	if err != nil {
		return nil, shapes.Shape{}, err
	}
	if residual != nil {
		y, err = vb.f.Add(y, residual)
		if err != nil {
			return nil, shapes.Shape{}, err
		}
	}

	switch act {
	case visionActRelu:
		actY, actErr := vb.f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		if errors.Is(actErr, compute.ErrNotImplemented) {
			if err := vb.initScalars(); err != nil {
				return nil, shapes.Shape{}, err
			}
			actY, actErr = vb.f.Max(y, vb.zeroScalar)
		}
		if actErr != nil {
			return nil, shapes.Shape{}, actErr
		}
		y = actY
	case visionActRelu6:
		if err := vb.initScalars(); err != nil {
			return nil, shapes.Shape{}, err
		}
		y, err = vb.f.Clamp(vb.zeroScalar, y, vb.sixScalar)
		if err != nil {
			return nil, shapes.Shape{}, err
		}
	}
	return y, outShape, nil
}

// benchmarkConvGeneralVisionNCHW runs representative multi-layer NCHW inference benchmarks
// modeled after MobileNetV2, MobileNetV4-Small, and HGNetV2-B4:
//   - Constant weights and biases (allowing weight pre-packing and Conv+Bias+Act fusion),
//   - Chained layers (amortizing internal layout conversions such as NCHW <-> NCHW16c and
//     exercising intermediate buffer pooling),
//   - Spatial ReduceSum(axes=[2,3]) output (matching GlobalAveragePool and avoiding per-iteration
//     page-fault overhead from finalizing huge intermediate feature maps).
func benchmarkConvGeneralVisionNCHW(b *testing.B, backend compute.Backend, axes compute.ConvolveAxesConfig) {
	type visionBenchCase struct {
		group      string
		name       string
		inputShape shapes.Shape
		build      func(vb *visionConvBuilder, x compute.Value, inShape shapes.Shape) (compute.Value, error)
	}

	cases := []visionBenchCase{
		// Group 1: VisionOps_NCHW — isolated op-family chains (4x or 3x downsampling chains).
		{
			group:      "VisionOps_NCHW",
			name:       "Conv3x3_S1_4x:16x48x72x72",
			inputShape: shapes.Make(dtypes.Float32, 16, 48, 72, 72),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 48, 3, 3, 1, 1, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Conv3x3_S1_4x:16x96x36x36",
			inputShape: shapes.Make(dtypes.Float32, 16, 96, 36, 36),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 96, 3, 3, 1, 1, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Conv3x3_S2_Chain:16x3x224x224",
			inputShape: shapes.Make(dtypes.Float32, 16, 3, 224, 224),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				// MobileNetV4-Small stem + strided 3x3 downsampling stages: 3->32->32->96.
				for _, outC := range []int{32, 32, 96} {
					x, s, err = vb.convLayer(x, s, outC, 3, 3, 2, 1, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "DW3x3_S1_4x:16x32x112x112",
			inputShape: shapes.Make(dtypes.Float32, 16, 32, 112, 112),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 32, 3, 3, 1, 1, 32, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "DW3x3_S1_4x:16x144x56x56",
			inputShape: shapes.Make(dtypes.Float32, 16, 144, 56, 56),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 144, 3, 3, 1, 1, 144, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "DW3x3_S1_4x:16x384x14x14",
			inputShape: shapes.Make(dtypes.Float32, 16, 384, 14, 14),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 384, 3, 3, 1, 1, 384, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "DW3x3_S2_Chain:16x144x56x56",
			inputShape: shapes.Make(dtypes.Float32, 16, 144, 56, 56),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				// 56x56 -> 28x28 -> 14x14 -> 7x7 strided depthwise chain.
				for range 3 {
					x, s, err = vb.convLayer(x, s, 144, 3, 3, 2, 1, 144, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "DW5x5_S1_4x:16x192x18x18",
			inputShape: shapes.Make(dtypes.Float32, 16, 192, 18, 18),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 4 {
					x, s, err = vb.convLayer(x, s, 192, 5, 5, 1, 2, 192, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Pointwise1x1_4x:16x112x112_16to96",
			inputShape: shapes.Make(dtypes.Float32, 16, 16, 112, 112),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for _, outC := range []int{96, 16, 96, 16} {
					x, s, err = vb.convLayer(x, s, outC, 1, 1, 1, 0, 1, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Pointwise1x1_4x:16x56x56_24to144",
			inputShape: shapes.Make(dtypes.Float32, 16, 24, 56, 56),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for _, outC := range []int{144, 24, 144, 24} {
					x, s, err = vb.convLayer(x, s, outC, 1, 1, 1, 0, 1, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Pointwise1x1_4x:16x14x14_64to384",
			inputShape: shapes.Make(dtypes.Float32, 16, 64, 14, 14),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for _, outC := range []int{384, 64, 384, 64} {
					x, s, err = vb.convLayer(x, s, outC, 1, 1, 1, 0, 1, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},
		{
			group:      "VisionOps_NCHW",
			name:       "Pointwise1x1_4x:16x18x18_192to384",
			inputShape: shapes.Make(dtypes.Float32, 16, 192, 18, 18),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for _, outC := range []int{384, 192, 384, 192} {
					x, s, err = vb.convLayer(x, s, outC, 1, 1, 1, 0, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
				}
				return x, nil
			},
		},

		// Group 2: VisionBlocks_NCHW — full multi-op building blocks matching real models.
		{
			group:      "VisionBlocks_NCHW",
			name:       "MobileNetV2_IRB_Downsample:16x16x112x112",
			inputShape: shapes.Make(dtypes.Float32, 16, 16, 112, 112),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				x, s, err = vb.convLayer(x, s, 96, 1, 1, 1, 0, 1, visionActRelu6, nil)
				if err != nil {
					return nil, err
				}
				x, s, err = vb.convLayer(x, s, 96, 3, 3, 2, 1, 96, visionActRelu6, nil)
				if err != nil {
					return nil, err
				}
				x, _, err = vb.convLayer(x, s, 24, 1, 1, 1, 0, 1, visionActNone, nil)
				return x, err
			},
		},
		{
			group:      "VisionBlocks_NCHW",
			name:       "MobileNetV2_IRB_Residual_2x:16x24x56x56",
			inputShape: shapes.Make(dtypes.Float32, 16, 24, 56, 56),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 2 {
					res := x
					h, hs, err := vb.convLayer(x, s, 144, 1, 1, 1, 0, 1, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
					h, hs, err = vb.convLayer(h, hs, 144, 3, 3, 1, 1, 144, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
					x, s, err = vb.convLayer(h, hs, 24, 1, 1, 1, 0, 1, visionActNone, res)
					if err != nil {
						return nil, err
					}
				}
				return x, err
			},
		},
		{
			group:      "VisionBlocks_NCHW",
			name:       "MobileNetV2_IRB_Residual_3x:16x64x14x14",
			inputShape: shapes.Make(dtypes.Float32, 16, 64, 14, 14),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 3 {
					res := x
					h, hs, err := vb.convLayer(x, s, 384, 1, 1, 1, 0, 1, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
					h, hs, err = vb.convLayer(h, hs, 384, 3, 3, 1, 1, 384, visionActRelu6, nil)
					if err != nil {
						return nil, err
					}
					x, s, err = vb.convLayer(h, hs, 64, 1, 1, 1, 0, 1, visionActNone, res)
					if err != nil {
						return nil, err
					}
				}
				return x, err
			},
		},
		{
			group:      "VisionBlocks_NCHW",
			name:       "MobileNetV4_UIB_Residual_2x:16x64x28x28",
			inputShape: shapes.Make(dtypes.Float32, 16, 64, 28, 28),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				var err error
				for range 2 {
					res := x
					h, hs, err := vb.convLayer(x, s, 64, 3, 3, 1, 1, 64, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
					h, hs, err = vb.convLayer(h, hs, 192, 1, 1, 1, 0, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
					h, hs, err = vb.convLayer(h, hs, 192, 5, 5, 1, 2, 192, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
					x, s, err = vb.convLayer(h, hs, 64, 1, 1, 1, 0, 1, visionActNone, res)
					if err != nil {
						return nil, err
					}
				}
				return x, err
			},
		},
		{
			group:      "VisionBlocks_NCHW",
			name:       "HGNetV2_Block_Stage1:16x48x72x72",
			inputShape: shapes.Make(dtypes.Float32, 16, 32, 72, 72),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				// Entry 1x1 projection (matching HGNetV2 stem4: 32->48) so all 7 Concat inputs
				// come from conv outputs and stay in the backend's internal blocked layout.
				cur, curS, err := vb.convLayer(x, s, 48, 1, 1, 1, 0, 1, visionActRelu, nil)
				if err != nil {
					return nil, err
				}
				feats := make([]compute.Value, 0, 7)
				feats = append(feats, cur)
				for range 6 {
					cur, curS, err = vb.convLayer(cur, curS, 48, 3, 3, 1, 1, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
					feats = append(feats, cur)
				}
				cat, err := vb.f.Concatenate(1, feats...)
				if err != nil {
					return nil, err
				}
				catS := shapes.Make(dtypes.Float32, 16, 48*7, 72, 72)
				h, hs, err := vb.convLayer(cat, catS, 64, 1, 1, 1, 0, 1, visionActRelu, nil)
				if err != nil {
					return nil, err
				}
				h, _, err = vb.convLayer(h, hs, 128, 1, 1, 1, 0, 1, visionActRelu, nil)
				return h, err
			},
		},
		{
			group:      "VisionBlocks_NCHW",
			name:       "HGNetV2_Block_Stage2:16x96x36x36",
			inputShape: shapes.Make(dtypes.Float32, 16, 128, 72, 72),
			build: func(vb *visionConvBuilder, x compute.Value, s shapes.Shape) (compute.Value, error) {
				// Entry strided depthwise downsample (matching HGNetV2 stage2 downsample: 128ch 72->36)
				// followed by 6x 3x3 convs (128->96, then 5x 96->96) + Concat + 1x1 aggregation.
				cur, curS, err := vb.convLayer(x, s, 128, 3, 3, 2, 1, 128, visionActNone, nil)
				if err != nil {
					return nil, err
				}
				feats := make([]compute.Value, 0, 7)
				feats = append(feats, cur)
				for range 6 {
					cur, curS, err = vb.convLayer(cur, curS, 96, 3, 3, 1, 1, 1, visionActRelu, nil)
					if err != nil {
						return nil, err
					}
					feats = append(feats, cur)
				}
				cat, err := vb.f.Concatenate(1, feats...)
				if err != nil {
					return nil, err
				}
				catS := shapes.Make(dtypes.Float32, 16, 128+96*6, 36, 36)
				h, hs, err := vb.convLayer(cat, catS, 128, 1, 1, 1, 0, 1, visionActRelu, nil)
				if err != nil {
					return nil, err
				}
				h, _, err = vb.convLayer(h, hs, 256, 1, 1, 1, 0, 1, visionActRelu, nil)
				return h, err
			},
		},
	}

	for _, groupName := range []string{"VisionOps_NCHW", "VisionBlocks_NCHW"} {
		b.Run(groupName, func(b *testing.B) {
			for _, tc := range cases {
				if tc.group != groupName {
					continue
				}
				inData := randomFloat32(tc.inputShape.Size())
				b.Run(tc.name, func(b *testing.B) {
					var totalFlops float64
					be, err := newBenchExec(
						backend,
						[]shapes.Shape{tc.inputShape},
						[]any{inData},
						func(f compute.Function, params []compute.Value) (compute.Value, error) {
							vb := &visionConvBuilder{f: f, axes: axes}
							y, err := tc.build(vb, params[0], tc.inputShape)
							if err != nil {
								return nil, err
							}
							totalFlops = vb.totalFlops
							return f.ReduceSum(y, 2, 3)
						},
					)
					if err != nil {
						if errors.Is(err, compute.ErrNotImplemented) {
							b.Skipf("Skipping benchmark %s: %+v", tc.name, err)
						}
						b.Fatalf("Failed to create benchmark %s: %+v", tc.name, err)
					}

					be.run(b)

					elapsed := b.Elapsed()
					if totalFlops > 0 && elapsed > 0 && b.N > 0 {
						gflops := (totalFlops * float64(b.N)) / (elapsed.Seconds() * 1e9)
						b.ReportMetric(gflops, "GFlops/s")
					}
				})
			}
		})
	}
}
