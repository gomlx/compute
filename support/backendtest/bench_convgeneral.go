// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"errors"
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
	for benchIdx < len(benchCases) {
		benchCase := benchCases[benchIdx]
		for benchCase.model == "" {
			benchIdx++
			if benchIdx >= len(benchCases) {
				return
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
}
