// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityTyped, execConv1DDepthwise)
}

// conv1DDepthwiseK4Float32Fn is overridden by convgeneral_depthwise_simd.go when built with Go SIMD.
var conv1DDepthwiseK4Float32Fn func(inFlat, kerFlat, outRow []float32, inBase, C int)

// conv1DDepthwiseGeneralFloat32Fn is overridden by convgeneral_depthwise_simd.go when built with Go SIMD.
var conv1DDepthwiseGeneralFloat32Fn func(inFlat, kerFlat, outRow []float32, inBatchBase, inS, tStart, K, C int)

// execConv1DDepthwise executes 1D channels-last depthwise convolutions:
//   - input:  [B, inS, C]
//   - kernel: [K, 1, C]
//   - output: [B, outS, C]
//   - channelGroupCount == C, batchGroupCount == 1, unit dilations, Float32
//
// It avoids generic grouped-conv overhead and computes all K taps in a single pass per output row,
// keeping overlapping input rows hot in L1/L2 cache.
func execConv1DDepthwise(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	input, kernel := inputs[0], inputs[1]
	if !isFloatOrHalfDType(input.RawShape.DType) || kernel.RawShape.DType != input.RawShape.DType {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok || params.batchGroupCount != 1 || params.hasInputDilations || params.hasKernelDilations {
		return nil, gobackend.ErrFallback
	}
	if input.RawShape.Rank() != 3 || kernel.RawShape.Rank() != 3 || node.Shape.Rank() != 3 {
		return nil, gobackend.ErrFallback
	}
	axes := params.axes
	if axes.InputBatch != 0 || len(axes.InputSpatial) != 1 || axes.InputSpatial[0] != 1 || axes.InputChannels != 2 ||
		axes.OutputBatch != 0 || len(axes.OutputSpatial) != 1 || axes.OutputSpatial[0] != 1 || axes.OutputChannels != 2 ||
		len(axes.KernelSpatial) != 1 || axes.KernelSpatial[0] != 0 || axes.KernelInputChannels != 1 || axes.KernelOutputChannels != 2 {
		return nil, gobackend.ErrFallback
	}

	B := input.RawShape.Dimensions[0]
	inS := input.RawShape.Dimensions[1]
	C := input.RawShape.Dimensions[2]
	K := kernel.RawShape.Dimensions[0]
	if C <= 0 || K <= 0 || params.channelGroupCount != C || kernel.RawShape.Dimensions[1] != 1 || kernel.RawShape.Dimensions[2] != C {
		return nil, gobackend.ErrFallback
	}

	stride := 1
	if len(params.strides) == 1 && params.strides[0] > 0 {
		stride = params.strides[0]
	}
	padLeft, padRight := 0, 0
	if len(params.paddings) == 1 {
		padLeft = params.paddings[0][0]
		padRight = params.paddings[0][1]
	}
	if padLeft < 0 || padRight < 0 {
		return nil, gobackend.ErrFallback
	}

	outShape := node.Shape
	if outShape.IsDynamic() {
		return nil, gobackend.ErrFallback
	}
	if isHalfDType(input.RawShape.DType) {
		return execConvHalfViaFloat32(backend, node, inputs, execConv1DDepthwise)
	}
	outS := outShape.Dimensions[1]
	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return output, nil
	}

	inFlat := input.Flat.([]float32)
	kerFlat := kernel.Flat.([]float32)
	outFlat := output.Flat.([]float32)

	k4Fn := conv1DDepthwiseK4Float32Fn
	if k4Fn == nil {
		k4Fn = conv1DDepthwiseK4Float32Scalar
	}
	genFn := conv1DDepthwiseGeneralFloat32Fn
	if genFn == nil {
		genFn = conv1DDepthwiseGeneralFloat32Scalar
	}

	inBatchStride := inS * C
	outBatchStride := outS * C
	totalRows := B * outS
	unpadded := padLeft == 0 && padRight == 0

	runRows := func(rStart, rEnd int) {
		for r := rStart; r < rEnd; r++ {
			b := r / outS
			t := r % outS
			inBatchBase := b * inBatchStride
			outBase := b*outBatchStride + t*C
			outRow := outFlat[outBase : outBase+C]
			tStart := t*stride - padLeft
			if (unpadded || (tStart >= 0 && tStart+K <= inS)) && K == 4 {
				k4Fn(inFlat, kerFlat, outRow, inBatchBase+tStart*C, C)
			} else {
				genFn(inFlat, kerFlat, outRow, inBatchBase, inS, tStart, K, C)
			}
		}
	}

	const (
		// minParallelMACs is the minimum total multiply-accumulates (B * outS * C * K)
		// required before parallelizing across output rows.
		minParallelMACs = 163840
		// minChunkMACs is the target minimum multiply-accumulates per scheduler chunk
		// once parallelization is enabled, decoupled from minParallelMACs so worker
		// fan-out scales proportionally with total work instead of over-subscribing
		// small/medium convolutions.
		minChunkMACs = 49152
	)
	rowMACs := C * K
	totalMACs := totalRows * rowMACs
	if totalRows > 1 && totalMACs >= minParallelMACs &&
		backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		minRows := max(1, minChunkMACs/max(1, rowMACs))
		backend.Scheduler.ParallelizeChunks(totalRows, minRows, runRows)
	} else {
		runRows(0, totalRows)
	}
	return output, nil
}

func conv1DDepthwiseK4Float32Scalar(inFlat, kerFlat, outRow []float32, inBase, C int) {
	in0 := inFlat[inBase : inBase+C]
	in1 := inFlat[inBase+C : inBase+2*C]
	in2 := inFlat[inBase+2*C : inBase+3*C]
	in3 := inFlat[inBase+3*C : inBase+4*C]
	w0 := kerFlat[0:C]
	w1 := kerFlat[C : 2*C]
	w2 := kerFlat[2*C : 3*C]
	w3 := kerFlat[3*C : 4*C]
	for c := range C {
		outRow[c] = in0[c]*w0[c] + in1[c]*w1[c] + in2[c]*w2[c] + in3[c]*w3[c]
	}
}

func conv1DDepthwiseGeneralFloat32Scalar(inFlat, kerFlat, outRow []float32, inBatchBase, inS, tStart, K, C int) {
	kStart := max(0, -tStart)
	kEnd := min(K, inS-tStart)
	if kStart >= kEnd {
		clear(outRow)
		return
	}
	firstIn := inFlat[inBatchBase+(tStart+kStart)*C : inBatchBase+(tStart+kStart+1)*C]
	firstW := kerFlat[kStart*C : (kStart+1)*C]
	for c := range C {
		outRow[c] = firstIn[c] * firstW[c]
	}
	for k := kStart + 1; k < kEnd; k++ {
		inRow := inFlat[inBatchBase+(tStart+k)*C : inBatchBase+(tStart+k+1)*C]
		wRow := kerFlat[k*C : (k+1)*C]
		for c := range C {
			outRow[c] += inRow[c] * wRow[c]
		}
	}
}
