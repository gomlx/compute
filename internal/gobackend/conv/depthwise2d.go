// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

func init() {
	gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityTyped, execConv2DDepthwise)
}

// SIMD hooks overridden by convgeneral_depthwise2d_simd*.go when built with Go SIMD.
var (
	conv2DDepthwiseNHWCRow3x3Fn func(
		inFlat, kerFlat, outFlat []float32,
		inRow0Base, inRow1Base, inRow2Base, outRowBase int,
		xIntStart, xIntEnd, strideW, padLeft, C int,
	)
	conv2DDepthwiseNHWCPixelFn func(
		inFlat, kerFlat, outPixel []float32,
		inBatchBase, inRowStride, yStart, xStart int,
		kyStart, kyEnd, kxStart, kxEnd int,
		dilH, dilW, kerRowStride, C int,
	)
	conv2DDepthwiseNCHWRowStride1Fn func(
		inFlat, kerPlane, outRow []float32,
		inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
	)
	conv2DDepthwiseNCHWPlaneFn func(
		inPlane, kerPlane, outPlane, scratch []float32,
		inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int,
		post dwPlanePostOp,
	)
	conv2DDepthwiseNCHW3x3PlaneFn func(
		inPlane, kerPlane, outPlane []float32,
		inH, inW, outH, outW, strideH, strideW, padTop, padLeft int,
		post dwPlanePostOp,
	)
)

// dwPlanePostOp carries optional in-register Bias + Residual + ReLU/Clamp parameters
// for NCHW 2D depthwise plane kernels, eliminating the trailing ApplyRowPostOpFloat32 pass.
type dwPlanePostOp struct {
	hasBias  bool
	bias     float32
	resPlane []float32
	actKind  int // Conv1x1DirectActNone, Conv1x1DirectActRelu, or Conv1x1DirectActClamp
	clampMin float32
	clampMax float32
}

func makeDWPlanePostOp(postOp *convPostOpRuntime) (hasPost, inlinePost bool, inlineActKind int) {
	hasPost = postOp != nil && postOp.hasAny
	inlinePost = hasPost && (postOp.hasClamp || postOp.actType == compute.ActivationNone || postOp.actType == compute.ActivationRelu)
	if inlinePost {
		if postOp.hasClamp {
			inlineActKind = Conv1x1DirectActClamp
		} else if postOp.actType == compute.ActivationRelu {
			inlineActKind = Conv1x1DirectActRelu
		}
	}
	return
}

func fillDWZeroRowScalar(outRow, resRow []float32, post dwPlanePostOp, hasRes bool) {
	if !post.hasBias && !hasRes && post.actKind == Conv1x1DirectActNone {
		clear(outRow)
		return
	}
	base := float32(0)
	if post.hasBias {
		base = post.bias
	}
	for x := range outRow {
		v := base
		if hasRes {
			v += resRow[x]
		}
		if post.actKind == Conv1x1DirectActRelu {
			if v < 0 {
				v = 0
			}
		} else if post.actKind == Conv1x1DirectActClamp {
			if v < post.clampMin {
				v = post.clampMin
			}
			if v > post.clampMax {
				v = post.clampMax
			}
		}
		outRow[x] = v
	}
}

// dwNCHWPlaneScratchSize returns the padded row stride and total float32 scratch elements needed
// by conv2DDepthwiseNCHWPlaneFn for a single (b, c) plane with dilH=dilW=1 and strideW in {1, 2}.
func dwNCHWPlaneScratchSize(inH, inW, outW, kW, strideW, padLeft int) (rowStride, totalElems int) {
	if strideW == 1 {
		rowStride = max(padLeft+inW, outW+kW-1) + 16
		return rowStride, inH * rowStride
	}
	// strideW == 2: evenPlane[inH*halfStride] + oddPlane[inH*halfStride] + temp padded row[2*halfStride].
	halfStride := max((padLeft+inW+1)/2, outW+(kW+1)/2) + 16
	return halfStride, (2*inH + 2) * halfStride
}

// padNCHWPlaneStride1 copies inPlane [inH, inW] into padPlane [inH, rowStride] with padLeft
// leading zeros and zero-padded right guard elements so all SIMD loads are strictly in-bounds.
func padNCHWPlaneStride1(inPlane, padPlane []float32, inH, inW, padLeft, rowStride int) {
	rightStart := padLeft + inW
	for y := range inH {
		dst := padPlane[y*rowStride : (y+1)*rowStride]
		if padLeft > 0 {
			clear(dst[:padLeft])
		}
		copy(dst[padLeft:rightStart], inPlane[y*inW:(y+1)*inW])
		clear(dst[rightStart:])
	}
}

// execConv2DDepthwise executes 2D depthwise convolutions (Float32, channelGroupCount == C,
// batchGroupCount == 1, unit input dilations) for both ChannelsLast (NHWC) and ChannelsFirst (NCHW):
//   - NHWC: input [B, inH, inW, C], kernel [kH, kW, 1, C], output [B, outH, outW, C]
//   - NCHW: input [B, C, inH, inW], kernel [C, 1, kH, kW], output [B, C, outH, outW]
func execConv2DDepthwise(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	input, kernel := inputs[0], inputs[1]
	if !isFloatOrHalfDType(input.RawShape.DType) || kernel.RawShape.DType != input.RawShape.DType {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok || params.batchGroupCount != 1 || params.hasInputDilations || params.hasConcatInputs() {
		return nil, gobackend.ErrFallback
	}
	if input.RawShape.Rank() != 4 || kernel.RawShape.Rank() != 4 || node.Shape.Rank() != 4 || node.Shape.IsDynamic() {
		return nil, gobackend.ErrFallback
	}
	axes := params.axes
	if len(axes.InputSpatial) != 2 || len(axes.OutputSpatial) != 2 || len(axes.KernelSpatial) != 2 {
		return nil, gobackend.ErrFallback
	}

	isNHWC := axes.InputBatch == 0 && axes.InputSpatial[0] == 1 && axes.InputSpatial[1] == 2 && axes.InputChannels == 3 &&
		axes.OutputBatch == 0 && axes.OutputSpatial[0] == 1 && axes.OutputSpatial[1] == 2 && axes.OutputChannels == 3 &&
		axes.KernelSpatial[0] == 0 && axes.KernelSpatial[1] == 1 && axes.KernelInputChannels == 2 && axes.KernelOutputChannels == 3

	isNCHW := !isNHWC &&
		axes.InputBatch == 0 && axes.InputChannels == 1 && axes.InputSpatial[0] == 2 && axes.InputSpatial[1] == 3 &&
		axes.OutputBatch == 0 && axes.OutputChannels == 1 && axes.OutputSpatial[0] == 2 && axes.OutputSpatial[1] == 3 &&
		axes.KernelOutputChannels == 0 && axes.KernelInputChannels == 1 && axes.KernelSpatial[0] == 2 && axes.KernelSpatial[1] == 3

	if !isNHWC && !isNCHW {
		return nil, gobackend.ErrFallback
	}

	var B, inH, inW, C, kH, kW, outH, outW int
	outShape := node.Shape
	if isNHWC {
		B = input.RawShape.Dimensions[0]
		inH = input.RawShape.Dimensions[1]
		inW = input.RawShape.Dimensions[2]
		C = input.RawShape.Dimensions[3]
		kH = kernel.RawShape.Dimensions[0]
		kW = kernel.RawShape.Dimensions[1]
		if C <= 0 || kH <= 0 || kW <= 0 || params.channelGroupCount != C ||
			kernel.RawShape.Dimensions[2] != 1 || kernel.RawShape.Dimensions[3] != C {
			return nil, gobackend.ErrFallback
		}
		outH = outShape.Dimensions[1]
		outW = outShape.Dimensions[2]
	} else {
		B = input.RawShape.Dimensions[0]
		C = input.RawShape.Dimensions[1]
		inH = input.RawShape.Dimensions[2]
		inW = input.RawShape.Dimensions[3]
		kH = kernel.RawShape.Dimensions[2]
		kW = kernel.RawShape.Dimensions[3]
		if C <= 0 || kH <= 0 || kW <= 0 || params.channelGroupCount != C ||
			kernel.RawShape.Dimensions[0] != C || kernel.RawShape.Dimensions[1] != 1 {
			return nil, gobackend.ErrFallback
		}
		outH = outShape.Dimensions[2]
		outW = outShape.Dimensions[3]
	}

	strideH, strideW := 1, 1
	if len(params.strides) == 2 {
		if params.strides[0] > 0 {
			strideH = params.strides[0]
		}
		if params.strides[1] > 0 {
			strideW = params.strides[1]
		}
	}
	padTop, padBottom, padLeft, padRight := 0, 0, 0, 0
	if len(params.paddings) == 2 {
		padTop = params.paddings[0][0]
		padBottom = params.paddings[0][1]
		padLeft = params.paddings[1][0]
		padRight = params.paddings[1][1]
	}
	if padTop < 0 || padBottom < 0 || padLeft < 0 || padRight < 0 {
		return nil, gobackend.ErrFallback
	}
	dilH, dilW := 1, 1
	if len(params.kernelDilations) == 2 {
		if params.kernelDilations[0] > 0 {
			dilH = params.kernelDilations[0]
		}
		if params.kernelDilations[1] > 0 {
			dilW = params.kernelDilations[1]
		}
	}

	if isNHWC && params.postOp.hasAny() {
		return nil, gobackend.ErrFallback
	}
	if isHalfDType(input.RawShape.DType) {
		return execConvHalfViaFloat32(backend, node, inputs, execConv2DDepthwise)
	}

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

	if isNHWC {
		execConv2DDepthwiseNHWC(backend, inFlat, kerFlat, outFlat, B, inH, inW, outH, outW, C, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW)
	} else {
		postOp, err := resolveConvPostOpFloat32(backend, params, inputs)
		if err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		defer postOp.release(backend)
		execConv2DDepthwiseNCHW(backend, inFlat, kerFlat, outFlat, B, C, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW, &postOp)
	}
	return output, nil
}

// validKernelRange computes the half-open range [kStart, kEnd) of kernel indices k in [0, K)
// such that 0 <= start + k*dil < inDim.
func validKernelRange(start, K, dil, inDim int) (kStart, kEnd int) {
	if start < 0 {
		kStart = (-start + dil - 1) / dil
	}
	if start >= inDim {
		return K, 0
	}
	maxValid := (inDim - 1 - start) / dil
	kEnd = min(K, maxValid+1)
	if kStart >= kEnd {
		return K, 0
	}
	return kStart, kEnd
}

// interiorOutRange computes the half-open output range [outStart, outEnd) where every kernel
// tap k in [0, K) satisfies 0 <= outIdx*stride - pad + k*dil < inDim.
func interiorOutRange(outDim, inDim, K, stride, pad, dil int) (outStart, outEnd int) {
	if pad > 0 {
		outStart = min(outDim, (pad+stride-1)/stride)
	}
	maxKer := (K - 1) * dil
	limit := inDim - 1 - maxKer + pad
	if limit < 0 {
		return outStart, outStart
	}
	outEnd = min(outDim, limit/stride+1)
	if outEnd < outStart {
		outEnd = outStart
	}
	return outStart, outEnd
}

func execConv2DDepthwiseNHWC(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, inH, inW, outH, outW, C, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	row3x3Fn := conv2DDepthwiseNHWCRow3x3Fn
	if row3x3Fn == nil {
		row3x3Fn = conv2DDepthwiseNHWCRow3x3Scalar
	}
	pixelFn := conv2DDepthwiseNHWCPixelFn
	if pixelFn == nil {
		pixelFn = conv2DDepthwiseNHWCPixelScalar
	}

	inRowStride := inW * C
	inBatchStride := inH * inRowStride
	outRowStride := outW * C
	outBatchStride := outH * outRowStride
	kerRowStride := kW * C
	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, strideW, padLeft, dilW)
	is3x3UnitDil := kH == 3 && kW == 3 && dilH == 1 && dilW == 1

	totalRows := B * outH
	runRows := func(rStart, rEnd int) {
		for r := rStart; r < rEnd; r++ {
			b := r / outH
			outY := r % outH
			inBatchBase := b * inBatchStride
			outRowBase := b*outBatchStride + outY*outRowStride
			yStart := outY*strideH - padTop
			kyStart, kyEnd := validKernelRange(yStart, kH, dilH, inH)
			if kyStart >= kyEnd {
				clear(outFlat[outRowBase : outRowBase+outRowStride])
				continue
			}

			// Left border pixels.
			for outX := 0; outX < xIntStart; outX++ {
				xStart := outX*strideW - padLeft
				kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
				outPixel := outFlat[outRowBase+outX*C : outRowBase+(outX+1)*C]
				if kxStart >= kxEnd {
					clear(outPixel)
					continue
				}
				pixelFn(inFlat, kerFlat, outPixel, inBatchBase, inRowStride, yStart, xStart, kyStart, kyEnd, kxStart, kxEnd, dilH, dilW, kerRowStride, C)
			}

			// Interior pixels (all kW taps in-bounds).
			if xIntStart < xIntEnd {
				if is3x3UnitDil && kyStart == 0 && kyEnd == 3 {
					inRow0 := inBatchBase + yStart*inRowStride
					row3x3Fn(inFlat, kerFlat, outFlat, inRow0, inRow0+inRowStride, inRow0+2*inRowStride, outRowBase, xIntStart, xIntEnd, strideW, padLeft, C)
				} else {
					for outX := xIntStart; outX < xIntEnd; outX++ {
						xStart := outX*strideW - padLeft
						outPixel := outFlat[outRowBase+outX*C : outRowBase+(outX+1)*C]
						pixelFn(inFlat, kerFlat, outPixel, inBatchBase, inRowStride, yStart, xStart, kyStart, kyEnd, 0, kW, dilH, dilW, kerRowStride, C)
					}
				}
			}

			// Right border pixels.
			for outX := xIntEnd; outX < outW; outX++ {
				xStart := outX*strideW - padLeft
				kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
				outPixel := outFlat[outRowBase+outX*C : outRowBase+(outX+1)*C]
				if kxStart >= kxEnd {
					clear(outPixel)
					continue
				}
				pixelFn(inFlat, kerFlat, outPixel, inBatchBase, inRowStride, yStart, xStart, kyStart, kyEnd, kxStart, kxEnd, dilH, dilW, kerRowStride, C)
			}
		}
	}

	const (
		minParallelMACs = 163840
		minChunkMACs    = 49152
	)
	rowMACs := outW * C * kH * kW
	totalMACs := totalRows * rowMACs
	if totalRows > 1 && totalMACs >= minParallelMACs &&
		backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		minRows := max(1, minChunkMACs/max(1, rowMACs))
		backend.Scheduler.ParallelizeChunks(totalRows, minRows, runRows)
	} else {
		runRows(0, totalRows)
	}
}

func execConv2DDepthwiseNCHW(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, C, inH, inW, outH, outW, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW int,
	postOp *convPostOpRuntime,
) {
	rowStride1Fn := conv2DDepthwiseNCHWRowStride1Fn
	if rowStride1Fn == nil {
		rowStride1Fn = conv2DDepthwiseNCHWRowStride1Scalar
	}

	inPlaneStride := inH * inW
	outPlaneStride := outH * outW
	kerPlaneStride := kH * kW

	const (
		minParallelMACs = 163840
		minChunkMACs    = 49152
	)

	// Fast zero-copy 3x3 plane path for wide spatial maps (dilH=dilW=1):
	//   - strideW == 1 && outW > 32 (e.g. 56x56, 72x72, 112x112): avoids copying large planes into padPlane.
	//   - strideW == 2 && outW > 16 (e.g. 28x28 from 56x56, 56x56 from 112x112): deinterleaves directly in
	//     registers from inPlane, avoiding even/odd scratch copies and store-to-load forwarding stalls.
	// Narrower planes (7x7, 14x14, 28x28 stride-1) stay on the L1D-resident full-plane padded kernel below,
	// which executes 1-2 unmasked vectors per row with zero scalar border calls and zero masked loads.
	totalPlanes := B * C
	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}
	plane3x3Fn := conv2DDepthwiseNCHW3x3PlaneFn
	if plane3x3Fn != nil && kH == 3 && kW == 3 && dilH == 1 && dilW == 1 &&
		((strideW == 1 && outW > 32) || (strideW == 2 && outW > 16)) &&
		(totalPlanes >= effPar || outH < 16 || totalPlanes*outH*outW*9 < minParallelMACs) {
		hasPost, inlinePost, inlineActKind := makeDWPlanePostOp(postOp)
		runPlanes := func(pStart, pEnd int) {
			for bc := pStart; bc < pEnd; bc++ {
				c := bc % C
				inPlane := inFlat[bc*inPlaneStride : (bc+1)*inPlaneStride]
				kerPlane := kerFlat[c*kerPlaneStride : (c+1)*kerPlaneStride]
				outOff := bc * outPlaneStride
				outPlane := outFlat[outOff : outOff+outPlaneStride]
				var dwPost dwPlanePostOp
				if inlinePost {
					dwPost.hasBias, dwPost.bias = postOp.channelBiasAt(c)
					if len(postOp.residual) > 0 {
						dwPost.resPlane = postOp.residual[outOff : outOff+outPlaneStride]
					}
					dwPost.actKind = inlineActKind
					dwPost.clampMin = postOp.clampMin
					dwPost.clampMax = postOp.clampMax
				}
				plane3x3Fn(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, strideW, padTop, padLeft, dwPost)
				if hasPost && !inlinePost {
					hasBias, bVal := postOp.channelBiasAt(c)
					var resPlane []float32
					if len(postOp.residual) > 0 {
						resPlane = postOp.residual[outOff : outOff+outPlaneStride]
					}
					matmul.ApplyRowPostOpFloat32(outPlane, outPlane, resPlane, hasBias, bVal,
						postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
				}
			}
		}

		planeMACs := outH * outW * 9
		totalMACs := totalPlanes * planeMACs
		if totalPlanes > 1 && totalMACs >= minParallelMACs &&
			backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			minPlanes := max(1, minChunkMACs/max(1, planeMACs))
			backend.Scheduler.ParallelizeChunks(totalPlanes, minPlanes, runPlanes)
		} else {
			runPlanes(0, totalPlanes)
		}
		return
	}

	// Fast horizontally-padded plane path (dilH=dilW=1, strideW in {1, 2}):
	//   - For strideW == 2: pads and deinterleaves each input row once into even/odd planes so
	//     strided depthwise runs as full-width unit-stride SIMD instead of scalar loops.
	//   - For strideW == 1: eliminates scalar border/tail loops and narrow-row read-modify-write
	//     when spatial width is small/medium (outW <= 32) or border fraction is high (kW >= 5).
	//   - Fuses Bias + Residual + ReLU/Clamp directly in SIMD registers.
	planeFn := conv2DDepthwiseNCHWPlaneFn
	if planeFn != nil && dilH == 1 && dilW == 1 && (strideW == 2 || (strideW == 1 && (outW <= 32 || kW >= 5))) {
		_, scratchElems := dwNCHWPlaneScratchSize(inH, inW, outW, kW, strideW, padLeft)
		// Cap scratch per worker to 256 KiB (65536 float32s) and ensure enough planes to parallelize
		// when parallel execution is worthwhile.
		if scratchElems <= 65536 && (totalPlanes >= effPar || outH < 16 || totalPlanes*outH*outW*kH*kW < minParallelMACs) {
			hasPost, inlinePost, inlineActKind := makeDWPlanePostOp(postOp)
			runPlanesWithScratch := func(pStart, pEnd int, scratch []float32) {
				for bc := pStart; bc < pEnd; bc++ {
					c := bc % C
					inPlane := inFlat[bc*inPlaneStride : (bc+1)*inPlaneStride]
					kerPlane := kerFlat[c*kerPlaneStride : (c+1)*kerPlaneStride]
					outOff := bc * outPlaneStride
					outPlane := outFlat[outOff : outOff+outPlaneStride]
					var dwPost dwPlanePostOp
					if inlinePost {
						dwPost.hasBias, dwPost.bias = postOp.channelBiasAt(c)
						if len(postOp.residual) > 0 {
							dwPost.resPlane = postOp.residual[outOff : outOff+outPlaneStride]
						}
						dwPost.actKind = inlineActKind
						dwPost.clampMin = postOp.clampMin
						dwPost.clampMax = postOp.clampMax
					}
					planeFn(inPlane, kerPlane, outPlane, scratch, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, dwPost)
					if hasPost && !inlinePost {
						hasBias, bVal := postOp.channelBiasAt(c)
						var resPlane []float32
						if len(postOp.residual) > 0 {
							resPlane = postOp.residual[outOff : outOff+outPlaneStride]
						}
						matmul.ApplyRowPostOpFloat32(outPlane, outPlane, resPlane, hasBias, bVal,
							postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
					}
				}
			}
			var runPlanes func(pStart, pEnd int)
			switch {
			case scratchElems <= 512:
				runPlanes = func(pStart, pEnd int) {
					var smallBuf [512]float32
					runPlanesWithScratch(pStart, pEnd, smallBuf[:scratchElems])
				}
			case scratchElems <= 4608:
				runPlanes = func(pStart, pEnd int) {
					var medBuf [4608]float32
					runPlanesWithScratch(pStart, pEnd, medBuf[:scratchElems])
				}
			default:
				runPlanes = func(pStart, pEnd int) {
					buf, flat, err := GetScratchFloat32(backend, scratchElems)
					if err != nil {
						runPlanesWithScratch(pStart, pEnd, make([]float32, scratchElems))
						return
					}
					defer backend.PutBuffer(buf)
					runPlanesWithScratch(pStart, pEnd, flat)
				}
			}

			planeMACs := outH * outW * kH * kW
			totalMACs := totalPlanes * planeMACs
			if totalPlanes > 1 && totalMACs >= minParallelMACs &&
				backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
				minPlanes := max(1, minChunkMACs/max(1, planeMACs))
				backend.Scheduler.ParallelizeChunks(totalPlanes, minPlanes, runPlanes)
			} else {
				runPlanes(0, totalPlanes)
			}
			return
		}
	}

	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, strideW, padLeft, dilW)

	hasPost := postOp != nil && postOp.hasAny
	totalRows := B * C * outH
	runRows := func(rStart, rEnd int) {
		for r := rStart; r < rEnd; r++ {
			bc := r / outH
			outY := r % outH
			c := bc % C
			inPlaneBase := bc * inPlaneStride
			outRowBase := bc*outPlaneStride + outY*outW
			outRow := outFlat[outRowBase : outRowBase+outW]
			yStart := outY*strideH - padTop
			kyStart, kyEnd := validKernelRange(yStart, kH, dilH, inH)
			if kyStart >= kyEnd {
				clear(outRow)
			} else {
				kerPlane := kerFlat[c*kerPlaneStride : (c+1)*kerPlaneStride]
				if strideW == 1 {
					rowStride1Fn(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft)
				} else {
					conv2DDepthwiseNCHWRowStridedScalar(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, strideW, dilH, dilW, padLeft, xIntStart, xIntEnd)
				}
			}
			if hasPost {
				hasBias, bVal := postOp.channelBiasAt(c)
				var resRow []float32
				if len(postOp.residual) > 0 {
					resRow = postOp.residual[outRowBase : outRowBase+outW]
				}
				matmul.ApplyRowPostOpFloat32(outRow, outRow, resRow, hasBias, bVal,
					postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
			}
		}
	}

	rowMACs := outW * kH * kW
	totalMACs := totalRows * rowMACs
	if totalRows > 1 && totalMACs >= minParallelMACs &&
		backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		minRows := max(1, minChunkMACs/max(1, rowMACs))
		backend.Scheduler.ParallelizeChunks(totalRows, minRows, runRows)
	} else {
		runRows(0, totalRows)
	}
}

func conv2DDepthwiseNHWCRow3x3Scalar(
	inFlat, kerFlat, outFlat []float32,
	inRow0Base, inRow1Base, inRow2Base, outRowBase int,
	xIntStart, xIntEnd, strideW, padLeft, C int,
) {
	w00 := kerFlat[0:C]
	w01 := kerFlat[C : 2*C]
	w02 := kerFlat[2*C : 3*C]
	w10 := kerFlat[3*C : 4*C]
	w11 := kerFlat[4*C : 5*C]
	w12 := kerFlat[5*C : 6*C]
	w20 := kerFlat[6*C : 7*C]
	w21 := kerFlat[7*C : 8*C]
	w22 := kerFlat[8*C : 9*C]
	for outX := xIntStart; outX < xIntEnd; outX++ {
		xOff := (outX*strideW - padLeft) * C
		r0 := inFlat[inRow0Base+xOff : inRow0Base+xOff+3*C]
		r1 := inFlat[inRow1Base+xOff : inRow1Base+xOff+3*C]
		r2 := inFlat[inRow2Base+xOff : inRow2Base+xOff+3*C]
		dst := outFlat[outRowBase+outX*C : outRowBase+(outX+1)*C]
		for c := range C {
			dst[c] = r0[c]*w00[c] + r0[c+C]*w01[c] + r0[c+2*C]*w02[c] +
				r1[c]*w10[c] + r1[c+C]*w11[c] + r1[c+2*C]*w12[c] +
				r2[c]*w20[c] + r2[c+C]*w21[c] + r2[c+2*C]*w22[c]
		}
	}
}

func conv2DDepthwiseNHWCPixelScalar(
	inFlat, kerFlat, outPixel []float32,
	inBatchBase, inRowStride, yStart, xStart int,
	kyStart, kyEnd, kxStart, kxEnd int,
	dilH, dilW, kerRowStride, C int,
) {
	first := true
	for ky := kyStart; ky < kyEnd; ky++ {
		inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride
		kerYBase := ky * kerRowStride
		for kx := kxStart; kx < kxEnd; kx++ {
			inOff := inYBase + (xStart+kx*dilW)*C
			kerOff := kerYBase + kx*C
			inPix := inFlat[inOff : inOff+C]
			wPix := kerFlat[kerOff : kerOff+C]
			if first {
				for c := range C {
					outPixel[c] = inPix[c] * wPix[c]
				}
				first = false
			} else {
				for c := range C {
					outPixel[c] += inPix[c] * wPix[c]
				}
			}
		}
	}
}

func conv2DDepthwiseNCHWRowStride1Scalar(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
) {
	outW := len(outRow)
	clear(outRow)
	for ky := kyStart; ky < kyEnd; ky++ {
		inRow := inFlat[inPlaneBase+(yStart+ky*dilH)*inW : inPlaneBase+(yStart+ky*dilH+1)*inW]
		kerRow := kerPlane[ky*kW : (ky+1)*kW]
		for kx := range kW {
			w := kerRow[kx]
			shift := kx*dilW - padLeft
			xStart := max(0, -shift)
			xEnd := min(outW, inW-shift)
			for x := xStart; x < xEnd; x++ {
				outRow[x] += inRow[x+shift] * w
			}
		}
	}
}

func conv2DDepthwiseNCHWRowStridedScalar(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, strideW, dilH, dilW, padLeft int,
	xIntStart, xIntEnd int,
) {
	outW := len(outRow)
	// Left border.
	for outX := 0; outX < xIntStart; outX++ {
		xStart := outX*strideW - padLeft
		kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
		if kxStart >= kxEnd {
			outRow[outX] = 0
			continue
		}
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW
			kerRowBase := ky * kW
			for kx := kxStart; kx < kxEnd; kx++ {
				acc += inFlat[inRowBase+xStart+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[outX] = acc
	}
	// Interior.
	for outX := xIntStart; outX < xIntEnd; outX++ {
		xStart := outX*strideW - padLeft
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW
			kerRowBase := ky * kW
			for kx := range kW {
				acc += inFlat[inRowBase+xStart+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[outX] = acc
	}
	// Right border.
	for outX := xIntEnd; outX < outW; outX++ {
		xStart := outX*strideW - padLeft
		kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
		if kxStart >= kxEnd {
			outRow[outX] = 0
			continue
		}
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW
			kerRowBase := ky * kW
			for kx := kxStart; kx < kxEnd; kx++ {
				acc += inFlat[inRowBase+xStart+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[outX] = acc
	}
}
