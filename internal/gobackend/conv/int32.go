// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

var dwInt32ScratchPool = sync.Pool{
	New: func() any {
		return new([8192]int32)
	},
}

// SIMD hooks overridden by int32_simd.go when built with Go 1.27 GOEXPERIMENT=simd.
var (
	gemmInt32SIMDFn func(a, b, c []int32, M, N, K, ldc int)
	dwPlaneInt32Fn  func(inPlane, kerPlane, outPlane, scratch []int32, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW int)
)

func init() {
	gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityTyped, execConvNCHWInt32)
}

// execConvNCHWInt32 executes 1D (NCW) and 2D (NCHW) Int32 convolutions (such as ONNX ConvInteger)
// via three fast paths:
//  1. Plane-parallel SIMD 2D depthwise convolution (groups == inC == outC).
//  2. Zero-copy direct tiled SIMD Int32 GEMM for unit-stride unpadded 1x1 pointwise convolutions.
//  3. L2-tiled parallel im2col + SIMD Int32 GEMM for general kH x kW standard and grouped convolutions.
func execConvNCHWInt32(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	input, kernel := inputs[0], inputs[1]
	if input.RawShape.DType != dtypes.Int32 || kernel.RawShape.DType != dtypes.Int32 || node.Shape.DType != dtypes.Int32 {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok || params.batchGroupCount != 1 || params.hasInputDilations || params.hasConcatInputs() || params.postOp.hasAny() {
		return nil, gobackend.ErrFallback
	}
	rank := input.RawShape.Rank()
	if (rank != 3 && rank != 4) || kernel.RawShape.Rank() != rank || node.Shape.Rank() != rank || node.Shape.IsDynamic() {
		return nil, gobackend.ErrFallback
	}
	axes := params.axes
	spatialRank := rank - 2
	if len(axes.InputSpatial) != spatialRank || len(axes.OutputSpatial) != spatialRank || len(axes.KernelSpatial) != spatialRank {
		return nil, gobackend.ErrFallback
	}
	if axes.InputBatch != 0 || axes.InputChannels != 1 ||
		axes.OutputBatch != 0 || axes.OutputChannels != 1 ||
		axes.KernelOutputChannels != 0 || axes.KernelInputChannels != 1 {
		return nil, gobackend.ErrFallback
	}
	if spatialRank == 1 {
		if axes.InputSpatial[0] != 2 || axes.OutputSpatial[0] != 2 || axes.KernelSpatial[0] != 2 {
			return nil, gobackend.ErrFallback
		}
	} else {
		if axes.InputSpatial[0] != 2 || axes.InputSpatial[1] != 3 ||
			axes.OutputSpatial[0] != 2 || axes.OutputSpatial[1] != 3 ||
			axes.KernelSpatial[0] != 2 || axes.KernelSpatial[1] != 3 {
			return nil, gobackend.ErrFallback
		}
	}

	B := input.RawShape.Dimensions[0]
	inC := input.RawShape.Dimensions[1]
	outC := node.Shape.Dimensions[1]
	groups := params.channelGroupCount
	if groups <= 0 || inC <= 0 || outC <= 0 || inC%groups != 0 || outC%groups != 0 {
		return nil, gobackend.ErrFallback
	}
	inCPerGroup := inC / groups
	outCPerGroup := outC / groups
	if kernel.RawShape.Dimensions[0] != outC || kernel.RawShape.Dimensions[1] != inCPerGroup {
		return nil, gobackend.ErrFallback
	}

	var inH, inW, outH, outW, kH, kW int
	strideH, strideW := 1, 1
	padTop, padBottom, padLeft, padRight := 0, 0, 0, 0
	dilH, dilW := 1, 1
	if spatialRank == 1 {
		inH, inW = 1, input.RawShape.Dimensions[2]
		outH, outW = 1, node.Shape.Dimensions[2]
		kH, kW = 1, kernel.RawShape.Dimensions[2]
		if len(params.strides) == 1 && params.strides[0] > 0 {
			strideW = params.strides[0]
		}
		if len(params.paddings) == 1 {
			padLeft, padRight = params.paddings[0][0], params.paddings[0][1]
		}
		if len(params.kernelDilations) == 1 && params.kernelDilations[0] > 0 {
			dilW = params.kernelDilations[0]
		}
	} else {
		inH, inW = input.RawShape.Dimensions[2], input.RawShape.Dimensions[3]
		outH, outW = node.Shape.Dimensions[2], node.Shape.Dimensions[3]
		kH, kW = kernel.RawShape.Dimensions[2], kernel.RawShape.Dimensions[3]
		if len(params.strides) == 2 {
			if params.strides[0] > 0 {
				strideH = params.strides[0]
			}
			if params.strides[1] > 0 {
				strideW = params.strides[1]
			}
		}
		if len(params.paddings) == 2 {
			padTop, padBottom = params.paddings[0][0], params.paddings[0][1]
			padLeft, padRight = params.paddings[1][0], params.paddings[1][1]
		}
		if len(params.kernelDilations) == 2 {
			if params.kernelDilations[0] > 0 {
				dilH = params.kernelDilations[0]
			}
			if params.kernelDilations[1] > 0 {
				dilW = params.kernelDilations[1]
			}
		}
	}
	if padTop < 0 || padBottom < 0 || padLeft < 0 || padRight < 0 || kH <= 0 || kW <= 0 {
		return nil, gobackend.ErrFallback
	}

	outShape := node.Shape
	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return output, nil
	}

	inFlat := input.Flat.([]int32)
	kerFlat := kernel.Flat.([]int32)
	outFlat := output.Flat.([]int32)

	// Path 1: 2D depthwise NCHW (groups == inC == outC).
	if spatialRank == 2 && groups == inC && groups == outC && inCPerGroup == 1 {
		execConv2DDepthwiseNCHWInt32(
			backend, inFlat, kerFlat, outFlat,
			B, inC, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW,
		)
		return output, nil
	}

	inHW := inH * inW
	outHW := outH * outW
	K := inCPerGroup * kH * kW
	inBatchStride := inC * inHW
	outBatchStride := outC * outHW
	inGroupStride := inCPerGroup * inHW
	outGroupStride := outCPerGroup * outHW
	kerGroupStride := outCPerGroup * K

	gemmFn := gemmInt32Scalar
	if gemmInt32SIMDFn != nil {
		gemmFn = gemmInt32SIMDFn
	}

	// Path 2: Unit-stride unpadded 1x1 pointwise conv -> direct zero-copy Int32 GEMM.
	is1x1Direct := kH == 1 && kW == 1 && strideH == 1 && strideW == 1 &&
		padTop == 0 && padBottom == 0 && padLeft == 0 && padRight == 0 &&
		outH == inH && outW == inW
	if is1x1Direct {
		execConv1x1NCHWInt32(
			backend, gemmFn, inFlat, kerFlat, outFlat,
			B, groups, outCPerGroup, inCPerGroup, outHW,
			inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride,
		)
		return output, nil
	}

	// Path 3: L2-tiled parallel im2col + Int32 GEMM.
	if err := execConvIm2ColNCHWInt32(
		backend, gemmFn, inFlat, kerFlat, outFlat,
		B, groups, inCPerGroup, outCPerGroup,
		inH, inW, outH, outW, kH, kW,
		strideH, strideW, padTop, padLeft, dilH, dilW,
		inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride,
	); err != nil {
		backend.PutBuffer(output)
		return nil, err
	}
	return output, nil
}

func execConv2DDepthwiseNCHWInt32(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []int32,
	B, C, inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	planeFn := dwPlaneInt32Scalar
	if dwPlaneInt32Fn != nil {
		planeFn = dwPlaneInt32Fn
	}
	inPlaneStride := inH * inW
	outPlaneStride := outH * outW
	kerPlaneStride := kH * kW
	totalPlanes := B * C

	yStrips := 1
	if totalPlanes < 32 && outH >= 28 {
		yStrips = 4
	}
	stripH := (outH + yStrips - 1) / yStrips
	totalTasks := totalPlanes * yStrips

	runRange := func(start, end int) {
		scratchArr := dwInt32ScratchPool.Get().(*[8192]int32)
		defer dwInt32ScratchPool.Put(scratchArr)
		scratch := scratchArr[:]
		for taskIdx := start; taskIdx < end; taskIdx++ {
			planeIdx := taskIdx / yStrips
			sy := taskIdx % yStrips
			yStart := sy * stripH
			if yStart >= outH {
				continue
			}
			yEnd := min(yStart+stripH, outH)
			c := planeIdx % C
			inPlane := inFlat[planeIdx*inPlaneStride : (planeIdx+1)*inPlaneStride]
			kerPlane := kerFlat[c*kerPlaneStride : (c+1)*kerPlaneStride]
			outPlane := outFlat[planeIdx*outPlaneStride : (planeIdx+1)*outPlaneStride]
			planeFn(inPlane, kerPlane, outPlane, scratch, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW)
		}
	}

	totalMACs := totalPlanes * outH * outW * kH * kW
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalTasks > 1 && totalMACs >= 32768 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runRange)
		return
	}
	runRange(0, totalTasks)
}

func dwPlaneInt32Scalar(
	inPlane, kerPlane, outPlane, _ []int32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart, kyEnd := validKernelRange(inY0, kH, dilH, inH)
		outRow := outPlane[outY*outW : (outY+1)*outW]
		if kyStart >= kyEnd {
			clear(outRow)
			continue
		}
		for outX := range outW {
			inX0 := outX*strideW - padLeft
			kxStart, kxEnd := validKernelRange(inX0, kW, dilW, inW)
			var acc int32
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := kxStart; kx < kxEnd; kx++ {
					acc += inPlane[inRowBase+inX0+kx*dilW] * kerPlane[kerRowBase+kx]
				}
			}
			outRow[outX] = acc
		}
	}
}

func execConv1x1NCHWInt32(
	backend *gobackend.Backend,
	gemmFn func(a, b, c []int32, M, N, K, ldc int),
	inFlat, kerFlat, outFlat []int32,
	B, groups, outCPerGroup, inCPerGroup, outHW int,
	inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride int,
) {
	totalBG := B * groups
	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	// Partition OC rows into tiles when totalBG alone doesn't saturate workers.
	ocTile := outCPerGroup
	if effPar > 1 && totalBG < 2*effPar && outCPerGroup >= 32 {
		ocTile = max(16, (outCPerGroup+effPar-1)/effPar)
		ocTile = (ocTile + 3) &^ 3
	}
	numOCTiles := (outCPerGroup + ocTile - 1) / ocTile
	totalTasks := totalBG * numOCTiles

	runTask := func(taskIdx int) {
		bg := taskIdx / numOCTiles
		ot := taskIdx % numOCTiles
		b := bg / groups
		g := bg % groups
		ocStart := ot * ocTile
		ocEnd := min(ocStart+ocTile, outCPerGroup)
		ocLen := ocEnd - ocStart

		inBase := b*inBatchStride + g*inGroupStride
		outBase := b*outBatchStride + g*outGroupStride + ocStart*outHW
		kerBase := g*kerGroupStride + ocStart*inCPerGroup

		gemmFn(
			kerFlat[kerBase:kerBase+ocLen*inCPerGroup],
			inFlat[inBase:inBase+inGroupStride],
			outFlat[outBase:outBase+ocLen*outHW],
			ocLen, outHW, inCPerGroup, outHW,
		)
	}

	totalMACs := totalBG * outCPerGroup * inCPerGroup * outHW
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalTasks > 1 && totalMACs >= 32768 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			for t := start; t < end; t++ {
				runTask(t)
			}
		})
		return
	}
	for t := range totalTasks {
		runTask(t)
	}
}

func execConvIm2ColNCHWInt32(
	backend *gobackend.Backend,
	gemmFn func(a, b, c []int32, M, N, K, ldc int),
	inFlat, kerFlat, outFlat []int32,
	B, groups, inCPerGroup, outCPerGroup int,
	inH, inW, outH, outW, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW int,
	inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride int,
) error {
	K := inCPerGroup * kH * kW
	outHW := outH * outW
	totalBG := B * groups

	// Target L2-resident im2col tile <= 64K int32s (256 KiB).
	const targetColElems = 65536
	yTile := outH
	if K*outHW > targetColElems && outH > 1 {
		yTile = max(1, targetColElems/max(1, K*outW))
		yTile = min(yTile, outH)
	}
	numYTiles := (outH + yTile - 1) / yTile
	totalTasks := totalBG * numYTiles
	maxColElems := K * yTile * outW

	runRange := func(start, end int) {
		var colBuf *gobackend.Buffer
		var colSlice []int32
		if backend != nil {
			if buf, err := backend.GetBuffer(shapes.Make(dtypes.Int32, maxColElems)); err == nil {
				colBuf = buf
				colSlice = buf.Flat.([]int32)
				defer backend.PutBuffer(colBuf)
			}
		}
		if colSlice == nil {
			colSlice = make([]int32, maxColElems)
		}

		for task := start; task < end; task++ {
			bg := task / numYTiles
			yt := task % numYTiles
			b := bg / groups
			g := bg % groups
			yStart := yt * yTile
			yEnd := min(yStart+yTile, outH)
			tileHW := (yEnd - yStart) * outW

			inGroup := inFlat[b*inBatchStride+g*inGroupStride : b*inBatchStride+(g+1)*inGroupStride]
			kerGroup := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
			outGroup := outFlat[b*outBatchStride+g*outGroupStride : b*outBatchStride+(g+1)*outGroupStride]

			im2colNCHWInt32Tile(
				inGroup, colSlice[:K*tileHW],
				inCPerGroup, inH, inW, outW, yStart, yEnd, kH, kW,
				strideH, strideW, padTop, padLeft, dilH, dilW,
			)
			gemmFn(kerGroup, colSlice[:K*tileHW], outGroup[yStart*outW:], outCPerGroup, tileHW, K, outHW)
		}
	}

	totalMACs := totalBG * outCPerGroup * K * outHW
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalTasks > 1 && totalMACs >= 32768 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runRange)
		return nil
	}
	runRange(0, totalTasks)
	return nil
}

func im2colNCHWInt32Tile(
	inGroup, col []int32,
	inC, inH, inW, outW, yStart, yEnd, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	inHW := inH * inW
	tileH := yEnd - yStart
	tileHW := tileH * outW
	kRow := 0
	for ic := range inC {
		inPlane := inGroup[ic*inHW : (ic+1)*inHW]
		for ky := range kH {
			for kx := range kW {
				dstRow := col[kRow*tileHW : (kRow+1)*tileHW]
				kRow++
				shiftX := kx*dilW - padLeft
				if strideW == 1 {
					xStart := max(0, -shiftX)
					xEnd := min(outW, inW-shiftX)
					if xStart >= xEnd {
						clear(dstRow)
						continue
					}
					for outY := yStart; outY < yEnd; outY++ {
						inY := outY*strideH + ky*dilH - padTop
						dstY := dstRow[(outY-yStart)*outW : (outY-yStart+1)*outW]
						if uint(inY) >= uint(inH) {
							clear(dstY)
							continue
						}
						if xStart > 0 {
							clear(dstY[:xStart])
						}
						inOff := inY*inW + shiftX + xStart
						copy(dstY[xStart:xEnd], inPlane[inOff:inOff+(xEnd-xStart)])
						if xEnd < outW {
							clear(dstY[xEnd:])
						}
					}
					continue
				}
				xStart := 0
				if shiftX < 0 {
					xStart = (-shiftX + strideW - 1) / strideW
				}
				xEnd := 0
				if maxInX := inW - 1 - shiftX; maxInX >= 0 {
					xEnd = min(outW, maxInX/strideW+1)
				}
				if xStart >= xEnd {
					clear(dstRow)
					continue
				}
				for outY := yStart; outY < yEnd; outY++ {
					inY := outY*strideH + ky*dilH - padTop
					dstY := dstRow[(outY-yStart)*outW : (outY-yStart+1)*outW]
					if uint(inY) >= uint(inH) {
						clear(dstY)
						continue
					}
					if xStart > 0 {
						clear(dstY[:xStart])
					}
					inRowBase := inY*inW + shiftX
					for outX := xStart; outX < xEnd; outX++ {
						dstY[outX] = inPlane[inRowBase+outX*strideW]
					}
					if xEnd < outW {
						clear(dstY[xEnd:])
					}
				}
			}
		}
	}
}

// gemmInt32Scalar computes C[M, N] = A[M, K] @ B[K, N] where C has row stride ldc >= N.
func gemmInt32Scalar(a, b, c []int32, M, N, K, ldc int) {
	for m := range M {
		cRow := c[m*ldc : m*ldc+N]
		clear(cRow)
		aRow := a[m*K : (m+1)*K]
		for k := range K {
			av := aRow[k]
			if av == 0 {
				continue
			}
			bRow := b[k*N : (k+1)*N]
			for n := range N {
				cRow[n] += av * bRow[n]
			}
		}
	}
}
