// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

// SIMD hooks overridden by reducewindow_nchw_simd_*.go when built with Go SIMD.
var (
	reduceWindowNCHWRowStride1Fn func(
		reductionType compute.ReduceOpType,
		inFlat, outRow []float32,
		inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
	)
	reduceWindowNCHWRowStride2Fn func(
		reductionType compute.ReduceOpType,
		inFlat, outRow []float32,
		inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
	)
)

// execReduceWindowChannelsFirstFloat32 executes 1D (NCW) and 2D (NCHW) Float32 pooling
// (ReduceOpMax, ReduceOpMin, ReduceOpSum) with unit batch/channel windows/strides,
// zero batch/channel padding, and no dilations.
func execReduceWindowChannelsFirstFloat32(
	backend *gobackend.Backend,
	operand, output *gobackend.Buffer,
	reductionType compute.ReduceOpType,
	effWindowDimensions, effStrides []int,
	effPaddings [][2]int,
) {
	inDims := operand.RawShape.Dimensions
	outDims := output.RawShape.Dimensions
	rank := len(inDims)

	batchSize := inDims[0]
	channels := inDims[1]
	var inH, inW, outH, outW, winH, winW, strideH, strideW, padTop, padLeft int
	if rank == 3 {
		inH, inW = 1, inDims[2]
		outH, outW = 1, outDims[2]
		winH, winW = 1, effWindowDimensions[2]
		strideH, strideW = 1, effStrides[2]
		padTop, padLeft = 0, effPaddings[2][0]
	} else {
		inH, inW = inDims[2], inDims[3]
		outH, outW = outDims[2], outDims[3]
		winH, winW = effWindowDimensions[2], effWindowDimensions[3]
		strideH, strideW = effStrides[2], effStrides[3]
		padTop, padLeft = effPaddings[2][0], effPaddings[3][0]
	}

	inFlat := operand.Flat.([]float32)
	outFlat := output.Flat.([]float32)
	totalPlanes := batchSize * channels
	if totalPlanes == 0 || outH == 0 || outW == 0 {
		return
	}

	inPlaneStride := inH * inW
	outPlaneStride := outH * outW
	xIntStart, xIntEnd := reduceWindowInteriorOutRange(outW, inW, winW, strideW, padLeft)

	var initVal float32
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		initVal = dtypes.Float32.LowestValue().(float32)
	case compute.ReduceOpMin:
		initVal = dtypes.Float32.HighestValue().(float32)
	default:
		initVal = 0
	}

	rowStride1Fn := reduceWindowNCHWRowStride1Fn
	rowStride2Fn := reduceWindowNCHWRowStride2Fn

	processRow := func(inPlaneBase int, outRow []float32, outY int) {
		inY0 := outY*strideH - padTop
		wyStart := max(0, -inY0)
		wyEnd := min(winH, inH-inY0)
		if wyStart >= wyEnd {
			for x := range outRow {
				outRow[x] = initVal
			}
			return
		}

		// Left border pixels.
		for outX := 0; outX < xIntStart; outX++ {
			outRow[outX] = reduceWindowNCHWPixelScalar(
				reductionType, initVal, inFlat, inPlaneBase, inW,
				inY0, wyStart, wyEnd, outX*strideW-padLeft, winW,
			)
		}

		// Interior pixels (all winW taps strictly in-bounds).
		if xIntStart < xIntEnd {
			if strideW == 1 && rowStride1Fn != nil {
				rowStride1Fn(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd)
			} else if strideW == 2 && rowStride2Fn != nil {
				rowStride2Fn(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd)
			} else {
				reduceWindowNCHWRowInteriorScalar(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, strideW, padLeft, xIntStart, xIntEnd)
			}
		}

		// Right border pixels.
		for outX := xIntEnd; outX < outW; outX++ {
			outRow[outX] = reduceWindowNCHWPixelScalar(
				reductionType, initVal, inFlat, inPlaneBase, inW,
				inY0, wyStart, wyEnd, outX*strideW-padLeft, winW,
			)
		}
	}

	const minParallelWork = 16384
	totalWork := totalPlanes * outH * outW * winH * winW
	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	if totalPlanes >= effPar && totalWork >= minParallelWork && effPar > 1 {
		planeWork := max(1, outH*outW*winH*winW)
		minPlanes := max(1, (minParallelWork/4)/planeWork)
		backend.Scheduler.ParallelizeChunks(totalPlanes, minPlanes, func(pStart, pEnd int) {
			for bc := pStart; bc < pEnd; bc++ {
				inBase := bc * inPlaneStride
				outBase := bc * outPlaneStride
				for outY := range outH {
					processRow(inBase, outFlat[outBase+outY*outW:outBase+(outY+1)*outW], outY)
				}
			}
		})
		return
	}

	totalRows := totalPlanes * outH
	if totalRows > 1 && totalWork >= minParallelWork && effPar > 1 {
		rowWork := max(1, outW*winH*winW)
		minRows := max(1, (minParallelWork/4)/rowWork)
		backend.Scheduler.ParallelizeChunks(totalRows, minRows, func(rStart, rEnd int) {
			for r := rStart; r < rEnd; r++ {
				bc := r / outH
				outY := r % outH
				inBase := bc * inPlaneStride
				outOff := bc*outPlaneStride + outY*outW
				processRow(inBase, outFlat[outOff:outOff+outW], outY)
			}
		})
		return
	}

	for bc := range totalPlanes {
		inBase := bc * inPlaneStride
		outBase := bc * outPlaneStride
		for outY := range outH {
			processRow(inBase, outFlat[outBase+outY*outW:outBase+(outY+1)*outW], outY)
		}
	}
}

func reduceWindowNCHWPixelScalar(
	reductionType compute.ReduceOpType,
	initVal float32,
	inFlat []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, inX0, winW int,
) float32 {
	wxStart := max(0, -inX0)
	wxEnd := min(winW, inW-inX0)
	if wxStart >= wxEnd {
		return initVal
	}
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		acc := inFlat[inPlaneBase+(inY0+wyStart)*inW+inX0+wxStart]
		for wy := wyStart; wy < wyEnd; wy++ {
			rowBase := inPlaneBase + (inY0+wy)*inW + inX0
			for wx := wxStart; wx < wxEnd; wx++ {
				v := inFlat[rowBase+wx]
				if v > acc || v != v {
					acc = v
				}
			}
		}
		return acc
	case compute.ReduceOpMin:
		acc := inFlat[inPlaneBase+(inY0+wyStart)*inW+inX0+wxStart]
		for wy := wyStart; wy < wyEnd; wy++ {
			rowBase := inPlaneBase + (inY0+wy)*inW + inX0
			for wx := wxStart; wx < wxEnd; wx++ {
				v := inFlat[rowBase+wx]
				if v < acc || v != v {
					acc = v
				}
			}
		}
		return acc
	default: // ReduceOpSum
		var acc float32
		for wy := wyStart; wy < wyEnd; wy++ {
			rowBase := inPlaneBase + (inY0+wy)*inW + inX0
			for wx := wxStart; wx < wxEnd; wx++ {
				acc += inFlat[rowBase+wx]
			}
		}
		return acc
	}
}

func reduceWindowNCHWRowInteriorScalar(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, strideW, padLeft, xIntStart, xIntEnd int,
) {
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		for outX := xIntStart; outX < xIntEnd; outX++ {
			inX0 := outX*strideW - padLeft
			acc := inFlat[inPlaneBase+(inY0+wyStart)*inW+inX0]
			for wy := wyStart; wy < wyEnd; wy++ {
				rowBase := inPlaneBase + (inY0+wy)*inW + inX0
				for wx := range winW {
					v := inFlat[rowBase+wx]
					if v > acc || v != v {
						acc = v
					}
				}
			}
			outRow[outX] = acc
		}
	case compute.ReduceOpMin:
		for outX := xIntStart; outX < xIntEnd; outX++ {
			inX0 := outX*strideW - padLeft
			acc := inFlat[inPlaneBase+(inY0+wyStart)*inW+inX0]
			for wy := wyStart; wy < wyEnd; wy++ {
				rowBase := inPlaneBase + (inY0+wy)*inW + inX0
				for wx := range winW {
					v := inFlat[rowBase+wx]
					if v < acc || v != v {
						acc = v
					}
				}
			}
			outRow[outX] = acc
		}
	default: // ReduceOpSum
		for outX := xIntStart; outX < xIntEnd; outX++ {
			inX0 := outX*strideW - padLeft
			var acc float32
			for wy := wyStart; wy < wyEnd; wy++ {
				rowBase := inPlaneBase + (inY0+wy)*inW + inX0
				for wx := range winW {
					acc += inFlat[rowBase+wx]
				}
			}
			outRow[outX] = acc
		}
	}
}

func reduceWindowInteriorOutRange(outDim, inDim, win, stride, pad int) (outStart, outEnd int) {
	if pad > 0 {
		outStart = min(outDim, (pad+stride-1)/stride)
	}
	limit := inDim - win + pad
	if limit < 0 {
		return outStart, outStart
	}
	outEnd = min(outDim, limit/stride+1)
	if outEnd < outStart {
		outEnd = outStart
	}
	return outStart, outEnd
}
