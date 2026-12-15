// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

// SIMD hooks overridden by convgeneral_nchw_simd_*.go when built with Go SIMD.
var (
	im2colStride2RowFn func(src, dst []float32, count int)
	im2colStride4RowFn func(src, dst []float32, count int)
)

func init() {
	gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityTyped, execConvNCHW)
}

// execConvNCHW executes 1D and 2D ChannelsFirst (NCW / NCHW) Float32 convolutions
// (both standard channelGroupCount == 1 and grouped 1 < channelGroupCount < C)
// using im2col + the backend's registered SIMD/assembly matmul kernels
// (AVX-512, AVX2, ARM64 NEON/SME), with a zero-copy direct GEMM fast path
// for unit-stride unpadded 1x1 pointwise convolutions.
//
// Depthwise 2D convolutions (channelGroupCount == inC == outC) are declined
// so execConv2DDepthwise handles them directly without im2col.
func execConvNCHW(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	input, kernel := inputs[0], inputs[1]
	if input.RawShape.DType != dtypes.Float32 || kernel.RawShape.DType != dtypes.Float32 {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok || params.batchGroupCount != 1 || params.hasInputDilations {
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

	// Let execConv2DDepthwise handle 2D depthwise convolutions directly without im2col.
	if spatialRank == 2 && groups == inC && groups == outC && inCPerGroup == 1 && inC > 1 {
		return nil, gobackend.ErrFallback
	}

	var inH, inW, outH, outW, kH, kW int
	var strideH, strideW, padTop, padBottom, padLeft, padRight, dilH, dilW int
	strideH, strideW = 1, 1
	dilH, dilW = 1, 1
	if spatialRank == 1 {
		inH, inW = 1, input.RawShape.Dimensions[2]
		outH, outW = 1, node.Shape.Dimensions[2]
		kH, kW = 1, kernel.RawShape.Dimensions[2]
		if len(params.strides) == 1 && params.strides[0] > 0 {
			strideW = params.strides[0]
		}
		if len(params.paddings) == 1 {
			padLeft = params.paddings[0][0]
			padRight = params.paddings[0][1]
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
			padTop = params.paddings[0][0]
			padBottom = params.paddings[0][1]
			padLeft = params.paddings[1][0]
			padRight = params.paddings[1][1]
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

	inFlat := input.Flat.([]float32)
	kerFlat := kernel.Flat.([]float32)
	outFlat := output.Flat.([]float32)

	inHW := inH * inW
	outHW := outH * outW
	K := inCPerGroup * kH * kW
	inBatchStride := inC * inHW
	outBatchStride := outC * outHW
	inGroupStride := inCPerGroup * inHW
	outGroupStride := outCPerGroup * outHW
	kerGroupStride := outCPerGroup * K

	is1x1Direct := kH == 1 && kW == 1 && strideH == 1 && strideW == 1 &&
		padTop == 0 && padBottom == 0 && padLeft == 0 && padRight == 0 &&
		outH == inH && outW == inW

	if is1x1Direct {
		// 1x1 spatial pointwise conv (outHW == 1, groups == 1, e.g. Squeeze-and-Excite or
		// GlobalAveragePool classifier head):
		//   input [B, inC] @ kernel^T [outC, inC]^T -> output [B, outC]
		// Executes as a single zero-copy transposed GEMM instead of B sequential GEMVs.
		if outHW == 1 && groups == 1 {
			if err := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutTransposed,
				inFlat, kerFlat,
				1, B, outC, inC,
				outFlat, matmul.Epilogue[float32]{},
			); err != nil {
				backend.PutBuffer(output)
				return nil, err
			}
			return output, nil
		}

		// Small per-(batch, group) 1x1 pointwise convs (e.g. MobileNet 7x7, 14x14, 28x28, 56x56):
		// parallelize directly across B*groups with SingleThreaded matmul so each worker runs the
		// zero-packing Small SIMD/asm kernel on its own image without Multi-RHS packing/buffer overhead.
		totalBG := B * groups
		perItemFlops := outCPerGroup * outHW * K
		if totalBG > 1 && perItemFlops < matmul.SmallMatMulSizeThreshold &&
			backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			itemsPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+max(1, perItemFlops)-1)/max(1, perItemFlops))
			if totalBG > itemsPerWorker {
				var errMu sync.Mutex
				var firstErr error
				serialNodeData := &dot.NodeData{SingleThreaded: true}
				backend.Scheduler.ParallelizeChunks(totalBG, itemsPerWorker, func(bgStart, bgEnd int) {
					for bg := bgStart; bg < bgEnd; bg++ {
						b := bg / groups
						g := bg % groups
						kerSlice := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
						inBase := b*inBatchStride + g*inGroupStride
						outBase := b*outBatchStride + g*outGroupStride
						inSlice := inFlat[inBase : inBase+inGroupStride]
						outSlice := outFlat[outBase : outBase+outGroupStride]
						if callErr := matmul.ExecuteWithEpilogue(
							backend, dot.LayoutNonTransposed,
							kerSlice, inSlice,
							1, outCPerGroup, outHW, K,
							outSlice, matmul.Epilogue[float32]{},
							serialNodeData,
						); callErr != nil {
							errMu.Lock()
							if firstErr == nil {
								firstErr = callErr
							}
							errMu.Unlock()
							return
						}
					}
				})
				if firstErr != nil {
					backend.PutBuffer(output)
					return nil, firstErr
				}
				return output, nil
			}
		}

		// Large multi-batch 1x1 pointwise conv: group all B batch images into one Multi-RHS matmul per
		// channel group so packed kernel weights [outCPerGroup, inCPerGroup] are shared across the batch.
		if B > 1 {
			var targetsBuf [32]matmul.MultiRHSTarget[float32, float32]
			var targets []matmul.MultiRHSTarget[float32, float32]
			if B <= len(targetsBuf) {
				targets = targetsBuf[:B]
			} else {
				targets = make([]matmul.MultiRHSTarget[float32, float32], B)
			}
			for g := range groups {
				kerSlice := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
				for b := range B {
					inBase := b*inBatchStride + g*inGroupStride
					outBase := b*outBatchStride + g*outGroupStride
					targets[b] = matmul.MultiRHSTarget[float32, float32]{
						RHS:          inFlat[inBase : inBase+inGroupStride],
						RHSCrossSize: outHW,
						Output:       outFlat[outBase : outBase+outGroupStride],
					}
				}
				if err := matmul.ExecuteMultiRHSWithEpilogue(
					backend, dot.LayoutNonTransposed,
					kerSlice, 1, outCPerGroup, K,
					targets,
				); err != nil {
					backend.PutBuffer(output)
					return nil, err
				}
			}
			return output, nil
		}

		// Single-batch (or small totalBG) direct zero-copy GEMM per (batch, group):
		//   kernelGroup [outCPerGroup, inCPerGroup] @ inputGroup [inCPerGroup, outHW] -> outputGroup [outCPerGroup, outHW]
		for b := range B {
			inBatchBase := b * inBatchStride
			outBatchBase := b * outBatchStride
			for g := range groups {
				kerSlice := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
				inSlice := inFlat[inBatchBase+g*inGroupStride : inBatchBase+(g+1)*inGroupStride]
				outSlice := outFlat[outBatchBase+g*outGroupStride : outBatchBase+(g+1)*outGroupStride]
				if err := matmul.ExecuteWithEpilogue(
					backend, dot.LayoutNonTransposed,
					kerSlice, inSlice,
					1, outCPerGroup, outHW, K,
					outSlice, matmul.Epilogue[float32]{},
				); err != nil {
					backend.PutBuffer(output)
					return nil, err
				}
			}
		}
		return output, nil
	}

	// Small-K batched general NCHW conv (e.g. 3x3 stride-2 stem with K=27, or 4x4 stride-4 stem with K=48):
	// parallelize across (batch, group) in a single scheduler wave and tile output rows into L2-resident
	// im2col + unpacked small GEMM strips, avoiding 2*B sequential barriers and full-image RHS re-packing.
	totalBG := B * groups
	if totalBG >= 2 && K <= 64 && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		// Choose tileH so colTile fits comfortably in L2 (~256 KiB = 65536 float32s) and tile GEMM
		// stays below SmallMatMulSizeThreshold (avoiding RHS/LHS packing overhead for tiny K).
		const targetColTileElems = 65536
		maxTileHByCol := max(1, targetColTileElems/max(1, K*outW))
		maxTileHByFlops := max(1, (matmul.SmallMatMulSizeThreshold-1)/max(1, outCPerGroup*outW*K))
		tileH := min(outH, min(maxTileHByCol, maxTileHByFlops))
		useDirectOut := tileH == outH

		serialNodeData := &dot.NodeData{SingleThreaded: true}
		var errMu sync.Mutex
		var firstErr error
		backend.Scheduler.ParallelizeChunks(totalBG, 1, func(bgStart, bgEnd int) {
			colTileBuf, colTileFlat, bufErr := GetScratchFloat32(backend, K*tileH*outW)
			if bufErr != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = bufErr
				}
				errMu.Unlock()
				return
			}
			defer backend.PutBuffer(colTileBuf)

			var outTileBuf *gobackend.Buffer
			var outTileFlat []float32
			if !useDirectOut {
				outTileBuf, outTileFlat, bufErr = GetScratchFloat32(backend, outCPerGroup*tileH*outW)
				if bufErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = bufErr
					}
					errMu.Unlock()
					return
				}
				defer backend.PutBuffer(outTileBuf)
			}

			for bg := bgStart; bg < bgEnd; bg++ {
				b := bg / groups
				g := bg % groups
				inBase := b*inBatchStride + g*inGroupStride
				outBase := b*outBatchStride + g*outGroupStride
				inSlice := inFlat[inBase : inBase+inGroupStride]
				kerSlice := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
				outSlice := outFlat[outBase : outBase+outGroupStride]

				if useDirectOut {
					im2colNCHWFloat32Rows(
						backend, inSlice, colTileFlat,
						inCPerGroup, inH, inW, outH, outW, kH, kW,
						strideH, strideW, padTop, padLeft, dilH, dilW,
						0, outH, false,
					)
					if callErr := matmul.ExecuteWithEpilogue(
						backend, dot.LayoutNonTransposed,
						kerSlice, colTileFlat,
						1, outCPerGroup, outHW, K,
						outSlice, matmul.Epilogue[float32]{},
						serialNodeData,
					); callErr != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = callErr
						}
						errMu.Unlock()
						return
					}
					continue
				}

				for y0 := 0; y0 < outH; y0 += tileH {
					y1 := min(outH, y0+tileH)
					curTileHW := (y1 - y0) * outW
					curCol := colTileFlat[:K*curTileHW]
					curOut := outTileFlat[:outCPerGroup*curTileHW]
					im2colNCHWFloat32Rows(
						backend, inSlice, curCol,
						inCPerGroup, inH, inW, outH, outW, kH, kW,
						strideH, strideW, padTop, padLeft, dilH, dilW,
						y0, y1, false,
					)
					if callErr := matmul.ExecuteWithEpilogue(
						backend, dot.LayoutNonTransposed,
						kerSlice, curCol,
						1, outCPerGroup, curTileHW, K,
						curOut, matmul.Epilogue[float32]{},
						serialNodeData,
					); callErr != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = callErr
						}
						errMu.Unlock()
						return
					}
					yOff := y0 * outW
					for c := range outCPerGroup {
						copy(outSlice[c*outHW+yOff:c*outHW+yOff+curTileHW], curOut[c*curTileHW:(c+1)*curTileHW])
					}
				}
			}
		})
		if firstErr != nil {
			backend.PutBuffer(output)
			return nil, firstErr
		}
		return output, nil
	}

	// General NCHW im2col + GEMM:
	//   colBuf [K, outHW] where K = inCPerGroup * kH * kW
	//   kernelGroup [outCPerGroup, K] @ colBuf [K, outHW] -> outputGroup [outCPerGroup, outHW]
	colBuf, colFlat, err := GetScratchFloat32(backend, K*outHW)
	if err != nil {
		backend.PutBuffer(output)
		return nil, err
	}
	defer backend.PutBuffer(colBuf)

	for b := range B {
		inBatchBase := b * inBatchStride
		outBatchBase := b * outBatchStride
		for g := range groups {
			inSlice := inFlat[inBatchBase+g*inGroupStride : inBatchBase+(g+1)*inGroupStride]
			im2colNCHWFloat32Rows(
				backend, inSlice, colFlat,
				inCPerGroup, inH, inW, outH, outW, kH, kW,
				strideH, strideW, padTop, padLeft, dilH, dilW,
				0, outH, true,
			)
			kerSlice := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
			outSlice := outFlat[outBatchBase+g*outGroupStride : outBatchBase+(g+1)*outGroupStride]
			if err := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				kerSlice, colFlat,
				1, outCPerGroup, outHW, K,
				outSlice, matmul.Epilogue[float32]{},
			); err != nil {
				backend.PutBuffer(output)
				return nil, err
			}
		}
	}
	return output, nil
}

// im2colNCHWFloat32Rows unpacks output rows [yStart, yEnd) of an NCHW single-batch/group tensor
// [inC, inH, inW] into row-major colFlat [inC*kH*kW, (yEnd-yStart)*outW].
func im2colNCHWFloat32Rows(
	backend *gobackend.Backend,
	inSlice, colFlat []float32,
	inC, inH, inW, outH, outW, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW int,
	yStart, yEnd int,
	parallel bool,
) {
	_ = outH
	inHW := inH * inW
	tileH := yEnd - yStart
	tileHW := tileH * outW
	kHW := kH * kW
	K := inC * kHW
	stride2Fn := im2colStride2RowFn
	stride4Fn := im2colStride4RowFn

	fillRow := func(kStart, kEnd int) {
		for kIdx := kStart; kIdx < kEnd; kIdx++ {
			c := kIdx / kHW
			rem := kIdx % kHW
			ky := rem / kW
			kx := rem % kW
			inPlane := inSlice[c*inHW : (c+1)*inHW]
			dstRow := colFlat[kIdx*tileHW : (kIdx+1)*tileHW]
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
					rowOff := (outY - yStart) * outW
					dstY := dstRow[rowOff : rowOff+outW]
					if uint(inY) >= uint(inH) {
						clear(dstY)
						continue
					}
					if xStart > 0 {
						clear(dstY[:xStart])
					}
					inOff := inY*inW + xStart + shiftX
					copy(dstY[xStart:xEnd], inPlane[inOff:inOff+(xEnd-xStart)])
					if xEnd < outW {
						clear(dstY[xEnd:])
					}
				}
			} else {
				// Strided W: compute valid output X span [xStart, xEnd).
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
				validCount := xEnd - xStart
				for outY := yStart; outY < yEnd; outY++ {
					inY := outY*strideH + ky*dilH - padTop
					rowOff := (outY - yStart) * outW
					dstY := dstRow[rowOff : rowOff+outW]
					if uint(inY) >= uint(inH) {
						clear(dstY)
						continue
					}
					if xStart > 0 {
						clear(dstY[:xStart])
					}
					inRowStart := inY*inW + shiftX + xStart*strideW
					if strideW == 2 && stride2Fn != nil {
						stride2Fn(inPlane[inRowStart:inY*inW+inW], dstY[xStart:xEnd], validCount)
					} else if strideW == 4 && stride4Fn != nil {
						stride4Fn(inPlane[inRowStart:inY*inW+inW], dstY[xStart:xEnd], validCount)
					} else {
						inRowBase := inY*inW + shiftX
						for outX := xStart; outX < xEnd; outX++ {
							dstY[outX] = inPlane[inRowBase+outX*strideW]
						}
					}
					if xEnd < outW {
						clear(dstY[xEnd:])
					}
				}
			}
		}
	}

	const (
		minParallelElems = 65536
		minChunkElems    = 16384
	)
	if parallel && K > 1 && K*tileHW >= minParallelElems &&
		backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		minK := max(1, minChunkElems/max(1, tileHW))
		backend.Scheduler.ParallelizeChunks(K, minK, fillRow)
	} else {
		fillRow(0, K)
	}
}
