// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"

	"github.com/gomlx/compute"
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
	if !isFloatOrHalfDType(input.RawShape.DType) || kernel.RawShape.DType != input.RawShape.DType {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok || params.batchGroupCount != 1 {
		return nil, gobackend.ErrFallback
	}
	if params.hasConcatInputs() {
		return execConvNCHWConcat1x1(backend, node, params, inputs)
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
	var strideH, strideW, padTop, padBottom, padLeft, padRight, dilH, dilW, inDilH, inDilW int
	strideH, strideW = 1, 1
	dilH, dilW = 1, 1
	inDilH, inDilW = 1, 1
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
		if len(params.inputDilations) == 1 && params.inputDilations[0] > 0 {
			inDilW = params.inputDilations[0]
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
		if len(params.inputDilations) == 2 {
			if params.inputDilations[0] > 0 {
				inDilH = params.inputDilations[0]
			}
			if params.inputDilations[1] > 0 {
				inDilW = params.inputDilations[1]
			}
		}
	}
	if padTop < 0 || padBottom < 0 || padLeft < 0 || padRight < 0 || kH <= 0 || kW <= 0 {
		return nil, gobackend.ErrFallback
	}
	if params.hasInputDilations && (strideH != 1 || strideW != 1 || dilH != 1 || dilW != 1) {
		return nil, gobackend.ErrFallback
	}
	if isHalfDType(input.RawShape.DType) {
		return execConvHalfViaFloat32(backend, node, inputs, execConvNCHW)
	}

	outShape := node.Shape
	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return output, nil
	}

	postOp, err := resolveConvPostOpFloat32(backend, params, inputs)
	if err != nil {
		backend.PutBuffer(output)
		return nil, err
	}
	defer postOp.release(backend)

	inFlat := input.Flat.([]float32)
	kerFlat := kernel.Flat.([]float32)
	outFlat := output.Flat.([]float32)

	if params.hasInputDilations {
		if err := execConvNCHWInputDilated(
			backend, inFlat, kerFlat, outFlat,
			B, inC, inH, inW, outC, outH, outW, kH, kW,
			padTop, padLeft, inDilH, inDilW, groups, &postOp,
		); err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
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
				outFlat, postOp.matmulEpilogueForSpatial1x1(outC),
			); err != nil {
				backend.PutBuffer(output)
				return nil, err
			}
			return output, nil
		}

		// Direct unpacked-RHS tiled 1x1 pointwise fast path (eliminates PackRHS and
		// ApplyPackedOutput across AVX-512, AVX2, and ARM64 NEON).
		if canUseDirectConv1x1(outHW) {
			if err := execConvNCHWPointwise1x1Direct(
				backend, inFlat, kerFlat, outFlat,
				B, outCPerGroup, inCPerGroup, outHW, groups,
				inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride,
				&postOp,
			); err != nil {
				backend.PutBuffer(output)
				return nil, err
			}
			return output, nil
		}

		// Batch/group-parallel 1x1 pointwise convs with SingleThreaded matmul:
		//   1. Small per-(batch, group) convs (perItemFlops < SmallMatMulSizeThreshold): each worker runs
		//      the zero-packing Small SIMD/asm kernel directly on its own image.
		//   2. Well-balanced full-batch convs (totalBG divisible by effPar or >= 2*effPar) whose kernel
		//      fits in L2 (<= 1 MiB): each worker owns whole image(s) with a single L2-resident packedRHS
		//      buffer and zero sharedRHSPanels / atomic overhead.
		totalBG := B * groups
		perItemFlops := outCPerGroup * outHW * K
		effPar1x1 := 1
		if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			effPar1x1 = backend.Scheduler.EffectiveParallelism()
		}
		balancedBatch := totalBG >= effPar1x1 && (totalBG%effPar1x1 == 0 || totalBG >= 2*effPar1x1)
		if totalBG > 1 && effPar1x1 > 1 &&
			(perItemFlops < matmul.SmallMatMulSizeThreshold || (balancedBatch && outCPerGroup*K <= 262144)) {
			itemsPerWorker := 1
			if perItemFlops < matmul.SmallMatMulSizeThreshold {
				itemsPerWorker = max(1, (matmul.MinMatMulFlopsPerWorker+max(1, perItemFlops)-1)/max(1, perItemFlops))
			}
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
							outSlice, postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride),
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
						Epilogue:     postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride),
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
				outBase := outBatchBase + g*outGroupStride
				outSlice := outFlat[outBase : outBase+outGroupStride]
				if err := matmul.ExecuteWithEpilogue(
					backend, dot.LayoutNonTransposed,
					kerSlice, inSlice,
					1, outCPerGroup, outHW, K,
					outSlice, postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride),
				); err != nil {
					backend.PutBuffer(output)
					return nil, err
				}
			}
		}
		return output, nil
	}

	if canUseWinograd3x3NCHW(spatialRank, kH, kW, strideH, strideW, dilH, dilW, groups, inC, outC, outH, outW) {
		if err := execConvNCHWWinograd3x3(
			backend, inFlat, kerFlat, outFlat,
			B, inC, inH, inW, outC, outH, outW, padTop, padLeft, &postOp,
		); err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		return output, nil
	}

	// Direct im2col + unpacked-RHS tiled GEMM fast path:
	// Packs kernel weights once across the batch, eliminates PackRHS and outTile copies,
	// writes directly into strided output [outC, outHW], and fuses Bias/Residual/ReLU/Clamp.
	if canUseDirectConv1x1(outHW) && outW%512 != 0 && outCPerGroup*K <= 262144 {
		if err := execConvNCHWIm2ColDirect(
			backend, inFlat, kerFlat, outFlat,
			B, inCPerGroup, inH, inW, outCPerGroup, outH, outW, kH, kW,
			strideH, strideW, padTop, padLeft, dilH, dilW, groups,
			inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride,
			&postOp,
		); err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		return output, nil
	}

	// L2-tiled parallel im2col + SingleThreaded GEMM across (batch, group, yTile):
	// When the kernel fits comfortably in L2 (<= 512 KiB), tiling output rows so colTile
	// fits in private L2 cache and parallelizing all (bg, yTile) strips in a single scheduler
	// wave eliminates 2*B sequential barriers and keeps im2col -> PackRHS -> FMA inside L2.
	totalBG := B * groups
	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}
	if effPar > 1 && outCPerGroup*K <= 131072 {
		var tileH int
		if K <= 48 {
			// Tiny-K stems (e.g. 3x3 RGB K=27, 4x4 RGB K=48): keep tiles small enough for the zero-packing Small GEMM.
			const targetSmallColTileElems = 65536
			maxTileHByCol := max(1, targetSmallColTileElems/max(1, K*outW))
			maxTileHByFlops := max(1, (matmul.SmallMatMulSizeThreshold-1)/max(1, outCPerGroup*outW*K))
			tileH = min(outH, min(maxTileHByCol, maxTileHByFlops))
		} else {
			// General L2-resident colTile (~512 KiB = 131072 float32s) for SingleThreaded GEMM.
			const targetColTileElems = 131072
			tileH = min(outH, max(1, targetColTileElems/max(1, K*outW)))
		}
		numYTiles := (outH + tileH - 1) / tileH
		// If totalBG < effPar and we have enough spatial rows, split tileH further so all cores stay busy.
		if totalBG*numYTiles < effPar && outH > 1 {
			neededYTiles := min(outH, (effPar+totalBG-1)/totalBG)
			tileH = max(1, (outH+neededYTiles-1)/neededYTiles)
			numYTiles = (outH + tileH - 1) / tileH
		}
		totalTasks := totalBG * numYTiles
		if totalTasks >= 2 {
			useDirectOut := numYTiles == 1
			serialNodeData := &dot.NodeData{SingleThreaded: true}
			var errMu sync.Mutex
			var firstErr error
			backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(taskStart, taskEnd int) {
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

				for task := taskStart; task < taskEnd; task++ {
					bg := task / numYTiles
					yTileIdx := task % numYTiles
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
							outSlice, postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride),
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

					y0 := yTileIdx * tileH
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
					if postOp.hasAny {
						for c := range outCPerGroup {
							dst := outSlice[c*outHW+yOff : c*outHW+yOff+curTileHW]
							src := curOut[c*curTileHW : (c+1)*curTileHW]
							hasBias, bVal := postOp.channelBiasAt(g*outCPerGroup + c)
							var resRow []float32
							if len(postOp.residual) > 0 {
								resOff := outBase + c*outHW + yOff
								resRow = postOp.residual[resOff : resOff+curTileHW]
							}
							matmul.ApplyRowPostOpFloat32(dst, src, resRow, hasBias, bVal,
								postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
						}
					} else {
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
			outBase := outBatchBase + g*outGroupStride
			outSlice := outFlat[outBase : outBase+outGroupStride]
			if err := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				kerSlice, colFlat,
				1, outCPerGroup, outHW, K,
				outSlice, postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride),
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
