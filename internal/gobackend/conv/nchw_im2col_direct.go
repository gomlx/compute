// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
)

// execConvNCHWIm2ColDirect executes general NCHW/NCW Float32 convolutions (e.g. strided 3x3 stems
// and downsampling layers) by tiling output rows into an L1D/L2-resident im2col strip and feeding it
// directly into the registered Conv1x1DirectKernel (unpacked RHS).
//
// Compared to L2-tiled im2col + matmul.ExecuteWithEpilogue, this:
//  1. Packs kernel weights once across the whole batch instead of per (image, yTile).
//  2. Eliminates PackRHS on the im2col buffer.
//  3. Writes directly into the strided output tensor (outStride = outHW) with zero outTile scratch/copy.
//  4. Fuses Bias + Residual + ReLU/Clamp in SIMD registers before writing output once.
func execConvNCHWIm2ColDirect(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, inCPerGroup, inH, inW, outCPerGroup, outH, outW, kH, kW int,
	strideH, strideW, padTop, padLeft, dilH, dilW, groups int,
	inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride int,
	postOp *convPostOpRuntime,
) error {
	dk := getConv1x1DirectKernel()
	mr := dk.MR
	kc := dk.KC
	M := outCPerGroup
	K := inCPerGroup * kH * kW
	outHW := outH * outW
	numStrips := (M + mr - 1) / mr
	paddedM := numStrips * mr

	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	// Pack all groups' weights ONCE before launching the tile wave.
	groupPackedStride := paddedM * K
	packedWBuf, packedWFlat, err := GetScratchFloat32(backend, groups*groupPackedStride)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(packedWBuf)

	numKPanels := (K + kc - 1) / kc
	var panelsBuf [64]packPanelTask
	var panels []packPanelTask
	if groups*numKPanels <= len(panelsBuf) {
		panels = panelsBuf[:0]
	} else {
		panels = make([]packPanelTask, 0, groups*numKPanels)
	}
	for g := range groups {
		wGroupOff := g * groupPackedStride
		kerOff := g * kerGroupStride
		for k0 := 0; k0 < K; k0 += kc {
			panels = append(panels, packPanelTask{
				srcOff:   kerOff,
				kStart:   k0,
				kLen:     min(kc, K-k0),
				panelOff: wGroupOff + k0*paddedM,
			})
		}
	}
	packPointwisePanelTasks(backend, packedWFlat, kerFlat, panels, M, K, mr, groups*M*K, effPar)

	// Pick L1D/L2-friendly output row tile height (avoiding 4 KiB set-aliasing on curTileHW).
	targetColElems := 65536
	if K <= kc {
		targetColElems = 16384
	}
	tileH := min(outH, max(1, targetColElems/max(1, K*outW)))
	totalBG := B * groups
	numYTiles := (outH + tileH - 1) / tileH
	if effPar > 1 && totalBG*numYTiles < effPar*2 && outH > 1 {
		neededYTiles := min(outH, (effPar*2+totalBG-1)/totalBG)
		tileH = max(1, (outH+neededYTiles-1)/neededYTiles)
	}
	if tileH > 1 && (tileH*outW)%512 == 0 {
		tileH--
	}
	numYTiles = (outH + tileH - 1) / tileH
	totalTasks := totalBG * numYTiles

	inlinePost := canInlineConv1x1PostOp(dk, postOp)
	var biasBasePtr, resBasePtr unsafe.Pointer
	biasLen := 0
	if inlinePost {
		if len(postOp.bias) > 0 {
			biasBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.bias))
			biasLen = len(postOp.bias)
		}
		if len(postOp.residual) > 0 {
			resBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.residual))
		}
	}

	const mcBase = 256
	mc := ((mcBase + mr - 1) / mr) * mr
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	packedWBasePtr := unsafe.Pointer(unsafe.SliceData(packedWFlat))
	var zeroPostOp Conv1x1DirectPostOp

	runTileGEMM := func(colTileFlat []float32, b, g, y0, y1 int) {
		inBase := b*inBatchStride + g*inGroupStride
		outOff := b*outBatchStride + g*outGroupStride
		wGroupOff := g * groupPackedStride
		gChanBase := g * M
		inSlice := inFlat[inBase : inBase+inGroupStride]

		curTileHW := (y1 - y0) * outW
		curCol := colTileFlat[:K*curTileHW]
		im2colNCHWFloat32Rows(
			backend, inSlice, curCol,
			inCPerGroup, inH, inW, outH, outW, kH, kW,
			strideH, strideW, padTop, padLeft, dilH, dilW,
			y0, y1, false,
		)

		colBasePtr := unsafe.Pointer(unsafe.SliceData(curCol))
		yOff := y0 * outW
		colTile := choosePointwiseColTile(curTileHW, min(K, kc))

		if K <= kc {
			for col0 := 0; col0 < curTileHW; col0 += colTile {
				curCols := min(colTile, curTileHW-col0)
				outCol0 := yOff + col0
				rhsPtr := unsafe.Add(colBasePtr, uintptr(col0)*4)
				for m0 := 0; m0 < M; m0 += mr {
					mRows := min(mr, M-m0)
					wPtr := unsafe.Add(packedWBasePtr, uintptr(wGroupOff+(m0/mr)*K*mr)*4)
					outPtr := unsafe.Add(outBasePtr, uintptr(outOff+m0*outHW+outCol0)*4)
					if inlinePost {
						dp := buildInlineConv1x1PostOp(postOp, biasBasePtr, resBasePtr, biasLen, gChanBase, m0, outOff, outCol0, outHW)
						dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, K, curTileHW, outHW, false, true, dp)
					} else {
						dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, K, curTileHW, outHW, false, false, zeroPostOp)
						if postOp.hasAny {
							applyPointwisePostOpBlock(outFlat, outOff, gChanBase, m0, mRows, outCol0, curCols, outHW, postOp)
						}
					}
				}
			}
			return
		}

		for col0 := 0; col0 < curTileHW; col0 += colTile {
			curCols := min(colTile, curTileHW-col0)
			outCol0 := yOff + col0
			for mc0 := 0; mc0 < M; mc0 += mc {
				mcEnd := min(M, mc0+mc)
				for k0 := 0; k0 < K; k0 += kc {
					kLen := min(kc, K-k0)
					accum := k0 > 0
					isLastK := k0+kLen >= K
					panelOff := wGroupOff + k0*paddedM
					rhsPtr := unsafe.Add(colBasePtr, uintptr(k0*curTileHW+col0)*4)
					for m0 := mc0; m0 < mcEnd; m0 += mr {
						mRows := min(mr, mcEnd-m0)
						wPtr := unsafe.Add(packedWBasePtr, uintptr(panelOff+(m0/mr)*kLen*mr)*4)
						outPtr := unsafe.Add(outBasePtr, uintptr(outOff+m0*outHW+outCol0)*4)
						if isLastK && inlinePost {
							dp := buildInlineConv1x1PostOp(postOp, biasBasePtr, resBasePtr, biasLen, gChanBase, m0, outOff, outCol0, outHW)
							dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, curTileHW, outHW, accum, true, dp)
						} else {
							dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, curTileHW, outHW, accum, false, zeroPostOp)
						}
					}
				}
				if postOp.hasAny && !inlinePost {
					applyPointwisePostOpBlock(outFlat, outOff, gChanBase, mc0, mcEnd-mc0, outCol0, curCols, outHW, postOp)
				}
			}
		}
	}

	var errMu sync.Mutex
	var firstErr error
	runWorker := func(taskStart, taskEnd int) {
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

		for task := taskStart; task < taskEnd; task++ {
			bg := task / numYTiles
			yTileIdx := task % numYTiles
			b := bg / groups
			g := bg % groups
			y0 := yTileIdx * tileH
			y1 := min(outH, y0+tileH)
			curTileHW := (y1 - y0) * outW
			if curTileHW%512 == 0 && y1-y0 > 1 {
				// Split an aliased partial tail tile into two non-aliased sub-tiles (outW % 512 != 0).
				yMid := y0 + (y1-y0)/2
				runTileGEMM(colTileFlat, b, g, y0, yMid)
				runTileGEMM(colTileFlat, b, g, yMid, y1)
				continue
			}
			runTileGEMM(colTileFlat, b, g, y0, y1)
		}
	}

	if effPar > 1 && totalTasks >= 2 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runWorker)
	} else {
		runWorker(0, totalTasks)
	}
	return firstErr
}
