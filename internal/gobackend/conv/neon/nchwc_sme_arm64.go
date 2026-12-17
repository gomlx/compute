// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
	"github.com/gomlx/compute/internal/gobackend/simdarch"
)

// smeAllOCArgs matches the fixed struct field offsets in nchwc_sme_arm64.s.
type smeAllOCArgs struct {
	PackedIn    unsafe.Pointer // 0
	WBase       unsafe.Pointer // 8
	OutBase     unsafe.Pointer // 16
	BiasBase    unsafe.Pointer // 24
	ResBase     unsafe.Pointer // 32
	OCBlocks    int64          // 40
	KTotal      int64          // 48
	WOCStride   int64          // 56
	OutOCStride int64          // 64
	NPixels     int64          // 72
	Flags       int64          // 80
	ClampMin    float32        // 88
	ClampMax    float32        // 92
}

//go:noescape
func packNCHW16cKx32NEONAsm(inPtr, dstColPtr unsafe.Pointer, inStepBytes, kxCount, nPix4 int)

//go:noescape
func convNCHW16cSMEAllOCAsm(args *smeAllOCArgs)

//go:noescape
func convNCHW16cRow16NEONAsm(args *conv.NCHWcTileArgs, nPixels int)

func registerNCHWcSME() {
	conv.RegisterNCHWcKernelSet(gobackend.PrioritySME, conv.NCHWcKernelSet{
		BlockSize:      16,
		DirectConvExec: execConvDirectNCHW16cSME,
		DirectRow:      convNCHW16cDirectRowNEON,
		StemRow:        convNCHW16cStemRowNEON,
		DepthwisePlane: convNCHW16cDepthwisePlaneNEON,
		ReorderTo:      reorderBlockToNCHW16cNEON,
		ReorderFrom:    reorderBlockFromNCHW16cNEON,
		ReduceSumBlock: reduceSumBlockNCHW16cNEON,
		ReduceWinPlane: reduceWindowPlaneNCHW16cNEON,
	})
}

func convNCHW16cDirectRowNEON(args *conv.NCHWcTileArgs, nPixels int, ocPair bool) {
	if nPixels <= 0 {
		return
	}
	convNCHW16cRow16NEONAsm(args, nPixels)
	if ocPair {
		a2 := *args
		a2.WPtr0 = args.WPtr1
		a2.OutPtr0 = args.OutPtr1
		a2.BiasPtr0 = args.BiasPtr1
		a2.ResPtr0 = args.ResPtr1
		convNCHW16cRow16NEONAsm(&a2, nPixels)
	}
}

// execConvDirectNCHW16cSME executes NCHW16c Standard (kHxkW), Pointwise 1x1, and
// Concat-1x1 convolutions using Apple Silicon SME with unified flat 32-pixel tiles
// (spanning row boundaries and packing border pixels with zero-padding so 100% of
// output pixels execute on SME with zero NEON border bottlenecks) and a single
// SMSTART/SMSTOP sweep over all OCblocks per tile.
func execConvDirectNCHW16cSME(backend *gobackend.Backend, p *conv.NCHWcDirectConvParams) bool {
	const cBlk = 16
	const pTile = 32

	B := p.Batch
	outH, outW := p.OutH, p.OutW
	outHW := outH * outW
	if B <= 0 || outHW <= 0 || p.OutC <= 0 {
		return false
	}

	ocBlocks := (p.OutC + cBlk - 1) / cBlk
	totalICBlocks := 0
	for _, bIC := range p.BranchICBlocks {
		totalICBlocks += bIC
	}
	if totalICBlocks == 0 {
		return false
	}

	kTotal := totalICBlocks * p.KH * p.KW * cBlk
	flops := 2 * B * outHW * ocBlocks * cBlk * kTotal
	// For 1x1 spatial (outHW == 1, e.g., SE blocks) or tiny workloads, direct NEON is faster.
	if outHW < 8 || flops < 262144 {
		return false
	}

	isFlat1x1 := p.KH == 1 && p.KW == 1 && p.StrideH == 1 && p.StrideW == 1 && p.PadTop == 0 && p.PadLeft == 0
	inH, inW := p.InH, p.InW
	inHW := inH * inW
	inRowStrideElems := inW * cBlk
	inBlockStrideElems := inHW * cBlk
	inBlockStrideBytes := int64(inBlockStrideElems * 4)
	inStepBytes := p.StrideW * cBlk * 4

	outBlockStrideElems := outHW * cBlk
	outBatchStrideElems := ocBlocks * outBlockStrideElems
	outOCStrideBytes := int64(outBlockStrideElems * 4)

	wKxStrideElems := cBlk * cBlk
	wBlockStrideElems := p.KH * p.KW * wKxStrideElems
	wOCBlockStrideElems := totalICBlocks * wBlockStrideElems
	wOCStrideBytes := int64(wOCBlockStrideElems * 4)

	wBasePtr := unsafe.Pointer(unsafe.SliceData(p.PackedW))
	outBasePtr := unsafe.Pointer(unsafe.SliceData(p.OutFlat))
	var biasBasePtr, resBasePtr unsafe.Pointer
	if len(p.Bias) > 0 {
		biasBasePtr = unsafe.Pointer(unsafe.SliceData(p.Bias))
	}
	if len(p.ResFlat) > 0 {
		resBasePtr = unsafe.Pointer(unsafe.SliceData(p.ResFlat))
	}

	numBranches := len(p.Inputs)
	branchPtrs := make([]unsafe.Pointer, numBranches)
	branchBatchStrides := make([]int, numBranches)
	for br := range numBranches {
		branchPtrs[br] = unsafe.Pointer(unsafe.SliceData(p.Inputs[br]))
		branchBatchStrides[br] = p.BranchICBlocks[br] * inBlockStrideElems
	}

	var xIntStart, xIntEnd int
	if !isFlat1x1 {
		if p.PadLeft > 0 {
			xIntStart = min(outW, (p.PadLeft+p.StrideW-1)/p.StrideW)
		}
		limit := inW - p.KW + p.PadLeft
		xIntEnd = xIntStart
		if limit >= 0 {
			xIntEnd = min(outW, limit/p.StrideW+1)
			if xIntEnd < xIntStart {
				xIntEnd = xIntStart
			}
		}
	}

	// Unified flat 32-pixel tiles across [0, outHW) for EVERY batch item!
	// Both Out and Res are 100% contiguous across row boundaries in NCHW16c.
	numPixTiles := (outHW + pTile - 1) / pTile
	numTiles := B * numPixTiles

	kHW := p.KH * p.KW
	packOneBorderOrTailCol := func(inFlat []float32, inBatchBase int, packedIn []float32, outY, outX, col int) {
		inY0 := outY*p.StrideH - p.PadTop
		inX0 := outX*p.StrideW - p.PadLeft
		for icb := range totalICBlocks {
			icbInBase := inBatchBase + icb*inBlockStrideElems
			icbDstBase := icb * kHW * 16 * pTile
			for ky := range p.KH {
				inY := inY0 + ky
				kyDstBase := icbDstBase + ky*p.KW*16*pTile
				if inY < 0 || inY >= inH {
					for kx := range p.KW {
						base := kyDstBase + kx*16*pTile + col
						for ic := range 16 {
							packedIn[base+ic*pTile] = 0
						}
					}
					continue
				}
				rowInBase := icbInBase + inY*inRowStrideElems
				for kx := range p.KW {
					inX := inX0 + kx
					base := kyDstBase + kx*16*pTile + col
					if inX < 0 || inX >= inW {
						for ic := range 16 {
							packedIn[base+ic*pTile] = 0
						}
					} else {
						srcOff := rowInBase + inX*cBlk
						for ic := range 16 {
							packedIn[base+ic*pTile] = inFlat[srcOff+ic]
						}
					}
				}
			}
		}
	}

	runTileSME := func(sArgs *smeAllOCArgs, packedIn []float32, b, pt int) {
		pStart := pt * pTile
		nPix := min(pTile, outHW-pStart)
		dstPtr := unsafe.Pointer(unsafe.SliceData(packedIn))

		if isFlat1x1 {
			nPix4 := nPix &^ 3
			dstOff := uintptr(0)
			for br := range numBranches {
				brPtr := branchPtrs[br]
				brFlat := p.Inputs[br]
				brBatchBase := b * branchBatchStrides[br]
				brBatchOff := uintptr(brBatchBase+pStart*cBlk) * 4
				for icb := range p.BranchICBlocks[br] {
					if nPix4 > 0 {
						inOff := brBatchOff + uintptr(icb)*uintptr(inBlockStrideBytes)
						packNCHW16cKx32NEONAsm(unsafe.Add(brPtr, inOff), unsafe.Add(dstPtr, dstOff), cBlk*4, 1, nPix4)
					}
					if nPix4 < nPix {
						icbInBase := brBatchBase + icb*inBlockStrideElems
						dstBase := int(dstOff / 4)
						for col := nPix4; col < nPix; col++ {
							srcOff := icbInBase + (pStart+col)*cBlk
							for ic := range 16 {
								packedIn[dstBase+ic*pTile+col] = brFlat[srcOff+ic]
							}
						}
					}
					dstOff += 2048
				}
			}
		} else {
			inFlat := p.Inputs[0]
			inPtr0 := branchPtrs[0]
			inBatchBase := b * branchBatchStrides[0]
			inBatchOff := uintptr(inBatchBase) * 4
			inRowBytes := uintptr(inRowStrideElems) * 4
			kxPackBytes := uintptr(p.KW) * 2048

			// Walk [0, nPix) in maximal interior same-row runs (packed with 4x4 NEON
			// transpose asm) and scalar-pack only the few border/tail columns.
			col := 0
			for col < nPix {
				pIdx := pStart + col
				outY := pIdx / outW
				outX := pIdx % outW
				inY0 := outY*p.StrideH - p.PadTop
				if inY0 >= 0 && inY0+p.KH <= inH && outX >= xIntStart && outX < xIntEnd {
					runLen := min(nPix-col, xIntEnd-outX)
					run4 := runLen &^ 3
					if run4 > 0 {
						inX0 := outX*p.StrideW - p.PadLeft
						colOff := uintptr(col) * 4
						for icb := range totalICBlocks {
							icbOff := inBatchOff + uintptr(icb)*uintptr(inBlockStrideBytes)
							icbDstOff := uintptr(icb*kHW*16*pTile)*4 + colOff
							for ky := range p.KH {
								inOff := icbOff + uintptr(inY0+ky)*inRowBytes + uintptr(inX0*cBlk)*4
								packNCHW16cKx32NEONAsm(
									unsafe.Add(inPtr0, inOff),
									unsafe.Add(dstPtr, icbDstOff+uintptr(ky)*kxPackBytes),
									inStepBytes, p.KW, run4,
								)
							}
						}
						col += run4
						continue
					}
				}
				packOneBorderOrTailCol(inFlat, inBatchBase, packedIn, outY, outX, col)
				col++
			}
		}

		outOff := uintptr(b*outBatchStrideElems+pStart*cBlk) * 4
		sArgs.PackedIn = dstPtr
		sArgs.WBase = wBasePtr
		sArgs.OutBase = unsafe.Add(outBasePtr, outOff)
		sArgs.BiasBase = biasBasePtr
		if resBasePtr != nil {
			sArgs.ResBase = unsafe.Add(resBasePtr, outOff)
		} else {
			sArgs.ResBase = nil
		}
		sArgs.OCBlocks = int64(ocBlocks)
		sArgs.KTotal = int64(kTotal)
		sArgs.WOCStride = wOCStrideBytes
		sArgs.OutOCStride = outOCStrideBytes
		sArgs.NPixels = int64(nPix)
		sArgs.Flags = p.Flags
		sArgs.ClampMin = p.ClampMin
		sArgs.ClampMax = p.ClampMax
		convNCHW16cSMEAllOCAsm(sArgs)
	}

	packedInElems := kTotal * pTile
	// Inline single-worker SME fast path when the caller is on the fast L2 cluster
	// (2.26 TFlops/s) and the workload is small/medium.
	_, _, callerEff := simdarch.CurrentSMECluster()
	if backend.Scheduler == nil || numTiles <= 1 || (!callerEff && flops <= 8*1024*1024) {
		inBuf, packedIn, err := conv.GetScratchFloat32(backend, packedInElems)
		if err != nil {
			return false
		}
		defer backend.PutBuffer(inBuf)
		var sArgs smeAllOCArgs
		for t := range numTiles {
			runTileSME(&sArgs, packedIn, t/numPixTiles, t%numPixTiles)
		}
		return true
	}

	// Wake all available scheduler workers so Cluster 1 (Super/Performance cores,
	// 2.26 TFlops/s SME) is always guaranteed to be acquired immediately even when
	// several scheduler workers sit on Cluster 0 (Efficiency cores).
	maxWorkers := min(numTiles, backend.Scheduler.AdjustedMaxParallelism())
	if flops > 4*1024*1024 && numTiles > 1 {
		wholeChip := backend.Scheduler.AcquireWholeChip()
		if wholeChip {
			defer backend.Scheduler.ReleaseWholeChip(wholeChip)
			maxWorkers = min(numTiles, backend.Scheduler.UnscaledParallelism())
		}
	}

	// Use 2 concurrent Cluster-1 workers for compute-heavy / small-tile layers
	// (matching conv_arm64.go & dot/matmul/neon/sme_arm64.go, avoiding SME hardware
	// arbitration stalls on 4-way contention) and 3 workers on wide memory/pack-heavy
	// layers (e.g. 112x112 / 72x72) to overlap NEON packing & DRAM stores with FMOPA.
	fastLimit := int32(2)
	if numTiles > 128 && kTotal <= 512 {
		fastLimit = 3
	}

	var nextTile atomic.Int64
	var activeFastSME atomic.Int32
	var committedWorkers atomic.Int32
	var failed atomic.Bool

	backend.Scheduler.SaturateUpTo(maxWorkers, func() {
		smeCluster := -1
		useSME := false
		isEfficiencyCore := false

		releaseMySME := func() {
			if smeCluster >= 0 {
				if !isEfficiencyCore {
					activeFastSME.Add(-1)
				}
				simdarch.ReleaseSME(smeCluster)
				smeCluster = -1
				useSME = false
			}
		}
		defer releaseMySME()

		refreshSME := func() {
			curCl, _, curEff := simdarch.CurrentSMECluster()
			if smeCluster >= 0 && smeCluster == curCl {
				return
			}
			if smeCluster >= 0 {
				releaseMySME()
			}
			isEfficiencyCore = curEff
			cl, ok, eff := simdarch.AcquireSMEWithLimit(fastLimit, 1)
			if ok {
				smeCluster = cl
				useSME = true
				isEfficiencyCore = eff
				if !isEfficiencyCore {
					activeFastSME.Add(1)
				}
			} else {
				useSME = false
			}
		}

		refreshSME()
		if !useSME {
			if !committedWorkers.CompareAndSwap(0, 1) {
				return
			}
			defer committedWorkers.Add(-1)
		} else {
			committedWorkers.Add(1)
			defer committedWorkers.Add(-1)
		}

		inBuf, packedIn, err := conv.GetScratchFloat32(backend, packedInElems)
		if err != nil {
			failed.Store(true)
			return
		}
		defer backend.PutBuffer(inBuf)

		var sArgs smeAllOCArgs
		for {
			refreshSME()
			if !useSME && committedWorkers.Load() > 1 {
				return
			}
			batch := 1
			if useSME && !isEfficiencyCore {
				batch = 2
			} else if activeFastSME.Load() > 0 && numTiles-int(nextTile.Load()) <= 8 {
				return
			}
			tStart := int(nextTile.Add(int64(batch))) - batch
			if tStart >= numTiles {
				return
			}
			tEnd := min(tStart+batch, numTiles)
			for t := tStart; t < tEnd; t++ {
				runTileSME(&sArgs, packedIn, t/numPixTiles, t%numPixTiles)
			}
		}
	})
	return !failed.Load()
}
