// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

// SIMD hooks overridden by convgeneral_nchw_winograd_simd_*.go when built with Go SIMD.
var (
	// winogradInputRowFn transforms interior tiles [txStart, txEnd) of one tile-row (4 input rows)
	// into V[p*vMatStride + c*chunkTiles + tileRowBase + tx] for p = 0..15.
	// Returns the next tx index not handled by SIMD.
	winogradInputRowFn func(
		inPlane []float32,
		inW, inY0, padLeft int,
		vFlat []float32,
		vBase, vMatStride int,
		txStart, txEnd int,
	) int

	// winogradOutputRowFn inverse-transforms tiles [txStart, txEnd) of one full 2-row output tile-row
	// from M[p*mMatStride + oc*chunkTiles + tileRowBase + tx] (p=0..15) directly into outRow0 and outRow1,
	// optionally fusing Bias + Residual + ReLU/Clamp in SIMD registers.
	// Returns the next tx index not handled by SIMD.
	winogradOutputRowFn func(
		mFlat []float32,
		mBase, mMatStride int,
		outRow0, outRow1, resRow0, resRow1 []float32,
		txStart, txEnd int,
		post dwPlanePostOp,
	) int
)

// canUseWinograd3x3NCHW reports whether a 2D NCHW Float32 convolution is eligible and
// profitable for Winograd F(2x2, 3x3) execution.
func canUseWinograd3x3NCHW(
	spatialRank, kH, kW, strideH, strideW, dilH, dilW, groups int,
	inC, outC, outH, outW int,
) bool {
	return spatialRank == 2 &&
		kH == 3 && kW == 3 &&
		strideH == 1 && strideW == 1 &&
		dilH == 1 && dilW == 1 &&
		groups == 1 &&
		inC >= 16 && outC >= 16 &&
		outH >= 6 && outW >= 6
}

// execConvNCHWWinograd3x3 executes a 2D NCHW Float32 3x3 stride-1 dilation-1 groups=1 convolution
// using Winograd F(2x2, 3x3) (2.25x fewer GEMM FLOPs and zero im2col duplication).
func execConvNCHWWinograd3x3(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, inC, inH, inW, outC, outH, outW, padTop, padLeft int,
	postOp *convPostOpRuntime,
) error {
	tilesY := (outH + 1) / 2
	tilesX := (outW + 1) / 2
	tilesPerImg := tilesY * tilesX
	inHW := inH * inW
	outHW := outH * outW
	inBatchStride := inC * inHW
	outBatchStride := outC * outHW

	// 1. Transform filters g [outC, inC, 3, 3] -> U [16, outC, inC].
	uMatStride := outC * inC
	uBuf, uFlat, err := GetScratchFloat32(backend, 16*uMatStride)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(uBuf)
	winogradTransformFilter3x3(backend, kerFlat, uFlat, outC, inC)

	// 2. Choose L3-friendly tile chunk size so V + M <= ~16 MiB (4M float32s).
	// V: [16, inC, chunkTiles], M: [16, outC, chunkTiles].
	const targetWorkspaceFloats = 4 * 1024 * 1024
	maxChunkTiles := max(tilesX, targetWorkspaceFloats/max(1, 16*(inC+outC)))

	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}
	// When effPar divides 16 cleanly (e.g. 2, 4, 8, 16), running 16 independent per-point GEMMs in one
	// parallel wave gives 100% load balance with zero cross-thread panel packing/atomic overhead.
	usePerPointParallelGEMM := effPar > 1 && 16%effPar == 0

	// Pre-pack U [16, outC, inC] once across all chunks for the zero-PackRHS direct kernel when available.
	dk := getConv1x1DirectKernel()
	var uPackedFlat []float32
	var uPackedPointStride, uPackedPaddedM int
	if dk != nil {
		mr := dk.MR
		kc := dk.KC
		numStrips := (outC + mr - 1) / mr
		uPackedPaddedM = numStrips * mr
		uPackedPointStride = uPackedPaddedM * inC
		uPackedBuf, packed, packErr := GetScratchFloat32(backend, 16*uPackedPointStride)
		if packErr == nil {
			defer backend.PutBuffer(uPackedBuf)
			uPackedFlat = packed
			packPoint := func(pStart, pEnd int) {
				for p := pStart; p < pEnd; p++ {
					srcOff := p * uMatStride
					dstPointOff := p * uPackedPointStride
					for k0 := 0; k0 < inC; k0 += kc {
						kLen := min(kc, inC-k0)
						panelOff := dstPointOff + k0*uPackedPaddedM
						for strip := range numStrips {
							m0 := strip * mr
							dstOff := panelOff + strip*kLen*mr
							packPointwiseStripFloat32(
								uPackedFlat[dstOff:dstOff+kLen*mr],
								uFlat[srcOff:srcOff+uMatStride],
								outC, inC, m0, k0, kLen, mr,
							)
						}
					}
				}
			}
			if effPar > 1 {
				backend.Scheduler.ParallelizeChunks(16, 1, packPoint)
			} else {
				packPoint(0, 16)
			}
		}
	}

	runChunk := func(vFlat, mFlat []float32, bStart, bEnd, tyStart, tyEnd int) error {
		chunkImgs := bEnd - bStart
		chunkTileRows := tyEnd - tyStart
		chunkTilesPerImg := chunkTileRows * tilesX
		chunkTiles := chunkImgs * chunkTilesPerImg
		vMatStride := inC * chunkTiles
		mMatStride := outC * chunkTiles

		// 2a. Input transform: d -> V [16, inC, chunkTiles].
		totalInPlanes := chunkImgs * inC
		padRowW := max(padLeft+inW+4, 2*tilesX+34)
		canPadBorderRow := winogradInputRowFn != nil && padRowW <= 512
		transformInRange := func(pStart, pEnd int) {
			var borderStrip []float32
			if canPadBorderRow {
				// Allocate border strip once per worker (not per plane) to avoid repeated stack zeroing.
				if 4*padRowW <= 512 {
					var smallStrip [512]float32
					borderStrip = smallStrip[:4*padRowW]
				} else {
					var medStrip [4 * 512]float32
					borderStrip = medStrip[:4*padRowW]
				}
			}
			for pIdx := pStart; pIdx < pEnd; pIdx++ {
				bi := pIdx / inC
				c := pIdx % inC
				b := bStart + bi
				inPlane := inFlat[b*inBatchStride+c*inHW : b*inBatchStride+(c+1)*inHW]
				vChanBase := c*chunkTiles + bi*chunkTilesPerImg
				winogradTransformInputPlane(
					inPlane, inH, inW, padTop, padLeft,
					vFlat, vChanBase, vMatStride,
					tyStart, tyEnd, tilesX,
					borderStrip, padRowW,
				)
			}
		}
		if effPar > 1 && totalInPlanes > 1 {
			backend.Scheduler.ParallelizeChunks(totalInPlanes, 1, transformInRange)
		} else {
			transformInRange(0, totalInPlanes)
		}

		// 2b. 16 batched GEMMs: M[p] = U[p] @ V[p] for p = 0..15.
		// Prefer the zero-PackRHS direct kernel whenever chunkTiles avoids 4 KiB set-aliasing.
		if dk != nil && uPackedFlat != nil && canUseDirectConv1x1(chunkTiles) {
			mr := dk.MR
			kc := dk.KC
			const mcBase = 256
			mc := ((mcBase + mr - 1) / mr) * mr
			colTile := choosePointwiseColTile(chunkTiles, min(inC, kc))
			uBasePtr := unsafe.Pointer(unsafe.SliceData(uPackedFlat))
			vBasePtr := unsafe.Pointer(unsafe.SliceData(vFlat))
			mBasePtr := unsafe.Pointer(unsafe.SliceData(mFlat))
			var zeroPostOp Conv1x1DirectPostOp

			runPointCols := func(p, colStart, colEnd int) {
				uPointOff := p * uPackedPointStride
				vPointOff := p * vMatStride
				mPointOff := p * mMatStride
				if inC <= kc {
					for col0 := colStart; col0 < colEnd; col0 += colTile {
						curCols := min(colTile, colEnd-col0)
						rhsPtr := unsafe.Add(vBasePtr, uintptr(vPointOff+col0)*4)
						for m0 := 0; m0 < outC; m0 += mr {
							mRows := min(mr, outC-m0)
							wPtr := unsafe.Add(uBasePtr, uintptr(uPointOff+(m0/mr)*inC*mr)*4)
							outPtr := unsafe.Add(mBasePtr, uintptr(mPointOff+m0*chunkTiles+col0)*4)
							dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, inC, chunkTiles, chunkTiles, false, false, zeroPostOp)
						}
					}
					return
				}
				for col0 := colStart; col0 < colEnd; col0 += colTile {
					curCols := min(colTile, colEnd-col0)
					for mc0 := 0; mc0 < outC; mc0 += mc {
						mcEnd := min(outC, mc0+mc)
						for k0 := 0; k0 < inC; k0 += kc {
							kLen := min(kc, inC-k0)
							accum := k0 > 0
							panelOff := uPointOff + k0*uPackedPaddedM
							rhsPtr := unsafe.Add(vBasePtr, uintptr(vPointOff+k0*chunkTiles+col0)*4)
							for m0 := mc0; m0 < mcEnd; m0 += mr {
								mRows := min(mr, mcEnd-m0)
								wPtr := unsafe.Add(uBasePtr, uintptr(panelOff+(m0/mr)*kLen*mr)*4)
								outPtr := unsafe.Add(mBasePtr, uintptr(mPointOff+m0*chunkTiles+col0)*4)
								dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, chunkTiles, chunkTiles, accum, false, zeroPostOp)
							}
						}
					}
				}
			}

			if usePerPointParallelGEMM {
				backend.Scheduler.ParallelizeChunks(16, 1, func(pStart, pEnd int) {
					for p := pStart; p < pEnd; p++ {
						runPointCols(p, 0, chunkTiles)
					}
				})
			} else if effPar > 1 {
				numColTiles := (chunkTiles + colTile - 1) / colTile
				totalTasks := 16 * numColTiles
				backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(tStart, tEnd int) {
					for t := tStart; t < tEnd; t++ {
						p := t / numColTiles
						ct := t % numColTiles
						col0 := ct * colTile
						runPointCols(p, col0, min(chunkTiles, col0+colTile))
					}
				})
			} else {
				for p := range 16 {
					runPointCols(p, 0, chunkTiles)
				}
			}
		} else if usePerPointParallelGEMM {
			serialNodeData := &dot.NodeData{SingleThreaded: true}
			var errMu sync.Mutex
			var firstErr error
			backend.Scheduler.ParallelizeChunks(16, 1, func(pStart, pEnd int) {
				for p := pStart; p < pEnd; p++ {
					uSlice := uFlat[p*uMatStride : (p+1)*uMatStride]
					vSlice := vFlat[p*vMatStride : (p+1)*vMatStride]
					mSlice := mFlat[p*mMatStride : (p+1)*mMatStride]
					if callErr := matmul.ExecuteWithEpilogue(
						backend, dot.LayoutNonTransposed,
						uSlice, vSlice,
						1, outC, chunkTiles, inC,
						mSlice, matmul.Epilogue[float32]{},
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
				return firstErr
			}
		} else {
			if callErr := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				uFlat, vFlat[:16*vMatStride],
				16, outC, chunkTiles, inC,
				mFlat[:16*mMatStride], matmul.Epilogue[float32]{},
			); callErr != nil {
				return callErr
			}
		}

		// 2c. Output inverse transform: M [16, outC, chunkTiles] -> output (+ inline L1 post-op).
		totalOutPlanes := chunkImgs * outC
		transformOutRange := func(pStart, pEnd int) {
			for pIdx := pStart; pIdx < pEnd; pIdx++ {
				bi := pIdx / outC
				oc := pIdx % outC
				b := bStart + bi
				outPlaneOff := b*outBatchStride + oc*outHW
				outPlane := outFlat[outPlaneOff : outPlaneOff+outHW]
				var resPlane []float32
				if postOp != nil && len(postOp.residual) > 0 {
					resPlane = postOp.residual[outPlaneOff : outPlaneOff+outHW]
				}
				mChanBase := oc*chunkTiles + bi*chunkTilesPerImg
				winogradTransformOutputPlane(
					mFlat, mChanBase, mMatStride,
					outPlane, resPlane, outH, outW,
					tyStart, tyEnd, tilesX,
					oc, postOp,
				)
			}
		}
		if effPar > 1 && totalOutPlanes > 1 {
			backend.Scheduler.ParallelizeChunks(totalOutPlanes, 1, transformOutRange)
		} else {
			transformOutRange(0, totalOutPlanes)
		}
		return nil
	}

	if tilesPerImg <= maxChunkTiles {
		// Whole-image chunking (standard case for 72x72, 56x56, 36x36, 28x28, etc.).
		imgsPerChunk := max(1, min(B, maxChunkTiles/tilesPerImg))
		maxTiles := imgsPerChunk * tilesPerImg
		vBuf, vFlat, err := GetScratchFloat32(backend, 16*inC*maxTiles)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(vBuf)
		// Allocate +16 trailing guard floats so winogradOutputRowAVX512 can use unmasked SIMD loads on tails.
		mBuf, mFlat, err := GetScratchFloat32(backend, 16*outC*maxTiles+16)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(mBuf)

		for bStart := 0; bStart < B; bStart += imgsPerChunk {
			bEnd := min(B, bStart+imgsPerChunk)
			if err := runChunk(vFlat, mFlat, bStart, bEnd, 0, tilesY); err != nil {
				return err
			}
		}
		return nil
	}

	// Large single-image spatial chunking along tile-rows so scratch memory stays L3-bounded.
	tileRowsPerChunk := max(1, min(tilesY, maxChunkTiles/tilesX))
	maxTiles := tileRowsPerChunk * tilesX
	vBuf, vFlat, err := GetScratchFloat32(backend, 16*inC*maxTiles)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(vBuf)
	// Allocate +16 trailing guard floats so winogradOutputRowAVX512 can use unmasked SIMD loads on tails.
	mBuf, mFlat, err := GetScratchFloat32(backend, 16*outC*maxTiles+16)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(mBuf)

	for b := range B {
		for tyStart := 0; tyStart < tilesY; tyStart += tileRowsPerChunk {
			tyEnd := min(tilesY, tyStart+tileRowsPerChunk)
			if err := runChunk(vFlat, mFlat, b, b+1, tyStart, tyEnd); err != nil {
				return err
			}
		}
	}
	return nil
}

// winogradTransformFilter3x3 transforms kernel [outC, inC, 3, 3] into U [16, outC, inC]
// using U = G * g * G^T.
func winogradTransformFilter3x3(backend *gobackend.Backend, kerFlat, uFlat []float32, outC, inC int) {
	total := outC * inC
	uMatStride := total
	transformRange := func(start, end int) {
		for idx := start; idx < end; idx++ {
			g := kerFlat[idx*9 : idx*9+9]
			g00, g01, g02 := g[0], g[1], g[2]
			g10, g11, g12 := g[3], g[4], g[5]
			g20, g21, g22 := g[6], g[7], g[8]

			// t = G * g (4x3)
			t00, t01, t02 := g00, g01, g02
			s0 := g00 + g20
			s1 := g01 + g21
			s2 := g02 + g22
			t10, t11, t12 := 0.5*(s0+g10), 0.5*(s1+g11), 0.5*(s2+g12)
			t20, t21, t22 := 0.5*(s0-g10), 0.5*(s1-g11), 0.5*(s2-g12)
			t30, t31, t32 := g20, g21, g22

			// u = t * G^T (4x4)
			r0 := t00 + t02
			uFlat[0*uMatStride+idx] = t00
			uFlat[1*uMatStride+idx] = 0.5 * (r0 + t01)
			uFlat[2*uMatStride+idx] = 0.5 * (r0 - t01)
			uFlat[3*uMatStride+idx] = t02

			r1 := t10 + t12
			uFlat[4*uMatStride+idx] = t10
			uFlat[5*uMatStride+idx] = 0.5 * (r1 + t11)
			uFlat[6*uMatStride+idx] = 0.5 * (r1 - t11)
			uFlat[7*uMatStride+idx] = t12

			r2 := t20 + t22
			uFlat[8*uMatStride+idx] = t20
			uFlat[9*uMatStride+idx] = 0.5 * (r2 + t21)
			uFlat[10*uMatStride+idx] = 0.5 * (r2 - t21)
			uFlat[11*uMatStride+idx] = t22

			r3 := t30 + t32
			uFlat[12*uMatStride+idx] = t30
			uFlat[13*uMatStride+idx] = 0.5 * (r3 + t31)
			uFlat[14*uMatStride+idx] = 0.5 * (r3 - t31)
			uFlat[15*uMatStride+idx] = t32
		}
	}
	if total >= 4096 && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		backend.Scheduler.ParallelizeChunks(total, 512, transformRange)
	} else {
		transformRange(0, total)
	}
}

// winogradTransformInputPlane transforms tile rows [tyStart, tyEnd) of a single [inH, inW] plane
// into V[p*vMatStride + vChanBase + (ty-tyStart)*tilesX + tx] for p = 0..15.
func winogradTransformInputPlane(
	inPlane []float32,
	inH, inW, padTop, padLeft int,
	vFlat []float32,
	vChanBase, vMatStride int,
	tyStart, tyEnd, tilesX int,
	borderStrip []float32,
	padRowW int,
) {
	// Interior tx range where 0 <= 2*tx - padLeft and 2*tx - padLeft + 3 < inW.
	txIntStart := 0
	if padLeft > 0 {
		txIntStart = (padLeft + 1) / 2
	}
	txIntEnd := 0
	if maxX := inW - 4 + padLeft; maxX >= 0 {
		txIntEnd = min(tilesX, maxX/2+1)
	}
	if txIntStart > txIntEnd {
		txIntStart = txIntEnd
	}
	rowSIMDFn := winogradInputRowFn
	canPadBorderRow := rowSIMDFn != nil && len(borderStrip) >= 4*padRowW
	fastLeftBorder := padLeft == 1 && txIntStart == 1 && inW >= 3
	fastRightBorder := txIntEnd == tilesX-1 && 2*txIntEnd-padLeft == inW-3 && inW >= 3

	for ty := tyStart; ty < tyEnd; ty++ {
		inY0 := 2*ty - padTop
		rowBase := vChanBase + (ty-tyStart)*tilesX
		if inY0 >= 0 && inY0+3 < inH {
			// Left border tiles.
			if fastLeftBorder {
				r0 := inY0 * inW
				r1 := r0 + inW
				r2 := r1 + inW
				r3 := r2 + inW
				winogradStoreInputTile(
					0, inPlane[r0], inPlane[r0+1], inPlane[r0+2],
					0, inPlane[r1], inPlane[r1+1], inPlane[r1+2],
					0, inPlane[r2], inPlane[r2+1], inPlane[r2+2],
					0, inPlane[r3], inPlane[r3+1], inPlane[r3+2],
					vFlat, rowBase, vMatStride,
				)
			} else {
				for tx := 0; tx < txIntStart; tx++ {
					winogradInputTileBorder(inPlane, inH, inW, inY0, 2*tx-padLeft, vFlat, rowBase+tx, vMatStride)
				}
			}
			// Interior tiles (SIMD if available, scalar remainder).
			tx := txIntStart
			if tx < txIntEnd && rowSIMDFn != nil {
				tx = rowSIMDFn(inPlane, inW, inY0, padLeft, vFlat, rowBase, vMatStride, tx, txIntEnd)
			}
			for ; tx < txIntEnd; tx++ {
				winogradInputTileInterior(inPlane, inW, inY0, 2*tx-padLeft, vFlat, rowBase+tx, vMatStride)
			}
			// Right border tiles.
			if fastRightBorder {
				r0 := inY0*inW + inW - 3
				r1 := r0 + inW
				r2 := r1 + inW
				r3 := r2 + inW
				winogradStoreInputTile(
					inPlane[r0], inPlane[r0+1], inPlane[r0+2], 0,
					inPlane[r1], inPlane[r1+1], inPlane[r1+2], 0,
					inPlane[r2], inPlane[r2+1], inPlane[r2+2], 0,
					inPlane[r3], inPlane[r3+1], inPlane[r3+2], 0,
					vFlat, rowBase+txIntEnd, vMatStride,
				)
			} else {
				for tx := txIntEnd; tx < tilesX; tx++ {
					winogradInputTileBorder(inPlane, inH, inW, inY0, 2*tx-padLeft, vFlat, rowBase+tx, vMatStride)
				}
			}
		} else if canPadBorderRow {
			// Top/bottom border tile-row: pad 4 rows into worker scratch and run full-width SIMD.
			strip := borderStrip[:4*padRowW]
			clear(strip)
			for r := range 4 {
				y := inY0 + r
				if uint(y) < uint(inH) {
					copy(strip[r*padRowW+padLeft:r*padRowW+padLeft+inW], inPlane[y*inW:(y+1)*inW])
				}
			}
			tx := rowSIMDFn(strip, padRowW, 0, 0, vFlat, rowBase, vMatStride, 0, tilesX)
			for ; tx < tilesX; tx++ {
				winogradInputTileInterior(strip, padRowW, 0, 2*tx, vFlat, rowBase+tx, vMatStride)
			}
		} else {
			// Top/bottom border tile-row (scalar fallback).
			for tx := range tilesX {
				winogradInputTileBorder(inPlane, inH, inW, inY0, 2*tx-padLeft, vFlat, rowBase+tx, vMatStride)
			}
		}
	}
}

func winogradStoreInputTile(
	d00, d01, d02, d03,
	d10, d11, d12, d13,
	d20, d21, d22, d23,
	d30, d31, d32, d33 float32,
	vFlat []float32,
	vIdx, vMatStride int,
) {
	// t = B^T * d
	t00, t01, t02, t03 := d00-d20, d01-d21, d02-d22, d03-d23
	t10, t11, t12, t13 := d10+d20, d11+d21, d12+d22, d13+d23
	t20, t21, t22, t23 := d20-d10, d21-d11, d22-d12, d23-d13
	t30, t31, t32, t33 := d10-d30, d11-d31, d12-d32, d13-d33

	// v = t * B
	vFlat[0*vMatStride+vIdx] = t00 - t02
	vFlat[1*vMatStride+vIdx] = t01 + t02
	vFlat[2*vMatStride+vIdx] = t02 - t01
	vFlat[3*vMatStride+vIdx] = t01 - t03

	vFlat[4*vMatStride+vIdx] = t10 - t12
	vFlat[5*vMatStride+vIdx] = t11 + t12
	vFlat[6*vMatStride+vIdx] = t12 - t11
	vFlat[7*vMatStride+vIdx] = t11 - t13

	vFlat[8*vMatStride+vIdx] = t20 - t22
	vFlat[9*vMatStride+vIdx] = t21 + t22
	vFlat[10*vMatStride+vIdx] = t22 - t21
	vFlat[11*vMatStride+vIdx] = t21 - t23

	vFlat[12*vMatStride+vIdx] = t30 - t32
	vFlat[13*vMatStride+vIdx] = t31 + t32
	vFlat[14*vMatStride+vIdx] = t32 - t31
	vFlat[15*vMatStride+vIdx] = t31 - t33
}

func winogradInputTileInterior(inPlane []float32, inW, inY0, inX0 int, vFlat []float32, vIdx, vMatStride int) {
	r0 := inY0*inW + inX0
	r1 := r0 + inW
	r2 := r1 + inW
	r3 := r2 + inW
	winogradStoreInputTile(
		inPlane[r0], inPlane[r0+1], inPlane[r0+2], inPlane[r0+3],
		inPlane[r1], inPlane[r1+1], inPlane[r1+2], inPlane[r1+3],
		inPlane[r2], inPlane[r2+1], inPlane[r2+2], inPlane[r2+3],
		inPlane[r3], inPlane[r3+1], inPlane[r3+2], inPlane[r3+3],
		vFlat, vIdx, vMatStride,
	)
}

func winogradInputTileBorder(inPlane []float32, inH, inW, inY0, inX0 int, vFlat []float32, vIdx, vMatStride int) {
	var d [16]float32
	for r := range 4 {
		y := inY0 + r
		if uint(y) >= uint(inH) {
			continue
		}
		rowOff := y * inW
		for c := range 4 {
			x := inX0 + c
			if uint(x) < uint(inW) {
				d[r*4+c] = inPlane[rowOff+x]
			}
		}
	}
	winogradStoreInputTile(
		d[0], d[1], d[2], d[3],
		d[4], d[5], d[6], d[7],
		d[8], d[9], d[10], d[11],
		d[12], d[13], d[14], d[15],
		vFlat, vIdx, vMatStride,
	)
}

// winogradTransformOutputPlane inverse-transforms tile rows [tyStart, tyEnd) from M [16, outC, chunkTiles]
// into output plane [outH, outW] using Y = A^T * M * A.
func winogradTransformOutputPlane(
	mFlat []float32,
	mChanBase, mMatStride int,
	outPlane, resPlane []float32,
	outH, outW int,
	tyStart, tyEnd, tilesX int,
	oc int,
	postOp *convPostOpRuntime,
) {
	fullCols := outW / 2
	rowSIMDFn := winogradOutputRowFn
	hasPost, inlinePost, inlineActKind := makeDWPlanePostOp(postOp)
	var hasBias bool
	var bVal float32
	if hasPost {
		hasBias, bVal = postOp.channelBiasAt(oc)
	}
	var inlineDWPost dwPlanePostOp
	if inlinePost {
		inlineDWPost = dwPlanePostOp{
			hasBias:  hasBias,
			bias:     bVal,
			actKind:  inlineActKind,
			clampMin: postOp.clampMin,
			clampMax: postOp.clampMax,
		}
	}
	hasRes := len(resPlane) > 0
	biasAdd := float32(0)
	if inlinePost && hasBias {
		biasAdd = bVal
	}

	applyScalarPost := func(v float32, resRow []float32, x int) float32 {
		v += biasAdd
		if hasRes {
			v += resRow[x]
		}
		if inlineActKind == Conv1x1DirectActRelu {
			if v < 0 {
				v = 0
			}
		} else if inlineActKind == Conv1x1DirectActClamp {
			if v < inlineDWPost.clampMin {
				v = inlineDWPost.clampMin
			}
			if v > inlineDWPost.clampMax {
				v = inlineDWPost.clampMax
			}
		}
		return v
	}

	for ty := tyStart; ty < tyEnd; ty++ {
		outY0 := 2 * ty
		rowBase := mChanBase + (ty-tyStart)*tilesX
		hasRow1 := outY0+1 < outH

		if hasRow1 {
			row0Off := outY0 * outW
			row1Off := (outY0 + 1) * outW
			outRow0 := outPlane[row0Off : row0Off+outW]
			outRow1 := outPlane[row1Off : row1Off+outW]
			var r0, r1 []float32
			if hasRes {
				r0 = resPlane[row0Off : row0Off+outW]
				r1 = resPlane[row1Off : row1Off+outW]
			}
			tx := 0
			if rowSIMDFn != nil && fullCols > 0 {
				tx = rowSIMDFn(mFlat, rowBase, mMatStride, outRow0, outRow1, r0, r1, 0, fullCols, inlineDWPost)
			}
			if inlinePost {
				for ; tx < fullCols; tx++ {
					y00, y01, y10, y11 := winogradOutputTileScalar(mFlat, rowBase+tx, mMatStride)
					outRow0[2*tx] = applyScalarPost(y00, r0, 2*tx)
					outRow0[2*tx+1] = applyScalarPost(y01, r0, 2*tx+1)
					outRow1[2*tx] = applyScalarPost(y10, r1, 2*tx)
					outRow1[2*tx+1] = applyScalarPost(y11, r1, 2*tx+1)
				}
				if fullCols < tilesX {
					y00, _, y10, _ := winogradOutputTileScalar(mFlat, rowBase+fullCols, mMatStride)
					outRow0[2*fullCols] = applyScalarPost(y00, r0, 2*fullCols)
					outRow1[2*fullCols] = applyScalarPost(y10, r1, 2*fullCols)
				}
			} else {
				for ; tx < fullCols; tx++ {
					y00, y01, y10, y11 := winogradOutputTileScalar(mFlat, rowBase+tx, mMatStride)
					outRow0[2*tx] = y00
					outRow0[2*tx+1] = y01
					outRow1[2*tx] = y10
					outRow1[2*tx+1] = y11
				}
				if fullCols < tilesX {
					y00, _, y10, _ := winogradOutputTileScalar(mFlat, rowBase+fullCols, mMatStride)
					outRow0[2*fullCols] = y00
					outRow1[2*fullCols] = y10
				}
				if hasPost {
					matmul.ApplyRowPostOpFloat32(outRow0, outRow0, r0, hasBias, bVal,
						postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
					matmul.ApplyRowPostOpFloat32(outRow1, outRow1, r1, hasBias, bVal,
						postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
				}
			}
		} else {
			// Last row when outH is odd.
			row0Off := outY0 * outW
			outRow0 := outPlane[row0Off : row0Off+outW]
			var r0 []float32
			if hasRes {
				r0 = resPlane[row0Off : row0Off+outW]
			}
			if inlinePost {
				for tx := range fullCols {
					y00, y01, _, _ := winogradOutputTileScalar(mFlat, rowBase+tx, mMatStride)
					outRow0[2*tx] = applyScalarPost(y00, r0, 2*tx)
					outRow0[2*tx+1] = applyScalarPost(y01, r0, 2*tx+1)
				}
				if fullCols < tilesX {
					y00, _, _, _ := winogradOutputTileScalar(mFlat, rowBase+fullCols, mMatStride)
					outRow0[2*fullCols] = applyScalarPost(y00, r0, 2*fullCols)
				}
			} else {
				for tx := range fullCols {
					y00, y01, _, _ := winogradOutputTileScalar(mFlat, rowBase+tx, mMatStride)
					outRow0[2*tx] = y00
					outRow0[2*tx+1] = y01
				}
				if fullCols < tilesX {
					y00, _, _, _ := winogradOutputTileScalar(mFlat, rowBase+fullCols, mMatStride)
					outRow0[2*fullCols] = y00
				}
				if hasPost {
					matmul.ApplyRowPostOpFloat32(outRow0, outRow0, r0, hasBias, bVal,
						postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
				}
			}
		}
	}
}

func winogradOutputTileScalar(mFlat []float32, mIdx, mMatStride int) (y00, y01, y10, y11 float32) {
	m0 := mFlat[0*mMatStride+mIdx]
	m1 := mFlat[1*mMatStride+mIdx]
	m2 := mFlat[2*mMatStride+mIdx]
	m3 := mFlat[3*mMatStride+mIdx]
	m4 := mFlat[4*mMatStride+mIdx]
	m5 := mFlat[5*mMatStride+mIdx]
	m6 := mFlat[6*mMatStride+mIdx]
	m7 := mFlat[7*mMatStride+mIdx]
	m8 := mFlat[8*mMatStride+mIdx]
	m9 := mFlat[9*mMatStride+mIdx]
	m10 := mFlat[10*mMatStride+mIdx]
	m11 := mFlat[11*mMatStride+mIdx]
	m12 := mFlat[12*mMatStride+mIdx]
	m13 := mFlat[13*mMatStride+mIdx]
	m14 := mFlat[14*mMatStride+mIdx]
	m15 := mFlat[15*mMatStride+mIdx]

	// s = A^T * M (2x4)
	s00 := m0 + m4 + m8
	s01 := m1 + m5 + m9
	s02 := m2 + m6 + m10
	s03 := m3 + m7 + m11

	s10 := m4 - m8 - m12
	s11 := m5 - m9 - m13
	s12 := m6 - m10 - m14
	s13 := m7 - m11 - m15

	// y = s * A (2x2)
	y00 = s00 + s01 + s02
	y01 = s01 - s02 - s03
	y10 = s10 + s11 + s12
	y11 = s11 - s12 - s13
	return y00, y01, y10, y11
}
