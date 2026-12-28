// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"runtime"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
	matmulavx512 "github.com/gomlx/compute/internal/gobackend/dot/matmul/avx512"
	"github.com/gomlx/compute/shapes"
)

func init() {
	if gobackend.IsAVX512Allowed {
		ops := &gobackend.QuantLUT4ArchOps{
			DequantRows: dequantLUT4RowsAVX512,
			SmallGEMM:   smallGEMMLUT4AVX512,
		}
		if gobackend.IsAVX512BF16Allowed {
			ops.PrefillBF16GEMM = prefillBF16GEMMLUT4AVX512
		}
		gobackend.SetQuantLUT4ArchOps(gobackend.PriorityArch+1, ops)
	}
}

//go:noescape
func quantLUT4DequantRowsAVX512Asm(
	wPtr, sPtr, lutPtr, dstPtr unsafe.Pointer,
	numRows, numColBlks, subBlocksPerScale, scaleKind int,
)

//go:noescape
func quantLUT4MatVec4RowsAVX512Asm(
	xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
	bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, numRows int,
)

//go:noescape
func quantLUT4SmallGEMM2RowsAVX512Asm(
	xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
	xStrideBytes, outStrideBytes uintptr,
	bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, M, numRows int,
)

//go:noescape
func quantLUT4DequantStridedToBF16AVX512Asm(
	wPtr, sPtr, lutPtr, dstBF16Ptr unsafe.Pointer,
	numRows, wRowStrideBytes, sRowStrideBytes, tileBlks, subBlocksPerScale, scaleKind int,
)

func dequantLUT4RowsAVX512(
	wBytes []uint8,
	sPtr unsafe.Pointer,
	lut *[16]float32,
	dst []float32,
	numRows, K, numColBlks, subBlocksPerScale int,
	scaleKind gobackend.QuantLUT4ScaleKind,
) {
	if numRows <= 0 || K <= 0 || numColBlks <= 0 || subBlocksPerScale <= 0 {
		return
	}
	quantLUT4DequantRowsAVX512Asm(
		unsafe.Pointer(unsafe.SliceData(wBytes)),
		sPtr,
		unsafe.Pointer(lut),
		unsafe.Pointer(unsafe.SliceData(dst)),
		numRows, numColBlks, subBlocksPerScale, int(scaleKind),
	)
	runtime.KeepAlive(wBytes)
	runtime.KeepAlive(lut)
	runtime.KeepAlive(dst)
}

func smallGEMMLUT4AVX512(
	x []float32,
	wBytes []uint8,
	sPtr unsafe.Pointer,
	lut *[16]float32,
	out []float32,
	M, K, outStride, numRows, numColBlks, subBlocksPerScale int,
	scaleKind gobackend.QuantLUT4ScaleKind,
) {
	if M <= 0 || numRows <= 0 || K <= 0 || numColBlks <= 0 || subBlocksPerScale <= 0 {
		return
	}
	bytesPerRow := K >> 1
	if M == 1 {
		quantLUT4MatVec4RowsAVX512Asm(
			unsafe.Pointer(unsafe.SliceData(x)),
			unsafe.Pointer(unsafe.SliceData(wBytes)),
			sPtr,
			unsafe.Pointer(lut),
			unsafe.Pointer(unsafe.SliceData(out)),
			bytesPerRow, numColBlks, subBlocksPerScale, int(scaleKind), numRows,
		)
	} else {
		quantLUT4SmallGEMM2RowsAVX512Asm(
			unsafe.Pointer(unsafe.SliceData(x)),
			unsafe.Pointer(unsafe.SliceData(wBytes)),
			sPtr,
			unsafe.Pointer(lut),
			unsafe.Pointer(unsafe.SliceData(out)),
			uintptr(K*4),
			uintptr(outStride*4),
			bytesPerRow, numColBlks, subBlocksPerScale, int(scaleKind), M, numRows,
		)
	}
	runtime.KeepAlive(x)
	runtime.KeepAlive(wBytes)
	runtime.KeepAlive(lut)
	runtime.KeepAlive(out)
}

func prefillBF16GEMMLUT4AVX512(
	backend *gobackend.Backend,
	xBF16 []bfloat16.BFloat16,
	wBytes []uint8,
	sPtr unsafe.Pointer,
	lut *[16]float32,
	biasF32 []float32,
	outF32 []float32,
	outBF16 []bfloat16.BFloat16,
	M, K, N, numColBlks, subBlocksPerScale int,
	scaleKind gobackend.QuantLUT4ScaleKind,
	actType compute.ActivationType,
	inTileAct func(in, out []float32),
	tilePostFn func(tileRow []float32, m, colStart int),
) (appliedAct, convertedHalf, handled bool) {
	if !gobackend.IsAVX512BF16Allowed || M <= 0 || K <= 0 || N <= 0 || numColBlks <= 0 || subBlocksPerScale <= 0 {
		return false, false, false
	}
	blkSize := subBlocksPerScale << 4
	if blkSize > 256 || K%blkSize != 0 || numColBlks != K/blkSize {
		return false, false, false
	}
	// Choose K-tile <= 256 aligned to blkSize so tmpBF16 + k2Strip0 + k2Strip1 (3 * 32 * kTile * 2 B)
	// stays strictly L1d-resident (<= 48 KiB per worker).
	kTile := (256 / blkSize) * blkSize
	if kTile > K {
		kTile = K
	}

	numBlocks := (N + 63) / 64
	if numBlocks == 0 {
		return false, false, false
	}

	// Keep worker-private float32 accum tile <= 128 KiB (L2-resident): 512 rows * 64 cols * 4 B = 128 KiB.
	mBlock := 512
	if mBlock > M {
		mBlock = M
	} else {
		mBlock = (mBlock / 6) * 6
	}
	// Sub-tile M only when numBlocks < workers so all cores stay busy on narrow N (e.g. N=128..512).
	maxWorkers := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		maxWorkers = backend.Scheduler.AdjustedMaxParallelism()
	}
	mSubRows := mBlock
	if maxWorkers > 1 && numBlocks < maxWorkers && mBlock >= 24 {
		mSubs := min(max(1, mBlock/12), (maxWorkers+numBlocks-1)/numBlocks)
		if mSubs > 1 {
			mSubRows = ((mBlock/mSubs + 5) / 6) * 6
			if mSubRows < 6 {
				mSubRows = 6
			}
			if mSubRows > mBlock {
				mSubRows = mBlock
			}
		}
	}

	scaleElemBytes := 2
	if scaleKind == gobackend.QuantLUT4ScaleF32 {
		scaleElemBytes = 4
	}
	wRowStrideBytes := K >> 1
	sRowStrideBytes := numColBlks * scaleElemBytes

	// Check whether in-register BF16 store + activation fusion can run on full 64-col blocks.
	var directActMode uint8
	canFuseDirectAct := false
	if len(biasF32) == 0 && len(outBF16) > 0 && tilePostFn != nil {
		switch actType {
		case compute.ActivationNone:
			directActMode = matmulavx512.DirectBF16ActNone
			canFuseDirectAct = true
		case compute.ActivationRelu:
			directActMode = matmulavx512.DirectBF16ActRelu
			canFuseDirectAct = true
		case compute.ActivationRelu2:
			directActMode = matmulavx512.DirectBF16ActRelu2
			canFuseDirectAct = true
		}
	}

	xBase := unsafe.Pointer(unsafe.SliceData(xBF16))
	wBase := unsafe.Pointer(unsafe.SliceData(wBytes))
	lutPtr := unsafe.Pointer(lut)
	var outBF16Base unsafe.Pointer
	if len(outBF16) > 0 {
		outBF16Base = unsafe.Pointer(unsafe.SliceData(outBF16))
	}
	lhsStrideBytes := uintptr(K * 2)
	bf16OutStrideBytes := uintptr(N * 2)

	stripElems := 32 * kTile

	for mBase := 0; mBase < M; mBase += mBlock {
		mBlockRows := min(mBlock, M-mBase)
		numMSubs := (mBlockRows + mSubRows - 1) / mSubRows
		totalTasks := numBlocks * numMSubs
		workers := min(maxWorkers, totalTasks)
		accumElems := mSubRows * 64

		runTasks := func(start, end int) {
			var (
				accumBuf  *gobackend.Buffer
				stripBuf  *gobackend.Buffer
				accum     []float32
				stripFlat []bfloat16.BFloat16
			)
			if backend != nil {
				var err error
				accumBuf, err = backend.GetBuffer(shapes.Make(dtypes.Float32, accumElems))
				if err != nil {
					return
				}
				defer backend.PutBuffer(accumBuf)
				accum = accumBuf.Flat.([]float32)[:accumElems]

				stripBuf, err = backend.GetBuffer(shapes.Make(dtypes.BFloat16, 3*stripElems))
				if err != nil {
					return
				}
				defer backend.PutBuffer(stripBuf)
				stripFlat = stripBuf.Flat.([]bfloat16.BFloat16)[:3*stripElems]
			} else {
				accum = make([]float32, accumElems)
				stripFlat = make([]bfloat16.BFloat16, 3*stripElems)
			}
			tmpBF16 := stripFlat[:stripElems]
			k2Strip0 := stripFlat[stripElems : 2*stripElems]
			k2Strip1 := stripFlat[2*stripElems : 3*stripElems]
			accumPtr := unsafe.Pointer(unsafe.SliceData(accum))
			tmpBF16Ptr := unsafe.Pointer(unsafe.SliceData(tmpBF16))
			k2Strip0Ptr := unsafe.Pointer(unsafe.SliceData(k2Strip0))
			k2Strip1Ptr := unsafe.Pointer(unsafe.SliceData(k2Strip1))

			for taskIdx := start; taskIdx < end; taskIdx++ {
				bIdx := taskIdx / numMSubs
				mSubIdx := taskIdx % numMSubs
				mSubStart := mSubIdx * mSubRows
				mSubCount := min(mSubRows, mBlockRows-mSubStart)
				rowStart := mBase + mSubStart

				colStart := bIdx * 64
				validCols := min(64, N-colStart)
				stripCount := 1
				if validCols > 32 {
					stripCount = 2
				}
				wCols := stripCount * 32
				outStrideBytes := uintptr(wCols * 4)
				fusedBF16Store := canFuseDirectAct && stripCount == 2 && validCols == 64

				rows0 := min(32, validCols)
				rows1 := 0
				if stripCount == 2 {
					rows1 = min(32, validCols-32)
				}

				for kStart := 0; kStart < K; kStart += kTile {
					kw := min(kTile, K-kStart)
					tileBlks := kw / blkSize
					blkStart := kStart / blkSize
					acc := kStart > 0
					isLastK := kStart+kTile >= K

					// Strip 0: dequant NVFP4 -> L1d tmpBF16 -> K2-packed k2Strip0.
					w0Ptr := unsafe.Add(wBase, uintptr(colStart*wRowStrideBytes+(kStart>>1)))
					s0Ptr := unsafe.Add(sPtr, uintptr(colStart*sRowStrideBytes+blkStart*scaleElemBytes))
					quantLUT4DequantStridedToBF16AVX512Asm(
						w0Ptr, s0Ptr, lutPtr, tmpBF16Ptr,
						rows0, wRowStrideBytes, sRowStrideBytes, tileBlks, subBlocksPerScale, int(scaleKind),
					)
					matmulavx512.PackRHSStripBFloat16K2(tmpBF16[:rows0*kw], k2Strip0[:32*kw], rows0, kw)

					lPtr := unsafe.Add(xBase, uintptr(rowStart)*lhsStrideBytes+uintptr(kStart*2))
					if stripCount == 2 {
						// Strip 1: dequant NVFP4 -> L1d tmpBF16 -> K2-packed k2Strip1.
						w1Ptr := unsafe.Add(wBase, uintptr((colStart+32)*wRowStrideBytes+(kStart>>1)))
						s1Ptr := unsafe.Add(sPtr, uintptr((colStart+32)*sRowStrideBytes+blkStart*scaleElemBytes))
						quantLUT4DequantStridedToBF16AVX512Asm(
							w1Ptr, s1Ptr, lutPtr, tmpBF16Ptr,
							rows1, wRowStrideBytes, sRowStrideBytes, tileBlks, subBlocksPerScale, int(scaleKind),
						)
						matmulavx512.PackRHSStripBFloat16K2(tmpBF16[:rows1*kw], k2Strip1[:32*kw], rows1, kw)

						if fusedBF16Store && isLastK {
							bf16Ptr := unsafe.Add(outBF16Base, uintptr(rowStart)*bf16OutStrideBytes+uintptr(colStart*2))
							matmulavx512.DirectLHS6x64ToBF16(
								lPtr, k2Strip0Ptr, k2Strip1Ptr, accumPtr, nil, bf16Ptr,
								lhsStrideBytes, outStrideBytes, bf16OutStrideBytes,
								kw, mSubCount, acc, directActMode,
							)
						} else {
							matmulavx512.DirectLHS6x64BFloat16BF16(
								lPtr, k2Strip0Ptr, k2Strip1Ptr, accumPtr,
								lhsStrideBytes, outStrideBytes,
								kw, mSubCount, acc,
							)
						}
					} else {
						matmulavx512.DirectLHS6x32BFloat16BF16(
							lPtr, k2Strip0Ptr, accumPtr,
							lhsStrideBytes, outStrideBytes,
							kw, mSubCount, acc,
						)
					}
				}

				if fusedBF16Store {
					continue
				}
				for r := range mSubCount {
					tileRow := accum[r*wCols : r*wCols+validCols]
					if biasF32 != nil {
						b := biasF32[colStart : colStart+validCols]
						for c, bv := range b {
							tileRow[c] += bv
						}
					}
					if inTileAct != nil {
						inTileAct(tileRow, tileRow)
					}
					if tilePostFn != nil {
						tilePostFn(tileRow, rowStart+r, colStart)
					} else {
						dstOff := (rowStart+r)*N + colStart
						copy(outF32[dstOff:dstOff+validCols], tileRow)
					}
				}
			}
		}

		if workers > 1 && backend != nil && backend.Scheduler != nil {
			backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, workers, runTasks)
		} else {
			runTasks(0, totalTasks)
		}
	}

	runtime.KeepAlive(xBF16)
	runtime.KeepAlive(wBytes)
	runtime.KeepAlive(lut)
	runtime.KeepAlive(outF32)
	runtime.KeepAlive(outBF16)
	return inTileAct != nil, tilePostFn != nil, true
}
