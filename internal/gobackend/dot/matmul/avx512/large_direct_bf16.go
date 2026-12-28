// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"runtime"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

//go:noescape
func avx512DirectLHS6x64BFloat16BF16Asm(
	lhsPtr, rhs0Ptr, rhs1Ptr, outPtr unsafe.Pointer,
	lhsStrideBytes, outStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
)

//go:noescape
func avx512DirectLHS6x32BFloat16BF16Asm(
	lhsPtr, rhs0Ptr, outPtr unsafe.Pointer,
	lhsStrideBytes, outStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
)

// directBF16ActMode selects an in-register activation fused into avx512DirectLHS6x64ToBF16Asm.
const (
	directBF16ActNone  uint8 = 0
	directBF16ActRelu  uint8 = 1
	directBF16ActRelu2 uint8 = 2
)

// Exported direct-LHS AVX512_BF16 building blocks for fusedops/avx512 (e.g. streaming NVFP4 prefill).
const (
	DirectBF16ActNone  = directBF16ActNone
	DirectBF16ActRelu  = directBF16ActRelu
	DirectBF16ActRelu2 = directBF16ActRelu2
)

// PackRHSStripBFloat16K2 packs a contiguous [numRows, kWidth] BFloat16 row-major strip (1 <= numRows <= 32,
// kWidth even) into a 32-column K2-packed BFloat16 RHS strip [kWidth/2, 32, 2] for DirectLHS6x64/6x32.
func PackRHSStripBFloat16K2(src, dst []bfloat16.BFloat16, numRows, kWidth int) {
	avx512PackLHSBFloat16(src, dst, 0, 0, kWidth, numRows, kWidth, 32)
}

// DirectLHS6x64BFloat16BF16 invokes the zero-pack 6x64 (with 4x64/2x64/1x64 tails) AVX512_BF16 kernel.
func DirectLHS6x64BFloat16BF16(
	lhsPtr, rhs0Ptr, rhs1Ptr, outPtr unsafe.Pointer,
	lhsStrideBytes, outStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
) {
	avx512DirectLHS6x64BFloat16BF16Asm(lhsPtr, rhs0Ptr, rhs1Ptr, outPtr, lhsStrideBytes, outStrideBytes, kWidth, numRows, accumulate)
}

// DirectLHS6x32BFloat16BF16 invokes the zero-pack 6x32 AVX512_BF16 kernel.
func DirectLHS6x32BFloat16BF16(
	lhsPtr, rhs0Ptr, outPtr unsafe.Pointer,
	lhsStrideBytes, outStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
) {
	avx512DirectLHS6x32BFloat16BF16Asm(lhsPtr, rhs0Ptr, outPtr, lhsStrideBytes, outStrideBytes, kWidth, numRows, accumulate)
}

// DirectLHS6x64ToBF16 invokes the fused-store 6x64 AVX512_BF16 kernel with optional in-register activation.
func DirectLHS6x64ToBF16(
	lhsPtr, rhs0Ptr, rhs1Ptr, accumPtr, gatePtr, bf16OutPtr unsafe.Pointer,
	lhsStrideBytes, accumStrideBytes, bf16OutStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
	actMode uint8,
) {
	avx512DirectLHS6x64ToBF16Asm(lhsPtr, rhs0Ptr, rhs1Ptr, accumPtr, gatePtr, bf16OutPtr, lhsStrideBytes, accumStrideBytes, bf16OutStrideBytes, kWidth, numRows, accumulate, actMode)
}

// directBF16FusableActMode returns (actMode, true) if epilogue can be fused directly into
// avx512DirectLHS6x64ToBF16Asm without a separate ApplyEpilogueLocalTile + Float32ToBFloat16Tile pass.
func directBF16FusableActMode(ep matmul.Epilogue[float32]) (uint8, bool) {
	if !ep.HasValueWork() {
		return directBF16ActNone, true
	}
	if ep.HasNonActivationWork() {
		return 0, false
	}
	switch ep.ActivationType {
	case compute.ActivationRelu:
		return directBF16ActRelu, true
	case compute.ActivationRelu2:
		return directBF16ActRelu2, true
	default:
		return 0, false
	}
}

//go:noescape
func avx512DirectLHS6x64ToBF16Asm(
	lhsPtr, rhs0Ptr, rhs1Ptr, accumPtr, gatePtr, bf16OutPtr unsafe.Pointer,
	lhsStrideBytes, accumStrideBytes, bf16OutStrideBytes uintptr,
	kWidth, numRows int,
	accumulate bool,
	actMode uint8,
)

// avx512DirectBF16SubK is the inner K-tile width used by the 6x64 direct-LHS kernel
// so two 32-col K2-packed RHS strips (64 * 256 * 2 = 32 KiB) stay L1d-resident across
// all rows of an M-block. Must be even so K2-packed strip offsets align to 32-bit pairs.
const avx512DirectBF16SubK = 256

// avx512DirectBF16Block describes a 32-col or 64-col N-tile within a single cached RHS
// column panel (so 64-col pairs always have contiguous strips inside the same panel).
type avx512DirectBF16Block struct {
	stripStart int
	stripCount int // 1 (32 cols -> 6x32) or 2 (64 cols -> 6x64)
	colStart   int
	validCols  int
}

func buildDirectBF16Blocks(dst []avx512DirectBF16Block, rhsCrossSize, stripsPerColPanel int) []avx512DirectBF16Block {
	totalStrips := (rhsCrossSize + 31) / 32
	for s := 0; s < totalStrips; {
		stripInPanel := s % stripsPerColPanel
		count := 1
		if s+1 < totalStrips && stripInPanel+1 < stripsPerColPanel {
			count = 2
		}
		c0 := s * 32
		vc := min(count*32, rhsCrossSize-c0)
		dst = append(dst, avx512DirectBF16Block{
			stripStart: s,
			stripCount: count,
			colStart:   c0,
			validCols:  vc,
		})
		s += count
	}
	return dst
}

// avx512DirectBF16TileMSubs selects the M sub-tiling factor for direct-LHS 6x64/6x32 prefill
// so all workers stay balanced without unnecessarily re-reading large weight matrices:
//   - If len(blocks) < workers: split M just enough to reach >= workers tasks.
//   - If len(blocks) < 3*workers and len(blocks)%workers != 0 (e.g. N=1536 -> 24 blocks on 16 cores):
//     split M into 2 halves (48 = 3*16 tasks) to eliminate the 1.5x/2x tail imbalance.
//   - Otherwise keep mSubs = 1 so every weight byte is read from DRAM exactly once.
func avx512DirectBF16TileMSubs(numBlocks, mRows, workers int) int {
	if workers <= 1 || mRows < 24 {
		return 1
	}
	if numBlocks < workers {
		return min(max(1, mRows/12), (workers+numBlocks-1)/numBlocks)
	}
	if numBlocks < 3*workers && numBlocks%workers != 0 && mRows >= 128 {
		return 2
	}
	return 1
}

// avx512LargeNTiledCachedRHSBFloat16Direct executes single-batch cached-RHS BFloat16 prefill
// directly from raw row-major [M, K] BFloat16 LHS using the 6x64 (24 ZMM accumulators) and
// 6x32 AVX512_BF16 microkernels. Eliminates PackLHS, the packedLHS buffer allocation, and
// the Step-1 barrier, while partitioning tasks with worker-affine ParallelizeChunksUpTo.
func avx512LargeNTiledCachedRHSBFloat16Direct(
	backend *gobackend.Backend,
	lhs []bfloat16.BFloat16,
	output []float32,
	lhsCrossSize, rhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	maxWorkers int,
	cachedRHSPanels [][]bfloat16.BFloat16,
	epilogue matmul.Epilogue[float32],
) bool {
	if !AVX512UseAsm || !AVX512UseBF16 || params.RHSL1KernelCols != 32 {
		return false
	}
	if lhsCrossSize <= 0 || rhsCrossSize <= 0 || contractingSize <= 0 || len(cachedRHSPanels) == 0 {
		return false
	}
	// At very large K (> 8192, e.g. K=12288 -> 24 KiB row stride), both 4 KiB L1d aliasing
	// and DTLB thrashing across raw rows offset the saved PackLHS time when N is small;
	// still allow direct 6x64 up to K=12288? Callers can control via threshold below.
	// Empirically on Zen 5 (9950X3D), direct 6x64 matches or beats packed 8x32 across
	// K <= 12288 while eliminating the 24.6 MiB packedLHS allocation and Step-1 barrier.

	stripsPerColPanel := params.RHSPanelCrossSize / 32
	if stripsPerColPanel < 1 {
		return false
	}
	var blkBuf [512]avx512DirectBF16Block
	blocks := buildDirectBF16Blocks(blkBuf[:0], rhsCrossSize, stripsPerColPanel)
	if len(blocks) == 0 {
		return false
	}
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize

	// Keep worker-private float32 accum tile <= 512 KiB (L2-resident):
	// maxBlkCols = 64 -> 512 KiB / (64 * 4) = 2048 rows.
	mBlock := (512 * 1024) / (64 * 4)
	mBlock = (mBlock / 6) * 6
	if mBlock < 60 {
		mBlock = 60
	}
	if mBlock > lhsCrossSize {
		mBlock = lhsCrossSize
	}

	mSubs := avx512DirectBF16TileMSubs(len(blocks), mBlock, maxWorkers)
	mSubRows := mBlock
	if mSubs > 1 {
		mSubRows = ((mBlock/mSubs + 5) / 6) * 6
		if mSubRows < 6 {
			mSubRows = 6
		}
		if mSubRows > mBlock {
			mSubRows = mBlock
		}
	}

	lhsBase := unsafe.Pointer(unsafe.SliceData(lhs))
	lhsStrideBytes := uintptr(contractingSize * 2)
	hasEpilogue := epilogue.HasValueWork()
	directActMode, canFuseDirectAct := directBF16FusableActMode(epilogue)
	directStore := epilogue.DirectTileStore
	directBF16Out, hasDirectBF16 := epilogue.DirectOut.([]bfloat16.BFloat16)
	var directBF16Base unsafe.Pointer
	if hasDirectBF16 && len(directBF16Out) > 0 {
		directBF16Base = unsafe.Pointer(unsafe.SliceData(directBF16Out))
	} else {
		hasDirectBF16 = false
	}
	bf16OutStrideBytes := uintptr(rhsCrossSize * 2)

	for mBase := 0; mBase < lhsCrossSize; mBase += mBlock {
		mBlockRows := min(mBlock, lhsCrossSize-mBase)
		numMSubs := (mBlockRows + mSubRows - 1) / mSubRows
		totalTasks := len(blocks) * numMSubs
		workers := min(maxWorkers, totalTasks)
		accumElems := mSubRows * 64

		// Worker-affine partitioning: each persistent worker owns contiguous N-blocks
		// (and all M-subs of the same N-block consecutively so weights stay L2/L3 hot)
		// with lock-free work stealing on stragglers.
		backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, workers, func(start, end int) {
			accumRef, accum, ok := GetBuffer[float32](backend, accumElems)
			if !ok {
				return
			}
			defer ReleaseBuffer(accumRef)
			accumPtr := unsafe.Pointer(unsafe.SliceData(accum))

			for taskIdx := start; taskIdx < end; taskIdx++ {
				bIdx := taskIdx / numMSubs
				mSubIdx := taskIdx % numMSubs
				mSubStart := mSubIdx * mSubRows
				mSubCount := min(mSubRows, mBlockRows-mSubStart)
				rowStart := mBase + mSubStart
				rowEnd := rowStart + mSubCount

				blk := blocks[bIdx]
				wCols := blk.stripCount * 32
				outStrideBytes := uintptr(wCols * 4)
				cpIdx := blk.stripStart / stripsPerColPanel
				stripInPanel := blk.stripStart % stripsPerColPanel
				fusedBF16Store := hasDirectBF16 && canFuseDirectAct && blk.stripCount == 2 && blk.validCols == 64

				for kp := range numKPanels {
					kStart := kp * params.PanelContractingSize
					kWidth := min(params.PanelContractingSize, contractingSize-kStart)
					pK := avx512BFloat16PaddedK(kWidth)
					rhsPanel := cachedRHSPanels[kp*numColPanels+cpIdx]
					rhsBase := unsafe.Pointer(unsafe.SliceData(rhsPanel))
					isLastKP := kp == numKPanels-1

					if blk.stripCount == 2 {
						r0Base := uintptr(stripInPanel * pK * 32 * 2)
						r1Base := uintptr((stripInPanel + 1) * pK * 32 * 2)
						subKStep := avx512DirectBF16SubK
						if mSubCount <= 6 {
							subKStep = kWidth
						}
						for subK := 0; subK < kWidth; subK += subKStep {
							sk := min(subKStep, kWidth-subK)
							lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr((kStart+subK)*2))
							r0Ptr := unsafe.Add(rhsBase, r0Base+uintptr(subK*32*2))
							r1Ptr := unsafe.Add(rhsBase, r1Base+uintptr(subK*32*2))
							acc := kp > 0 || subK > 0
							if fusedBF16Store && isLastKP && subK+subKStep >= kWidth {
								bf16Ptr := unsafe.Add(directBF16Base, uintptr(rowStart)*bf16OutStrideBytes+uintptr(blk.colStart*2))
								avx512DirectLHS6x64ToBF16Asm(
									lPtr, r0Ptr, r1Ptr, accumPtr, nil, bf16Ptr,
									lhsStrideBytes, outStrideBytes, bf16OutStrideBytes,
									sk, mSubCount, acc, directActMode,
								)
							} else {
								avx512DirectLHS6x64BFloat16BF16Asm(
									lPtr, r0Ptr, r1Ptr, accumPtr,
									lhsStrideBytes, outStrideBytes,
									sk, mSubCount, acc,
								)
							}
						}
					} else {
						r0Base := uintptr(stripInPanel * pK * 32 * 2)
						lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr(kStart*2))
						r0Ptr := unsafe.Add(rhsBase, r0Base)
						avx512DirectLHS6x32BFloat16BF16Asm(
							lPtr, r0Ptr, accumPtr,
							lhsStrideBytes, outStrideBytes,
							kWidth, mSubCount,
							kp > 0,
						)
					}
					runtime.KeepAlive(rhsPanel)
				}

				if fusedBF16Store {
					continue
				}
				if hasEpilogue {
					matmul.ApplyEpilogueLocalTile(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, epilogue)
				}
				if directStore != nil {
					directStore(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
				} else {
					for r := range mSubCount {
						dstOff := (rowStart+r)*rhsCrossSize + blk.colStart
						copy(output[dstOff:dstOff+blk.validCols], accum[r*wCols:r*wCols+blk.validCols])
					}
					if epilogue.TilePostStore != nil {
						epilogue.TilePostStore(output, rhsCrossSize, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
					}
				}
			}
		})
	}
	runtime.KeepAlive(lhs)
	runtime.KeepAlive(directBF16Out)
	return true
}

// avx512LargeGatedMultiBFloat16Direct executes fused gated 2-target BFloat16 MLP prefill:
//
//	out = ep0(lhs @ W0) * ep1(lhs @ W1)
//
// directly from raw row-major [M, K] BFloat16 LHS using the 6x64/6x32 AVX512_BF16 microkernels
// with worker-affine ParallelizeChunksUpTo scheduling, zero PackLHS, and L2-resident
// accum0/accum1 buffers.
func avx512LargeGatedMultiBFloat16Direct(
	backend *gobackend.Backend,
	lhs []bfloat16.BFloat16,
	lhsCrossSize, rhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	maxWorkers int,
	cachedRHS0, cachedRHS1 [][]bfloat16.BFloat16,
	ep0, ep1 matmul.Epilogue[float32],
	out []float32,
	directTileStore func(tile []float32, tileStride, rowStart, rowEnd, colStart, colEnd int),
) bool {
	if !AVX512UseAsm || !AVX512UseBF16 || params.RHSL1KernelCols != 32 {
		return false
	}
	stripsPerColPanel := params.RHSPanelCrossSize / 32
	if stripsPerColPanel < 1 {
		return false
	}
	var blkBuf [512]avx512DirectBF16Block
	blocks := buildDirectBF16Blocks(blkBuf[:0], rhsCrossSize, stripsPerColPanel)
	if len(blocks) == 0 {
		return false
	}
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize

	// Keep accum0 + accum1 <= 512 KiB L2-resident per worker (maxBlkCols = 64 -> 1024 rows).
	mBlock := (256 * 1024) / (64 * 4)
	mBlock = (mBlock / 6) * 6
	if mBlock < 60 {
		mBlock = 60
	}
	if mBlock > lhsCrossSize {
		mBlock = lhsCrossSize
	}

	mSubs := avx512DirectBF16TileMSubs(len(blocks), mBlock, maxWorkers)
	mSubRows := mBlock
	if mSubs > 1 {
		mSubRows = ((mBlock/mSubs + 5) / 6) * 6
		if mSubRows < 6 {
			mSubRows = 6
		}
		if mSubRows > mBlock {
			mSubRows = mBlock
		}
	}

	lhsBase := unsafe.Pointer(unsafe.SliceData(lhs))
	lhsStrideBytes := uintptr(contractingSize * 2)
	hasEp0 := ep0.HasValueWork()
	hasEp1 := ep1.HasValueWork()
	directBF16Out, hasDirectBF16 := ep0.DirectOut.([]bfloat16.BFloat16)
	var directBF16Base unsafe.Pointer
	if hasDirectBF16 && len(directBF16Out) > 0 {
		directBF16Base = unsafe.Pointer(unsafe.SliceData(directBF16Out))
	} else {
		hasDirectBF16 = false
	}
	bf16OutStrideBytes := uintptr(rhsCrossSize * 2)

	for mBase := 0; mBase < lhsCrossSize; mBase += mBlock {
		mBlockRows := min(mBlock, lhsCrossSize-mBase)
		numMSubs := (mBlockRows + mSubRows - 1) / mSubRows
		totalTasks := len(blocks) * numMSubs
		workers := min(maxWorkers, totalTasks)
		accumElems := mSubRows * 64

		backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, workers, func(start, end int) {
			accumRef, accumBoth, ok := GetBuffer[float32](backend, 2*accumElems)
			if !ok {
				return
			}
			defer ReleaseBuffer(accumRef)
			accum0 := accumBoth[:accumElems]
			accum1 := accumBoth[accumElems:]
			acc0Ptr := unsafe.Pointer(unsafe.SliceData(accum0))
			acc1Ptr := unsafe.Pointer(unsafe.SliceData(accum1))

			for taskIdx := start; taskIdx < end; taskIdx++ {
				bIdx := taskIdx / numMSubs
				mSubIdx := taskIdx % numMSubs
				mSubStart := mSubIdx * mSubRows
				mSubCount := min(mSubRows, mBlockRows-mSubStart)
				rowStart := mBase + mSubStart
				rowEnd := rowStart + mSubCount

				blk := blocks[bIdx]
				wCols := blk.stripCount * 32
				outStrideBytes := uintptr(wCols * 4)
				cpIdx := blk.stripStart / stripsPerColPanel
				stripInPanel := blk.stripStart % stripsPerColPanel
				fusedGatedBF16 := hasDirectBF16 && !hasEp1 && blk.stripCount == 2 && blk.validCols == 64

				for kp := range numKPanels {
					kStart := kp * params.PanelContractingSize
					kWidth := min(params.PanelContractingSize, contractingSize-kStart)
					pK := avx512BFloat16PaddedK(kWidth)
					panelIdx := kp*numColPanels + cpIdx
					rhsPanel0 := cachedRHS0[panelIdx]
					rhsPanel1 := cachedRHS1[panelIdx]
					rhs0Base := unsafe.Pointer(unsafe.SliceData(rhsPanel0))
					rhs1Base := unsafe.Pointer(unsafe.SliceData(rhsPanel1))
					isLastKP := kp == numKPanels-1

					if blk.stripCount == 2 {
						s0Off := uintptr(stripInPanel * pK * 32 * 2)
						s1Off := uintptr((stripInPanel + 1) * pK * 32 * 2)
						subKStep := avx512DirectBF16SubK
						if mSubCount <= 6 {
							subKStep = kWidth
						}
						for subK := 0; subK < kWidth; subK += subKStep {
							sk := min(subKStep, kWidth-subK)
							acc := kp > 0 || subK > 0
							lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr((kStart+subK)*2))
							subOff := uintptr(subK * 32 * 2)
							avx512DirectLHS6x64BFloat16BF16Asm(
								lPtr,
								unsafe.Add(rhs0Base, s0Off+subOff),
								unsafe.Add(rhs0Base, s1Off+subOff),
								acc0Ptr,
								lhsStrideBytes, outStrideBytes,
								sk, mSubCount, acc,
							)
							if fusedGatedBF16 && isLastKP && subK+subKStep >= kWidth {
								if hasEp0 {
									matmul.ApplyEpilogueLocalTile(accum0, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, ep0)
								}
								bf16Ptr := unsafe.Add(directBF16Base, uintptr(rowStart)*bf16OutStrideBytes+uintptr(blk.colStart*2))
								avx512DirectLHS6x64ToBF16Asm(
									lPtr,
									unsafe.Add(rhs1Base, s0Off+subOff),
									unsafe.Add(rhs1Base, s1Off+subOff),
									acc1Ptr, acc0Ptr, bf16Ptr,
									lhsStrideBytes, outStrideBytes, bf16OutStrideBytes,
									sk, mSubCount, acc, directBF16ActNone,
								)
							} else {
								avx512DirectLHS6x64BFloat16BF16Asm(
									lPtr,
									unsafe.Add(rhs1Base, s0Off+subOff),
									unsafe.Add(rhs1Base, s1Off+subOff),
									acc1Ptr,
									lhsStrideBytes, outStrideBytes,
									sk, mSubCount, acc,
								)
							}
						}
					} else {
						s0Off := uintptr(stripInPanel * pK * 32 * 2)
						acc := kp > 0
						lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr(kStart*2))
						avx512DirectLHS6x32BFloat16BF16Asm(
							lPtr, unsafe.Add(rhs0Base, s0Off), acc0Ptr,
							lhsStrideBytes, outStrideBytes,
							kWidth, mSubCount, acc,
						)
						avx512DirectLHS6x32BFloat16BF16Asm(
							lPtr, unsafe.Add(rhs1Base, s0Off), acc1Ptr,
							lhsStrideBytes, outStrideBytes,
							kWidth, mSubCount, acc,
						)
					}
					runtime.KeepAlive(rhsPanel0)
					runtime.KeepAlive(rhsPanel1)
				}

				if fusedGatedBF16 {
					continue
				}
				if hasEp0 {
					matmul.ApplyEpilogueLocalTile(accum0, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, ep0)
				}
				if hasEp1 {
					matmul.ApplyEpilogueLocalTile(accum1, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, ep1)
				}
				avx512MulInPlaceFloat32(accum0[:mSubCount*wCols], accum1[:mSubCount*wCols])
				if directTileStore != nil {
					directTileStore(accum0, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
				} else {
					for r := range mSubCount {
						dstOff := (rowStart+r)*rhsCrossSize + blk.colStart
						copy(out[dstOff:dstOff+blk.validCols], accum0[r*wCols:r*wCols+blk.validCols])
					}
				}
			}
		})
	}
	runtime.KeepAlive(lhs)
	runtime.KeepAlive(directBF16Out)
	return true
}

type directBF16MultiTask struct {
	targetIdx int
	blk       avx512DirectBF16Block
	mSubIdx   int
}

// avx512LargeMultiBFloat16Direct executes multi-target cached-RHS BFloat16 prefill (e.g. Q+K+V
// projections) directly from raw row-major [M, K] BFloat16 LHS using the 6x64/6x32 AVX512_BF16
// microkernels in a single worker-affine wave with zero PackLHS.
func avx512LargeMultiBFloat16Direct(
	backend *gobackend.Backend,
	lhs []bfloat16.BFloat16,
	lhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	maxWorkers int,
	targets []matmul.MultiRHSTarget[bfloat16.BFloat16, float32],
	cachedRHSPanels [][][]bfloat16.BFloat16,
) bool {
	if !AVX512UseAsm || !AVX512UseBF16 || params.RHSL1KernelCols != 32 || lhsCrossSize < 2 || contractingSize <= 0 {
		return false
	}
	stripsPerColPanel := params.RHSPanelCrossSize / 32
	if stripsPerColPanel < 1 {
		return false
	}
	for i := range targets {
		if len(cachedRHSPanels[i]) == 0 || targets[i].RHSCrossSize <= 0 || len(targets[i].Epilogue.Residual) > 0 {
			return false
		}
	}

	var targetBlocks [8][]avx512DirectBF16Block
	var blkStorage [512]avx512DirectBF16Block
	usedBlks := 0
	totalBlocks := 0
	for tIdx := range targets {
		if tIdx >= len(targetBlocks) {
			return false
		}
		var b []avx512DirectBF16Block
		if usedBlks < len(blkStorage) {
			b = buildDirectBF16Blocks(blkStorage[usedBlks:usedBlks], targets[tIdx].RHSCrossSize, stripsPerColPanel)
			usedBlks += len(b)
		} else {
			b = buildDirectBF16Blocks(nil, targets[tIdx].RHSCrossSize, stripsPerColPanel)
		}
		targetBlocks[tIdx] = b
		totalBlocks += len(b)
	}
	if totalBlocks == 0 {
		return false
	}

	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	mBlock := (512 * 1024) / (64 * 4)
	mBlock = (mBlock / 6) * 6
	if mBlock < 60 {
		mBlock = 60
	}
	if mBlock > lhsCrossSize {
		mBlock = lhsCrossSize
	}

	mSubs := avx512DirectBF16TileMSubs(totalBlocks, mBlock, maxWorkers)
	mSubRows := mBlock
	if mSubs > 1 {
		mSubRows = ((mBlock/mSubs + 5) / 6) * 6
		if mSubRows < 6 {
			mSubRows = 6
		}
		if mSubRows > mBlock {
			mSubRows = mBlock
		}
	}

	lhsBase := unsafe.Pointer(unsafe.SliceData(lhs))
	lhsStrideBytes := uintptr(contractingSize * 2)

	var tasksBuf [512]directBF16MultiTask
	for mBase := 0; mBase < lhsCrossSize; mBase += mBlock {
		mBlockRows := min(mBlock, lhsCrossSize-mBase)
		numMSubs := (mBlockRows + mSubRows - 1) / mSubRows
		tasks := tasksBuf[:0]
		for tIdx := range targets {
			for _, blk := range targetBlocks[tIdx] {
				for mi := range numMSubs {
					tasks = append(tasks, directBF16MultiTask{
						targetIdx: tIdx,
						blk:       blk,
						mSubIdx:   mi,
					})
				}
			}
		}
		totalTasks := len(tasks)
		workers := min(maxWorkers, totalTasks)
		accumElems := mSubRows * 64

		backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, workers, func(start, end int) {
			accumRef, accum, ok := GetBuffer[float32](backend, accumElems)
			if !ok {
				return
			}
			defer ReleaseBuffer(accumRef)
			accumPtr := unsafe.Pointer(unsafe.SliceData(accum))

			for taskIdx := start; taskIdx < end; taskIdx++ {
				task := tasks[taskIdx]
				t := &targets[task.targetIdx]
				panels := cachedRHSPanels[task.targetIdx]
				numColPanels := (t.RHSCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
				blk := task.blk
				mSubStart := task.mSubIdx * mSubRows
				mSubCount := min(mSubRows, mBlockRows-mSubStart)
				rowStart := mBase + mSubStart
				rowEnd := rowStart + mSubCount

				wCols := blk.stripCount * 32
				outStrideBytes := uintptr(wCols * 4)
				cpIdx := blk.stripStart / stripsPerColPanel
				stripInPanel := blk.stripStart % stripsPerColPanel
				hasValEp := t.Epilogue.HasValueWork()
				directActMode, canFuseDirectAct := directBF16FusableActMode(t.Epilogue)
				directBF16Out, hasDirectBF16 := t.Epilogue.DirectOut.([]bfloat16.BFloat16)
				fusedBF16Store := hasDirectBF16 && len(directBF16Out) > 0 && canFuseDirectAct && blk.stripCount == 2 && blk.validCols == 64

				for kp := range numKPanels {
					kStart := kp * params.PanelContractingSize
					kWidth := min(params.PanelContractingSize, contractingSize-kStart)
					pK := avx512BFloat16PaddedK(kWidth)
					rhsPanel := panels[kp*numColPanels+cpIdx]
					rhsBase := unsafe.Pointer(unsafe.SliceData(rhsPanel))
					isLastKP := kp == numKPanels-1

					if blk.stripCount == 2 {
						r0Base := uintptr(stripInPanel * pK * 32 * 2)
						r1Base := uintptr((stripInPanel + 1) * pK * 32 * 2)
						subKStep := avx512DirectBF16SubK
						if mSubCount <= 6 {
							subKStep = kWidth
						}
						for subK := 0; subK < kWidth; subK += subKStep {
							sk := min(subKStep, kWidth-subK)
							lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr((kStart+subK)*2))
							acc := kp > 0 || subK > 0
							if fusedBF16Store && isLastKP && subK+subKStep >= kWidth {
								bf16Stride := uintptr(t.RHSCrossSize * 2)
								bf16Ptr := unsafe.Add(unsafe.Pointer(unsafe.SliceData(directBF16Out)), uintptr(rowStart)*bf16Stride+uintptr(blk.colStart*2))
								avx512DirectLHS6x64ToBF16Asm(
									lPtr,
									unsafe.Add(rhsBase, r0Base+uintptr(subK*32*2)),
									unsafe.Add(rhsBase, r1Base+uintptr(subK*32*2)),
									accumPtr, nil, bf16Ptr,
									lhsStrideBytes, outStrideBytes, bf16Stride,
									sk, mSubCount, acc, directActMode,
								)
							} else {
								avx512DirectLHS6x64BFloat16BF16Asm(
									lPtr,
									unsafe.Add(rhsBase, r0Base+uintptr(subK*32*2)),
									unsafe.Add(rhsBase, r1Base+uintptr(subK*32*2)),
									accumPtr,
									lhsStrideBytes, outStrideBytes,
									sk, mSubCount, acc,
								)
							}
						}
					} else {
						r0Base := uintptr(stripInPanel * pK * 32 * 2)
						lPtr := unsafe.Add(lhsBase, uintptr(rowStart)*lhsStrideBytes+uintptr(kStart*2))
						avx512DirectLHS6x32BFloat16BF16Asm(
							lPtr, unsafe.Add(rhsBase, r0Base), accumPtr,
							lhsStrideBytes, outStrideBytes,
							kWidth, mSubCount,
							kp > 0,
						)
					}
					runtime.KeepAlive(rhsPanel)
				}

				if fusedBF16Store {
					runtime.KeepAlive(directBF16Out)
					continue
				}
				if hasValEp {
					matmul.ApplyEpilogueLocalTile(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, t.Epilogue)
				}
				if t.Epilogue.DirectTileStore != nil {
					t.Epilogue.DirectTileStore(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
				} else {
					for r := range mSubCount {
						dstOff := (rowStart+r)*t.RHSCrossSize + blk.colStart
						copy(t.Output[dstOff:dstOff+blk.validCols], accum[r*wCols:r*wCols+blk.validCols])
					}
					if t.Epilogue.TilePostStore != nil {
						t.Epilogue.TilePostStore(t.Output, t.RHSCrossSize, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
					}
				}
			}
		})
	}
	runtime.KeepAlive(lhs)
	return true
}
