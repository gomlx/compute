// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"unsafe"

	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512BF16Allowed {
		gobackend.SetSDPABFloat16ArchDispatcher(gobackend.PriorityArch+1, DispatchSDPABFloat16AVX512)
	}
}

//go:noescape
func sdpaQKT4RowsBFloat16BF16Asm(
	qRow0, qRow1, qRow2, qRow3 unsafe.Pointer,
	kPtr unsafe.Pointer,
	kvByteStride, blockKVLen, headDim int,
	sRow0, sRow1, sRow2, sRow3 unsafe.Pointer,
)

//go:noescape
func sdpaQKT1RowBFloat16BF16Asm(
	qRow0, kPtr unsafe.Pointer,
	kvByteStride, blockKVLen, headDim int,
	sRow0 unsafe.Pointer,
)

//go:noescape
func sdpaF32ToBF16RowAVX512Asm(
	srcF32, dstBF16 unsafe.Pointer,
	n int,
)

//go:noescape
func sdpaValueAccum4RowsBFloat16BF16Asm(
	sRow0, sRow1, sRow2, sRow3 unsafe.Pointer,
	vPtr unsafe.Pointer,
	blockKVLen, kvByteStride, headDim int,
	outRow0, outRow1, outRow2, outRow3 unsafe.Pointer,
)

//go:noescape
func sdpaValueAccum1RowBFloat16BF16Asm(
	sRow0, vPtr unsafe.Pointer,
	blockKVLen, kvByteStride, headDim int,
	outRow0 unsafe.Pointer,
)

// DispatchSDPABFloat16AVX512 executes Scaled Dot-Product Attention natively on BFloat16 Q/K/V/output
// tensors using AVX512_BF16 VDPBF16PS for both Q@K^T and P@V with zero Float32 Q/K/V/output copies.
// Requires headDim >= 32 and headDim % 32 == 0; returns false otherwise so caller falls back.
func DispatchSDPABFloat16AVX512(
	q, k, v, output []bfloat16.BFloat16,
	qOff, kvOff, qSeqStride, kvSeqStride, qGroupStride int,
	additiveMask []float32,
	booleanMask []bool,
	maskGroupStride int,
	additiveBias []float32,
	biasGroupStride int,
	scoresScratch []float32,
	groupSize, qStart, qEnd, kvLen, headDim int,
	scale float32, causal bool,
	qLimit, kvLimit int,
) bool {
	if !gobackend.IsAVX512BF16Allowed || headDim < 32 || headDim%32 != 0 {
		return false
	}

	kvLenUnmaskedBase := min(kvLen, kvLimit)
	qValidEnd := min(qEnd, qLimit)
	qValidCount := max(0, qValidEnd-qStart)

	// Layout inside scoresScratch ([]float32):
	//   [0 : 4*scoresStride]             -> 4 Float32 score/prob rows
	//   [4*scoresStride : 6*scoresStride] -> 4 BFloat16 prob rows (reinterpreted as []bfloat16.BFloat16, stride = scoresStride BF16s)
	scoresStride := (kvLenUnmaskedBase + 31) &^ 15
	canBatchGQAHeads := groupSize > 1 && kvLenUnmaskedBase > 0 &&
		maskGroupStride == 0 && biasGroupStride == 0 &&
		(qValidCount == 1 || (groupSize >= 4 && qValidCount > 0 && qValidCount%4 != 0))
	needScratch := 6 * scoresStride
	if qValidCount <= 1 && !canBatchGQAHeads {
		needScratch = 2 * scoresStride
	}
	if len(scoresScratch) < needScratch {
		scoresScratch = make([]float32, needScratch)
	}
	var bf16Scratch []bfloat16.BFloat16
	if scoresStride > 0 {
		bfBase := 4 * scoresStride
		bfElems := 4 * scoresStride
		if qValidCount <= 1 && !canBatchGQAHeads {
			bfBase = scoresStride
			bfElems = scoresStride
		}
		bf16Scratch = unsafe.Slice((*bfloat16.BFloat16)(unsafe.Pointer(&scoresScratch[bfBase])), bfElems)
	}

	maskSeqStride, biasSeqStride := sdpaMaskBiasSeqStrides(additiveMask, booleanMask, maskGroupStride, additiveBias, biasGroupStride, kvLen)

	if canBatchGQAHeads {
		for gIdx := 0; gIdx < groupSize; {
			activeHeads := min(4, groupSize-gIdx)
			for qIdx := qStart; qIdx < qValidEnd; qIdx++ {
				rowKVLim := kvLenUnmaskedBase
				if causal && qIdx+1 < rowKVLim {
					rowKVLim = qIdx + 1
				}
				sdpaAVX512BlockBFloat16(
					q, k, v, output,
					0, activeHeads,
					qOff+gIdx*qGroupStride+qIdx*qSeqStride, kvOff, qGroupStride, kvSeqStride,
					additiveMask, booleanMask, qIdx*maskSeqStride, 0,
					additiveBias, qIdx*biasSeqStride, 0,
					scoresScratch, bf16Scratch, scoresStride,
					rowKVLim, headDim, scale, false,
				)
			}
			gIdx += activeHeads
		}
		for gIdx := range groupSize {
			gQOff := qOff + gIdx*qGroupStride
			for qIdx := qValidEnd; qIdx < qEnd; qIdx++ {
				outBase := gQOff + qIdx*qSeqStride
				clear(output[outBase : outBase+headDim])
			}
		}
		return true
	}

	for gIdx := range groupSize {
		gQOff := qOff + gIdx*qGroupStride
		gMaskOff := gIdx * maskGroupStride
		gBiasOff := gIdx * biasGroupStride

		qIdx := qStart
		if kvLenUnmaskedBase > 0 {
			for qIdx < qValidEnd {
				activeRows := min(4, qValidEnd-qIdx)
				sdpaAVX512BlockBFloat16(
					q, k, v, output,
					qIdx, activeRows,
					gQOff+qIdx*qSeqStride, kvOff, qSeqStride, kvSeqStride,
					additiveMask, booleanMask, gMaskOff+qIdx*maskSeqStride, maskSeqStride,
					additiveBias, gBiasOff+qIdx*biasSeqStride, biasSeqStride,
					scoresScratch, bf16Scratch, scoresStride,
					kvLenUnmaskedBase, headDim, scale, causal,
				)
				qIdx += activeRows
			}
		}
		for ; qIdx < qEnd; qIdx++ {
			outBase := gQOff + qIdx*qSeqStride
			clear(output[outBase : outBase+headDim])
		}
	}
	return true
}

func sdpaAVX512BlockBFloat16(
	q, k, v, output []bfloat16.BFloat16,
	qIdx, activeRows int,
	qBase, kvOff, qSeqStride, kvSeqStride int,
	additiveMask []float32, booleanMask []bool, maskIdxBase, maskSeqStride int,
	additiveBias []float32, biasIdxBase, biasSeqStride int,
	scoresScratch []float32, bf16Scratch []bfloat16.BFloat16, scoresStride int,
	kvLenUnmaskedBase, headDim int,
	scale float32, causal bool,
) {
	kvStart, kvEnd := sdpaActiveKVRangeForBlock(qIdx, activeRows, kvLenUnmaskedBase, causal, booleanMask, maskIdxBase, maskSeqStride)
	blockKVLen := kvEnd - kvStart
	if blockKVLen <= 0 {
		for r := range activeRows {
			clear(output[qBase+r*qSeqStride : qBase+r*qSeqStride+headDim])
		}
		return
	}

	kvByteStride := kvSeqStride * 2
	kPtr := unsafe.Pointer(&k[kvOff+kvStart*kvSeqStride])
	vPtr := unsafe.Pointer(&v[kvOff+kvStart*kvSeqStride])
	maskIdxBase += kvStart
	biasIdxBase += kvStart

	if activeRows == 1 {
		qRow0 := unsafe.Pointer(&q[qBase])
		sRow0 := unsafe.Pointer(&scoresScratch[0])
		sdpaQKT1RowBFloat16BF16Asm(qRow0, kPtr, kvByteStride, blockKVLen, headDim, sRow0)

		var addMaskPtr, addBiasPtr, boolMaskPtr unsafe.Pointer
		if len(additiveMask) > 0 {
			addMaskPtr = unsafe.Pointer(&additiveMask[maskIdxBase])
		}
		if len(additiveBias) > 0 {
			addBiasPtr = unsafe.Pointer(&additiveBias[biasIdxBase])
		}
		if len(booleanMask) > 0 {
			boolMaskRow := booleanMask[maskIdxBase : maskIdxBase+blockKVLen]
			if !isAllTrueBoolMask(boolMaskRow) {
				boolMaskPtr = unsafe.Pointer(&boolMaskRow[0])
			}
		}

		if sdpaScaleMaskSoftmaxRowAVX512Asm(sRow0, addMaskPtr, addBiasPtr, boolMaskPtr, blockKVLen, scale) == 0 {
			clear(output[qBase : qBase+headDim])
			return
		}
		sBF0 := unsafe.Pointer(&bf16Scratch[0])
		sdpaF32ToBF16RowAVX512Asm(sRow0, sBF0, blockKVLen)
		sdpaValueAccum1RowBFloat16BF16Asm(sBF0, vPtr, blockKVLen, kvByteStride, headDim, unsafe.Pointer(&output[qBase]))
		return
	}

	// Stage 1: Q[activeRows, headDim] @ K[blockKVLen, headDim]^T -> scoresScratch[activeRows, scoresStride]
	qRow0 := unsafe.Pointer(&q[qBase+0*qSeqStride])
	qRow1 := qRow0
	qRow2 := qRow0
	qRow3 := qRow0
	if activeRows >= 2 {
		qRow1 = unsafe.Pointer(&q[qBase+1*qSeqStride])
	}
	if activeRows >= 3 {
		qRow2 = unsafe.Pointer(&q[qBase+2*qSeqStride])
	}
	if activeRows >= 4 {
		qRow3 = unsafe.Pointer(&q[qBase+3*qSeqStride])
	}

	sRow0 := unsafe.Pointer(&scoresScratch[0*scoresStride])
	sRow1 := unsafe.Pointer(&scoresScratch[1*scoresStride])
	sRow2 := unsafe.Pointer(&scoresScratch[2*scoresStride])
	sRow3 := unsafe.Pointer(&scoresScratch[3*scoresStride])

	sdpaQKT4RowsBFloat16BF16Asm(
		qRow0, qRow1, qRow2, qRow3,
		kPtr,
		kvByteStride, blockKVLen, headDim,
		sRow0, sRow1, sRow2, sRow3,
	)

	// Stage 2: Fused Scale + Mask/Bias + Softmax + F32->BF16 prob packing
	anyActiveRow := false
	for r := range activeRows {
		rowKVLen := blockKVLen
		if causal {
			if causalSpan := qIdx + r + 1 - kvStart; causalSpan < rowKVLen {
				rowKVLen = causalSpan
			}
		}
		var boolMaskPtr unsafe.Pointer
		if len(booleanMask) > 0 && rowKVLen > 0 {
			mStart := maskIdxBase + r*maskSeqStride
			boolMaskRow := booleanMask[mStart : mStart+rowKVLen]
			rowKVLen = lastTrueBoolEnd(boolMaskRow, 0, rowKVLen)
			if rowKVLen > 0 {
				boolMaskRow = boolMaskRow[:rowKVLen]
				if !isAllTrueBoolMask(boolMaskRow) {
					boolMaskPtr = unsafe.Pointer(&boolMaskRow[0])
				}
			}
		}
		rowOff := r * scoresStride
		if rowKVLen <= 0 {
			padLen := (blockKVLen + 1) &^ 1
			clear(bf16Scratch[rowOff : rowOff+padLen])
			continue
		}
		var addMaskPtr, addBiasPtr unsafe.Pointer
		if len(additiveMask) > 0 {
			addMaskPtr = unsafe.Pointer(&additiveMask[maskIdxBase+r*maskSeqStride])
		}
		if len(additiveBias) > 0 {
			addBiasPtr = unsafe.Pointer(&additiveBias[biasIdxBase+r*biasSeqStride])
		}
		if sdpaScaleMaskSoftmaxRowAVX512Asm(
			unsafe.Pointer(&scoresScratch[rowOff]),
			addMaskPtr, addBiasPtr, boolMaskPtr,
			rowKVLen, scale,
		) != 0 {
			anyActiveRow = true
		}
		sdpaF32ToBF16RowAVX512Asm(
			unsafe.Pointer(&scoresScratch[rowOff]),
			unsafe.Pointer(&bf16Scratch[rowOff]),
			rowKVLen,
		)
		padLen := (blockKVLen + 1) &^ 1
		if rowKVLen < padLen {
			clear(bf16Scratch[rowOff+rowKVLen : rowOff+padLen])
		}
	}

	if !anyActiveRow {
		for r := range activeRows {
			clear(output[qBase+r*qSeqStride : qBase+r*qSeqStride+headDim])
		}
		return
	}

	// Stage 3: ProbsBF16[activeRows, blockKVLen] @ VBF16[blockKVLen, headDim] -> outputBF16[activeRows, headDim]
	sBF0 := unsafe.Pointer(&bf16Scratch[0*scoresStride])
	sBF1 := unsafe.Pointer(&bf16Scratch[1*scoresStride])
	sBF2 := sBF0
	sBF3 := sBF0
	if activeRows >= 3 {
		sBF2 = unsafe.Pointer(&bf16Scratch[2*scoresStride])
	}
	if activeRows >= 4 {
		sBF3 = unsafe.Pointer(&bf16Scratch[3*scoresStride])
	}

	outRow0 := unsafe.Pointer(&output[qBase+0*qSeqStride])
	outRow1 := unsafe.Pointer(&output[qBase+1*qSeqStride])
	if activeRows == 4 {
		outRow2 := unsafe.Pointer(&output[qBase+2*qSeqStride])
		outRow3 := unsafe.Pointer(&output[qBase+3*qSeqStride])
		sdpaValueAccum4RowsBFloat16BF16Asm(
			sBF0, sBF1, sBF2, sBF3,
			vPtr,
			blockKVLen, kvByteStride, headDim,
			outRow0, outRow1, outRow2, outRow3,
		)
		return
	}

	var dummyStack [512]bfloat16.BFloat16
	var dummySlice []bfloat16.BFloat16
	if headDim <= len(dummyStack) {
		dummySlice = dummyStack[:headDim]
	} else {
		dummySlice = make([]bfloat16.BFloat16, headDim)
	}
	dummyPtr := unsafe.Pointer(&dummySlice[0])
	outRow2 := dummyPtr
	outRow3 := dummyPtr
	if activeRows >= 3 {
		outRow2 = unsafe.Pointer(&output[qBase+2*qSeqStride])
	}
	sdpaValueAccum4RowsBFloat16BF16Asm(
		sBF0, sBF1, sBF2, sBF3,
		vPtr,
		blockKVLen, kvByteStride, headDim,
		outRow0, outRow1, outRow2, outRow3,
	)
}
