// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"math"
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/fastmath"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		gobackend.SetSDPAArchDispatcher(gobackend.PriorityArch+1, DispatchSDPAAVX512)
		gobackend.SetSDPADecodeSplitBlockArchDispatcher(gobackend.PriorityArch+1, DispatchSDPADecodeSplitBlockAVX512)
	}
}

//go:noescape
func sdpaQKT4RowsAVX512Asm(
	qRow0, qRow1, qRow2, qRow3 unsafe.Pointer,
	kPtr unsafe.Pointer,
	kvByteStride, blockKVLen, headDim int,
	sRow0, sRow1, sRow2, sRow3 unsafe.Pointer,
)

//go:noescape
func sdpaQKT1RowAVX512Asm(
	qRow0, kPtr unsafe.Pointer,
	kvByteStride, blockKVLen, headDim int,
	sRow0 unsafe.Pointer,
)

//go:noescape
func sdpaScaleMaskSoftmaxRowAVX512Asm(
	scoresPtr, addMaskPtr, addBiasPtr, boolMaskPtr unsafe.Pointer,
	rowKVLen int,
	scale float32,
) int

//go:noescape
func sdpaValueAccum4RowsAVX512Asm(
	sRow0, sRow1, sRow2, sRow3 unsafe.Pointer,
	vPtr unsafe.Pointer,
	blockKVLen, kvByteStride, headDim int,
	outRow0, outRow1, outRow2, outRow3 unsafe.Pointer,
)

//go:noescape
func sdpaValueAccum1RowAVX512Asm(
	sRow0, vPtr unsafe.Pointer,
	blockKVLen, kvByteStride, headDim int,
	outRow0 unsafe.Pointer,
)

//go:noescape
func sdpaQueriesDim32NoMaskAVX512Asm(
	qPtr, kPtr, vPtr, outPtr, scoresPtr unsafe.Pointer,
	qByteStride, kvByteStride, numQueries, kvLen, qStart, causalInt int,
	scale float32,
)

func sdpaMaskBiasSeqStrides(additiveMask []float32, booleanMask []bool, maskGroupStride int, additiveBias []float32, biasGroupStride, kvLen int) (maskSeqStride, biasSeqStride int) {
	maskSeqStride = kvLen
	if maskLen := max(len(additiveMask), len(booleanMask)); maskLen == 0 || maskGroupStride == kvLen || (maskGroupStride == 0 && maskLen == kvLen) {
		maskSeqStride = 0
	}
	biasSeqStride = kvLen
	if len(additiveBias) == 0 || biasGroupStride == kvLen || (biasGroupStride == 0 && len(additiveBias) == kvLen) {
		biasSeqStride = 0
	}
	return maskSeqStride, biasSeqStride
}

// firstTrueBoolIdx scans b[0:limit] 8 bytes at a time and returns the index of the first
// true element, or limit if all elements are false.
func firstTrueBoolIdx(b []bool, limit int) int {
	i := 0
	if limit >= 8 {
		ptr := unsafe.Pointer(&b[0])
		for ; i+8 <= limit; i += 8 {
			if *(*uint64)(unsafe.Add(ptr, i)) != 0 {
				break
			}
		}
	}
	for ; i < limit; i++ {
		if b[i] {
			return i
		}
	}
	return limit
}

// lastTrueBoolEnd scans b[start:limit] backwards 8 bytes at a time and returns the highest
// true index + 1, or start if all elements in [start, limit) are false.
func lastTrueBoolEnd(b []bool, start, limit int) int {
	if limit <= start {
		return start
	}
	i := limit
	if i-start >= 8 {
		ptr := unsafe.Pointer(&b[0])
		for i-8 >= start {
			if *(*uint64)(unsafe.Add(ptr, i-8)) != 0 {
				break
			}
			i -= 8
		}
	}
	for i > start {
		if b[i-1] {
			return i
		}
		i--
	}
	return start
}

// sdpaActiveKVRangeForBlock returns [kvStart, kvEnd) covering all unmasked key positions
// across activeRows query rows starting at qIdx, accounting for both causal masking and
// booleanMask (trimming both leading sliding-window false prefixes and trailing causal false suffixes).
func sdpaActiveKVRangeForBlock(
	qIdx, activeRows, kvLenUnmaskedBase int,
	causal bool,
	booleanMask []bool,
	maskIdxBase, maskSeqStride int,
) (kvStart, kvEnd int) {
	limit := kvLenUnmaskedBase
	if causal && qIdx+activeRows < limit {
		limit = qIdx + activeRows
	}
	if limit <= 0 {
		return 0, 0
	}
	if len(booleanMask) == 0 {
		return 0, limit
	}
	if maskSeqStride == 0 {
		row := booleanMask[maskIdxBase : maskIdxBase+limit]
		s := firstTrueBoolIdx(row, limit)
		if s >= limit {
			return 0, 0
		}
		e := lastTrueBoolEnd(row, s, limit)
		return s, e
	}
	minStart := limit
	maxEnd := 0
	for r := range activeRows {
		rowLim := limit
		if causal && qIdx+r+1 < rowLim {
			rowLim = qIdx + r + 1
		}
		if rowLim <= 0 {
			continue
		}
		mStart := maskIdxBase + r*maskSeqStride
		row := booleanMask[mStart : mStart+rowLim]
		if minStart > 0 {
			searchEnd := min(rowLim, minStart)
			if s := firstTrueBoolIdx(row, searchEnd); s < minStart {
				minStart = s
			}
		}
		if rowLim > maxEnd {
			if e := lastTrueBoolEnd(row, maxEnd, rowLim); e > maxEnd {
				maxEnd = e
			}
		}
	}
	if maxEnd <= minStart {
		return 0, 0
	}
	return minStart, maxEnd
}

// isAllTrueBoolMask checks if all elements of b are true using 8-byte uint64 loads.
func isAllTrueBoolMask(b []bool) bool {
	n := len(b)
	i := 0
	if n >= 8 {
		ptr := unsafe.Pointer(&b[0])
		for ; i+8 <= n; i += 8 {
			if *(*uint64)(unsafe.Add(ptr, i)) != 0x0101010101010101 {
				return false
			}
		}
	}
	for ; i < n; i++ {
		if !b[i] {
			return false
		}
	}
	return true
}

// DispatchSDPAAVX512 executes scaled dot-product attention using handwritten AVX-512 assembly microkernels:
//   - 4-query-row batched Q @ K^T (sdpaQKT4RowsAVX512Asm), fused Scale + Mask/Bias + Softmax
//     (sdpaScaleMaskSoftmaxRowAVX512Asm), and 4-query-row batched P @ V (sdpaValueAccum4RowsAVX512Asm)
//   - 1-query-row assembly fast path (sdpaQKT1RowAVX512Asm + sdpaValueAccum1RowAVX512Asm) for single-row
//     decoding or remainder query rows.
func DispatchSDPAAVX512(
	q, k, v, output []float32,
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
	if !gobackend.IsAVX512Allowed || headDim <= 0 {
		return false
	}

	kvLenUnmaskedBase := min(kvLen, kvLimit)
	qValidEnd := min(qEnd, qLimit)
	qValidCount := max(0, qValidEnd-qStart)

	// Fast fused 1-row-at-a-time kernel for tiny query counts (1..2) when headDim == 32 and unmasked.
	if headDim == 32 && qValidCount <= 2 && len(booleanMask) == 0 && len(additiveMask) == 0 && len(additiveBias) == 0 {
		if len(scoresScratch) < kvLen+16 {
			scoresScratch = make([]float32, kvLen+16)
		}
		causalInt := 0
		if causal {
			causalInt = 1
		}
		for gIdx := range groupSize {
			gQOff := qOff + gIdx*qGroupStride
			activeQEnd := qValidEnd
			if activeQEnd > qStart && kvLenUnmaskedBase > 0 {
				numQ := activeQEnd - qStart
				qBase := gQOff + qStart*qSeqStride
				sdpaQueriesDim32NoMaskAVX512Asm(
					unsafe.Pointer(&q[qBase]),
					unsafe.Pointer(&k[kvOff]),
					unsafe.Pointer(&v[kvOff]),
					unsafe.Pointer(&output[qBase]),
					unsafe.Pointer(&scoresScratch[0]),
					qSeqStride*4,
					kvSeqStride*4,
					numQ,
					kvLenUnmaskedBase,
					qStart,
					causalInt,
					scale,
				)
			} else {
				activeQEnd = qStart
			}
			for qIdx := max(qStart, activeQEnd); qIdx < qEnd; qIdx++ {
				outBase := gQOff + qIdx*qSeqStride
				clear(output[outBase : outBase+32])
			}
		}
		return true
	}

	// Each row in scoresScratch needs at least kvLenUnmaskedBase + 16 floats so AVX-512 softmax
	// can pad 16 -Inf lanes at scores[rowKVLen : rowKVLen+16] without overwriting the next row.
	scoresStride := (kvLenUnmaskedBase + 31) &^ 15
	// GQA head batching: when multiple query heads share the same K/V head with a head-invariant
	// mask/bias and either qValidCount == 1 (LLM decode) or qValidCount%4 != 0 with groupSize >= 4
	// (e.g. speculative verification S=5), batch up to 4 query heads per query position through
	// the 4-row Q@K^T and P@V microkernels so zero 1-row remainder passes are needed.
	canBatchGQAHeads := groupSize > 1 && kvLenUnmaskedBase > 0 &&
		maskGroupStride == 0 && biasGroupStride == 0 &&
		(qValidCount == 1 || (groupSize >= 4 && qValidCount > 0 && qValidCount%4 != 0))
	needScratch := 4 * scoresStride
	if qValidCount <= 1 && !canBatchGQAHeads {
		needScratch = scoresStride
	}
	if len(scoresScratch) < needScratch {
		scoresScratch = make([]float32, needScratch)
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
				sdpaAVX512BlockFloat32(
					q, k, v, output,
					0, activeHeads,
					qOff+gIdx*qGroupStride+qIdx*qSeqStride, kvOff, qGroupStride, kvSeqStride,
					additiveMask, booleanMask, qIdx*maskSeqStride, 0,
					additiveBias, qIdx*biasSeqStride, 0,
					scoresScratch, scoresStride,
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
				sdpaAVX512BlockFloat32(
					q, k, v, output,
					qIdx, activeRows,
					gQOff+qIdx*qSeqStride, kvOff, qSeqStride, kvSeqStride,
					additiveMask, booleanMask, gMaskOff+qIdx*maskSeqStride, maskSeqStride,
					additiveBias, gBiasOff+qIdx*biasSeqStride, biasSeqStride,
					scoresScratch, scoresStride,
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

func sdpaAVX512BlockFloat32(
	q, k, v, output []float32,
	qIdx, activeRows int,
	qBase, kvOff, qSeqStride, kvSeqStride int,
	additiveMask []float32, booleanMask []bool, maskIdxBase, maskSeqStride int,
	additiveBias []float32, biasIdxBase, biasSeqStride int,
	scoresScratch []float32, scoresStride int,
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

	kvByteStride := kvSeqStride * 4
	kPtr := unsafe.Pointer(&k[kvOff+kvStart*kvSeqStride])
	vPtr := unsafe.Pointer(&v[kvOff+kvStart*kvSeqStride])
	maskIdxBase += kvStart
	biasIdxBase += kvStart

	// Fast 1-query-row path (avoids computing 3 dummy rows when activeRows == 1):
	if activeRows == 1 {
		qRow0 := unsafe.Pointer(&q[qBase])
		sRow0 := unsafe.Pointer(&scoresScratch[0])
		sdpaQKT1RowAVX512Asm(qRow0, kPtr, kvByteStride, blockKVLen, headDim, sRow0)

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
		outRow0 := unsafe.Pointer(&output[qBase])
		sdpaValueAccum1RowAVX512Asm(sRow0, vPtr, blockKVLen, kvByteStride, headDim, outRow0)
		return
	}

	// 1. Stage 1: Q[activeRows, headDim] @ K[blockKVLen, headDim]^T -> scoresScratch[activeRows, scoresStride]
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

	sdpaQKT4RowsAVX512Asm(
		qRow0, qRow1, qRow2, qRow3,
		kPtr,
		kvByteStride, blockKVLen, headDim,
		sRow0, sRow1, sRow2, sRow3,
	)

	// 2. Stage 2: Fused Scale + Mask/Bias + Softmax on each of the activeRows score rows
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
			clear(scoresScratch[rowOff : rowOff+blockKVLen])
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
		if rowKVLen < blockKVLen {
			clear(scoresScratch[rowOff+rowKVLen : rowOff+blockKVLen])
		}
	}

	if !anyActiveRow {
		for r := range activeRows {
			clear(output[qBase+r*qSeqStride : qBase+r*qSeqStride+headDim])
		}
		return
	}

	// 3. Stage 3: Probs[activeRows, blockKVLen] @ V[blockKVLen, headDim] -> output[activeRows, headDim]
	outRow0 := unsafe.Pointer(&output[qBase+0*qSeqStride])
	outRow1 := unsafe.Pointer(&output[qBase+1*qSeqStride])
	if activeRows == 4 {
		outRow2 := unsafe.Pointer(&output[qBase+2*qSeqStride])
		outRow3 := unsafe.Pointer(&output[qBase+3*qSeqStride])
		sdpaValueAccum4RowsAVX512Asm(
			sRow0, sRow1, sRow2, sRow3,
			vPtr,
			blockKVLen, kvByteStride, headDim,
			outRow0, outRow1, outRow2, outRow3,
		)
		return
	}

	// Partial block (activeRows == 2 or 3): route unused output rows to a dummy buffer.
	var dummyStack [256]float32
	var dummySlice []float32
	if headDim <= len(dummyStack) {
		dummySlice = dummyStack[:headDim]
	} else {
		dummySlice = make([]float32, headDim)
	}
	dummyPtr := unsafe.Pointer(&dummySlice[0])
	outRow2 := dummyPtr
	outRow3 := dummyPtr
	if activeRows >= 3 {
		outRow2 = unsafe.Pointer(&output[qBase+2*qSeqStride])
	}
	sdpaValueAccum4RowsAVX512Asm(
		sRow0, sRow1, sRow2, sRow3,
		vPtr,
		blockKVLen, kvByteStride, headDim,
		outRow0, outRow1, outRow2, outRow3,
	)
}

func reduceSumFloat32x16(v archsimd.Float32x16) float32 {
	s8 := v.GetLo().Add(v.GetHi())
	s4 := s8.GetLo().Add(s8.GetHi())
	var buf [4]float32
	s4.StoreArray(&buf)
	return (buf[0] + buf[1]) + (buf[2] + buf[3])
}

// sdpaScaleExpSumRowAVX512 scales scores[0:n] by scale, finds rowMax, overwrites scores[j]
// with exp(scores[j]*scale - rowMax), and returns (rowMax, sumExp).
func sdpaScaleExpSumRowAVX512(scores []float32, n int, scale float32) (float32, float32) {
	const (
		maxLogF = 88.02969187150841
		minLogF = -88.02969187150841
		log2E   = 1.44269504088896341
		magicF  = 12582912.0
		ln2Hi   = 0.693359375
		ln2Lo   = -2.12194440e-4

		p7 = 1.9875691500e-4
		p6 = 1.3981999507e-3
		p5 = 8.3334519073e-3
		p4 = 4.1665795894e-2
		p3 = 1.6666665459e-1
		p2 = 5.0000001201e-1
	)
	vScale := archsimd.BroadcastFloat32x16(scale)
	rowMax := float32(math.Inf(-1))
	k := 0
	if n >= 16 {
		vMax := archsimd.LoadFloat32x16(scores[0:16]).Mul(vScale)
		vMax.Store(scores[0:16])
		for k = 16; k+16 <= n; k += 16 {
			v := archsimd.LoadFloat32x16(scores[k : k+16]).Mul(vScale)
			v.Store(scores[k : k+16])
			vMax = vMax.Max(v)
		}
		rowMax = reduceMaxFloat32x16(vMax)
	}
	for ; k < n; k++ {
		v := scores[k] * scale
		scores[k] = v
		if v > rowMax {
			rowMax = v
		}
	}

	vRowMax := archsimd.BroadcastFloat32x16(rowMax)
	vMaxLog := archsimd.BroadcastFloat32x16(maxLogF)
	vMinLog := archsimd.BroadcastFloat32x16(minLogF)
	vLog2E := archsimd.BroadcastFloat32x16(log2E)
	vMagic := archsimd.BroadcastFloat32x16(magicF)
	vLn2Hi := archsimd.BroadcastFloat32x16(ln2Hi)
	vLn2Lo := archsimd.BroadcastFloat32x16(ln2Lo)
	vP7 := archsimd.BroadcastFloat32x16(p7)
	vP6 := archsimd.BroadcastFloat32x16(p6)
	vP5 := archsimd.BroadcastFloat32x16(p5)
	vP4 := archsimd.BroadcastFloat32x16(p4)
	vP3 := archsimd.BroadcastFloat32x16(p3)
	vP2 := archsimd.BroadcastFloat32x16(p2)
	vOne := archsimd.BroadcastFloat32x16(1.0)
	vBias127 := archsimd.BroadcastInt32x16(127 << 23)
	vSum := archsimd.BroadcastFloat32x16(0)

	k = 0
	for ; k+16 <= n; k += 16 {
		x := archsimd.LoadFloat32x16(scores[k : k+16]).Sub(vRowMax).Max(vMinLog).Min(vMaxLog)
		zRound := x.MulAdd(vLog2E, vMagic)
		z := zRound.Sub(vMagic)
		g := x.Sub(z.Mul(vLn2Hi)).Sub(z.Mul(vLn2Lo))

		g2 := g.Mul(g)
		g4 := g2.Mul(g2)
		q67 := g.MulAdd(vP7, vP6)
		q45 := g.MulAdd(vP5, vP4)
		q23 := g.MulAdd(vP3, vP2)
		q01 := g.Add(vOne)
		poly := g4.MulAdd(g2.MulAdd(q67, q45), g2.MulAdd(q23, q01))

		pow2 := zRound.AsInt32x16().ShiftAllLeft(23).Add(vBias127).AsFloat32x16()
		expV := poly.Mul(pow2)
		expV.Store(scores[k : k+16])
		vSum = vSum.Add(expV)
	}
	var sum float32
	if k > 0 {
		sum = reduceSumFloat32x16(vSum)
	}
	for ; k < n; k++ {
		e := fastmath.Exp32(scores[k] - rowMax)
		scores[k] = e
		sum += e
	}
	return rowMax, sum
}

// DispatchSDPADecodeSplitBlockAVX512 executes Split-KV FlashDecoding for one KV chunk
// using the handwritten AVX-512 4-row Q@K^T and P@V assembly microkernels.
func DispatchSDPADecodeSplitBlockAVX512(
	qGroup []float32,
	kChunk, vChunk []float32,
	kRowStride, vRowStride int,
	chunkLen, headDim, groupSize int,
	scale float32,
	scores []float32,
	outBlock []float32,
	maxBlock, sumBlock []float32,
) {
	if chunkLen <= 0 || headDim <= 0 || groupSize <= 0 {
		return
	}
	kPtr := unsafe.Pointer(&kChunk[0])
	vPtr := unsafe.Pointer(&vChunk[0])
	kByteStride := kRowStride * 4
	vByteStride := vRowStride * 4

	s0 := scores[0:chunkLen]
	s1 := scores[chunkLen : 2*chunkLen]
	s2 := scores[2*chunkLen : 3*chunkLen]
	s3 := scores[3*chunkLen : 4*chunkLen]
	s0Ptr := unsafe.Pointer(&s0[0])
	s1Ptr := unsafe.Pointer(&s1[0])
	s2Ptr := unsafe.Pointer(&s2[0])
	s3Ptr := unsafe.Pointer(&s3[0])

	g := 0
	for ; g+4 <= groupSize; g += 4 {
		q0Ptr := unsafe.Pointer(&qGroup[(g+0)*headDim])
		q1Ptr := unsafe.Pointer(&qGroup[(g+1)*headDim])
		q2Ptr := unsafe.Pointer(&qGroup[(g+2)*headDim])
		q3Ptr := unsafe.Pointer(&qGroup[(g+3)*headDim])

		sdpaQKT4RowsAVX512Asm(
			q0Ptr, q1Ptr, q2Ptr, q3Ptr,
			kPtr, kByteStride, chunkLen, headDim,
			s0Ptr, s1Ptr, s2Ptr, s3Ptr,
		)

		maxBlock[g+0], sumBlock[g+0] = sdpaScaleExpSumRowAVX512(s0, chunkLen, scale)
		maxBlock[g+1], sumBlock[g+1] = sdpaScaleExpSumRowAVX512(s1, chunkLen, scale)
		maxBlock[g+2], sumBlock[g+2] = sdpaScaleExpSumRowAVX512(s2, chunkLen, scale)
		maxBlock[g+3], sumBlock[g+3] = sdpaScaleExpSumRowAVX512(s3, chunkLen, scale)

		out0Ptr := unsafe.Pointer(&outBlock[(g+0)*headDim])
		out1Ptr := unsafe.Pointer(&outBlock[(g+1)*headDim])
		out2Ptr := unsafe.Pointer(&outBlock[(g+2)*headDim])
		out3Ptr := unsafe.Pointer(&outBlock[(g+3)*headDim])

		sdpaValueAccum4RowsAVX512Asm(
			s0Ptr, s1Ptr, s2Ptr, s3Ptr,
			vPtr, chunkLen, vByteStride, headDim,
			out0Ptr, out1Ptr, out2Ptr, out3Ptr,
		)
	}

	for ; g < groupSize; g++ {
		qPtr := unsafe.Pointer(&qGroup[g*headDim])
		sdpaQKT1RowAVX512Asm(qPtr, kPtr, kByteStride, chunkLen, headDim, s0Ptr)
		maxBlock[g], sumBlock[g] = sdpaScaleExpSumRowAVX512(s0, chunkLen, scale)
		outPtr := unsafe.Pointer(&outBlock[g*headDim])
		sdpaValueAccum1RowAVX512Asm(s0Ptr, vPtr, chunkLen, vByteStride, headDim, outPtr)
	}
}
