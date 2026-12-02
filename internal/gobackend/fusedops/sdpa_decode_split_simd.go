// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package fusedops

import (
	"math"
	"simd"

	"github.com/gomlx/compute/internal/fastmath"
)

func init() {
	sdpaDecodeSplitBlockFn = sdpaDecodeSplitBlockSIMD
}

// sdpaExpSumRowSIMD computes scores[j] = exp(scores[j] - rowMax) in-place and returns the sum.
func sdpaExpSumRowSIMD(scores []float32, n int, rowMax float32) float32 {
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

	vZero := simd.BroadcastFloat32s(0)
	vLen := vZero.Len()
	vMaxLog := simd.BroadcastFloat32s(maxLogF)
	vMinLog := simd.BroadcastFloat32s(minLogF)
	vLog2E := simd.BroadcastFloat32s(log2E)
	vMagic := simd.BroadcastFloat32s(magicF)
	vLn2Hi := simd.BroadcastFloat32s(ln2Hi)
	vLn2Lo := simd.BroadcastFloat32s(ln2Lo)

	vP7 := simd.BroadcastFloat32s(p7)
	vP6 := simd.BroadcastFloat32s(p6)
	vP5 := simd.BroadcastFloat32s(p5)
	vP4 := simd.BroadcastFloat32s(p4)
	vP3 := simd.BroadcastFloat32s(p3)
	vP2 := simd.BroadcastFloat32s(p2)
	vOne := simd.BroadcastFloat32s(1.0)
	vShift23 := simd.BroadcastUint32s(1 << 23)
	vBias127 := simd.BroadcastUint32s(127 << 23)

	vRowMax := simd.BroadcastFloat32s(rowMax)
	vSum := vZero

	k := 0
	for ; k+vLen <= n; k += vLen {
		x := simd.LoadFloat32s(scores[k:]).Sub(vRowMax)
		x = x.Max(vMinLog).Min(vMaxLog)

		zRound := x.MulAdd(vLog2E, vMagic)
		z := zRound.Sub(vMagic)
		g := x.Sub(z.Mul(vLn2Hi)).Sub(z.Mul(vLn2Lo))

		g2 := g.Mul(g)
		g4 := g2.Mul(g2)
		q67 := g.MulAdd(vP7, vP6)
		q45 := g.MulAdd(vP5, vP4)
		q23 := g.MulAdd(vP3, vP2)
		q01 := g.Add(vOne)
		polyHi := g2.MulAdd(q67, q45)
		polyLo := g2.MulAdd(q23, q01)
		poly := g4.MulAdd(polyHi, polyLo)

		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32()
		expV := poly.Mul(scale)
		expV.Store(scores[k:])
		vSum = vSum.Add(expV)
	}

	var sum float32
	if k > 0 {
		sum = reduceSumFloat32s(vSum)
	}
	for ; k < n; k++ {
		e := fastmath.Exp32(scores[k] - rowMax)
		scores[k] = e
		sum += e
	}
	return sum
}

// sdpaDecodeSplitBlockSIMD computes Q@K^T, unnormalized exp(scores-max), and P@V over a single
// KV chunk, batching 4 query heads together so each K and V vector is loaded once per 4 heads.
func sdpaDecodeSplitBlockSIMD(
	qGroup []float32,
	kChunk, vChunk []float32,
	kRowStride, vRowStride int,
	chunkLen, headDim, groupSize int,
	scale float32,
	scores []float32,
	outBlock []float32,
	maxBlock, sumBlock []float32,
) {
	vZero := simd.BroadcastFloat32s(0)
	vLen := vZero.Len()

	g := 0
	for ; g+4 <= groupSize; g += 4 {
		q0 := qGroup[(g+0)*headDim : (g+1)*headDim]
		q1 := qGroup[(g+1)*headDim : (g+2)*headDim]
		q2 := qGroup[(g+2)*headDim : (g+3)*headDim]
		q3 := qGroup[(g+3)*headDim : (g+4)*headDim]

		s0 := scores[0:chunkLen]
		s1 := scores[chunkLen : 2*chunkLen]
		s2 := scores[2*chunkLen : 3*chunkLen]
		s3 := scores[3*chunkLen : 4*chunkLen]

		max0 := float32(math.Inf(-1))
		max1 := float32(math.Inf(-1))
		max2 := float32(math.Inf(-1))
		max3 := float32(math.Inf(-1))

		// Q @ K^T: load each K vector once and accumulate 4 query heads simultaneously.
		for j := range chunkLen {
			kRow := kChunk[j*kRowStride : j*kRowStride+headDim]
			a0, a1, a2, a3 := vZero, vZero, vZero, vZero
			d := 0
			for ; d+vLen <= headDim; d += vLen {
				vk := simd.LoadFloat32s(kRow[d:])
				a0 = simd.LoadFloat32s(q0[d:]).MulAdd(vk, a0)
				a1 = simd.LoadFloat32s(q1[d:]).MulAdd(vk, a1)
				a2 = simd.LoadFloat32s(q2[d:]).MulAdd(vk, a2)
				a3 = simd.LoadFloat32s(q3[d:]).MulAdd(vk, a3)
			}
			var r0, r1, r2, r3 float32
			if d > 0 {
				r0 = reduceSumFloat32s(a0)
				r1 = reduceSumFloat32s(a1)
				r2 = reduceSumFloat32s(a2)
				r3 = reduceSumFloat32s(a3)
			}
			for ; d < headDim; d++ {
				kv := kRow[d]
				r0 += q0[d] * kv
				r1 += q1[d] * kv
				r2 += q2[d] * kv
				r3 += q3[d] * kv
			}
			r0 *= scale
			r1 *= scale
			r2 *= scale
			r3 *= scale
			s0[j], s1[j], s2[j], s3[j] = r0, r1, r2, r3
			if r0 > max0 {
				max0 = r0
			}
			if r1 > max1 {
				max1 = r1
			}
			if r2 > max2 {
				max2 = r2
			}
			if r3 > max3 {
				max3 = r3
			}
		}

		maxBlock[g+0] = max0
		maxBlock[g+1] = max1
		maxBlock[g+2] = max2
		maxBlock[g+3] = max3
		sumBlock[g+0] = sdpaExpSumRowSIMD(s0, chunkLen, max0)
		sumBlock[g+1] = sdpaExpSumRowSIMD(s1, chunkLen, max1)
		sumBlock[g+2] = sdpaExpSumRowSIMD(s2, chunkLen, max2)
		sumBlock[g+3] = sdpaExpSumRowSIMD(s3, chunkLen, max3)

		out0 := outBlock[(g+0)*headDim : (g+1)*headDim]
		out1 := outBlock[(g+1)*headDim : (g+2)*headDim]
		out2 := outBlock[(g+2)*headDim : (g+3)*headDim]
		out3 := outBlock[(g+3)*headDim : (g+4)*headDim]

		// P @ V: keep 4 head output accumulators in SIMD registers across all chunkLen rows.
		d := 0
		for ; d+vLen <= headDim; d += vLen {
			o0, o1, o2, o3 := vZero, vZero, vZero, vZero
			for j := range chunkLen {
				vv := simd.LoadFloat32s(vChunk[j*vRowStride+d:])
				o0 = simd.BroadcastFloat32s(s0[j]).MulAdd(vv, o0)
				o1 = simd.BroadcastFloat32s(s1[j]).MulAdd(vv, o1)
				o2 = simd.BroadcastFloat32s(s2[j]).MulAdd(vv, o2)
				o3 = simd.BroadcastFloat32s(s3[j]).MulAdd(vv, o3)
			}
			o0.Store(out0[d:])
			o1.Store(out1[d:])
			o2.Store(out2[d:])
			o3.Store(out3[d:])
		}
		for ; d < headDim; d++ {
			var o0, o1, o2, o3 float32
			for j := range chunkLen {
				vv := vChunk[j*vRowStride+d]
				o0 += s0[j] * vv
				o1 += s1[j] * vv
				o2 += s2[j] * vv
				o3 += s3[j] * vv
			}
			out0[d], out1[d], out2[d], out3[d] = o0, o1, o2, o3
		}
	}

	// Remainder heads (< 4).
	sRow := scores[:chunkLen]
	for ; g < groupSize; g++ {
		qRow := qGroup[g*headDim : (g+1)*headDim]
		outRow := outBlock[g*headDim : (g+1)*headDim]
		rowMax := float32(math.Inf(-1))
		for j := range chunkLen {
			kRow := kChunk[j*kRowStride : j*kRowStride+headDim]
			a0 := vZero
			d := 0
			for ; d+vLen <= headDim; d += vLen {
				a0 = simd.LoadFloat32s(qRow[d:]).MulAdd(simd.LoadFloat32s(kRow[d:]), a0)
			}
			var dot float32
			if d > 0 {
				dot = reduceSumFloat32s(a0)
			}
			for ; d < headDim; d++ {
				dot += qRow[d] * kRow[d]
			}
			sc := dot * scale
			sRow[j] = sc
			if sc > rowMax {
				rowMax = sc
			}
		}
		maxBlock[g] = rowMax
		sumBlock[g] = sdpaExpSumRowSIMD(sRow, chunkLen, rowMax)

		d := 0
		for ; d+vLen <= headDim; d += vLen {
			o0 := vZero
			for j := range chunkLen {
				vv := simd.LoadFloat32s(vChunk[j*vRowStride+d:])
				o0 = simd.BroadcastFloat32s(sRow[j]).MulAdd(vv, o0)
			}
			o0.Store(outRow[d:])
		}
		for ; d < headDim; d++ {
			var o0 float32
			for j := range chunkLen {
				o0 += sRow[j] * vChunk[j*vRowStride+d]
			}
			outRow[d] = o0
		}
	}
}
