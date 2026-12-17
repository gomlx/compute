// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/support/simdmath"
)

var (
	winogradInterleaveLo16 = [16]uint32{0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23}
	winogradInterleaveHi16 = [16]uint32{8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31}
	winogradInterleaveIdx8 = [8]uint32{0, 4, 1, 5, 2, 6, 3, 7}
)

func init() {
	if gobackend.IsAVX512Allowed {
		winogradInputRowFn = winogradInputRowAVX512
		winogradOutputRowFn = winogradOutputRowAVX512
	} else if gobackend.IsAVX2Allowed {
		winogradInputRowFn = winogradInputRowAVX2
		winogradOutputRowFn = winogradOutputRowAVX2
	}
}

func winogradInputRowAVX512(
	inPlane []float32,
	inW, inY0, padLeft int,
	vFlat []float32,
	vBase, vMatStride int,
	txStart, txEnd int,
) int {
	evenIdx := archsimd.LoadUint32x16Array(&dwEvenIdx16)
	oddIdx := archsimd.LoadUint32x16Array(&dwOddIdx16)
	tx := txStart
	r0Off := inY0 * inW
	r1Off := r0Off + inW
	r2Off := r1Off + inW
	r3Off := r2Off + inW

	// Each 16-tile iteration reads indices [inX0, inX0+33] from each of the 4 rows.
	for ; tx+16 <= txEnd && (2*tx-padLeft+34) <= inW; tx += 16 {
		inX0 := 2*tx - padLeft
		// Row 0
		a0 := archsimd.LoadFloat32x16(inPlane[r0Off+inX0:])
		a1 := archsimd.LoadFloat32x16(inPlane[r0Off+inX0+16:])
		b0 := archsimd.LoadFloat32x16(inPlane[r0Off+inX0+2:])
		b1 := archsimd.LoadFloat32x16(inPlane[r0Off+inX0+18:])
		d00 := a0.ConcatPermute(a1, evenIdx)
		d01 := a0.ConcatPermute(a1, oddIdx)
		d02 := b0.ConcatPermute(b1, evenIdx)
		d03 := b0.ConcatPermute(b1, oddIdx)

		// Row 1
		a0 = archsimd.LoadFloat32x16(inPlane[r1Off+inX0:])
		a1 = archsimd.LoadFloat32x16(inPlane[r1Off+inX0+16:])
		b0 = archsimd.LoadFloat32x16(inPlane[r1Off+inX0+2:])
		b1 = archsimd.LoadFloat32x16(inPlane[r1Off+inX0+18:])
		d10 := a0.ConcatPermute(a1, evenIdx)
		d11 := a0.ConcatPermute(a1, oddIdx)
		d12 := b0.ConcatPermute(b1, evenIdx)
		d13 := b0.ConcatPermute(b1, oddIdx)

		// Row 2
		a0 = archsimd.LoadFloat32x16(inPlane[r2Off+inX0:])
		a1 = archsimd.LoadFloat32x16(inPlane[r2Off+inX0+16:])
		b0 = archsimd.LoadFloat32x16(inPlane[r2Off+inX0+2:])
		b1 = archsimd.LoadFloat32x16(inPlane[r2Off+inX0+18:])
		d20 := a0.ConcatPermute(a1, evenIdx)
		d21 := a0.ConcatPermute(a1, oddIdx)
		d22 := b0.ConcatPermute(b1, evenIdx)
		d23 := b0.ConcatPermute(b1, oddIdx)

		// Row 3
		a0 = archsimd.LoadFloat32x16(inPlane[r3Off+inX0:])
		a1 = archsimd.LoadFloat32x16(inPlane[r3Off+inX0+16:])
		b0 = archsimd.LoadFloat32x16(inPlane[r3Off+inX0+2:])
		b1 = archsimd.LoadFloat32x16(inPlane[r3Off+inX0+18:])
		d30 := a0.ConcatPermute(a1, evenIdx)
		d31 := a0.ConcatPermute(a1, oddIdx)
		d32 := b0.ConcatPermute(b1, evenIdx)
		d33 := b0.ConcatPermute(b1, oddIdx)

		vOff := vBase + tx

		// t0 = d0 - d2; v[0..3] = t0 * B
		t00, t01, t02, t03 := d00.Sub(d20), d01.Sub(d21), d02.Sub(d22), d03.Sub(d23)
		t00.Sub(t02).Store(vFlat[0*vMatStride+vOff:])
		t01.Add(t02).Store(vFlat[1*vMatStride+vOff:])
		t02.Sub(t01).Store(vFlat[2*vMatStride+vOff:])
		t01.Sub(t03).Store(vFlat[3*vMatStride+vOff:])

		// t1 = d1 + d2; v[4..7] = t1 * B
		t10, t11, t12, t13 := d10.Add(d20), d11.Add(d21), d12.Add(d22), d13.Add(d23)
		t10.Sub(t12).Store(vFlat[4*vMatStride+vOff:])
		t11.Add(t12).Store(vFlat[5*vMatStride+vOff:])
		t12.Sub(t11).Store(vFlat[6*vMatStride+vOff:])
		t11.Sub(t13).Store(vFlat[7*vMatStride+vOff:])

		// t2 = d2 - d1; v[8..11] = t2 * B
		t20, t21, t22, t23 := d20.Sub(d10), d21.Sub(d11), d22.Sub(d12), d23.Sub(d13)
		t20.Sub(t22).Store(vFlat[8*vMatStride+vOff:])
		t21.Add(t22).Store(vFlat[9*vMatStride+vOff:])
		t22.Sub(t21).Store(vFlat[10*vMatStride+vOff:])
		t21.Sub(t23).Store(vFlat[11*vMatStride+vOff:])

		// t3 = d1 - d3; v[12..15] = t3 * B
		t30, t31, t32, t33 := d10.Sub(d30), d11.Sub(d31), d12.Sub(d32), d13.Sub(d33)
		t30.Sub(t32).Store(vFlat[12*vMatStride+vOff:])
		t31.Add(t32).Store(vFlat[13*vMatStride+vOff:])
		t32.Sub(t31).Store(vFlat[14*vMatStride+vOff:])
		t31.Sub(t33).Store(vFlat[15*vMatStride+vOff:])
	}

	if tx < txEnd {
		tx = winogradInputRowAVX2(inPlane, inW, inY0, padLeft, vFlat, vBase, vMatStride, tx, txEnd)
	}
	// Handle remaining 4..7 interior tiles with masked AVX-512 loads/stores;
	// tiny 1..3 tails (e.g. 72x72's rem=2) are faster as scalar than 24 masked ops.
	if tx < txEnd {
		rem := txEnd - tx
		inX0 := 2*tx - padLeft
		need := 2*rem + 2
		if rem >= 4 && rem <= 7 && inX0 >= 0 && inX0+need <= inW {
			a0, _ := simdmath.LoadFloat32x16Part(inPlane[r0Off+inX0 : r0Off+inX0+need])
			b0, _ := simdmath.LoadFloat32x16Part(inPlane[r0Off+inX0+2 : r0Off+inX0+need])
			d00 := a0.ConcatPermute(a0, evenIdx)
			d01 := a0.ConcatPermute(a0, oddIdx)
			d02 := b0.ConcatPermute(b0, evenIdx)
			d03 := b0.ConcatPermute(b0, oddIdx)

			a0, _ = simdmath.LoadFloat32x16Part(inPlane[r1Off+inX0 : r1Off+inX0+need])
			b0, _ = simdmath.LoadFloat32x16Part(inPlane[r1Off+inX0+2 : r1Off+inX0+need])
			d10 := a0.ConcatPermute(a0, evenIdx)
			d11 := a0.ConcatPermute(a0, oddIdx)
			d12 := b0.ConcatPermute(b0, evenIdx)
			d13 := b0.ConcatPermute(b0, oddIdx)

			a0, _ = simdmath.LoadFloat32x16Part(inPlane[r2Off+inX0 : r2Off+inX0+need])
			b0, _ = simdmath.LoadFloat32x16Part(inPlane[r2Off+inX0+2 : r2Off+inX0+need])
			d20 := a0.ConcatPermute(a0, evenIdx)
			d21 := a0.ConcatPermute(a0, oddIdx)
			d22 := b0.ConcatPermute(b0, evenIdx)
			d23 := b0.ConcatPermute(b0, oddIdx)

			a0, _ = simdmath.LoadFloat32x16Part(inPlane[r3Off+inX0 : r3Off+inX0+need])
			b0, _ = simdmath.LoadFloat32x16Part(inPlane[r3Off+inX0+2 : r3Off+inX0+need])
			d30 := a0.ConcatPermute(a0, evenIdx)
			d31 := a0.ConcatPermute(a0, oddIdx)
			d32 := b0.ConcatPermute(b0, evenIdx)
			d33 := b0.ConcatPermute(b0, oddIdx)

			vOff := vBase + tx

			t00, t01, t02, t03 := d00.Sub(d20), d01.Sub(d21), d02.Sub(d22), d03.Sub(d23)
			t00.Sub(t02).StorePart(vFlat[0*vMatStride+vOff : 0*vMatStride+vOff+rem])
			t01.Add(t02).StorePart(vFlat[1*vMatStride+vOff : 1*vMatStride+vOff+rem])
			t02.Sub(t01).StorePart(vFlat[2*vMatStride+vOff : 2*vMatStride+vOff+rem])
			t01.Sub(t03).StorePart(vFlat[3*vMatStride+vOff : 3*vMatStride+vOff+rem])

			t10, t11, t12, t13 := d10.Add(d20), d11.Add(d21), d12.Add(d22), d13.Add(d23)
			t10.Sub(t12).StorePart(vFlat[4*vMatStride+vOff : 4*vMatStride+vOff+rem])
			t11.Add(t12).StorePart(vFlat[5*vMatStride+vOff : 5*vMatStride+vOff+rem])
			t12.Sub(t11).StorePart(vFlat[6*vMatStride+vOff : 6*vMatStride+vOff+rem])
			t11.Sub(t13).StorePart(vFlat[7*vMatStride+vOff : 7*vMatStride+vOff+rem])

			t20, t21, t22, t23 := d20.Sub(d10), d21.Sub(d11), d22.Sub(d12), d23.Sub(d13)
			t20.Sub(t22).StorePart(vFlat[8*vMatStride+vOff : 8*vMatStride+vOff+rem])
			t21.Add(t22).StorePart(vFlat[9*vMatStride+vOff : 9*vMatStride+vOff+rem])
			t22.Sub(t21).StorePart(vFlat[10*vMatStride+vOff : 10*vMatStride+vOff+rem])
			t21.Sub(t23).StorePart(vFlat[11*vMatStride+vOff : 11*vMatStride+vOff+rem])

			t30, t31, t32, t33 := d10.Sub(d30), d11.Sub(d31), d12.Sub(d32), d13.Sub(d33)
			t30.Sub(t32).StorePart(vFlat[12*vMatStride+vOff : 12*vMatStride+vOff+rem])
			t31.Add(t32).StorePart(vFlat[13*vMatStride+vOff : 13*vMatStride+vOff+rem])
			t32.Sub(t31).StorePart(vFlat[14*vMatStride+vOff : 14*vMatStride+vOff+rem])
			t31.Sub(t33).StorePart(vFlat[15*vMatStride+vOff : 15*vMatStride+vOff+rem])
			tx = txEnd
		}
	}
	return tx
}

func winogradInputRowAVX2(
	inPlane []float32,
	inW, inY0, padLeft int,
	vFlat []float32,
	vBase, vMatStride int,
	txStart, txEnd int,
) int {
	permIdx := archsimd.LoadUint32x8Array(&dwDeintIdx8)
	tx := txStart
	r0Off := inY0 * inW
	r1Off := r0Off + inW
	r2Off := r1Off + inW
	r3Off := r2Off + inW

	// Each 8-tile iteration reads indices [inX0, inX0+17] from each of the 4 rows.
	for ; tx+8 <= txEnd && (2*tx-padLeft+18) <= inW; tx += 8 {
		inX0 := 2*tx - padLeft

		a0 := archsimd.LoadFloat32x8(inPlane[r0Off+inX0:])
		a1 := archsimd.LoadFloat32x8(inPlane[r0Off+inX0+8:])
		b0 := archsimd.LoadFloat32x8(inPlane[r0Off+inX0+2:])
		b1 := archsimd.LoadFloat32x8(inPlane[r0Off+inX0+10:])
		d00 := a0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, a1).Permute(permIdx)
		d01 := a0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, a1).Permute(permIdx)
		d02 := b0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b1).Permute(permIdx)
		d03 := b0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b1).Permute(permIdx)

		a0 = archsimd.LoadFloat32x8(inPlane[r1Off+inX0:])
		a1 = archsimd.LoadFloat32x8(inPlane[r1Off+inX0+8:])
		b0 = archsimd.LoadFloat32x8(inPlane[r1Off+inX0+2:])
		b1 = archsimd.LoadFloat32x8(inPlane[r1Off+inX0+10:])
		d10 := a0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, a1).Permute(permIdx)
		d11 := a0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, a1).Permute(permIdx)
		d12 := b0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b1).Permute(permIdx)
		d13 := b0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b1).Permute(permIdx)

		a0 = archsimd.LoadFloat32x8(inPlane[r2Off+inX0:])
		a1 = archsimd.LoadFloat32x8(inPlane[r2Off+inX0+8:])
		b0 = archsimd.LoadFloat32x8(inPlane[r2Off+inX0+2:])
		b1 = archsimd.LoadFloat32x8(inPlane[r2Off+inX0+10:])
		d20 := a0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, a1).Permute(permIdx)
		d21 := a0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, a1).Permute(permIdx)
		d22 := b0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b1).Permute(permIdx)
		d23 := b0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b1).Permute(permIdx)

		a0 = archsimd.LoadFloat32x8(inPlane[r3Off+inX0:])
		a1 = archsimd.LoadFloat32x8(inPlane[r3Off+inX0+8:])
		b0 = archsimd.LoadFloat32x8(inPlane[r3Off+inX0+2:])
		b1 = archsimd.LoadFloat32x8(inPlane[r3Off+inX0+10:])
		d30 := a0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, a1).Permute(permIdx)
		d31 := a0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, a1).Permute(permIdx)
		d32 := b0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b1).Permute(permIdx)
		d33 := b0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b1).Permute(permIdx)

		vOff := vBase + tx

		t00, t01, t02, t03 := d00.Sub(d20), d01.Sub(d21), d02.Sub(d22), d03.Sub(d23)
		t00.Sub(t02).Store(vFlat[0*vMatStride+vOff:])
		t01.Add(t02).Store(vFlat[1*vMatStride+vOff:])
		t02.Sub(t01).Store(vFlat[2*vMatStride+vOff:])
		t01.Sub(t03).Store(vFlat[3*vMatStride+vOff:])

		t10, t11, t12, t13 := d10.Add(d20), d11.Add(d21), d12.Add(d22), d13.Add(d23)
		t10.Sub(t12).Store(vFlat[4*vMatStride+vOff:])
		t11.Add(t12).Store(vFlat[5*vMatStride+vOff:])
		t12.Sub(t11).Store(vFlat[6*vMatStride+vOff:])
		t11.Sub(t13).Store(vFlat[7*vMatStride+vOff:])

		t20, t21, t22, t23 := d20.Sub(d10), d21.Sub(d11), d22.Sub(d12), d23.Sub(d13)
		t20.Sub(t22).Store(vFlat[8*vMatStride+vOff:])
		t21.Add(t22).Store(vFlat[9*vMatStride+vOff:])
		t22.Sub(t21).Store(vFlat[10*vMatStride+vOff:])
		t21.Sub(t23).Store(vFlat[11*vMatStride+vOff:])

		t30, t31, t32, t33 := d10.Sub(d30), d11.Sub(d31), d12.Sub(d32), d13.Sub(d33)
		t30.Sub(t32).Store(vFlat[12*vMatStride+vOff:])
		t31.Add(t32).Store(vFlat[13*vMatStride+vOff:])
		t32.Sub(t31).Store(vFlat[14*vMatStride+vOff:])
		t31.Sub(t33).Store(vFlat[15*vMatStride+vOff:])
	}
	return tx
}

func winogradOutputRowAVX512(
	mFlat []float32,
	mBase, mMatStride int,
	outRow0, outRow1, resRow0, resRow1 []float32,
	txStart, txEnd int,
	post dwPlanePostOp,
) int {
	loIdx := archsimd.LoadUint32x16Array(&winogradInterleaveLo16)
	hiIdx := archsimd.LoadUint32x16Array(&winogradInterleaveHi16)
	hasBias := post.hasBias
	vBias := archsimd.BroadcastFloat32x16(post.bias)
	hasRes := len(resRow0) > 0
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x16(0)
	vHi := archsimd.BroadcastFloat32x16(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x16(post.clampMin)
		vHi = archsimd.BroadcastFloat32x16(post.clampMax)
	}

	tx := txStart
	for ; tx+16 <= txEnd; tx += 16 {
		mOff := mBase + tx
		m0 := archsimd.LoadFloat32x16(mFlat[0*mMatStride+mOff:])
		m1 := archsimd.LoadFloat32x16(mFlat[1*mMatStride+mOff:])
		m2 := archsimd.LoadFloat32x16(mFlat[2*mMatStride+mOff:])
		m3 := archsimd.LoadFloat32x16(mFlat[3*mMatStride+mOff:])
		m4 := archsimd.LoadFloat32x16(mFlat[4*mMatStride+mOff:])
		m5 := archsimd.LoadFloat32x16(mFlat[5*mMatStride+mOff:])
		m6 := archsimd.LoadFloat32x16(mFlat[6*mMatStride+mOff:])
		m7 := archsimd.LoadFloat32x16(mFlat[7*mMatStride+mOff:])
		m8 := archsimd.LoadFloat32x16(mFlat[8*mMatStride+mOff:])
		m9 := archsimd.LoadFloat32x16(mFlat[9*mMatStride+mOff:])
		m10 := archsimd.LoadFloat32x16(mFlat[10*mMatStride+mOff:])
		m11 := archsimd.LoadFloat32x16(mFlat[11*mMatStride+mOff:])
		m12 := archsimd.LoadFloat32x16(mFlat[12*mMatStride+mOff:])
		m13 := archsimd.LoadFloat32x16(mFlat[13*mMatStride+mOff:])
		m14 := archsimd.LoadFloat32x16(mFlat[14*mMatStride+mOff:])
		m15 := archsimd.LoadFloat32x16(mFlat[15*mMatStride+mOff:])

		s00 := m0.Add(m4).Add(m8)
		s01 := m1.Add(m5).Add(m9)
		s02 := m2.Add(m6).Add(m10)
		s03 := m3.Add(m7).Add(m11)

		s10 := m4.Sub(m8).Sub(m12)
		s11 := m5.Sub(m9).Sub(m13)
		s12 := m6.Sub(m10).Sub(m14)
		s13 := m7.Sub(m11).Sub(m15)

		y00 := s00.Add(s01).Add(s02)
		y01 := s01.Sub(s02).Sub(s03)
		y10 := s10.Add(s11).Add(s12)
		y11 := s11.Sub(s12).Sub(s13)
		if hasBias {
			y00 = y00.Add(vBias)
			y01 = y01.Add(vBias)
			y10 = y10.Add(vBias)
			y11 = y11.Add(vBias)
		}

		o0Lo := y00.ConcatPermute(y01, loIdx)
		o0Hi := y00.ConcatPermute(y01, hiIdx)
		o1Lo := y10.ConcatPermute(y11, loIdx)
		o1Hi := y10.ConcatPermute(y11, hiIdx)

		xOff := 2 * tx
		if hasRes {
			o0Lo = o0Lo.Add(archsimd.LoadFloat32x16(resRow0[xOff:]))
			o0Hi = o0Hi.Add(archsimd.LoadFloat32x16(resRow0[xOff+16:]))
			o1Lo = o1Lo.Add(archsimd.LoadFloat32x16(resRow1[xOff:]))
			o1Hi = o1Hi.Add(archsimd.LoadFloat32x16(resRow1[xOff+16:]))
		}
		applyDWPostOp16(o0Lo, actKind, vLo, vHi).Store(outRow0[xOff:])
		applyDWPostOp16(o0Hi, actKind, vLo, vHi).Store(outRow0[xOff+16:])
		applyDWPostOp16(o1Lo, actKind, vLo, vHi).Store(outRow1[xOff:])
		applyDWPostOp16(o1Hi, actKind, vLo, vHi).Store(outRow1[xOff+16:])
	}
	if tx+8 <= txEnd {
		tx = winogradOutputRowAVX2(mFlat, mBase, mMatStride, outRow0, outRow1, resRow0, resRow1, tx, txEnd, post)
	}
	if rem := txEnd - tx; rem >= 3 && 15*mMatStride+mBase+tx+8 <= len(mFlat) {
		// 3..7 tile tail (6..14 output pixels): unmasked Float32x8 loads (using mFlat's +16 guard),
		// avoiding 16 masked LoadPart opmask setups.
		interleaveIdx := archsimd.LoadUint32x8Array(&winogradInterleaveIdx8)
		vBias8 := archsimd.BroadcastFloat32x8(post.bias)
		vLo8 := archsimd.BroadcastFloat32x8(0)
		vHi8 := archsimd.BroadcastFloat32x8(0)
		if actKind == Conv1x1DirectActClamp {
			vLo8 = archsimd.BroadcastFloat32x8(post.clampMin)
			vHi8 = archsimd.BroadcastFloat32x8(post.clampMax)
		}
		mOff := mBase + tx
		m0 := archsimd.LoadFloat32x8(mFlat[0*mMatStride+mOff:])
		m1 := archsimd.LoadFloat32x8(mFlat[1*mMatStride+mOff:])
		m2 := archsimd.LoadFloat32x8(mFlat[2*mMatStride+mOff:])
		m3 := archsimd.LoadFloat32x8(mFlat[3*mMatStride+mOff:])
		m4 := archsimd.LoadFloat32x8(mFlat[4*mMatStride+mOff:])
		m5 := archsimd.LoadFloat32x8(mFlat[5*mMatStride+mOff:])
		m6 := archsimd.LoadFloat32x8(mFlat[6*mMatStride+mOff:])
		m7 := archsimd.LoadFloat32x8(mFlat[7*mMatStride+mOff:])
		m8 := archsimd.LoadFloat32x8(mFlat[8*mMatStride+mOff:])
		m9 := archsimd.LoadFloat32x8(mFlat[9*mMatStride+mOff:])
		m10 := archsimd.LoadFloat32x8(mFlat[10*mMatStride+mOff:])
		m11 := archsimd.LoadFloat32x8(mFlat[11*mMatStride+mOff:])
		m12 := archsimd.LoadFloat32x8(mFlat[12*mMatStride+mOff:])
		m13 := archsimd.LoadFloat32x8(mFlat[13*mMatStride+mOff:])
		m14 := archsimd.LoadFloat32x8(mFlat[14*mMatStride+mOff:])
		m15 := archsimd.LoadFloat32x8(mFlat[15*mMatStride+mOff:])

		s00 := m0.Add(m4).Add(m8)
		s01 := m1.Add(m5).Add(m9)
		s02 := m2.Add(m6).Add(m10)
		s03 := m3.Add(m7).Add(m11)

		s10 := m4.Sub(m8).Sub(m12)
		s11 := m5.Sub(m9).Sub(m13)
		s12 := m6.Sub(m10).Sub(m14)
		s13 := m7.Sub(m11).Sub(m15)

		y00 := s00.Add(s01).Add(s02)
		y01 := s01.Sub(s02).Sub(s03)
		y10 := s10.Add(s11).Add(s12)
		y11 := s11.Sub(s12).Sub(s13)
		if hasBias {
			y00 = y00.Add(vBias8)
			y01 = y01.Add(vBias8)
			y10 = y10.Add(vBias8)
			y11 = y11.Add(vBias8)
		}

		xOff := 2 * tx
		pix := 2 * rem
		o0Lo := y00.ConcatPermute128Scalars(0, 2, y01).Permute(interleaveIdx)
		o1Lo := y10.ConcatPermute128Scalars(0, 2, y11).Permute(interleaveIdx)
		if pix <= 8 {
			if hasRes {
				vr0, _ := simdmath.LoadFloat32x8Part(resRow0[xOff : xOff+pix])
				vr1, _ := simdmath.LoadFloat32x8Part(resRow1[xOff : xOff+pix])
				o0Lo = o0Lo.Add(vr0)
				o1Lo = o1Lo.Add(vr1)
			}
			applyDWPostOp8(o0Lo, actKind, vLo8, vHi8).StorePart(outRow0[xOff : xOff+pix])
			applyDWPostOp8(o1Lo, actKind, vLo8, vHi8).StorePart(outRow1[xOff : xOff+pix])
		} else {
			o0Hi := y00.ConcatPermute128Scalars(1, 3, y01).Permute(interleaveIdx)
			o1Hi := y10.ConcatPermute128Scalars(1, 3, y11).Permute(interleaveIdx)
			if hasRes {
				o0Lo = o0Lo.Add(archsimd.LoadFloat32x8(resRow0[xOff:]))
				vr0, _ := simdmath.LoadFloat32x8Part(resRow0[xOff+8 : xOff+pix])
				o0Hi = o0Hi.Add(vr0)
				o1Lo = o1Lo.Add(archsimd.LoadFloat32x8(resRow1[xOff:]))
				vr1, _ := simdmath.LoadFloat32x8Part(resRow1[xOff+8 : xOff+pix])
				o1Hi = o1Hi.Add(vr1)
			}
			applyDWPostOp8(o0Lo, actKind, vLo8, vHi8).Store(outRow0[xOff:])
			applyDWPostOp8(o0Hi, actKind, vLo8, vHi8).StorePart(outRow0[xOff+8 : xOff+pix])
			applyDWPostOp8(o1Lo, actKind, vLo8, vHi8).Store(outRow1[xOff:])
			applyDWPostOp8(o1Hi, actKind, vLo8, vHi8).StorePart(outRow1[xOff+8 : xOff+pix])
		}
		tx = txEnd
	}
	return tx
}

func winogradOutputRowAVX2(
	mFlat []float32,
	mBase, mMatStride int,
	outRow0, outRow1, resRow0, resRow1 []float32,
	txStart, txEnd int,
	post dwPlanePostOp,
) int {
	interleaveIdx := archsimd.LoadUint32x8Array(&winogradInterleaveIdx8)
	hasBias := post.hasBias
	vBias := archsimd.BroadcastFloat32x8(post.bias)
	hasRes := len(resRow0) > 0
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x8(0)
	vHi := archsimd.BroadcastFloat32x8(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x8(post.clampMin)
		vHi = archsimd.BroadcastFloat32x8(post.clampMax)
	}
	tx := txStart
	for ; tx+8 <= txEnd; tx += 8 {
		mOff := mBase + tx
		m0 := archsimd.LoadFloat32x8(mFlat[0*mMatStride+mOff:])
		m1 := archsimd.LoadFloat32x8(mFlat[1*mMatStride+mOff:])
		m2 := archsimd.LoadFloat32x8(mFlat[2*mMatStride+mOff:])
		m3 := archsimd.LoadFloat32x8(mFlat[3*mMatStride+mOff:])
		m4 := archsimd.LoadFloat32x8(mFlat[4*mMatStride+mOff:])
		m5 := archsimd.LoadFloat32x8(mFlat[5*mMatStride+mOff:])
		m6 := archsimd.LoadFloat32x8(mFlat[6*mMatStride+mOff:])
		m7 := archsimd.LoadFloat32x8(mFlat[7*mMatStride+mOff:])
		m8 := archsimd.LoadFloat32x8(mFlat[8*mMatStride+mOff:])
		m9 := archsimd.LoadFloat32x8(mFlat[9*mMatStride+mOff:])
		m10 := archsimd.LoadFloat32x8(mFlat[10*mMatStride+mOff:])
		m11 := archsimd.LoadFloat32x8(mFlat[11*mMatStride+mOff:])
		m12 := archsimd.LoadFloat32x8(mFlat[12*mMatStride+mOff:])
		m13 := archsimd.LoadFloat32x8(mFlat[13*mMatStride+mOff:])
		m14 := archsimd.LoadFloat32x8(mFlat[14*mMatStride+mOff:])
		m15 := archsimd.LoadFloat32x8(mFlat[15*mMatStride+mOff:])

		s00 := m0.Add(m4).Add(m8)
		s01 := m1.Add(m5).Add(m9)
		s02 := m2.Add(m6).Add(m10)
		s03 := m3.Add(m7).Add(m11)

		s10 := m4.Sub(m8).Sub(m12)
		s11 := m5.Sub(m9).Sub(m13)
		s12 := m6.Sub(m10).Sub(m14)
		s13 := m7.Sub(m11).Sub(m15)

		y00 := s00.Add(s01).Add(s02)
		y01 := s01.Sub(s02).Sub(s03)
		y10 := s10.Add(s11).Add(s12)
		y11 := s11.Sub(s12).Sub(s13)
		if hasBias {
			y00 = y00.Add(vBias)
			y01 = y01.Add(vBias)
			y10 = y10.Add(vBias)
			y11 = y11.Add(vBias)
		}

		o0Lo := y00.ConcatPermute128Scalars(0, 2, y01).Permute(interleaveIdx)
		o0Hi := y00.ConcatPermute128Scalars(1, 3, y01).Permute(interleaveIdx)
		o1Lo := y10.ConcatPermute128Scalars(0, 2, y11).Permute(interleaveIdx)
		o1Hi := y10.ConcatPermute128Scalars(1, 3, y11).Permute(interleaveIdx)

		xOff := 2 * tx
		if hasRes {
			o0Lo = o0Lo.Add(archsimd.LoadFloat32x8(resRow0[xOff:]))
			o0Hi = o0Hi.Add(archsimd.LoadFloat32x8(resRow0[xOff+8:]))
			o1Lo = o1Lo.Add(archsimd.LoadFloat32x8(resRow1[xOff:]))
			o1Hi = o1Hi.Add(archsimd.LoadFloat32x8(resRow1[xOff+8:]))
		}
		applyDWPostOp8(o0Lo, actKind, vLo, vHi).Store(outRow0[xOff:])
		applyDWPostOp8(o0Hi, actKind, vLo, vHi).Store(outRow0[xOff+8:])
		applyDWPostOp8(o1Lo, actKind, vLo, vHi).Store(outRow1[xOff:])
		applyDWPostOp8(o1Hi, actKind, vLo, vHi).Store(outRow1[xOff+8:])
	}
	return tx
}
