// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"simd/archsimd"
	"unsafe"
)

// reorderBlockToNCHW8cAVX2 transposes [validC, hw] -> [hw, 8] (with lanes [validC, 8) zeroed)
// using an in-register 8x8 AVX float32 transpose (VSHUFPS + VPERM2F128).
func reorderBlockToNCHW8cAVX2(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	vZero := archsimd.BroadcastFloat32x8(0)
	srcPtr := unsafe.Pointer(unsafe.SliceData(src))
	dstPtr := unsafe.Pointer(unsafe.SliceData(dst))
	hwBytes := uintptr(hw) * 4

	p := 0
	for ; p+8 <= hw; p += 8 {
		pB := uintptr(p) * 4
		var r0, r1, r2, r3, r4, r5, r6, r7 archsimd.Float32x8
		if validC == 8 {
			r0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+0*hwBytes)))
			r1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+1*hwBytes)))
			r2 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+2*hwBytes)))
			r3 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+3*hwBytes)))
			r4 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+4*hwBytes)))
			r5 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+5*hwBytes)))
			r6 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+6*hwBytes)))
			r7 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+7*hwBytes)))
		} else {
			loadOrZero := func(c int) archsimd.Float32x8 {
				if c < validC {
					return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, pB+uintptr(c)*hwBytes)))
				}
				return vZero
			}
			r0, r1, r2, r3 = loadOrZero(0), loadOrZero(1), loadOrZero(2), loadOrZero(3)
			r4, r5, r6, r7 = loadOrZero(4), loadOrZero(5), loadOrZero(6), loadOrZero(7)
		}

		// Stage 1: VSHUFPS pairs within 128-bit lanes
		u0 := r0.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r1)
		u1 := r0.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r1)
		u2 := r2.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r3)
		u3 := r2.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r3)
		u4 := r4.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r5)
		u5 := r4.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r5)
		u6 := r6.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r7)
		u7 := r6.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r7)

		// Stage 2: complete 4x4 transpose within each 128-bit lane
		t0 := u0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u2)
		t1 := u0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u2)
		t2 := u1.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u3)
		t3 := u1.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u3)
		t4 := u4.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u6)
		t5 := u4.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u6)
		t6 := u5.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u7)
		t7 := u5.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u7)

		// Stage 3: VPERM2F128 across 128-bit halves
		dB := uintptr(p) * 32
		t0.ConcatPermute128Scalars(0, 2, t4).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+0*32)))
		t1.ConcatPermute128Scalars(0, 2, t5).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+1*32)))
		t2.ConcatPermute128Scalars(0, 2, t6).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+2*32)))
		t3.ConcatPermute128Scalars(0, 2, t7).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+3*32)))
		t0.ConcatPermute128Scalars(1, 3, t4).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+4*32)))
		t1.ConcatPermute128Scalars(1, 3, t5).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+5*32)))
		t2.ConcatPermute128Scalars(1, 3, t6).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+6*32)))
		t3.ConcatPermute128Scalars(1, 3, t7).StoreArray((*[8]float32)(unsafe.Add(dstPtr, dB+7*32)))
	}
	if p < hw {
		if validC < 8 {
			clear(dst[p*8 : hw*8])
		}
		for c := range validC {
			srcRow := src[c*hw:]
			for px := p; px < hw; px++ {
				dst[px*8+c] = srcRow[px]
			}
		}
	}
}

// reorderBlockFromNCHW8cAVX2 transposes [hw, 8] -> [validC, hw] using an in-register
// 8x8 AVX float32 transpose.
func reorderBlockFromNCHW8cAVX2(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	srcPtr := unsafe.Pointer(unsafe.SliceData(src))
	dstPtr := unsafe.Pointer(unsafe.SliceData(dst))
	hwBytes := uintptr(hw) * 4

	p := 0
	for ; p+8 <= hw; p += 8 {
		sB := uintptr(p) * 32
		r0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+0*32)))
		r1 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+1*32)))
		r2 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+2*32)))
		r3 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+3*32)))
		r4 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+4*32)))
		r5 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+5*32)))
		r6 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+6*32)))
		r7 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(srcPtr, sB+7*32)))

		u0 := r0.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r1)
		u1 := r0.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r1)
		u2 := r2.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r3)
		u3 := r2.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r3)
		u4 := r4.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r5)
		u5 := r4.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r5)
		u6 := r6.ConcatPermuteScalarsGrouped(0, 1, 4, 5, r7)
		u7 := r6.ConcatPermuteScalarsGrouped(2, 3, 6, 7, r7)

		t0 := u0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u2)
		t1 := u0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u2)
		t2 := u1.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u3)
		t3 := u1.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u3)
		t4 := u4.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u6)
		t5 := u4.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u6)
		t6 := u5.ConcatPermuteScalarsGrouped(0, 2, 4, 6, u7)
		t7 := u5.ConcatPermuteScalarsGrouped(1, 3, 5, 7, u7)

		c0 := t0.ConcatPermute128Scalars(0, 2, t4)
		c1 := t1.ConcatPermute128Scalars(0, 2, t5)
		c2 := t2.ConcatPermute128Scalars(0, 2, t6)
		c3 := t3.ConcatPermute128Scalars(0, 2, t7)
		c4 := t0.ConcatPermute128Scalars(1, 3, t4)
		c5 := t1.ConcatPermute128Scalars(1, 3, t5)
		c6 := t2.ConcatPermute128Scalars(1, 3, t6)
		c7 := t3.ConcatPermute128Scalars(1, 3, t7)

		pB := uintptr(p) * 4
		if validC == 8 {
			c0.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+0*hwBytes)))
			c1.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+1*hwBytes)))
			c2.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+2*hwBytes)))
			c3.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+3*hwBytes)))
			c4.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+4*hwBytes)))
			c5.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+5*hwBytes)))
			c6.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+6*hwBytes)))
			c7.StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+7*hwBytes)))
		} else {
			cols := [8]archsimd.Float32x8{c0, c1, c2, c3, c4, c5, c6, c7}
			for c := range validC {
				cols[c].StoreArray((*[8]float32)(unsafe.Add(dstPtr, pB+uintptr(c)*hwBytes)))
			}
		}
	}
	if p < hw {
		for c := range validC {
			dstRow := dst[c*hw:]
			for px := p; px < hw; px++ {
				dstRow[px] = src[px*8+c]
			}
		}
	}
}
