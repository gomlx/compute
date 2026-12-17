// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"simd/archsimd"
	"unsafe"
)

var (
	t16Lo1 = [16]uint32{0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23}
	t16Hi1 = [16]uint32{8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31}
	t16Lo2 = [16]uint32{0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23}
	t16Hi2 = [16]uint32{8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31}
	t16Lo3 = [16]uint32{0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23}
	t16Hi3 = [16]uint32{8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31}
	t16Lo4 = [16]uint32{0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23}
	t16Hi4 = [16]uint32{8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31}
)

func reorderBlockToNCHW16cAVX512(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	lo1, hi1 := archsimd.LoadUint32x16Array(&t16Lo1), archsimd.LoadUint32x16Array(&t16Hi1)
	lo2, hi2 := archsimd.LoadUint32x16Array(&t16Lo2), archsimd.LoadUint32x16Array(&t16Hi2)
	lo3, hi3 := archsimd.LoadUint32x16Array(&t16Lo3), archsimd.LoadUint32x16Array(&t16Hi3)
	lo4, hi4 := archsimd.LoadUint32x16Array(&t16Lo4), archsimd.LoadUint32x16Array(&t16Hi4)
	vZero := archsimd.BroadcastFloat32x16(0)

	srcPtr := unsafe.Pointer(unsafe.SliceData(src))
	dstPtr := unsafe.Pointer(unsafe.SliceData(dst))
	hwBytes := uintptr(hw) * 4

	p := 0
	for ; p+16 <= hw; p += 16 {
		pB := uintptr(p) * 4
		var r0, r1, r2, r3, r4, r5, r6, r7 archsimd.Float32x16
		var r8, r9, r10, r11, r12, r13, r14, r15 archsimd.Float32x16
		if validC == 16 {
			r0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+0*hwBytes)))
			r1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+1*hwBytes)))
			r2 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+2*hwBytes)))
			r3 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+3*hwBytes)))
			r4 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+4*hwBytes)))
			r5 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+5*hwBytes)))
			r6 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+6*hwBytes)))
			r7 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+7*hwBytes)))
			r8 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+8*hwBytes)))
			r9 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+9*hwBytes)))
			r10 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+10*hwBytes)))
			r11 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+11*hwBytes)))
			r12 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+12*hwBytes)))
			r13 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+13*hwBytes)))
			r14 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+14*hwBytes)))
			r15 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+15*hwBytes)))
		} else {
			loadOrZero := func(c int) archsimd.Float32x16 {
				if c < validC {
					return archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, pB+uintptr(c)*hwBytes)))
				}
				return vZero
			}
			r0, r1, r2, r3 = loadOrZero(0), loadOrZero(1), loadOrZero(2), loadOrZero(3)
			r4, r5, r6, r7 = loadOrZero(4), loadOrZero(5), loadOrZero(6), loadOrZero(7)
			r8, r9, r10, r11 = loadOrZero(8), loadOrZero(9), loadOrZero(10), loadOrZero(11)
			r12, r13, r14, r15 = loadOrZero(12), loadOrZero(13), loadOrZero(14), loadOrZero(15)
		}

		a0, a1 := r0.ConcatPermute(r1, lo1), r0.ConcatPermute(r1, hi1)
		a2, a3 := r2.ConcatPermute(r3, lo1), r2.ConcatPermute(r3, hi1)
		a4, a5 := r4.ConcatPermute(r5, lo1), r4.ConcatPermute(r5, hi1)
		a6, a7 := r6.ConcatPermute(r7, lo1), r6.ConcatPermute(r7, hi1)
		a8, a9 := r8.ConcatPermute(r9, lo1), r8.ConcatPermute(r9, hi1)
		a10, a11 := r10.ConcatPermute(r11, lo1), r10.ConcatPermute(r11, hi1)
		a12, a13 := r12.ConcatPermute(r13, lo1), r12.ConcatPermute(r13, hi1)
		a14, a15 := r14.ConcatPermute(r15, lo1), r14.ConcatPermute(r15, hi1)

		b0, b2 := a0.ConcatPermute(a2, lo2), a0.ConcatPermute(a2, hi2)
		b1, b3 := a1.ConcatPermute(a3, lo2), a1.ConcatPermute(a3, hi2)
		b4, b6 := a4.ConcatPermute(a6, lo2), a4.ConcatPermute(a6, hi2)
		b5, b7 := a5.ConcatPermute(a7, lo2), a5.ConcatPermute(a7, hi2)
		b8, b10 := a8.ConcatPermute(a10, lo2), a8.ConcatPermute(a10, hi2)
		b9, b11 := a9.ConcatPermute(a11, lo2), a9.ConcatPermute(a11, hi2)
		b12, b14 := a12.ConcatPermute(a14, lo2), a12.ConcatPermute(a14, hi2)
		b13, b15 := a13.ConcatPermute(a15, lo2), a13.ConcatPermute(a15, hi2)

		a0, a4 = b0.ConcatPermute(b4, lo3), b0.ConcatPermute(b4, hi3)
		a1, a5 = b1.ConcatPermute(b5, lo3), b1.ConcatPermute(b5, hi3)
		a2, a6 = b2.ConcatPermute(b6, lo3), b2.ConcatPermute(b6, hi3)
		a3, a7 = b3.ConcatPermute(b7, lo3), b3.ConcatPermute(b7, hi3)
		a8, a12 = b8.ConcatPermute(b12, lo3), b8.ConcatPermute(b12, hi3)
		a9, a13 = b9.ConcatPermute(b13, lo3), b9.ConcatPermute(b13, hi3)
		a10, a14 = b10.ConcatPermute(b14, lo3), b10.ConcatPermute(b14, hi3)
		a11, a15 = b11.ConcatPermute(b15, lo3), b11.ConcatPermute(b15, hi3)

		dB := uintptr(p) * 64
		a0.ConcatPermute(a8, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+0*64)))
		a0.ConcatPermute(a8, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+1*64)))
		a4.ConcatPermute(a12, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+2*64)))
		a4.ConcatPermute(a12, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+3*64)))
		a2.ConcatPermute(a10, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+4*64)))
		a2.ConcatPermute(a10, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+5*64)))
		a6.ConcatPermute(a14, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+6*64)))
		a6.ConcatPermute(a14, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+7*64)))
		a1.ConcatPermute(a9, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+8*64)))
		a1.ConcatPermute(a9, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+9*64)))
		a5.ConcatPermute(a13, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+10*64)))
		a5.ConcatPermute(a13, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+11*64)))
		a3.ConcatPermute(a11, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+12*64)))
		a3.ConcatPermute(a11, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+13*64)))
		a7.ConcatPermute(a15, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+14*64)))
		a7.ConcatPermute(a15, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, dB+15*64)))
	}
	if p < hw {
		if validC < 16 {
			clear(dst[p*16 : hw*16])
		}
		for c := range validC {
			srcRow := src[c*hw:]
			for px := p; px < hw; px++ {
				dst[px*16+c] = srcRow[px]
			}
		}
	}
}

func reorderBlockFromNCHW16cAVX512(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	lo1, hi1 := archsimd.LoadUint32x16Array(&t16Lo1), archsimd.LoadUint32x16Array(&t16Hi1)
	lo2, hi2 := archsimd.LoadUint32x16Array(&t16Lo2), archsimd.LoadUint32x16Array(&t16Hi2)
	lo3, hi3 := archsimd.LoadUint32x16Array(&t16Lo3), archsimd.LoadUint32x16Array(&t16Hi3)
	lo4, hi4 := archsimd.LoadUint32x16Array(&t16Lo4), archsimd.LoadUint32x16Array(&t16Hi4)

	srcPtr := unsafe.Pointer(unsafe.SliceData(src))
	dstPtr := unsafe.Pointer(unsafe.SliceData(dst))
	hwBytes := uintptr(hw) * 4

	p := 0
	for ; p+16 <= hw; p += 16 {
		sB := uintptr(p) * 64
		r0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+0*64)))
		r1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+1*64)))
		r2 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+2*64)))
		r3 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+3*64)))
		r4 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+4*64)))
		r5 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+5*64)))
		r6 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+6*64)))
		r7 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+7*64)))
		r8 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+8*64)))
		r9 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+9*64)))
		r10 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+10*64)))
		r11 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+11*64)))
		r12 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+12*64)))
		r13 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+13*64)))
		r14 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+14*64)))
		r15 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(srcPtr, sB+15*64)))

		a0, a1 := r0.ConcatPermute(r1, lo1), r0.ConcatPermute(r1, hi1)
		a2, a3 := r2.ConcatPermute(r3, lo1), r2.ConcatPermute(r3, hi1)
		a4, a5 := r4.ConcatPermute(r5, lo1), r4.ConcatPermute(r5, hi1)
		a6, a7 := r6.ConcatPermute(r7, lo1), r6.ConcatPermute(r7, hi1)
		a8, a9 := r8.ConcatPermute(r9, lo1), r8.ConcatPermute(r9, hi1)
		a10, a11 := r10.ConcatPermute(r11, lo1), r10.ConcatPermute(r11, hi1)
		a12, a13 := r12.ConcatPermute(r13, lo1), r12.ConcatPermute(r13, hi1)
		a14, a15 := r14.ConcatPermute(r15, lo1), r14.ConcatPermute(r15, hi1)

		b0, b2 := a0.ConcatPermute(a2, lo2), a0.ConcatPermute(a2, hi2)
		b1, b3 := a1.ConcatPermute(a3, lo2), a1.ConcatPermute(a3, hi2)
		b4, b6 := a4.ConcatPermute(a6, lo2), a4.ConcatPermute(a6, hi2)
		b5, b7 := a5.ConcatPermute(a7, lo2), a5.ConcatPermute(a7, hi2)
		b8, b10 := a8.ConcatPermute(a10, lo2), a8.ConcatPermute(a10, hi2)
		b9, b11 := a9.ConcatPermute(a11, lo2), a9.ConcatPermute(a11, hi2)
		b12, b14 := a12.ConcatPermute(a14, lo2), a12.ConcatPermute(a14, hi2)
		b13, b15 := a13.ConcatPermute(a15, lo2), a13.ConcatPermute(a15, hi2)

		a0, a4 = b0.ConcatPermute(b4, lo3), b0.ConcatPermute(b4, hi3)
		a1, a5 = b1.ConcatPermute(b5, lo3), b1.ConcatPermute(b5, hi3)
		a2, a6 = b2.ConcatPermute(b6, lo3), b2.ConcatPermute(b6, hi3)
		a3, a7 = b3.ConcatPermute(b7, lo3), b3.ConcatPermute(b7, hi3)
		a8, a12 = b8.ConcatPermute(b12, lo3), b8.ConcatPermute(b12, hi3)
		a9, a13 = b9.ConcatPermute(b13, lo3), b9.ConcatPermute(b13, hi3)
		a10, a14 = b10.ConcatPermute(b14, lo3), b10.ConcatPermute(b14, hi3)
		a11, a15 = b11.ConcatPermute(b15, lo3), b11.ConcatPermute(b15, hi3)

		pB := uintptr(p) * 4
		if validC == 16 {
			a0.ConcatPermute(a8, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+0*hwBytes)))
			a0.ConcatPermute(a8, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+1*hwBytes)))
			a4.ConcatPermute(a12, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+2*hwBytes)))
			a4.ConcatPermute(a12, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+3*hwBytes)))
			a2.ConcatPermute(a10, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+4*hwBytes)))
			a2.ConcatPermute(a10, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+5*hwBytes)))
			a6.ConcatPermute(a14, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+6*hwBytes)))
			a6.ConcatPermute(a14, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+7*hwBytes)))
			a1.ConcatPermute(a9, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+8*hwBytes)))
			a1.ConcatPermute(a9, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+9*hwBytes)))
			a5.ConcatPermute(a13, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+10*hwBytes)))
			a5.ConcatPermute(a13, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+11*hwBytes)))
			a3.ConcatPermute(a11, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+12*hwBytes)))
			a3.ConcatPermute(a11, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+13*hwBytes)))
			a7.ConcatPermute(a15, lo4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+14*hwBytes)))
			a7.ConcatPermute(a15, hi4).StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+15*hwBytes)))
		} else {
			out := [16]archsimd.Float32x16{
				a0.ConcatPermute(a8, lo4), a0.ConcatPermute(a8, hi4),
				a4.ConcatPermute(a12, lo4), a4.ConcatPermute(a12, hi4),
				a2.ConcatPermute(a10, lo4), a2.ConcatPermute(a10, hi4),
				a6.ConcatPermute(a14, lo4), a6.ConcatPermute(a14, hi4),
				a1.ConcatPermute(a9, lo4), a1.ConcatPermute(a9, hi4),
				a5.ConcatPermute(a13, lo4), a5.ConcatPermute(a13, hi4),
				a3.ConcatPermute(a11, lo4), a3.ConcatPermute(a11, hi4),
				a7.ConcatPermute(a15, lo4), a7.ConcatPermute(a15, hi4),
			}
			for c := range validC {
				out[c].StoreArray((*[16]float32)(unsafe.Add(dstPtr, pB+uintptr(c)*hwBytes)))
			}
		}
	}
	for c := range validC {
		dstRow := dst[c*hw:]
		for px := p; px < hw; px++ {
			dstRow[px] = src[px*16+c]
		}
	}
}
