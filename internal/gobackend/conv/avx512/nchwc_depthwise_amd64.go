// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

func convNCHW16cDepthwisePlaneAVX512(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if kH == 3 && kW == 3 && (strideW == 1 || strideW == 2) {
		convNCHW16cDepthwise3x3PlaneAVX512(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft,
			biasBlock, resPlane, flags, clampMin, clampMax,
		)
		return
	}
	convNCHW16cDepthwiseGenericPlaneAVX512(
		inPlane, wBlock, outPlane,
		inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft,
		biasBlock, resPlane, flags, clampMin, clampMax,
	)
}

func convNCHW16cDepthwise3x3PlaneAVX512(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	w00 := archsimd.LoadFloat32x16(wBlock[0*16:])
	w01 := archsimd.LoadFloat32x16(wBlock[1*16:])
	w02 := archsimd.LoadFloat32x16(wBlock[2*16:])
	w10 := archsimd.LoadFloat32x16(wBlock[3*16:])
	w11 := archsimd.LoadFloat32x16(wBlock[4*16:])
	w12 := archsimd.LoadFloat32x16(wBlock[5*16:])
	w20 := archsimd.LoadFloat32x16(wBlock[6*16:])
	w21 := archsimd.LoadFloat32x16(wBlock[7*16:])
	w22 := archsimd.LoadFloat32x16(wBlock[8*16:])

	vZero := archsimd.BroadcastFloat32x16(0)
	vInit := vZero
	if len(biasBlock) > 0 {
		vInit = archsimd.LoadFloat32x16(biasBlock)
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x16(clampMin)
	vHi := archsimd.BroadcastFloat32x16(clampMax)

	xIntStart := 0
	if padLeft > 0 {
		xIntStart = min(outW, (padLeft+strideW-1)/strideW)
	}
	limitX := inW - 3 + padLeft
	xIntEnd := xIntStart
	if limitX >= 0 {
		xIntEnd = min(outW, limitX/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	inRowStride := inW * 16
	outRowStride := outW * 16
	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(acc archsimd.Float32x16, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			acc = acc.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(resPtr, bOff))))
		}
		if isRelu {
			acc = acc.Max(vZero)
		} else if isClamp {
			acc = acc.Max(vLo).Min(vHi)
		}
		acc.StoreArray((*[16]float32)(unsafe.Add(outPtr, bOff)))
	}

	borderPixel := func(inY0, outX, outOff int) {
		acc := vInit
		inX0 := outX*strideW - padLeft
		if inY0 >= 0 && inY0 < inH {
			r := inY0 * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+inX0*16:]).MulAdd(w00, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+1)*16:]).MulAdd(w01, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+2)*16:]).MulAdd(w02, acc)
			}
		}
		if inY0+1 >= 0 && inY0+1 < inH {
			r := (inY0 + 1) * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+inX0*16:]).MulAdd(w10, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+1)*16:]).MulAdd(w11, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+2)*16:]).MulAdd(w12, acc)
			}
		}
		if inY0+2 >= 0 && inY0+2 < inH {
			r := (inY0 + 2) * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+inX0*16:]).MulAdd(w20, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+1)*16:]).MulAdd(w21, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x16(inPlane[r+(inX0+2)*16:]).MulAdd(w22, acc)
			}
		}
		storeEp(acc, outOff)
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		outRowOff := outY * outRowStride
		if inY0 < 0 || inY0+3 > inH {
			for outX := range outW {
				borderPixel(inY0, outX, outRowOff+outX*16)
			}
			continue
		}

		r0 := inY0 * inRowStride
		r1 := (inY0 + 1) * inRowStride
		r2 := (inY0 + 2) * inRowStride

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*16)
		}

		outX := xIntStart
		if strideW == 1 {
			for ; outX+4 <= xIntEnd; outX += 4 {
				x0 := (outX - padLeft) * 16
				pB := uintptr(r0+x0) * 4
				p0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				p3 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				p5 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				a0 := p2.MulAdd(w02, p1.MulAdd(w01, p0.MulAdd(w00, vInit)))
				a1 := p3.MulAdd(w02, p2.MulAdd(w01, p1.MulAdd(w00, vInit)))
				a2 := p4.MulAdd(w02, p3.MulAdd(w01, p2.MulAdd(w00, vInit)))
				a3 := p5.MulAdd(w02, p4.MulAdd(w01, p3.MulAdd(w00, vInit)))

				pB = uintptr(r1+x0) * 4
				p0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				p3 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				p5 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				a0 = p2.MulAdd(w12, p1.MulAdd(w11, p0.MulAdd(w10, a0)))
				a1 = p3.MulAdd(w12, p2.MulAdd(w11, p1.MulAdd(w10, a1)))
				a2 = p4.MulAdd(w12, p3.MulAdd(w11, p2.MulAdd(w10, a2)))
				a3 = p5.MulAdd(w12, p4.MulAdd(w11, p3.MulAdd(w10, a3)))

				pB = uintptr(r2+x0) * 4
				p0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				p3 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				p5 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				a0 = p2.MulAdd(w22, p1.MulAdd(w21, p0.MulAdd(w20, a0)))
				a1 = p3.MulAdd(w22, p2.MulAdd(w21, p1.MulAdd(w20, a1)))
				a2 = p4.MulAdd(w22, p3.MulAdd(w21, p2.MulAdd(w20, a2)))
				a3 = p5.MulAdd(w22, p4.MulAdd(w21, p3.MulAdd(w20, a3)))

				off := outRowOff + outX*16
				storeEp(a0, off)
				storeEp(a1, off+16)
				storeEp(a2, off+32)
				storeEp(a3, off+48)
			}
		} else {
			for ; outX+4 <= xIntEnd; outX += 4 {
				x0 := (outX*2 - padLeft) * 16
				pB := uintptr(r0+x0) * 4
				p0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				a0 := p2.MulAdd(w02, p1.MulAdd(w01, p0.MulAdd(w00, vInit)))
				p3 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				a1 := p4.MulAdd(w02, p3.MulAdd(w01, p2.MulAdd(w00, vInit)))
				p5 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				p6 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+384)))
				a2 := p6.MulAdd(w02, p5.MulAdd(w01, p4.MulAdd(w00, vInit)))
				p7 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+448)))
				p8 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+512)))
				a3 := p8.MulAdd(w02, p7.MulAdd(w01, p6.MulAdd(w00, vInit)))

				pB = uintptr(r1+x0) * 4
				p0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				a0 = p2.MulAdd(w12, p1.MulAdd(w11, p0.MulAdd(w10, a0)))
				p3 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				a1 = p4.MulAdd(w12, p3.MulAdd(w11, p2.MulAdd(w10, a1)))
				p5 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				p6 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+384)))
				a2 = p6.MulAdd(w12, p5.MulAdd(w11, p4.MulAdd(w10, a2)))
				p7 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+448)))
				p8 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+512)))
				a3 = p8.MulAdd(w12, p7.MulAdd(w11, p6.MulAdd(w10, a3)))

				pB = uintptr(r2+x0) * 4
				p0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB)))
				p1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+64)))
				p2 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+128)))
				a0 = p2.MulAdd(w22, p1.MulAdd(w21, p0.MulAdd(w20, a0)))
				p3 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+192)))
				p4 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+256)))
				a1 = p4.MulAdd(w22, p3.MulAdd(w21, p2.MulAdd(w20, a1)))
				p5 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+320)))
				p6 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+384)))
				a2 = p6.MulAdd(w22, p5.MulAdd(w21, p4.MulAdd(w20, a2)))
				p7 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+448)))
				p8 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, pB+512)))
				a3 = p8.MulAdd(w22, p7.MulAdd(w21, p6.MulAdd(w20, a3)))

				off := outRowOff + outX*16
				storeEp(a0, off)
				storeEp(a1, off+16)
				storeEp(a2, off+32)
				storeEp(a3, off+48)
			}
		}

		for ; outX < xIntEnd; outX++ {
			x0 := (outX*strideW - padLeft) * 16
			acc := archsimd.LoadFloat32x16(inPlane[r0+x0:]).MulAdd(w00, vInit)
			acc = archsimd.LoadFloat32x16(inPlane[r0+x0+16:]).MulAdd(w01, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r0+x0+32:]).MulAdd(w02, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r1+x0:]).MulAdd(w10, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r1+x0+16:]).MulAdd(w11, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r1+x0+32:]).MulAdd(w12, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r2+x0:]).MulAdd(w20, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r2+x0+16:]).MulAdd(w21, acc)
			acc = archsimd.LoadFloat32x16(inPlane[r2+x0+32:]).MulAdd(w22, acc)
			storeEp(acc, outRowOff+outX*16)
		}

		for ; outX < outW; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*16)
		}
	}
}

func convNCHW16cDepthwiseGenericPlaneAVX512(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x16(0)
	vInit := vZero
	if len(biasBlock) > 0 {
		vInit = archsimd.LoadFloat32x16(biasBlock)
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x16(clampMin)
	vHi := archsimd.BroadcastFloat32x16(clampMax)

	xIntStart := 0
	if padLeft > 0 {
		xIntStart = min(outW, (padLeft+strideW-1)/strideW)
	}
	limitX := inW - kW + padLeft
	xIntEnd := xIntStart
	if limitX >= 0 {
		xIntEnd = min(outW, limitX/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	inRowStride := inW * 16
	outRowStride := outW * 16
	stepElems := strideW * 16

	storeEp := func(acc archsimd.Float32x16, outOff int) {
		if hasRes {
			acc = acc.Add(archsimd.LoadFloat32x16(resPlane[outOff:]))
		}
		if isRelu {
			acc = acc.Max(vZero)
		} else if isClamp {
			acc = acc.Max(vLo).Min(vHi)
		}
		acc.Store(outPlane[outOff:])
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		outRowOff := outY * outRowStride

		for outX := 0; outX < xIntStart; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				rOff := (inY0 + ky) * inRowStride
				wKyOff := ky * kW * 16
				for kx := kxStart; kx < kxEnd; kx++ {
					wVec := archsimd.LoadFloat32x16(wBlock[wKyOff+kx*16:])
					acc = archsimd.LoadFloat32x16(inPlane[rOff+(inX0+kx)*16:]).MulAdd(wVec, acc)
				}
			}
			storeEp(acc, outRowOff+outX*16)
		}

		outX := xIntStart
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0, a1, a2, a3 := vInit, vInit, vInit, vInit
			inX0Elems := (outX*strideW - padLeft) * 16
			for ky := kyStart; ky < kyEnd; ky++ {
				rOff := (inY0+ky)*inRowStride + inX0Elems
				wKyOff := ky * kW * 16
				for kx := range kW {
					wVec := archsimd.LoadFloat32x16(wBlock[wKyOff+kx*16:])
					p := rOff + kx*16
					a0 = archsimd.LoadFloat32x16(inPlane[p:]).MulAdd(wVec, a0)
					a1 = archsimd.LoadFloat32x16(inPlane[p+stepElems:]).MulAdd(wVec, a1)
					a2 = archsimd.LoadFloat32x16(inPlane[p+2*stepElems:]).MulAdd(wVec, a2)
					a3 = archsimd.LoadFloat32x16(inPlane[p+3*stepElems:]).MulAdd(wVec, a3)
				}
			}
			off := outRowOff + outX*16
			storeEp(a0, off)
			storeEp(a1, off+16)
			storeEp(a2, off+32)
			storeEp(a3, off+48)
		}

		for ; outX < outW; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				rOff := (inY0 + ky) * inRowStride
				wKyOff := ky * kW * 16
				for kx := kxStart; kx < kxEnd; kx++ {
					wVec := archsimd.LoadFloat32x16(wBlock[wKyOff+kx*16:])
					acc = archsimd.LoadFloat32x16(inPlane[rOff+(inX0+kx)*16:]).MulAdd(wVec, acc)
				}
			}
			storeEp(acc, outRowOff+outX*16)
		}
	}
}
