// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

func convNCHW8cDepthwisePlaneAVX2(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if kH == 3 && kW == 3 && (strideW == 1 || strideW == 2) {
		convNCHW8cDepthwise3x3PlaneAVX2(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft,
			biasBlock, resPlane, flags, clampMin, clampMax,
		)
		return
	}
	convNCHW8cDepthwiseGenericPlaneAVX2(
		inPlane, wBlock, outPlane,
		inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft,
		biasBlock, resPlane, flags, clampMin, clampMax,
	)
}

func convNCHW8cDepthwise3x3PlaneAVX2(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	// Pin all 9 Float32x8 weights (9 YMMs) + 4 output accumulators (4 YMMs) +
	// 1 sliding input vector (1 YMM) + vInit (1 YMM) = 15 YMMs (zero spills).
	w00 := archsimd.LoadFloat32x8(wBlock[0*8:])
	w01 := archsimd.LoadFloat32x8(wBlock[1*8:])
	w02 := archsimd.LoadFloat32x8(wBlock[2*8:])
	w10 := archsimd.LoadFloat32x8(wBlock[3*8:])
	w11 := archsimd.LoadFloat32x8(wBlock[4*8:])
	w12 := archsimd.LoadFloat32x8(wBlock[5*8:])
	w20 := archsimd.LoadFloat32x8(wBlock[6*8:])
	w21 := archsimd.LoadFloat32x8(wBlock[7*8:])
	w22 := archsimd.LoadFloat32x8(wBlock[8*8:])

	vZero := archsimd.BroadcastFloat32x8(0)
	vInit := vZero
	if len(biasBlock) > 0 {
		vInit = archsimd.LoadFloat32x8(biasBlock)
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x8(clampMin)
	vHi := archsimd.BroadcastFloat32x8(clampMax)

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

	inRowStride := inW * 8
	outRowStride := outW * 8
	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(acc archsimd.Float32x8, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(resPtr, bOff))))
		}
		if isRelu {
			acc = acc.Max(vZero)
		} else if isClamp {
			acc = acc.Max(vLo).Min(vHi)
		}
		acc.StoreArray((*[8]float32)(unsafe.Add(outPtr, bOff)))
	}

	borderPixel := func(inY0, outX, outOff int) {
		acc := vInit
		inX0 := outX*strideW - padLeft
		if inY0 >= 0 && inY0 < inH {
			r := inY0 * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+inX0*8:]).MulAdd(w00, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+1)*8:]).MulAdd(w01, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+2)*8:]).MulAdd(w02, acc)
			}
		}
		if inY0+1 >= 0 && inY0+1 < inH {
			r := (inY0 + 1) * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+inX0*8:]).MulAdd(w10, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+1)*8:]).MulAdd(w11, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+2)*8:]).MulAdd(w12, acc)
			}
		}
		if inY0+2 >= 0 && inY0+2 < inH {
			r := (inY0 + 2) * inRowStride
			if inX0 >= 0 && inX0 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+inX0*8:]).MulAdd(w20, acc)
			}
			if inX0+1 >= 0 && inX0+1 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+1)*8:]).MulAdd(w21, acc)
			}
			if inX0+2 >= 0 && inX0+2 < inW {
				acc = archsimd.LoadFloat32x8(inPlane[r+(inX0+2)*8:]).MulAdd(w22, acc)
			}
		}
		storeEp(acc, outOff)
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		outRowOff := outY * outRowStride
		if inY0 < 0 || inY0+3 > inH {
			for outX := range outW {
				borderPixel(inY0, outX, outRowOff+outX*8)
			}
			continue
		}

		r0 := inY0 * inRowStride
		r1 := (inY0 + 1) * inRowStride
		r2 := (inY0 + 2) * inRowStride

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*8)
		}

		outX := xIntStart
		if strideW == 1 {
			for ; outX+4 <= xIntEnd; outX += 4 {
				x0 := (outX - padLeft) * 8

				// Row 0: single sliding register p keeps register pressure <= 15 YMMs.
				pB := uintptr(r0+x0) * 4
				p := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w01, a0)
				a1 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w02, a0)
				a1 = p.MulAdd(w01, a1)
				a2 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w02, a1)
				a2 = p.MulAdd(w01, a2)
				a3 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a2 = p.MulAdd(w02, a2)
				a3 = p.MulAdd(w01, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a3 = p.MulAdd(w02, a3)

				// Row 1
				pB = uintptr(r1+x0) * 4
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 = p.MulAdd(w10, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w11, a0)
				a1 = p.MulAdd(w10, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w12, a0)
				a1 = p.MulAdd(w11, a1)
				a2 = p.MulAdd(w10, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w12, a1)
				a2 = p.MulAdd(w11, a2)
				a3 = p.MulAdd(w10, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a2 = p.MulAdd(w12, a2)
				a3 = p.MulAdd(w11, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a3 = p.MulAdd(w12, a3)

				// Row 2
				pB = uintptr(r2+x0) * 4
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 = p.MulAdd(w20, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w21, a0)
				a1 = p.MulAdd(w20, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w22, a0)
				a1 = p.MulAdd(w21, a1)
				a2 = p.MulAdd(w20, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w22, a1)
				a2 = p.MulAdd(w21, a2)
				a3 = p.MulAdd(w20, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a2 = p.MulAdd(w22, a2)
				a3 = p.MulAdd(w21, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a3 = p.MulAdd(w22, a3)

				off := outRowOff + outX*8
				storeEp(a0, off)
				storeEp(a1, off+8)
				storeEp(a2, off+16)
				storeEp(a3, off+24)
			}
		} else {
			// strideW == 2
			for ; outX+4 <= xIntEnd; outX += 4 {
				x0 := (outX*2 - padLeft) * 8

				pB := uintptr(r0+x0) * 4
				p := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w01, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w02, a0)
				a1 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w01, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a1 = p.MulAdd(w02, a1)
				a2 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a2 = p.MulAdd(w01, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+192)))
				a2 = p.MulAdd(w02, a2)
				a3 := p.MulAdd(w00, vInit)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+224)))
				a3 = p.MulAdd(w01, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+256)))
				a3 = p.MulAdd(w02, a3)

				pB = uintptr(r1+x0) * 4
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 = p.MulAdd(w10, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w11, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w12, a0)
				a1 = p.MulAdd(w10, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w11, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a1 = p.MulAdd(w12, a1)
				a2 = p.MulAdd(w10, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a2 = p.MulAdd(w11, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+192)))
				a2 = p.MulAdd(w12, a2)
				a3 = p.MulAdd(w10, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+224)))
				a3 = p.MulAdd(w11, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+256)))
				a3 = p.MulAdd(w12, a3)

				pB = uintptr(r2+x0) * 4
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB)))
				a0 = p.MulAdd(w20, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32)))
				a0 = p.MulAdd(w21, a0)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64)))
				a0 = p.MulAdd(w22, a0)
				a1 = p.MulAdd(w20, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+96)))
				a1 = p.MulAdd(w21, a1)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+128)))
				a1 = p.MulAdd(w22, a1)
				a2 = p.MulAdd(w20, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+160)))
				a2 = p.MulAdd(w21, a2)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+192)))
				a2 = p.MulAdd(w22, a2)
				a3 = p.MulAdd(w20, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+224)))
				a3 = p.MulAdd(w21, a3)
				p = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+256)))
				a3 = p.MulAdd(w22, a3)

				off := outRowOff + outX*8
				storeEp(a0, off)
				storeEp(a1, off+8)
				storeEp(a2, off+16)
				storeEp(a3, off+24)
			}
		}

		for ; outX < xIntEnd; outX++ {
			x0 := (outX*strideW - padLeft) * 8
			pB := uintptr(r0+x0) * 4
			acc := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB))).MulAdd(w00, vInit)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32))).MulAdd(w01, acc)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64))).MulAdd(w02, acc)
			pB = uintptr(r1+x0) * 4
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB))).MulAdd(w10, acc)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32))).MulAdd(w11, acc)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64))).MulAdd(w12, acc)
			pB = uintptr(r2+x0) * 4
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB))).MulAdd(w20, acc)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+32))).MulAdd(w21, acc)
			acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+64))).MulAdd(w22, acc)
			storeEp(acc, outRowOff+outX*8)
		}

		for ; outX < outW; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*8)
		}
	}
}

func convNCHW8cDepthwiseGenericPlaneAVX2(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x8(0)
	vInit := vZero
	if len(biasBlock) > 0 {
		vInit = archsimd.LoadFloat32x8(biasBlock)
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x8(clampMin)
	vHi := archsimd.BroadcastFloat32x8(clampMax)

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

	inRowStride := inW * 8
	outRowStride := outW * 8
	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(acc archsimd.Float32x8, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(resPtr, bOff))))
		}
		if isRelu {
			acc = acc.Max(vZero)
		} else if isClamp {
			acc = acc.Max(vLo).Min(vHi)
		}
		acc.StoreArray((*[8]float32)(unsafe.Add(outPtr, bOff)))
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
				inRow := (inY0 + ky) * inRowStride
				wRow := ky * kW * 8
				for kx := kxStart; kx < kxEnd; kx++ {
					wVec := archsimd.LoadFloat32x8(wBlock[wRow+kx*8:])
					inVec := archsimd.LoadFloat32x8(inPlane[inRow+(inX0+kx)*8:])
					acc = inVec.MulAdd(wVec, acc)
				}
			}
			storeEp(acc, outRowOff+outX*8)
		}

		outX := xIntStart
		stepBytes := uintptr(strideW) * 32
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0, a1, a2, a3 := vInit, vInit, vInit, vInit
			inX0 := outX*strideW - padLeft
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowB := uintptr((inY0+ky)*inRowStride+inX0*8) * 4
				wRowB := uintptr(ky*kW) * 32
				for kx := range kW {
					wVec := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(wPtr, wRowB+uintptr(kx)*32)))
					pB := inRowB + uintptr(kx)*32
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB))).MulAdd(wVec, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+stepBytes))).MulAdd(wVec, a1)
					a2 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+2*stepBytes))).MulAdd(wVec, a2)
					a3 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, pB+3*stepBytes))).MulAdd(wVec, a3)
				}
			}
			off := outRowOff + outX*8
			storeEp(a0, off)
			storeEp(a1, off+8)
			storeEp(a2, off+16)
			storeEp(a3, off+24)
		}

		for ; outX < outW; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				inRow := (inY0 + ky) * inRowStride
				wRow := ky * kW * 8
				for kx := kxStart; kx < kxEnd; kx++ {
					wVec := archsimd.LoadFloat32x8(wBlock[wRow+kx*8:])
					inVec := archsimd.LoadFloat32x8(inPlane[inRow+(inX0+kx)*8:])
					acc = inVec.MulAdd(wVec, acc)
				}
			}
			storeEp(acc, outRowOff+outX*8)
		}
	}
}
