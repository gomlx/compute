// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func convNCHW8cDepthwise3x3RowNEONAsm(
	r0, r1, r2, wPtr, outPtr, biasPtr, resPtr unsafe.Pointer,
	nPixels, strideW int, flags int64, clampMin, clampMax float32,
)

func convNCHW8cDepthwisePlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if kH == 3 && kW == 3 && (strideW == 1 || strideW == 2) {
		convNCHW8cDepthwise3x3PlaneNEON(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft,
			biasBlock, resPlane, flags, clampMin, clampMax,
		)
		return
	}
	if kW == 5 && (strideW == 1 || strideW == 2) {
		convNCHW8cDepthwiseKW5PlaneNEON(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft,
			biasBlock, resPlane, flags, clampMin, clampMax,
		)
		return
	}
	convNCHW8cDepthwiseGenericPlaneNEON(
		inPlane, wBlock, outPlane,
		inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft,
		biasBlock, resPlane, flags, clampMin, clampMax,
	)
}

func convNCHW8cDepthwise3x3PlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x4(0)
	initLo, initHi := vZero, vZero
	var biasPtr unsafe.Pointer
	if len(biasBlock) > 0 {
		initLo = archsimd.LoadFloat32x4(biasBlock[0:])
		initHi = archsimd.LoadFloat32x4(biasBlock[4:])
		biasPtr = unsafe.Pointer(unsafe.SliceData(biasBlock))
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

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
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(lo, hi archsimd.Float32x4, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			lo = lo.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff))))
			hi = hi.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+16))))
		}
		if isRelu {
			lo = lo.Max(vZero)
			hi = hi.Max(vZero)
		} else if isClamp {
			lo = lo.Max(vLo).Min(vHi)
			hi = hi.Max(vLo).Min(vHi)
		}
		lo.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff)))
		hi.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+16)))
	}

	borderPixel := func(inY0, outX, outOff int) {
		aLo, aHi := initLo, initHi
		inX0 := outX*strideW - padLeft
		for ky := range 3 {
			inY := inY0 + ky
			if inY < 0 || inY >= inH {
				continue
			}
			r := inY * inRowStride
			wRow := ky * 3 * 8
			for kx := range 3 {
				inX := inX0 + kx
				if inX < 0 || inX >= inW {
					continue
				}
				inOff := r + inX*8
				wOff := wRow + kx*8
				aLo = archsimd.LoadFloat32x4(inPlane[inOff:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff:]), aLo)
				aHi = archsimd.LoadFloat32x4(inPlane[inOff+4:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+4:]), aHi)
			}
		}
		storeEp(aLo, aHi, outOff)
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

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*8)
		}

		if nInt := xIntEnd - xIntStart; nInt > 0 {
			x0 := (xIntStart*strideW - padLeft) * 8
			r0Ptr := unsafe.Add(inPtr, uintptr(inY0*inRowStride+x0)*4)
			r1Ptr := unsafe.Add(inPtr, uintptr((inY0+1)*inRowStride+x0)*4)
			r2Ptr := unsafe.Add(inPtr, uintptr((inY0+2)*inRowStride+x0)*4)
			outIntOff := uintptr(outRowOff+xIntStart*8) * 4
			var rPtr unsafe.Pointer
			if hasRes {
				rPtr = unsafe.Add(resPtr, outIntOff)
			}
			convNCHW8cDepthwise3x3RowNEONAsm(
				r0Ptr, r1Ptr, r2Ptr, wPtr,
				unsafe.Add(outPtr, outIntOff), biasPtr, rPtr,
				nInt, strideW, flags, clampMin, clampMax,
			)
		}

		for outX := xIntEnd; outX < outW; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*8)
		}
	}
}

func convNCHW8cDepthwiseGenericPlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x4(0)
	initLo, initHi := vZero, vZero
	if len(biasBlock) > 0 {
		initLo = archsimd.LoadFloat32x4(biasBlock[0:])
		initHi = archsimd.LoadFloat32x4(biasBlock[4:])
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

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

	storeEp := func(lo, hi archsimd.Float32x4, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			lo = lo.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff))))
			hi = hi.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+16))))
		}
		if isRelu {
			lo = lo.Max(vZero)
			hi = hi.Max(vZero)
		} else if isClamp {
			lo = lo.Max(vLo).Min(vHi)
			hi = hi.Max(vLo).Min(vHi)
		}
		lo.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff)))
		hi.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+16)))
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		outRowOff := outY * outRowStride

		for outX := 0; outX < xIntStart; outX++ {
			aLo, aHi := initLo, initHi
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				inRow := (inY0 + ky) * inRowStride
				wRow := ky * kW * 8
				for kx := kxStart; kx < kxEnd; kx++ {
					wOff := wRow + kx*8
					inOff := inRow + (inX0+kx)*8
					aLo = archsimd.LoadFloat32x4(inPlane[inOff:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff:]), aLo)
					aHi = archsimd.LoadFloat32x4(inPlane[inOff+4:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+4:]), aHi)
				}
			}
			storeEp(aLo, aHi, outRowOff+outX*8)
		}

		outX := xIntStart
		stepBytes := uintptr(strideW) * 32
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0Lo, a0Hi := initLo, initHi
			a1Lo, a1Hi := initLo, initHi
			a2Lo, a2Hi := initLo, initHi
			a3Lo, a3Hi := initLo, initHi
			inX0 := outX*strideW - padLeft
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowB := uintptr((inY0+ky)*inRowStride+inX0*8) * 4
				wRowB := uintptr(ky*kW) * 32
				for kx := range kW {
					wB := wRowB + uintptr(kx)*32
					wLo := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB)))
					wHi := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB+16)))
					pB := inRowB + uintptr(kx)*32
					a0Lo = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB))).MulAdd(wLo, a0Lo)
					a0Hi = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+16))).MulAdd(wHi, a0Hi)
					a1Lo = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+stepBytes))).MulAdd(wLo, a1Lo)
					a1Hi = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+stepBytes+16))).MulAdd(wHi, a1Hi)
					a2Lo = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+2*stepBytes))).MulAdd(wLo, a2Lo)
					a2Hi = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+2*stepBytes+16))).MulAdd(wHi, a2Hi)
					a3Lo = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+3*stepBytes))).MulAdd(wLo, a3Lo)
					a3Hi = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+3*stepBytes+16))).MulAdd(wHi, a3Hi)
				}
			}
			off := outRowOff + outX*8
			storeEp(a0Lo, a0Hi, off)
			storeEp(a1Lo, a1Hi, off+8)
			storeEp(a2Lo, a2Hi, off+16)
			storeEp(a3Lo, a3Hi, off+24)
		}

		for ; outX < outW; outX++ {
			aLo, aHi := initLo, initHi
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				inRow := (inY0 + ky) * inRowStride
				wRow := ky * kW * 8
				for kx := kxStart; kx < kxEnd; kx++ {
					wOff := wRow + kx*8
					inOff := inRow + (inX0+kx)*8
					aLo = archsimd.LoadFloat32x4(inPlane[inOff:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff:]), aLo)
					aHi = archsimd.LoadFloat32x4(inPlane[inOff+4:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+4:]), aHi)
				}
			}
			storeEp(aLo, aHi, outRowOff+outX*8)
		}
	}
}
