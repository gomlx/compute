// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

type nchwcDW3x3PlaneArgs struct {
	R0Ptr      unsafe.Pointer
	R1Ptr      unsafe.Pointer
	R2Ptr      unsafe.Pointer
	WPtr       unsafe.Pointer
	OutPtr     unsafe.Pointer
	BiasPtr    unsafe.Pointer
	ResPtr     unsafe.Pointer
	Count      int64
	NumRows    int64
	InRowStep  int64
	OutRowStep int64
	Flags      int64
	ClampMin   float32
	ClampMax   float32
}

//go:noescape
func convNCHW16cDW3x3PlaneS1AVX512Asm(args *nchwcDW3x3PlaneArgs)

//go:noescape
func convNCHW16cDW3x3PlaneS2AVX512Asm(args *nchwcDW3x3PlaneArgs)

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
	if kW == 5 && (strideW == 1 || strideW == 2) {
		convNCHW16cDepthwiseKW5PlaneAVX512(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft,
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
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var biasPtr, resPtr unsafe.Pointer
	if len(biasBlock) > 0 {
		biasPtr = unsafe.Pointer(unsafe.SliceData(biasBlock))
	}
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	var planeArgs nchwcDW3x3PlaneArgs
	planeArgs.WPtr = wPtr
	planeArgs.BiasPtr = biasPtr
	planeArgs.Flags = flags
	planeArgs.ClampMin = clampMin
	planeArgs.ClampMax = clampMax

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

	// Compute interior Y range [yIntStart, yIntEnd) within [yStart, yEnd).
	yIntStart := yStart
	if padTop > 0 {
		yIntStart = max(yStart, min(yEnd, (padTop+strideH-1)/strideH))
	}
	limitY := inH - 3 + padTop
	yIntEnd := yIntStart
	if limitY >= 0 {
		yIntEnd = max(yIntStart, min(yEnd, limitY/strideH+1))
	}

	// Top border rows.
	for outY := yStart; outY < yIntStart; outY++ {
		inY0 := outY*strideH - padTop
		outRowOff := outY * outRowStride
		for outX := range outW {
			borderPixel(inY0, outX, outRowOff+outX*16)
		}
	}

	// Interior rows: single assembly call for the entire interior rectangle!
	if nRows := yIntEnd - yIntStart; nRows > 0 {
		if nInt := xIntEnd - xIntStart; nInt > 0 {
			inY0 := yIntStart*strideH - padTop
			x0 := (xIntStart*strideW - padLeft) * 16
			outIntOff := uintptr(yIntStart*outRowStride+xIntStart*16) * 4
			planeArgs.R0Ptr = unsafe.Add(inPtr, uintptr(inY0*inRowStride+x0)*4)
			planeArgs.R1Ptr = unsafe.Add(inPtr, uintptr((inY0+1)*inRowStride+x0)*4)
			planeArgs.R2Ptr = unsafe.Add(inPtr, uintptr((inY0+2)*inRowStride+x0)*4)
			planeArgs.OutPtr = unsafe.Add(outPtr, outIntOff)
			if hasRes {
				planeArgs.ResPtr = unsafe.Add(resPtr, outIntOff)
			} else {
				planeArgs.ResPtr = nil
			}
			planeArgs.Count = int64(nInt)
			planeArgs.NumRows = int64(nRows)
			planeArgs.InRowStep = int64((strideH*inW - nInt*strideW) * 16 * 4)
			planeArgs.OutRowStep = int64((outW - nInt) * 16 * 4)
			if strideW == 1 {
				convNCHW16cDW3x3PlaneS1AVX512Asm(&planeArgs)
			} else {
				convNCHW16cDW3x3PlaneS2AVX512Asm(&planeArgs)
			}
		}
		if xIntStart > 0 || xIntEnd < outW {
			for outY := yIntStart; outY < yIntEnd; outY++ {
				inY0 := outY*strideH - padTop
				outRowOff := outY * outRowStride
				for outX := 0; outX < xIntStart; outX++ {
					borderPixel(inY0, outX, outRowOff+outX*16)
				}
				for outX := xIntEnd; outX < outW; outX++ {
					borderPixel(inY0, outX, outRowOff+outX*16)
				}
			}
		}
	}

	// Bottom border rows.
	for outY := yIntEnd; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		outRowOff := outY * outRowStride
		for outX := range outW {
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
