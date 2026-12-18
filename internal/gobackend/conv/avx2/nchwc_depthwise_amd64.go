// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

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
func convNCHW8cDW3x3PlaneS1AVX2Asm(args *nchwcDW3x3PlaneArgs)

//go:noescape
func convNCHW8cDW3x3PlaneS2AVX2Asm(args *nchwcDW3x3PlaneArgs)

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
	if kW == 5 && (strideW == 1 || strideW == 2) {
		convNCHW8cDepthwiseKW5PlaneAVX2(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft,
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
			borderPixel(inY0, outX, outRowOff+outX*8)
		}
	}

	// Interior rows: single assembly call for the entire interior rectangle!
	if nRows := yIntEnd - yIntStart; nRows > 0 {
		if nInt := xIntEnd - xIntStart; nInt > 0 {
			inY0 := yIntStart*strideH - padTop
			x0 := (xIntStart*strideW - padLeft) * 8
			outIntOff := uintptr(yIntStart*outRowStride+xIntStart*8) * 4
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
			planeArgs.InRowStep = int64((strideH*inW - nInt*strideW) * 8 * 4)
			planeArgs.OutRowStep = int64((outW - nInt) * 8 * 4)
			if strideW == 1 {
				convNCHW8cDW3x3PlaneS1AVX2Asm(&planeArgs)
			} else {
				convNCHW8cDW3x3PlaneS2AVX2Asm(&planeArgs)
			}
		}
		if xIntStart > 0 || xIntEnd < outW {
			for outY := yIntStart; outY < yIntEnd; outY++ {
				inY0 := outY*strideH - padTop
				outRowOff := outY * outRowStride
				for outX := 0; outX < xIntStart; outX++ {
					borderPixel(inY0, outX, outRowOff+outX*8)
				}
				for outX := xIntEnd; outX < outW; outX++ {
					borderPixel(inY0, outX, outRowOff+outX*8)
				}
			}
		}
	}

	// Bottom border rows.
	for outY := yIntEnd; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		outRowOff := outY * outRowStride
		for outX := range outW {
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
