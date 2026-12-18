// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

type nchwcDWKW5RowArgs struct {
	InPtr      unsafe.Pointer
	WPtr       unsafe.Pointer
	OutPtr     unsafe.Pointer
	BiasPtr    unsafe.Pointer
	ResPtr     unsafe.Pointer
	Count      int64
	KyCount    int64
	InRowBytes int64
	Flags      int64
	ClampMin   float32
	ClampMax   float32
}

//go:noescape
func convNCHW8cDWKW5RowS1AVX2Asm(args *nchwcDWKW5RowArgs)

//go:noescape
func convNCHW8cDWKW5RowS2AVX2Asm(args *nchwcDWKW5RowArgs)

// convNCHW8cDepthwiseKW5PlaneAVX2 executes NCHW8c depthwise 2D convolution for any kH with
// kW == 5 and strideW in {1, 2}. All interior pixels (across both interior and border Y rows)
// execute in a single pass via AVX2 assembly (4/1-pixel unrolled, 14 YMMs, zero spills).
func convNCHW8cDepthwiseKW5PlaneAVX2(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if yStart >= yEnd || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}
	vZero := archsimd.BroadcastFloat32x8(0)
	vInit := vZero
	var biasPtr unsafe.Pointer
	if len(biasBlock) > 0 {
		vInit = archsimd.LoadFloat32x8(biasBlock)
		biasPtr = unsafe.Pointer(unsafe.SliceData(biasBlock))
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
	limitX := inW - 5 + padLeft
	xIntEnd := xIntStart
	if limitX >= 0 {
		xIntEnd = min(outW, limitX/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	const vecBytes = uintptr(32)
	inRowBytes := uintptr(inW) * vecBytes
	outRowBytes := uintptr(outW) * vecBytes
	wRowBytes := uintptr(5) * vecBytes
	nInt := xIntEnd - xIntStart

	applyEp := func(acc archsimd.Float32x8, off uintptr) archsimd.Float32x8 {
		if hasRes {
			acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(resPtr, off))))
		}
		if isRelu {
			acc = acc.Max(vZero)
		} else if isClamp {
			acc = acc.Max(vLo).Min(vHi)
		}
		return acc
	}

	borderPixel := func(inY0, kyStart, kyEnd, outX int, outOff uintptr) {
		acc := vInit
		inX0 := outX*strideW - padLeft
		kxStart := max(0, -inX0)
		kxEnd := min(5, inW-inX0)
		for ky := kyStart; ky < kyEnd; ky++ {
			rOff := uintptr(inY0+ky) * inRowBytes
			wOff := uintptr(ky) * wRowBytes
			for kx := kxStart; kx < kxEnd; kx++ {
				inV := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, rOff+uintptr(inX0+kx)*vecBytes)))
				wV := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(wPtr, wOff+uintptr(kx)*vecBytes)))
				acc = inV.MulAdd(wV, acc)
			}
		}
		applyEp(acc, outOff).StoreArray((*[8]float32)(unsafe.Add(outPtr, outOff)))
	}

	var args nchwcDWKW5RowArgs
	args.BiasPtr = biasPtr
	args.Count = int64(nInt)
	args.InRowBytes = int64(inRowBytes)
	args.Flags = flags
	args.ClampMin = clampMin
	args.ClampMax = clampMax
	inXBase := xIntStart*strideW - padLeft

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes

		if kyStart >= kyEnd {
			for outX := range outW {
				off := outRowOff + uintptr(outX)*vecBytes
				applyEp(vInit, off).StoreArray((*[8]float32)(unsafe.Add(outPtr, off)))
			}
			continue
		}

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*vecBytes)
		}

		if nInt > 0 {
			outIntOff := outRowOff + uintptr(xIntStart)*vecBytes
			args.InPtr = unsafe.Add(inPtr, uintptr(inY0+kyStart)*inRowBytes+uintptr(inXBase)*vecBytes)
			args.WPtr = unsafe.Add(wPtr, uintptr(kyStart)*wRowBytes)
			args.OutPtr = unsafe.Add(outPtr, outIntOff)
			if hasRes {
				args.ResPtr = unsafe.Add(resPtr, outIntOff)
			} else {
				args.ResPtr = nil
			}
			args.KyCount = int64(kyEnd - kyStart)
			if strideW == 1 {
				convNCHW8cDWKW5RowS1AVX2Asm(&args)
			} else {
				convNCHW8cDWKW5RowS2AVX2Asm(&args)
			}
		}

		for outX := xIntEnd; outX < outW; outX++ {
			borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*vecBytes)
		}
	}
}
