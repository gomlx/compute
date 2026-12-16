// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func convNCHW16cDepthwise3x3HalfRowNEONAsm(
	r0, r1, r2, wPtr, outPtr, biasPtr, resPtr unsafe.Pointer,
	nPixels, strideW int, flags int64, clampMin, clampMax float32,
)

//go:noescape
func reorderBlockToNCHW16cFullNEONAsm(src, dst unsafe.Pointer, hw int)

//go:noescape
func reorderBlockFromNCHW16cFullNEONAsm(src, dst unsafe.Pointer, hw int)

func reorderBlockToNCHW16cNEON(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	p := 0
	if validC == 16 && hw >= 4 {
		reorderBlockToNCHW16cFullNEONAsm(
			unsafe.Pointer(unsafe.SliceData(src)),
			unsafe.Pointer(unsafe.SliceData(dst)),
			hw,
		)
		p = hw &^ 3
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

func reorderBlockFromNCHW16cNEON(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	p := 0
	if validC == 16 && hw >= 4 {
		reorderBlockFromNCHW16cFullNEONAsm(
			unsafe.Pointer(unsafe.SliceData(src)),
			unsafe.Pointer(unsafe.SliceData(dst)),
			hw,
		)
		p = hw &^ 3
	}
	if p < hw {
		for c := range validC {
			dstRow := dst[c*hw:]
			for px := p; px < hw; px++ {
				dstRow[px] = src[px*16+c]
			}
		}
	}
}

func reduceSumBlockNCHW16cNEON(plane, out []float32, validC, hw int) {
	a0 := archsimd.BroadcastFloat32x4(0)
	a1, a2, a3 := a0, a0, a0
	for p := range hw {
		off := p * 16
		a0 = a0.Add(archsimd.LoadFloat32x4(plane[off:]))
		a1 = a1.Add(archsimd.LoadFloat32x4(plane[off+4:]))
		a2 = a2.Add(archsimd.LoadFloat32x4(plane[off+8:]))
		a3 = a3.Add(archsimd.LoadFloat32x4(plane[off+12:]))
	}
	if validC == 16 {
		a0.Store(out[0:])
		a1.Store(out[4:])
		a2.Store(out[8:])
		a3.Store(out[12:])
		return
	}
	var tmp [16]float32
	a0.StoreArray((*[4]float32)(tmp[0:4]))
	a1.StoreArray((*[4]float32)(tmp[4:8]))
	a2.StoreArray((*[4]float32)(tmp[8:12]))
	a3.StoreArray((*[4]float32)(tmp[12:16]))
	copy(out[:validC], tmp[:validC])
}

func reduceWindowPlaneNCHW16cNEON(
	inP, outP []float32,
	inH, inW, outH, outW, winH, winW, strideH, strideW, padTop, padLeft int,
	redType compute.ReduceOpType, initVal float32,
) {
	if outH <= 0 || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}
	inPtr := unsafe.Pointer(unsafe.SliceData(inP))
	outPtr := unsafe.Pointer(unsafe.SliceData(outP))
	inRowBytes := uintptr(inW) * 64
	outRowBytes := uintptr(outW) * 64
	vInit := archsimd.BroadcastFloat32x4(initVal)

	for outY := range outH {
		inY0 := outY*strideH - padTop
		wyStart := max(0, -inY0)
		wyEnd := min(winH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes
		for outX := range outW {
			inX0 := outX*strideW - padLeft
			wxStart := max(0, -inX0)
			wxEnd := min(winW, inW-inX0)
			a0, a1, a2, a3 := vInit, vInit, vInit, vInit
			switch redType {
			case compute.ReduceOpMax:
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						off := rowOff + uintptr(inX0+wx)*64
						v0 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off)))
						v1 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16)))
						v2 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+32)))
						v3 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+48)))
						a0 = v0.IfElse(v0.NotEqual(v0), a0.Max(v0))
						a1 = v1.IfElse(v1.NotEqual(v1), a1.Max(v1))
						a2 = v2.IfElse(v2.NotEqual(v2), a2.Max(v2))
						a3 = v3.IfElse(v3.NotEqual(v3), a3.Max(v3))
					}
				}
			case compute.ReduceOpMin:
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						off := rowOff + uintptr(inX0+wx)*64
						v0 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off)))
						v1 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16)))
						v2 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+32)))
						v3 := archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+48)))
						a0 = v0.IfElse(v0.NotEqual(v0), a0.Min(v0))
						a1 = v1.IfElse(v1.NotEqual(v1), a1.Min(v1))
						a2 = v2.IfElse(v2.NotEqual(v2), a2.Min(v2))
						a3 = v3.IfElse(v3.NotEqual(v3), a3.Min(v3))
					}
				}
			default: // Sum
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						off := rowOff + uintptr(inX0+wx)*64
						a0 = a0.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off))))
						a1 = a1.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16))))
						a2 = a2.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+32))))
						a3 = a3.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+48))))
					}
				}
			}
			dOff := outRowOff + uintptr(outX)*64
			a0.StoreArray((*[4]float32)(unsafe.Add(outPtr, dOff)))
			a1.StoreArray((*[4]float32)(unsafe.Add(outPtr, dOff+16)))
			a2.StoreArray((*[4]float32)(unsafe.Add(outPtr, dOff+32)))
			a3.StoreArray((*[4]float32)(unsafe.Add(outPtr, dOff+48)))
		}
	}
}

func convNCHW16cDepthwisePlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if kH == 3 && kW == 3 && (strideW == 1 || strideW == 2) {
		convNCHW16cDepthwise3x3PlaneNEON(
			inPlane, wBlock, outPlane,
			inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft,
			biasBlock, resPlane, flags, clampMin, clampMax,
		)
		return
	}
	convNCHW16cDepthwiseGenericPlaneNEON(
		inPlane, wBlock, outPlane,
		inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft,
		biasBlock, resPlane, flags, clampMin, clampMax,
	)
}

func convNCHW16cDepthwise3x3PlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x4(0)
	i0, i1, i2, i3 := vZero, vZero, vZero, vZero
	var biasPtr unsafe.Pointer
	if len(biasBlock) > 0 {
		i0 = archsimd.LoadFloat32x4(biasBlock[0:])
		i1 = archsimd.LoadFloat32x4(biasBlock[4:])
		i2 = archsimd.LoadFloat32x4(biasBlock[8:])
		i3 = archsimd.LoadFloat32x4(biasBlock[12:])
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

	inRowStride := inW * 16
	outRowStride := outW * 16
	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(a0, a1, a2, a3 archsimd.Float32x4, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			a0 = a0.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff))))
			a1 = a1.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+16))))
			a2 = a2.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+32))))
			a3 = a3.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+48))))
		}
		if isRelu {
			a0, a1, a2, a3 = a0.Max(vZero), a1.Max(vZero), a2.Max(vZero), a3.Max(vZero)
		} else if isClamp {
			a0 = a0.Max(vLo).Min(vHi)
			a1 = a1.Max(vLo).Min(vHi)
			a2 = a2.Max(vLo).Min(vHi)
			a3 = a3.Max(vLo).Min(vHi)
		}
		a0.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff)))
		a1.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+16)))
		a2.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+32)))
		a3.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+48)))
	}

	borderPixel := func(inY0, outX, outOff int) {
		a0, a1, a2, a3 := i0, i1, i2, i3
		inX0 := outX*strideW - padLeft
		for ky := range 3 {
			inY := inY0 + ky
			if inY < 0 || inY >= inH {
				continue
			}
			r := inY * inRowStride
			wRow := ky * 3 * 16
			for kx := range 3 {
				inX := inX0 + kx
				if inX < 0 || inX >= inW {
					continue
				}
				inOff := r + inX*16
				wOff := wRow + kx*16
				a0 = archsimd.LoadFloat32x4(inPlane[inOff:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff:]), a0)
				a1 = archsimd.LoadFloat32x4(inPlane[inOff+4:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+4:]), a1)
				a2 = archsimd.LoadFloat32x4(inPlane[inOff+8:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+8:]), a2)
				a3 = archsimd.LoadFloat32x4(inPlane[inOff+12:]).MulAdd(archsimd.LoadFloat32x4(wBlock[wOff+12:]), a3)
			}
		}
		storeEp(a0, a1, a2, a3, outOff)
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

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*16)
		}

		if nInt := xIntEnd - xIntStart; nInt > 0 {
			x0 := (xIntStart*strideW - padLeft) * 16
			r0Ptr := unsafe.Add(inPtr, uintptr(inY0*inRowStride+x0)*4)
			r1Ptr := unsafe.Add(inPtr, uintptr((inY0+1)*inRowStride+x0)*4)
			r2Ptr := unsafe.Add(inPtr, uintptr((inY0+2)*inRowStride+x0)*4)
			outIntOff := uintptr(outRowOff+xIntStart*16) * 4
			oPtr := unsafe.Add(outPtr, outIntOff)
			var rPtr, rPtrHi, bPtrHi unsafe.Pointer
			if hasRes {
				rPtr = unsafe.Add(resPtr, outIntOff)
				rPtrHi = unsafe.Add(rPtr, 32)
			}
			if biasPtr != nil {
				bPtrHi = unsafe.Add(biasPtr, 32)
			}
			// Pass 0: channels 0..7
			convNCHW16cDepthwise3x3HalfRowNEONAsm(
				r0Ptr, r1Ptr, r2Ptr, wPtr,
				oPtr, biasPtr, rPtr,
				nInt, strideW, flags, clampMin, clampMax,
			)
			// Pass 1: channels 8..15
			convNCHW16cDepthwise3x3HalfRowNEONAsm(
				unsafe.Add(r0Ptr, 32), unsafe.Add(r1Ptr, 32), unsafe.Add(r2Ptr, 32), unsafe.Add(wPtr, 32),
				unsafe.Add(oPtr, 32), bPtrHi, rPtrHi,
				nInt, strideW, flags, clampMin, clampMax,
			)
		}

		for outX := xIntEnd; outX < outW; outX++ {
			borderPixel(inY0, outX, outRowOff+outX*16)
		}
	}
}

func convNCHW16cDepthwiseGenericPlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	vZero := archsimd.BroadcastFloat32x4(0)
	i0, i1, i2, i3 := vZero, vZero, vZero, vZero
	if len(biasBlock) > 0 {
		i0 = archsimd.LoadFloat32x4(biasBlock[0:])
		i1 = archsimd.LoadFloat32x4(biasBlock[4:])
		i2 = archsimd.LoadFloat32x4(biasBlock[8:])
		i3 = archsimd.LoadFloat32x4(biasBlock[12:])
	}
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

	inRowStride := inW * 16
	outRowStride := outW * 16
	inPtr := unsafe.Pointer(unsafe.SliceData(inPlane))
	wPtr := unsafe.Pointer(unsafe.SliceData(wBlock))
	outPtr := unsafe.Pointer(unsafe.SliceData(outPlane))
	var resPtr unsafe.Pointer
	if hasRes {
		resPtr = unsafe.Pointer(unsafe.SliceData(resPlane))
	}

	storeEp := func(a0, a1, a2, a3 archsimd.Float32x4, outOff int) {
		bOff := uintptr(outOff) * 4
		if hasRes {
			a0 = a0.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff))))
			a1 = a1.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+16))))
			a2 = a2.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+32))))
			a3 = a3.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, bOff+48))))
		}
		if isRelu {
			a0, a1, a2, a3 = a0.Max(vZero), a1.Max(vZero), a2.Max(vZero), a3.Max(vZero)
		} else if isClamp {
			a0 = a0.Max(vLo).Min(vHi)
			a1 = a1.Max(vLo).Min(vHi)
			a2 = a2.Max(vLo).Min(vHi)
			a3 = a3.Max(vLo).Min(vHi)
		}
		a0.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff)))
		a1.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+16)))
		a2.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+32)))
		a3.StoreArray((*[4]float32)(unsafe.Add(outPtr, bOff+48)))
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		outRowOff := outY * outRowStride
		for outX := range outW {
			a0, a1, a2, a3 := i0, i1, i2, i3
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowB := uintptr((inY0+ky)*inRowStride) * 4
				wRowB := uintptr(ky*kW) * 64
				for kx := kxStart; kx < kxEnd; kx++ {
					wB := wRowB + uintptr(kx)*64
					pB := inRowB + uintptr(inX0+kx)*64
					a0 = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB))).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB))), a0)
					a1 = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+16))).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB+16))), a1)
					a2 = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+32))).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB+32))), a2)
					a3 = archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, pB+48))).MulAdd(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, wB+48))), a3)
				}
			}
			storeEp(a0, a1, a2, a3, outRowOff+outX*16)
		}
	}
}

func convNCHW16cStemRowNEON(
	inBatch []float32, inC, inH, inW int,
	packedW []float32, ocBlocks, kH, kW, strideH, strideW, padTop, padLeft int,
	outBatch []float32, outH, outW, outY int,
	bias []float32, resBatch []float32,
	flags int64, clampMin, clampMax float32,
) {
	inY0 := outY*strideH - padTop
	kyStart := max(0, -inY0)
	kyEnd := min(kH, inH-inY0)
	inPlaneStride := inH * inW
	kHW := kH * kW
	outBlockStride := outH * outW * 16

	hasBias := len(bias) > 0
	hasRes := len(resBatch) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vZero := archsimd.BroadcastFloat32x4(0)
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

	storeEp := func(a0, a1, a2, a3 archsimd.Float32x4, off int) {
		if hasRes {
			a0 = a0.Add(archsimd.LoadFloat32x4(resBatch[off:]))
			a1 = a1.Add(archsimd.LoadFloat32x4(resBatch[off+4:]))
			a2 = a2.Add(archsimd.LoadFloat32x4(resBatch[off+8:]))
			a3 = a3.Add(archsimd.LoadFloat32x4(resBatch[off+12:]))
		}
		if isRelu {
			a0, a1, a2, a3 = a0.Max(vZero), a1.Max(vZero), a2.Max(vZero), a3.Max(vZero)
		} else if isClamp {
			a0 = a0.Max(vLo).Min(vHi)
			a1 = a1.Max(vLo).Min(vHi)
			a2 = a2.Max(vLo).Min(vHi)
			a3 = a3.Max(vLo).Min(vHi)
		}
		a0.Store(outBatch[off:])
		a1.Store(outBatch[off+4:])
		a2.Store(outBatch[off+8:])
		a3.Store(outBatch[off+12:])
	}

	xIntStart := 0
	if padLeft > 0 {
		xIntStart = min(outW, (padLeft+strideW-1)/strideW)
	}
	limit := inW - kW + padLeft
	xIntEnd := xIntStart
	if limit >= 0 {
		xIntEnd = min(outW, limit/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	for ocb := range ocBlocks {
		wOCBase := ocb * inC * kHW * 16
		outRowBase := ocb*outBlockStride + outY*outW*16
		i0, i1, i2, i3 := vZero, vZero, vZero, vZero
		if hasBias {
			i0 = archsimd.LoadFloat32x4(bias[ocb*16:])
			i1 = archsimd.LoadFloat32x4(bias[ocb*16+4:])
			i2 = archsimd.LoadFloat32x4(bias[ocb*16+8:])
			i3 = archsimd.LoadFloat32x4(bias[ocb*16+12:])
		}
		for outX := 0; outX < xIntStart; outX++ {
			a0, a1, a2, a3 := i0, i1, i2, i3
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*16
					for kx := kxStart; kx < kxEnd; kx++ {
						vIn := archsimd.BroadcastFloat32x4(inBatch[rowBase+inX0+kx])
						wOff := wKyBase + kx*16
						a0 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff:]), a0)
						a1 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+4:]), a1)
						a2 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+8:]), a2)
						a3 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+12:]), a3)
					}
				}
			}
			storeEp(a0, a1, a2, a3, outRowBase+outX*16)
		}
		outX := xIntStart
		for ; outX+4 <= xIntEnd; outX += 4 {
			p00, p01, p02, p03 := i0, i1, i2, i3
			p10, p11, p12, p13 := i0, i1, i2, i3
			p20, p21, p22, p23 := i0, i1, i2, i3
			p30, p31, p32, p33 := i0, i1, i2, i3
			inX0 := outX*strideW - padLeft
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW + inX0
					wKyBase := wICBase + ky*kW*16
					for kx := range kW {
						wOff := wKyBase + kx*16
						w0 := archsimd.LoadFloat32x4(packedW[wOff:])
						w1 := archsimd.LoadFloat32x4(packedW[wOff+4:])
						w2 := archsimd.LoadFloat32x4(packedW[wOff+8:])
						w3 := archsimd.LoadFloat32x4(packedW[wOff+12:])
						p := rowBase + kx
						x0 := archsimd.BroadcastFloat32x4(inBatch[p])
						x1 := archsimd.BroadcastFloat32x4(inBatch[p+strideW])
						x2 := archsimd.BroadcastFloat32x4(inBatch[p+2*strideW])
						x3 := archsimd.BroadcastFloat32x4(inBatch[p+3*strideW])
						p00, p01, p02, p03 = x0.MulAdd(w0, p00), x0.MulAdd(w1, p01), x0.MulAdd(w2, p02), x0.MulAdd(w3, p03)
						p10, p11, p12, p13 = x1.MulAdd(w0, p10), x1.MulAdd(w1, p11), x1.MulAdd(w2, p12), x1.MulAdd(w3, p13)
						p20, p21, p22, p23 = x2.MulAdd(w0, p20), x2.MulAdd(w1, p21), x2.MulAdd(w2, p22), x2.MulAdd(w3, p23)
						p30, p31, p32, p33 = x3.MulAdd(w0, p30), x3.MulAdd(w1, p31), x3.MulAdd(w2, p32), x3.MulAdd(w3, p33)
					}
				}
			}
			off := outRowBase + outX*16
			storeEp(p00, p01, p02, p03, off)
			storeEp(p10, p11, p12, p13, off+16)
			storeEp(p20, p21, p22, p23, off+32)
			storeEp(p30, p31, p32, p33, off+48)
		}
		for ; outX < outW; outX++ {
			a0, a1, a2, a3 := i0, i1, i2, i3
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*16
					for kx := kxStart; kx < kxEnd; kx++ {
						vIn := archsimd.BroadcastFloat32x4(inBatch[rowBase+inX0+kx])
						wOff := wKyBase + kx*16
						a0 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff:]), a0)
						a1 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+4:]), a1)
						a2 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+8:]), a2)
						a3 = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+12:]), a3)
					}
				}
			}
			storeEp(a0, a1, a2, a3, outRowBase+outX*16)
		}
	}
}
