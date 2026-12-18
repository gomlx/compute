// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/conv"
)

// convNCHW8cDepthwiseKW5PlaneNEON executes NCHW8c depthwise 2D convolution for any kH with
// kW == 5 and strideW in {1, 2}. It loops ky-outer per output row so all 5×2 = 10 Float32x4
// weight halves stay pinned in NEON V-registers across the entire width, and unrolls 2 pixels
// (20 V-regs live out of 32, zero spills, zero slice bounds checks).
func convNCHW8cDepthwiseKW5PlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if yStart >= yEnd || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}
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

	const blkBytes = uintptr(32)
	inRowBytes := uintptr(inW) * blkBytes
	outRowBytes := uintptr(outW) * blkBytes
	wRowBytes := uintptr(5) * blkBytes
	nInt := xIntEnd - xIntStart

	loadInPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
		return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16)))
	}
	loadWPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
		return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, off))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, off+16)))
	}
	loadOutPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
		return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(outPtr, off))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(outPtr, off+16)))
	}
	storeOutPair := func(off uintptr, lo, hi archsimd.Float32x4) {
		lo.StoreArray((*[4]float32)(unsafe.Add(outPtr, off)))
		hi.StoreArray((*[4]float32)(unsafe.Add(outPtr, off+16)))
	}
	applyEp := func(lo, hi archsimd.Float32x4, off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
		if hasRes {
			lo = lo.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, off))))
			hi = hi.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, off+16))))
		}
		if isRelu {
			lo = lo.Max(vZero)
			hi = hi.Max(vZero)
		} else if isClamp {
			lo = lo.Max(vLo).Min(vHi)
			hi = hi.Max(vLo).Min(vHi)
		}
		return lo, hi
	}

	borderPixel := func(inY0, kyStart, kyEnd, outX int, outOff uintptr) {
		aLo, aHi := initLo, initHi
		inX0 := outX*strideW - padLeft
		kxStart := max(0, -inX0)
		kxEnd := min(5, inW-inX0)
		for ky := kyStart; ky < kyEnd; ky++ {
			rOff := uintptr(inY0+ky) * inRowBytes
			wOff := uintptr(ky) * wRowBytes
			for kx := kxStart; kx < kxEnd; kx++ {
				inLo, inHi := loadInPair(rOff + uintptr(inX0+kx)*blkBytes)
				wLo, wHi := loadWPair(wOff + uintptr(kx)*blkBytes)
				aLo = inLo.MulAdd(wLo, aLo)
				aHi = inHi.MulAdd(wHi, aHi)
			}
		}
		aLo, aHi = applyEp(aLo, aHi, outOff)
		storeOutPair(outOff, aLo, aHi)
	}

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes

		if kyStart >= kyEnd {
			for outX := range outW {
				off := outRowOff + uintptr(outX)*blkBytes
				lo, hi := applyEp(initLo, initHi, off)
				storeOutPair(off, lo, hi)
			}
			continue
		}

		for outX := 0; outX < xIntStart; outX++ {
			borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*blkBytes)
		}

		if nInt > 0 {
			inXBase := xIntStart*strideW - padLeft
			outIntOff := outRowOff + uintptr(xIntStart)*blkBytes
			for ky := kyStart; ky < kyEnd; ky++ {
				isFirst := ky == kyStart
				isLast := ky == kyEnd-1
				wOff := uintptr(ky) * wRowBytes
				w0Lo, w0Hi := loadWPair(wOff)
				w1Lo, w1Hi := loadWPair(wOff + blkBytes)
				w2Lo, w2Hi := loadWPair(wOff + 2*blkBytes)
				w3Lo, w3Hi := loadWPair(wOff + 3*blkBytes)
				w4Lo, w4Hi := loadWPair(wOff + 4*blkBytes)
				inIntOff := uintptr(inY0+ky)*inRowBytes + uintptr(inXBase)*blkBytes

				p := 0
				if strideW == 1 {
					for ; p+2 <= nInt; p += 2 {
						oOff := outIntOff + uintptr(p)*blkBytes
						iOff := inIntOff + uintptr(p)*blkBytes
						a0Lo, a0Hi := initLo, initHi
						a1Lo, a1Hi := initLo, initHi
						if !isFirst {
							a0Lo, a0Hi = loadOutPair(oOff)
							a1Lo, a1Hi = loadOutPair(oOff + blkBytes)
						}
						xLo, xHi := loadInPair(iOff)
						a0Lo = xLo.MulAdd(w0Lo, a0Lo)
						a0Hi = xHi.MulAdd(w0Hi, a0Hi)

						xLo, xHi = loadInPair(iOff + blkBytes)
						a0Lo = xLo.MulAdd(w1Lo, a0Lo)
						a0Hi = xHi.MulAdd(w1Hi, a0Hi)
						a1Lo = xLo.MulAdd(w0Lo, a1Lo)
						a1Hi = xHi.MulAdd(w0Hi, a1Hi)

						xLo, xHi = loadInPair(iOff + 2*blkBytes)
						a0Lo = xLo.MulAdd(w2Lo, a0Lo)
						a0Hi = xHi.MulAdd(w2Hi, a0Hi)
						a1Lo = xLo.MulAdd(w1Lo, a1Lo)
						a1Hi = xHi.MulAdd(w1Hi, a1Hi)

						xLo, xHi = loadInPair(iOff + 3*blkBytes)
						a0Lo = xLo.MulAdd(w3Lo, a0Lo)
						a0Hi = xHi.MulAdd(w3Hi, a0Hi)
						a1Lo = xLo.MulAdd(w2Lo, a1Lo)
						a1Hi = xHi.MulAdd(w2Hi, a1Hi)

						xLo, xHi = loadInPair(iOff + 4*blkBytes)
						a0Lo = xLo.MulAdd(w4Lo, a0Lo)
						a0Hi = xHi.MulAdd(w4Hi, a0Hi)
						a1Lo = xLo.MulAdd(w3Lo, a1Lo)
						a1Hi = xHi.MulAdd(w3Hi, a1Hi)

						xLo, xHi = loadInPair(iOff + 5*blkBytes)
						a1Lo = xLo.MulAdd(w4Lo, a1Lo)
						a1Hi = xHi.MulAdd(w4Hi, a1Hi)

						if isLast {
							a0Lo, a0Hi = applyEp(a0Lo, a0Hi, oOff)
							a1Lo, a1Hi = applyEp(a1Lo, a1Hi, oOff+blkBytes)
						}
						storeOutPair(oOff, a0Lo, a0Hi)
						storeOutPair(oOff+blkBytes, a1Lo, a1Hi)
					}
				}
				stepBytes := uintptr(strideW) * blkBytes
				for ; p < nInt; p++ {
					oOff := outIntOff + uintptr(p)*blkBytes
					iOff := inIntOff + uintptr(p)*stepBytes
					aLo, aHi := initLo, initHi
					if !isFirst {
						aLo, aHi = loadOutPair(oOff)
					}
					xLo, xHi := loadInPair(iOff)
					aLo = xLo.MulAdd(w0Lo, aLo)
					aHi = xHi.MulAdd(w0Hi, aHi)
					xLo, xHi = loadInPair(iOff + blkBytes)
					aLo = xLo.MulAdd(w1Lo, aLo)
					aHi = xHi.MulAdd(w1Hi, aHi)
					xLo, xHi = loadInPair(iOff + 2*blkBytes)
					aLo = xLo.MulAdd(w2Lo, aLo)
					aHi = xHi.MulAdd(w2Hi, aHi)
					xLo, xHi = loadInPair(iOff + 3*blkBytes)
					aLo = xLo.MulAdd(w3Lo, aLo)
					aHi = xHi.MulAdd(w3Hi, aHi)
					xLo, xHi = loadInPair(iOff + 4*blkBytes)
					aLo = xLo.MulAdd(w4Lo, aLo)
					aHi = xHi.MulAdd(w4Hi, aHi)
					if isLast {
						aLo, aHi = applyEp(aLo, aHi, oOff)
					}
					storeOutPair(oOff, aLo, aHi)
				}
			}
		}

		for outX := xIntEnd; outX < outW; outX++ {
			borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*blkBytes)
		}
	}
}

// convNCHW16cDepthwiseKW5PlaneNEON executes NCHW16c depthwise 2D convolution on ARM64 (SME layout)
// for any kH with kW == 5 and strideW in {1, 2}. Each 16-channel block is processed in two 8-channel
// sub-passes (lo 8 channels + hi 8 channels) so all 10 weight V-regs stay pinned without spilling.
func convNCHW16cDepthwiseKW5PlaneNEON(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	if yStart >= yEnd || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}
	vZero := archsimd.BroadcastFloat32x4(0)
	hasBias := len(biasBlock) > 0
	hasRes := len(resPlane) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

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

	const blkBytes = uintptr(64)
	inRowBytes := uintptr(inW) * blkBytes
	outRowBytes := uintptr(outW) * blkBytes
	wRowBytes := uintptr(5) * blkBytes
	nInt := xIntEnd - xIntStart

	for half := range 2 {
		halfOff := uintptr(half) * 32
		initLo, initHi := vZero, vZero
		if hasBias {
			initLo = archsimd.LoadFloat32x4(biasBlock[half*8:])
			initHi = archsimd.LoadFloat32x4(biasBlock[half*8+4:])
		}
		loadInPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
			o := off + halfOff
			return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, o))),
				archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, o+16)))
		}
		loadWPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
			o := off + halfOff
			return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, o))),
				archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(wPtr, o+16)))
		}
		loadOutPair := func(off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
			o := off + halfOff
			return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(outPtr, o))),
				archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(outPtr, o+16)))
		}
		storeOutPair := func(off uintptr, lo, hi archsimd.Float32x4) {
			o := off + halfOff
			lo.StoreArray((*[4]float32)(unsafe.Add(outPtr, o)))
			hi.StoreArray((*[4]float32)(unsafe.Add(outPtr, o+16)))
		}
		applyEp := func(lo, hi archsimd.Float32x4, off uintptr) (archsimd.Float32x4, archsimd.Float32x4) {
			if hasRes {
				o := off + halfOff
				lo = lo.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, o))))
				hi = hi.Add(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(resPtr, o+16))))
			}
			if isRelu {
				lo = lo.Max(vZero)
				hi = hi.Max(vZero)
			} else if isClamp {
				lo = lo.Max(vLo).Min(vHi)
				hi = hi.Max(vLo).Min(vHi)
			}
			return lo, hi
		}
		borderPixel := func(inY0, kyStart, kyEnd, outX int, outOff uintptr) {
			aLo, aHi := initLo, initHi
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(5, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				rOff := uintptr(inY0+ky) * inRowBytes
				wOff := uintptr(ky) * wRowBytes
				for kx := kxStart; kx < kxEnd; kx++ {
					inLo, inHi := loadInPair(rOff + uintptr(inX0+kx)*blkBytes)
					wLo, wHi := loadWPair(wOff + uintptr(kx)*blkBytes)
					aLo = inLo.MulAdd(wLo, aLo)
					aHi = inHi.MulAdd(wHi, aHi)
				}
			}
			aLo, aHi = applyEp(aLo, aHi, outOff)
			storeOutPair(outOff, aLo, aHi)
		}

		for outY := yStart; outY < yEnd; outY++ {
			inY0 := outY*strideH - padTop
			kyStart := max(0, -inY0)
			kyEnd := min(kH, inH-inY0)
			outRowOff := uintptr(outY) * outRowBytes
			if kyStart >= kyEnd {
				for outX := range outW {
					off := outRowOff + uintptr(outX)*blkBytes
					lo, hi := applyEp(initLo, initHi, off)
					storeOutPair(off, lo, hi)
				}
				continue
			}
			for outX := 0; outX < xIntStart; outX++ {
				borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*blkBytes)
			}
			if nInt > 0 {
				inXBase := xIntStart*strideW - padLeft
				outIntOff := outRowOff + uintptr(xIntStart)*blkBytes
				for ky := kyStart; ky < kyEnd; ky++ {
					isFirst := ky == kyStart
					isLast := ky == kyEnd-1
					wOff := uintptr(ky) * wRowBytes
					w0Lo, w0Hi := loadWPair(wOff)
					w1Lo, w1Hi := loadWPair(wOff + blkBytes)
					w2Lo, w2Hi := loadWPair(wOff + 2*blkBytes)
					w3Lo, w3Hi := loadWPair(wOff + 3*blkBytes)
					w4Lo, w4Hi := loadWPair(wOff + 4*blkBytes)
					inIntOff := uintptr(inY0+ky)*inRowBytes + uintptr(inXBase)*blkBytes

					p := 0
					if strideW == 1 {
						for ; p+2 <= nInt; p += 2 {
							oOff := outIntOff + uintptr(p)*blkBytes
							iOff := inIntOff + uintptr(p)*blkBytes
							a0Lo, a0Hi := initLo, initHi
							a1Lo, a1Hi := initLo, initHi
							if !isFirst {
								a0Lo, a0Hi = loadOutPair(oOff)
								a1Lo, a1Hi = loadOutPair(oOff + blkBytes)
							}
							xLo, xHi := loadInPair(iOff)
							a0Lo = xLo.MulAdd(w0Lo, a0Lo)
							a0Hi = xHi.MulAdd(w0Hi, a0Hi)

							xLo, xHi = loadInPair(iOff + blkBytes)
							a0Lo = xLo.MulAdd(w1Lo, a0Lo)
							a0Hi = xHi.MulAdd(w1Hi, a0Hi)
							a1Lo = xLo.MulAdd(w0Lo, a1Lo)
							a1Hi = xHi.MulAdd(w0Hi, a1Hi)

							xLo, xHi = loadInPair(iOff + 2*blkBytes)
							a0Lo = xLo.MulAdd(w2Lo, a0Lo)
							a0Hi = xHi.MulAdd(w2Hi, a0Hi)
							a1Lo = xLo.MulAdd(w1Lo, a1Lo)
							a1Hi = xHi.MulAdd(w1Hi, a1Hi)

							xLo, xHi = loadInPair(iOff + 3*blkBytes)
							a0Lo = xLo.MulAdd(w3Lo, a0Lo)
							a0Hi = xHi.MulAdd(w3Hi, a0Hi)
							a1Lo = xLo.MulAdd(w2Lo, a1Lo)
							a1Hi = xHi.MulAdd(w2Hi, a1Hi)

							xLo, xHi = loadInPair(iOff + 4*blkBytes)
							a0Lo = xLo.MulAdd(w4Lo, a0Lo)
							a0Hi = xHi.MulAdd(w4Hi, a0Hi)
							a1Lo = xLo.MulAdd(w3Lo, a1Lo)
							a1Hi = xHi.MulAdd(w3Hi, a1Hi)

							xLo, xHi = loadInPair(iOff + 5*blkBytes)
							a1Lo = xLo.MulAdd(w4Lo, a1Lo)
							a1Hi = xHi.MulAdd(w4Hi, a1Hi)

							if isLast {
								a0Lo, a0Hi = applyEp(a0Lo, a0Hi, oOff)
								a1Lo, a1Hi = applyEp(a1Lo, a1Hi, oOff+blkBytes)
							}
							storeOutPair(oOff, a0Lo, a0Hi)
							storeOutPair(oOff+blkBytes, a1Lo, a1Hi)
						}
					}
					stepBytes := uintptr(strideW) * blkBytes
					for ; p < nInt; p++ {
						oOff := outIntOff + uintptr(p)*blkBytes
						iOff := inIntOff + uintptr(p)*stepBytes
						aLo, aHi := initLo, initHi
						if !isFirst {
							aLo, aHi = loadOutPair(oOff)
						}
						xLo, xHi := loadInPair(iOff)
						aLo = xLo.MulAdd(w0Lo, aLo)
						aHi = xHi.MulAdd(w0Hi, aHi)
						xLo, xHi = loadInPair(iOff + blkBytes)
						aLo = xLo.MulAdd(w1Lo, aLo)
						aHi = xHi.MulAdd(w1Hi, aHi)
						xLo, xHi = loadInPair(iOff + 2*blkBytes)
						aLo = xLo.MulAdd(w2Lo, aLo)
						aHi = xHi.MulAdd(w2Hi, aHi)
						xLo, xHi = loadInPair(iOff + 3*blkBytes)
						aLo = xLo.MulAdd(w3Lo, aLo)
						aHi = xHi.MulAdd(w3Hi, aHi)
						xLo, xHi = loadInPair(iOff + 4*blkBytes)
						aLo = xLo.MulAdd(w4Lo, aLo)
						aHi = xHi.MulAdd(w4Hi, aHi)
						if isLast {
							aLo, aHi = applyEp(aLo, aHi, oOff)
						}
						storeOutPair(oOff, aLo, aHi)
					}
				}
			}
			for outX := xIntEnd; outX < outW; outX++ {
				borderPixel(inY0, kyStart, kyEnd, outX, outRowOff+uintptr(outX)*blkBytes)
			}
		}
	}
}
