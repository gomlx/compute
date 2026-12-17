// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute"
)

func maxNaN4(a, b archsimd.Float32x4) archsimd.Float32x4 {
	return a.IfElse(a.NotEqual(a), b.IfElse(b.NotEqual(b), a.Max(b)))
}

func reduceWindowPlaneNCHW8cNEON(
	inP, outP []float32,
	inH, inW, outH, outW, winH, winW, strideH, strideW, padTop, padLeft int,
	redType compute.ReduceOpType, initVal float32,
) {
	if outH <= 0 || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}
	inPtr := unsafe.Pointer(unsafe.SliceData(inP))
	outPtr := unsafe.Pointer(unsafe.SliceData(outP))
	inRowBytes := uintptr(inW) * 32
	outRowBytes := uintptr(outW) * 32
	vInit := archsimd.BroadcastFloat32x4(initVal)

	loadPair := func(rowOff uintptr, col int) (archsimd.Float32x4, archsimd.Float32x4) {
		off := rowOff + uintptr(col)*32
		return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16)))
	}
	storePair := func(rowOff uintptr, col int, lo, hi archsimd.Float32x4) {
		off := rowOff + uintptr(col)*32
		lo.StoreArray((*[4]float32)(unsafe.Add(outPtr, off)))
		hi.StoreArray((*[4]float32)(unsafe.Add(outPtr, off+16)))
	}

	genericPixel := func(inY0, wyStart, wyEnd int, outRowOff uintptr, outX int) {
		inX0 := outX*strideW - padLeft
		wxStart := max(0, -inX0)
		wxEnd := min(winW, inW-inX0)
		accLo, accHi := vInit, vInit
		switch redType {
		case compute.ReduceOpMax:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					vLo, vHi := loadPair(rowOff, inX0+wx)
					accLo = maxNaN4(accLo, vLo)
					accHi = maxNaN4(accHi, vHi)
				}
			}
		case compute.ReduceOpMin:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					vLo, vHi := loadPair(rowOff, inX0+wx)
					accLo = accLo.IfElse(accLo.NotEqual(accLo), vLo.IfElse(vLo.NotEqual(vLo), accLo.Min(vLo)))
					accHi = accHi.IfElse(accHi.NotEqual(accHi), vHi.IfElse(vHi.NotEqual(vHi), accHi.Min(vHi)))
				}
			}
		default: // Sum
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					vLo, vHi := loadPair(rowOff, inX0+wx)
					accLo = accLo.Add(vLo)
					accHi = accHi.Add(vHi)
				}
			}
		}
		storePair(outRowOff, outX, accLo, accHi)
	}

	xIntStart := 0
	if padLeft > 0 {
		xIntStart = min(outW, (padLeft+strideW-1)/strideW)
	}
	limitX := inW - winW + padLeft
	xIntEnd := xIntStart
	if limitX >= 0 {
		xIntEnd = min(outW, limitX/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	if winH == 2 && winW == 2 && (strideW == 1 || strideW == 2) &&
		(redType == compute.ReduceOpMax || redType == compute.ReduceOpSum) {
		for outY := range outH {
			inY0 := outY*strideH - padTop
			wyStart := max(0, -inY0)
			wyEnd := min(winH, inH-inY0)
			outRowOff := uintptr(outY) * outRowBytes
			if inY0 < 0 || inY0+2 > inH {
				for outX := range outW {
					genericPixel(inY0, wyStart, wyEnd, outRowOff, outX)
				}
				continue
			}
			for outX := 0; outX < xIntStart; outX++ {
				genericPixel(inY0, 0, 2, outRowOff, outX)
			}
			r0 := uintptr(inY0) * inRowBytes
			r1 := uintptr(inY0+1) * inRowBytes
			outX := xIntStart
			if redType == compute.ReduceOpMax {
				if strideW == 1 {
					for ; outX+2 <= xIntEnd; outX += 2 {
						x := outX - padLeft
						a0, b0 := loadPair(r0, x)
						c0, d0 := loadPair(r1, x)
						v0Lo, v0Hi := maxNaN4(a0, c0), maxNaN4(b0, d0)
						a1, b1 := loadPair(r0, x+1)
						c1, d1 := loadPair(r1, x+1)
						v1Lo, v1Hi := maxNaN4(a1, c1), maxNaN4(b1, d1)
						a2, b2 := loadPair(r0, x+2)
						c2, d2 := loadPair(r1, x+2)
						v2Lo, v2Hi := maxNaN4(a2, c2), maxNaN4(b2, d2)
						storePair(outRowOff, outX, maxNaN4(v0Lo, v1Lo), maxNaN4(v0Hi, v1Hi))
						storePair(outRowOff, outX+1, maxNaN4(v1Lo, v2Lo), maxNaN4(v1Hi, v2Hi))
					}
				} else {
					for ; outX+2 <= xIntEnd; outX += 2 {
						x := outX*2 - padLeft
						a0, b0 := loadPair(r0, x)
						c0, d0 := loadPair(r1, x)
						v0Lo, v0Hi := maxNaN4(a0, c0), maxNaN4(b0, d0)
						a1, b1 := loadPair(r0, x+1)
						c1, d1 := loadPair(r1, x+1)
						v1Lo, v1Hi := maxNaN4(a1, c1), maxNaN4(b1, d1)
						a2, b2 := loadPair(r0, x+2)
						c2, d2 := loadPair(r1, x+2)
						v2Lo, v2Hi := maxNaN4(a2, c2), maxNaN4(b2, d2)
						a3, b3 := loadPair(r0, x+3)
						c3, d3 := loadPair(r1, x+3)
						v3Lo, v3Hi := maxNaN4(a3, c3), maxNaN4(b3, d3)
						storePair(outRowOff, outX, maxNaN4(v0Lo, v1Lo), maxNaN4(v0Hi, v1Hi))
						storePair(outRowOff, outX+1, maxNaN4(v2Lo, v3Lo), maxNaN4(v2Hi, v3Hi))
					}
				}
			} else {
				if strideW == 1 {
					for ; outX+2 <= xIntEnd; outX += 2 {
						x := outX - padLeft
						a0, b0 := loadPair(r0, x)
						c0, d0 := loadPair(r1, x)
						v0Lo, v0Hi := a0.Add(c0), b0.Add(d0)
						a1, b1 := loadPair(r0, x+1)
						c1, d1 := loadPair(r1, x+1)
						v1Lo, v1Hi := a1.Add(c1), b1.Add(d1)
						a2, b2 := loadPair(r0, x+2)
						c2, d2 := loadPair(r1, x+2)
						v2Lo, v2Hi := a2.Add(c2), b2.Add(d2)
						storePair(outRowOff, outX, v0Lo.Add(v1Lo), v0Hi.Add(v1Hi))
						storePair(outRowOff, outX+1, v1Lo.Add(v2Lo), v1Hi.Add(v2Hi))
					}
				} else {
					for ; outX+2 <= xIntEnd; outX += 2 {
						x := outX*2 - padLeft
						a0, b0 := loadPair(r0, x)
						c0, d0 := loadPair(r1, x)
						v0Lo, v0Hi := a0.Add(c0), b0.Add(d0)
						a1, b1 := loadPair(r0, x+1)
						c1, d1 := loadPair(r1, x+1)
						v1Lo, v1Hi := a1.Add(c1), b1.Add(d1)
						a2, b2 := loadPair(r0, x+2)
						c2, d2 := loadPair(r1, x+2)
						v2Lo, v2Hi := a2.Add(c2), b2.Add(d2)
						a3, b3 := loadPair(r0, x+3)
						c3, d3 := loadPair(r1, x+3)
						v3Lo, v3Hi := a3.Add(c3), b3.Add(d3)
						storePair(outRowOff, outX, v0Lo.Add(v1Lo), v0Hi.Add(v1Hi))
						storePair(outRowOff, outX+1, v2Lo.Add(v3Lo), v2Hi.Add(v3Hi))
					}
				}
			}
			for ; outX < outW; outX++ {
				genericPixel(inY0, 0, 2, outRowOff, outX)
			}
		}
		return
	}

	for outY := range outH {
		inY0 := outY*strideH - padTop
		wyStart := max(0, -inY0)
		wyEnd := min(winH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes
		for outX := range outW {
			genericPixel(inY0, wyStart, wyEnd, outRowOff, outX)
		}
	}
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

	loadQuad := func(rowOff uintptr, col int) (archsimd.Float32x4, archsimd.Float32x4, archsimd.Float32x4, archsimd.Float32x4) {
		off := rowOff + uintptr(col)*64
		return archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+16))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+32))),
			archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(inPtr, off+48)))
	}
	storeQuad := func(rowOff uintptr, col int, a0, a1, a2, a3 archsimd.Float32x4) {
		off := rowOff + uintptr(col)*64
		a0.StoreArray((*[4]float32)(unsafe.Add(outPtr, off)))
		a1.StoreArray((*[4]float32)(unsafe.Add(outPtr, off+16)))
		a2.StoreArray((*[4]float32)(unsafe.Add(outPtr, off+32)))
		a3.StoreArray((*[4]float32)(unsafe.Add(outPtr, off+48)))
	}

	genericPixel := func(inY0, wyStart, wyEnd int, outRowOff uintptr, outX int) {
		inX0 := outX*strideW - padLeft
		wxStart := max(0, -inX0)
		wxEnd := min(winW, inW-inX0)
		a0, a1, a2, a3 := vInit, vInit, vInit, vInit
		switch redType {
		case compute.ReduceOpMax:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					v0, v1, v2, v3 := loadQuad(rowOff, inX0+wx)
					a0, a1, a2, a3 = maxNaN4(a0, v0), maxNaN4(a1, v1), maxNaN4(a2, v2), maxNaN4(a3, v3)
				}
			}
		case compute.ReduceOpMin:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					v0, v1, v2, v3 := loadQuad(rowOff, inX0+wx)
					a0 = a0.IfElse(a0.NotEqual(a0), v0.IfElse(v0.NotEqual(v0), a0.Min(v0)))
					a1 = a1.IfElse(a1.NotEqual(a1), v1.IfElse(v1.NotEqual(v1), a1.Min(v1)))
					a2 = a2.IfElse(a2.NotEqual(a2), v2.IfElse(v2.NotEqual(v2), a2.Min(v2)))
					a3 = a3.IfElse(a3.NotEqual(a3), v3.IfElse(v3.NotEqual(v3), a3.Min(v3)))
				}
			}
		default: // Sum
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					v0, v1, v2, v3 := loadQuad(rowOff, inX0+wx)
					a0, a1, a2, a3 = a0.Add(v0), a1.Add(v1), a2.Add(v2), a3.Add(v3)
				}
			}
		}
		storeQuad(outRowOff, outX, a0, a1, a2, a3)
	}

	xIntStart := 0
	if padLeft > 0 {
		xIntStart = min(outW, (padLeft+strideW-1)/strideW)
	}
	limitX := inW - winW + padLeft
	xIntEnd := xIntStart
	if limitX >= 0 {
		xIntEnd = min(outW, limitX/strideW+1)
		if xIntEnd < xIntStart {
			xIntEnd = xIntStart
		}
	}

	if winH == 2 && winW == 2 && (strideW == 1 || strideW == 2) &&
		(redType == compute.ReduceOpMax || redType == compute.ReduceOpSum) {
		for outY := range outH {
			inY0 := outY*strideH - padTop
			wyStart := max(0, -inY0)
			wyEnd := min(winH, inH-inY0)
			outRowOff := uintptr(outY) * outRowBytes
			if inY0 < 0 || inY0+2 > inH {
				for outX := range outW {
					genericPixel(inY0, wyStart, wyEnd, outRowOff, outX)
				}
				continue
			}
			for outX := 0; outX < xIntStart; outX++ {
				genericPixel(inY0, 0, 2, outRowOff, outX)
			}
			r0 := uintptr(inY0) * inRowBytes
			r1 := uintptr(inY0+1) * inRowBytes
			outX := xIntStart
			if redType == compute.ReduceOpMax {
				if strideW == 1 {
					if outX < xIntEnd {
						x := outX - padLeft
						p0, p1, p2, p3 := loadQuad(r0, x)
						q0, q1, q2, q3 := loadQuad(r1, x)
						prev0, prev1, prev2, prev3 := maxNaN4(p0, q0), maxNaN4(p1, q1), maxNaN4(p2, q2), maxNaN4(p3, q3)
						for ; outX < xIntEnd; outX++ {
							xn := outX - padLeft + 1
							p0, p1, p2, p3 = loadQuad(r0, xn)
							q0, q1, q2, q3 = loadQuad(r1, xn)
							cur0, cur1, cur2, cur3 := maxNaN4(p0, q0), maxNaN4(p1, q1), maxNaN4(p2, q2), maxNaN4(p3, q3)
							storeQuad(outRowOff, outX, maxNaN4(prev0, cur0), maxNaN4(prev1, cur1), maxNaN4(prev2, cur2), maxNaN4(prev3, cur3))
							prev0, prev1, prev2, prev3 = cur0, cur1, cur2, cur3
						}
					}
				} else {
					for ; outX < xIntEnd; outX++ {
						x := outX*2 - padLeft
						p0, p1, p2, p3 := loadQuad(r0, x)
						q0, q1, q2, q3 := loadQuad(r1, x)
						v0, v1, v2, v3 := maxNaN4(p0, q0), maxNaN4(p1, q1), maxNaN4(p2, q2), maxNaN4(p3, q3)
						p0, p1, p2, p3 = loadQuad(r0, x+1)
						q0, q1, q2, q3 = loadQuad(r1, x+1)
						w0, w1, w2, w3 := maxNaN4(p0, q0), maxNaN4(p1, q1), maxNaN4(p2, q2), maxNaN4(p3, q3)
						storeQuad(outRowOff, outX, maxNaN4(v0, w0), maxNaN4(v1, w1), maxNaN4(v2, w2), maxNaN4(v3, w3))
					}
				}
			} else {
				if strideW == 1 {
					if outX < xIntEnd {
						x := outX - padLeft
						p0, p1, p2, p3 := loadQuad(r0, x)
						q0, q1, q2, q3 := loadQuad(r1, x)
						prev0, prev1, prev2, prev3 := p0.Add(q0), p1.Add(q1), p2.Add(q2), p3.Add(q3)
						for ; outX < xIntEnd; outX++ {
							xn := outX - padLeft + 1
							p0, p1, p2, p3 = loadQuad(r0, xn)
							q0, q1, q2, q3 = loadQuad(r1, xn)
							cur0, cur1, cur2, cur3 := p0.Add(q0), p1.Add(q1), p2.Add(q2), p3.Add(q3)
							storeQuad(outRowOff, outX, prev0.Add(cur0), prev1.Add(cur1), prev2.Add(cur2), prev3.Add(cur3))
							prev0, prev1, prev2, prev3 = cur0, cur1, cur2, cur3
						}
					}
				} else {
					for ; outX < xIntEnd; outX++ {
						x := outX*2 - padLeft
						p0, p1, p2, p3 := loadQuad(r0, x)
						q0, q1, q2, q3 := loadQuad(r1, x)
						v0, v1, v2, v3 := p0.Add(q0), p1.Add(q1), p2.Add(q2), p3.Add(q3)
						p0, p1, p2, p3 = loadQuad(r0, x+1)
						q0, q1, q2, q3 = loadQuad(r1, x+1)
						w0, w1, w2, w3 := p0.Add(q0), p1.Add(q1), p2.Add(q2), p3.Add(q3)
						storeQuad(outRowOff, outX, v0.Add(w0), v1.Add(w1), v2.Add(w2), v3.Add(w3))
					}
				}
			}
			for ; outX < outW; outX++ {
				genericPixel(inY0, 0, 2, outRowOff, outX)
			}
		}
		return
	}

	for outY := range outH {
		inY0 := outY*strideH - padTop
		wyStart := max(0, -inY0)
		wyEnd := min(winH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes
		for outX := range outW {
			genericPixel(inY0, wyStart, wyEnd, outRowOff, outX)
		}
	}
}
