// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute"
)

func maxNaN8(a, b archsimd.Float32x8) archsimd.Float32x8 {
	return b.IfElse(b.IsNaN(), a.Max(b))
}

func reduceWindowPlaneNCHW8cAVX2(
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
	vInit := archsimd.BroadcastFloat32x8(initVal)

	load8 := func(rowOff uintptr, col int) archsimd.Float32x8 {
		return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, rowOff+uintptr(col)*32)))
	}
	store8 := func(rowOff uintptr, col int, v archsimd.Float32x8) {
		v.StoreArray((*[8]float32)(unsafe.Add(outPtr, rowOff+uintptr(col)*32)))
	}

	genericPixel := func(inY0, wyStart, wyEnd int, outRowOff uintptr, outX int) {
		inX0 := outX*strideW - padLeft
		wxStart := max(0, -inX0)
		wxEnd := min(winW, inW-inX0)
		acc := vInit
		switch redType {
		case compute.ReduceOpMax:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					v := load8(rowOff, inX0+wx)
					acc = v.IfElse(v.IsNaN(), acc.Max(v))
				}
			}
		case compute.ReduceOpMin:
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					v := load8(rowOff, inX0+wx)
					acc = v.IfElse(v.IsNaN(), acc.Min(v))
				}
			}
		default: // Sum
			for wy := wyStart; wy < wyEnd; wy++ {
				rowOff := uintptr(inY0+wy) * inRowBytes
				for wx := wxStart; wx < wxEnd; wx++ {
					acc = acc.Add(load8(rowOff, inX0+wx))
				}
			}
		}
		store8(outRowOff, outX, acc)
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

	// Fast separable interior paths for 2x2 and 3x3 Max/Sum pooling (strideW in {1, 2}).
	if (winH == 2 && winW == 2 || winH == 3 && winW == 3) && (strideW == 1 || strideW == 2) &&
		(redType == compute.ReduceOpMax || redType == compute.ReduceOpSum) {
		for outY := range outH {
			inY0 := outY*strideH - padTop
			wyStart := max(0, -inY0)
			wyEnd := min(winH, inH-inY0)
			outRowOff := uintptr(outY) * outRowBytes
			if inY0 < 0 || inY0+winH > inH {
				for outX := range outW {
					genericPixel(inY0, wyStart, wyEnd, outRowOff, outX)
				}
				continue
			}

			for outX := 0; outX < xIntStart; outX++ {
				genericPixel(inY0, 0, winH, outRowOff, outX)
			}

			r0 := uintptr(inY0) * inRowBytes
			r1 := uintptr(inY0+1) * inRowBytes
			outX := xIntStart
			if winH == 2 && redType == compute.ReduceOpMax {
				if strideW == 1 {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX - padLeft
						c0 := maxNaN8(load8(r0, x), load8(r1, x))
						c1 := maxNaN8(load8(r0, x+1), load8(r1, x+1))
						c2 := maxNaN8(load8(r0, x+2), load8(r1, x+2))
						c3 := maxNaN8(load8(r0, x+3), load8(r1, x+3))
						c4 := maxNaN8(load8(r0, x+4), load8(r1, x+4))
						store8(outRowOff, outX, maxNaN8(c0, c1))
						store8(outRowOff, outX+1, maxNaN8(c1, c2))
						store8(outRowOff, outX+2, maxNaN8(c2, c3))
						store8(outRowOff, outX+3, maxNaN8(c3, c4))
					}
				} else {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX*2 - padLeft
						c0 := maxNaN8(load8(r0, x), load8(r1, x))
						c1 := maxNaN8(load8(r0, x+1), load8(r1, x+1))
						c2 := maxNaN8(load8(r0, x+2), load8(r1, x+2))
						c3 := maxNaN8(load8(r0, x+3), load8(r1, x+3))
						c4 := maxNaN8(load8(r0, x+4), load8(r1, x+4))
						c5 := maxNaN8(load8(r0, x+5), load8(r1, x+5))
						c6 := maxNaN8(load8(r0, x+6), load8(r1, x+6))
						c7 := maxNaN8(load8(r0, x+7), load8(r1, x+7))
						store8(outRowOff, outX, maxNaN8(c0, c1))
						store8(outRowOff, outX+1, maxNaN8(c2, c3))
						store8(outRowOff, outX+2, maxNaN8(c4, c5))
						store8(outRowOff, outX+3, maxNaN8(c6, c7))
					}
				}
			} else if winH == 2 && redType == compute.ReduceOpSum {
				if strideW == 1 {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX - padLeft
						c0 := load8(r0, x).Add(load8(r1, x))
						c1 := load8(r0, x+1).Add(load8(r1, x+1))
						c2 := load8(r0, x+2).Add(load8(r1, x+2))
						c3 := load8(r0, x+3).Add(load8(r1, x+3))
						c4 := load8(r0, x+4).Add(load8(r1, x+4))
						store8(outRowOff, outX, c0.Add(c1))
						store8(outRowOff, outX+1, c1.Add(c2))
						store8(outRowOff, outX+2, c2.Add(c3))
						store8(outRowOff, outX+3, c3.Add(c4))
					}
				} else {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX*2 - padLeft
						c0 := load8(r0, x).Add(load8(r1, x))
						c1 := load8(r0, x+1).Add(load8(r1, x+1))
						c2 := load8(r0, x+2).Add(load8(r1, x+2))
						c3 := load8(r0, x+3).Add(load8(r1, x+3))
						c4 := load8(r0, x+4).Add(load8(r1, x+4))
						c5 := load8(r0, x+5).Add(load8(r1, x+5))
						c6 := load8(r0, x+6).Add(load8(r1, x+6))
						c7 := load8(r0, x+7).Add(load8(r1, x+7))
						store8(outRowOff, outX, c0.Add(c1))
						store8(outRowOff, outX+1, c2.Add(c3))
						store8(outRowOff, outX+2, c4.Add(c5))
						store8(outRowOff, outX+3, c6.Add(c7))
					}
				}
			} else if winH == 3 && redType == compute.ReduceOpMax {
				r2 := uintptr(inY0+2) * inRowBytes
				if strideW == 1 {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX - padLeft
						c0 := maxNaN8(maxNaN8(load8(r0, x), load8(r1, x)), load8(r2, x))
						c1 := maxNaN8(maxNaN8(load8(r0, x+1), load8(r1, x+1)), load8(r2, x+1))
						c2 := maxNaN8(maxNaN8(load8(r0, x+2), load8(r1, x+2)), load8(r2, x+2))
						c3 := maxNaN8(maxNaN8(load8(r0, x+3), load8(r1, x+3)), load8(r2, x+3))
						c4 := maxNaN8(maxNaN8(load8(r0, x+4), load8(r1, x+4)), load8(r2, x+4))
						c5 := maxNaN8(maxNaN8(load8(r0, x+5), load8(r1, x+5)), load8(r2, x+5))
						store8(outRowOff, outX, maxNaN8(maxNaN8(c0, c1), c2))
						store8(outRowOff, outX+1, maxNaN8(maxNaN8(c1, c2), c3))
						store8(outRowOff, outX+2, maxNaN8(maxNaN8(c2, c3), c4))
						store8(outRowOff, outX+3, maxNaN8(maxNaN8(c3, c4), c5))
					}
				} else {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX*2 - padLeft
						c0 := maxNaN8(maxNaN8(load8(r0, x), load8(r1, x)), load8(r2, x))
						c1 := maxNaN8(maxNaN8(load8(r0, x+1), load8(r1, x+1)), load8(r2, x+1))
						c2 := maxNaN8(maxNaN8(load8(r0, x+2), load8(r1, x+2)), load8(r2, x+2))
						c3 := maxNaN8(maxNaN8(load8(r0, x+3), load8(r1, x+3)), load8(r2, x+3))
						c4 := maxNaN8(maxNaN8(load8(r0, x+4), load8(r1, x+4)), load8(r2, x+4))
						c5 := maxNaN8(maxNaN8(load8(r0, x+5), load8(r1, x+5)), load8(r2, x+5))
						c6 := maxNaN8(maxNaN8(load8(r0, x+6), load8(r1, x+6)), load8(r2, x+6))
						c7 := maxNaN8(maxNaN8(load8(r0, x+7), load8(r1, x+7)), load8(r2, x+7))
						c8 := maxNaN8(maxNaN8(load8(r0, x+8), load8(r1, x+8)), load8(r2, x+8))
						store8(outRowOff, outX, maxNaN8(maxNaN8(c0, c1), c2))
						store8(outRowOff, outX+1, maxNaN8(maxNaN8(c2, c3), c4))
						store8(outRowOff, outX+2, maxNaN8(maxNaN8(c4, c5), c6))
						store8(outRowOff, outX+3, maxNaN8(maxNaN8(c6, c7), c8))
					}
				}
			} else { // 3x3 Sum
				r2 := uintptr(inY0+2) * inRowBytes
				if strideW == 1 {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX - padLeft
						c0 := load8(r0, x).Add(load8(r1, x)).Add(load8(r2, x))
						c1 := load8(r0, x+1).Add(load8(r1, x+1)).Add(load8(r2, x+1))
						c2 := load8(r0, x+2).Add(load8(r1, x+2)).Add(load8(r2, x+2))
						c3 := load8(r0, x+3).Add(load8(r1, x+3)).Add(load8(r2, x+3))
						c4 := load8(r0, x+4).Add(load8(r1, x+4)).Add(load8(r2, x+4))
						c5 := load8(r0, x+5).Add(load8(r1, x+5)).Add(load8(r2, x+5))
						store8(outRowOff, outX, c0.Add(c1).Add(c2))
						store8(outRowOff, outX+1, c1.Add(c2).Add(c3))
						store8(outRowOff, outX+2, c2.Add(c3).Add(c4))
						store8(outRowOff, outX+3, c3.Add(c4).Add(c5))
					}
				} else {
					for ; outX+4 <= xIntEnd; outX += 4 {
						x := outX*2 - padLeft
						c0 := load8(r0, x).Add(load8(r1, x)).Add(load8(r2, x))
						c1 := load8(r0, x+1).Add(load8(r1, x+1)).Add(load8(r2, x+1))
						c2 := load8(r0, x+2).Add(load8(r1, x+2)).Add(load8(r2, x+2))
						c3 := load8(r0, x+3).Add(load8(r1, x+3)).Add(load8(r2, x+3))
						c4 := load8(r0, x+4).Add(load8(r1, x+4)).Add(load8(r2, x+4))
						c5 := load8(r0, x+5).Add(load8(r1, x+5)).Add(load8(r2, x+5))
						c6 := load8(r0, x+6).Add(load8(r1, x+6)).Add(load8(r2, x+6))
						c7 := load8(r0, x+7).Add(load8(r1, x+7)).Add(load8(r2, x+7))
						c8 := load8(r0, x+8).Add(load8(r1, x+8)).Add(load8(r2, x+8))
						store8(outRowOff, outX, c0.Add(c1).Add(c2))
						store8(outRowOff, outX+1, c2.Add(c3).Add(c4))
						store8(outRowOff, outX+2, c4.Add(c5).Add(c6))
						store8(outRowOff, outX+3, c6.Add(c7).Add(c8))
					}
				}
			}

			for ; outX < outW; outX++ {
				genericPixel(inY0, 0, winH, outRowOff, outX)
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
