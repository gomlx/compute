// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !amd64 && goexperiment.simd && go1.27

package conv

import "simd"

func init() {
	conv2DDepthwiseNHWCRow3x3Fn = conv2DDepthwiseNHWCRow3x3SIMD
	conv2DDepthwiseNHWCPixelFn = conv2DDepthwiseNHWCPixelSIMD
	conv2DDepthwiseNCHWRowStride1Fn = conv2DDepthwiseNCHWRowStride1SIMD
}

func conv2DDepthwiseNHWCRow3x3SIMD(
	inFlat, kerFlat, outFlat []float32,
	inRow0Base, inRow1Base, inRow2Base, outRowBase int,
	xIntStart, xIntEnd, strideW, padLeft, C int,
) {
	vLen := simd.BroadcastFloat32s(0).Len()
	c := 0
	for ; c+vLen <= C; c += vLen {
		w00 := simd.LoadFloat32s(kerFlat[0*C+c:])
		w01 := simd.LoadFloat32s(kerFlat[1*C+c:])
		w02 := simd.LoadFloat32s(kerFlat[2*C+c:])
		w10 := simd.LoadFloat32s(kerFlat[3*C+c:])
		w11 := simd.LoadFloat32s(kerFlat[4*C+c:])
		w12 := simd.LoadFloat32s(kerFlat[5*C+c:])
		w20 := simd.LoadFloat32s(kerFlat[6*C+c:])
		w21 := simd.LoadFloat32s(kerFlat[7*C+c:])
		w22 := simd.LoadFloat32s(kerFlat[8*C+c:])

		for outX := xIntStart; outX < xIntEnd; outX++ {
			xOff := (outX*strideW-padLeft)*C + c
			r0 := inRow0Base + xOff
			r1 := inRow1Base + xOff
			r2 := inRow2Base + xOff
			acc := simd.LoadFloat32s(inFlat[r0:]).Mul(w00)
			acc = simd.LoadFloat32s(inFlat[r0+C:]).MulAdd(w01, acc)
			acc = simd.LoadFloat32s(inFlat[r0+2*C:]).MulAdd(w02, acc)
			acc = simd.LoadFloat32s(inFlat[r1:]).MulAdd(w10, acc)
			acc = simd.LoadFloat32s(inFlat[r1+C:]).MulAdd(w11, acc)
			acc = simd.LoadFloat32s(inFlat[r1+2*C:]).MulAdd(w12, acc)
			acc = simd.LoadFloat32s(inFlat[r2:]).MulAdd(w20, acc)
			acc = simd.LoadFloat32s(inFlat[r2+C:]).MulAdd(w21, acc)
			acc = simd.LoadFloat32s(inFlat[r2+2*C:]).MulAdd(w22, acc)
			acc.Store(outFlat[outRowBase+outX*C+c:])
		}
	}
	if c < C {
		for outX := xIntStart; outX < xIntEnd; outX++ {
			xOff := (outX*strideW - padLeft) * C
			r0 := inFlat[inRow0Base+xOff : inRow0Base+xOff+3*C]
			r1 := inFlat[inRow1Base+xOff : inRow1Base+xOff+3*C]
			r2 := inFlat[inRow2Base+xOff : inRow2Base+xOff+3*C]
			dst := outFlat[outRowBase+outX*C : outRowBase+(outX+1)*C]
			for ci := c; ci < C; ci++ {
				dst[ci] = r0[ci]*kerFlat[ci] + r0[ci+C]*kerFlat[C+ci] + r0[ci+2*C]*kerFlat[2*C+ci] +
					r1[ci]*kerFlat[3*C+ci] + r1[ci+C]*kerFlat[4*C+ci] + r1[ci+2*C]*kerFlat[5*C+ci] +
					r2[ci]*kerFlat[6*C+ci] + r2[ci+C]*kerFlat[7*C+ci] + r2[ci+2*C]*kerFlat[8*C+ci]
			}
		}
	}
}

func conv2DDepthwiseNHWCPixelSIMD(
	inFlat, kerFlat, outPixel []float32,
	inBatchBase, inRowStride, yStart, xStart int,
	kyStart, kyEnd, kxStart, kxEnd int,
	dilH, dilW, kerRowStride, C int,
) {
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen2 := 2 * vLen
	c := 0
	for ; c+vLen2 <= C; c += vLen2 {
		a0 := simd.BroadcastFloat32s(0)
		a1 := simd.BroadcastFloat32s(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				a0 = simd.LoadFloat32s(inFlat[inOff:]).MulAdd(simd.LoadFloat32s(kerFlat[kerOff:]), a0)
				a1 = simd.LoadFloat32s(inFlat[inOff+vLen:]).MulAdd(simd.LoadFloat32s(kerFlat[kerOff+vLen:]), a1)
			}
		}
		a0.Store(outPixel[c:])
		a1.Store(outPixel[c+vLen:])
	}
	for ; c+vLen <= C; c += vLen {
		acc := simd.BroadcastFloat32s(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				acc = simd.LoadFloat32s(inFlat[inOff:]).MulAdd(simd.LoadFloat32s(kerFlat[kerOff:]), acc)
			}
		}
		acc.Store(outPixel[c:])
	}
	for ; c < C; c++ {
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				acc += inFlat[inYBase+(xStart+kx*dilW)*C] * kerFlat[kerYBase+kx*C]
			}
		}
		outPixel[c] = acc
	}
}

func conv2DDepthwiseNCHWRowStride1SIMD(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
) {
	outW := len(outRow)
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen2 := 2 * vLen
	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, 1, padLeft, dilW)

	if xIntEnd-xIntStart < vLen {
		// Narrow row (e.g. outW = 7 with kW = 7): vectorize each tap across its valid outX span.
		clear(outRow)
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW
			kerRowBase := ky * kW
			for kx := range kW {
				w := kerPlane[kerRowBase+kx]
				vw := simd.BroadcastFloat32s(w)
				shift := kx*dilW - padLeft
				xStart := max(0, -shift)
				xEnd := min(outW, inW-shift)
				x := xStart
				for ; x+vLen <= xEnd; x += vLen {
					acc := simd.LoadFloat32s(inFlat[inRowBase+x+shift:]).MulAdd(vw, simd.LoadFloat32s(outRow[x:]))
					acc.Store(outRow[x:])
				}
				for ; x < xEnd; x++ {
					outRow[x] += inFlat[inRowBase+x+shift] * w
				}
			}
		}
		return
	}

	// Left border pixels.
	for outX := 0; outX < xIntStart; outX++ {
		xStart := outX - padLeft
		kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xStart
			kerRowBase := ky * kW
			for kx := kxStart; kx < kxEnd; kx++ {
				acc += inFlat[inRowBase+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[outX] = acc
	}

	// Interior pixels: register-accumulating across all (ky, kx) taps.
	x := xIntStart
	for ; x+vLen2 <= xIntEnd; x += vLen2 {
		a0 := simd.BroadcastFloat32s(0)
		a1 := simd.BroadcastFloat32s(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := simd.BroadcastFloat32s(kerPlane[kerRowBase+kx])
				inOff := inRowBase + kx*dilW
				a0 = simd.LoadFloat32s(inFlat[inOff:]).MulAdd(vw, a0)
				a1 = simd.LoadFloat32s(inFlat[inOff+vLen:]).MulAdd(vw, a1)
			}
		}
		a0.Store(outRow[x:])
		a1.Store(outRow[x+vLen:])
	}
	for ; x+vLen <= xIntEnd; x += vLen {
		acc := simd.BroadcastFloat32s(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := simd.BroadcastFloat32s(kerPlane[kerRowBase+kx])
				acc = simd.LoadFloat32s(inFlat[inRowBase+kx*dilW:]).MulAdd(vw, acc)
			}
		}
		acc.Store(outRow[x:])
	}
	for ; x < xIntEnd; x++ {
		var acc float32
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				acc += inFlat[inRowBase+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[x] = acc
	}

	// Right border pixels.
	for outX := xIntEnd; outX < outW; outX++ {
		xStart := outX - padLeft
		kxStart, kxEnd := validKernelRange(xStart, kW, dilW, inW)
		var acc float32
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xStart
			kerRowBase := ky * kW
			for kx := kxStart; kx < kxEnd; kx++ {
				acc += inFlat[inRowBase+kx*dilW] * kerPlane[kerRowBase+kx]
			}
		}
		outRow[outX] = acc
	}
}
