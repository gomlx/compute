// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		conv2DDepthwiseNHWCRow3x3Fn = conv2DDepthwiseNHWCRow3x3AVX512
		conv2DDepthwiseNHWCPixelFn = conv2DDepthwiseNHWCPixelAVX512
		conv2DDepthwiseNCHWRowStride1Fn = conv2DDepthwiseNCHWRowStride1AVX512
	} else if gobackend.IsAVX2Allowed {
		conv2DDepthwiseNHWCRow3x3Fn = conv2DDepthwiseNHWCRow3x3AVX2
		conv2DDepthwiseNHWCPixelFn = conv2DDepthwiseNHWCPixelAVX2
		conv2DDepthwiseNCHWRowStride1Fn = conv2DDepthwiseNCHWRowStride1AVX2
	}
}

// --- AVX-512 (16/8/4-wide cascade) ---

func conv2DDepthwiseNHWCRow3x3AVX512(
	inFlat, kerFlat, outFlat []float32,
	inRow0Base, inRow1Base, inRow2Base, outRowBase int,
	xIntStart, xIntEnd, strideW, padLeft, C int,
) {
	c := 0
	for ; c+16 <= C; c += 16 {
		w00 := archsimd.LoadFloat32x16(kerFlat[0*C+c:])
		w01 := archsimd.LoadFloat32x16(kerFlat[1*C+c:])
		w02 := archsimd.LoadFloat32x16(kerFlat[2*C+c:])
		w10 := archsimd.LoadFloat32x16(kerFlat[3*C+c:])
		w11 := archsimd.LoadFloat32x16(kerFlat[4*C+c:])
		w12 := archsimd.LoadFloat32x16(kerFlat[5*C+c:])
		w20 := archsimd.LoadFloat32x16(kerFlat[6*C+c:])
		w21 := archsimd.LoadFloat32x16(kerFlat[7*C+c:])
		w22 := archsimd.LoadFloat32x16(kerFlat[8*C+c:])
		for outX := xIntStart; outX < xIntEnd; outX++ {
			xOff := (outX*strideW-padLeft)*C + c
			r0 := inRow0Base + xOff
			r1 := inRow1Base + xOff
			r2 := inRow2Base + xOff
			acc := archsimd.LoadFloat32x16(inFlat[r0:]).Mul(w00)
			acc = archsimd.LoadFloat32x16(inFlat[r0+C:]).MulAdd(w01, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r0+2*C:]).MulAdd(w02, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r1:]).MulAdd(w10, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r1+C:]).MulAdd(w11, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r1+2*C:]).MulAdd(w12, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r2:]).MulAdd(w20, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r2+C:]).MulAdd(w21, acc)
			acc = archsimd.LoadFloat32x16(inFlat[r2+2*C:]).MulAdd(w22, acc)
			acc.Store(outFlat[outRowBase+outX*C+c:])
		}
	}
	if c < C {
		conv2DDepthwiseNHWCRow3x3AVX2Tail(inFlat, kerFlat, outFlat, inRow0Base, inRow1Base, inRow2Base, outRowBase, xIntStart, xIntEnd, strideW, padLeft, C, c)
	}
}

func conv2DDepthwiseNHWCPixelAVX512(
	inFlat, kerFlat, outPixel []float32,
	inBatchBase, inRowStride, yStart, xStart int,
	kyStart, kyEnd, kxStart, kxEnd int,
	dilH, dilW, kerRowStride, C int,
) {
	c := 0
	for ; c+32 <= C; c += 32 {
		a0 := archsimd.BroadcastFloat32x16(0)
		a1 := archsimd.BroadcastFloat32x16(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				a0 = archsimd.LoadFloat32x16(inFlat[inOff:]).MulAdd(archsimd.LoadFloat32x16(kerFlat[kerOff:]), a0)
				a1 = archsimd.LoadFloat32x16(inFlat[inOff+16:]).MulAdd(archsimd.LoadFloat32x16(kerFlat[kerOff+16:]), a1)
			}
		}
		a0.Store(outPixel[c:])
		a1.Store(outPixel[c+16:])
	}
	for ; c+16 <= C; c += 16 {
		acc := archsimd.BroadcastFloat32x16(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				acc = archsimd.LoadFloat32x16(inFlat[inOff:]).MulAdd(archsimd.LoadFloat32x16(kerFlat[kerOff:]), acc)
			}
		}
		acc.Store(outPixel[c:])
	}
	if c < C {
		conv2DDepthwiseNHWCPixelAVX2Tail(inFlat, kerFlat, outPixel, inBatchBase, inRowStride, yStart, xStart, kyStart, kyEnd, kxStart, kxEnd, dilH, dilW, kerRowStride, C, c)
	}
}

func conv2DDepthwiseNCHWRowStride1AVX512(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
) {
	outW := len(outRow)
	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, 1, padLeft, dilW)
	if xIntEnd-xIntStart < 8 {
		conv2DDepthwiseNCHWRowStride1NarrowAVX2(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft)
		return
	}

	conv2DDepthwiseNCHWRowBordersScalar(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft, xIntStart, xIntEnd)

	x := xIntStart
	for ; x+32 <= xIntEnd; x += 32 {
		a0 := archsimd.BroadcastFloat32x16(0)
		a1 := archsimd.BroadcastFloat32x16(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := archsimd.BroadcastFloat32x16(kerPlane[kerRowBase+kx])
				inOff := inRowBase + kx*dilW
				a0 = archsimd.LoadFloat32x16(inFlat[inOff:]).MulAdd(vw, a0)
				a1 = archsimd.LoadFloat32x16(inFlat[inOff+16:]).MulAdd(vw, a1)
			}
		}
		a0.Store(outRow[x:])
		a1.Store(outRow[x+16:])
	}
	for ; x+16 <= xIntEnd; x += 16 {
		acc := archsimd.BroadcastFloat32x16(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := archsimd.BroadcastFloat32x16(kerPlane[kerRowBase+kx])
				acc = archsimd.LoadFloat32x16(inFlat[inRowBase+kx*dilW:]).MulAdd(vw, acc)
			}
		}
		acc.Store(outRow[x:])
	}
	if x < xIntEnd {
		conv2DDepthwiseNCHWRowInteriorAVX2Tail(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft, x, xIntEnd)
	}
}

// --- AVX2 (8/4-wide cascade, also used for AVX-512 tails) ---

func conv2DDepthwiseNHWCRow3x3AVX2(
	inFlat, kerFlat, outFlat []float32,
	inRow0Base, inRow1Base, inRow2Base, outRowBase int,
	xIntStart, xIntEnd, strideW, padLeft, C int,
) {
	conv2DDepthwiseNHWCRow3x3AVX2Tail(inFlat, kerFlat, outFlat, inRow0Base, inRow1Base, inRow2Base, outRowBase, xIntStart, xIntEnd, strideW, padLeft, C, 0)
}

func conv2DDepthwiseNHWCRow3x3AVX2Tail(
	inFlat, kerFlat, outFlat []float32,
	inRow0Base, inRow1Base, inRow2Base, outRowBase int,
	xIntStart, xIntEnd, strideW, padLeft, C, cStart int,
) {
	c := cStart
	for ; c+8 <= C; c += 8 {
		w00 := archsimd.LoadFloat32x8(kerFlat[0*C+c:])
		w01 := archsimd.LoadFloat32x8(kerFlat[1*C+c:])
		w02 := archsimd.LoadFloat32x8(kerFlat[2*C+c:])
		w10 := archsimd.LoadFloat32x8(kerFlat[3*C+c:])
		w11 := archsimd.LoadFloat32x8(kerFlat[4*C+c:])
		w12 := archsimd.LoadFloat32x8(kerFlat[5*C+c:])
		w20 := archsimd.LoadFloat32x8(kerFlat[6*C+c:])
		w21 := archsimd.LoadFloat32x8(kerFlat[7*C+c:])
		w22 := archsimd.LoadFloat32x8(kerFlat[8*C+c:])
		for outX := xIntStart; outX < xIntEnd; outX++ {
			xOff := (outX*strideW-padLeft)*C + c
			r0 := inRow0Base + xOff
			r1 := inRow1Base + xOff
			r2 := inRow2Base + xOff
			acc := archsimd.LoadFloat32x8(inFlat[r0:]).Mul(w00)
			acc = archsimd.LoadFloat32x8(inFlat[r0+C:]).MulAdd(w01, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r0+2*C:]).MulAdd(w02, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r1:]).MulAdd(w10, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r1+C:]).MulAdd(w11, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r1+2*C:]).MulAdd(w12, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r2:]).MulAdd(w20, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r2+C:]).MulAdd(w21, acc)
			acc = archsimd.LoadFloat32x8(inFlat[r2+2*C:]).MulAdd(w22, acc)
			acc.Store(outFlat[outRowBase+outX*C+c:])
		}
	}
	for ; c+4 <= C; c += 4 {
		w00 := archsimd.LoadFloat32x4(kerFlat[0*C+c:])
		w01 := archsimd.LoadFloat32x4(kerFlat[1*C+c:])
		w02 := archsimd.LoadFloat32x4(kerFlat[2*C+c:])
		w10 := archsimd.LoadFloat32x4(kerFlat[3*C+c:])
		w11 := archsimd.LoadFloat32x4(kerFlat[4*C+c:])
		w12 := archsimd.LoadFloat32x4(kerFlat[5*C+c:])
		w20 := archsimd.LoadFloat32x4(kerFlat[6*C+c:])
		w21 := archsimd.LoadFloat32x4(kerFlat[7*C+c:])
		w22 := archsimd.LoadFloat32x4(kerFlat[8*C+c:])
		for outX := xIntStart; outX < xIntEnd; outX++ {
			xOff := (outX*strideW-padLeft)*C + c
			r0 := inRow0Base + xOff
			r1 := inRow1Base + xOff
			r2 := inRow2Base + xOff
			acc := archsimd.LoadFloat32x4(inFlat[r0:]).Mul(w00)
			acc = archsimd.LoadFloat32x4(inFlat[r0+C:]).MulAdd(w01, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r0+2*C:]).MulAdd(w02, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r1:]).MulAdd(w10, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r1+C:]).MulAdd(w11, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r1+2*C:]).MulAdd(w12, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r2:]).MulAdd(w20, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r2+C:]).MulAdd(w21, acc)
			acc = archsimd.LoadFloat32x4(inFlat[r2+2*C:]).MulAdd(w22, acc)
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

func conv2DDepthwiseNHWCPixelAVX2(
	inFlat, kerFlat, outPixel []float32,
	inBatchBase, inRowStride, yStart, xStart int,
	kyStart, kyEnd, kxStart, kxEnd int,
	dilH, dilW, kerRowStride, C int,
) {
	c := 0
	for ; c+16 <= C; c += 16 {
		a0 := archsimd.BroadcastFloat32x8(0)
		a1 := archsimd.BroadcastFloat32x8(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				a0 = archsimd.LoadFloat32x8(inFlat[inOff:]).MulAdd(archsimd.LoadFloat32x8(kerFlat[kerOff:]), a0)
				a1 = archsimd.LoadFloat32x8(inFlat[inOff+8:]).MulAdd(archsimd.LoadFloat32x8(kerFlat[kerOff+8:]), a1)
			}
		}
		a0.Store(outPixel[c:])
		a1.Store(outPixel[c+8:])
	}
	if c < C {
		conv2DDepthwiseNHWCPixelAVX2Tail(inFlat, kerFlat, outPixel, inBatchBase, inRowStride, yStart, xStart, kyStart, kyEnd, kxStart, kxEnd, dilH, dilW, kerRowStride, C, c)
	}
}

func conv2DDepthwiseNHWCPixelAVX2Tail(
	inFlat, kerFlat, outPixel []float32,
	inBatchBase, inRowStride, yStart, xStart int,
	kyStart, kyEnd, kxStart, kxEnd int,
	dilH, dilW, kerRowStride, C, cStart int,
) {
	c := cStart
	for ; c+8 <= C; c += 8 {
		acc := archsimd.BroadcastFloat32x8(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				acc = archsimd.LoadFloat32x8(inFlat[inOff:]).MulAdd(archsimd.LoadFloat32x8(kerFlat[kerOff:]), acc)
			}
		}
		acc.Store(outPixel[c:])
	}
	for ; c+4 <= C; c += 4 {
		acc := archsimd.BroadcastFloat32x4(0)
		for ky := kyStart; ky < kyEnd; ky++ {
			inYBase := inBatchBase + (yStart+ky*dilH)*inRowStride + c
			kerYBase := ky*kerRowStride + c
			for kx := kxStart; kx < kxEnd; kx++ {
				inOff := inYBase + (xStart+kx*dilW)*C
				kerOff := kerYBase + kx*C
				acc = archsimd.LoadFloat32x4(inFlat[inOff:]).MulAdd(archsimd.LoadFloat32x4(kerFlat[kerOff:]), acc)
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

func conv2DDepthwiseNCHWRowStride1AVX2(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
) {
	outW := len(outRow)
	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, 1, padLeft, dilW)
	if xIntEnd-xIntStart < 8 {
		conv2DDepthwiseNCHWRowStride1NarrowAVX2(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft)
		return
	}

	conv2DDepthwiseNCHWRowBordersScalar(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft, xIntStart, xIntEnd)

	x := xIntStart
	for ; x+16 <= xIntEnd; x += 16 {
		a0 := archsimd.BroadcastFloat32x8(0)
		a1 := archsimd.BroadcastFloat32x8(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := archsimd.BroadcastFloat32x8(kerPlane[kerRowBase+kx])
				inOff := inRowBase + kx*dilW
				a0 = archsimd.LoadFloat32x8(inFlat[inOff:]).MulAdd(vw, a0)
				a1 = archsimd.LoadFloat32x8(inFlat[inOff+8:]).MulAdd(vw, a1)
			}
		}
		a0.Store(outRow[x:])
		a1.Store(outRow[x+8:])
	}
	if x < xIntEnd {
		conv2DDepthwiseNCHWRowInteriorAVX2Tail(inFlat, kerPlane, outRow, inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft, x, xIntEnd)
	}
}

func conv2DDepthwiseNCHWRowInteriorAVX2Tail(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
	xStart, xEnd int,
) {
	x := xStart
	for ; x+8 <= xEnd; x += 8 {
		acc := archsimd.BroadcastFloat32x8(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := archsimd.BroadcastFloat32x8(kerPlane[kerRowBase+kx])
				acc = archsimd.LoadFloat32x8(inFlat[inRowBase+kx*dilW:]).MulAdd(vw, acc)
			}
		}
		acc.Store(outRow[x:])
	}
	for ; x+4 <= xEnd; x += 4 {
		acc := archsimd.BroadcastFloat32x4(0)
		xInBase := x - padLeft
		for ky := kyStart; ky < kyEnd; ky++ {
			inRowBase := inPlaneBase + (yStart+ky*dilH)*inW + xInBase
			kerRowBase := ky * kW
			for kx := range kW {
				vw := archsimd.BroadcastFloat32x4(kerPlane[kerRowBase+kx])
				acc = archsimd.LoadFloat32x4(inFlat[inRowBase+kx*dilW:]).MulAdd(vw, acc)
			}
		}
		acc.Store(outRow[x:])
	}
	for ; x < xEnd; x++ {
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
}

func conv2DDepthwiseNCHWRowStride1NarrowAVX2(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
) {
	outW := len(outRow)
	clear(outRow)
	for ky := kyStart; ky < kyEnd; ky++ {
		inRowBase := inPlaneBase + (yStart+ky*dilH)*inW
		kerRowBase := ky * kW
		for kx := range kW {
			w := kerPlane[kerRowBase+kx]
			shift := kx*dilW - padLeft
			xStart := max(0, -shift)
			xEnd := min(outW, inW-shift)
			x := xStart
			if x+8 <= xEnd {
				vw8 := archsimd.BroadcastFloat32x8(w)
				for ; x+8 <= xEnd; x += 8 {
					acc := archsimd.LoadFloat32x8(inFlat[inRowBase+x+shift:]).MulAdd(vw8, archsimd.LoadFloat32x8(outRow[x:]))
					acc.Store(outRow[x:])
				}
			}
			if x+4 <= xEnd {
				vw4 := archsimd.BroadcastFloat32x4(w)
				for ; x+4 <= xEnd; x += 4 {
					acc := archsimd.LoadFloat32x4(inFlat[inRowBase+x+shift:]).MulAdd(vw4, archsimd.LoadFloat32x4(outRow[x:]))
					acc.Store(outRow[x:])
				}
			}
			for ; x < xEnd; x++ {
				outRow[x] += inFlat[inRowBase+x+shift] * w
			}
		}
	}
}

func conv2DDepthwiseNCHWRowBordersScalar(
	inFlat, kerPlane, outRow []float32,
	inPlaneBase, inW, yStart, kyStart, kyEnd, kW, dilH, dilW, padLeft int,
	xIntStart, xIntEnd int,
) {
	outW := len(outRow)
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
