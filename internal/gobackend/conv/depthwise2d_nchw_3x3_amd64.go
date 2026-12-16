// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd/archsimd"
	"unsafe"
)

var (
	dwShift1Idx16 = [16]uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	dwShift1Idx8  = [8]uint32{1, 2, 3, 4, 5, 6, 7, 0}
	dwLane7Flag8  = [8]uint32{0, 0, 0, 0, 0, 0, 0, 1}
)

func applyDWPostOp16(v archsimd.Float32x16, actKind int, vLo, vHi archsimd.Float32x16) archsimd.Float32x16 {
	if actKind == Conv1x1DirectActRelu {
		return v.Max(vLo)
	}
	if actKind == Conv1x1DirectActClamp {
		return v.Max(vLo).Min(vHi)
	}
	return v
}

func applyDWPostOp8(v archsimd.Float32x8, actKind int, vLo, vHi archsimd.Float32x8) archsimd.Float32x8 {
	if actKind == Conv1x1DirectActRelu {
		return v.Max(vLo)
	}
	if actKind == Conv1x1DirectActClamp {
		return v.Max(vLo).Min(vHi)
	}
	return v
}

func applyDWPostOpScalar(v float32, post dwPlanePostOp, hasRes bool, resRow []float32, x int) float32 {
	if hasRes {
		v += resRow[x]
	}
	if post.actKind == Conv1x1DirectActRelu {
		if v < 0 {
			v = 0
		}
	} else if post.actKind == Conv1x1DirectActClamp {
		if v < post.clampMin {
			v = post.clampMin
		}
		if v > post.clampMax {
			v = post.clampMax
		}
	}
	return v
}

// conv2DDepthwiseNCHW3x3PlaneAVX512 executes a single (b, c) 3x3 NCHW depthwise plane directly
// from inPlane with zero padding/deinterleave scratch copies and in-register Bias/Residual/ReLU/Clamp.
func conv2DDepthwiseNCHW3x3PlaneAVX512(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, strideW, padTop, padLeft int,
	post dwPlanePostOp,
) {
	if strideW == 1 {
		conv2DDepthwiseNCHW3x3Stride1AVX512(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
		return
	}
	conv2DDepthwiseNCHW3x3Stride2AVX512(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
}

func conv2DDepthwiseNCHW3x3PlaneAVX2(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, strideW, padTop, padLeft int,
	post dwPlanePostOp,
) {
	if strideW == 1 {
		conv2DDepthwiseNCHW3x3Stride1AVX2(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
		return
	}
	conv2DDepthwiseNCHW3x3Stride2AVX2(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
}

func dw3x3ScalarPixel(
	inPlane, kerPlane []float32,
	inW, yStart, kyStart, kyEnd, xStart int,
	bias float32, post dwPlanePostOp, hasRes bool, resRow []float32, outX int,
) float32 {
	acc := bias
	for ky := kyStart; ky < kyEnd; ky++ {
		rBase := (yStart + ky) * inW
		kBase := ky * 3
		if xStart >= 0 && xStart < inW {
			acc += inPlane[rBase+xStart] * kerPlane[kBase]
		}
		if xStart+1 >= 0 && xStart+1 < inW {
			acc += inPlane[rBase+xStart+1] * kerPlane[kBase+1]
		}
		if xStart+2 >= 0 && xStart+2 < inW {
			acc += inPlane[rBase+xStart+2] * kerPlane[kBase+2]
		}
	}
	return applyDWPostOpScalar(acc, post, hasRes, resRow, outX)
}

func conv2DDepthwiseNCHW3x3Stride1AVX512(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, padTop, padLeft int,
	post dwPlanePostOp,
) {
	// Hoist all 9 kernel taps into ZMM registers once per plane.
	s00, s01, s02 := kerPlane[0], kerPlane[1], kerPlane[2]
	s10, s11, s12 := kerPlane[3], kerPlane[4], kerPlane[5]
	s20, s21, s22 := kerPlane[6], kerPlane[7], kerPlane[8]
	w00 := archsimd.BroadcastFloat32x16(s00)
	w01 := archsimd.BroadcastFloat32x16(s01)
	w02 := archsimd.BroadcastFloat32x16(s02)
	w10 := archsimd.BroadcastFloat32x16(s10)
	w11 := archsimd.BroadcastFloat32x16(s11)
	w12 := archsimd.BroadcastFloat32x16(s12)
	w20 := archsimd.BroadcastFloat32x16(s20)
	w21 := archsimd.BroadcastFloat32x16(s21)
	w22 := archsimd.BroadcastFloat32x16(s22)

	bias := float32(0)
	if post.hasBias {
		bias = post.bias
	}
	vInit := archsimd.BroadcastFloat32x16(bias)
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x16(0)
	vHi := archsimd.BroadcastFloat32x16(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x16(post.clampMin)
		vHi = archsimd.BroadcastFloat32x16(post.clampMax)
	}
	hasRes := len(post.resPlane) >= outH*outW

	xIntStart, xIntEnd := interiorOutRange(outW, inW, 3, 1, padLeft, 1)
	if xIntStart > xIntEnd {
		xIntStart = outW
		xIntEnd = outW
	}
	if xIntEnd-xIntStart < 16 {
		conv2DDepthwiseNCHW3x3Stride1AVX2(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
		return
	}
	canOverlap := !hasRes || unsafe.SliceData(outPlane) != unsafe.SliceData(post.resPlane)

	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop

		// Fast path: all 3 kernel rows are in-bounds (95%+ of all rows).
		// Keep ZERO non-inlined calls in this branch so all 12 ZMM registers stay live across rows.
		if yStart >= 0 && yStart+2 < inH {
			r0 := inPlane[yStart*inW : (yStart+1)*inW]
			r1 := inPlane[(yStart+1)*inW : (yStart+2)*inW]
			r2 := inPlane[(yStart+2)*inW : (yStart+3)*inW]

			for x := 0; x < xIntStart; x++ {
				ix := x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}

			x := xIntStart
			if xIntStart < xIntEnd {
				p0 := unsafe.Pointer(unsafe.SliceData(r0))
				p1 := unsafe.Pointer(unsafe.SliceData(r1))
				p2 := unsafe.Pointer(unsafe.SliceData(r2))
				pOut := unsafe.Pointer(unsafe.SliceData(outRow))
				var pRes unsafe.Pointer
				if hasRes {
					pRes = unsafe.Pointer(unsafe.SliceData(resRow))
				}

				for ; x+32 <= xIntEnd; x += 32 {
					ix := x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4
					off0b := uintptr(ix+16) * 4
					off1b := uintptr(ix+17) * 4
					off2b := uintptr(ix+18) * 4

					a0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					a1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0b))).MulAdd(w00, vInit)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1))).MulAdd(w01, a0)
					a1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1b))).MulAdd(w01, a1)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off2))).MulAdd(w02, a0)
					a1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off2b))).MulAdd(w02, a1)

					b0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0))).Mul(w10)
					b1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0b))).Mul(w10)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1))).MulAdd(w11, b0)
					b1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1b))).MulAdd(w11, b1)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off2))).MulAdd(w12, b0)
					b1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off2b))).MulAdd(w12, b1)

					c0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0))).Mul(w20)
					c1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0b))).Mul(w20)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1))).MulAdd(w21, c0)
					c1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1b))).MulAdd(w21, c1)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off2))).MulAdd(w22, c0)
					c1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off2b))).MulAdd(w22, c1)

					a0 = a0.Add(b0).Add(c0)
					a1 = a1.Add(b1).Add(c1)

					xOff := uintptr(x) * 4
					xOffB := uintptr(x+16) * 4
					if hasRes {
						a0 = a0.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOff))))
						a1 = a1.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOffB))))
					}
					applyDWPostOp16(a0, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOff)))
					applyDWPostOp16(a1, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOffB)))
				}
				for ; x+16 <= xIntEnd; x += 16 {
					ix := x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4

					a0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1))).MulAdd(w01, a0)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off2))).MulAdd(w02, a0)

					b0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0))).Mul(w10)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1))).MulAdd(w11, b0)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off2))).MulAdd(w12, b0)

					c0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0))).Mul(w20)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1))).MulAdd(w21, c0)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off2))).MulAdd(w22, c0)

					acc := a0.Add(b0).Add(c0)
					xOff := uintptr(x) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp16(acc, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOff)))
				}
				if x < xIntEnd && canOverlap {
					xLast := xIntEnd - 16
					ix := xLast - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4

					a0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1))).MulAdd(w01, a0)
					a0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off2))).MulAdd(w02, a0)

					b0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0))).Mul(w10)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1))).MulAdd(w11, b0)
					b0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off2))).MulAdd(w12, b0)

					c0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0))).Mul(w20)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1))).MulAdd(w21, c0)
					c0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off2))).MulAdd(w22, c0)

					acc := a0.Add(b0).Add(c0)
					xOff := uintptr(xLast) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp16(acc, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOff)))
					x = xIntEnd
				}
			}

			for ; x < outW; x++ {
				ix := x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}
			continue
		}

		// Top/bottom border rows (typically outY == 0 and outY == outH-1).
		kyStart := max(0, -yStart)
		kyEnd := min(3, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		for x := 0; x < xIntStart; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, x-padLeft, bias, post, hasRes, resRow, x)
		}
		wRows := [3][3]archsimd.Float32x16{{w00, w01, w02}, {w10, w11, w12}, {w20, w21, w22}}
		x := xIntStart
		for ; x+16 <= xIntEnd; x += 16 {
			ix := x - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				acc = archsimd.LoadFloat32x16(r[ix:]).MulAdd(wRows[ky][0], acc)
				acc = archsimd.LoadFloat32x16(r[ix+1:]).MulAdd(wRows[ky][1], acc)
				acc = archsimd.LoadFloat32x16(r[ix+2:]).MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[x:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < xIntEnd && canOverlap {
			xLast := xIntEnd - 16
			ix := xLast - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				acc = archsimd.LoadFloat32x16(r[ix:]).MulAdd(wRows[ky][0], acc)
				acc = archsimd.LoadFloat32x16(r[ix+1:]).MulAdd(wRows[ky][1], acc)
				acc = archsimd.LoadFloat32x16(r[ix+2:]).MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[xLast:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[xLast:])
			x = xIntEnd
		}
		for ; x < outW; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, x-padLeft, bias, post, hasRes, resRow, x)
		}
	}
}

func conv2DDepthwiseNCHW3x3Stride2AVX512(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, padTop, padLeft int,
	post dwPlanePostOp,
) {
	s00, s01, s02 := kerPlane[0], kerPlane[1], kerPlane[2]
	s10, s11, s12 := kerPlane[3], kerPlane[4], kerPlane[5]
	s20, s21, s22 := kerPlane[6], kerPlane[7], kerPlane[8]
	w00 := archsimd.BroadcastFloat32x16(s00)
	w01 := archsimd.BroadcastFloat32x16(s01)
	w02 := archsimd.BroadcastFloat32x16(s02)
	w10 := archsimd.BroadcastFloat32x16(s10)
	w11 := archsimd.BroadcastFloat32x16(s11)
	w12 := archsimd.BroadcastFloat32x16(s12)
	w20 := archsimd.BroadcastFloat32x16(s20)
	w21 := archsimd.BroadcastFloat32x16(s21)
	w22 := archsimd.BroadcastFloat32x16(s22)

	evenIdx := archsimd.LoadUint32x16Array(&dwEvenIdx16)
	oddIdx := archsimd.LoadUint32x16Array(&dwOddIdx16)
	shift1Idx := archsimd.LoadUint32x16Array(&dwShift1Idx16)

	bias := float32(0)
	if post.hasBias {
		bias = post.bias
	}
	vInit := archsimd.BroadcastFloat32x16(bias)
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x16(0)
	vHi := archsimd.BroadcastFloat32x16(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x16(post.clampMin)
		vHi = archsimd.BroadcastFloat32x16(post.clampMax)
	}
	hasRes := len(post.resPlane) >= outH*outW

	xIntStart, xIntEnd := interiorOutRange(outW, inW, 3, 2, padLeft, 1)
	if xIntStart > xIntEnd {
		xIntStart = outW
		xIntEnd = outW
	}
	if xIntEnd-xIntStart < 16 {
		conv2DDepthwiseNCHW3x3Stride2AVX2(inPlane, kerPlane, outPlane, inH, inW, outH, outW, strideH, padTop, padLeft, post)
		return
	}
	canOverlap := !hasRes || unsafe.SliceData(outPlane) != unsafe.SliceData(post.resPlane)

	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop

		if yStart >= 0 && yStart+2 < inH {
			r0 := inPlane[yStart*inW : (yStart+1)*inW]
			r1 := inPlane[(yStart+1)*inW : (yStart+2)*inW]
			r2 := inPlane[(yStart+2)*inW : (yStart+3)*inW]

			for x := 0; x < xIntStart; x++ {
				ix := 2*x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}

			x := xIntStart
			if xIntStart < xIntEnd {
				p0 := unsafe.Pointer(unsafe.SliceData(r0))
				p1 := unsafe.Pointer(unsafe.SliceData(r1))
				p2 := unsafe.Pointer(unsafe.SliceData(r2))
				pOut := unsafe.Pointer(unsafe.SliceData(outRow))
				var pRes unsafe.Pointer
				if hasRes {
					pRes = unsafe.Pointer(unsafe.SliceData(resRow))
				}

				for ; x+16 <= xIntEnd; x += 16 {
					ix := 2*x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+16) * 4

					// Row 0: in-register deinterleave directly from inPlane (zero copy, zero STLF stalls).
					v0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0)))
					v1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1)))
					vEven := v0.ConcatPermute(v1, evenIdx)
					vOdd := v0.ConcatPermute(v1, oddIdx)
					vLast := archsimd.BroadcastFloat32x16(r0[ix+32])
					a0 := vEven.MulAdd(w00, vInit)
					a0 = vOdd.MulAdd(w01, a0)
					a0 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w02, a0)

					// Row 1 (independent accumulator chain for higher FMA ILP).
					v0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0)))
					v1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1)))
					vEven = v0.ConcatPermute(v1, evenIdx)
					vOdd = v0.ConcatPermute(v1, oddIdx)
					vLast = archsimd.BroadcastFloat32x16(r1[ix+32])
					a1 := vEven.Mul(w10)
					a1 = vOdd.MulAdd(w11, a1)
					a1 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w12, a1)

					// Row 2
					v0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0)))
					v1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1)))
					vEven = v0.ConcatPermute(v1, evenIdx)
					vOdd = v0.ConcatPermute(v1, oddIdx)
					vLast = archsimd.BroadcastFloat32x16(r2[ix+32])
					a2 := vEven.Mul(w20)
					a2 = vOdd.MulAdd(w21, a2)
					a2 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w22, a2)

					acc := a0.Add(a1).Add(a2)
					xOff := uintptr(x) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp16(acc, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOff)))
				}
				if x < xIntEnd && canOverlap {
					xLast := xIntEnd - 16
					ix := 2*xLast - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+16) * 4

					v0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off0)))
					v1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p0, off1)))
					vEven := v0.ConcatPermute(v1, evenIdx)
					vOdd := v0.ConcatPermute(v1, oddIdx)
					vLast := archsimd.BroadcastFloat32x16(r0[ix+32])
					a0 := vEven.MulAdd(w00, vInit)
					a0 = vOdd.MulAdd(w01, a0)
					a0 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w02, a0)

					v0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off0)))
					v1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p1, off1)))
					vEven = v0.ConcatPermute(v1, evenIdx)
					vOdd = v0.ConcatPermute(v1, oddIdx)
					vLast = archsimd.BroadcastFloat32x16(r1[ix+32])
					a1 := vEven.Mul(w10)
					a1 = vOdd.MulAdd(w11, a1)
					a1 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w12, a1)

					v0 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off0)))
					v1 = archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(p2, off1)))
					vEven = v0.ConcatPermute(v1, evenIdx)
					vOdd = v0.ConcatPermute(v1, oddIdx)
					vLast = archsimd.BroadcastFloat32x16(r2[ix+32])
					a2 := vEven.Mul(w20)
					a2 = vOdd.MulAdd(w21, a2)
					a2 = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(w22, a2)

					acc := a0.Add(a1).Add(a2)
					xOff := uintptr(xLast) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp16(acc, actKind, vLo, vHi).StoreArray((*[16]float32)(unsafe.Add(pOut, xOff)))
					x = xIntEnd
				}
			}

			for ; x < outW; x++ {
				ix := 2*x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}
			continue
		}

		// Top/bottom border rows.
		kyStart := max(0, -yStart)
		kyEnd := min(3, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		for x := 0; x < xIntStart; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, 2*x-padLeft, bias, post, hasRes, resRow, x)
		}
		wRows := [3][3]archsimd.Float32x16{{w00, w01, w02}, {w10, w11, w12}, {w20, w21, w22}}
		x := xIntStart
		for ; x+16 <= xIntEnd; x += 16 {
			ix := 2*x - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				v0 := archsimd.LoadFloat32x16(r[ix:])
				v1 := archsimd.LoadFloat32x16(r[ix+16:])
				vEven := v0.ConcatPermute(v1, evenIdx)
				vOdd := v0.ConcatPermute(v1, oddIdx)
				vLast := archsimd.BroadcastFloat32x16(r[ix+32])
				acc = vEven.MulAdd(wRows[ky][0], acc)
				acc = vOdd.MulAdd(wRows[ky][1], acc)
				acc = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[x:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < xIntEnd && canOverlap {
			xLast := xIntEnd - 16
			ix := 2*xLast - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				v0 := archsimd.LoadFloat32x16(r[ix:])
				v1 := archsimd.LoadFloat32x16(r[ix+16:])
				vEven := v0.ConcatPermute(v1, evenIdx)
				vOdd := v0.ConcatPermute(v1, oddIdx)
				vLast := archsimd.BroadcastFloat32x16(r[ix+32])
				acc = vEven.MulAdd(wRows[ky][0], acc)
				acc = vOdd.MulAdd(wRows[ky][1], acc)
				acc = vEven.ConcatPermute(vLast, shift1Idx).MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[xLast:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[xLast:])
			x = xIntEnd
		}
		for ; x < outW; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, 2*x-padLeft, bias, post, hasRes, resRow, x)
		}
	}
}

func conv2DDepthwiseNCHW3x3Stride1AVX2(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, padTop, padLeft int,
	post dwPlanePostOp,
) {
	s00, s01, s02 := kerPlane[0], kerPlane[1], kerPlane[2]
	s10, s11, s12 := kerPlane[3], kerPlane[4], kerPlane[5]
	s20, s21, s22 := kerPlane[6], kerPlane[7], kerPlane[8]
	w00 := archsimd.BroadcastFloat32x8(s00)
	w01 := archsimd.BroadcastFloat32x8(s01)
	w02 := archsimd.BroadcastFloat32x8(s02)
	w10 := archsimd.BroadcastFloat32x8(s10)
	w11 := archsimd.BroadcastFloat32x8(s11)
	w12 := archsimd.BroadcastFloat32x8(s12)
	w20 := archsimd.BroadcastFloat32x8(s20)
	w21 := archsimd.BroadcastFloat32x8(s21)
	w22 := archsimd.BroadcastFloat32x8(s22)

	bias := float32(0)
	if post.hasBias {
		bias = post.bias
	}
	vInit := archsimd.BroadcastFloat32x8(bias)
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x8(0)
	vHi := archsimd.BroadcastFloat32x8(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x8(post.clampMin)
		vHi = archsimd.BroadcastFloat32x8(post.clampMax)
	}
	hasRes := len(post.resPlane) >= outH*outW

	xIntStart, xIntEnd := interiorOutRange(outW, inW, 3, 1, padLeft, 1)
	if xIntStart > xIntEnd {
		xIntStart = outW
		xIntEnd = outW
	}
	canOverlap8 := xIntEnd-xIntStart >= 8 && (!hasRes || unsafe.SliceData(outPlane) != unsafe.SliceData(post.resPlane))

	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop

		if yStart >= 0 && yStart+2 < inH {
			r0 := inPlane[yStart*inW : (yStart+1)*inW]
			r1 := inPlane[(yStart+1)*inW : (yStart+2)*inW]
			r2 := inPlane[(yStart+2)*inW : (yStart+3)*inW]

			for x := 0; x < xIntStart; x++ {
				ix := x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}

			x := xIntStart
			if xIntStart < xIntEnd {
				p0 := unsafe.Pointer(unsafe.SliceData(r0))
				p1 := unsafe.Pointer(unsafe.SliceData(r1))
				p2 := unsafe.Pointer(unsafe.SliceData(r2))
				pOut := unsafe.Pointer(unsafe.SliceData(outRow))
				var pRes unsafe.Pointer
				if hasRes {
					pRes = unsafe.Pointer(unsafe.SliceData(resRow))
				}

				for ; x+16 <= xIntEnd; x += 16 {
					ix := x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4
					off0b := uintptr(ix+8) * 4
					off1b := uintptr(ix+9) * 4
					off2b := uintptr(ix+10) * 4

					a0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					a1 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0b))).MulAdd(w00, vInit)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1))).MulAdd(w01, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1b))).MulAdd(w01, a1)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off2))).MulAdd(w02, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off2b))).MulAdd(w02, a1)

					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0))).MulAdd(w10, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0b))).MulAdd(w10, a1)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1))).MulAdd(w11, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1b))).MulAdd(w11, a1)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off2))).MulAdd(w12, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off2b))).MulAdd(w12, a1)

					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0))).MulAdd(w20, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0b))).MulAdd(w20, a1)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1))).MulAdd(w21, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1b))).MulAdd(w21, a1)
					a0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off2))).MulAdd(w22, a0)
					a1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off2b))).MulAdd(w22, a1)

					xOff := uintptr(x) * 4
					xOffB := uintptr(x+8) * 4
					if hasRes {
						a0 = a0.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOff))))
						a1 = a1.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOffB))))
					}
					applyDWPostOp8(a0, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOff)))
					applyDWPostOp8(a1, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOffB)))
				}
				for ; x+8 <= xIntEnd; x += 8 {
					ix := x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4

					acc := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1))).MulAdd(w01, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off2))).MulAdd(w02, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0))).MulAdd(w10, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1))).MulAdd(w11, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off2))).MulAdd(w12, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0))).MulAdd(w20, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1))).MulAdd(w21, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off2))).MulAdd(w22, acc)

					xOff := uintptr(x) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp8(acc, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOff)))
				}
				if x < xIntEnd && canOverlap8 {
					xLast := xIntEnd - 8
					ix := xLast - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+1) * 4
					off2 := uintptr(ix+2) * 4

					acc := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0))).MulAdd(w00, vInit)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1))).MulAdd(w01, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off2))).MulAdd(w02, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0))).MulAdd(w10, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1))).MulAdd(w11, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off2))).MulAdd(w12, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0))).MulAdd(w20, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1))).MulAdd(w21, acc)
					acc = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off2))).MulAdd(w22, acc)

					xOff := uintptr(xLast) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp8(acc, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOff)))
					x = xIntEnd
				}
			}

			for ; x < outW; x++ {
				ix := x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}
			continue
		}

		kyStart := max(0, -yStart)
		kyEnd := min(3, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		for x := 0; x < xIntStart; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, x-padLeft, bias, post, hasRes, resRow, x)
		}
		wRows := [3][3]archsimd.Float32x8{{w00, w01, w02}, {w10, w11, w12}, {w20, w21, w22}}
		x := xIntStart
		for ; x+8 <= xIntEnd; x += 8 {
			ix := x - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				acc = archsimd.LoadFloat32x8(r[ix:]).MulAdd(wRows[ky][0], acc)
				acc = archsimd.LoadFloat32x8(r[ix+1:]).MulAdd(wRows[ky][1], acc)
				acc = archsimd.LoadFloat32x8(r[ix+2:]).MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x8(resRow[x:]))
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		for ; x < outW; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, x-padLeft, bias, post, hasRes, resRow, x)
		}
	}
}

func conv2DDepthwiseNCHW3x3Stride2AVX2(
	inPlane, kerPlane, outPlane []float32,
	inH, inW, outH, outW, strideH, padTop, padLeft int,
	post dwPlanePostOp,
) {
	s00, s01, s02 := kerPlane[0], kerPlane[1], kerPlane[2]
	s10, s11, s12 := kerPlane[3], kerPlane[4], kerPlane[5]
	s20, s21, s22 := kerPlane[6], kerPlane[7], kerPlane[8]
	w00 := archsimd.BroadcastFloat32x8(s00)
	w01 := archsimd.BroadcastFloat32x8(s01)
	w02 := archsimd.BroadcastFloat32x8(s02)
	w10 := archsimd.BroadcastFloat32x8(s10)
	w11 := archsimd.BroadcastFloat32x8(s11)
	w12 := archsimd.BroadcastFloat32x8(s12)
	w20 := archsimd.BroadcastFloat32x8(s20)
	w21 := archsimd.BroadcastFloat32x8(s21)
	w22 := archsimd.BroadcastFloat32x8(s22)

	permIdx := archsimd.LoadUint32x8Array(&dwDeintIdx8)
	shift1Idx := archsimd.LoadUint32x8Array(&dwShift1Idx8)
	lane7Mask := archsimd.LoadUint32x8Array(&dwLane7Flag8).Greater(archsimd.BroadcastUint32x8(0))

	bias := float32(0)
	if post.hasBias {
		bias = post.bias
	}
	vInit := archsimd.BroadcastFloat32x8(bias)
	actKind := post.actKind
	vLo := archsimd.BroadcastFloat32x8(0)
	vHi := archsimd.BroadcastFloat32x8(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x8(post.clampMin)
		vHi = archsimd.BroadcastFloat32x8(post.clampMax)
	}
	hasRes := len(post.resPlane) >= outH*outW

	xIntStart, xIntEnd := interiorOutRange(outW, inW, 3, 2, padLeft, 1)
	if xIntStart > xIntEnd {
		xIntStart = outW
		xIntEnd = outW
	}
	canOverlap8 := xIntEnd-xIntStart >= 8 && (!hasRes || unsafe.SliceData(outPlane) != unsafe.SliceData(post.resPlane))

	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop

		if yStart >= 0 && yStart+2 < inH {
			r0 := inPlane[yStart*inW : (yStart+1)*inW]
			r1 := inPlane[(yStart+1)*inW : (yStart+2)*inW]
			r2 := inPlane[(yStart+2)*inW : (yStart+3)*inW]

			for x := 0; x < xIntStart; x++ {
				ix := 2*x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}

			x := xIntStart
			if xIntStart < xIntEnd {
				p0 := unsafe.Pointer(unsafe.SliceData(r0))
				p1 := unsafe.Pointer(unsafe.SliceData(r1))
				p2 := unsafe.Pointer(unsafe.SliceData(r2))
				pOut := unsafe.Pointer(unsafe.SliceData(outRow))
				var pRes unsafe.Pointer
				if hasRes {
					pRes = unsafe.Pointer(unsafe.SliceData(resRow))
				}

				for ; x+8 <= xIntEnd; x += 8 {
					ix := 2*x - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+8) * 4

					v0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0)))
					v1 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1)))
					vEven := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd := v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 := archsimd.BroadcastFloat32x8(r0[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc := vEven.MulAdd(w00, vInit)
					acc = vOdd.MulAdd(w01, acc)
					acc = vEven2.MulAdd(w02, acc)

					v0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0)))
					v1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1)))
					vEven = v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd = v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 = archsimd.BroadcastFloat32x8(r1[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc = vEven.MulAdd(w10, acc)
					acc = vOdd.MulAdd(w11, acc)
					acc = vEven2.MulAdd(w12, acc)

					v0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0)))
					v1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1)))
					vEven = v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd = v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 = archsimd.BroadcastFloat32x8(r2[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc = vEven.MulAdd(w20, acc)
					acc = vOdd.MulAdd(w21, acc)
					acc = vEven2.MulAdd(w22, acc)

					xOff := uintptr(x) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp8(acc, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOff)))
				}
				if x < xIntEnd && canOverlap8 {
					xLast := xIntEnd - 8
					ix := 2*xLast - padLeft
					off0 := uintptr(ix) * 4
					off1 := uintptr(ix+8) * 4

					v0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off0)))
					v1 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p0, off1)))
					vEven := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd := v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 := archsimd.BroadcastFloat32x8(r0[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc := vEven.MulAdd(w00, vInit)
					acc = vOdd.MulAdd(w01, acc)
					acc = vEven2.MulAdd(w02, acc)

					v0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off0)))
					v1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p1, off1)))
					vEven = v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd = v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 = archsimd.BroadcastFloat32x8(r1[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc = vEven.MulAdd(w10, acc)
					acc = vOdd.MulAdd(w11, acc)
					acc = vEven2.MulAdd(w12, acc)

					v0 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off0)))
					v1 = archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p2, off1)))
					vEven = v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
					vOdd = v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					vEven2 = archsimd.BroadcastFloat32x8(r2[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
					acc = vEven.MulAdd(w20, acc)
					acc = vOdd.MulAdd(w21, acc)
					acc = vEven2.MulAdd(w22, acc)

					xOff := uintptr(xLast) * 4
					if hasRes {
						acc = acc.Add(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(pRes, xOff))))
					}
					applyDWPostOp8(acc, actKind, vLo, vHi).StoreArray((*[8]float32)(unsafe.Add(pOut, xOff)))
					x = xIntEnd
				}
			}

			for ; x < outW; x++ {
				ix := 2*x - padLeft
				acc := bias
				if ix >= 0 && ix < inW {
					acc += r0[ix]*s00 + r1[ix]*s10 + r2[ix]*s20
				}
				if ix+1 >= 0 && ix+1 < inW {
					acc += r0[ix+1]*s01 + r1[ix+1]*s11 + r2[ix+1]*s21
				}
				if ix+2 >= 0 && ix+2 < inW {
					acc += r0[ix+2]*s02 + r1[ix+2]*s12 + r2[ix+2]*s22
				}
				outRow[x] = applyDWPostOpScalar(acc, post, hasRes, resRow, x)
			}
			continue
		}

		kyStart := max(0, -yStart)
		kyEnd := min(3, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		for x := 0; x < xIntStart; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, 2*x-padLeft, bias, post, hasRes, resRow, x)
		}
		wRows := [3][3]archsimd.Float32x8{{w00, w01, w02}, {w10, w11, w12}, {w20, w21, w22}}
		x := xIntStart
		for ; x+8 <= xIntEnd; x += 8 {
			ix := 2*x - padLeft
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				r := inPlane[(yStart+ky)*inW : (yStart+ky+1)*inW]
				v0 := archsimd.LoadFloat32x8(r[ix:])
				v1 := archsimd.LoadFloat32x8(r[ix+8:])
				vEven := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
				vOdd := v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
				vEven2 := archsimd.BroadcastFloat32x8(r[ix+16]).Merge(vEven.Permute(shift1Idx), lane7Mask)
				acc = vEven.MulAdd(wRows[ky][0], acc)
				acc = vOdd.MulAdd(wRows[ky][1], acc)
				acc = vEven2.MulAdd(wRows[ky][2], acc)
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x8(resRow[x:]))
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		for ; x < outW; x++ {
			outRow[x] = dw3x3ScalarPixel(inPlane, kerPlane, inW, yStart, kyStart, kyEnd, 2*x-padLeft, bias, post, hasRes, resRow, x)
		}
	}
}
