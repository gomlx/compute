// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	if gobackend.IsAVX512Allowed {
		conv2DDepthwiseNCHWPlaneFn = conv2DDepthwiseNCHWPlaneAVX512
		conv2DDepthwiseNCHW3x3PlaneFn = conv2DDepthwiseNCHW3x3PlaneAVX512
	} else if gobackend.IsAVX2Allowed {
		conv2DDepthwiseNCHWPlaneFn = conv2DDepthwiseNCHWPlaneAVX2
		conv2DDepthwiseNCHW3x3PlaneFn = conv2DDepthwiseNCHW3x3PlaneAVX2
	}
}

var (
	dwEvenIdx16 = [16]uint32{0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30}
	dwOddIdx16  = [16]uint32{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
	dwDeintIdx8 = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

// padDeinterleaveNCHWPlaneStride2AVX512 pads each input row and splits it into evenPlane and
// oddPlane (each [inH, halfStride]) using AVX-512 VPERMI2PS so strideW=2 becomes unit-stride SIMD.
func padDeinterleaveNCHWPlaneStride2AVX512(
	inPlane, evenPlane, oddPlane, tmpRow []float32,
	inH, inW, padLeft, halfStride int,
) {
	evenIdx := archsimd.LoadUint32x16Array(&dwEvenIdx16)
	oddIdx := archsimd.LoadUint32x16Array(&dwOddIdx16)
	rightStart := padLeft + inW
	validPairs := (rightStart + 1) / 2
	// Round up to multiple of 16 (guaranteed <= halfStride since halfStride >= validPairs + 16).
	vecPairs := (validPairs + 15) &^ 15
	if vecPairs > halfStride {
		vecPairs = halfStride
	}
	clear(tmpRow[:padLeft])
	clear(tmpRow[rightStart : 2*vecPairs])

	for y := range inH {
		copy(tmpRow[padLeft:rightStart], inPlane[y*inW:(y+1)*inW])
		eRow := evenPlane[y*halfStride : (y+1)*halfStride]
		oRow := oddPlane[y*halfStride : (y+1)*halfStride]
		for j := 0; j < vecPairs; j += 16 {
			v0 := archsimd.LoadFloat32x16(tmpRow[2*j:])
			v1 := archsimd.LoadFloat32x16(tmpRow[2*j+16:])
			v0.ConcatPermute(v1, evenIdx).Store(eRow[j:])
			v0.ConcatPermute(v1, oddIdx).Store(oRow[j:])
		}
		if vecPairs < halfStride {
			clear(eRow[vecPairs:])
			clear(oRow[vecPairs:])
		}
	}
}

// padDeinterleaveNCHWPlaneStride2AVX2 pads each input row and splits it into evenPlane and
// oddPlane (each [inH, halfStride]) using AVX2 VSHUFPS + VPERMPS.
func padDeinterleaveNCHWPlaneStride2AVX2(
	inPlane, evenPlane, oddPlane, tmpRow []float32,
	inH, inW, padLeft, halfStride int,
) {
	permIdx := archsimd.LoadUint32x8Array(&dwDeintIdx8)
	rightStart := padLeft + inW
	validPairs := (rightStart + 1) / 2
	vecPairs := (validPairs + 7) &^ 7
	if vecPairs > halfStride {
		vecPairs = halfStride
	}
	clear(tmpRow[:padLeft])
	clear(tmpRow[rightStart : 2*vecPairs])

	for y := range inH {
		copy(tmpRow[padLeft:rightStart], inPlane[y*inW:(y+1)*inW])
		eRow := evenPlane[y*halfStride : (y+1)*halfStride]
		oRow := oddPlane[y*halfStride : (y+1)*halfStride]
		for j := 0; j < vecPairs; j += 8 {
			v0 := archsimd.LoadFloat32x8(tmpRow[2*j:])
			v1 := archsimd.LoadFloat32x8(tmpRow[2*j+8:])
			v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx).Store(eRow[j:])
			v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx).Store(oRow[j:])
		}
		if vecPairs < halfStride {
			clear(eRow[vecPairs:])
			clear(oRow[vecPairs:])
		}
	}
}

// conv2DDepthwiseNCHWPlaneAVX512 executes a single (b, c) depthwise plane for dilH=dilW=1
// and strideW in {1, 2} using horizontally-padded plane + register-hoisted AVX-512/AVX2 kernels
// with in-register Bias + Residual + ReLU/Clamp post-op fusion.
func conv2DDepthwiseNCHWPlaneAVX512(
	inPlane, kerPlane, outPlane, scratch []float32,
	inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int,
	post dwPlanePostOp,
) {
	rowStride, _ := dwNCHWPlaneScratchSize(inH, inW, outW, kW, strideW, padLeft)
	if strideW == 1 {
		padPlane := scratch[:inH*rowStride]
		padNCHWPlaneStride1(inPlane, padPlane, inH, inW, padLeft, rowStride)
		conv2DDepthwiseNCHWPaddedStride1AVX512(padPlane, kerPlane, outPlane, inH, rowStride, outH, outW, kH, kW, strideH, padTop, post)
		return
	}

	planeElems := inH * rowStride
	evenPlane := scratch[:planeElems]
	oddPlane := scratch[planeElems : 2*planeElems]
	tmpRow := scratch[2*planeElems : 2*planeElems+2*rowStride]
	padDeinterleaveNCHWPlaneStride2AVX512(inPlane, evenPlane, oddPlane, tmpRow, inH, inW, padLeft, rowStride)
	conv2DDepthwiseNCHWDeintStride2AVX512(evenPlane, oddPlane, kerPlane, outPlane, inH, rowStride, outH, outW, kH, kW, strideH, padTop, post)
}

func conv2DDepthwiseNCHWPaddedStride1AVX512(
	padPlane, kerPlane, outPlane []float32,
	inH, rowStride, outH, outW, kH, kW, strideH, padTop int,
	post dwPlanePostOp,
) {
	hasRes := len(post.resPlane) >= outH*outW
	actKind := post.actKind

	// Narrow width outW <= 8 (e.g. 7x7 in MobileNetV3/V2): 1 Float32x8 per output row,
	// kernel taps hoisted once per plane, zero border loops, 1 masked store per row.
	if outW <= 8 {
		var wBuf [49]archsimd.Float32x8
		useHoisted := kH*kW <= len(wBuf)
		if useHoisted {
			for i := range kH * kW {
				wBuf[i] = archsimd.BroadcastFloat32x8(kerPlane[i])
			}
		}
		vInit := archsimd.BroadcastFloat32x8(0)
		if post.hasBias {
			vInit = archsimd.BroadcastFloat32x8(post.bias)
		}
		vLo := archsimd.BroadcastFloat32x8(0)
		vHi := archsimd.BroadcastFloat32x8(0)
		if actKind == Conv1x1DirectActClamp {
			vLo = archsimd.BroadcastFloat32x8(post.clampMin)
			vHi = archsimd.BroadcastFloat32x8(post.clampMax)
		}
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			var resRow []float32
			if hasRes {
				resRow = post.resPlane[outY*outW : (outY+1)*outW]
			}
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				fillDWZeroRowScalar(outRow, resRow, post, hasRes)
				continue
			}
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * 5
					acc = archsimd.LoadFloat32x8(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+3:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+4:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * 3
					acc = archsimd.LoadFloat32x8(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x8(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else if useHoisted {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * kW
					for kx := range kW {
						acc = archsimd.LoadFloat32x8(padPlane[rBase+kx:]).MulAdd(wBuf[kBase+kx], acc)
					}
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * kW
					for kx := range kW {
						vw := archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
						acc = archsimd.LoadFloat32x8(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x8Part(resRow)
				acc = acc.Add(vr)
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).StorePart(outRow)
		}
		return
	}

	// Medium/wide widths (outW > 8): hoist kernel broadcasts as Float32x16 once per plane.
	var wBuf [49]archsimd.Float32x16
	useHoisted := kH*kW <= len(wBuf)
	if useHoisted {
		for i := range kH * kW {
			wBuf[i] = archsimd.BroadcastFloat32x16(kerPlane[i])
		}
	}
	vInit := archsimd.BroadcastFloat32x16(0)
	if post.hasBias {
		vInit = archsimd.BroadcastFloat32x16(post.bias)
	}
	vLo := archsimd.BroadcastFloat32x16(0)
	vHi := archsimd.BroadcastFloat32x16(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x16(post.clampMin)
		vHi = archsimd.BroadcastFloat32x16(post.clampMax)
	}

	// Single-vector width 8 < outW <= 16 (e.g. 14x14 in MobileNetV3): 1 Float32x16 per row!
	if outW <= 16 {
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			var resRow []float32
			if hasRes {
				resRow = post.resPlane[outY*outW : (outY+1)*outW]
			}
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				fillDWZeroRowScalar(outRow, resRow, post, hasRes)
				continue
			}
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * 5
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+3:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+4:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * 3
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else if useHoisted {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * kW
					for kx := range kW {
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(wBuf[kBase+kx], acc)
					}
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * rowStride
					kBase := ky * kW
					for kx := range kW {
						vw := archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x16Part(resRow)
				acc = acc.Add(vr)
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).StorePart(outRow)
		}
		return
	}

	// Wide widths (outW > 16, e.g. 28x28, 56x56): 32-wide + 16-wide + StorePart tail, zero scalar pixels!
	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop
		kyStart := max(0, -yStart)
		kyEnd := min(kH, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		x := 0
		for ; x+32 <= outW; x += 32 {
			a0 := vInit
			a1 := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 5
					w0, w1, w2, w3, w4 := wBuf[kBase], wBuf[kBase+1], wBuf[kBase+2], wBuf[kBase+3], wBuf[kBase+4]
					a0 = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(w0, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+16:]).MulAdd(w0, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(w1, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+17:]).MulAdd(w1, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(w2, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+18:]).MulAdd(w2, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+3:]).MulAdd(w3, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+19:]).MulAdd(w3, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+4:]).MulAdd(w4, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+20:]).MulAdd(w4, a1)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 3
					w0, w1, w2 := wBuf[kBase], wBuf[kBase+1], wBuf[kBase+2]
					a0 = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(w0, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+16:]).MulAdd(w0, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(w1, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+17:]).MulAdd(w1, a1)
					a0 = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(w2, a0)
					a1 = archsimd.LoadFloat32x16(padPlane[rBase+18:]).MulAdd(w2, a1)
				}
			} else if useHoisted {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						vw := wBuf[kBase+kx]
						a0 = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x16(padPlane[rBase+kx+16:]).MulAdd(vw, a1)
					}
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						vw := archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
						a0 = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x16(padPlane[rBase+kx+16:]).MulAdd(vw, a1)
					}
				}
			}
			if hasRes {
				a0 = a0.Add(archsimd.LoadFloat32x16(resRow[x:]))
				a1 = a1.Add(archsimd.LoadFloat32x16(resRow[x+16:]))
			}
			applyDWPostOp16(a0, actKind, vLo, vHi).Store(outRow[x:])
			applyDWPostOp16(a1, actKind, vLo, vHi).Store(outRow[x+16:])
		}
		for ; x+16 <= outW; x += 16 {
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 5
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+3:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+4:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 3
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else if useHoisted {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(wBuf[kBase+kx], acc)
					}
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						vw := archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[x:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < outW {
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 5
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+3:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+4:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * 3
					acc = archsimd.LoadFloat32x16(padPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+1:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(padPlane[rBase+2:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else if useHoisted {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(wBuf[kBase+kx], acc)
					}
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						vw := archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
						acc = archsimd.LoadFloat32x16(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x16Part(resRow[x:])
				acc = acc.Add(vr)
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).StorePart(outRow[x:])
		}
	}
}

func conv2DDepthwiseNCHWDeintStride2AVX512(
	evenPlane, oddPlane, kerPlane, outPlane []float32,
	inH, halfStride, outH, outW, kH, kW, strideH, padTop int,
	post dwPlanePostOp,
) {
	hasRes := len(post.resPlane) >= outH*outW
	actKind := post.actKind

	if outW <= 8 {
		var wBuf [49]archsimd.Float32x8
		useHoisted := kH*kW <= len(wBuf)
		if useHoisted {
			for i := range kH * kW {
				wBuf[i] = archsimd.BroadcastFloat32x8(kerPlane[i])
			}
		}
		vInit := archsimd.BroadcastFloat32x8(0)
		if post.hasBias {
			vInit = archsimd.BroadcastFloat32x8(post.bias)
		}
		vLo := archsimd.BroadcastFloat32x8(0)
		vHi := archsimd.BroadcastFloat32x8(0)
		if actKind == Conv1x1DirectActClamp {
			vLo = archsimd.BroadcastFloat32x8(post.clampMin)
			vHi = archsimd.BroadcastFloat32x8(post.clampMax)
		}
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			var resRow []float32
			if hasRes {
				resRow = post.resPlane[outY*outW : (outY+1)*outW]
			}
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				fillDWZeroRowScalar(outRow, resRow, post, hasRes)
				continue
			}
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * 5
					acc = archsimd.LoadFloat32x8(evenPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x8(oddPlane[rBase:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x8(evenPlane[rBase+1:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x8(oddPlane[rBase+1:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x8(evenPlane[rBase+2:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * 3
					acc = archsimd.LoadFloat32x8(evenPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x8(oddPlane[rBase:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x8(evenPlane[rBase+1:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * kW
					for kx := range kW {
						var vw archsimd.Float32x8
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
						}
						if kx&1 == 0 {
							acc = archsimd.LoadFloat32x8(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
						} else {
							acc = archsimd.LoadFloat32x8(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
						}
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x8Part(resRow)
				acc = acc.Add(vr)
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).StorePart(outRow)
		}
		return
	}

	var wBuf [49]archsimd.Float32x16
	useHoisted := kH*kW <= len(wBuf)
	if useHoisted {
		for i := range kH * kW {
			wBuf[i] = archsimd.BroadcastFloat32x16(kerPlane[i])
		}
	}
	vInit := archsimd.BroadcastFloat32x16(0)
	if post.hasBias {
		vInit = archsimd.BroadcastFloat32x16(post.bias)
	}
	vLo := archsimd.BroadcastFloat32x16(0)
	vHi := archsimd.BroadcastFloat32x16(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x16(post.clampMin)
		vHi = archsimd.BroadcastFloat32x16(post.clampMax)
	}

	if outW <= 16 {
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			var resRow []float32
			if hasRes {
				resRow = post.resPlane[outY*outW : (outY+1)*outW]
			}
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				fillDWZeroRowScalar(outRow, resRow, post, hasRes)
				continue
			}
			acc := vInit
			if useHoisted && kW == 5 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * 5
					acc = archsimd.LoadFloat32x16(evenPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(oddPlane[rBase:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(evenPlane[rBase+1:]).MulAdd(wBuf[kBase+2], acc)
					acc = archsimd.LoadFloat32x16(oddPlane[rBase+1:]).MulAdd(wBuf[kBase+3], acc)
					acc = archsimd.LoadFloat32x16(evenPlane[rBase+2:]).MulAdd(wBuf[kBase+4], acc)
				}
			} else if useHoisted && kW == 3 {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * 3
					acc = archsimd.LoadFloat32x16(evenPlane[rBase:]).MulAdd(wBuf[kBase], acc)
					acc = archsimd.LoadFloat32x16(oddPlane[rBase:]).MulAdd(wBuf[kBase+1], acc)
					acc = archsimd.LoadFloat32x16(evenPlane[rBase+1:]).MulAdd(wBuf[kBase+2], acc)
				}
			} else {
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart + ky) * halfStride
					kBase := ky * kW
					for kx := range kW {
						var vw archsimd.Float32x16
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
						}
						if kx&1 == 0 {
							acc = archsimd.LoadFloat32x16(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
						} else {
							acc = archsimd.LoadFloat32x16(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
						}
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x16Part(resRow)
				acc = acc.Add(vr)
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).StorePart(outRow)
		}
		return
	}

	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop
		kyStart := max(0, -yStart)
		kyEnd := min(kH, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		x := 0
		for ; x+32 <= outW; x += 32 {
			a0 := vInit
			a1 := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*halfStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x16
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						off := rBase + kx/2
						a0 = archsimd.LoadFloat32x16(evenPlane[off:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x16(evenPlane[off+16:]).MulAdd(vw, a1)
					} else {
						off := rBase + kx/2
						a0 = archsimd.LoadFloat32x16(oddPlane[off:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x16(oddPlane[off+16:]).MulAdd(vw, a1)
					}
				}
			}
			if hasRes {
				a0 = a0.Add(archsimd.LoadFloat32x16(resRow[x:]))
				a1 = a1.Add(archsimd.LoadFloat32x16(resRow[x+16:]))
			}
			applyDWPostOp16(a0, actKind, vLo, vHi).Store(outRow[x:])
			applyDWPostOp16(a1, actKind, vLo, vHi).Store(outRow[x+16:])
		}
		for ; x+16 <= outW; x += 16 {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*halfStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x16
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = archsimd.LoadFloat32x16(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = archsimd.LoadFloat32x16(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x16(resRow[x:]))
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < outW {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*halfStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x16
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x16(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = archsimd.LoadFloat32x16(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = archsimd.LoadFloat32x16(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x16Part(resRow[x:])
				acc = acc.Add(vr)
			}
			applyDWPostOp16(acc, actKind, vLo, vHi).StorePart(outRow[x:])
		}
	}
}

// conv2DDepthwiseNCHWPlaneAVX2 executes a single (b, c) depthwise plane for dilH=dilW=1
// and strideW in {1, 2} using AVX2 Float32x8 kernels with in-register post-op fusion.
func conv2DDepthwiseNCHWPlaneAVX2(
	inPlane, kerPlane, outPlane, scratch []float32,
	inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int,
	post dwPlanePostOp,
) {
	rowStride, _ := dwNCHWPlaneScratchSize(inH, inW, outW, kW, strideW, padLeft)
	var wBuf [49]archsimd.Float32x8
	useHoisted := kH*kW <= len(wBuf)
	if useHoisted {
		for i := range kH * kW {
			wBuf[i] = archsimd.BroadcastFloat32x8(kerPlane[i])
		}
	}
	hasRes := len(post.resPlane) >= outH*outW
	actKind := post.actKind
	vInit := archsimd.BroadcastFloat32x8(0)
	if post.hasBias {
		vInit = archsimd.BroadcastFloat32x8(post.bias)
	}
	vLo := archsimd.BroadcastFloat32x8(0)
	vHi := archsimd.BroadcastFloat32x8(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = archsimd.BroadcastFloat32x8(post.clampMin)
		vHi = archsimd.BroadcastFloat32x8(post.clampMax)
	}

	if strideW == 1 {
		padPlane := scratch[:inH*rowStride]
		padNCHWPlaneStride1(inPlane, padPlane, inH, inW, padLeft, rowStride)
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			var resRow []float32
			if hasRes {
				resRow = post.resPlane[outY*outW : (outY+1)*outW]
			}
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				fillDWZeroRowScalar(outRow, resRow, post, hasRes)
				continue
			}
			x := 0
			for ; x+16 <= outW; x += 16 {
				a0 := vInit
				a1 := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw archsimd.Float32x8
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
						}
						a0 = archsimd.LoadFloat32x8(padPlane[rBase+kx:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x8(padPlane[rBase+kx+8:]).MulAdd(vw, a1)
					}
				}
				if hasRes {
					a0 = a0.Add(archsimd.LoadFloat32x8(resRow[x:]))
					a1 = a1.Add(archsimd.LoadFloat32x8(resRow[x+8:]))
				}
				applyDWPostOp8(a0, actKind, vLo, vHi).Store(outRow[x:])
				applyDWPostOp8(a1, actKind, vLo, vHi).Store(outRow[x+8:])
			}
			for ; x+8 <= outW; x += 8 {
				acc := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw archsimd.Float32x8
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
						}
						acc = archsimd.LoadFloat32x8(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
				if hasRes {
					acc = acc.Add(archsimd.LoadFloat32x8(resRow[x:]))
				}
				applyDWPostOp8(acc, actKind, vLo, vHi).Store(outRow[x:])
			}
			if x < outW {
				acc := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw archsimd.Float32x8
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
						}
						acc = archsimd.LoadFloat32x8(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
				if hasRes {
					vr, _ := simdmath.LoadFloat32x8Part(resRow[x:])
					acc = acc.Add(vr)
				}
				applyDWPostOp8(acc, actKind, vLo, vHi).StorePart(outRow[x:])
			}
		}
		return
	}

	planeElems := inH * rowStride
	evenPlane := scratch[:planeElems]
	oddPlane := scratch[planeElems : 2*planeElems]
	tmpRow := scratch[2*planeElems : 2*planeElems+2*rowStride]
	padDeinterleaveNCHWPlaneStride2AVX2(inPlane, evenPlane, oddPlane, tmpRow, inH, inW, padLeft, rowStride)
	for outY := range outH {
		outRow := outPlane[outY*outW : (outY+1)*outW]
		var resRow []float32
		if hasRes {
			resRow = post.resPlane[outY*outW : (outY+1)*outW]
		}
		yStart := outY*strideH - padTop
		kyStart := max(0, -yStart)
		kyEnd := min(kH, inH-yStart)
		if kyStart >= kyEnd {
			fillDWZeroRowScalar(outRow, resRow, post, hasRes)
			continue
		}
		x := 0
		for ; x+16 <= outW; x += 16 {
			a0 := vInit
			a1 := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x8
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						off := rBase + kx/2
						a0 = archsimd.LoadFloat32x8(evenPlane[off:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x8(evenPlane[off+8:]).MulAdd(vw, a1)
					} else {
						off := rBase + kx/2
						a0 = archsimd.LoadFloat32x8(oddPlane[off:]).MulAdd(vw, a0)
						a1 = archsimd.LoadFloat32x8(oddPlane[off+8:]).MulAdd(vw, a1)
					}
				}
			}
			if hasRes {
				a0 = a0.Add(archsimd.LoadFloat32x8(resRow[x:]))
				a1 = a1.Add(archsimd.LoadFloat32x8(resRow[x+8:]))
			}
			applyDWPostOp8(a0, actKind, vLo, vHi).Store(outRow[x:])
			applyDWPostOp8(a1, actKind, vLo, vHi).Store(outRow[x+8:])
		}
		for ; x+8 <= outW; x += 8 {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x8
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = archsimd.LoadFloat32x8(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = archsimd.LoadFloat32x8(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				acc = acc.Add(archsimd.LoadFloat32x8(resRow[x:]))
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < outW {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw archsimd.Float32x8
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = archsimd.BroadcastFloat32x8(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = archsimd.LoadFloat32x8(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = archsimd.LoadFloat32x8(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32x8Part(resRow[x:])
				acc = acc.Add(vr)
			}
			applyDWPostOp8(acc, actKind, vLo, vHi).StorePart(outRow[x:])
		}
	}
}
