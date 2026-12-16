// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd"

	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	conv2DDepthwiseNCHWPlaneFn = conv2DDepthwiseNCHWPlaneSIMD
}

func applyDWPostOpSIMD(v simd.Float32s, actKind int, vLo, vHi simd.Float32s) simd.Float32s {
	if actKind == Conv1x1DirectActRelu {
		return v.Max(vLo)
	}
	if actKind == Conv1x1DirectActClamp {
		return v.Max(vLo).Min(vHi)
	}
	return v
}

// conv2DDepthwiseNCHWPlaneSIMD executes a single (b, c) NCHW depthwise plane for dilH=dilW=1
// and strideW in {1, 2} using portable Go SIMD (e.g. ARM64 NEON) with zero border/tail scalar loops
// and in-register Bias + Residual + ReLU/Clamp post-op fusion.
func conv2DDepthwiseNCHWPlaneSIMD(
	inPlane, kerPlane, outPlane, scratch []float32,
	inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int,
	post dwPlanePostOp,
) {
	rowStride, _ := dwNCHWPlaneScratchSize(inH, inW, outW, kW, strideW, padLeft)
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen2 := 2 * vLen
	var wBuf [49]simd.Float32s
	useHoisted := kH*kW <= len(wBuf)
	if useHoisted {
		for i := range kH * kW {
			wBuf[i] = simd.BroadcastFloat32s(kerPlane[i])
		}
	}
	hasRes := len(post.resPlane) >= outH*outW
	actKind := post.actKind
	vInit := simd.BroadcastFloat32s(0)
	if post.hasBias {
		vInit = simd.BroadcastFloat32s(post.bias)
	}
	vLo := simd.BroadcastFloat32s(0)
	vHi := simd.BroadcastFloat32s(0)
	if actKind == Conv1x1DirectActClamp {
		vLo = simd.BroadcastFloat32s(post.clampMin)
		vHi = simd.BroadcastFloat32s(post.clampMax)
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
			for ; x+vLen2 <= outW; x += vLen2 {
				a0 := vInit
				a1 := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw simd.Float32s
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
						}
						a0 = simd.LoadFloat32s(padPlane[rBase+kx:]).MulAdd(vw, a0)
						a1 = simd.LoadFloat32s(padPlane[rBase+kx+vLen:]).MulAdd(vw, a1)
					}
				}
				if hasRes {
					a0 = a0.Add(simd.LoadFloat32s(resRow[x:]))
					a1 = a1.Add(simd.LoadFloat32s(resRow[x+vLen:]))
				}
				applyDWPostOpSIMD(a0, actKind, vLo, vHi).Store(outRow[x:])
				applyDWPostOpSIMD(a1, actKind, vLo, vHi).Store(outRow[x+vLen:])
			}
			for ; x+vLen <= outW; x += vLen {
				acc := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw simd.Float32s
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
						}
						acc = simd.LoadFloat32s(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
				if hasRes {
					acc = acc.Add(simd.LoadFloat32s(resRow[x:]))
				}
				applyDWPostOpSIMD(acc, actKind, vLo, vHi).Store(outRow[x:])
			}
			if x < outW {
				acc := vInit
				for ky := kyStart; ky < kyEnd; ky++ {
					rBase := (yStart+ky)*rowStride + x
					kBase := ky * kW
					for kx := range kW {
						var vw simd.Float32s
						if useHoisted {
							vw = wBuf[kBase+kx]
						} else {
							vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
						}
						acc = simd.LoadFloat32s(padPlane[rBase+kx:]).MulAdd(vw, acc)
					}
				}
				if hasRes {
					vr, _ := simdmath.LoadFloat32sPart(resRow[x:])
					acc = acc.Add(vr)
				}
				applyDWPostOpSIMD(acc, actKind, vLo, vHi).StorePart(outRow[x:])
			}
		}
		return
	}

	// strideW == 2: pad + deinterleave each input row once into evenPlane / oddPlane,
	// then run unit-stride SIMD over outW.
	planeElems := inH * rowStride
	evenPlane := scratch[:planeElems]
	oddPlane := scratch[planeElems : 2*planeElems]
	tmpRow := scratch[2*planeElems : 2*planeElems+2*rowStride]
	rightStart := padLeft + inW
	validPairs := (rightStart + 1) / 2
	clear(tmpRow[:padLeft])
	clear(tmpRow[rightStart : 2*validPairs])
	for y := range inH {
		copy(tmpRow[padLeft:rightStart], inPlane[y*inW:(y+1)*inW])
		eRow := evenPlane[y*rowStride : (y+1)*rowStride]
		oRow := oddPlane[y*rowStride : (y+1)*rowStride]
		for j := range validPairs {
			eRow[j] = tmpRow[2*j]
			oRow[j] = tmpRow[2*j+1]
		}
		clear(eRow[validPairs:])
		clear(oRow[validPairs:])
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
		for ; x+vLen2 <= outW; x += vLen2 {
			a0 := vInit
			a1 := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw simd.Float32s
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						off := rBase + kx/2
						a0 = simd.LoadFloat32s(evenPlane[off:]).MulAdd(vw, a0)
						a1 = simd.LoadFloat32s(evenPlane[off+vLen:]).MulAdd(vw, a1)
					} else {
						off := rBase + kx/2
						a0 = simd.LoadFloat32s(oddPlane[off:]).MulAdd(vw, a0)
						a1 = simd.LoadFloat32s(oddPlane[off+vLen:]).MulAdd(vw, a1)
					}
				}
			}
			if hasRes {
				a0 = a0.Add(simd.LoadFloat32s(resRow[x:]))
				a1 = a1.Add(simd.LoadFloat32s(resRow[x+vLen:]))
			}
			applyDWPostOpSIMD(a0, actKind, vLo, vHi).Store(outRow[x:])
			applyDWPostOpSIMD(a1, actKind, vLo, vHi).Store(outRow[x+vLen:])
		}
		for ; x+vLen <= outW; x += vLen {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw simd.Float32s
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = simd.LoadFloat32s(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = simd.LoadFloat32s(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				acc = acc.Add(simd.LoadFloat32s(resRow[x:]))
			}
			applyDWPostOpSIMD(acc, actKind, vLo, vHi).Store(outRow[x:])
		}
		if x < outW {
			acc := vInit
			for ky := kyStart; ky < kyEnd; ky++ {
				rBase := (yStart+ky)*rowStride + x
				kBase := ky * kW
				for kx := range kW {
					var vw simd.Float32s
					if useHoisted {
						vw = wBuf[kBase+kx]
					} else {
						vw = simd.BroadcastFloat32s(kerPlane[kBase+kx])
					}
					if kx&1 == 0 {
						acc = simd.LoadFloat32s(evenPlane[rBase+kx/2:]).MulAdd(vw, acc)
					} else {
						acc = simd.LoadFloat32s(oddPlane[rBase+kx/2:]).MulAdd(vw, acc)
					}
				}
			}
			if hasRes {
				vr, _ := simdmath.LoadFloat32sPart(resRow[x:])
				acc = acc.Add(vr)
			}
			applyDWPostOpSIMD(acc, actKind, vLo, vHi).StorePart(outRow[x:])
		}
	}
}
