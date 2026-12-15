// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !amd64 && goexperiment.simd && go1.27

package ops

import "simd"

func init() {
	conv2DDepthwiseNCHWPlaneFn = conv2DDepthwiseNCHWPlaneSIMD
}

// conv2DDepthwiseNCHWPlaneSIMD executes a single (b, c) NCHW depthwise plane for dilH=dilW=1
// and strideW in {1, 2} using portable Go SIMD (e.g. ARM64 NEON) with zero border/tail scalar loops.
func conv2DDepthwiseNCHWPlaneSIMD(
	inPlane, kerPlane, outPlane, scratch []float32,
	inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int,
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

	if strideW == 1 {
		padPlane := scratch[:inH*rowStride]
		padNCHWPlaneStride1(inPlane, padPlane, inH, inW, padLeft, rowStride)
		for outY := range outH {
			outRow := outPlane[outY*outW : (outY+1)*outW]
			yStart := outY*strideH - padTop
			kyStart := max(0, -yStart)
			kyEnd := min(kH, inH-yStart)
			if kyStart >= kyEnd {
				clear(outRow)
				continue
			}
			x := 0
			for ; x+vLen2 <= outW; x += vLen2 {
				a0 := simd.BroadcastFloat32s(0)
				a1 := simd.BroadcastFloat32s(0)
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
				a0.Store(outRow[x:])
				a1.Store(outRow[x+vLen:])
			}
			for ; x+vLen <= outW; x += vLen {
				acc := simd.BroadcastFloat32s(0)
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
				acc.Store(outRow[x:])
			}
			if x < outW {
				acc := simd.BroadcastFloat32s(0)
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
				acc.StorePart(outRow[x:])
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
		yStart := outY*strideH - padTop
		kyStart := max(0, -yStart)
		kyEnd := min(kH, inH-yStart)
		if kyStart >= kyEnd {
			clear(outRow)
			continue
		}
		x := 0
		for ; x+vLen2 <= outW; x += vLen2 {
			a0 := simd.BroadcastFloat32s(0)
			a1 := simd.BroadcastFloat32s(0)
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
			a0.Store(outRow[x:])
			a1.Store(outRow[x+vLen:])
		}
		for ; x+vLen <= outW; x += vLen {
			acc := simd.BroadcastFloat32s(0)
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
			acc.Store(outRow[x:])
		}
		if x < outW {
			acc := simd.BroadcastFloat32s(0)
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
			acc.StorePart(outRow[x:])
		}
	}
}
