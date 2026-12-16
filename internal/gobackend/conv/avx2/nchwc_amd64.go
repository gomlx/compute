// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func convNCHW8cRow16AVX2Asm(args *conv.NCHWcTileArgs, nPixels int)

//go:noescape
func convNCHW8cRow8AVX2Asm(args *conv.NCHWcTileArgs, nPixels int)

func registerNCHWcAVX2() {
	conv.RegisterNCHWcKernelSet(gobackend.PriorityAVX2, conv.NCHWcKernelSet{
		BlockSize:      8,
		DirectRow:      convNCHW8cDirectRowAVX2,
		StemRow:        convNCHW8cStemRowAVX2,
		DepthwisePlane: convNCHW8cDepthwisePlaneAVX2,
		ReorderTo:      reorderBlockToNCHW8cAVX2,
		ReorderFrom:    reorderBlockFromNCHW8cAVX2,
		ReduceSumBlock: reduceSumBlockNCHW8cAVX2,
		ReduceWinPlane: reduceWindowPlaneNCHW8cAVX2,
	})
}

func convNCHW8cDirectRowAVX2(args *conv.NCHWcTileArgs, nPixels int, ocPair bool) {
	if nPixels <= 0 {
		return
	}
	if ocPair {
		convNCHW8cRow16AVX2Asm(args, nPixels)
		return
	}
	convNCHW8cRow8AVX2Asm(args, nPixels)
}

func reduceSumBlockNCHW8cAVX2(plane, out []float32, validC, hw int) {
	a0 := archsimd.BroadcastFloat32x8(0)
	a1 := a0
	a2 := a0
	a3 := a0
	p := 0
	for ; p+4 <= hw; p += 4 {
		off := p * 8
		a0 = a0.Add(archsimd.LoadFloat32x8(plane[off:]))
		a1 = a1.Add(archsimd.LoadFloat32x8(plane[off+8:]))
		a2 = a2.Add(archsimd.LoadFloat32x8(plane[off+16:]))
		a3 = a3.Add(archsimd.LoadFloat32x8(plane[off+24:]))
	}
	acc := a0.Add(a1).Add(a2.Add(a3))
	for ; p < hw; p++ {
		acc = acc.Add(archsimd.LoadFloat32x8(plane[p*8:]))
	}
	if validC == 8 {
		acc.Store(out)
		return
	}
	var tmp [8]float32
	acc.StoreArray(&tmp)
	copy(out[:validC], tmp[:validC])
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

	for outY := range outH {
		inY0 := outY*strideH - padTop
		wyStart := max(0, -inY0)
		wyEnd := min(winH, inH-inY0)
		outRowOff := uintptr(outY) * outRowBytes
		for outX := range outW {
			inX0 := outX*strideW - padLeft
			wxStart := max(0, -inX0)
			wxEnd := min(winW, inW-inX0)
			acc := vInit
			switch redType {
			case compute.ReduceOpMax:
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						v := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*32)))
						acc = v.IfElse(v.IsNaN(), acc.Max(v))
					}
				}
			case compute.ReduceOpMin:
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						v := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*32)))
						acc = v.IfElse(v.IsNaN(), acc.Min(v))
					}
				}
			default: // Sum
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						v := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*32)))
						acc = acc.Add(v)
					}
				}
			}
			acc.StoreArray((*[8]float32)(unsafe.Add(outPtr, outRowOff+uintptr(outX)*32)))
		}
	}
}

func convNCHW8cStemRowAVX2(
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
	outBlockStride := outH * outW * 8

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

	hasBias := len(bias) > 0
	hasRes := len(resBatch) > 0
	isRelu := flags&conv.NCHWcTileFlagRelu != 0
	isClamp := flags&conv.NCHWcTileFlagClamp != 0
	vZero := archsimd.BroadcastFloat32x8(0)
	vLo := archsimd.BroadcastFloat32x8(clampMin)
	vHi := archsimd.BroadcastFloat32x8(clampMax)

	applyEpilogue := func(v archsimd.Float32x8, resOff int) archsimd.Float32x8 {
		if hasRes {
			v = v.Add(archsimd.LoadFloat32x8(resBatch[resOff:]))
		}
		if isRelu {
			v = v.Max(vZero)
		} else if isClamp {
			v = v.Max(vLo).Min(vHi)
		}
		return v
	}

	for ocb := range ocBlocks {
		wOCBase := ocb * inC * kHW * 8
		outRowBase := ocb*outBlockStride + outY*outW*8
		vInit := vZero
		if hasBias {
			vInit = archsimd.LoadFloat32x8(bias[ocb*8:])
		}

		for outX := 0; outX < xIntStart; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*8
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*8
					for kx := kxStart; kx < kxEnd; kx++ {
						wVec := archsimd.LoadFloat32x8(packedW[wKyBase+kx*8:])
						acc = archsimd.BroadcastFloat32x8(inBatch[rowBase+inX0+kx]).MulAdd(wVec, acc)
					}
				}
			}
			off := outRowBase + outX*8
			applyEpilogue(acc, off).Store(outBatch[off:])
		}

		outX := xIntStart
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0, a1, a2, a3 := vInit, vInit, vInit, vInit
			inX0 := outX*strideW - padLeft
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*8
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW + inX0
					wKyBase := wICBase + ky*kW*8
					for kx := range kW {
						wVec := archsimd.LoadFloat32x8(packedW[wKyBase+kx*8:])
						p := rowBase + kx
						a0 = archsimd.BroadcastFloat32x8(inBatch[p]).MulAdd(wVec, a0)
						a1 = archsimd.BroadcastFloat32x8(inBatch[p+strideW]).MulAdd(wVec, a1)
						a2 = archsimd.BroadcastFloat32x8(inBatch[p+2*strideW]).MulAdd(wVec, a2)
						a3 = archsimd.BroadcastFloat32x8(inBatch[p+3*strideW]).MulAdd(wVec, a3)
					}
				}
			}
			off := outRowBase + outX*8
			applyEpilogue(a0, off).Store(outBatch[off:])
			applyEpilogue(a1, off+8).Store(outBatch[off+8:])
			applyEpilogue(a2, off+16).Store(outBatch[off+16:])
			applyEpilogue(a3, off+24).Store(outBatch[off+24:])
		}

		for ; outX < outW; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*8
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*8
					for kx := kxStart; kx < kxEnd; kx++ {
						wVec := archsimd.LoadFloat32x8(packedW[wKyBase+kx*8:])
						acc = archsimd.BroadcastFloat32x8(inBatch[rowBase+inX0+kx]).MulAdd(wVec, acc)
					}
				}
			}
			off := outRowBase + outX*8
			applyEpilogue(acc, off).Store(outBatch[off:])
		}
	}
}
