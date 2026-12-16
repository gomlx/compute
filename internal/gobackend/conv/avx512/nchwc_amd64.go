// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func convNCHW16cRow32AVX512Asm(args *conv.NCHWcTileArgs, nPixels int)

//go:noescape
func convNCHW16cRow16AVX512Asm(args *conv.NCHWcTileArgs, nPixels int)

func registerNCHWcAVX512() {
	conv.RegisterNCHWcKernelSet(gobackend.PriorityAVX512, conv.NCHWcKernelSet{
		BlockSize:      16,
		DirectRow:      convNCHW16cDirectRowAVX512,
		StemRow:        convNCHW16cStemRowAVX512,
		DepthwisePlane: convNCHW16cDepthwisePlaneAVX512,
		ReorderTo:      reorderBlockToNCHW16cAVX512,
		ReorderFrom:    reorderBlockFromNCHW16cAVX512,
		ReduceSumBlock: reduceSumBlockNCHW16cAVX512,
		ReduceWinPlane: reduceWindowPlaneNCHW16cAVX512,
	})
}

func convNCHW16cDirectRowAVX512(args *conv.NCHWcTileArgs, nPixels int, ocPair bool) {
	if nPixels <= 0 {
		return
	}
	if ocPair {
		convNCHW16cRow32AVX512Asm(args, nPixels)
		return
	}
	convNCHW16cRow16AVX512Asm(args, nPixels)
}

func reduceSumBlockNCHW16cAVX512(plane, out []float32, validC, hw int) {
	a0 := archsimd.BroadcastFloat32x16(0)
	a1 := a0
	a2 := a0
	a3 := a0
	p := 0
	for ; p+4 <= hw; p += 4 {
		off := p * 16
		a0 = a0.Add(archsimd.LoadFloat32x16(plane[off:]))
		a1 = a1.Add(archsimd.LoadFloat32x16(plane[off+16:]))
		a2 = a2.Add(archsimd.LoadFloat32x16(plane[off+32:]))
		a3 = a3.Add(archsimd.LoadFloat32x16(plane[off+48:]))
	}
	acc := a0.Add(a1).Add(a2.Add(a3))
	for ; p < hw; p++ {
		acc = acc.Add(archsimd.LoadFloat32x16(plane[p*16:]))
	}
	if validC == 16 {
		acc.Store(out)
		return
	}
	var tmp [16]float32
	acc.StoreArray(&tmp)
	copy(out[:validC], tmp[:validC])
}

func reduceWindowPlaneNCHW16cAVX512(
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
	vInit := archsimd.BroadcastFloat32x16(initVal)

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
						v := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*64)))
						acc = v.IfElse(v.IsNaN(), acc.Max(v))
					}
				}
			case compute.ReduceOpMin:
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						v := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*64)))
						acc = v.IfElse(v.IsNaN(), acc.Min(v))
					}
				}
			default: // Sum
				for wy := wyStart; wy < wyEnd; wy++ {
					rowOff := uintptr(inY0+wy) * inRowBytes
					for wx := wxStart; wx < wxEnd; wx++ {
						v := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(inPtr, rowOff+uintptr(inX0+wx)*64)))
						acc = acc.Add(v)
					}
				}
			}
			acc.StoreArray((*[16]float32)(unsafe.Add(outPtr, outRowOff+uintptr(outX)*64)))
		}
	}
}

func convNCHW16cStemRowAVX512(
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
	outBlockStride := outH * outW * 16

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
	vZero := archsimd.BroadcastFloat32x16(0)
	vLo := archsimd.BroadcastFloat32x16(clampMin)
	vHi := archsimd.BroadcastFloat32x16(clampMax)

	applyEpilogue := func(v archsimd.Float32x16, resOff int) archsimd.Float32x16 {
		if hasRes {
			v = v.Add(archsimd.LoadFloat32x16(resBatch[resOff:]))
		}
		if isRelu {
			v = v.Max(vZero)
		} else if isClamp {
			v = v.Max(vLo).Min(vHi)
		}
		return v
	}

	for ocb := range ocBlocks {
		wOCBase := ocb * inC * kHW * 16
		outRowBase := ocb*outBlockStride + outY*outW*16
		vInit := vZero
		if hasBias {
			vInit = archsimd.LoadFloat32x16(bias[ocb*16:])
		}

		for outX := 0; outX < xIntStart; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*16
					for kx := kxStart; kx < kxEnd; kx++ {
						wVec := archsimd.LoadFloat32x16(packedW[wKyBase+kx*16:])
						acc = archsimd.BroadcastFloat32x16(inBatch[rowBase+inX0+kx]).MulAdd(wVec, acc)
					}
				}
			}
			off := outRowBase + outX*16
			applyEpilogue(acc, off).Store(outBatch[off:])
		}

		outX := xIntStart
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0, a1, a2, a3 := vInit, vInit, vInit, vInit
			inX0 := outX*strideW - padLeft
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW + inX0
					wKyBase := wICBase + ky*kW*16
					for kx := range kW {
						wVec := archsimd.LoadFloat32x16(packedW[wKyBase+kx*16:])
						p := rowBase + kx
						a0 = archsimd.BroadcastFloat32x16(inBatch[p]).MulAdd(wVec, a0)
						a1 = archsimd.BroadcastFloat32x16(inBatch[p+strideW]).MulAdd(wVec, a1)
						a2 = archsimd.BroadcastFloat32x16(inBatch[p+2*strideW]).MulAdd(wVec, a2)
						a3 = archsimd.BroadcastFloat32x16(inBatch[p+3*strideW]).MulAdd(wVec, a3)
					}
				}
			}
			off := outRowBase + outX*16
			applyEpilogue(a0, off).Store(outBatch[off:])
			applyEpilogue(a1, off+16).Store(outBatch[off+16:])
			applyEpilogue(a2, off+32).Store(outBatch[off+32:])
			applyEpilogue(a3, off+48).Store(outBatch[off+48:])
		}

		for ; outX < outW; outX++ {
			acc := vInit
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*16
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*16
					for kx := kxStart; kx < kxEnd; kx++ {
						wVec := archsimd.LoadFloat32x16(packedW[wKyBase+kx*16:])
						acc = archsimd.BroadcastFloat32x16(inBatch[rowBase+inX0+kx]).MulAdd(wVec, acc)
					}
				}
			}
			off := outRowBase + outX*16
			applyEpilogue(acc, off).Store(outBatch[off:])
		}
	}
}
