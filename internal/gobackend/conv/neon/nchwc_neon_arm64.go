// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func convNCHW8cRow16NEONAsm(args *conv.NCHWcTileArgs, nPixels int)

//go:noescape
func convNCHW8cRow8NEONAsm(args *conv.NCHWcTileArgs, nPixels int)

func registerNCHWcNEON() {
	conv.RegisterNCHWcKernelSet(gobackend.PriorityNEON, conv.NCHWcKernelSet{
		BlockSize:      8,
		DirectRow:      convNCHW8cDirectRowNEON,
		StemRow:        convNCHW8cStemRowNEON,
		DepthwisePlane: convNCHW8cDepthwisePlaneNEON,
		ReorderTo:      reorderBlockToNCHW8cNEON,
		ReorderFrom:    reorderBlockFromNCHW8cNEON,
		ReduceSumBlock: reduceSumBlockNCHW8cNEON,
		ReduceWinPlane: reduceWindowPlaneNCHW8cNEON,
	})
}

func convNCHW8cDirectRowNEON(args *conv.NCHWcTileArgs, nPixels int, ocPair bool) {
	if nPixels <= 0 {
		return
	}
	if ocPair {
		convNCHW8cRow16NEONAsm(args, nPixels)
		return
	}
	convNCHW8cRow8NEONAsm(args, nPixels)
}

func reduceSumBlockNCHW8cNEON(plane, out []float32, validC, hw int) {
	a0Lo := archsimd.BroadcastFloat32x4(0)
	a0Hi := a0Lo
	a1Lo := a0Lo
	a1Hi := a0Lo
	p := 0
	for ; p+2 <= hw; p += 2 {
		off := p * 8
		a0Lo = a0Lo.Add(archsimd.LoadFloat32x4(plane[off:]))
		a0Hi = a0Hi.Add(archsimd.LoadFloat32x4(plane[off+4:]))
		a1Lo = a1Lo.Add(archsimd.LoadFloat32x4(plane[off+8:]))
		a1Hi = a1Hi.Add(archsimd.LoadFloat32x4(plane[off+12:]))
	}
	accLo := a0Lo.Add(a1Lo)
	accHi := a0Hi.Add(a1Hi)
	for ; p < hw; p++ {
		off := p * 8
		accLo = accLo.Add(archsimd.LoadFloat32x4(plane[off:]))
		accHi = accHi.Add(archsimd.LoadFloat32x4(plane[off+4:]))
	}
	if validC == 8 {
		accLo.Store(out[0:])
		accHi.Store(out[4:])
		return
	}
	var tmp [8]float32
	accLo.StoreArray((*[4]float32)(tmp[0:4]))
	accHi.StoreArray((*[4]float32)(tmp[4:8]))
	copy(out[:validC], tmp[:validC])
}

func convNCHW8cStemRowNEON(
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
	vZero := archsimd.BroadcastFloat32x4(0)
	vLo := archsimd.BroadcastFloat32x4(clampMin)
	vHi := archsimd.BroadcastFloat32x4(clampMax)

	storeEp := func(lo, hi archsimd.Float32x4, off int) {
		if hasRes {
			lo = lo.Add(archsimd.LoadFloat32x4(resBatch[off:]))
			hi = hi.Add(archsimd.LoadFloat32x4(resBatch[off+4:]))
		}
		if isRelu {
			lo = lo.Max(vZero)
			hi = hi.Max(vZero)
		} else if isClamp {
			lo = lo.Max(vLo).Min(vHi)
			hi = hi.Max(vLo).Min(vHi)
		}
		lo.Store(outBatch[off:])
		hi.Store(outBatch[off+4:])
	}

	for ocb := range ocBlocks {
		wOCBase := ocb * inC * kHW * 8
		outRowBase := ocb*outBlockStride + outY*outW*8
		initLo, initHi := vZero, vZero
		if hasBias {
			initLo = archsimd.LoadFloat32x4(bias[ocb*8:])
			initHi = archsimd.LoadFloat32x4(bias[ocb*8+4:])
		}

		for outX := 0; outX < xIntStart; outX++ {
			aLo, aHi := initLo, initHi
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
						vIn := archsimd.BroadcastFloat32x4(inBatch[rowBase+inX0+kx])
						wOff := wKyBase + kx*8
						aLo = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff:]), aLo)
						aHi = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+4:]), aHi)
					}
				}
			}
			storeEp(aLo, aHi, outRowBase+outX*8)
		}

		outX := xIntStart
		for ; outX+4 <= xIntEnd; outX += 4 {
			a0Lo, a0Hi := initLo, initHi
			a1Lo, a1Hi := initLo, initHi
			a2Lo, a2Hi := initLo, initHi
			a3Lo, a3Hi := initLo, initHi
			inX0 := outX*strideW - padLeft
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*8
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW + inX0
					wKyBase := wICBase + ky*kW*8
					for kx := range kW {
						wOff := wKyBase + kx*8
						wLo := archsimd.LoadFloat32x4(packedW[wOff:])
						wHi := archsimd.LoadFloat32x4(packedW[wOff+4:])
						p := rowBase + kx
						x0 := archsimd.BroadcastFloat32x4(inBatch[p])
						x1 := archsimd.BroadcastFloat32x4(inBatch[p+strideW])
						x2 := archsimd.BroadcastFloat32x4(inBatch[p+2*strideW])
						x3 := archsimd.BroadcastFloat32x4(inBatch[p+3*strideW])
						a0Lo, a0Hi = x0.MulAdd(wLo, a0Lo), x0.MulAdd(wHi, a0Hi)
						a1Lo, a1Hi = x1.MulAdd(wLo, a1Lo), x1.MulAdd(wHi, a1Hi)
						a2Lo, a2Hi = x2.MulAdd(wLo, a2Lo), x2.MulAdd(wHi, a2Hi)
						a3Lo, a3Hi = x3.MulAdd(wLo, a3Lo), x3.MulAdd(wHi, a3Hi)
					}
				}
			}
			off := outRowBase + outX*8
			storeEp(a0Lo, a0Hi, off)
			storeEp(a1Lo, a1Hi, off+8)
			storeEp(a2Lo, a2Hi, off+16)
			storeEp(a3Lo, a3Hi, off+24)
		}

		for ; outX < outW; outX++ {
			aLo, aHi := initLo, initHi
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
						vIn := archsimd.BroadcastFloat32x4(inBatch[rowBase+inX0+kx])
						wOff := wKyBase + kx*8
						aLo = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff:]), aLo)
						aHi = vIn.MulAdd(archsimd.LoadFloat32x4(packedW[wOff+4:]), aHi)
					}
				}
			}
			storeEp(aLo, aHi, outRowBase+outX*8)
		}
	}
}
