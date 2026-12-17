// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package ops

import (
	"simd/archsimd"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
)

var (
	dwEvenIdx16 = [16]uint32{0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30}
	dwOddIdx16  = [16]uint32{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
	dwDeintIdx8 = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

func init() {
	if gobackend.IsAVX512Allowed {
		reduceWindowNCHWRowStride1Fn = reduceWindowNCHWRowStride1AVX512
		reduceWindowNCHWRowStride2Fn = reduceWindowNCHWRowStride2AVX512
	} else if gobackend.IsAVX2Allowed {
		reduceWindowNCHWRowStride1Fn = reduceWindowNCHWRowStride1AVX2
		reduceWindowNCHWRowStride2Fn = reduceWindowNCHWRowStride2AVX2
	}
}

func maxNaNAwareAVX512(a, b archsimd.Float32x16) archsimd.Float32x16 {
	return a.IfElse(a.IsNaN(), a.Max(b))
}

func minNaNAwareAVX512(a, b archsimd.Float32x16) archsimd.Float32x16 {
	return a.IfElse(a.IsNaN(), a.Min(b))
}

func maxNaNAwareAVX2(a, b archsimd.Float32x8) archsimd.Float32x8 {
	return a.IfElse(a.IsNaN(), a.Max(b))
}

func minNaNAwareAVX2(a, b archsimd.Float32x8) archsimd.Float32x8 {
	return a.IfElse(a.IsNaN(), a.Min(b))
}

func reduceWindowNCHWRowStride1AVX512(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
) {
	x := xIntStart
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		for ; x+16 <= xIntEnd; x += 16 {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := archsimd.LoadFloat32x16(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = maxNaNAwareAVX512(acc, archsimd.LoadFloat32x16(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = maxNaNAwareAVX512(acc, archsimd.LoadFloat32x16(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	case compute.ReduceOpMin:
		for ; x+16 <= xIntEnd; x += 16 {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := archsimd.LoadFloat32x16(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = minNaNAwareAVX512(acc, archsimd.LoadFloat32x16(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = minNaNAwareAVX512(acc, archsimd.LoadFloat32x16(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	default: // ReduceOpSum
		for ; x+16 <= xIntEnd; x += 16 {
			xIn := x - padLeft
			acc := archsimd.BroadcastFloat32x16(0)
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = acc.Add(archsimd.LoadFloat32x16(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	}
	if x < xIntEnd {
		reduceWindowNCHWRowStride1AVX2(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, x, xIntEnd)
	}
}

func reduceWindowNCHWRowStride1AVX2(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
) {
	x := xIntStart
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		for ; x+8 <= xIntEnd; x += 8 {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := archsimd.LoadFloat32x8(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = maxNaNAwareAVX2(acc, archsimd.LoadFloat32x8(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = maxNaNAwareAVX2(acc, archsimd.LoadFloat32x8(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	case compute.ReduceOpMin:
		for ; x+8 <= xIntEnd; x += 8 {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := archsimd.LoadFloat32x8(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = minNaNAwareAVX2(acc, archsimd.LoadFloat32x8(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = minNaNAwareAVX2(acc, archsimd.LoadFloat32x8(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	default: // ReduceOpSum
		for ; x+8 <= xIntEnd; x += 8 {
			xIn := x - padLeft
			acc := archsimd.BroadcastFloat32x8(0)
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = acc.Add(archsimd.LoadFloat32x8(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	}
	if x < xIntEnd {
		reduceWindowNCHWRowInteriorScalar(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, 1, padLeft, x, xIntEnd)
	}
}

func reduceWindowNCHWRowStride2AVX512(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
) {
	evenIdx := archsimd.LoadUint32x16Array(&dwEvenIdx16)
	oddIdx := archsimd.LoadUint32x16Array(&dwOddIdx16)
	x := xIntStart
	maxWx := 0
	if winW >= 3 {
		maxWx = winW - 1
	}
	// Guard: loading 32 floats from xIn + wx (up to maxWx) stays within the current row [0, inW).
	for ; x+16 <= xIntEnd && (2*x-padLeft+maxWx+32) <= inW; x += 16 {
		xIn := 2*x - padLeft
		switch reductionType { //nolint:exhaustive
		case compute.ReduceOpMax:
			var acc archsimd.Float32x16
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x16(inFlat[r:])
				v1 := archsimd.LoadFloat32x16(inFlat[r+16:])
				e := v0.ConcatPermute(v1, evenIdx)
				if wy == wyStart {
					acc = e
				} else {
					acc = maxNaNAwareAVX512(acc, e)
				}
				if winW >= 2 {
					o := v0.ConcatPermute(v1, oddIdx)
					acc = maxNaNAwareAVX512(acc, o)
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x16(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x16(inFlat[r+wx+16:])
					acc = maxNaNAwareAVX512(acc, w0.ConcatPermute(w1, evenIdx))
				}
			}
			acc.Store(outRow[x:])
		case compute.ReduceOpMin:
			var acc archsimd.Float32x16
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x16(inFlat[r:])
				v1 := archsimd.LoadFloat32x16(inFlat[r+16:])
				e := v0.ConcatPermute(v1, evenIdx)
				if wy == wyStart {
					acc = e
				} else {
					acc = minNaNAwareAVX512(acc, e)
				}
				if winW >= 2 {
					o := v0.ConcatPermute(v1, oddIdx)
					acc = minNaNAwareAVX512(acc, o)
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x16(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x16(inFlat[r+wx+16:])
					acc = minNaNAwareAVX512(acc, w0.ConcatPermute(w1, evenIdx))
				}
			}
			acc.Store(outRow[x:])
		default: // ReduceOpSum
			acc := archsimd.BroadcastFloat32x16(0)
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x16(inFlat[r:])
				v1 := archsimd.LoadFloat32x16(inFlat[r+16:])
				acc = acc.Add(v0.ConcatPermute(v1, evenIdx))
				if winW >= 2 {
					acc = acc.Add(v0.ConcatPermute(v1, oddIdx))
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x16(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x16(inFlat[r+wx+16:])
					acc = acc.Add(w0.ConcatPermute(w1, evenIdx))
				}
			}
			acc.Store(outRow[x:])
		}
	}
	if x < xIntEnd {
		reduceWindowNCHWRowStride2AVX2(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, x, xIntEnd)
	}
}

func reduceWindowNCHWRowStride2AVX2(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
) {
	permIdx := archsimd.LoadUint32x8Array(&dwDeintIdx8)
	x := xIntStart
	maxWx := 0
	if winW >= 3 {
		maxWx = winW - 1
	}
	for ; x+8 <= xIntEnd && (2*x-padLeft+maxWx+16) <= inW; x += 8 {
		xIn := 2*x - padLeft
		switch reductionType { //nolint:exhaustive
		case compute.ReduceOpMax:
			var acc archsimd.Float32x8
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x8(inFlat[r:])
				v1 := archsimd.LoadFloat32x8(inFlat[r+8:])
				e := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
				if wy == wyStart {
					acc = e
				} else {
					acc = maxNaNAwareAVX2(acc, e)
				}
				if winW >= 2 {
					o := v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					acc = maxNaNAwareAVX2(acc, o)
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x8(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x8(inFlat[r+wx+8:])
					acc = maxNaNAwareAVX2(acc, w0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, w1).Permute(permIdx))
				}
			}
			acc.Store(outRow[x:])
		case compute.ReduceOpMin:
			var acc archsimd.Float32x8
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x8(inFlat[r:])
				v1 := archsimd.LoadFloat32x8(inFlat[r+8:])
				e := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
				if wy == wyStart {
					acc = e
				} else {
					acc = minNaNAwareAVX2(acc, e)
				}
				if winW >= 2 {
					o := v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx)
					acc = minNaNAwareAVX2(acc, o)
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x8(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x8(inFlat[r+wx+8:])
					acc = minNaNAwareAVX2(acc, w0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, w1).Permute(permIdx))
				}
			}
			acc.Store(outRow[x:])
		default: // ReduceOpSum
			acc := archsimd.BroadcastFloat32x8(0)
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				v0 := archsimd.LoadFloat32x8(inFlat[r:])
				v1 := archsimd.LoadFloat32x8(inFlat[r+8:])
				acc = acc.Add(v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx))
				if winW >= 2 {
					acc = acc.Add(v0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, v1).Permute(permIdx))
				}
				for wx := 2; wx < winW; wx++ {
					w0 := archsimd.LoadFloat32x8(inFlat[r+wx:])
					w1 := archsimd.LoadFloat32x8(inFlat[r+wx+8:])
					acc = acc.Add(w0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, w1).Permute(permIdx))
				}
			}
			acc.Store(outRow[x:])
		}
	}
	if x < xIntEnd {
		reduceWindowNCHWRowInteriorScalar(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, 2, padLeft, x, xIntEnd)
	}
}
