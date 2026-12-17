// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !amd64 && goexperiment.simd && go1.27

package ops

import (
	"simd"

	"github.com/gomlx/compute"
)

func init() {
	reduceWindowNCHWRowStride1Fn = reduceWindowNCHWRowStride1SIMD
}

func maxNaNAwareSIMD(a, b simd.Float32s) simd.Float32s {
	return a.IfElse(a.NotEqual(a), b.IfElse(b.NotEqual(b), a.Max(b)))
}

func minNaNAwareSIMD(a, b simd.Float32s) simd.Float32s {
	return a.IfElse(a.NotEqual(a), b.IfElse(b.NotEqual(b), a.Min(b)))
}

func reduceWindowNCHWRowStride1SIMD(
	reductionType compute.ReduceOpType,
	inFlat, outRow []float32,
	inPlaneBase, inW, inY0, wyStart, wyEnd, winW, padLeft, xIntStart, xIntEnd int,
) {
	vLen := simd.BroadcastFloat32s(0).Len()
	x := xIntStart
	switch reductionType { //nolint:exhaustive
	case compute.ReduceOpMax:
		for ; x+vLen <= xIntEnd; x += vLen {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := simd.LoadFloat32s(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = maxNaNAwareSIMD(acc, simd.LoadFloat32s(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = maxNaNAwareSIMD(acc, simd.LoadFloat32s(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	case compute.ReduceOpMin:
		for ; x+vLen <= xIntEnd; x += vLen {
			xIn := x - padLeft
			r0 := inPlaneBase + (inY0+wyStart)*inW + xIn
			acc := simd.LoadFloat32s(inFlat[r0:])
			for wx := 1; wx < winW; wx++ {
				acc = minNaNAwareSIMD(acc, simd.LoadFloat32s(inFlat[r0+wx:]))
			}
			for wy := wyStart + 1; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = minNaNAwareSIMD(acc, simd.LoadFloat32s(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	default: // ReduceOpSum
		for ; x+vLen <= xIntEnd; x += vLen {
			xIn := x - padLeft
			acc := simd.BroadcastFloat32s(0)
			for wy := wyStart; wy < wyEnd; wy++ {
				r := inPlaneBase + (inY0+wy)*inW + xIn
				for wx := range winW {
					acc = acc.Add(simd.LoadFloat32s(inFlat[r+wx:]))
				}
			}
			acc.Store(outRow[x:])
		}
	}
	if x < xIntEnd {
		reduceWindowNCHWRowInteriorScalar(reductionType, inFlat, outRow, inPlaneBase, inW, inY0, wyStart, wyEnd, winW, 1, padLeft, x, xIntEnd)
	}
}
