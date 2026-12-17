// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package conv

import (
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		im2colStride2RowFn = im2colStride2RowAVX512
		im2colStride4RowFn = im2colStride4RowAVX512
	} else if gobackend.IsAVX2Allowed {
		im2colStride2RowFn = im2colStride2RowAVX2
		im2colStride4RowFn = im2colStride4RowAVX2
	}
}

var (
	im2colEvenIdx16 = [16]uint32{0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30}
	im2colDeintIdx8 = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}
)

// im2colStride2RowAVX512 copies dst[i] = src[2*i] for 0 <= i < count using AVX-512 VPERMI2PS
// (with AVX2 and scalar tail).
func im2colStride2RowAVX512(src, dst []float32, count int) {
	evenIdx := archsimd.LoadUint32x16Array(&im2colEvenIdx16)
	srcLen := len(src)
	i := 0
	for ; i+16 <= count && 2*i+32 <= srcLen; i += 16 {
		v0 := archsimd.LoadFloat32x16(src[2*i:])
		v1 := archsimd.LoadFloat32x16(src[2*i+16:])
		v0.ConcatPermute(v1, evenIdx).Store(dst[i:])
	}
	if i+8 <= count && 2*i+16 <= srcLen {
		permIdx := archsimd.LoadUint32x8Array(&im2colDeintIdx8)
		v0 := archsimd.LoadFloat32x8(src[2*i:])
		v1 := archsimd.LoadFloat32x8(src[2*i+8:])
		v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx).Store(dst[i:])
		i += 8
	}
	for ; i < count; i++ {
		dst[i] = src[2*i]
	}
}

// im2colStride2RowAVX2 copies dst[i] = src[2*i] for 0 <= i < count using AVX2 VSHUFPS + VPERMPS.
func im2colStride2RowAVX2(src, dst []float32, count int) {
	permIdx := archsimd.LoadUint32x8Array(&im2colDeintIdx8)
	srcLen := len(src)
	i := 0
	for ; i+8 <= count && 2*i+16 <= srcLen; i += 8 {
		v0 := archsimd.LoadFloat32x8(src[2*i:])
		v1 := archsimd.LoadFloat32x8(src[2*i+8:])
		v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx).Store(dst[i:])
	}
	for ; i < count; i++ {
		dst[i] = src[2*i]
	}
}

// im2colStride4RowAVX512 copies dst[i] = src[4*i] for 0 <= i < count using AVX-512 VPERMI2PS.
func im2colStride4RowAVX512(src, dst []float32, count int) {
	evenIdx := archsimd.LoadUint32x16Array(&im2colEvenIdx16)
	srcLen := len(src)
	i := 0
	for ; i+16 <= count && 4*i+64 <= srcLen; i += 16 {
		v0 := archsimd.LoadFloat32x16(src[4*i:])
		v1 := archsimd.LoadFloat32x16(src[4*i+16:])
		v2 := archsimd.LoadFloat32x16(src[4*i+32:])
		v3 := archsimd.LoadFloat32x16(src[4*i+48:])
		e0 := v0.ConcatPermute(v1, evenIdx)
		e1 := v2.ConcatPermute(v3, evenIdx)
		e0.ConcatPermute(e1, evenIdx).Store(dst[i:])
	}
	for ; i < count; i++ {
		dst[i] = src[4*i]
	}
}

// im2colStride4RowAVX2 copies dst[i] = src[4*i] for 0 <= i < count using AVX2 VSHUFPS + VPERMPS.
func im2colStride4RowAVX2(src, dst []float32, count int) {
	permIdx := archsimd.LoadUint32x8Array(&im2colDeintIdx8)
	srcLen := len(src)
	i := 0
	for ; i+8 <= count && 4*i+32 <= srcLen; i += 8 {
		v0 := archsimd.LoadFloat32x8(src[4*i:])
		v1 := archsimd.LoadFloat32x8(src[4*i+8:])
		v2 := archsimd.LoadFloat32x8(src[4*i+16:])
		v3 := archsimd.LoadFloat32x8(src[4*i+24:])
		e0 := v0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v1).Permute(permIdx)
		e1 := v2.ConcatPermuteScalarsGrouped(0, 2, 4, 6, v3).Permute(permIdx)
		e0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, e1).Permute(permIdx).Store(dst[i:])
	}
	for ; i < count; i++ {
		dst[i] = src[4*i]
	}
}
