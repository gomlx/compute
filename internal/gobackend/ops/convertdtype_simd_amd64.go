// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package ops

import (
	"simd/archsimd"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Int32, gobackend.PriorityAVX512, execConvertUint8ToInt32AVX512)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Int32, gobackend.PriorityAVX512, execConvertInt8ToInt32AVX512)
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Float32, gobackend.PriorityAVX512, execConvertUint8ToFloat32AVX512)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Float32, gobackend.PriorityAVX512, execConvertInt8ToFloat32AVX512)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Uint8, gobackend.PriorityAVX512, execConvertInt32ToUint8AVX512)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Int8, gobackend.PriorityAVX512, execConvertInt32ToInt8AVX512)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Uint8, gobackend.PriorityAVX512, execConvertFloat32ToUint8AVX512)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Int8, gobackend.PriorityAVX512, execConvertFloat32ToInt8AVX512)
	} else if gobackend.IsAVX2Allowed {
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Int32, gobackend.PriorityAVX2, execConvertUint8ToInt32AVX2)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Int32, gobackend.PriorityAVX2, execConvertInt8ToInt32AVX2)
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Float32, gobackend.PriorityAVX2, execConvertUint8ToFloat32AVX2)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Float32, gobackend.PriorityAVX2, execConvertInt8ToFloat32AVX2)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Uint8, gobackend.PriorityAVX2, execConvertInt32ToUint8AVX2)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Int8, gobackend.PriorityAVX2, execConvertInt32ToInt8AVX2)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Uint8, gobackend.PriorityAVX2, execConvertFloat32ToUint8AVX2)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Int8, gobackend.PriorityAVX2, execConvertFloat32ToInt8AVX2)
	}
}

// --- AVX-512 ---

func execConvertUint8ToInt32AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().Store(dst[i:])
		archsimd.LoadUint8x16(src[i+16:]).ExtendToUint32().ConvertToInt32().Store(dst[i+16:])
		archsimd.LoadUint8x16(src[i+32:]).ExtendToUint32().ConvertToInt32().Store(dst[i+32:])
		archsimd.LoadUint8x16(src[i+48:]).ExtendToUint32().ConvertToInt32().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertInt8ToInt32AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().Store(dst[i:])
		archsimd.LoadInt8x16(src[i+16:]).ExtendToInt32().Store(dst[i+16:])
		archsimd.LoadInt8x16(src[i+32:]).ExtendToInt32().Store(dst[i+32:])
		archsimd.LoadInt8x16(src[i+48:]).ExtendToInt32().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertUint8ToFloat32AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i:])
		archsimd.LoadUint8x16(src[i+16:]).ExtendToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+16:])
		archsimd.LoadUint8x16(src[i+32:]).ExtendToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+32:])
		archsimd.LoadUint8x16(src[i+48:]).ExtendToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

func execConvertInt8ToFloat32AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().ConvertToFloat32().Store(dst[i:])
		archsimd.LoadInt8x16(src[i+16:]).ExtendToInt32().ConvertToFloat32().Store(dst[i+16:])
		archsimd.LoadInt8x16(src[i+32:]).ExtendToInt32().ConvertToFloat32().Store(dst[i+32:])
		archsimd.LoadInt8x16(src[i+48:]).ExtendToInt32().ConvertToFloat32().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().ConvertToFloat32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

func execConvertInt32ToUint8AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]uint8)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadInt32x16(src[i:]).TruncToInt8().ConvertToUint8().Store(dst[i:])
		archsimd.LoadInt32x16(src[i+16:]).TruncToInt8().ConvertToUint8().Store(dst[i+16:])
		archsimd.LoadInt32x16(src[i+32:]).TruncToInt8().ConvertToUint8().Store(dst[i+32:])
		archsimd.LoadInt32x16(src[i+48:]).TruncToInt8().ConvertToUint8().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadInt32x16(src[i:]).TruncToInt8().ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertInt32ToInt8AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]int8)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadInt32x16(src[i:]).TruncToInt8().Store(dst[i:])
		archsimd.LoadInt32x16(src[i+16:]).TruncToInt8().Store(dst[i+16:])
		archsimd.LoadInt32x16(src[i+32:]).TruncToInt8().Store(dst[i+32:])
		archsimd.LoadInt32x16(src[i+48:]).TruncToInt8().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadInt32x16(src[i:]).TruncToInt8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}

func execConvertFloat32ToUint8AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]uint8)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadFloat32x16(src[i:]).ConvertToInt32().TruncToInt8().ConvertToUint8().Store(dst[i:])
		archsimd.LoadFloat32x16(src[i+16:]).ConvertToInt32().TruncToInt8().ConvertToUint8().Store(dst[i+16:])
		archsimd.LoadFloat32x16(src[i+32:]).ConvertToInt32().TruncToInt8().ConvertToUint8().Store(dst[i+32:])
		archsimd.LoadFloat32x16(src[i+48:]).ConvertToInt32().TruncToInt8().ConvertToUint8().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x16(src[i:]).ConvertToInt32().TruncToInt8().ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertFloat32ToInt8AVX512(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]int8)
	n := len(src)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadFloat32x16(src[i:]).ConvertToInt32().TruncToInt8().Store(dst[i:])
		archsimd.LoadFloat32x16(src[i+16:]).ConvertToInt32().TruncToInt8().Store(dst[i+16:])
		archsimd.LoadFloat32x16(src[i+32:]).ConvertToInt32().TruncToInt8().Store(dst[i+32:])
		archsimd.LoadFloat32x16(src[i+48:]).ConvertToInt32().TruncToInt8().Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x16(src[i:]).ConvertToInt32().TruncToInt8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}

// --- AVX2 ---

func execConvertUint8ToInt32AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		v.ExtendLo8ToUint32().ConvertToInt32().Store(dst[i:])
		v.ConcatShiftBytesRight(v, 8).ExtendLo8ToUint32().ConvertToInt32().Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertInt8ToInt32AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		v.ExtendLo8ToInt32().Store(dst[i:])
		vu := v.AsUint8x16()
		vu.ConcatShiftBytesRight(vu, 8).AsInt8x16().ExtendLo8ToInt32().Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertUint8ToFloat32AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		v.ExtendLo8ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i:])
		v.ConcatShiftBytesRight(v, 8).ExtendLo8ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

func execConvertInt8ToFloat32AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		v.ExtendLo8ToInt32().ConvertToFloat32().Store(dst[i:])
		vu := v.AsUint8x16()
		vu.ConcatShiftBytesRight(vu, 8).AsInt8x16().ExtendLo8ToInt32().ConvertToFloat32().Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

var (
	avx2PackLowBytesMask = [32]int8{
		0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
		0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
	}
	avx2PackWordsPermIdx = [8]uint32{0, 4, 1, 5, 2, 3, 6, 7}
)

// packInt32x8PairToInt8x16AVX2 packs 16 int32s (a[0..7], b[0..7]) by truncating each
// element to its low 8 bits using pure AVX2 instructions (VPAND, VPACKSSDW, VPSHUFB, VPERMD).
func packInt32x8PairToInt8x16AVX2(a, b, vFF archsimd.Int32x8, shuf archsimd.Int8x32, perm archsimd.Uint32x8) archsimd.Int8x16 {
	p16 := a.And(vFF).SaturateToInt16ConcatGrouped(b.And(vFF))
	p8 := p16.AsInt8x32().PermuteOrZeroGrouped(shuf)
	return p8.AsInt32x8().Permute(perm).GetLo().AsInt8x16()
}

func execConvertInt32ToUint8AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]uint8)
	n := len(src)
	vFF := archsimd.BroadcastInt32x8(0xFF)
	shuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	perm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		a := archsimd.LoadInt32x8(src[i:])
		b := archsimd.LoadInt32x8(src[i+8:])
		packInt32x8PairToInt8x16AVX2(a, b, vFF, shuf, perm).ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertInt32ToInt8AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]int8)
	n := len(src)
	vFF := archsimd.BroadcastInt32x8(0xFF)
	shuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	perm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		a := archsimd.LoadInt32x8(src[i:])
		b := archsimd.LoadInt32x8(src[i+8:])
		packInt32x8PairToInt8x16AVX2(a, b, vFF, shuf, perm).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}

func execConvertFloat32ToUint8AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]uint8)
	n := len(src)
	vFF := archsimd.BroadcastInt32x8(0xFF)
	shuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	perm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		a := archsimd.LoadFloat32x8(src[i:]).ConvertToInt32()
		b := archsimd.LoadFloat32x8(src[i+8:]).ConvertToInt32()
		packInt32x8PairToInt8x16AVX2(a, b, vFF, shuf, perm).ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertFloat32ToInt8AVX2(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]int8)
	n := len(src)
	vFF := archsimd.BroadcastInt32x8(0xFF)
	shuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	perm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		a := archsimd.LoadFloat32x8(src[i:]).ConvertToInt32()
		b := archsimd.LoadFloat32x8(src[i+8:]).ConvertToInt32()
		packInt32x8PairToInt8x16AVX2(a, b, vFF, shuf, perm).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}
