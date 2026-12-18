// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package ops

import (
	"simd/archsimd"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsNEONAllowed {
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Int32, gobackend.PriorityNEON, execConvertUint8ToInt32NEON)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Int32, gobackend.PriorityNEON, execConvertInt8ToInt32NEON)
		ConvertDTypePairMap.Register(dtypes.Uint8, dtypes.Float32, gobackend.PriorityNEON, execConvertUint8ToFloat32NEON)
		ConvertDTypePairMap.Register(dtypes.Int8, dtypes.Float32, gobackend.PriorityNEON, execConvertInt8ToFloat32NEON)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Uint8, gobackend.PriorityNEON, execConvertInt32ToUint8NEON)
		ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Int8, gobackend.PriorityNEON, execConvertInt32ToInt8NEON)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Uint8, gobackend.PriorityNEON, execConvertFloat32ToUint8NEON)
		ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Int8, gobackend.PriorityNEON, execConvertFloat32ToInt8NEON)
	}
}

func execConvertUint8ToInt32NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		lo16 := v.ExtendLo8ToUint16()
		hi16 := v.HiToLo().ExtendLo8ToUint16()
		lo16.ExtendLo4ToUint32().ConvertToInt32().Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().Store(dst[i+4:])
		hi16.ExtendLo4ToUint32().ConvertToInt32().Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertInt8ToInt32NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]int32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		lo16 := v.ExtendLo8ToInt16()
		hi16 := v.HiToLo().ExtendLo8ToInt16()
		lo16.ExtendLo4ToInt32().Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToInt32().Store(dst[i+4:])
		hi16.ExtendLo4ToInt32().Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToInt32().Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}

func execConvertUint8ToFloat32NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]uint8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		lo16 := v.ExtendLo8ToUint16()
		hi16 := v.HiToLo().ExtendLo8ToUint16()
		lo16.ExtendLo4ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+4:])
		hi16.ExtendLo4ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().ConvertToFloat32().Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

func execConvertInt8ToFloat32NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int8)
	dst := output.Flat.([]float32)
	n := len(src)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		lo16 := v.ExtendLo8ToInt16()
		hi16 := v.HiToLo().ExtendLo8ToInt16()
		lo16.ExtendLo4ToInt32().ConvertToFloat32().Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToInt32().ConvertToFloat32().Store(dst[i+4:])
		hi16.ExtendLo4ToInt32().ConvertToFloat32().Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToInt32().ConvertToFloat32().Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

var (
	neonPackLoIdx = [16]int8{0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1}
	neonPackHiIdx = [16]int8{-1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 1, 3, 5, 7}
)

func pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3 archsimd.Int32x4, idxLo, idxHi archsimd.Int8x16) archsimd.Int8x16 {
	// v0.TruncToInt16() places 4 int16s in lanes 0..3; InterleaveLo interleaves
	// v0 and v1 into lanes 0..7 ([a0, b0, a1, b1, a2, b2, a3, b3]), then
	// TruncToInt8 narrows all 8 lanes to bytes 0..7.
	b01 := v0.TruncToInt16().InterleaveLo(v1.TruncToInt16()).TruncToInt8()
	b23 := v2.TruncToInt16().InterleaveLo(v3.TruncToInt16()).TruncToInt8()
	return b01.LookupOrZero(idxLo).Or(b23.LookupOrZero(idxHi))
}

func execConvertInt32ToUint8NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]uint8)
	n := len(src)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		v0 := archsimd.LoadInt32x4(src[i:])
		v1 := archsimd.LoadInt32x4(src[i+4:])
		v2 := archsimd.LoadInt32x4(src[i+8:])
		v3 := archsimd.LoadInt32x4(src[i+12:])
		pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertInt32ToInt8NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]int8)
	n := len(src)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		v0 := archsimd.LoadInt32x4(src[i:])
		v1 := archsimd.LoadInt32x4(src[i+4:])
		v2 := archsimd.LoadInt32x4(src[i+8:])
		v3 := archsimd.LoadInt32x4(src[i+12:])
		pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}

func execConvertFloat32ToUint8NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]uint8)
	n := len(src)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		v0 := archsimd.LoadFloat32x4(src[i:]).ConvertToInt32()
		v1 := archsimd.LoadFloat32x4(src[i+4:]).ConvertToInt32()
		v2 := archsimd.LoadFloat32x4(src[i+8:]).ConvertToInt32()
		v3 := archsimd.LoadFloat32x4(src[i+12:]).ConvertToInt32()
		pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).ConvertToUint8().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = uint8(src[i])
	}
}

func execConvertFloat32ToInt8NEON(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]int8)
	n := len(src)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	for ; i+16 <= n; i += 16 {
		v0 := archsimd.LoadFloat32x4(src[i:]).ConvertToInt32()
		v1 := archsimd.LoadFloat32x4(src[i+4:]).ConvertToInt32()
		v2 := archsimd.LoadFloat32x4(src[i+8:]).ConvertToInt32()
		v3 := archsimd.LoadFloat32x4(src[i+12:]).ConvertToInt32()
		pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int8(src[i])
	}
}
