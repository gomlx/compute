// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package ops

import (
	"math"
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsNEONAllowed {
		quantizeLinearF32ToU8Kernel = quantizeLinearF32ToU8NEON
		quantizeLinearF32ToI8Kernel = quantizeLinearF32ToI8NEON
		convertSubU8ToI32Kernel = convertSubU8ToI32NEON
		convertSubI8ToI32Kernel = convertSubI8ToI32NEON
	}
}

func quantizeLinearF32ToU8NEON(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x4(scale)
	vZP := archsimd.BroadcastFloat32x4(zp)
	vLo := archsimd.BroadcastFloat32x4(lo)
	vHi := archsimd.BroadcastFloat32x4(hi)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	if isMul {
		for ; i+16 <= n; i += 16 {
			v0 := archsimd.LoadFloat32x4(src[i:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v1 := archsimd.LoadFloat32x4(src[i+4:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v2 := archsimd.LoadFloat32x4(src[i+8:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v3 := archsimd.LoadFloat32x4(src[i+12:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).ConvertToUint8().Store(dst[i:])
		}
	} else {
		for ; i+16 <= n; i += 16 {
			v0 := archsimd.LoadFloat32x4(src[i:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v1 := archsimd.LoadFloat32x4(src[i+4:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v2 := archsimd.LoadFloat32x4(src[i+8:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v3 := archsimd.LoadFloat32x4(src[i+12:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).ConvertToUint8().Store(dst[i:])
		}
	}
	for ; i < n; i++ {
		var v float32
		if isMul {
			v = src[i] * scale
		} else {
			v = src[i] / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = uint8(v)
	}
}

func quantizeLinearF32ToI8NEON(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x4(scale)
	vZP := archsimd.BroadcastFloat32x4(zp)
	vLo := archsimd.BroadcastFloat32x4(lo)
	vHi := archsimd.BroadcastFloat32x4(hi)
	idxLo := archsimd.LoadInt8x16Array(&neonPackLoIdx)
	idxHi := archsimd.LoadInt8x16Array(&neonPackHiIdx)
	i := 0
	if isMul {
		for ; i+16 <= n; i += 16 {
			v0 := archsimd.LoadFloat32x4(src[i:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v1 := archsimd.LoadFloat32x4(src[i+4:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v2 := archsimd.LoadFloat32x4(src[i+8:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v3 := archsimd.LoadFloat32x4(src[i+12:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).Store(dst[i:])
		}
	} else {
		for ; i+16 <= n; i += 16 {
			v0 := archsimd.LoadFloat32x4(src[i:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v1 := archsimd.LoadFloat32x4(src[i+4:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v2 := archsimd.LoadFloat32x4(src[i+8:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			v3 := archsimd.LoadFloat32x4(src[i+12:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			pack4xInt32x4ToInt8x16NEON(v0, v1, v2, v3, idxLo, idxHi).Store(dst[i:])
		}
	}
	for ; i < n; i++ {
		var v float32
		if isMul {
			v = src[i] * scale
		} else {
			v = src[i] / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = int8(v)
	}
}

func convertSubU8ToI32NEON(src []uint8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x4(zp)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		lo16 := v.ExtendLo8ToUint16()
		hi16 := v.HiToLo().ExtendLo8ToUint16()
		lo16.ExtendLo4ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+4:])
		hi16.ExtendLo4ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}

func convertSubI8ToI32NEON(src []int8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x4(zp)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		lo16 := v.ExtendLo8ToInt16()
		hi16 := v.HiToLo().ExtendLo8ToInt16()
		lo16.ExtendLo4ToInt32().Sub(vZP).Store(dst[i:])
		lo16.HiToLo().ExtendLo4ToInt32().Sub(vZP).Store(dst[i+4:])
		hi16.ExtendLo4ToInt32().Sub(vZP).Store(dst[i+8:])
		hi16.HiToLo().ExtendLo4ToInt32().Sub(vZP).Store(dst[i+12:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}
