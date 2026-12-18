// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package ops

import (
	"math"
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		quantizeLinearF32ToU8Kernel = quantizeLinearF32ToU8AVX512
		quantizeLinearF32ToI8Kernel = quantizeLinearF32ToI8AVX512
		convertSubU8ToI32Kernel = convertSubU8ToI32AVX512
		convertSubI8ToI32Kernel = convertSubI8ToI32AVX512
	} else if gobackend.IsAVX2Allowed {
		quantizeLinearF32ToU8Kernel = quantizeLinearF32ToU8AVX2
		quantizeLinearF32ToI8Kernel = quantizeLinearF32ToI8AVX2
		convertSubU8ToI32Kernel = convertSubU8ToI32AVX2
		convertSubI8ToI32Kernel = convertSubI8ToI32AVX2
	}
}

// --- AVX-512 ---

func quantizeLinearF32ToU8AVX512(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x16(scale)
	vZP := archsimd.BroadcastFloat32x16(zp)
	vLo := archsimd.BroadcastFloat32x16(lo)
	vHi := archsimd.BroadcastFloat32x16(hi)
	i := 0
	if isMul {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(src[i:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v1 := archsimd.LoadFloat32x16(src[i+16:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v2 := archsimd.LoadFloat32x16(src[i+32:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v3 := archsimd.LoadFloat32x16(src[i+48:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v0.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i:])
			v1.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+16:])
			v2.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+32:])
			v3.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+48:])
		}
		for ; i+16 <= n; i += 16 {
			archsimd.LoadFloat32x16(src[i:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi).
				ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i:])
		}
	} else {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(src[i:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v1 := archsimd.LoadFloat32x16(src[i+16:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v2 := archsimd.LoadFloat32x16(src[i+32:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v3 := archsimd.LoadFloat32x16(src[i+48:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v0.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i:])
			v1.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+16:])
			v2.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+32:])
			v3.ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i+48:])
		}
		for ; i+16 <= n; i += 16 {
			archsimd.LoadFloat32x16(src[i:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi).
				ConvertToInt32().TruncToInt8().AsUint8x16().Store(dst[i:])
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

func quantizeLinearF32ToI8AVX512(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x16(scale)
	vZP := archsimd.BroadcastFloat32x16(zp)
	vLo := archsimd.BroadcastFloat32x16(lo)
	vHi := archsimd.BroadcastFloat32x16(hi)
	i := 0
	if isMul {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(src[i:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v1 := archsimd.LoadFloat32x16(src[i+16:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v2 := archsimd.LoadFloat32x16(src[i+32:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v3 := archsimd.LoadFloat32x16(src[i+48:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v0.ConvertToInt32().TruncToInt8().Store(dst[i:])
			v1.ConvertToInt32().TruncToInt8().Store(dst[i+16:])
			v2.ConvertToInt32().TruncToInt8().Store(dst[i+32:])
			v3.ConvertToInt32().TruncToInt8().Store(dst[i+48:])
		}
		for ; i+16 <= n; i += 16 {
			archsimd.LoadFloat32x16(src[i:]).Mul(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi).
				ConvertToInt32().TruncToInt8().Store(dst[i:])
		}
	} else {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(src[i:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v1 := archsimd.LoadFloat32x16(src[i+16:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v2 := archsimd.LoadFloat32x16(src[i+32:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v3 := archsimd.LoadFloat32x16(src[i+48:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi)
			v0.ConvertToInt32().TruncToInt8().Store(dst[i:])
			v1.ConvertToInt32().TruncToInt8().Store(dst[i+16:])
			v2.ConvertToInt32().TruncToInt8().Store(dst[i+32:])
			v3.ConvertToInt32().TruncToInt8().Store(dst[i+48:])
		}
		for ; i+16 <= n; i += 16 {
			archsimd.LoadFloat32x16(src[i:]).Div(vScale).RoundScaled(0).Add(vZP).Max(vLo).Min(vHi).
				ConvertToInt32().TruncToInt8().Store(dst[i:])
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

func convertSubU8ToI32AVX512(src []uint8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x16(zp)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().Sub(vZP).Store(dst[i:])
		archsimd.LoadUint8x16(src[i+16:]).ExtendToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+16:])
		archsimd.LoadUint8x16(src[i+32:]).ExtendToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+32:])
		archsimd.LoadUint8x16(src[i+48:]).ExtendToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadUint8x16(src[i:]).ExtendToUint32().ConvertToInt32().Sub(vZP).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}

func convertSubI8ToI32AVX512(src []int8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x16(zp)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().Sub(vZP).Store(dst[i:])
		archsimd.LoadInt8x16(src[i+16:]).ExtendToInt32().Sub(vZP).Store(dst[i+16:])
		archsimd.LoadInt8x16(src[i+32:]).ExtendToInt32().Sub(vZP).Store(dst[i+32:])
		archsimd.LoadInt8x16(src[i+48:]).ExtendToInt32().Sub(vZP).Store(dst[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadInt8x16(src[i:]).ExtendToInt32().Sub(vZP).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}

// --- AVX2 ---

func quantizeLinearF32ToU8AVX2(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x8(scale)
	vZP := archsimd.BroadcastFloat32x8(zp)
	vLo := archsimd.BroadcastFloat32x8(lo)
	vHi := archsimd.BroadcastFloat32x8(hi)
	vMaskFF := archsimd.BroadcastInt32x8(0xFF)
	vShuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	vPerm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	if isMul {
		for ; i+16 <= n; i += 16 {
			a := archsimd.LoadFloat32x8(src[i:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			b := archsimd.LoadFloat32x8(src[i+8:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			packInt32x8PairToInt8x16AVX2(a, b, vMaskFF, vShuf, vPerm).AsUint8x16().Store(dst[i:])
		}
	} else {
		for ; i+16 <= n; i += 16 {
			a := archsimd.LoadFloat32x8(src[i:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			b := archsimd.LoadFloat32x8(src[i+8:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			packInt32x8PairToInt8x16AVX2(a, b, vMaskFF, vShuf, vPerm).AsUint8x16().Store(dst[i:])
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

func quantizeLinearF32ToI8AVX2(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool) {
	n := len(src)
	vScale := archsimd.BroadcastFloat32x8(scale)
	vZP := archsimd.BroadcastFloat32x8(zp)
	vLo := archsimd.BroadcastFloat32x8(lo)
	vHi := archsimd.BroadcastFloat32x8(hi)
	vMaskFF := archsimd.BroadcastInt32x8(0xFF)
	vShuf := archsimd.LoadInt8x32Array(&avx2PackLowBytesMask)
	vPerm := archsimd.LoadUint32x8Array(&avx2PackWordsPermIdx)
	i := 0
	if isMul {
		for ; i+16 <= n; i += 16 {
			a := archsimd.LoadFloat32x8(src[i:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			b := archsimd.LoadFloat32x8(src[i+8:]).Mul(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			packInt32x8PairToInt8x16AVX2(a, b, vMaskFF, vShuf, vPerm).Store(dst[i:])
		}
	} else {
		for ; i+16 <= n; i += 16 {
			a := archsimd.LoadFloat32x8(src[i:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			b := archsimd.LoadFloat32x8(src[i+8:]).Div(vScale).Round().Add(vZP).Max(vLo).Min(vHi).ConvertToInt32()
			packInt32x8PairToInt8x16AVX2(a, b, vMaskFF, vShuf, vPerm).Store(dst[i:])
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

func convertSubU8ToI32AVX2(src []uint8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x8(zp)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadUint8x16(src[i:])
		v.ExtendLo8ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i:])
		v.ConcatShiftBytesRight(v, 8).ExtendLo8ToUint32().ConvertToInt32().Sub(vZP).Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}

func convertSubI8ToI32AVX2(src []int8, dst []int32, zp int32) {
	n := len(src)
	vZP := archsimd.BroadcastInt32x8(zp)
	i := 0
	for ; i+16 <= n; i += 16 {
		v := archsimd.LoadInt8x16(src[i:])
		v.ExtendLo8ToInt32().Sub(vZP).Store(dst[i:])
		vu := v.AsUint8x16()
		vu.ConcatShiftBytesRight(vu, 8).AsInt8x16().ExtendLo8ToInt32().Sub(vZP).Store(dst[i+8:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i]) - zp
	}
}
