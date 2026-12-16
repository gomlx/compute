// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package matmul

import (
	"simd"

	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	applyRowAddOrClampFloat32SIMDFn = applyRowAddOrClampFloat32SIMD
}

// applyRowAddOrClampFloat32SIMD fuses copy/in-place scalar row bias + optional elementwise residual
// + optional scalar clamp bounds in a single portable SIMD register pass (compiling to AVX-512,
// AVX2, or ARM64 NEON).
//
// Element-wise activations (Relu, HardSwish, LeakyRelu, Sigmoid, Silu, Selu, Tanh, Gelu, Softplus, etc.)
// are handled by activations.RowPostOpFn so activation math lives in a single place.
func applyRowAddOrClampFloat32SIMD(
	dst, src, res []float32,
	hasBias bool, bias float32,
	hasClamp bool, clampMin, clampMax float32,
) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	} else if !hasBias && !hasClamp {
		if &dst[0] != &src[0] {
			copy(dst, src[:n])
		}
		return
	}

	vBias := simd.BroadcastFloat32s(bias)
	vLen := vBias.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0

	if hasClamp {
		vLo := simd.BroadcastFloat32s(clampMin)
		vHi := simd.BroadcastFloat32s(clampMax)
		for ; i+vLen4 <= n; i += vLen4 {
			v0 := simd.LoadFloat32s(src[i:])
			v1 := simd.LoadFloat32s(src[i+vLen:])
			v2 := simd.LoadFloat32s(src[i+vLen2:])
			v3 := simd.LoadFloat32s(src[i+vLen3:])
			if hasBias {
				v0 = v0.Add(vBias)
				v1 = v1.Add(vBias)
				v2 = v2.Add(vBias)
				v3 = v3.Add(vBias)
			}
			if hasRes {
				v0 = v0.Add(simd.LoadFloat32s(res[i:]))
				v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:]))
				v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:]))
				v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:]))
			}
			v0.Max(vLo).Min(vHi).Store(dst[i:])
			v1.Max(vLo).Min(vHi).Store(dst[i+vLen:])
			v2.Max(vLo).Min(vHi).Store(dst[i+vLen2:])
			v3.Max(vLo).Min(vHi).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			v := simd.LoadFloat32s(src[i:])
			if hasBias {
				v = v.Add(vBias)
			}
			if hasRes {
				v = v.Add(simd.LoadFloat32s(res[i:]))
			}
			v.Max(vLo).Min(vHi).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			if hasBias {
				v = v.Add(vBias)
			}
			if hasRes {
				r, _ := simdmath.LoadFloat32sPart(res[i:])
				v = v.Add(r)
			}
			v.Max(vLo).Min(vHi).StorePart(dst[i:])
		}
		return
	}

	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:])
		v1 := simd.LoadFloat32s(src[i+vLen:])
		v2 := simd.LoadFloat32s(src[i+vLen2:])
		v3 := simd.LoadFloat32s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:]))
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:]))
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:]))
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:]))
		}
		v0.Store(dst[i:])
		v1.Store(dst[i+vLen:])
		v2.Store(dst[i+vLen2:])
		v3.Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:]))
		}
		v.Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v = v.Add(r)
		}
		v.StorePart(dst[i:])
	}
}
