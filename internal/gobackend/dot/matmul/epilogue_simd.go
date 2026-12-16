// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package matmul

import (
	"simd"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	applyRowPostOpFloat32SIMDFn = applyRowPostOpFloat32SIMD
}

// applyRowPostOpFloat32SIMD fuses copy/in-place row bias + residual + simple activation (None, Relu, Clamp)
// in a single portable SIMD register pass (compiling to AVX-512, AVX2, or ARM64 NEON).
// Returns true if the entire post-op (including activation/clamp) was applied.
func applyRowPostOpFloat32SIMD(
	dst, src, res []float32,
	hasBias bool, bias float32,
	actType compute.ActivationType,
	hasClamp bool, clampMin, clampMax float32,
) bool {
	// Only fuse ActivationNone, ActivationRelu, or Clamp bounds in a single register pass;
	// callers handle general activations (e.g. HardSwish, Swish, Gelu) via actFn after bias+residual.
	doRelu := !hasClamp && actType == compute.ActivationRelu
	if !hasClamp && actType != compute.ActivationNone && !doRelu {
		return false
	}
	n := len(dst)
	if n == 0 {
		return true
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}

	vBias := simd.BroadcastFloat32s(bias)
	vZero := simd.BroadcastFloat32s(0)
	vLo := simd.BroadcastFloat32s(clampMin)
	vHi := simd.BroadcastFloat32s(clampMax)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen

	i := 0
	switch {
	case !hasRes && hasBias && doRelu:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Max(vZero).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Max(vZero).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Max(vZero).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Max(vZero).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Max(vZero).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			v.Add(vBias).Max(vZero).StorePart(dst[i:])
		}

	case !hasRes && hasBias && hasClamp:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Max(vLo).Min(vHi).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Max(vLo).Min(vHi).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Max(vLo).Min(vHi).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Max(vLo).Min(vHi).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Max(vLo).Min(vHi).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			v.Add(vBias).Max(vLo).Min(vHi).StorePart(dst[i:])
		}

	case !hasRes && hasBias:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			v.Add(vBias).StorePart(dst[i:])
		}

	case !hasRes && doRelu:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Max(vZero).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Max(vZero).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Max(vZero).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Max(vZero).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Max(vZero).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			v.Max(vZero).StorePart(dst[i:])
		}

	case !hasRes && hasClamp:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Max(vLo).Min(vHi).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Max(vLo).Min(vHi).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Max(vLo).Min(vHi).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Max(vLo).Min(vHi).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Max(vLo).Min(vHi).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			v.Max(vLo).Min(vHi).StorePart(dst[i:])
		}

	case hasRes && hasBias && doRelu:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Max(vZero).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen:])).Max(vZero).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen2:])).Max(vZero).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen3:])).Max(vZero).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Max(vZero).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(vBias).Add(r).Max(vZero).StorePart(dst[i:])
		}

	case hasRes && hasBias && hasClamp:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Max(vLo).Min(vHi).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen:])).Max(vLo).Min(vHi).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen2:])).Max(vLo).Min(vHi).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen3:])).Max(vLo).Min(vHi).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Max(vLo).Min(vHi).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(vBias).Add(r).Max(vLo).Min(vHi).StorePart(dst[i:])
		}

	case hasRes && hasBias:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen:])).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen2:])).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(vBias).Add(simd.LoadFloat32s(res[i+vLen3:])).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(vBias).Add(simd.LoadFloat32s(res[i:])).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(vBias).Add(r).StorePart(dst[i:])
		}

	case hasRes && doRelu:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Max(vZero).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(simd.LoadFloat32s(res[i+vLen:])).Max(vZero).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(simd.LoadFloat32s(res[i+vLen2:])).Max(vZero).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(simd.LoadFloat32s(res[i+vLen3:])).Max(vZero).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Max(vZero).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(r).Max(vZero).StorePart(dst[i:])
		}

	case hasRes && hasClamp:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Max(vLo).Min(vHi).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(simd.LoadFloat32s(res[i+vLen:])).Max(vLo).Min(vHi).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(simd.LoadFloat32s(res[i+vLen2:])).Max(vLo).Min(vHi).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(simd.LoadFloat32s(res[i+vLen3:])).Max(vLo).Min(vHi).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Max(vLo).Min(vHi).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(r).Max(vLo).Min(vHi).StorePart(dst[i:])
		}

	case hasRes:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Store(dst[i:])
			simd.LoadFloat32s(src[i+vLen:]).Add(simd.LoadFloat32s(res[i+vLen:])).Store(dst[i+vLen:])
			simd.LoadFloat32s(src[i+vLen2:]).Add(simd.LoadFloat32s(res[i+vLen2:])).Store(dst[i+vLen2:])
			simd.LoadFloat32s(src[i+vLen3:]).Add(simd.LoadFloat32s(res[i+vLen3:])).Store(dst[i+vLen3:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(src[i:]).Add(simd.LoadFloat32s(res[i:])).Store(dst[i:])
		}
		if i < n {
			v, _ := simdmath.LoadFloat32sPart(src[i:])
			r, _ := simdmath.LoadFloat32sPart(res[i:])
			v.Add(r).StorePart(dst[i:])
		}

	default:
		copy(dst, src[:n])
	}
	return true
}
