// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package fusedops

import "simd"

func init() {
	ropeSplitHalfFloat32Fn = ropeSplitHalfFloat32SIMD
}

// ropeSplitHalfFloat32SIMD applies split-half RoPE to a single contiguous rotary slice
// x[0:2*halfDim] -> out[0:2*halfDim] using cos[0:halfDim] and sin[0:halfDim].
// Safe when x and out alias (in-place rotation).
func ropeSplitHalfFloat32SIMD(x, cos, sin, out []float32, halfDim int, inverse bool) {
	vLen := simd.BroadcastFloat32s(0).Len()
	x1 := x[:halfDim]
	x2 := x[halfDim : 2*halfDim]
	o1 := out[:halfDim]
	o2 := out[halfDim : 2*halfDim]

	i := 0
	if !inverse {
		for ; i+vLen <= halfDim; i += vLen {
			vx1 := simd.LoadFloat32s(x1[i:])
			vx2 := simd.LoadFloat32s(x2[i:])
			vc := simd.LoadFloat32s(cos[i:])
			vs := simd.LoadFloat32s(sin[i:])
			r1 := vx1.Mul(vc).Sub(vx2.Mul(vs))
			r2 := vx1.MulAdd(vs, vx2.Mul(vc))
			r1.Store(o1[i:])
			r2.Store(o2[i:])
		}
		for ; i < halfDim; i++ {
			a, b := x1[i], x2[i]
			c, s := cos[i], sin[i]
			o1[i] = a*c - b*s
			o2[i] = a*s + b*c
		}
		return
	}

	for ; i+vLen <= halfDim; i += vLen {
		vx1 := simd.LoadFloat32s(x1[i:])
		vx2 := simd.LoadFloat32s(x2[i:])
		vc := simd.LoadFloat32s(cos[i:])
		vs := simd.LoadFloat32s(sin[i:])
		r1 := vx1.MulAdd(vc, vx2.Mul(vs))
		r2 := vx2.Mul(vc).Sub(vx1.Mul(vs))
		r1.Store(o1[i:])
		r2.Store(o2[i:])
	}
	for ; i < halfDim; i++ {
		a, b := x1[i], x2[i]
		c, s := cos[i], sin[i]
		o1[i] = a*c + b*s
		o2[i] = b*c - a*s
	}
}
