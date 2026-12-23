// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package fusedops

import "simd"

func init() {
	mulFloat32SlicesFn = mulFloat32SlicesSIMD
}

func mulFloat32SlicesSIMD(dst, a, b []float32) {
	n := len(dst)
	vLen := simd.BroadcastFloat32s(0).Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = a[i] * b[i]
	}
}
