// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package simdmath_test

import (
	"simd/archsimd"
	"testing"

	"github.com/gomlx/compute/support/simdmath"
)

//go:noinline
func loadTailF32x16(s, dst []float32) int {
	vZero := archsimd.BroadcastFloat32x16(0)
	v, n := simdmath.LoadFloat32x16Part(s)
	v.Add(vZero).StorePart(dst)
	return n
}

//go:noinline
func loadTailF32x8(s, dst []float32) int {
	vZero := archsimd.BroadcastFloat32x8(0)
	v, n := simdmath.LoadFloat32x8Part(s)
	v.Add(vZero).StorePart(dst)
	return n
}

func TestLoadFloat32xPartPageBoundary(t *testing.T) {
	t.Run("Float32x16", func(t *testing.T) {
		if !archsimd.X86.AVX512() {
			t.Skip("AVX-512 is not supported on this host")
		}
		const n = 768
		var out [6]float32
		keep := make([][]float32, 0, 20000)
		for range 20000 {
			s := make([]float32, n)
			for i := range 6 {
				s[n-6+i] = float32(i + 1)
			}
			keep = append(keep, s)
			if loaded := loadTailF32x16(s[n-6:], out[:]); loaded != 6 {
				t.Fatalf("expected 6 loaded elements, got %d", loaded)
			}
		}
		for i := range 6 {
			if out[i] != float32(i+1) {
				t.Fatalf("unexpected tail values: %v (retained %d)", out, len(keep))
			}
		}
	})

	t.Run("Float32x8", func(t *testing.T) {
		if !archsimd.X86.AVX2() {
			t.Skip("AVX2 is not supported on this host")
		}
		const n = 768
		var out [5]float32
		keep := make([][]float32, 0, 20000)
		for range 20000 {
			s := make([]float32, n)
			for i := range 5 {
				s[n-5+i] = float32(i + 1)
			}
			keep = append(keep, s)
			if loaded := loadTailF32x8(s[n-5:], out[:]); loaded != 5 {
				t.Fatalf("expected 5 loaded elements, got %d", loaded)
			}
		}
		for i := range 5 {
			if out[i] != float32(i+1) {
				t.Fatalf("unexpected tail values: %v (retained %d)", out, len(keep))
			}
		}
	})
}
