// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package fusedops

import (
	"fmt"
	"math"
	"simd/archsimd"
	"testing"

	"github.com/gomlx/compute/internal/gobackend"
)

func TestRoPEInterleavedAMD64Kernels(t *testing.T) {
	halfDims := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 64, 65}

	runKernel := func(t *testing.T, fn func(x, cos, sin, out []float32, halfDim int, inverse bool)) {
		for _, halfDim := range halfDims {
			for _, inverse := range []bool{false, true} {
				for _, inPlace := range []bool{false, true} {
					t.Run(fmt.Sprintf("half=%d/inv=%v/inPlace=%v", halfDim, inverse, inPlace), func(t *testing.T) {
						x := make([]float32, 2*halfDim)
						cos := make([]float32, halfDim)
						sin := make([]float32, halfDim)
						for i := range x {
							x[i] = float32(math.Sin(float64(i)*0.37 - 1.1))
						}
						for i := range halfDim {
							ang := float64(i+1) * 0.19
							cos[i] = float32(math.Cos(ang))
							sin[i] = float32(math.Sin(ang))
						}
						want := make([]float32, 2*halfDim)
						ropeInterleavedFloat32Scalar(x, cos, sin, want, halfDim, inverse)

						var got []float32
						if inPlace {
							got = make([]float32, 2*halfDim)
							copy(got, x)
							fn(got, cos, sin, got, halfDim, inverse)
						} else {
							got = make([]float32, 2*halfDim)
							fn(x, cos, sin, got, halfDim, inverse)
						}
						for i := range want {
							if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-5 {
								t.Fatalf("idx %d: got %g, want %g (diff %g)", i, got[i], want[i], diff)
							}
						}
					})
				}
			}
		}
	}

	t.Run("AVX512", func(t *testing.T) {
		if !gobackend.IsAVX512Allowed {
			t.Skip("AVX-512 is not supported or allowed on this host")
		}
		runKernel(t, ropeInterleavedFloat32AVX512)
	})
	t.Run("AVX2", func(t *testing.T) {
		if !gobackend.IsAVX2Allowed || !archsimd.X86.FMA() {
			t.Skip("AVX2+FMA is not supported or allowed on this host")
		}
		runKernel(t, ropeInterleavedFloat32AVX2)
	})
}
