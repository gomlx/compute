// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"testing"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend/simdarch"
)

func BenchmarkNCHW16cSMEKernel(b *testing.B) {
	if !simdarch.IsSMEAllowed {
		b.Skip("SME not allowed")
	}
	for _, tc := range []struct {
		name     string
		k        int
		ocBlocks int
	}{
		{"K192_OC384", 192, 24},
		{"K432_OC48", 432, 3},
		{"K864_OC96", 864, 6},
	} {
		b.Run(tc.name, func(b *testing.B) {
			packedIn := make([]float32, tc.k*32)
			w := make([]float32, tc.ocBlocks*tc.k*16)
			out := make([]float32, tc.ocBlocks*32*16)
			bias := make([]float32, tc.ocBlocks*16)
			args := smeAllOCArgs{
				PackedIn:    unsafe.Pointer(&packedIn[0]),
				WBase:       unsafe.Pointer(&w[0]),
				OutBase:     unsafe.Pointer(&out[0]),
				BiasBase:    unsafe.Pointer(&bias[0]),
				OCBlocks:    int64(tc.ocBlocks),
				KTotal:      int64(tc.k),
				WOCStride:   int64(tc.k * 16 * 4),
				OutOCStride: int64(32 * 16 * 4),
				NPixels:     32,
				Flags:       2, // ReLU
			}
			flops := float64(2 * 32 * tc.ocBlocks * 16 * tc.k)
			for range 5 {
				convNCHW16cSMEAllOCAsm(&args)
			}
			b.ResetTimer()
			for b.Loop() {
				convNCHW16cSMEAllOCAsm(&args)
			}
			sec := b.Elapsed().Seconds()
			b.ReportMetric(flops*float64(b.N)/(sec*1e9), "GFlops/s")
		})
	}
}
