// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"math"
	"testing"

	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
)

func TestHalfSliceConvertersAVX512(t *testing.T) {
	if !gobackend.IsAVX512Allowed {
		t.Skip("AVX-512 is not supported or allowed on this machine")
	}

	vals := []float32{
		0, float32(math.Copysign(0, -1)), 1.0, -1.0, 0.5, -0.5, 3.1415927, -2.7182817,
		1e-7, -1e-7, 6e-5, -6e-5, 65504.0, -65504.0, 70000.0, -70000.0,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		1.00048828125, 1.00146484375,
		math.Float32frombits(0x3F808000), math.Float32frombits(0x3F818000),
	}
	for len(vals) < 79 {
		vals = append(vals, float32(math.Sin(float64(len(vals)))*10.0))
	}

	f16 := make([]float16.Float16, len(vals))
	avx512Float32ToFloat16Slice(f16, vals)
	for i, v := range vals {
		want := float16.FromFloat32(v)
		if math.IsNaN(float64(v)) {
			if !math.IsNaN(float64(f16[i].Float32())) {
				t.Errorf("F32->F16[%d]: expected NaN, got 0x%04x", i, uint16(f16[i]))
			}
		} else if f16[i] != want {
			t.Errorf("F32->F16[%d] input=%v: got 0x%04x, want 0x%04x", i, v, uint16(f16[i]), uint16(want))
		}
	}

	f32FromF16 := make([]float32, len(f16))
	avx512Float16ToFloat32Slice(f32FromF16, f16)
	for i, h := range f16 {
		want := h.Float32()
		if math.IsNaN(float64(want)) {
			if !math.IsNaN(float64(f32FromF16[i])) {
				t.Errorf("F16->F32[%d]: expected NaN, got %v", i, f32FromF16[i])
			}
		} else if math.Float32bits(f32FromF16[i]) != math.Float32bits(want) {
			t.Errorf("F16->F32[%d] input=0x%04x: got 0x%08x, want 0x%08x", i, uint16(h), math.Float32bits(f32FromF16[i]), math.Float32bits(want))
		}
	}

	bf16 := make([]bfloat16.BFloat16, len(vals))
	avx512Float32ToBFloat16Slice(bf16, vals)
	for i, v := range vals {
		want := bfloat16.FromFloat32(v)
		if math.IsNaN(float64(v)) {
			if !math.IsNaN(float64(bf16[i].Float32())) {
				t.Errorf("F32->BF16[%d]: expected NaN, got 0x%04x", i, uint16(bf16[i]))
			}
		} else if bf16[i] != want {
			t.Errorf("F32->BF16[%d] input=%v: got 0x%04x, want 0x%04x", i, v, uint16(bf16[i]), uint16(want))
		}
	}

	f32FromBF16 := make([]float32, len(bf16))
	avx512BFloat16ToFloat32Slice(f32FromBF16, bf16)
	for i, h := range bf16 {
		want := h.Float32()
		if math.IsNaN(float64(want)) {
			if !math.IsNaN(float64(f32FromBF16[i])) {
				t.Errorf("BF16->F32[%d]: expected NaN, got %v", i, f32FromBF16[i])
			}
		} else if math.Float32bits(f32FromBF16[i]) != math.Float32bits(want) {
			t.Errorf("BF16->F32[%d] input=0x%04x: got 0x%08x, want 0x%08x", i, uint16(h), math.Float32bits(f32FromBF16[i]), math.Float32bits(want))
		}
	}
}

func TestFloat32ToBFloat16TileAVX512(t *testing.T) {
	if !gobackend.IsAVX512Allowed || !gobackend.IsAVX512BF16Allowed {
		t.Skip("AVX512_BF16 is not supported or allowed on this machine")
	}
	for _, tc := range []struct {
		rows, cols, srcStride, dstStride int
	}{
		{1, 16, 16, 32},
		{5, 32, 32, 48},
		{7, 64, 64, 128},
		{9, 65, 96, 128},
		{4, 113, 128, 256},
		{3, 7, 16, 32},
	} {
		src := make([]float32, tc.rows*tc.srcStride)
		dst := make([]bfloat16.BFloat16, tc.rows*tc.dstStride)
		for i := range src {
			src[i] = float32(math.Sin(float64(i)*0.17) * 100.0)
		}
		sentinel := bfloat16.FromFloat32(42.0)
		for i := range dst {
			dst[i] = sentinel
		}
		avx512Float32ToBFloat16Tile(dst, tc.dstStride, src, tc.srcStride, tc.rows, tc.cols)
		for r := range tc.rows {
			for c := range tc.dstStride {
				got := dst[r*tc.dstStride+c]
				if c < tc.cols {
					want := bfloat16.FromFloat32(src[r*tc.srcStride+c])
					if got != want {
						t.Fatalf("case %+v (%d,%d): got 0x%04x want 0x%04x", tc, r, c, uint16(got), uint16(want))
					}
				} else if got != sentinel {
					t.Fatalf("case %+v (%d,%d): overwrote padding sentinel", tc, r, c)
				}
			}
		}
	}
}
