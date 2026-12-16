// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package simdmath

import "simd/archsimd"

// Temporary safe replacements for archsimd.Load*Part on amd64.
//
// In Go 1.27.1–1.27.4, simd/archsimd.Load*Part on amd64 lowers to an unmasked
// full-vector load (VMOVDQU / VMOVDQU64) followed by a register-to-register mask
// instead of a hardware fault-suppressing masked load (VPMASKMOV* / VMOVDQU* K).
// When a tail slice is within 64 bytes of an unmapped page boundary, the over-read
// crosses into the unmapped page and triggers SIGSEGV / access violation.
//
// Staging the tail (< N elements) through a stack buffer avoids reading past len(s).
// The slow path is kept out-of-line (//go:noinline) so callers that only invoke
// Load*Part on cold/tail branches do not suffer stack-frame bloat or vector register
// spills in their hot loops.
//
// TODO: Once a Go release includes the upstream fix for https://github.com/golang/go/issues/81692,
// replace `simdmath.LoadFloat32x*Part` back with `archsimd.LoadFloat32x*Part` across the codebase
// and remove this file.

//go:noinline
func loadFloat32x16PartSlow(s []float32) (archsimd.Float32x16, int) {
	var buf [16]float32
	n := copy(buf[:], s)
	return archsimd.LoadFloat32x16Array(&buf), n
}

// LoadFloat32x16Part safely loads up to 16 float32 elements from s, zero-filling remaining lanes.
//
// Deprecated: temporary work around until release of fix in https://github.com/golang/go/issues/81692
func LoadFloat32x16Part(s []float32) (archsimd.Float32x16, int) {
	if len(s) >= 16 {
		return archsimd.LoadFloat32x16(s), 16
	}
	return loadFloat32x16PartSlow(s)
}

//go:noinline
func loadFloat32x8PartSlow(s []float32) (archsimd.Float32x8, int) {
	var buf [8]float32
	n := copy(buf[:], s)
	return archsimd.LoadFloat32x8Array(&buf), n
}

// LoadFloat32x8Part safely loads up to 8 float32 elements from s, zero-filling remaining lanes.
//
// Deprecated: temporary work around until release of fix in https://github.com/golang/go/issues/81692
func LoadFloat32x8Part(s []float32) (archsimd.Float32x8, int) {
	if len(s) >= 8 {
		return archsimd.LoadFloat32x8(s), 8
	}
	return loadFloat32x8PartSlow(s)
}
