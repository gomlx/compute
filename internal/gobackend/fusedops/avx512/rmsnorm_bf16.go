// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"unsafe"

	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512BF16Allowed {
		gobackend.SetRMSNormBFloat16RowsArchDispatcher(gobackend.PriorityArch+1, DispatchRMSNormBFloat16RowsAVX512BF16)
	}
}

//go:noescape
func rmsNormBFloat16RowsAVX512BF16Asm(
	inPtr, outPtr, scalePtr unsafe.Pointer,
	numRows, normSize int,
	epsilon float64,
)

// DispatchRMSNormBFloat16RowsAVX512BF16 executes fused BFloat16->BFloat16 RMSNorm using
// AVX512_BF16 VDPBF16PS (sum-of-squares) and VCVTNE2PS2BF16 (output store) with zero
// intermediate Float32 scratch buffers. Handles normSize >= 32 && normSize % 32 == 0.
func DispatchRMSNormBFloat16RowsAVX512BF16(
	in, out []bfloat16.BFloat16,
	scale []float32,
	numRows, normSize int,
	epsilon float64,
) bool {
	if !gobackend.IsAVX512BF16Allowed || normSize < 32 || normSize%32 != 0 {
		return false
	}
	if numRows <= 0 {
		return true
	}
	var scalePtr unsafe.Pointer
	if len(scale) >= normSize {
		scalePtr = unsafe.Pointer(&scale[0])
	}
	rmsNormBFloat16RowsAVX512BF16Asm(
		unsafe.Pointer(&in[0]),
		unsafe.Pointer(&out[0]),
		scalePtr,
		numRows,
		normSize,
		epsilon,
	)
	return true
}
