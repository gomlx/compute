// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func conv1x1DirectFloat32AVX512Asm(
	packedW, rhs, out unsafe.Pointer,
	mRows, nCols, kLen, rhsStride, outStride, accumulate int,
	postOp unsafe.Pointer,
)

func registerConv1x1DirectAVX512() {
	conv.SetConv1x1DirectKernel(gobackend.PriorityAVX512, conv.Conv1x1DirectKernel{
		MR:                   8,
		NR:                   32,
		KC:                   64,
		SupportsInlinePostOp: true,
		Panel: func(packedW, rhs, out unsafe.Pointer, mRows, nCols, kLen, rhsStride, outStride int, accumulate bool, hasPostOp bool, postOp conv.Conv1x1DirectPostOp) {
			if mRows <= 0 || nCols <= 0 || kLen <= 0 {
				return
			}
			acc := 0
			if accumulate {
				acc = 1
			}
			var postPtr unsafe.Pointer
			if hasPostOp {
				postPtr = unsafe.Pointer(&postOp)
			}
			conv1x1DirectFloat32AVX512Asm(packedW, rhs, out, mRows, nCols, kLen, rhsStride, outStride, acc, postPtr)
		},
	})
}
