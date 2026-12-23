// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"unsafe"

	"github.com/gomlx/compute"
)

//go:noescape
func binaryTrailingAddFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryTrailingSubRHSFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryTrailingSubLHSFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryTrailingMulFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryTrailingDivRHSFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryTrailingDivLHSFloat16AVX2(vec, scalar, out unsafe.Pointer, A, B int)

//go:noescape
func binaryMidAddFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

//go:noescape
func binaryMidSubRHSFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

//go:noescape
func binaryMidSubLHSFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

//go:noescape
func binaryMidMulFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

//go:noescape
func binaryMidDivRHSFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

//go:noescape
func binaryMidDivLHSFloat16AVX2(vec, bcast, out unsafe.Pointer, A, B, C int)

func dispatchBinaryTrailingFloat16AVX2(op compute.OpType, isLHS bool, vec, scalar, out unsafe.Pointer, A, B int) bool {
	switch op {
	case compute.OpTypeAdd:
		binaryTrailingAddFloat16AVX2(vec, scalar, out, A, B)
		return true
	case compute.OpTypeSub:
		if !isLHS {
			binaryTrailingSubRHSFloat16AVX2(vec, scalar, out, A, B)
		} else {
			binaryTrailingSubLHSFloat16AVX2(vec, scalar, out, A, B)
		}
		return true
	case compute.OpTypeMul:
		binaryTrailingMulFloat16AVX2(vec, scalar, out, A, B)
		return true
	case compute.OpTypeDiv:
		if !isLHS {
			binaryTrailingDivRHSFloat16AVX2(vec, scalar, out, A, B)
		} else {
			binaryTrailingDivLHSFloat16AVX2(vec, scalar, out, A, B)
		}
		return true
	}
	return false
}

func dispatchBinaryMidFloat16AVX2(op compute.OpType, isLHS bool, vec, bcast, out unsafe.Pointer, A, B, C int) bool {
	switch op {
	case compute.OpTypeAdd:
		binaryMidAddFloat16AVX2(vec, bcast, out, A, B, C)
		return true
	case compute.OpTypeSub:
		if !isLHS {
			binaryMidSubRHSFloat16AVX2(vec, bcast, out, A, B, C)
		} else {
			binaryMidSubLHSFloat16AVX2(vec, bcast, out, A, B, C)
		}
		return true
	case compute.OpTypeMul:
		binaryMidMulFloat16AVX2(vec, bcast, out, A, B, C)
		return true
	case compute.OpTypeDiv:
		if !isLHS {
			binaryMidDivRHSFloat16AVX2(vec, bcast, out, A, B, C)
		} else {
			binaryMidDivLHSFloat16AVX2(vec, bcast, out, A, B, C)
		}
		return true
	}
	return false
}
