// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"math"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
)

func TestBinaryFloat16AVX2(t *testing.T) {
	if !gobackend.IsAVX2Allowed {
		t.Skip("AVX2 is not supported or allowed on this host")
	}

	opsList := []compute.OpType{compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv}
	evalOp := func(op compute.OpType, a, b float32) float16.Float16 {
		switch op {
		case compute.OpTypeAdd:
			return float16.FromFloat32(a + b)
		case compute.OpTypeSub:
			return float16.FromFloat32(a - b)
		case compute.OpTypeMul:
			return float16.FromFloat32(a * b)
		case compute.OpTypeDiv:
			return float16.FromFloat32(a / b)
		default:
			panic("unexpected op")
		}
	}

	t.Run("Trailing", func(t *testing.T) {
		for _, op := range opsList {
			for _, isLHS := range []bool{false, true} {
				for _, tc := range []struct{ A, B int }{{1, 1}, {3, 5}, {5, 16}, {4, 31}, {2, 67}, {416, 16}} {
					vec := make([]float16.Float16, tc.A*tc.B)
					scalar := make([]float16.Float16, tc.A)
					got := make([]float16.Float16, tc.A*tc.B)
					for i := range vec {
						vec[i] = float16.FromFloat32(float32((i%19)-9)*0.25 + 1.5)
					}
					for i := range scalar {
						v := float32((i%11)-5)*0.5 + 2.25
						if v == 0 {
							v = 1.25
						}
						scalar[i] = float16.FromFloat32(v)
					}
					var lhsPtr, rhsPtr unsafe.Pointer
					if isLHS {
						lhsPtr = unsafe.Pointer(&scalar[0])
						rhsPtr = unsafe.Pointer(&vec[0])
					} else {
						lhsPtr = unsafe.Pointer(&vec[0])
						rhsPtr = unsafe.Pointer(&scalar[0])
					}
					if !DispatchBinaryTrailingAVX2(op, isLHS, lhsPtr, rhsPtr, unsafe.Pointer(&got[0]), tc.A, tc.B, dtypes.Float16) {
						t.Fatalf("DispatchBinaryTrailingAVX2 returned false for op=%s", op)
					}
					for a := range tc.A {
						for b := range tc.B {
							idx := a*tc.B + b
							v := vec[idx].Float32()
							s := scalar[a].Float32()
							var want float16.Float16
							if isLHS {
								want = evalOp(op, s, v)
							} else {
								want = evalOp(op, v, s)
							}
							if got[idx] != want && math.Abs(float64(got[idx].Float32()-want.Float32())) > 1e-3 {
								t.Fatalf("Trailing op=%s isLHS=%v A=%d B=%d (%d,%d): got=%v want=%v",
									op, isLHS, tc.A, tc.B, a, b, got[idx].Float32(), want.Float32())
							}
						}
					}
				}
			}
		}
	})

	t.Run("Mid", func(t *testing.T) {
		for _, op := range opsList {
			for _, isLHS := range []bool{false, true} {
				for _, tc := range []struct{ A, B, C int }{{1, 1, 1}, {1, 1, 71}, {1, 5, 16}, {3, 4, 33}, {2, 3, 131}} {
					vec := make([]float16.Float16, tc.A*tc.B*tc.C)
					bcast := make([]float16.Float16, tc.A*tc.C)
					got := make([]float16.Float16, tc.A*tc.B*tc.C)
					for i := range vec {
						vec[i] = float16.FromFloat32(float32((i%23)-11)*0.25 + 1.75)
					}
					for i := range bcast {
						v := float32((i%13)-6)*0.5 + 2.5
						if v == 0 {
							v = 1.5
						}
						bcast[i] = float16.FromFloat32(v)
					}
					var lhsPtr, rhsPtr unsafe.Pointer
					if isLHS {
						lhsPtr = unsafe.Pointer(&bcast[0])
						rhsPtr = unsafe.Pointer(&vec[0])
					} else {
						lhsPtr = unsafe.Pointer(&vec[0])
						rhsPtr = unsafe.Pointer(&bcast[0])
					}
					if !DispatchBinaryMidAVX2(op, isLHS, lhsPtr, rhsPtr, unsafe.Pointer(&got[0]), tc.A, tc.B, tc.C, dtypes.Float16) {
						t.Fatalf("DispatchBinaryMidAVX2 returned false for op=%s", op)
					}
					for a := range tc.A {
						for b := range tc.B {
							for c := range tc.C {
								vIdx := (a*tc.B+b)*tc.C + c
								bIdx := a*tc.C + c
								v := vec[vIdx].Float32()
								bv := bcast[bIdx].Float32()
								var want float16.Float16
								if isLHS {
									want = evalOp(op, bv, v)
								} else {
									want = evalOp(op, v, bv)
								}
								if got[vIdx] != want && math.Abs(float64(got[vIdx].Float32()-want.Float32())) > 1e-3 {
									t.Fatalf("Mid op=%s isLHS=%v A=%d B=%d C=%d (%d,%d,%d): got=%v want=%v",
										op, isLHS, tc.A, tc.B, tc.C, a, b, c, got[vIdx].Float32(), want.Float32())
								}
							}
						}
					}
				}
			}
		}
	})
}
