// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func conv1x1DirectFloat32AVX2Asm(
	packedW, rhs, out unsafe.Pointer,
	mRows, nCols, kLen, rhsStride, outStride, accumulate int,
	postOp unsafe.Pointer,
)

func registerConv1x1DirectAVX2() {
	conv.SetConv1x1DirectKernel(gobackend.PriorityAVX2, conv.Conv1x1DirectKernel{
		MR:                   4,
		NR:                   16,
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
			vecCols := nCols &^ 7
			if vecCols > 0 {
				conv1x1DirectFloat32AVX2Asm(packedW, rhs, out, mRows, vecCols, kLen, rhsStride, outStride, acc, postPtr)
			}
			rem := nCols - vecCols
			if rem == 0 {
				return
			}
			// Scalar tail for the final 1..7 columns (zero out-of-bounds vector loads).
			wSlice := unsafe.Slice((*float32)(packedW), kLen*4)
			rhsTail := unsafe.Add(rhs, uintptr(vecCols)*4)
			outTail := unsafe.Add(out, uintptr(vecCols)*4)
			rhsByteStride := uintptr(rhsStride) * 4
			outByteStride := uintptr(outStride) * 4
			for r := range mRows {
				outRow := unsafe.Slice((*float32)(unsafe.Add(outTail, uintptr(r)*outByteStride)), rem)
				if !accumulate {
					clear(outRow)
				}
			}
			for k := range kLen {
				rhsRow := unsafe.Slice((*float32)(unsafe.Add(rhsTail, uintptr(k)*rhsByteStride)), rem)
				wBase := k * 4
				for r := range mRows {
					wVal := wSlice[wBase+r]
					outRow := unsafe.Slice((*float32)(unsafe.Add(outTail, uintptr(r)*outByteStride)), rem)
					for c := range rem {
						outRow[c] += wVal * rhsRow[c]
					}
				}
			}
			if hasPostOp {
				var resTail unsafe.Pointer
				if postOp.ResidualPtr != nil {
					resTail = unsafe.Add(postOp.ResidualPtr, uintptr(vecCols)*4)
				}
				var biasSlice []float32
				if postOp.BiasPtr != nil {
					if postOp.BiasIsScalar != 0 {
						biasSlice = unsafe.Slice((*float32)(postOp.BiasPtr), 1)
					} else {
						biasSlice = unsafe.Slice((*float32)(postOp.BiasPtr), mRows)
					}
				}
				for r := range mRows {
					outRow := unsafe.Slice((*float32)(unsafe.Add(outTail, uintptr(r)*outByteStride)), rem)
					var bVal float32
					hasBias := len(biasSlice) > 0
					if hasBias {
						if postOp.BiasIsScalar != 0 {
							bVal = biasSlice[0]
						} else {
							bVal = biasSlice[r]
						}
					}
					var resRow []float32
					if resTail != nil {
						resRow = unsafe.Slice((*float32)(unsafe.Add(resTail, uintptr(r)*outByteStride)), rem)
					}
					for c := range rem {
						v := outRow[c]
						if hasBias {
							v += bVal
						}
						if len(resRow) > 0 {
							v += resRow[c]
						}
						if postOp.ActKind == conv.Conv1x1DirectActRelu {
							if v < 0 {
								v = 0
							}
						} else if postOp.ActKind == conv.Conv1x1DirectActClamp {
							if v < postOp.ClampMin {
								v = postOp.ClampMin
							}
							if v > postOp.ClampMax {
								v = postOp.ClampMax
							}
						}
						outRow[c] = v
					}
				}
			}
		},
	})
}
