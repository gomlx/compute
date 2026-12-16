// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

//go:noescape
func conv1x1DirectFloat32NEONAsm(
	packedW, rhs, out unsafe.Pointer,
	mRows, nCols, kLen, rhsStride, outStride, accumulate int,
)

func registerConv1x1DirectNEON() {
	conv.SetConv1x1DirectKernel(gobackend.PriorityNEON, conv.Conv1x1DirectKernel{
		MR: 8,
		NR: 8,
		KC: 64,
		Panel: func(packedW, rhs, out unsafe.Pointer, mRows, nCols, kLen, rhsStride, outStride int, accumulate bool, _ bool, _ conv.Conv1x1DirectPostOp) {
			if mRows <= 0 || nCols <= 0 || kLen <= 0 {
				return
			}
			acc := 0
			if accumulate {
				acc = 1
			}
			vecCols := nCols &^ 3
			if vecCols > 0 {
				conv1x1DirectFloat32NEONAsm(packedW, rhs, out, mRows, vecCols, kLen, rhsStride, outStride, acc)
			}
			rem := nCols - vecCols
			if rem == 0 {
				return
			}
			wSlice := unsafe.Slice((*float32)(packedW), kLen*8)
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
				wBase := k * 8
				for r := range mRows {
					wVal := wSlice[wBase+r]
					outRow := unsafe.Slice((*float32)(unsafe.Add(outTail, uintptr(r)*outByteStride)), rem)
					for c := range rem {
						outRow[c] += wVal * rhsRow[c]
					}
				}
			}
		},
	})
}
