// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"runtime"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX2Allowed {
		gobackend.SetQuantLUT4ArchOps(gobackend.PriorityArch, &gobackend.QuantLUT4ArchOps{
			DequantRows: dequantLUT4RowsAVX2,
			SmallGEMM:   smallGEMMLUT4AVX2,
		})
	}
}

//go:noescape
func quantLUT4DequantRowsAVX2Asm(
	wPtr, sPtr, lutPtr, dstPtr unsafe.Pointer,
	numRows, numColBlks, subBlocksPerScale, scaleKind int,
)

//go:noescape
func quantLUT4MatVec2RowsAVX2Asm(
	xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
	bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, numRows int,
)

//go:noescape
func quantLUT4SmallGEMM1RowAVX2Asm(
	xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
	xStrideBytes, outStrideBytes uintptr,
	bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, M, numRows int,
)

func dequantLUT4RowsAVX2(
	wBytes []uint8,
	sPtr unsafe.Pointer,
	lut *[16]float32,
	dst []float32,
	numRows, K, numColBlks, subBlocksPerScale int,
	scaleKind gobackend.QuantLUT4ScaleKind,
) {
	if numRows <= 0 || K <= 0 || numColBlks <= 0 || subBlocksPerScale <= 0 {
		return
	}
	quantLUT4DequantRowsAVX2Asm(
		unsafe.Pointer(unsafe.SliceData(wBytes)),
		sPtr,
		unsafe.Pointer(lut),
		unsafe.Pointer(unsafe.SliceData(dst)),
		numRows, numColBlks, subBlocksPerScale, int(scaleKind),
	)
	runtime.KeepAlive(wBytes)
	runtime.KeepAlive(lut)
	runtime.KeepAlive(dst)
}

func smallGEMMLUT4AVX2(
	x []float32,
	wBytes []uint8,
	sPtr unsafe.Pointer,
	lut *[16]float32,
	out []float32,
	M, K, outStride, numRows, numColBlks, subBlocksPerScale int,
	scaleKind gobackend.QuantLUT4ScaleKind,
) {
	if M <= 0 || numRows <= 0 || K <= 0 || numColBlks <= 0 || subBlocksPerScale <= 0 {
		return
	}
	bytesPerRow := K >> 1
	if M == 1 {
		quantLUT4MatVec2RowsAVX2Asm(
			unsafe.Pointer(unsafe.SliceData(x)),
			unsafe.Pointer(unsafe.SliceData(wBytes)),
			sPtr,
			unsafe.Pointer(lut),
			unsafe.Pointer(unsafe.SliceData(out)),
			bytesPerRow, numColBlks, subBlocksPerScale, int(scaleKind), numRows,
		)
	} else {
		quantLUT4SmallGEMM1RowAVX2Asm(
			unsafe.Pointer(unsafe.SliceData(x)),
			unsafe.Pointer(unsafe.SliceData(wBytes)),
			sPtr,
			unsafe.Pointer(lut),
			unsafe.Pointer(unsafe.SliceData(out)),
			uintptr(K*4),
			uintptr(outStride*4),
			bytesPerRow, numColBlks, subBlocksPerScale, int(scaleKind), M, numRows,
		)
	}
	runtime.KeepAlive(x)
	runtime.KeepAlive(wBytes)
	runtime.KeepAlive(lut)
	runtime.KeepAlive(out)
}
