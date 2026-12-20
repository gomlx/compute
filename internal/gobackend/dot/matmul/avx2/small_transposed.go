// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"unsafe"
	//alt:bf16 "github.com/gomlx/compute/dtypes/bfloat16"
	//alt:f16 "github.com/gomlx/compute/dtypes/float16"
)

// avx2SmallFloat32TransposedAsm uses handwritten AVX2 assembly Tile4x2 and Tile4x1 microkernels.
func avx2SmallFloat32TransposedAsm( //alt:f32
	//alt:bf16 func avx2SmallBFloat16TransposedAsm(
	//alt:f16 func avx2SmallFloat16TransposedAsm(
	//alt:f64 func avx2SmallFloat64TransposedAsm(
	lhs, rhs []float32, //alt:f32
	//alt:bf16 lhs, rhs []bfloat16.BFloat16,
	//alt:f16 lhs, rhs []float16.Float16,
	//alt:f64 lhs, rhs []float64,
	batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize int,
	output []float32) { //alt:f32|bf16|f16
	//alt:f64 output []float64) {

	avx2SmallFloat32TransposedColsAsm(lhs, rhs, batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize, 0, rhsCrossSize, output) //alt:f32
	//alt:bf16 avx2SmallBFloat16TransposedColsAsm(lhs, rhs, batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize, 0, rhsCrossSize, output)
	//alt:f16 avx2SmallFloat16TransposedColsAsm(lhs, rhs, batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize, 0, rhsCrossSize, output)
	//alt:f64 avx2SmallFloat64TransposedColsAsm(lhs, rhs, batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize, 0, rhsCrossSize, output)
}

// avx2SmallFloat32TransposedColsAsm computes output[:, :, colStart:colEnd] for Transposed small matmul.
// Safe to invoke concurrently for disjoint [colStart, colEnd) column ranges.
func avx2SmallFloat32TransposedColsAsm( //alt:f32
	//alt:bf16 func avx2SmallBFloat16TransposedColsAsm(
	//alt:f16 func avx2SmallFloat16TransposedColsAsm(
	//alt:f64 func avx2SmallFloat64TransposedColsAsm(
	lhs, rhs []float32, //alt:f32
	//alt:bf16 lhs, rhs []bfloat16.BFloat16,
	//alt:f16 lhs, rhs []float16.Float16,
	//alt:f64 lhs, rhs []float64,
	batchStart, batchCount, lhsCrossSize, rhsCrossSize, contractingSize, colStart, colEnd int,
	output []float32) { //alt:f32|bf16|f16
	//alt:f64 output []float64) {

	if batchCount == 0 || lhsCrossSize == 0 || colStart >= colEnd || contractingSize == 0 {
		return
	}

	lhsStride := lhsCrossSize * contractingSize
	rhsStride := contractingSize * rhsCrossSize
	outputStride := lhsCrossSize * rhsCrossSize

	lhsPtr := unsafe.Pointer(unsafe.SliceData(lhs))
	rhsPtr := unsafe.Pointer(unsafe.SliceData(rhs))
	outputPtr := unsafe.Pointer(unsafe.SliceData(output))

	const elemSize = 4 //alt:f32
	//alt:bf16 const elemSize = 2
	//alt:f16 const elemSize = 2
	//alt:f64 const elemSize = 8

	const outputElemSize = 4 //alt:f32|bf16|f16
	//alt:f64 const outputElemSize = 8

	lhsByteStride := uintptr(lhsStride) * elemSize
	rhsByteStride := uintptr(rhsStride) * elemSize
	outputByteStride := uintptr(outputStride) * outputElemSize

	outStrideBytes := rhsCrossSize * outputElemSize

	var tmpOut [8]float32 //alt:f32|bf16|f16
	//alt:f64 var tmpOut [8]float64
	tmpPtr := unsafe.Pointer(&tmpOut[0])

	for b := range batchCount {
		bIdx := uintptr(batchStart + b)
		lhsBase := unsafe.Add(lhsPtr, bIdx*lhsByteStride)
		rhsBase := unsafe.Add(rhsPtr, bIdx*rhsByteStride)
		outputBase := unsafe.Add(outputPtr, bIdx*outputByteStride)

		row := 0
		for ; row+3 < lhsCrossSize; row += 4 {
			lRow0 := unsafe.Add(lhsBase, uintptr((row+0)*contractingSize)*elemSize)
			lRow1 := unsafe.Add(lhsBase, uintptr((row+1)*contractingSize)*elemSize)
			lRow2 := unsafe.Add(lhsBase, uintptr((row+2)*contractingSize)*elemSize)
			lRow3 := unsafe.Add(lhsBase, uintptr((row+3)*contractingSize)*elemSize)

			col := colStart
			for ; col+1 < colEnd; col += 2 {
				rCol0 := unsafe.Add(rhsBase, uintptr((col+0)*contractingSize)*elemSize)
				rCol1 := unsafe.Add(rhsBase, uintptr((col+1)*contractingSize)*elemSize)
				outPtr := unsafe.Add(outputBase, uintptr(row*rhsCrossSize+col)*outputElemSize)

				avx2SmallTransposedTile4x2Float32Asm( //alt:f32
					//alt:bf16 avx2SmallTransposedTile4x2BFloat16Asm(
					//alt:f16 avx2SmallTransposedTile4x2Float16Asm(
					//alt:f64 avx2SmallTransposedTile4x2Float64Asm(
					lRow0, lRow1, lRow2, lRow3,
					rCol0, rCol1,
					contractingSize,
					outPtr,
					outStrideBytes)
			}

			if col < colEnd {
				rCol0 := unsafe.Add(rhsBase, uintptr(col*contractingSize)*elemSize)
				outPtr := unsafe.Add(outputBase, uintptr(row*rhsCrossSize+col)*outputElemSize)

				avx2SmallTransposedTile4x1Float32Asm( //alt:f32
					//alt:bf16 avx2SmallTransposedTile4x1BFloat16Asm(
					//alt:f16 avx2SmallTransposedTile4x1Float16Asm(
					//alt:f64 avx2SmallTransposedTile4x1Float64Asm(
					lRow0, lRow1, lRow2, lRow3,
					rCol0,
					contractingSize,
					outPtr,
					outStrideBytes)
			}
		}

		// Remainder rows (1..3 rows): use padded 4-row ASM tile writing into stack tmpOut.
		if remRows := lhsCrossSize - row; remRows > 0 {
			r0Idx := row
			r1Idx := min(row+1, lhsCrossSize-1)
			r2Idx := min(row+2, lhsCrossSize-1)
			r3Idx := min(row+3, lhsCrossSize-1)

			lRow0 := unsafe.Add(lhsBase, uintptr(r0Idx*contractingSize)*elemSize)
			lRow1 := unsafe.Add(lhsBase, uintptr(r1Idx*contractingSize)*elemSize)
			lRow2 := unsafe.Add(lhsBase, uintptr(r2Idx*contractingSize)*elemSize)
			lRow3 := unsafe.Add(lhsBase, uintptr(r3Idx*contractingSize)*elemSize)

			col := colStart
			for ; col+1 < colEnd; col += 2 {
				rCol0 := unsafe.Add(rhsBase, uintptr((col+0)*contractingSize)*elemSize)
				rCol1 := unsafe.Add(rhsBase, uintptr((col+1)*contractingSize)*elemSize)

				avx2SmallTransposedTile4x2Float32Asm( //alt:f32
					//alt:bf16 avx2SmallTransposedTile4x2BFloat16Asm(
					//alt:f16 avx2SmallTransposedTile4x2Float16Asm(
					//alt:f64 avx2SmallTransposedTile4x2Float64Asm(
					lRow0, lRow1, lRow2, lRow3,
					rCol0, rCol1,
					contractingSize,
					tmpPtr,
					2*outputElemSize)

				for r := range remRows {
					outRowPtr := (*[2]float32)(unsafe.Add(outputBase, uintptr((row+r)*rhsCrossSize+col)*outputElemSize)) //alt:f32|bf16|f16
					//alt:f64 outRowPtr := (*[2]float64)(unsafe.Add(outputBase, uintptr((row+r)*rhsCrossSize+col)*outputElemSize))
					outRowPtr[0] = tmpOut[r*2+0]
					outRowPtr[1] = tmpOut[r*2+1]
				}
			}

			if col < colEnd {
				rCol0 := unsafe.Add(rhsBase, uintptr(col*contractingSize)*elemSize)

				avx2SmallTransposedTile4x1Float32Asm( //alt:f32
					//alt:bf16 avx2SmallTransposedTile4x1BFloat16Asm(
					//alt:f16 avx2SmallTransposedTile4x1Float16Asm(
					//alt:f64 avx2SmallTransposedTile4x1Float64Asm(
					lRow0, lRow1, lRow2, lRow3,
					rCol0,
					contractingSize,
					tmpPtr,
					outputElemSize)

				for r := range remRows {
					*(*float32)(unsafe.Add(outputBase, uintptr((row+r)*rhsCrossSize+col)*outputElemSize)) = tmpOut[r] //alt:f32|bf16|f16
					//alt:f64 *(*float64)(unsafe.Add(outputBase, uintptr((row+r)*rhsCrossSize+col)*outputElemSize)) = tmpOut[r]
				}
			}
		}
	}
}
