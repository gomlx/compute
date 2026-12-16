// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux

package conv

import (
	"fmt"
	"syscall"
	"testing"
	"unsafe"
)

// allocPageEndFloat32 allocates a slice of n float32 values whose last byte sits
// flush against a PROT_NONE guard page, so any out-of-bounds over-read or
// over-write by even 1 byte triggers an immediate SIGSEGV.
func allocPageEndFloat32(t *testing.T, n int) ([]float32, func()) {
	t.Helper()
	pageSize := syscall.Getpagesize()
	byteLen := n * 4
	dataPages := (byteLen + pageSize - 1) / pageSize
	if dataPages == 0 {
		dataPages = 1
	}
	totalBytes := (dataPages + 1) * pageSize
	mem, err := syscall.Mmap(-1, 0, totalBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		t.Fatalf("mmap(%d) failed: %v", totalBytes, err)
	}
	guardPage := mem[dataPages*pageSize:]
	if err := syscall.Mprotect(guardPage, syscall.PROT_NONE); err != nil {
		_ = syscall.Munmap(mem)
		t.Fatalf("mprotect(PROT_NONE) failed: %v", err)
	}
	startByte := dataPages*pageSize - byteLen
	s := unsafe.Slice((*float32)(unsafe.Pointer(&mem[startByte])), n)
	return s, func() {
		_ = syscall.Munmap(mem)
	}
}

// TestNCHWDepthwiseAndWinogradPageBoundary verifies that partial SIMD tail loads
// and stores in NCHW depthwise 3x3, general depthwise, and Winograd kernels never
// over-read or over-write past the end of input/residual/output slices aligned to
// an unmapped guard page (regression test for Go's Load*Part issue #81692).
func TestNCHWDepthwiseAndWinogradPageBoundary(t *testing.T) {
	t.Run("Depthwise3x3", func(t *testing.T) {
		if conv2DDepthwiseNCHW3x3PlaneFn == nil {
			t.Skip("no specialized NCHW 3x3 depthwise plane kernel on this platform")
		}
		cases := []struct {
			inH, inW, outH, outW, strideH, strideW, padTop, padLeft int
		}{
			// Exact MobileNet shape that triggered Windows CI SIGSEGV:
			// 112x112 stride 2 pad 1 -> outW=56, xIntEnd=55, tail rem=6, ix=97.
			{112, 112, 56, 56, 2, 2, 1, 1},
			// Stride 2 with tail > 8 (rem=11 -> need=22 > 16):
			{58, 58, 29, 29, 2, 2, 1, 1},
			// Stride 1 with tail < 16:
			{28, 28, 28, 28, 1, 1, 1, 1},
			{14, 14, 14, 14, 1, 1, 1, 1},
			{7, 7, 7, 7, 1, 1, 1, 1},
		}
		ker := []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9}
		for _, tc := range cases {
			name := fmt.Sprintf("%dx%d_s%d", tc.inH, tc.inW, tc.strideW)
			t.Run(name, func(t *testing.T) {
				inPlane, freeIn := allocPageEndFloat32(t, tc.inH*tc.inW)
				defer freeIn()
				resPlane, freeRes := allocPageEndFloat32(t, tc.outH*tc.outW)
				defer freeRes()
				outPlane, freeOut := allocPageEndFloat32(t, tc.outH*tc.outW)
				defer freeOut()
				for i := range inPlane {
					inPlane[i] = float32(i%17) * 0.1
				}
				for i := range resPlane {
					resPlane[i] = float32(i%13) * 0.05
				}
				post := dwPlanePostOp{
					hasBias:  true,
					bias:     0.25,
					resPlane: resPlane,
					actKind:  Conv1x1DirectActRelu,
				}
				conv2DDepthwiseNCHW3x3PlaneFn(
					inPlane, ker, outPlane,
					tc.inH, tc.inW, tc.outH, tc.outW,
					tc.strideH, tc.strideW, tc.padTop, tc.padLeft,
					post,
				)
			})
		}
	})

	t.Run("DepthwiseGeneral", func(t *testing.T) {
		if conv2DDepthwiseNCHWPlaneFn == nil {
			t.Skip("no specialized NCHW depthwise plane kernel on this platform")
		}
		cases := []struct {
			inH, inW, outH, outW, kH, kW, strideH, strideW, padTop, padLeft int
		}{
			{7, 7, 7, 7, 5, 5, 1, 1, 2, 2},
			{14, 14, 14, 14, 5, 5, 1, 1, 2, 2},
			{28, 28, 28, 28, 5, 5, 1, 1, 2, 2},
			{14, 14, 7, 7, 5, 5, 2, 2, 2, 2},
			{28, 28, 14, 14, 5, 5, 2, 2, 2, 2},
			{56, 56, 28, 28, 5, 5, 2, 2, 2, 2},
		}
		for _, tc := range cases {
			name := fmt.Sprintf("%dx%d_k%d_s%d", tc.inH, tc.inW, tc.kH, tc.strideW)
			t.Run(name, func(t *testing.T) {
				inPlane, freeIn := allocPageEndFloat32(t, tc.inH*tc.inW)
				defer freeIn()
				resPlane, freeRes := allocPageEndFloat32(t, tc.outH*tc.outW)
				defer freeRes()
				outPlane, freeOut := allocPageEndFloat32(t, tc.outH*tc.outW)
				defer freeOut()
				ker := make([]float32, tc.kH*tc.kW)
				for i := range ker {
					ker[i] = float32(i%7-3) * 0.1
				}
				for i := range inPlane {
					inPlane[i] = float32(i%11) * 0.1
				}
				for i := range resPlane {
					resPlane[i] = float32(i%9) * 0.05
				}
				_, scratchElems := dwNCHWPlaneScratchSize(tc.inH, tc.inW, tc.outW, tc.kW, tc.strideW, tc.padLeft)
				scratch := make([]float32, scratchElems)
				post := dwPlanePostOp{
					hasBias:  true,
					bias:     0.1,
					resPlane: resPlane,
					actKind:  Conv1x1DirectActRelu,
				}
				conv2DDepthwiseNCHWPlaneFn(
					inPlane, ker, outPlane, scratch,
					tc.inH, tc.inW, tc.outH, tc.outW,
					tc.kH, tc.kW, tc.strideH, tc.strideW, tc.padTop, tc.padLeft,
					post,
				)
			})
		}
	})

	t.Run("WinogradInputAndOutput", func(t *testing.T) {
		if winogradInputRowFn == nil || winogradOutputRowFn == nil {
			t.Skip("no specialized Winograd SIMD row kernels on this platform")
		}
		// inW=14 -> tilesW=7, txStart=1, txEnd=6 (rem=5 in [4..7] triggers AVX-512 masked tail).
		// inW=28 -> tilesW=14, txStart=1, txEnd=13 (8 AVX2 + rem=4 AVX-512 masked tail).
		for _, dim := range []int{14, 28, 30} {
			t.Run(fmt.Sprintf("%dx%d", dim, dim), func(t *testing.T) {
				inH, inW := dim, dim
				outH, outW := dim, dim
				tilesW := (outW + 1) / 2
				vMatStride := tilesW
				inPlane, freeIn := allocPageEndFloat32(t, inH*inW)
				defer freeIn()
				resPlane, freeRes := allocPageEndFloat32(t, outH*outW)
				defer freeRes()
				outPlane, freeOut := allocPageEndFloat32(t, outH*outW)
				defer freeOut()
				vFlat := make([]float32, 16*vMatStride)
				mFlat := make([]float32, 16*vMatStride)
				for i := range inPlane {
					inPlane[i] = float32(i%19) * 0.1
				}
				for i := range resPlane {
					resPlane[i] = float32(i%13) * 0.05
				}
				// Last interior row: inY0 + 3 == inH - 1 -> r3 sits at the very end of inPlane!
				inY0 := inH - 4
				winogradInputRowFn(inPlane, inW, inY0, 1, vFlat, 0, vMatStride, 1, tilesW-1)

				// Last output row pair: outRow1 sits at the very end of outPlane/resPlane!
				outY := outH - 2
				post := dwPlanePostOp{
					hasBias:  true,
					bias:     0.2,
					resPlane: resPlane,
					actKind:  Conv1x1DirectActRelu,
				}
				winogradOutputRowFn(
					mFlat, 0, vMatStride,
					outPlane[outY*outW:(outY+1)*outW], outPlane[(outY+1)*outW:(outY+2)*outW],
					resPlane[outY*outW:(outY+1)*outW], resPlane[(outY+1)*outW:(outY+2)*outW],
					0, tilesW,
					post,
				)
			})
		}
	})
}
