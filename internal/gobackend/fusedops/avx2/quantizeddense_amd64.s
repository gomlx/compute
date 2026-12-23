// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"
#include "funcdata.h"

// Read-only scalar 32-bit constants broadcast via VPBROADCASTD:
//   +0:  0x00010001 (int16 pairs of 1 for VPMADDWD)
//   +4:  0x7F7F7F7F (7-bit mask for overflow-free 8-bit unsigned split)
//   +8:  0x0F0F0F0F (4-bit nibble mask for QuantizedPanelUint4F16 / Q4K)
//   +12: 0x3F3F3F3F (6-bit scale mask for QuantizedPanelQ4K)
//   +16: 0x30303030 (high 2-bit scale mask for QuantizedPanelQ4K)
DATA ·qdAVX2Consts+0(SB)/4, $0x00010001
DATA ·qdAVX2Consts+4(SB)/4, $0x7F7F7F7F
DATA ·qdAVX2Consts+8(SB)/4, $0x0F0F0F0F
DATA ·qdAVX2Consts+12(SB)/4, $0x3F3F3F3F
DATA ·qdAVX2Consts+16(SB)/4, $0x30303030
GLOBL ·qdAVX2Consts(SB), RODATA|NOPTR, $20

#define AVX2_3x16_QUAD_NARROW \
	VMOVDQU 0(SI), Y12; \
	VPBROADCASTD 0(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y6, Y6; \
	VPBROADCASTD 0(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y8, Y8; \
	VPBROADCASTD 0(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y10, Y10; \
	VMOVDQU 32(SI), Y12; \
	VPBROADCASTD 0(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y7, Y7; \
	VPBROADCASTD 0(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y9, Y9; \
	VPBROADCASTD 0(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y11, Y11

#define AVX2_3x16_QUAD_WIDE \
	VMOVDQU 0(SI), Y12; \
	VPSRLW $1, Y12, Y13; \
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14; \
	VPAND Y14, Y13, Y13; \
	VPSUBB Y13, Y12, Y12; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y6, Y6; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y6, Y6; \
	VPBROADCASTD 0(R8)(R9*1), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y8, Y8; \
	VPBROADCASTD 0(R8)(R9*1), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y8, Y8; \
	VPBROADCASTD 0(R8)(R9*2), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y10, Y10; \
	VPBROADCASTD 0(R8)(R9*2), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y10, Y10; \
	VMOVDQU 32(SI), Y12; \
	VPSRLW $1, Y12, Y13; \
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14; \
	VPAND Y14, Y13, Y13; \
	VPSUBB Y13, Y12, Y12; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y7, Y7; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y7, Y7; \
	VPBROADCASTD 0(R8)(R9*1), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y9, Y9; \
	VPBROADCASTD 0(R8)(R9*1), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y9, Y9; \
	VPBROADCASTD 0(R8)(R9*2), Y14; \
	VPMADDUBSW Y14, Y13, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y11, Y11; \
	VPBROADCASTD 0(R8)(R9*2), Y14; \
	VPMADDUBSW Y14, Y12, Y14; \
	VPMADDWD Y15, Y14, Y14; \
	VPADDD Y14, Y11, Y11

#define AVX2_1x16_QUAD_NARROW \
	PREFETCHNTA 512(SI); \
	VMOVDQU 0(SI), Y12; \
	VMOVDQU 32(SI), Y13; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y12, Y12; \
	VPMADDUBSW Y14, Y13, Y13; \
	VPMADDWD Y15, Y12, Y12; \
	VPMADDWD Y15, Y13, Y13; \
	VPADDD Y12, Y6, Y6; \
	VPADDD Y13, Y7, Y7

#define AVX2_1x16_QUAD_WIDE \
	PREFETCHNTA 512(SI); \
	VMOVDQU 0(SI), Y12; \
	VPSRLW $1, Y12, Y13; \
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14; \
	VPAND Y14, Y13, Y13; \
	VPSUBB Y13, Y12, Y12; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y13, Y13; \
	VPMADDUBSW Y14, Y12, Y12; \
	VPMADDWD Y15, Y13, Y13; \
	VPMADDWD Y15, Y12, Y12; \
	VPADDD Y13, Y6, Y6; \
	VPADDD Y12, Y6, Y6; \
	VMOVDQU 32(SI), Y12; \
	VPSRLW $1, Y12, Y13; \
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14; \
	VPAND Y14, Y13, Y13; \
	VPSUBB Y13, Y12, Y12; \
	VPBROADCASTD 0(R8), Y14; \
	VPMADDUBSW Y14, Y13, Y13; \
	VPMADDUBSW Y14, Y12, Y12; \
	VPMADDWD Y15, Y13, Y13; \
	VPMADDWD Y15, Y12, Y12; \
	VPADDD Y13, Y7, Y7; \
	VPADDD Y12, Y7, Y7

// Scale 3 rows x 16 cols assuming Y12 = dw[0..7], Y13 = dw[8..15], Y6..Y11 = int32 dots.
#define AVX2_3x16_APPLY_DW \
	VCVTDQ2PS Y6, Y6; \
	VCVTDQ2PS Y7, Y7; \
	VCVTDQ2PS Y8, Y8; \
	VCVTDQ2PS Y9, Y9; \
	VCVTDQ2PS Y10, Y10; \
	VCVTDQ2PS Y11, Y11; \
	VBROADCASTSS 0(R11), Y14; \
	VMULPS Y14, Y6, Y6; \
	VMULPS Y14, Y7, Y7; \
	VFMADD231PS Y12, Y6, Y0; \
	VFMADD231PS Y13, Y7, Y1; \
	VBROADCASTSS 0(R11)(R12*1), Y14; \
	VMULPS Y14, Y8, Y8; \
	VMULPS Y14, Y9, Y9; \
	VFMADD231PS Y12, Y8, Y2; \
	VFMADD231PS Y13, Y9, Y3; \
	VBROADCASTSS 0(R11)(R12*2), Y14; \
	VMULPS Y14, Y10, Y10; \
	VMULPS Y14, Y11, Y11; \
	VFMADD231PS Y12, Y10, Y4; \
	VFMADD231PS Y13, Y11, Y5

// Apply dxSum * mw for 3 rows x 16 cols assuming Y12 = mw[0..7], Y13 = mw[8..15].
#define AVX2_3x16_APPLY_MW \
	VBROADCASTSS 4(R11), Y14; \
	VFMADD231PS Y12, Y14, Y0; \
	VFMADD231PS Y13, Y14, Y1; \
	VBROADCASTSS 4(R11)(R12*1), Y14; \
	VFMADD231PS Y12, Y14, Y2; \
	VFMADD231PS Y13, Y14, Y3; \
	VBROADCASTSS 4(R11)(R12*2), Y14; \
	VFMADD231PS Y12, Y14, Y4; \
	VFMADD231PS Y13, Y14, Y5

// ============================================================================
// func quantizedPanelKernel3x16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numSubBlocks int,         // +64(FP)
//     quadsPerSubBlk int,       // +72(FP)
//     wideUnsigned int,         // +80(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16AVX2Asm(SB), NOSPLIT, $0-88
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numSubBlocks+64(FP), CX
	MOVQ quadsPerSubBlk+72(FP), DX
	MOVQ wideUnsigned+80(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	TESTQ CX, CX
	JLE qd3x16_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15 // Y15 = int16(1)

qd3x16_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd3x16_scale

	TESTQ R13, R13
	JNZ qd3x16_quad_wide_loop

qd3x16_quad_narrow_loop:
	// Cols 0..7 (uw <= 63: VPMADDUBSW never saturates int16)
	VMOVDQU 0(SI), Y12
	VPBROADCASTD 0(R8), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y6, Y6

	VPBROADCASTD 0(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y8, Y8

	VPBROADCASTD 0(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y10, Y10

	// Cols 8..15
	VMOVDQU 32(SI), Y12
	VPBROADCASTD 0(R8), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y7, Y7

	VPBROADCASTD 0(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y9, Y9

	VPBROADCASTD 0(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y11, Y11

	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16_quad_narrow_loop
	JMP qd3x16_scale

qd3x16_quad_wide_loop:
	// Cols 0..7: split uw into u_a = (uw>>1)&0x7F in [0..127], u_b = uw - u_a in [0..128]
	VMOVDQU 0(SI), Y12
	VPSRLW $1, Y12, Y13
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14
	VPAND Y14, Y13, Y13
	VPSUBB Y13, Y12, Y12

	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y6, Y6
	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y6, Y6

	VPBROADCASTD 0(R8)(R9*1), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y8, Y8
	VPBROADCASTD 0(R8)(R9*1), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y8, Y8

	VPBROADCASTD 0(R8)(R9*2), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y10, Y10
	VPBROADCASTD 0(R8)(R9*2), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y10, Y10

	// Cols 8..15
	VMOVDQU 32(SI), Y12
	VPSRLW $1, Y12, Y13
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14
	VPAND Y14, Y13, Y13
	VPSUBB Y13, Y12, Y12

	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y7, Y7
	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y7, Y7

	VPBROADCASTD 0(R8)(R9*1), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y9, Y9
	VPBROADCASTD 0(R8)(R9*1), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y9, Y9

	VPBROADCASTD 0(R8)(R9*2), Y14
	VPMADDUBSW Y14, Y13, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y11, Y11
	VPBROADCASTD 0(R8)(R9*2), Y14
	VPMADDUBSW Y14, Y12, Y14
	VPMADDWD Y15, Y14, Y14
	VPADDD Y14, Y11, Y11

	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16_quad_wide_loop

qd3x16_scale:
	// Convert int32 accumulators to float32 in-place
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTDQ2PS Y8, Y8
	VCVTDQ2PS Y9, Y9
	VCVTDQ2PS Y10, Y10
	VCVTDQ2PS Y11, Y11

	// Apply (dx * dw) * dot == dw * (dx * dot) using zero extra scratch registers!
	VMOVUPS 0(SI), Y12
	VMOVUPS 32(SI), Y13

	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y6, Y6
	VMULPS Y14, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1

	VBROADCASTSS 0(R11)(R12*1), Y14
	VMULPS Y14, Y8, Y8
	VMULPS Y14, Y9, Y9
	VFMADD231PS Y12, Y8, Y2
	VFMADD231PS Y13, Y9, Y3

	VBROADCASTSS 0(R11)(R12*2), Y14
	VMULPS Y14, Y10, Y10
	VMULPS Y14, Y11, Y11
	VFMADD231PS Y12, Y10, Y4
	VFMADD231PS Y13, Y11, Y5

	// Apply dxSum * mw: load mw[0..7] -> Y12, mw[8..15] -> Y13
	VMOVUPS 64(SI), Y12
	VMOVUPS 96(SI), Y13
	ADDQ $128, SI

	VBROADCASTSS 4(R11), Y14
	VFMADD231PS Y12, Y14, Y0
	VFMADD231PS Y13, Y14, Y1

	VBROADCASTSS 4(R11)(R12*1), Y14
	VFMADD231PS Y12, Y14, Y2
	VFMADD231PS Y13, Y14, Y3

	VBROADCASTSS 4(R11)(R12*2), Y14
	VFMADD231PS Y12, Y14, Y4
	VFMADD231PS Y13, Y14, Y5

	ADDQ $8, R11
	DECQ CX
	JNZ qd3x16_subblock_loop

qd3x16_epilogue:
	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)

	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSubBlocks int,         // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     wideUnsigned int,         // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16AVX2Asm(SB), NOSPLIT, $0-64
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numSubBlocks+40(FP), CX
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ wideUnsigned+56(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd1x16_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16_scale

	TESTQ R13, R13
	JNZ qd1x16_quad_wide_loop

qd1x16_quad_narrow_loop:
	VMOVDQU 0(SI), Y12
	VMOVDQU 32(SI), Y13
	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y12, Y12
	VPMADDUBSW Y14, Y13, Y13
	VPMADDWD Y15, Y12, Y12
	VPMADDWD Y15, Y13, Y13
	VPADDD Y12, Y6, Y6
	VPADDD Y13, Y7, Y7
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16_quad_narrow_loop
	JMP qd1x16_scale

qd1x16_quad_wide_loop:
	VMOVDQU 0(SI), Y12
	VPSRLW $1, Y12, Y13
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14
	VPAND Y14, Y13, Y13
	VPSUBB Y13, Y12, Y12
	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y13, Y13
	VPMADDUBSW Y14, Y12, Y12
	VPMADDWD Y15, Y13, Y13
	VPMADDWD Y15, Y12, Y12
	VPADDD Y13, Y6, Y6
	VPADDD Y12, Y6, Y6

	VMOVDQU 32(SI), Y12
	VPSRLW $1, Y12, Y13
	VPBROADCASTD ·qdAVX2Consts+4(SB), Y14
	VPAND Y14, Y13, Y13
	VPSUBB Y13, Y12, Y12
	VPBROADCASTD 0(R8), Y14
	VPMADDUBSW Y14, Y13, Y13
	VPMADDUBSW Y14, Y12, Y12
	VPMADDWD Y15, Y13, Y13
	VPMADDWD Y15, Y12, Y12
	VPADDD Y13, Y7, Y7
	VPADDD Y12, Y7, Y7

	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16_quad_wide_loop

qd1x16_scale:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VMOVUPS 0(SI), Y12
	VMOVUPS 32(SI), Y13
	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y6, Y6
	VMULPS Y14, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1

	VMOVUPS 64(SI), Y12
	VMOVUPS 96(SI), Y13
	ADDQ $128, SI
	VBROADCASTSS 4(R11), Y14
	VFMADD231PS Y12, Y14, Y0
	VFMADD231PS Y13, Y14, Y1

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16_subblock_loop

qd1x16_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel3x16Uint4F16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numSubBlocks int,         // +64(FP)
//     quadsPerSubBlk int,       // +72(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16Uint4F16AVX2Asm(SB), NOSPLIT, $0-80
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numSubBlocks+64(FP), CX
	MOVQ quadsPerSubBlk+72(FP), DX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	TESTQ CX, CX
	JLE qd3x16u4_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd3x16u4_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd3x16u4_scale

qd3x16u4_pair_loop:
	// Cols 0..7 even quad (low nibbles)
	VMOVDQU 0(SI), Y12
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14
	VPAND Y14, Y12, Y12
	VPBROADCASTD 0(R8), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6
	VPBROADCASTD 0(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8
	VPBROADCASTD 0(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10

	// Cols 0..7 odd quad (high nibbles)
	VMOVDQU 0(SI), Y12
	VPSRLD $4, Y12, Y12
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14
	VPAND Y14, Y12, Y12
	VPBROADCASTD 4(R8), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6
	VPBROADCASTD 4(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8
	VPBROADCASTD 4(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10

	// Cols 8..15 even quad (low nibbles)
	VMOVDQU 32(SI), Y12
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14
	VPAND Y14, Y12, Y12
	VPBROADCASTD 0(R8), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7
	VPBROADCASTD 0(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9
	VPBROADCASTD 0(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11

	// Cols 8..15 odd quad (high nibbles)
	VMOVDQU 32(SI), Y12
	VPSRLD $4, Y12, Y12
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14
	VPAND Y14, Y12, Y12
	VPBROADCASTD 4(R8), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7
	VPBROADCASTD 4(R8)(R9*1), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9
	VPBROADCASTD 4(R8)(R9*2), Y13
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11

	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd3x16u4_pair_loop

qd3x16u4_scale:
	VCVTPH2PS 0(SI), Y12
	VCVTPH2PS 16(SI), Y13
	AVX2_3x16_APPLY_DW
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	AVX2_3x16_APPLY_MW

	ADDQ $8, R11
	DECQ CX
	JNZ qd3x16u4_subblock_loop

qd3x16u4_epilogue:
	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16u4_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16u4_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint4F16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSubBlocks int,         // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint4F16AVX2Asm(SB), NOSPLIT, $0-56
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numSubBlocks+40(FP), CX
	MOVQ quadsPerSubBlk+48(FP), DX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16u4_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14

qd1x16u4_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4_scale

qd1x16u4_pair_loop:
	VMOVDQU 0(SI), Y8
	VMOVDQU 32(SI), Y9
	VPAND Y14, Y8, Y10
	VPAND Y14, Y9, Y11
	VPSRLD $4, Y8, Y8
	VPSRLD $4, Y9, Y9
	VPAND Y14, Y8, Y8
	VPAND Y14, Y9, Y9

	VPBROADCASTD 0(R8), Y12
	VPBROADCASTD 4(R8), Y13

	VPMADDUBSW Y12, Y10, Y10
	VPMADDUBSW Y12, Y11, Y11
	VPMADDWD Y15, Y10, Y10
	VPMADDWD Y15, Y11, Y11
	VPADDD Y10, Y6, Y6
	VPADDD Y11, Y7, Y7

	VPMADDUBSW Y13, Y8, Y8
	VPMADDUBSW Y13, Y9, Y9
	VPMADDWD Y15, Y8, Y8
	VPMADDWD Y15, Y9, Y9
	VPADDD Y8, Y6, Y6
	VPADDD Y9, Y7, Y7

	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4_pair_loop

qd1x16u4_scale:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 0(SI), Y12
	VCVTPH2PS 16(SI), Y13
	VBROADCASTSS 0(R11), Y10
	VMULPS Y10, Y6, Y6
	VMULPS Y10, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1

	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	VBROADCASTSS 4(R11), Y10
	VFMADD231PS Y12, Y10, Y0
	VFMADD231PS Y13, Y10, Y1

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16u4_subblock_loop

qd1x16u4_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16u4_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16u4_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel3x16Uint8F16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numSubBlocks int,         // +64(FP)
//     quadsPerSubBlk int,       // +72(FP)
//     wideUnsigned int,         // +80(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16Uint8F16AVX2Asm(SB), NOSPLIT, $0-88
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numSubBlocks+64(FP), CX
	MOVQ quadsPerSubBlk+72(FP), DX
	MOVQ wideUnsigned+80(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	TESTQ CX, CX
	JLE qd3x16u8f16_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd3x16u8f16_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd3x16u8f16_scale

	TESTQ R13, R13
	JNZ qd3x16u8f16_wide_loop

qd3x16u8f16_narrow_loop:
	AVX2_3x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16u8f16_narrow_loop
	JMP qd3x16u8f16_scale

qd3x16u8f16_wide_loop:
	AVX2_3x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16u8f16_wide_loop

qd3x16u8f16_scale:
	VCVTPH2PS 0(SI), Y12
	VCVTPH2PS 16(SI), Y13
	AVX2_3x16_APPLY_DW
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	AVX2_3x16_APPLY_MW

	ADDQ $8, R11
	DECQ CX
	JNZ qd3x16u8f16_subblock_loop

qd3x16u8f16_epilogue:
	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16u8f16_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16u8f16_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint8F16AVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSubBlocks int,         // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     wideUnsigned int,         // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint8F16AVX2Asm(SB), NOSPLIT, $0-64
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numSubBlocks+40(FP), CX
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ wideUnsigned+56(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16u8f16_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd1x16u8f16_subblock_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16u8f16_scale

	TESTQ R13, R13
	JNZ qd1x16u8f16_wide_loop

qd1x16u8f16_narrow_loop:
	AVX2_1x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16u8f16_narrow_loop
	JMP qd1x16u8f16_scale

qd1x16u8f16_wide_loop:
	AVX2_1x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16u8f16_wide_loop

qd1x16u8f16_scale:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 0(SI), Y12
	VCVTPH2PS 16(SI), Y13
	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y6, Y6
	VMULPS Y14, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1

	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	VBROADCASTSS 4(R11), Y14
	VFMADD231PS Y12, Y14, Y0
	VFMADD231PS Y13, Y14, Y1

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16u8f16_subblock_loop

qd1x16u8f16_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16u8f16_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16u8f16_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel3x16Uint8F16SymAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numPairs int,             // +64(FP)
//     quadsPerSubBlk int,       // +72(FP)
//     wideUnsigned int,         // +80(FP)
//     symOffset float32,        // +88(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16Uint8F16SymAVX2Asm(SB), NOSPLIT, $0-92
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numPairs+64(FP), CX
	MOVQ quadsPerSubBlk+72(FP), DX
	MOVQ wideUnsigned+80(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	TESTQ CX, CX
	JLE qd3x16sym_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15
	MOVQ DX, BX
	SHLQ $6, BX                   // BX = quads * 64 (wBytes)

qd3x16sym_pair_loop:
	// Sub-block 0
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd3x16sym_scale0
	TESTQ R13, R13
	JNZ qd3x16sym_w0_loop
qd3x16sym_n0_loop:
	AVX2_3x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16sym_n0_loop
	JMP qd3x16sym_scale0
qd3x16sym_w0_loop:
	AVX2_3x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16sym_w0_loop

qd3x16sym_scale0:
	VCVTPH2PS 0(SI)(BX*1), Y12
	VCVTPH2PS 16(SI)(BX*1), Y13
	AVX2_3x16_APPLY_DW
	VBROADCASTSS symOffset+88(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	AVX2_3x16_APPLY_MW
	ADDQ $8, R11

	// Sub-block 1
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd3x16sym_scale1
	TESTQ R13, R13
	JNZ qd3x16sym_w1_loop
qd3x16sym_n1_loop:
	AVX2_3x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16sym_n1_loop
	JMP qd3x16sym_scale1
qd3x16sym_w1_loop:
	AVX2_3x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd3x16sym_w1_loop

qd3x16sym_scale1:
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	AVX2_3x16_APPLY_DW
	VBROADCASTSS symOffset+88(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	AVX2_3x16_APPLY_MW
	ADDQ $8, R11

	DECQ CX
	JNZ qd3x16sym_pair_loop

qd3x16sym_epilogue:
	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16sym_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16sym_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint8F16SymAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numPairs int,             // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     wideUnsigned int,         // +56(FP)
//     symOffset float32,        // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint8F16SymAVX2Asm(SB), NOSPLIT, $0-68
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numPairs+40(FP), CX
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ wideUnsigned+56(FP), R13

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16sym_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15
	MOVQ DX, BX
	SHLQ $6, BX                   // BX = quads * 64 (wBytes)

qd1x16sym_pair_loop:
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16sym_scale0
	TESTQ R13, R13
	JNZ qd1x16sym_w0_loop
qd1x16sym_n0_loop:
	AVX2_1x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16sym_n0_loop
	JMP qd1x16sym_scale0
qd1x16sym_w0_loop:
	AVX2_1x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16sym_w0_loop

qd1x16sym_scale0:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 0(SI)(BX*1), Y12
	VCVTPH2PS 16(SI)(BX*1), Y13
	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y6, Y6
	VMULPS Y14, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1
	VBROADCASTSS symOffset+64(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	VBROADCASTSS 4(R11), Y14
	VFMADD231PS Y12, Y14, Y0
	VFMADD231PS Y13, Y14, Y1
	ADDQ $8, R11

	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16sym_scale1
	TESTQ R13, R13
	JNZ qd1x16sym_w1_loop
qd1x16sym_n1_loop:
	AVX2_1x16_QUAD_NARROW
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16sym_n1_loop
	JMP qd1x16sym_scale1
qd1x16sym_w1_loop:
	AVX2_1x16_QUAD_WIDE
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16sym_w1_loop

qd1x16sym_scale1:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y6, Y6
	VMULPS Y14, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1
	VBROADCASTSS symOffset+64(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	VBROADCASTSS 4(R11), Y14
	VFMADD231PS Y12, Y14, Y0
	VFMADD231PS Y13, Y14, Y1
	ADDQ $8, R11

	DECQ CX
	JNZ qd1x16sym_pair_loop

qd1x16sym_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16sym_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16sym_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizeGGMLQ8_0RowsAVX2Asm(
//     xPtr unsafe.Pointer,  // +0(FP)
//     qxPtr unsafe.Pointer, // +8(FP)
//     dxPtr unsafe.Pointer, // +16(FP)
//     numBlocks int,        // +24(FP)
// )
// ============================================================================
TEXT ·quantizeGGMLQ8_0RowsAVX2Asm(SB), NOSPLIT, $0-32
	MOVQ xPtr+0(FP), SI
	MOVQ qxPtr+8(FP), DI
	MOVQ dxPtr+16(FP), DX
	MOVQ numBlocks+24(FP), CX

	TESTQ CX, CX
	JLE q80_avx2_done

	MOVL $0x7FFFFFFF, AX
	VMOVD AX, X15
	VPBROADCASTD X15, Y15         // Y15 = abs mask
	MOVL $-127, AX
	VMOVD AX, X14
	VPBROADCASTD X14, Y14         // Y14 = int32(-127)
	MOVL $127, AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13         // Y13 = int32(127)
	MOVL $0x3F800000, AX
	VMOVD AX, X12                 // X12 = 1.0f
	MOVL $0x42FE0000, AX
	VMOVD AX, X11                 // X11 = 127.0f
	VDIVSS X11, X12, X10          // X10 = float32(1.0 / 127.0)

q80_avx2_loop:
	VMOVUPS 0(SI), Y0
	VMOVUPS 32(SI), Y1
	VMOVUPS 64(SI), Y2
	VMOVUPS 96(SI), Y3

	VANDPS Y15, Y0, Y4
	VANDPS Y15, Y1, Y5
	VMAXPS Y5, Y4, Y4
	VANDPS Y15, Y2, Y6
	VANDPS Y15, Y3, Y7
	VMAXPS Y7, Y6, Y6
	VMAXPS Y6, Y4, Y4

	VEXTRACTF128 $1, Y4, X5
	VMAXPS X5, X4, X4
	VSHUFPS $0x4E, X4, X4, X5
	VMAXPS X5, X4, X4
	VSHUFPS $0xB1, X4, X4, X5
	VMAXSS X5, X4, X4

	VXORPS X5, X5, X5
	VUCOMISS X5, X4
	JBE q80_avx2_zero

	VMULSS X10, X4, X4
	VCVTPS2PH $0, X4, X4
	VCVTPH2PS X4, X4
	VUCOMISS X5, X4
	JBE q80_avx2_zero

	VDIVSS X4, X12, X6
	VBROADCASTSS X6, Y6

	VMULPS Y6, Y0, Y0; VCVTPS2DQ Y0, Y0; VPMAXSD Y14, Y0, Y0; VPMINSD Y13, Y0, Y0
	VMULPS Y6, Y1, Y1; VCVTPS2DQ Y1, Y1; VPMAXSD Y14, Y1, Y1; VPMINSD Y13, Y1, Y1
	VMULPS Y6, Y2, Y2; VCVTPS2DQ Y2, Y2; VPMAXSD Y14, Y2, Y2; VPMINSD Y13, Y2, Y2
	VMULPS Y6, Y3, Y3; VCVTPS2DQ Y3, Y3; VPMAXSD Y14, Y3, Y3; VPMINSD Y13, Y3, Y3

	VPADDD Y1, Y0, Y7
	VPADDD Y3, Y2, Y8
	VPADDD Y8, Y7, Y7
	VEXTRACTI128 $1, Y7, X8
	VPADDD X8, X7, X7
	VPSHUFD $0x4E, X7, X8
	VPADDD X8, X7, X7
	VPSHUFD $0xB1, X7, X8
	VPADDD X8, X7, X7

	VCVTDQ2PS X7, X7
	VMULSS X4, X7, X7
	VUNPCKLPS X7, X4, X4
	VMOVQ X4, 0(DX)

	VPACKSSDW Y1, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPERMQ $0xD8, Y2, Y2
	VPACKSSWB Y2, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VMOVDQU Y0, 0(DI)

	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $8, DX
	DECQ CX
	JNZ q80_avx2_loop

q80_avx2_done:
	VZEROUPPER
	RET

q80_avx2_zero:
	VPXOR Y4, Y4, Y4
	VMOVDQU Y4, 0(DI)
	MOVQ $0, 0(DX)
	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $8, DX
	DECQ CX
	JNZ q80_avx2_loop
	VZEROUPPER
	RET

// ============================================================================
// func quantizeGGMLQ8_KRowsAVX2Asm(
//     xPtr unsafe.Pointer,  // +0(FP)
//     qxPtr unsafe.Pointer, // +8(FP)
//     dxPtr unsafe.Pointer, // +16(FP)
//     numSuperBlocks int,   // +24(FP)
//     subBlockSize int,     // +32(FP)
// )
// ============================================================================
TEXT ·quantizeGGMLQ8_KRowsAVX2Asm(SB), NOSPLIT, $0-40
	MOVQ xPtr+0(FP), SI
	MOVQ qxPtr+8(FP), DI
	MOVQ dxPtr+16(FP), DX
	MOVQ numSuperBlocks+24(FP), CX
	MOVQ subBlockSize+32(FP), R8

	TESTQ CX, CX
	JLE q8k_avx2_done

	MOVL $0x7FFFFFFF, AX
	VMOVD AX, X15
	VPBROADCASTD X15, Y15         // Y15 = abs mask
	MOVL $-127, AX
	VMOVD AX, X14
	VPBROADCASTD X14, Y14         // Y14 = int32(-127)
	MOVL $127, AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13         // Y13 = int32(127)
	MOVL $0x3F800000, AX
	VMOVD AX, X12                 // X12 = 1.0f
	MOVL $0x42FE0000, AX
	VMOVD AX, X11                 // X11 = 127.0f
	VDIVSS X11, X12, X10          // X10 = float32(1.0 / 127.0)

q8k_avx2_super_loop:
	// Pass 1: find maxAbs across 256 floats (1024 bytes).
	VANDPS 0(SI), Y15, Y4
	VANDPS 32(SI), Y15, Y5
	VANDPS 64(SI), Y15, Y6
	VANDPS 96(SI), Y15, Y7

	LEAQ 128(SI), R9
	MOVQ $7, AX
q8k_avx2_max_loop:
	VANDPS 0(R9), Y15, Y0;  VMAXPS Y0, Y4, Y4
	VANDPS 32(R9), Y15, Y1; VMAXPS Y1, Y5, Y5
	VANDPS 64(R9), Y15, Y2; VMAXPS Y2, Y6, Y6
	VANDPS 96(R9), Y15, Y3; VMAXPS Y3, Y7, Y7
	ADDQ $128, R9
	DECQ AX
	JNZ q8k_avx2_max_loop

	VMAXPS Y5, Y4, Y4
	VMAXPS Y7, Y6, Y6
	VMAXPS Y6, Y4, Y4
	VEXTRACTF128 $1, Y4, X5
	VMAXPS X5, X4, X4
	VSHUFPS $0x4E, X4, X4, X5
	VMAXPS X5, X4, X4
	VSHUFPS $0xB1, X4, X4, X5
	VMAXSS X5, X4, X4             // X4[0] = maxAbs

	VXORPS X5, X5, X5
	VUCOMISS X5, X4
	JBE q8k_avx2_zero

	VMULSS X10, X4, X9
	VBROADCASTSS X9, X9           // X9 = [d, d, d, d]
	VDIVSS X4, X11, X6
	VBROADCASTSS X6, Y6           // Y6 = broadcast(127.0 / maxAbs)

	MOVQ $8, AX
	CMPQ R8, $16
	JE q8k_avx2_quant16_loop

q8k_avx2_quant32_loop:
	VMOVUPS 0(SI), Y0;  VMULPS Y6, Y0, Y0; VCVTPS2DQ Y0, Y0; VPMAXSD Y14, Y0, Y0; VPMINSD Y13, Y0, Y0
	VMOVUPS 32(SI), Y1; VMULPS Y6, Y1, Y1; VCVTPS2DQ Y1, Y1; VPMAXSD Y14, Y1, Y1; VPMINSD Y13, Y1, Y1
	VMOVUPS 64(SI), Y2; VMULPS Y6, Y2, Y2; VCVTPS2DQ Y2, Y2; VPMAXSD Y14, Y2, Y2; VPMINSD Y13, Y2, Y2
	VMOVUPS 96(SI), Y3; VMULPS Y6, Y3, Y3; VCVTPS2DQ Y3, Y3; VPMAXSD Y14, Y3, Y3; VPMINSD Y13, Y3, Y3

	VPADDD Y1, Y0, Y7
	VPADDD Y3, Y2, Y8
	VPADDD Y8, Y7, Y7
	VEXTRACTI128 $1, Y7, X8
	VPADDD X8, X7, X7
	VPHADDD X7, X7, X7
	VPHADDD X7, X7, X7

	VCVTDQ2PS X7, X7
	VMULSS X9, X7, X7
	VUNPCKLPS X7, X9, X7
	VMOVQ X7, 0(DX)

	VPACKSSDW Y1, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPERMQ $0xD8, Y2, Y2
	VPACKSSWB Y2, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VMOVDQU Y0, 0(DI)

	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $8, DX
	DECQ AX
	JNZ q8k_avx2_quant32_loop

	DECQ CX
	JNZ q8k_avx2_super_loop
	VZEROUPPER
	RET

q8k_avx2_quant16_loop:
	VMOVUPS 0(SI), Y0;  VMULPS Y6, Y0, Y0; VCVTPS2DQ Y0, Y0; VPMAXSD Y14, Y0, Y0; VPMINSD Y13, Y0, Y0
	VMOVUPS 32(SI), Y1; VMULPS Y6, Y1, Y1; VCVTPS2DQ Y1, Y1; VPMAXSD Y14, Y1, Y1; VPMINSD Y13, Y1, Y1
	VMOVUPS 64(SI), Y2; VMULPS Y6, Y2, Y2; VCVTPS2DQ Y2, Y2; VPMAXSD Y14, Y2, Y2; VPMINSD Y13, Y2, Y2
	VMOVUPS 96(SI), Y3; VMULPS Y6, Y3, Y3; VCVTPS2DQ Y3, Y3; VPMAXSD Y14, Y3, Y3; VPMINSD Y13, Y3, Y3

	VPADDD Y1, Y0, Y7
	VEXTRACTI128 $1, Y7, X5
	VPADDD X5, X7, X7
	VPADDD Y3, Y2, Y8
	VEXTRACTI128 $1, Y8, X5
	VPADDD X5, X8, X8
	VPHADDD X8, X7, X7
	VPHADDD X7, X7, X7

	VCVTDQ2PS X7, X7
	VMULPS X9, X7, X7
	VUNPCKLPS X7, X9, X7
	VMOVUPS X7, 0(DX)

	VPACKSSDW Y1, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VPACKSSDW Y3, Y2, Y2
	VPERMQ $0xD8, Y2, Y2
	VPACKSSWB Y2, Y0, Y0
	VPERMQ $0xD8, Y0, Y0
	VMOVDQU Y0, 0(DI)

	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $16, DX
	DECQ AX
	JNZ q8k_avx2_quant16_loop

	DECQ CX
	JNZ q8k_avx2_super_loop

q8k_avx2_done:
	VZEROUPPER
	RET

q8k_avx2_zero:
	VPXOR Y4, Y4, Y4
	VMOVDQU Y4, 0(DI)
	VMOVDQU Y4, 32(DI)
	VMOVDQU Y4, 64(DI)
	VMOVDQU Y4, 96(DI)
	VMOVDQU Y4, 128(DI)
	VMOVDQU Y4, 160(DI)
	VMOVDQU Y4, 192(DI)
	VMOVDQU Y4, 224(DI)
	VMOVUPS Y4, 0(DX)
	VMOVUPS Y4, 32(DX)
	CMPQ R8, $16
	JE q8k_avx2_zero16
	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $64, DX
	DECQ CX
	JNZ q8k_avx2_super_loop
	VZEROUPPER
	RET

q8k_avx2_zero16:
	VMOVUPS Y4, 64(DX)
	VMOVUPS Y4, 96(DX)
	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $128, DX
	DECQ CX
	JNZ q8k_avx2_super_loop
	VZEROUPPER
	RET

// ============================================================================
// QuantizedPanelQ4K AVX2 kernels (2304 B / 16-col x 256-K super-block)
// ============================================================================
//
// Super-block integer-accumulation 3x16 Q4_K AVX2 kernel:
//   Stack frame (448 B, NO_LOCAL_POINTERS):
//     0..191(SP)   : accF[6] (3 rows x 2 YMMs float32 accumulators, touched 1x per 256-K)
//     192..319(SP) : sc[8]   (8 unpacked 6-bit uint8 scales, 16 B each)
//     320..447(SP) : m[8]    (8 unpacked 6-bit uint8 mins, 16 B each)

#define AVX2_3x16_U4_PAIR_STEP(WOFF, XOFF) \
	VMOVDQU WOFF(SI), Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD XOFF(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6; \
	VPBROADCASTD XOFF(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8; \
	VPBROADCASTD XOFF(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10; \
	VMOVDQU WOFF(SI), Y12; \
	VPSRLD $4, Y12, Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD (XOFF+4)(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6; \
	VPBROADCASTD (XOFF+4)(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8; \
	VPBROADCASTD (XOFF+4)(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10; \
	VMOVDQU (WOFF+32)(SI), Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD XOFF(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7; \
	VPBROADCASTD XOFF(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9; \
	VPBROADCASTD XOFF(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11; \
	VMOVDQU (WOFF+32)(SI), Y12; \
	VPSRLD $4, Y12, Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD (XOFF+4)(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7; \
	VPBROADCASTD (XOFF+4)(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9; \
	VPBROADCASTD (XOFF+4)(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11

#define AVX2_3x16_U4_SUB32 \
	VPXOR Y6, Y6, Y6; \
	VPXOR Y7, Y7, Y7; \
	VPXOR Y8, Y8, Y8; \
	VPXOR Y9, Y9, Y9; \
	VPXOR Y10, Y10, Y10; \
	VPXOR Y11, Y11, Y11; \
	AVX2_3x16_U4_PAIR_STEP(0, 0); \
	AVX2_3x16_U4_PAIR_STEP(64, 8); \
	AVX2_3x16_U4_PAIR_STEP(128, 16); \
	AVX2_3x16_U4_PAIR_STEP(192, 24); \
	ADDQ $256, SI; \
	ADDQ $32, R8

#define AVX2_3x16_Q4K_FIRST \
	AVX2_3x16_U4_SUB32; \
	VPMOVZXBD 192(SP), Y12; \
	VPMOVZXBD 200(SP), Y13; \
	VPMULLD Y12, Y6, Y0; \
	VPMULLD Y13, Y7, Y1; \
	VPMULLD Y12, Y8, Y2; \
	VPMULLD Y13, Y9, Y3; \
	VPMULLD Y12, Y10, Y4; \
	VPMULLD Y13, Y11, Y5

#define AVX2_3x16_Q4K_ACC(S_IDX) \
	AVX2_3x16_U4_SUB32; \
	VPMOVZXBD (192+(S_IDX)*16)(SP), Y12; \
	VPMOVZXBD (192+(S_IDX)*16+8)(SP), Y13; \
	VPMULLD Y12, Y6, Y6; VPADDD Y6, Y0, Y0; \
	VPMULLD Y13, Y7, Y7; VPADDD Y7, Y1, Y1; \
	VPMULLD Y12, Y8, Y8; VPADDD Y8, Y2, Y2; \
	VPMULLD Y13, Y9, Y9; VPADDD Y9, Y3, Y3; \
	VPMULLD Y12, Y10, Y10; VPADDD Y10, Y4, Y4; \
	VPMULLD Y13, Y11, Y11; VPADDD Y11, Y5, Y5

#define AVX2_3x16_Q4K_MIN_STEP(S_IDX, DXSUM_OFF, OP) \
	VPMOVZXBD (320+(S_IDX)*16)(SP), Y12; \
	VPMOVZXBD (320+(S_IDX)*16+8)(SP), Y13; \
	VCVTDQ2PS Y12, Y12; \
	VCVTDQ2PS Y13, Y13; \
	VBROADCASTSS DXSUM_OFF(R11), Y14; \
	OP Y12, Y14, Y0; \
	OP Y13, Y14, Y1; \
	VBROADCASTSS DXSUM_OFF(R11)(R12*1), Y14; \
	OP Y12, Y14, Y2; \
	OP Y13, Y14, Y3; \
	VBROADCASTSS DXSUM_OFF(R11)(R12*2), Y14; \
	OP Y12, Y14, Y4; \
	OP Y13, Y14, Y5

// ============================================================================
// func quantizedPanelKernel3x16Q4KAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numSuperBlocks int,       // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16Q4KAVX2Asm(SB), $448-72
	NO_LOCAL_POINTERS
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numSuperBlocks+64(FP), CX

	VXORPS Y0, Y0, Y0
	VMOVUPS Y0, 0(SP)
	VMOVUPS Y0, 32(SP)
	VMOVUPS Y0, 64(SP)
	VMOVUPS Y0, 96(SP)
	VMOVUPS Y0, 128(SP)
	VMOVUPS Y0, 160(SP)

	TESTQ CX, CX
	JLE qd3x16q4k_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd3x16q4k_super_loop:
	MOVQ SI, DI

	// Bulk-unpack all 8 6-bit scales and 8 6-bit mins once per 256-K super-block (2 x 32B halves).
	VPBROADCASTD ·qdAVX2Consts+12(SB), Y12  // 0x3F3F3F3F
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y13   // 0x0F0F0F0F
	VPBROADCASTD ·qdAVX2Consts+16(SB), Y14  // 0x30303030

	// Half 0 (sub-blocks 0,1 and 4,5)
	VMOVDQU 64(DI), Y6
	VMOVDQU 128(DI), Y7
	VMOVDQU 192(DI), Y8
	VPAND Y12, Y6, Y9
	VMOVDQU Y9, 192(SP)
	VPAND Y12, Y7, Y10
	VMOVDQU Y10, 320(SP)
	VPSRLD $2, Y6, Y6
	VPAND Y14, Y6, Y6
	VPAND Y13, Y8, Y9
	VPOR Y6, Y9, Y9
	VMOVDQU Y9, 256(SP)
	VPSRLD $2, Y7, Y7
	VPAND Y14, Y7, Y7
	VPSRLD $4, Y8, Y10
	VPAND Y13, Y10, Y10
	VPOR Y7, Y10, Y10
	VMOVDQU Y10, 384(SP)

	// Half 1 (sub-blocks 2,3 and 6,7)
	VMOVDQU 96(DI), Y6
	VMOVDQU 160(DI), Y7
	VMOVDQU 224(DI), Y8
	VPAND Y12, Y6, Y9
	VMOVDQU Y9, 224(SP)
	VPAND Y12, Y7, Y10
	VMOVDQU Y10, 352(SP)
	VPSRLD $2, Y6, Y6
	VPAND Y14, Y6, Y6
	VPAND Y13, Y8, Y9
	VPOR Y6, Y9, Y9
	VMOVDQU Y9, 288(SP)
	VPSRLD $2, Y7, Y7
	VPAND Y14, Y7, Y7
	VPSRLD $4, Y8, Y10
	VPAND Y13, Y10, Y10
	VPOR Y7, Y10, Y10
	VMOVDQU Y10, 416(SP)

	ADDQ $256, SI

	AVX2_3x16_Q4K_FIRST
	AVX2_3x16_Q4K_ACC(1)
	AVX2_3x16_Q4K_ACC(2)
	AVX2_3x16_Q4K_ACC(3)
	AVX2_3x16_Q4K_ACC(4)
	AVX2_3x16_Q4K_ACC(5)
	AVX2_3x16_Q4K_ACC(6)
	AVX2_3x16_Q4K_ACC(7)

	// Super-block positive term: accF += (dx * d) * float32(sumScDot)
	VCVTDQ2PS Y0, Y0
	VCVTDQ2PS Y1, Y1
	VCVTDQ2PS Y2, Y2
	VCVTDQ2PS Y3, Y3
	VCVTDQ2PS Y4, Y4
	VCVTDQ2PS Y5, Y5

	VMOVUPS 0(SP), Y6
	VMOVUPS 32(SP), Y7
	VMOVUPS 64(SP), Y8
	VMOVUPS 96(SP), Y9
	VMOVUPS 128(SP), Y10
	VMOVUPS 160(SP), Y11

	VCVTPH2PS 0(DI), Y12
	VCVTPH2PS 16(DI), Y13

	VBROADCASTSS 0(R11), Y14
	VMULPS Y14, Y0, Y0
	VMULPS Y14, Y1, Y1
	VFMADD231PS Y12, Y0, Y6
	VFMADD231PS Y13, Y1, Y7

	VBROADCASTSS 0(R11)(R12*1), Y14
	VMULPS Y14, Y2, Y2
	VMULPS Y14, Y3, Y3
	VFMADD231PS Y12, Y2, Y8
	VFMADD231PS Y13, Y3, Y9

	VBROADCASTSS 0(R11)(R12*2), Y14
	VMULPS Y14, Y4, Y4
	VMULPS Y14, Y5, Y5
	VFMADD231PS Y12, Y4, Y10
	VFMADD231PS Y13, Y5, Y11

	// Super-block min term: accF -= dmin * sum_{k=0..7}(m[k] * dxSum[r, k])
	AVX2_3x16_Q4K_MIN_STEP(0, 4, VMULPS)
	AVX2_3x16_Q4K_MIN_STEP(1, 12, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(2, 20, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(3, 28, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(4, 36, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(5, 44, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(6, 52, VFMADD231PS)
	AVX2_3x16_Q4K_MIN_STEP(7, 60, VFMADD231PS)

	VCVTPH2PS 32(DI), Y12
	VCVTPH2PS 48(DI), Y13
	VFNMADD231PS Y12, Y0, Y6
	VFNMADD231PS Y13, Y1, Y7
	VFNMADD231PS Y12, Y2, Y8
	VFNMADD231PS Y13, Y3, Y9
	VFNMADD231PS Y12, Y4, Y10
	VFNMADD231PS Y13, Y5, Y11

	VMOVUPS Y6, 0(SP)
	VMOVUPS Y7, 32(SP)
	VMOVUPS Y8, 64(SP)
	VMOVUPS Y9, 96(SP)
	VMOVUPS Y10, 128(SP)
	VMOVUPS Y11, 160(SP)

	ADDQ $64, R11
	DECQ CX
	JNZ qd3x16q4k_super_loop

qd3x16q4k_epilogue:
	VMOVUPS 0(SP), Y0
	VMOVUPS 32(SP), Y1
	VMOVUPS 64(SP), Y2
	VMOVUPS 96(SP), Y3
	VMOVUPS 128(SP), Y4
	VMOVUPS 160(SP), Y5

	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16q4k_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16q4k_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)
	VZEROUPPER
	RET

#define AVX2_1x16_U4_PAIR_STEP(WOFF, XOFF) \
	PREFETCHNTA (WOFF+1536)(SI); \
	VMOVDQU WOFF(SI), Y8; \
	VMOVDQU (WOFF+32)(SI), Y9; \
	VPAND Y14, Y8, Y10; \
	VPAND Y14, Y9, Y11; \
	VPSRLD $4, Y8, Y8; \
	VPSRLD $4, Y9, Y9; \
	VPAND Y14, Y8, Y8; \
	VPAND Y14, Y9, Y9; \
	VPBROADCASTD XOFF(R8), Y12; \
	VPBROADCASTD (XOFF+4)(R8), Y13; \
	VPMADDUBSW Y12, Y10, Y10; \
	VPMADDUBSW Y12, Y11, Y11; \
	VPMADDWD Y15, Y10, Y10; \
	VPMADDWD Y15, Y11, Y11; \
	VPADDD Y10, Y6, Y6; \
	VPADDD Y11, Y7, Y7; \
	VPMADDUBSW Y13, Y8, Y8; \
	VPMADDUBSW Y13, Y9, Y9; \
	VPMADDWD Y15, Y8, Y8; \
	VPMADDWD Y15, Y9, Y9; \
	VPADDD Y8, Y6, Y6; \
	VPADDD Y9, Y7, Y7

#define AVX2_1x16_U4_SUB32 \
	VPXOR Y6, Y6, Y6; \
	VPXOR Y7, Y7, Y7; \
	AVX2_1x16_U4_PAIR_STEP(0, 0); \
	AVX2_1x16_U4_PAIR_STEP(64, 8); \
	AVX2_1x16_U4_PAIR_STEP(128, 16); \
	AVX2_1x16_U4_PAIR_STEP(192, 24); \
	ADDQ $256, SI; \
	ADDQ $32, R8

#define AVX2_1x16_Q4K_LO(S_IDX, DXSUM_OFF) \
	AVX2_1x16_U4_SUB32; \
	VPBROADCASTD ·qdAVX2Consts+12(SB), Y12; \
	VPMOVZXBD (64+S_IDX*16)(DI), Y8; \
	VPMOVZXBD (64+S_IDX*16+8)(DI), Y9; \
	VPAND Y12, Y8, Y8; \
	VPAND Y12, Y9, Y9; \
	VPMULLD Y8, Y6, Y6; \
	VPMULLD Y9, Y7, Y7; \
	VPADDD Y6, Y2, Y2; \
	VPADDD Y7, Y3, Y3; \
	VPMOVZXBD (128+S_IDX*16)(DI), Y10; \
	VPMOVZXBD (128+S_IDX*16+8)(DI), Y11; \
	VPAND Y12, Y10, Y10; \
	VPAND Y12, Y11, Y11; \
	VCVTDQ2PS Y10, Y10; \
	VCVTDQ2PS Y11, Y11; \
	VBROADCASTSS DXSUM_OFF(R11), Y13; \
	VFMADD231PS Y10, Y13, Y4; \
	VFMADD231PS Y11, Y13, Y5

#define AVX2_1x16_Q4K_HI(K_IDX, DXSUM_OFF) \
	AVX2_1x16_U4_SUB32; \
	VPMOVZXBD (192+K_IDX*16)(DI), Y8; \
	VPMOVZXBD (192+K_IDX*16+8)(DI), Y9; \
	VPAND Y14, Y8, Y10; \
	VPAND Y14, Y9, Y11; \
	VPMOVZXBD (64+K_IDX*16)(DI), Y12; \
	VPMOVZXBD (64+K_IDX*16+8)(DI), Y13; \
	VPSRLD $6, Y12, Y12; \
	VPSRLD $6, Y13, Y13; \
	VPSLLD $4, Y12, Y12; \
	VPSLLD $4, Y13, Y13; \
	VPOR Y12, Y10, Y10; \
	VPOR Y13, Y11, Y11; \
	VPMULLD Y10, Y6, Y6; \
	VPMULLD Y11, Y7, Y7; \
	VPADDD Y6, Y2, Y2; \
	VPADDD Y7, Y3, Y3; \
	VPSRLD $4, Y8, Y8; \
	VPSRLD $4, Y9, Y9; \
	VPMOVZXBD (128+K_IDX*16)(DI), Y12; \
	VPMOVZXBD (128+K_IDX*16+8)(DI), Y13; \
	VPSRLD $6, Y12, Y12; \
	VPSRLD $6, Y13, Y13; \
	VPSLLD $4, Y12, Y12; \
	VPSLLD $4, Y13, Y13; \
	VPOR Y12, Y8, Y8; \
	VPOR Y13, Y9, Y9; \
	VCVTDQ2PS Y8, Y8; \
	VCVTDQ2PS Y9, Y9; \
	VBROADCASTSS DXSUM_OFF(R11), Y13; \
	VFMADD231PS Y8, Y13, Y4; \
	VFMADD231PS Y9, Y13, Y5

// ============================================================================
// func quantizedPanelKernel1x16Q4KAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSuperBlocks int,       // +40(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Q4KAVX2Asm(SB), NOSPLIT, $0-48
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numSuperBlocks+40(FP), CX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16q4k_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14

qd1x16q4k_super_loop:
	PREFETCHNTA 0(SI)
	PREFETCHNTA 512(SI)
	PREFETCHNTA 576(SI)
	PREFETCHNTA 640(SI)
	PREFETCHNTA 704(SI)
	MOVQ SI, DI
	ADDQ $256, SI

	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	AVX2_1x16_Q4K_LO(0, 4)
	AVX2_1x16_Q4K_LO(1, 12)
	AVX2_1x16_Q4K_LO(2, 20)
	AVX2_1x16_Q4K_LO(3, 28)
	AVX2_1x16_Q4K_HI(0, 36)
	AVX2_1x16_Q4K_HI(1, 44)
	AVX2_1x16_Q4K_HI(2, 52)
	AVX2_1x16_Q4K_HI(3, 60)

	VCVTDQ2PS Y2, Y2
	VCVTDQ2PS Y3, Y3
	VCVTPH2PS 0(DI), Y10
	VCVTPH2PS 16(DI), Y11
	VBROADCASTSS 0(R11), Y12
	VMULPS Y12, Y10, Y10
	VMULPS Y12, Y11, Y11
	VFMADD231PS Y10, Y2, Y0
	VFMADD231PS Y11, Y3, Y1

	VCVTPH2PS 32(DI), Y10
	VCVTPH2PS 48(DI), Y11
	VFNMADD231PS Y10, Y4, Y0
	VFNMADD231PS Y11, Y5, Y1

	ADDQ $64, R11
	DECQ CX
	JNZ qd1x16q4k_super_loop

qd1x16q4k_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16q4k_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16q4k_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET

// ============================================================================
// QuantizedPanelUint4F16Sym AVX2 kernels (1.00x raw 4-bit symmetric)
// ============================================================================

#define AVX2_3x16_U4_PAIR \
	VMOVDQU 0(SI), Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD 0(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6; \
	VPBROADCASTD 0(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8; \
	VPBROADCASTD 0(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10; \
	VMOVDQU 0(SI), Y12; \
	VPSRLD $4, Y12, Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD 4(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y6, Y6; \
	VPBROADCASTD 4(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y8, Y8; \
	VPBROADCASTD 4(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y10, Y10; \
	VMOVDQU 32(SI), Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD 0(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7; \
	VPBROADCASTD 0(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9; \
	VPBROADCASTD 0(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11; \
	VMOVDQU 32(SI), Y12; \
	VPSRLD $4, Y12, Y12; \
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14; \
	VPAND Y14, Y12, Y12; \
	VPBROADCASTD 4(R8), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y7, Y7; \
	VPBROADCASTD 4(R8)(R9*1), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y9, Y9; \
	VPBROADCASTD 4(R8)(R9*2), Y13; \
	VPMADDUBSW Y13, Y12, Y14; VPMADDWD Y15, Y14, Y14; VPADDD Y14, Y11, Y11

// ============================================================================
// func quantizedPanelKernel3x16Uint4F16SymAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     stripPtr unsafe.Pointer,  // +32(FP)
//     biasPtr unsafe.Pointer,   // +40(FP)
//     outPtr unsafe.Pointer,    // +48(FP)
//     outRowBytes int,          // +56(FP)
//     numPairs int,             // +64(FP)
//     quadsPerSubBlk int,       // +72(FP)
//     symOffset float32,        // +80(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel3x16Uint4F16SymAVX2Asm(SB), NOSPLIT, $0-84
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	MOVQ stripPtr+32(FP), SI
	MOVQ numPairs+64(FP), CX
	MOVQ quadsPerSubBlk+72(FP), DX
	MOVQ DX, BX
	SHLQ $5, BX                   // BX = (quads/2)*64 = wBytes per sub-block

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5

	TESTQ CX, CX
	JLE qd3x16u4s_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15

qd3x16u4s_pair_loop:
	// --- Sub-block 0 ---
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd3x16u4s_scale0
qd3x16u4s_q0_loop:
	AVX2_3x16_U4_PAIR
	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd3x16u4s_q0_loop

qd3x16u4s_scale0:
	VCVTPH2PS 0(SI)(BX*1), Y12
	VCVTPH2PS 16(SI)(BX*1), Y13
	AVX2_3x16_APPLY_DW
	VBROADCASTSS symOffset+80(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	AVX2_3x16_APPLY_MW
	ADDQ $8, R11

	// --- Sub-block 1 ---
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd3x16u4s_scale1
qd3x16u4s_q1_loop:
	AVX2_3x16_U4_PAIR
	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd3x16u4s_q1_loop

qd3x16u4s_scale1:
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	AVX2_3x16_APPLY_DW
	VBROADCASTSS symOffset+80(FP), Y14
	VMULPS Y14, Y12, Y12
	VMULPS Y14, Y13, Y13
	AVX2_3x16_APPLY_MW
	ADDQ $8, R11

	DECQ CX
	JNZ qd3x16u4s_pair_loop

qd3x16u4s_epilogue:
	MOVQ biasPtr+40(FP), BX
	MOVQ outPtr+48(FP), R8
	MOVQ outRowBytes+56(FP), R9

	TESTQ BX, BX
	JZ qd3x16u4s_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1
	VADDPS Y12, Y2, Y2
	VADDPS Y13, Y3, Y3
	VADDPS Y12, Y4, Y4
	VADDPS Y13, Y5, Y5

qd3x16u4s_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VMOVUPS Y2, 0(R8)(R9*1)
	VMOVUPS Y3, 32(R8)(R9*1)
	VMOVUPS Y4, 0(R8)(R9*2)
	VMOVUPS Y5, 32(R8)(R9*2)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint4F16SymAVX2Asm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numPairs int,             // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     symOffset float32,        // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint4F16SymAVX2Asm(SB), NOSPLIT, $0-60
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ stripPtr+16(FP), SI
	MOVQ numPairs+40(FP), CX
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ DX, BX
	SHLQ $5, BX                   // BX = (quads/2)*64 = wBytes per sub-block

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1

	TESTQ CX, CX
	JLE qd1x16u4s_epilogue

	VPBROADCASTD ·qdAVX2Consts+0(SB), Y15
	VPBROADCASTD ·qdAVX2Consts+8(SB), Y14

qd1x16u4s_pair_loop:
	// --- Sub-block 0 ---
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4s_scale0
qd1x16u4s_q0_loop:
	PREFETCHNTA 512(SI)
	VMOVDQU 0(SI), Y8
	VMOVDQU 32(SI), Y9
	VPAND Y14, Y8, Y10
	VPAND Y14, Y9, Y11
	VPSRLD $4, Y8, Y8
	VPSRLD $4, Y9, Y9
	VPAND Y14, Y8, Y8
	VPAND Y14, Y9, Y9

	VPBROADCASTD 0(R8), Y12
	VPBROADCASTD 4(R8), Y13

	VPMADDUBSW Y12, Y10, Y10
	VPMADDUBSW Y12, Y11, Y11
	VPMADDWD Y15, Y10, Y10
	VPMADDWD Y15, Y11, Y11
	VPADDD Y10, Y6, Y6
	VPADDD Y11, Y7, Y7

	VPMADDUBSW Y13, Y8, Y8
	VPMADDUBSW Y13, Y9, Y9
	VPMADDWD Y15, Y8, Y8
	VPMADDWD Y15, Y9, Y9
	VPADDD Y8, Y6, Y6
	VPADDD Y9, Y7, Y7

	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4s_q0_loop

qd1x16u4s_scale0:
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 0(SI)(BX*1), Y12
	VCVTPH2PS 16(SI)(BX*1), Y13
	VBROADCASTSS 0(R11), Y10
	VMULPS Y10, Y6, Y6
	VMULPS Y10, Y7, Y7
	VBROADCASTSS 4(R11), Y10
	VBROADCASTSS symOffset+56(FP), Y11
	VMULPS Y11, Y10, Y10
	VADDPS Y10, Y6, Y6
	VADDPS Y10, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1
	ADDQ $8, R11

	// --- Sub-block 1 ---
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4s_scale1
qd1x16u4s_q1_loop:
	PREFETCHNTA 512(SI)
	VMOVDQU 0(SI), Y8
	VMOVDQU 32(SI), Y9
	VPAND Y14, Y8, Y10
	VPAND Y14, Y9, Y11
	VPSRLD $4, Y8, Y8
	VPSRLD $4, Y9, Y9
	VPAND Y14, Y8, Y8
	VPAND Y14, Y9, Y9

	VPBROADCASTD 0(R8), Y12
	VPBROADCASTD 4(R8), Y13

	VPMADDUBSW Y12, Y10, Y10
	VPMADDUBSW Y12, Y11, Y11
	VPMADDWD Y15, Y10, Y10
	VPMADDWD Y15, Y11, Y11
	VPADDD Y10, Y6, Y6
	VPADDD Y11, Y7, Y7

	VPMADDUBSW Y13, Y8, Y8
	VPMADDUBSW Y13, Y9, Y9
	VPMADDWD Y15, Y8, Y8
	VPMADDWD Y15, Y9, Y9
	VPADDD Y8, Y6, Y6
	VPADDD Y9, Y7, Y7

	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4s_q1_loop

qd1x16u4s_scale1:
	PREFETCHNTA 512(SI)
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VCVTPH2PS 32(SI), Y12
	VCVTPH2PS 48(SI), Y13
	ADDQ $64, SI
	VBROADCASTSS 0(R11), Y10
	VMULPS Y10, Y6, Y6
	VMULPS Y10, Y7, Y7
	VBROADCASTSS 4(R11), Y10
	VBROADCASTSS symOffset+56(FP), Y11
	VMULPS Y11, Y10, Y10
	VADDPS Y10, Y6, Y6
	VADDPS Y10, Y7, Y7
	VFMADD231PS Y12, Y6, Y0
	VFMADD231PS Y13, Y7, Y1
	ADDQ $8, R11

	DECQ CX
	JNZ qd1x16u4s_pair_loop

qd1x16u4s_epilogue:
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), R8

	TESTQ BX, BX
	JZ qd1x16u4s_store

	VMOVUPS 0(BX), Y12
	VMOVUPS 32(BX), Y13
	VADDPS Y12, Y0, Y0
	VADDPS Y13, Y1, Y1

qd1x16u4s_store:
	VMOVUPS Y0, 0(R8)
	VMOVUPS Y1, 32(R8)
	VZEROUPPER
	RET
