// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"
#include "funcdata.h"

DATA ·qdAVX512Mask0F(SB)/4, $0x0F0F0F0F
GLOBL ·qdAVX512Mask0F(SB), RODATA|NOPTR, $4

DATA ·qdAVX512Mask3F(SB)/4, $0x3F3F3F3F
GLOBL ·qdAVX512Mask3F(SB), RODATA|NOPTR, $4

DATA ·qdAVX512Mask30(SB)/4, $0x30303030
GLOBL ·qdAVX512Mask30(SB), RODATA|NOPTR, $4

// One K4 quad step for 6 rows x 32 columns (2 strips of 16 columns):
//   SI -> strip0 sub-block weights, DI -> strip1 sub-block weights
//   R8 -> qx rows 0..2 (stride R9), R10 -> qx rows 3..5 (stride R9)
//   Z12..Z23 -> int32 accumulators (6 rows x 2 strips)
//   VPDPBUSD operand order in Go Plan9 asm: VPDPBUSD src2_signed(qx), src1_unsigned(uw), dst_i32
#define QUAD_STEP_6x32(WOFF, XOFF) \
	VMOVDQU32 WOFF(SI), Z24; \
	VMOVDQU32 WOFF(DI), Z25; \
	VPBROADCASTD XOFF(R8), Z26; \
	VPBROADCASTD XOFF(R8)(R9*1), Z27; \
	VPBROADCASTD XOFF(R8)(R9*2), Z28; \
	VPBROADCASTD XOFF(R10), Z29; \
	VPBROADCASTD XOFF(R10)(R9*1), Z30; \
	VPBROADCASTD XOFF(R10)(R9*2), Z31; \
	VPDPBUSD Z26, Z24, Z12; \
	VPDPBUSD Z26, Z25, Z13; \
	VPDPBUSD Z27, Z24, Z14; \
	VPDPBUSD Z27, Z25, Z15; \
	VPDPBUSD Z28, Z24, Z16; \
	VPDPBUSD Z28, Z25, Z17; \
	VPDPBUSD Z29, Z24, Z18; \
	VPDPBUSD Z29, Z25, Z19; \
	VPDPBUSD Z30, Z24, Z20; \
	VPDPBUSD Z30, Z25, Z21; \
	VPDPBUSD Z31, Z24, Z22; \
	VPDPBUSD Z31, Z25, Z23

#define SCALE_ROW_32(ACCI0, ACCI1, ACCF0, ACCF1, DX0, DX1) \
	VBROADCASTSS DX0, Z28; \
	VBROADCASTSS DX1, Z29; \
	VMULPS Z28, ACCI0, ACCI0; \
	VMULPS Z28, ACCI1, ACCI1; \
	VFMADD231PS Z24, ACCI0, ACCF0; \
	VFMADD231PS Z25, ACCI1, ACCF1; \
	VFMADD231PS Z26, Z29, ACCF0; \
	VFMADD231PS Z27, Z29, ACCF1

// One packed uint4 quad-pair step (quads 2p and 2p+1) for 6 rows x 32 columns.
// Assumes Z31 = broadcast(0x0F0F0F0F). Uses Z24..Z30 as scratch.
#define QUAD_PAIR_STEP_6x32_U4(WOFF, XOFF) \
	VMOVDQU32 WOFF(SI), Z24; \
	VMOVDQU32 WOFF(DI), Z25; \
	VPANDD Z31, Z24, Z26; \
	VPANDD Z31, Z25, Z27; \
	VPBROADCASTD XOFF(R8), Z28; \
	VPBROADCASTD XOFF(R8)(R9*1), Z29; \
	VPBROADCASTD XOFF(R8)(R9*2), Z30; \
	VPDPBUSD Z28, Z26, Z12; \
	VPDPBUSD Z28, Z27, Z13; \
	VPDPBUSD Z29, Z26, Z14; \
	VPDPBUSD Z29, Z27, Z15; \
	VPDPBUSD Z30, Z26, Z16; \
	VPDPBUSD Z30, Z27, Z17; \
	VPBROADCASTD XOFF(R10), Z28; \
	VPBROADCASTD XOFF(R10)(R9*1), Z29; \
	VPBROADCASTD XOFF(R10)(R9*2), Z30; \
	VPDPBUSD Z28, Z26, Z18; \
	VPDPBUSD Z28, Z27, Z19; \
	VPDPBUSD Z29, Z26, Z20; \
	VPDPBUSD Z29, Z27, Z21; \
	VPDPBUSD Z30, Z26, Z22; \
	VPDPBUSD Z30, Z27, Z23; \
	VPSRLD $4, Z24, Z24; \
	VPSRLD $4, Z25, Z25; \
	VPANDD Z31, Z24, Z24; \
	VPANDD Z31, Z25, Z25; \
	VPBROADCASTD (XOFF+4)(R8), Z28; \
	VPBROADCASTD (XOFF+4)(R8)(R9*1), Z29; \
	VPBROADCASTD (XOFF+4)(R8)(R9*2), Z30; \
	VPDPBUSD Z28, Z24, Z12; \
	VPDPBUSD Z28, Z25, Z13; \
	VPDPBUSD Z29, Z24, Z14; \
	VPDPBUSD Z29, Z25, Z15; \
	VPDPBUSD Z30, Z24, Z16; \
	VPDPBUSD Z30, Z25, Z17; \
	VPBROADCASTD (XOFF+4)(R10), Z28; \
	VPBROADCASTD (XOFF+4)(R10)(R9*1), Z29; \
	VPBROADCASTD (XOFF+4)(R10)(R9*2), Z30; \
	VPDPBUSD Z28, Z24, Z18; \
	VPDPBUSD Z28, Z25, Z19; \
	VPDPBUSD Z29, Z24, Z20; \
	VPDPBUSD Z29, Z25, Z21; \
	VPDPBUSD Z30, Z24, Z22; \
	VPDPBUSD Z30, Z25, Z23

// One packed uint4 quad-pair step for 1 row x 32 columns with dual accumulators (Z12/Z13 even, Z14/Z15 odd)
// and non-temporal L1d prefetch 512 bytes ahead (bypasses L3 victim cache during memory-bound decode).
// Assumes Z31 = broadcast(0x0F0F0F0F).
#define QUAD_PAIR_STEP_1x32_U4(WOFF, XOFF) \
	PREFETCHNTA (WOFF+512)(SI); \
	PREFETCHNTA (WOFF+512)(DI); \
	VMOVDQU32 WOFF(SI), Z24; \
	VMOVDQU32 WOFF(DI), Z25; \
	VPANDD Z31, Z24, Z26; \
	VPANDD Z31, Z25, Z27; \
	VPSRLD $4, Z24, Z28; \
	VPSRLD $4, Z25, Z29; \
	VPANDD Z31, Z28, Z28; \
	VPANDD Z31, Z29, Z29; \
	VPBROADCASTD XOFF(R8), Z2; \
	VPBROADCASTD (XOFF+4)(R8), Z3; \
	VPDPBUSD Z2, Z26, Z12; \
	VPDPBUSD Z2, Z27, Z13; \
	VPDPBUSD Z3, Z28, Z14; \
	VPDPBUSD Z3, Z29, Z15

// One uint8 quad step for 1 row x 32 columns into given accumulator pair with non-temporal L1d prefetch.
#define QUAD_STEP_1x32(WOFF, XOFF, ACC0, ACC1) \
	PREFETCHNTA (WOFF+512)(SI); \
	PREFETCHNTA (WOFF+512)(DI); \
	VMOVDQU32 WOFF(SI), Z24; \
	VMOVDQU32 WOFF(DI), Z25; \
	VPBROADCASTD XOFF(R8), Z26; \
	VPDPBUSD Z26, Z24, ACC0; \
	VPDPBUSD Z26, Z25, ACC1

#define ZERO_I32_ACC_6x32 \
	VPXORD Z12, Z12, Z12; \
	VPXORD Z13, Z13, Z13; \
	VPXORD Z14, Z14, Z14; \
	VPXORD Z15, Z15, Z15; \
	VPXORD Z16, Z16, Z16; \
	VPXORD Z17, Z17, Z17; \
	VPXORD Z18, Z18, Z18; \
	VPXORD Z19, Z19, Z19; \
	VPXORD Z20, Z20, Z20; \
	VPXORD Z21, Z21, Z21; \
	VPXORD Z22, Z22, Z22; \
	VPXORD Z23, Z23, Z23

#define CVT_AND_SCALE_6x32_ROWS \
	VCVTDQ2PS Z12, Z12; \
	VCVTDQ2PS Z13, Z13; \
	VCVTDQ2PS Z14, Z14; \
	VCVTDQ2PS Z15, Z15; \
	VCVTDQ2PS Z16, Z16; \
	VCVTDQ2PS Z17, Z17; \
	VCVTDQ2PS Z18, Z18; \
	VCVTDQ2PS Z19, Z19; \
	VCVTDQ2PS Z20, Z20; \
	VCVTDQ2PS Z21, Z21; \
	VCVTDQ2PS Z22, Z22; \
	VCVTDQ2PS Z23, Z23; \
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11)); \
	SCALE_ROW_32(Z14, Z15, Z2, Z3, 0(R11)(R12*1), 4(R11)(R12*1)); \
	SCALE_ROW_32(Z16, Z17, Z4, Z5, 0(R11)(R12*2), 4(R11)(R12*2)); \
	SCALE_ROW_32(Z18, Z19, Z6, Z7, 0(R13), 4(R13)); \
	SCALE_ROW_32(Z20, Z21, Z8, Z9, 0(R13)(R12*1), 4(R13)(R12*1)); \
	SCALE_ROW_32(Z22, Z23, Z10, Z11, 0(R13)(R12*2), 4(R13)(R12*2))

// ============================================================================
// func quantizedPanelKernel6x32AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numSubBlocks int,         // +72(FP)
//     quadsPerSubBlk int,       // +80(FP)
//     numMBlocks int,           // +88(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32AVX512VNNIAsm(SB), NOSPLIT, $0-96
	MOVQ numMBlocks+88(FP), R15
	TESTQ R15, R15
	JLE qd6x32_done

qd6x32_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10                  // R10 = qxRow0 + 3*qxRowBytes

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13                 // R13 = dxRow0 + 3*dxRowBytes

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numSubBlocks+72(FP), CX
	MOVQ quadsPerSubBlk+80(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z10, Z10, Z10
	VXORPS Z11, Z11, Z11

	TESTQ CX, CX
	JLE qd6x32_epilogue

	PCALIGN $32
qd6x32_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	VPXORD Z16, Z16, Z16
	VPXORD Z17, Z17, Z17
	VPXORD Z18, Z18, Z18
	VPXORD Z19, Z19, Z19
	VPXORD Z20, Z20, Z20
	VPXORD Z21, Z21, Z21
	VPXORD Z22, Z22, Z22
	VPXORD Z23, Z23, Z23

	CMPQ DX, $8
	JEQ qd6x32_quads8
	CMPQ DX, $4
	JEQ qd6x32_quads4

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd6x32_scale

qd6x32_quad_loop:
	QUAD_STEP_6x32(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	ADDQ $4, R10
	DECQ AX
	JNZ qd6x32_quad_loop
	JMP qd6x32_scale

qd6x32_quads8:
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	QUAD_STEP_6x32(256, 16)
	QUAD_STEP_6x32(320, 20)
	QUAD_STEP_6x32(384, 24)
	QUAD_STEP_6x32(448, 28)
	ADDQ $512, SI
	ADDQ $512, DI
	ADDQ $32, R8
	ADDQ $32, R10
	JMP qd6x32_scale

qd6x32_quads4:
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $16, R8
	ADDQ $16, R10

qd6x32_scale:
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VMOVUPS 0(SI), Z24
	VCVTDQ2PS Z14, Z14
	VCVTDQ2PS Z15, Z15
	VMOVUPS 0(DI), Z25
	VCVTDQ2PS Z16, Z16
	VCVTDQ2PS Z17, Z17
	VMOVUPS 64(SI), Z26
	VCVTDQ2PS Z18, Z18
	VCVTDQ2PS Z19, Z19
	VMOVUPS 64(DI), Z27
	VCVTDQ2PS Z20, Z20
	VCVTDQ2PS Z21, Z21
	VCVTDQ2PS Z22, Z22
	VCVTDQ2PS Z23, Z23
	ADDQ $128, SI
	ADDQ $128, DI

	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	SCALE_ROW_32(Z14, Z15, Z2, Z3, 0(R11)(R12*1), 4(R11)(R12*1))
	SCALE_ROW_32(Z16, Z17, Z4, Z5, 0(R11)(R12*2), 4(R11)(R12*2))
	SCALE_ROW_32(Z18, Z19, Z6, Z7, 0(R13), 4(R13))
	SCALE_ROW_32(Z20, Z21, Z8, Z9, 0(R13)(R12*1), 4(R13)(R12*1))
	SCALE_ROW_32(Z22, Z23, Z10, Z11, 0(R13)(R12*2), 4(R13)(R12*2))

	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32_subblock_loop

qd6x32_epilogue:
	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32_done

	// Advance qxPtr, dxPairPtr, outPtr by 6 rows for the next M-block.
	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32_mblock_loop

qd6x32_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x32AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numSubBlocks int,         // +48(FP)
//     quadsPerSubBlk int,       // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32AVX512VNNIAsm(SB), NOSPLIT, $0-64
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numSubBlocks+48(FP), CX
	MOVQ quadsPerSubBlk+56(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32_epilogue

qd1x32_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x32_scale

qd1x32_quad_loop:
	VMOVDQU32 0(SI), Z24
	VMOVDQU32 0(DI), Z25
	VPBROADCASTD 0(R8), Z26
	VPDPBUSD Z26, Z24, Z12
	VPDPBUSD Z26, Z25, Z13
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x32_quad_loop

qd1x32_scale:
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VMOVUPS 0(SI), Z24
	VMOVUPS 0(DI), Z25
	VMOVUPS 64(SI), Z26
	VMOVUPS 64(DI), Z27
	ADDQ $128, SI
	ADDQ $128, DI

	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32_subblock_loop

qd1x32_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8

	TESTQ BX, BX
	JZ qd1x32_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1

qd1x32_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel6x32Uint4F16AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numSubBlocks int,         // +72(FP)
//     quadsPerSubBlk int,       // +80(FP)
//     numMBlocks int,           // +88(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32Uint4F16AVX512VNNIAsm(SB), NOSPLIT, $0-96
	MOVQ numMBlocks+88(FP), R15
	TESTQ R15, R15
	JLE qd6x32u4_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31

qd6x32u4_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numSubBlocks+72(FP), CX
	MOVQ quadsPerSubBlk+80(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z10, Z10, Z10
	VXORPS Z11, Z11, Z11

	TESTQ CX, CX
	JLE qd6x32u4_epilogue

	PCALIGN $32
qd6x32u4_subblock_loop:
	ZERO_I32_ACC_6x32

	CMPQ DX, $8
	JEQ qd6x32u4_quads8
	CMPQ DX, $4
	JEQ qd6x32u4_quads4

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd6x32u4_scale

qd6x32u4_quad_loop:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	ADDQ $8, R10
	DECQ AX
	JNZ qd6x32u4_quad_loop
	JMP qd6x32u4_scale

qd6x32u4_quads8:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	QUAD_PAIR_STEP_6x32_U4(128, 16)
	QUAD_PAIR_STEP_6x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	ADDQ $32, R10
	JMP qd6x32u4_scale

qd6x32u4_quads4:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8
	ADDQ $16, R10

qd6x32u4_scale:
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 0(DI), Z25
	VCVTPH2PS 32(SI), Z26
	VCVTPH2PS 32(DI), Z27
	ADDQ $64, SI
	ADDQ $64, DI
	CVT_AND_SCALE_6x32_ROWS

	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32u4_subblock_loop

qd6x32u4_epilogue:
	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32u4_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32u4_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32u4_done

	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32u4_mblock_loop

qd6x32u4_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x32Uint4F16AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numSubBlocks int,         // +48(FP)
//     quadsPerSubBlk int,       // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32Uint4F16AVX512VNNIAsm(SB), NOSPLIT, $0-64
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numSubBlocks+48(FP), CX
	MOVQ quadsPerSubBlk+56(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32u4_epilogue

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31

	PCALIGN $32
qd1x32u4_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15

	CMPQ DX, $8
	JEQ qd1x32u4_quads8
	CMPQ DX, $4
	JEQ qd1x32u4_quads4

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x32u4_scale

qd1x32u4_quad_loop:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x32u4_quad_loop
	JMP qd1x32u4_scale

qd1x32u4_quads8:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	QUAD_PAIR_STEP_1x32_U4(128, 16)
	QUAD_PAIR_STEP_1x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	JMP qd1x32u4_scale

qd1x32u4_quads4:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8

qd1x32u4_scale:
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 0(DI), Z25
	VCVTPH2PS 32(SI), Z26
	VCVTPH2PS 32(DI), Z27
	ADDQ $64, SI
	ADDQ $64, DI

	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32u4_subblock_loop

qd1x32u4_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8

	TESTQ BX, BX
	JZ qd1x32u4_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1

qd1x32u4_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel6x32Uint8F16AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numSubBlocks int,         // +72(FP)
//     quadsPerSubBlk int,       // +80(FP)
//     numMBlocks int,           // +88(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32Uint8F16AVX512VNNIAsm(SB), NOSPLIT, $0-96
	MOVQ numMBlocks+88(FP), R15
	TESTQ R15, R15
	JLE qd6x32u8f16_done

qd6x32u8f16_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numSubBlocks+72(FP), CX
	MOVQ quadsPerSubBlk+80(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z10, Z10, Z10
	VXORPS Z11, Z11, Z11

	TESTQ CX, CX
	JLE qd6x32u8f16_epilogue

	PCALIGN $32
qd6x32u8f16_subblock_loop:
	ZERO_I32_ACC_6x32

	CMPQ DX, $8
	JEQ qd6x32u8f16_quads8
	CMPQ DX, $4
	JEQ qd6x32u8f16_quads4

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd6x32u8f16_scale

qd6x32u8f16_quad_loop:
	QUAD_STEP_6x32(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	ADDQ $4, R10
	DECQ AX
	JNZ qd6x32u8f16_quad_loop
	JMP qd6x32u8f16_scale

qd6x32u8f16_quads8:
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	QUAD_STEP_6x32(256, 16)
	QUAD_STEP_6x32(320, 20)
	QUAD_STEP_6x32(384, 24)
	QUAD_STEP_6x32(448, 28)
	ADDQ $512, SI
	ADDQ $512, DI
	ADDQ $32, R8
	ADDQ $32, R10
	JMP qd6x32u8f16_scale

qd6x32u8f16_quads4:
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $16, R8
	ADDQ $16, R10

qd6x32u8f16_scale:
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 0(DI), Z25
	VCVTPH2PS 32(SI), Z26
	VCVTPH2PS 32(DI), Z27
	ADDQ $64, SI
	ADDQ $64, DI
	CVT_AND_SCALE_6x32_ROWS

	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32u8f16_subblock_loop

qd6x32u8f16_epilogue:
	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32u8f16_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32u8f16_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32u8f16_done

	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32u8f16_mblock_loop

qd6x32u8f16_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x32Uint8F16AVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numSubBlocks int,         // +48(FP)
//     quadsPerSubBlk int,       // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32Uint8F16AVX512VNNIAsm(SB), NOSPLIT, $0-64
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numSubBlocks+48(FP), CX
	MOVQ quadsPerSubBlk+56(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32u8f16_epilogue

	PCALIGN $32
qd1x32u8f16_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15

	CMPQ DX, $8
	JEQ qd1x32u8f16_quads8
	CMPQ DX, $4
	JEQ qd1x32u8f16_quads4

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x32u8f16_scale

qd1x32u8f16_quad_loop:
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x32u8f16_quad_loop
	JMP qd1x32u8f16_scale

qd1x32u8f16_quads8:
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	QUAD_STEP_1x32(64, 4, Z14, Z15)
	QUAD_STEP_1x32(128, 8, Z12, Z13)
	QUAD_STEP_1x32(192, 12, Z14, Z15)
	QUAD_STEP_1x32(256, 16, Z12, Z13)
	QUAD_STEP_1x32(320, 20, Z14, Z15)
	QUAD_STEP_1x32(384, 24, Z12, Z13)
	QUAD_STEP_1x32(448, 28, Z14, Z15)
	ADDQ $512, SI
	ADDQ $512, DI
	ADDQ $32, R8
	JMP qd1x32u8f16_scale

qd1x32u8f16_quads4:
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	QUAD_STEP_1x32(64, 4, Z14, Z15)
	QUAD_STEP_1x32(128, 8, Z12, Z13)
	QUAD_STEP_1x32(192, 12, Z14, Z15)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $16, R8

qd1x32u8f16_scale:
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 0(DI), Z25
	VCVTPH2PS 32(SI), Z26
	VCVTPH2PS 32(DI), Z27
	ADDQ $64, SI
	ADDQ $64, DI

	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))

	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32u8f16_subblock_loop

qd1x32u8f16_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8

	TESTQ BX, BX
	JZ qd1x32u8f16_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1

qd1x32u8f16_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel6x32Uint8F16SymAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numPairs int,             // +72(FP)
//     quadsPerSubBlk int,       // +80(FP)
//     numMBlocks int,           // +88(FP)
//     symOffset float32,        // +96(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32Uint8F16SymAVX512VNNIAsm(SB), NOSPLIT, $0-100
	MOVQ numMBlocks+88(FP), R15
	TESTQ R15, R15
	JLE qd6x32sym_done

qd6x32sym_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numPairs+72(FP), CX
	MOVQ quadsPerSubBlk+80(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z10, Z10, Z10
	VXORPS Z11, Z11, Z11

	TESTQ CX, CX
	JLE qd6x32sym_epilogue

	CMPQ DX, $8
	JEQ qd6x32sym_pair8_loop
	CMPQ DX, $4
	JEQ qd6x32sym_pair4_loop

	MOVQ DX, BX
	SHLQ $6, BX                   // BX = quads * 64 (wBytes)

	PCALIGN $32
qd6x32sym_gen_loop:
	// Sub-block 0 of pair
	ZERO_I32_ACC_6x32
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd6x32sym_gen_scale0
qd6x32sym_gen_q0:
	QUAD_STEP_6x32(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	ADDQ $4, R10
	DECQ AX
	JNZ qd6x32sym_gen_q0
qd6x32sym_gen_scale0:
	VCVTPH2PS 0(SI)(BX*1), Z24
	VCVTPH2PS 0(DI)(BX*1), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13

	// Sub-block 1 of pair
	ZERO_I32_ACC_6x32
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd6x32sym_gen_scale1
qd6x32sym_gen_q1:
	QUAD_STEP_6x32(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	ADDQ $4, R10
	DECQ AX
	JNZ qd6x32sym_gen_q1
qd6x32sym_gen_scale1:
	VCVTPH2PS 32(SI), Z24
	VCVTPH2PS 32(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	ADDQ $64, SI
	ADDQ $64, DI
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32sym_gen_loop
	JMP qd6x32sym_epilogue

	PCALIGN $32
qd6x32sym_pair8_loop:
	ZERO_I32_ACC_6x32
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	QUAD_STEP_6x32(256, 16)
	QUAD_STEP_6x32(320, 20)
	QUAD_STEP_6x32(384, 24)
	QUAD_STEP_6x32(448, 28)
	ADDQ $32, R8
	ADDQ $32, R10
	VCVTPH2PS 1024(SI), Z24
	VCVTPH2PS 1024(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13

	ZERO_I32_ACC_6x32
	QUAD_STEP_6x32(512, 0)
	QUAD_STEP_6x32(576, 4)
	QUAD_STEP_6x32(640, 8)
	QUAD_STEP_6x32(704, 12)
	QUAD_STEP_6x32(768, 16)
	QUAD_STEP_6x32(832, 20)
	QUAD_STEP_6x32(896, 24)
	QUAD_STEP_6x32(960, 28)
	ADDQ $32, R8
	ADDQ $32, R10
	VCVTPH2PS 1056(SI), Z24
	VCVTPH2PS 1056(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	ADDQ $1088, SI
	ADDQ $1088, DI
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32sym_pair8_loop
	JMP qd6x32sym_epilogue

	PCALIGN $32
qd6x32sym_pair4_loop:
	ZERO_I32_ACC_6x32
	QUAD_STEP_6x32(0, 0)
	QUAD_STEP_6x32(64, 4)
	QUAD_STEP_6x32(128, 8)
	QUAD_STEP_6x32(192, 12)
	ADDQ $16, R8
	ADDQ $16, R10
	VCVTPH2PS 512(SI), Z24
	VCVTPH2PS 512(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13

	ZERO_I32_ACC_6x32
	QUAD_STEP_6x32(256, 0)
	QUAD_STEP_6x32(320, 4)
	QUAD_STEP_6x32(384, 8)
	QUAD_STEP_6x32(448, 12)
	ADDQ $16, R8
	ADDQ $16, R10
	VCVTPH2PS 544(SI), Z24
	VCVTPH2PS 544(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	ADDQ $576, SI
	ADDQ $576, DI
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13
	DECQ CX
	JNZ qd6x32sym_pair4_loop

qd6x32sym_epilogue:
	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32sym_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32sym_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32sym_done

	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32sym_mblock_loop

qd6x32sym_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x32Uint8F16SymAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numPairs int,             // +48(FP)
//     quadsPerSubBlk int,       // +56(FP)
//     symOffset float32,        // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32Uint8F16SymAVX512VNNIAsm(SB), NOSPLIT, $0-68
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numPairs+48(FP), CX
	MOVQ quadsPerSubBlk+56(FP), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32sym_epilogue

	VBROADCASTSS symOffset+64(FP), Z31

	CMPQ DX, $8
	JEQ qd1x32sym_pair8_loop
	CMPQ DX, $4
	JEQ qd1x32sym_pair4_loop

	MOVQ DX, BX
	SHLQ $6, BX                   // BX = quads * 64

	PCALIGN $32
qd1x32sym_gen_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x32sym_gen_scale0
qd1x32sym_gen_q0:
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x32sym_gen_q0
qd1x32sym_gen_scale0:
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 0(SI)(BX*1), Z24
	VCVTPH2PS 0(DI)(BX*1), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x32sym_gen_scale1
qd1x32sym_gen_q1:
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x32sym_gen_q1
qd1x32sym_gen_scale1:
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 32(SI), Z24
	VCVTPH2PS 32(DI), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	ADDQ $64, SI
	ADDQ $64, DI
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32sym_gen_loop
	JMP qd1x32sym_epilogue

	PCALIGN $32
qd1x32sym_pair8_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	QUAD_STEP_1x32(64, 4, Z14, Z15)
	QUAD_STEP_1x32(128, 8, Z12, Z13)
	QUAD_STEP_1x32(192, 12, Z14, Z15)
	QUAD_STEP_1x32(256, 16, Z12, Z13)
	QUAD_STEP_1x32(320, 20, Z14, Z15)
	QUAD_STEP_1x32(384, 24, Z12, Z13)
	QUAD_STEP_1x32(448, 28, Z14, Z15)
	ADDQ $32, R8
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 1024(SI), Z24
	VCVTPH2PS 1024(DI), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	QUAD_STEP_1x32(512, 0, Z12, Z13)
	QUAD_STEP_1x32(576, 4, Z14, Z15)
	QUAD_STEP_1x32(640, 8, Z12, Z13)
	QUAD_STEP_1x32(704, 12, Z14, Z15)
	QUAD_STEP_1x32(768, 16, Z12, Z13)
	QUAD_STEP_1x32(832, 20, Z14, Z15)
	QUAD_STEP_1x32(896, 24, Z12, Z13)
	QUAD_STEP_1x32(960, 28, Z14, Z15)
	ADDQ $32, R8
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 1056(SI), Z24
	VCVTPH2PS 1056(DI), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	ADDQ $1088, SI
	ADDQ $1088, DI
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32sym_pair8_loop
	JMP qd1x32sym_epilogue

	PCALIGN $32
qd1x32sym_pair4_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	QUAD_STEP_1x32(0, 0, Z12, Z13)
	QUAD_STEP_1x32(64, 4, Z14, Z15)
	QUAD_STEP_1x32(128, 8, Z12, Z13)
	QUAD_STEP_1x32(192, 12, Z14, Z15)
	ADDQ $16, R8
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 512(SI), Z24
	VCVTPH2PS 512(DI), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	QUAD_STEP_1x32(256, 0, Z12, Z13)
	QUAD_STEP_1x32(320, 4, Z14, Z15)
	QUAD_STEP_1x32(384, 8, Z12, Z13)
	QUAD_STEP_1x32(448, 12, Z14, Z15)
	ADDQ $16, R8
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 544(SI), Z24
	VCVTPH2PS 544(DI), Z25
	VMULPS Z31, Z24, Z26
	VMULPS Z31, Z25, Z27
	ADDQ $576, SI
	ADDQ $576, DI
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x32sym_pair4_loop

qd1x32sym_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8

	TESTQ BX, BX
	JZ qd1x32sym_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1

qd1x32sym_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// Reduce 4 ZMM int32 vectors (ZA..ZD, with low-256 aliases YA..YD) to 4 horizontal sums,
// convert to float32, multiply by broadcasted scale X_D4 = [d, d, d, d], and
// write 4 interleaved (d, d*sumQ) float32 pairs (32 bytes) to DOFF(DX).
// Clobbers: Y16..Y19, X16..X19, X22..X24.
#define STORE_4_SUBBLOCK_DX(ZA, YA, ZB, YB, ZC, YC, ZD, YD, X_D4, DOFF) \
	VEXTRACTI32X8 $1, ZA, Y16; \
	VPADDD Y16, YA, Y16; \
	VEXTRACTI32X4 $1, Y16, X22; \
	VPADDD X22, X16, X16; \
	VEXTRACTI32X8 $1, ZB, Y17; \
	VPADDD Y17, YB, Y17; \
	VEXTRACTI32X4 $1, Y17, X22; \
	VPADDD X22, X17, X17; \
	VEXTRACTI32X8 $1, ZC, Y18; \
	VPADDD Y18, YC, Y18; \
	VEXTRACTI32X4 $1, Y18, X22; \
	VPADDD X22, X18, X18; \
	VEXTRACTI32X8 $1, ZD, Y19; \
	VPADDD Y19, YD, Y19; \
	VEXTRACTI32X4 $1, Y19, X22; \
	VPADDD X22, X19, X19; \
	VPUNPCKLDQ X17, X16, X22; \
	VPUNPCKHDQ X17, X16, X23; \
	VPADDD X23, X22, X22; \
	VPUNPCKLDQ X19, X18, X23; \
	VPUNPCKHDQ X19, X18, X24; \
	VPADDD X24, X23, X23; \
	VPUNPCKLQDQ X23, X22, X16; \
	VPUNPCKHQDQ X23, X22, X17; \
	VPADDD X17, X16, X16; \
	VCVTDQ2PS X16, X16; \
	VMULPS X_D4, X16, X16; \
	VUNPCKLPS X16, X_D4, X17; \
	VUNPCKHPS X16, X_D4, X18; \
	VMOVUPS X17, (DOFF)(DX); \
	VMOVUPS X18, (DOFF+16)(DX)

// ============================================================================
// func quantizeGGMLQ8_0RowsAVX512Asm(
//     xPtr unsafe.Pointer,  // +0(FP)
//     qxPtr unsafe.Pointer, // +8(FP)
//     dxPtr unsafe.Pointer, // +16(FP)
//     numBlocks int,        // +24(FP)
// )
// ============================================================================
TEXT ·quantizeGGMLQ8_0RowsAVX512Asm(SB), NOSPLIT, $0-32
	MOVQ xPtr+0(FP), SI
	MOVQ qxPtr+8(FP), DI
	MOVQ dxPtr+16(FP), DX
	MOVQ numBlocks+24(FP), CX

	TESTQ CX, CX
	JLE q80_avx512_done

	MOVL $0x7FFFFFFF, AX
	VPBROADCASTD AX, Z28          // Z28 = abs mask
	MOVL $-127, AX
	VPBROADCASTD AX, Z29          // Z29 = int32(-127)
	MOVL $127, AX
	VPBROADCASTD AX, Z30          // Z30 = int32(127)
	MOVL $0x3F800000, AX
	VMOVD AX, X27                 // X27 = 1.0f
	MOVL $0x42FE0000, AX
	VMOVD AX, X26                 // X26 = 127.0f
	VDIVSS X26, X27, X31          // X31 = float32(1.0 / 127.0)

	PCALIGN $32
q80_avx512_loop:
	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VPANDD Z28, Z0, Z2
	VPANDD Z28, Z1, Z3
	VMAXPS Z3, Z2, Z2

	VEXTRACTF32X8 $1, Z2, Y3
	VMAXPS Y3, Y2, Y2
	VEXTRACTF128 $1, Y2, X3
	VMAXPS X3, X2, X2
	VSHUFPS $0x4E, X2, X2, X3
	VMAXPS X3, X2, X2
	VSHUFPS $0xB1, X2, X2, X3
	VMAXSS X3, X2, X2

	VXORPS X4, X4, X4
	VUCOMISS X4, X2
	JBE q80_avx512_zero

	VMULSS X31, X2, X2
	VCVTPS2PH $0, X2, X2
	VCVTPH2PS X2, X2
	VUCOMISS X4, X2
	JBE q80_avx512_zero

	VDIVSS X2, X27, X3
	VBROADCASTSS X3, Z3
	VMULPS Z3, Z0, Z0
	VMULPS Z3, Z1, Z1
	VCVTPS2DQ Z0, Z0
	VCVTPS2DQ Z1, Z1
	VPMAXSD Z29, Z0, Z0
	VPMAXSD Z29, Z1, Z1
	VPMINSD Z30, Z0, Z0
	VPMINSD Z30, Z1, Z1

	VPMOVSDB Z0, 0(DI)
	VPMOVSDB Z1, 16(DI)

	VPADDD Z1, Z0, Z4
	VEXTRACTI32X8 $1, Z4, Y5
	VPADDD Y5, Y4, Y4
	VEXTRACTI128 $1, Y4, X5
	VPADDD X5, X4, X4
	VPSHUFD $0x4E, X4, X5
	VPADDD X5, X4, X4
	VPSHUFD $0xB1, X4, X5
	VPADDD X5, X4, X4

	VCVTDQ2PS X4, X4
	VMULSS X2, X4, X4
	VUNPCKLPS X4, X2, X2
	VMOVQ X2, 0(DX)

	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $8, DX
	DECQ CX
	JNZ q80_avx512_loop

q80_avx512_done:
	VZEROUPPER
	RET

q80_avx512_zero:
	VPXORD Y4, Y4, Y4
	VMOVDQU Y4, 0(DI)
	MOVQ $0, 0(DX)
	ADDQ $128, SI
	ADDQ $32, DI
	ADDQ $8, DX
	DECQ CX
	JNZ q80_avx512_loop
	VZEROUPPER
	RET

// ============================================================================
// func quantizeGGMLQ8_KRowsAVX512Asm(
//     xPtr unsafe.Pointer,  // +0(FP)
//     qxPtr unsafe.Pointer, // +8(FP)
//     dxPtr unsafe.Pointer, // +16(FP)
//     numSuperBlocks int,   // +24(FP)
//     subBlockSize int,     // +32(FP)
// )
// ============================================================================
TEXT ·quantizeGGMLQ8_KRowsAVX512Asm(SB), NOSPLIT, $0-40
	MOVQ xPtr+0(FP), SI
	MOVQ qxPtr+8(FP), DI
	MOVQ dxPtr+16(FP), DX
	MOVQ numSuperBlocks+24(FP), CX
	MOVQ subBlockSize+32(FP), R8

	TESTQ CX, CX
	JLE q8k_avx512_done

	MOVL $0x7FFFFFFF, AX
	VPBROADCASTD AX, Z28          // Z28 = abs mask
	MOVL $-127, AX
	VPBROADCASTD AX, Z29          // Z29 = int32(-127)
	MOVL $127, AX
	VPBROADCASTD AX, Z30          // Z30 = int32(127)
	MOVL $0x3F800000, AX
	VMOVD AX, X27                 // X27 = 1.0f
	MOVL $0x42FE0000, AX
	VMOVD AX, X26                 // X26 = 127.0f
	VDIVSS X26, X27, X31          // X31 = float32(1.0 / 127.0)

	PCALIGN $32
q8k_avx512_loop:
	// Load all 256 floats (1024 bytes) into Z0..Z15 so they stay in registers.
	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VMOVUPS 128(SI), Z2
	VMOVUPS 192(SI), Z3
	VMOVUPS 256(SI), Z4
	VMOVUPS 320(SI), Z5
	VMOVUPS 384(SI), Z6
	VMOVUPS 448(SI), Z7
	VMOVUPS 512(SI), Z8
	VMOVUPS 576(SI), Z9
	VMOVUPS 640(SI), Z10
	VMOVUPS 704(SI), Z11
	VMOVUPS 768(SI), Z12
	VMOVUPS 832(SI), Z13
	VMOVUPS 896(SI), Z14
	VMOVUPS 960(SI), Z15

	VPANDD Z28, Z0, Z16
	VPANDD Z28, Z1, Z17
	VPANDD Z28, Z2, Z18
	VPANDD Z28, Z3, Z19
	VPANDD Z28, Z4, Z20
	VMAXPS Z20, Z16, Z16
	VPANDD Z28, Z5, Z21
	VMAXPS Z21, Z17, Z17
	VPANDD Z28, Z6, Z22
	VMAXPS Z22, Z18, Z18
	VPANDD Z28, Z7, Z23
	VMAXPS Z23, Z19, Z19

	VPANDD Z28, Z8, Z20
	VMAXPS Z20, Z16, Z16
	VPANDD Z28, Z9, Z21
	VMAXPS Z21, Z17, Z17
	VPANDD Z28, Z10, Z22
	VMAXPS Z22, Z18, Z18
	VPANDD Z28, Z11, Z23
	VMAXPS Z23, Z19, Z19

	VPANDD Z28, Z12, Z20
	VMAXPS Z20, Z16, Z16
	VPANDD Z28, Z13, Z21
	VMAXPS Z21, Z17, Z17
	VPANDD Z28, Z14, Z22
	VMAXPS Z22, Z18, Z18
	VPANDD Z28, Z15, Z23
	VMAXPS Z23, Z19, Z19

	VMAXPS Z17, Z16, Z16
	VMAXPS Z19, Z18, Z18
	VMAXPS Z18, Z16, Z16

	VEXTRACTF32X8 $1, Z16, Y17
	VMAXPS Y17, Y16, Y16
	VEXTRACTF32X4 $1, Y16, X17
	VMAXPS X17, X16, X16
	VSHUFPS $0x4E, X16, X16, X17
	VMAXPS X17, X16, X16
	VSHUFPS $0xB1, X16, X16, X17
	VMAXSS X17, X16, X16          // X16[0] = maxAbs

	VXORPS X17, X17, X17
	VUCOMISS X17, X16
	JBE q8k_avx512_zero

	VMULSS X31, X16, X20
	VBROADCASTSS X20, X20         // X20 = [d, d, d, d]
	VDIVSS X16, X26, X21
	VBROADCASTSS X21, Z21         // Z21 = broadcast(127.0 / maxAbs)

	VMULPS Z21, Z0, Z0;   VCVTPS2DQ Z0, Z0;   VPMAXSD Z29, Z0, Z0;   VPMINSD Z30, Z0, Z0;   VPMOVSDB Z0, 0(DI)
	VMULPS Z21, Z1, Z1;   VCVTPS2DQ Z1, Z1;   VPMAXSD Z29, Z1, Z1;   VPMINSD Z30, Z1, Z1;   VPMOVSDB Z1, 16(DI)
	VMULPS Z21, Z2, Z2;   VCVTPS2DQ Z2, Z2;   VPMAXSD Z29, Z2, Z2;   VPMINSD Z30, Z2, Z2;   VPMOVSDB Z2, 32(DI)
	VMULPS Z21, Z3, Z3;   VCVTPS2DQ Z3, Z3;   VPMAXSD Z29, Z3, Z3;   VPMINSD Z30, Z3, Z3;   VPMOVSDB Z3, 48(DI)
	VMULPS Z21, Z4, Z4;   VCVTPS2DQ Z4, Z4;   VPMAXSD Z29, Z4, Z4;   VPMINSD Z30, Z4, Z4;   VPMOVSDB Z4, 64(DI)
	VMULPS Z21, Z5, Z5;   VCVTPS2DQ Z5, Z5;   VPMAXSD Z29, Z5, Z5;   VPMINSD Z30, Z5, Z5;   VPMOVSDB Z5, 80(DI)
	VMULPS Z21, Z6, Z6;   VCVTPS2DQ Z6, Z6;   VPMAXSD Z29, Z6, Z6;   VPMINSD Z30, Z6, Z6;   VPMOVSDB Z6, 96(DI)
	VMULPS Z21, Z7, Z7;   VCVTPS2DQ Z7, Z7;   VPMAXSD Z29, Z7, Z7;   VPMINSD Z30, Z7, Z7;   VPMOVSDB Z7, 112(DI)
	VMULPS Z21, Z8, Z8;   VCVTPS2DQ Z8, Z8;   VPMAXSD Z29, Z8, Z8;   VPMINSD Z30, Z8, Z8;   VPMOVSDB Z8, 128(DI)
	VMULPS Z21, Z9, Z9;   VCVTPS2DQ Z9, Z9;   VPMAXSD Z29, Z9, Z9;   VPMINSD Z30, Z9, Z9;   VPMOVSDB Z9, 144(DI)
	VMULPS Z21, Z10, Z10; VCVTPS2DQ Z10, Z10; VPMAXSD Z29, Z10, Z10; VPMINSD Z30, Z10, Z10; VPMOVSDB Z10, 160(DI)
	VMULPS Z21, Z11, Z11; VCVTPS2DQ Z11, Z11; VPMAXSD Z29, Z11, Z11; VPMINSD Z30, Z11, Z11; VPMOVSDB Z11, 176(DI)
	VMULPS Z21, Z12, Z12; VCVTPS2DQ Z12, Z12; VPMAXSD Z29, Z12, Z12; VPMINSD Z30, Z12, Z12; VPMOVSDB Z12, 192(DI)
	VMULPS Z21, Z13, Z13; VCVTPS2DQ Z13, Z13; VPMAXSD Z29, Z13, Z13; VPMINSD Z30, Z13, Z13; VPMOVSDB Z13, 208(DI)
	VMULPS Z21, Z14, Z14; VCVTPS2DQ Z14, Z14; VPMAXSD Z29, Z14, Z14; VPMINSD Z30, Z14, Z14; VPMOVSDB Z14, 224(DI)
	VMULPS Z21, Z15, Z15; VCVTPS2DQ Z15, Z15; VPMAXSD Z29, Z15, Z15; VPMINSD Z30, Z15, Z15; VPMOVSDB Z15, 240(DI)

	CMPQ R8, $16
	JE q8k_avx512_sub16

	// subBlockSize == 32: 8 sub-blocks (pair adjacent ZMMs).
	VPADDD Z1, Z0, Z0
	VPADDD Z3, Z2, Z2
	VPADDD Z5, Z4, Z4
	VPADDD Z7, Z6, Z6
	STORE_4_SUBBLOCK_DX(Z0, Y0, Z2, Y2, Z4, Y4, Z6, Y6, X20, 0)

	VPADDD Z9, Z8, Z8
	VPADDD Z11, Z10, Z10
	VPADDD Z13, Z12, Z12
	VPADDD Z15, Z14, Z14
	STORE_4_SUBBLOCK_DX(Z8, Y8, Z10, Y10, Z12, Y12, Z14, Y14, X20, 32)

	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $64, DX
	DECQ CX
	JNZ q8k_avx512_loop
	VZEROUPPER
	RET

q8k_avx512_sub16:
	// subBlockSize == 16: 16 sub-blocks (1 ZMM each).
	STORE_4_SUBBLOCK_DX(Z0, Y0, Z1, Y1, Z2, Y2, Z3, Y3, X20, 0)
	STORE_4_SUBBLOCK_DX(Z4, Y4, Z5, Y5, Z6, Y6, Z7, Y7, X20, 32)
	STORE_4_SUBBLOCK_DX(Z8, Y8, Z9, Y9, Z10, Y10, Z11, Y11, X20, 64)
	STORE_4_SUBBLOCK_DX(Z12, Y12, Z13, Y13, Z14, Y14, Z15, Y15, X20, 96)

	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $128, DX
	DECQ CX
	JNZ q8k_avx512_loop

q8k_avx512_done:
	VZEROUPPER
	RET

q8k_avx512_zero:
	VPXORD Z16, Z16, Z16
	VMOVDQU32 Z16, 0(DI)
	VMOVDQU32 Z16, 64(DI)
	VMOVDQU32 Z16, 128(DI)
	VMOVDQU32 Z16, 192(DI)
	VMOVUPS Z16, 0(DX)
	CMPQ R8, $16
	JE q8k_avx512_zero16
	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $64, DX
	DECQ CX
	JNZ q8k_avx512_loop
	VZEROUPPER
	RET

q8k_avx512_zero16:
	VMOVUPS Z16, 64(DX)
	ADDQ $1024, SI
	ADDQ $256, DI
	ADDQ $128, DX
	DECQ CX
	JNZ q8k_avx512_loop
	VZEROUPPER
	RET

// ============================================================================
// QuantizedPanelQ4K AVX-512 VNNI kernels (2304 B / 16-col x 256-K super-block)
// ============================================================================
//
// Super-block integer-accumulation 6x32 Q4_K kernel:
//   Stack frame (1280 B, NO_LOCAL_POINTERS):
//     0..767(SP)    : accF[12] (6 rows x 2 strips float32 accumulators, touched 1x per 256-K)
//     768..895(SP)  : sc0[8]   (8 unpacked 6-bit uint8 scales for strip0, 16 B each)
//     896..1023(SP) : sc1[8]   (8 unpacked 6-bit uint8 scales for strip1, 16 B each)
//     1024..1151(SP): m0[8]    (8 unpacked 6-bit uint8 mins for strip0, 16 B each)
//     1152..1279(SP): m1[8]    (8 unpacked 6-bit uint8 mins for strip1, 16 B each)
//
// Each 256-K super-block bulk-unpacks all 8 scales/mins once, accumulates
// sum_{s=0..7} sc[s]*dot[s] purely in int32 (Z0..Z11, max ~3.07e7 << 2^31),
// and applies VCVTPH2PS(d/dmin), VCVTDQ2PS(sumScDot), and dx scaling ONCE per 256-K.

#define Q4K_SUBBLOCK_FIRST_6x32 \
	PREFETCHNTA 1536(SI); \
	PREFETCHNTA 1536(DI); \
	PREFETCHNTA 1600(SI); \
	PREFETCHNTA 1600(DI); \
	PREFETCHNTA 1664(SI); \
	PREFETCHNTA 1664(DI); \
	PREFETCHNTA 1728(SI); \
	PREFETCHNTA 1728(DI); \
	ZERO_I32_ACC_6x32; \
	QUAD_PAIR_STEP_6x32_U4(0, 0); \
	QUAD_PAIR_STEP_6x32_U4(64, 8); \
	QUAD_PAIR_STEP_6x32_U4(128, 16); \
	QUAD_PAIR_STEP_6x32_U4(192, 24); \
	ADDQ $256, SI; \
	ADDQ $256, DI; \
	ADDQ $32, R8; \
	ADDQ $32, R10; \
	VPMOVZXBD 768(SP), Z24; \
	VPMOVZXBD 896(SP), Z25; \
	VPMULLD Z24, Z12, Z0; \
	VPMULLD Z25, Z13, Z1; \
	VPMULLD Z24, Z14, Z2; \
	VPMULLD Z25, Z15, Z3; \
	VPMULLD Z24, Z16, Z4; \
	VPMULLD Z25, Z17, Z5; \
	VPMULLD Z24, Z18, Z6; \
	VPMULLD Z25, Z19, Z7; \
	VPMULLD Z24, Z20, Z8; \
	VPMULLD Z25, Z21, Z9; \
	VPMULLD Z24, Z22, Z10; \
	VPMULLD Z25, Z23, Z11

#define Q4K_SUBBLOCK_ACC_6x32(S_IDX) \
	PREFETCHNTA 1536(SI); \
	PREFETCHNTA 1536(DI); \
	PREFETCHNTA 1600(SI); \
	PREFETCHNTA 1600(DI); \
	PREFETCHNTA 1664(SI); \
	PREFETCHNTA 1664(DI); \
	PREFETCHNTA 1728(SI); \
	PREFETCHNTA 1728(DI); \
	ZERO_I32_ACC_6x32; \
	QUAD_PAIR_STEP_6x32_U4(0, 0); \
	QUAD_PAIR_STEP_6x32_U4(64, 8); \
	QUAD_PAIR_STEP_6x32_U4(128, 16); \
	QUAD_PAIR_STEP_6x32_U4(192, 24); \
	ADDQ $256, SI; \
	ADDQ $256, DI; \
	ADDQ $32, R8; \
	ADDQ $32, R10; \
	VPMOVZXBD (768+(S_IDX)*16)(SP), Z24; \
	VPMOVZXBD (896+(S_IDX)*16)(SP), Z25; \
	VPMULLD Z24, Z12, Z12; VPADDD Z12, Z0, Z0; \
	VPMULLD Z25, Z13, Z13; VPADDD Z13, Z1, Z1; \
	VPMULLD Z24, Z14, Z14; VPADDD Z14, Z2, Z2; \
	VPMULLD Z25, Z15, Z15; VPADDD Z15, Z3, Z3; \
	VPMULLD Z24, Z16, Z16; VPADDD Z16, Z4, Z4; \
	VPMULLD Z25, Z17, Z17; VPADDD Z17, Z5, Z5; \
	VPMULLD Z24, Z18, Z18; VPADDD Z18, Z6, Z6; \
	VPMULLD Z25, Z19, Z19; VPADDD Z19, Z7, Z7; \
	VPMULLD Z24, Z20, Z20; VPADDD Z20, Z8, Z8; \
	VPMULLD Z25, Z21, Z21; VPADDD Z21, Z9, Z9; \
	VPMULLD Z24, Z22, Z22; VPADDD Z22, Z10, Z10; \
	VPMULLD Z25, Z23, Z23; VPADDD Z23, Z11, Z11

#define Q4K_MIN_STEP_6x32(S_IDX, DXSUM_OFF, OP) \
	VPMOVZXBD (1024+(S_IDX)*16)(SP), Z24; \
	VPMOVZXBD (1152+(S_IDX)*16)(SP), Z25; \
	VCVTDQ2PS Z24, Z24; \
	VCVTDQ2PS Z25, Z25; \
	VBROADCASTSS DXSUM_OFF(R11), Z26; \
	VBROADCASTSS DXSUM_OFF(R11)(R12*1), Z27; \
	VBROADCASTSS DXSUM_OFF(R11)(R12*2), Z28; \
	VBROADCASTSS DXSUM_OFF(R13), Z29; \
	VBROADCASTSS DXSUM_OFF(R13)(R12*1), Z30; \
	OP Z24, Z26, Z0; \
	OP Z25, Z26, Z1; \
	OP Z24, Z27, Z2; \
	OP Z25, Z27, Z3; \
	OP Z24, Z28, Z4; \
	OP Z25, Z28, Z5; \
	OP Z24, Z29, Z6; \
	OP Z25, Z29, Z7; \
	OP Z24, Z30, Z8; \
	OP Z25, Z30, Z9; \
	VBROADCASTSS DXSUM_OFF(R13)(R12*2), Z26; \
	OP Z24, Z26, Z10; \
	OP Z25, Z26, Z11

// ============================================================================
// func quantizedPanelKernel6x32Q4KAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numSuperBlocks int,       // +72(FP)
//     numMBlocks int,           // +80(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32Q4KAVX512VNNIAsm(SB), $1280-88
	NO_LOCAL_POINTERS
	MOVQ numMBlocks+80(FP), R15
	TESTQ R15, R15
	JLE qd6x32q4k_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31

qd6x32q4k_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numSuperBlocks+72(FP), CX

	VXORPS Z0, Z0, Z0
	VMOVUPS Z0, 0(SP)
	VMOVUPS Z0, 64(SP)
	VMOVUPS Z0, 128(SP)
	VMOVUPS Z0, 192(SP)
	VMOVUPS Z0, 256(SP)
	VMOVUPS Z0, 320(SP)
	VMOVUPS Z0, 384(SP)
	VMOVUPS Z0, 448(SP)
	VMOVUPS Z0, 512(SP)
	VMOVUPS Z0, 576(SP)
	VMOVUPS Z0, 640(SP)
	VMOVUPS Z0, 704(SP)

	TESTQ CX, CX
	JLE qd6x32q4k_epilogue

	PCALIGN $32
qd6x32q4k_super_loop:
	MOVQ SI, BX
	MOVQ DI, DX
	PREFETCHNTA 1536(BX)
	PREFETCHNTA 1536(DX)
	PREFETCHNTA 1600(BX)
	PREFETCHNTA 1600(DX)
	PREFETCHNTA 1664(BX)
	PREFETCHNTA 1664(DX)
	PREFETCHNTA 1728(BX)
	PREFETCHNTA 1728(DX)

	// Bulk-unpack all 8 6-bit scales and 8 6-bit mins for strip0 and strip1 once per 256-K.
	VPBROADCASTD ·qdAVX512Mask3F(SB), Z29
	VPBROADCASTD ·qdAVX512Mask30(SB), Z30

	VMOVDQU32 64(BX), Z24
	VMOVDQU32 128(BX), Z25
	VMOVDQU32 192(BX), Z26
	VPANDD Z29, Z24, Z27
	VMOVDQU32 Z27, 768(SP)
	VPANDD Z29, Z25, Z28
	VMOVDQU32 Z28, 1024(SP)
	VPSRLD $2, Z24, Z24
	VPANDD Z30, Z24, Z24
	VPANDD Z31, Z26, Z27
	VPORD Z24, Z27, Z27
	VMOVDQU32 Z27, 832(SP)
	VPSRLD $2, Z25, Z25
	VPANDD Z30, Z25, Z25
	VPSRLD $4, Z26, Z28
	VPANDD Z31, Z28, Z28
	VPORD Z25, Z28, Z28
	VMOVDQU32 Z28, 1088(SP)

	VMOVDQU32 64(DX), Z24
	VMOVDQU32 128(DX), Z25
	VMOVDQU32 192(DX), Z26
	VPANDD Z29, Z24, Z27
	VMOVDQU32 Z27, 896(SP)
	VPANDD Z29, Z25, Z28
	VMOVDQU32 Z28, 1152(SP)
	VPSRLD $2, Z24, Z24
	VPANDD Z30, Z24, Z24
	VPANDD Z31, Z26, Z27
	VPORD Z24, Z27, Z27
	VMOVDQU32 Z27, 960(SP)
	VPSRLD $2, Z25, Z25
	VPANDD Z30, Z25, Z25
	VPSRLD $4, Z26, Z28
	VPANDD Z31, Z28, Z28
	VPORD Z25, Z28, Z28
	VMOVDQU32 Z28, 1216(SP)

	ADDQ $256, SI
	ADDQ $256, DI

	Q4K_SUBBLOCK_FIRST_6x32
	Q4K_SUBBLOCK_ACC_6x32(1)
	Q4K_SUBBLOCK_ACC_6x32(2)
	Q4K_SUBBLOCK_ACC_6x32(3)
	Q4K_SUBBLOCK_ACC_6x32(4)
	Q4K_SUBBLOCK_ACC_6x32(5)
	Q4K_SUBBLOCK_ACC_6x32(6)
	Q4K_SUBBLOCK_ACC_6x32(7)

	// Super-block positive term: accF[r, s] += (dx[r] * d[s]) * float32(sumScDot[r, s])
	VCVTDQ2PS Z0, Z0
	VCVTDQ2PS Z1, Z1
	VCVTDQ2PS Z2, Z2
	VCVTDQ2PS Z3, Z3
	VCVTDQ2PS Z4, Z4
	VCVTDQ2PS Z5, Z5
	VCVTDQ2PS Z6, Z6
	VCVTDQ2PS Z7, Z7
	VCVTDQ2PS Z8, Z8
	VCVTDQ2PS Z9, Z9
	VCVTDQ2PS Z10, Z10
	VCVTDQ2PS Z11, Z11

	VMOVUPS 0(SP), Z12
	VMOVUPS 64(SP), Z13
	VMOVUPS 128(SP), Z14
	VMOVUPS 192(SP), Z15
	VMOVUPS 256(SP), Z16
	VMOVUPS 320(SP), Z17
	VMOVUPS 384(SP), Z18
	VMOVUPS 448(SP), Z19
	VMOVUPS 512(SP), Z20
	VMOVUPS 576(SP), Z21
	VMOVUPS 640(SP), Z22
	VMOVUPS 704(SP), Z23

	VCVTPH2PS 0(BX), Z24
	VCVTPH2PS 0(DX), Z25

	VBROADCASTSS 0(R11), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z0, Z12
	VFMADD231PS Z30, Z1, Z13

	VBROADCASTSS 0(R11)(R12*1), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z2, Z14
	VFMADD231PS Z30, Z3, Z15

	VBROADCASTSS 0(R11)(R12*2), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z4, Z16
	VFMADD231PS Z30, Z5, Z17

	VBROADCASTSS 0(R13), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z6, Z18
	VFMADD231PS Z30, Z7, Z19

	VBROADCASTSS 0(R13)(R12*1), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z8, Z20
	VFMADD231PS Z30, Z9, Z21

	VBROADCASTSS 0(R13)(R12*2), Z28
	VMULPS Z28, Z24, Z29
	VMULPS Z28, Z25, Z30
	VFMADD231PS Z29, Z10, Z22
	VFMADD231PS Z30, Z11, Z23

	// Super-block min term: accF[r, s] -= dmin[s] * sum_{k=0..7}(m[s, k] * dxSum[r, k])
	Q4K_MIN_STEP_6x32(0, 4, VMULPS)
	Q4K_MIN_STEP_6x32(1, 12, VFMADD231PS)
	Q4K_MIN_STEP_6x32(2, 20, VFMADD231PS)
	Q4K_MIN_STEP_6x32(3, 28, VFMADD231PS)
	Q4K_MIN_STEP_6x32(4, 36, VFMADD231PS)
	Q4K_MIN_STEP_6x32(5, 44, VFMADD231PS)
	Q4K_MIN_STEP_6x32(6, 52, VFMADD231PS)
	Q4K_MIN_STEP_6x32(7, 60, VFMADD231PS)

	VCVTPH2PS 32(BX), Z24
	VCVTPH2PS 32(DX), Z25
	VFNMADD231PS Z24, Z0, Z12
	VFNMADD231PS Z25, Z1, Z13
	VFNMADD231PS Z24, Z2, Z14
	VFNMADD231PS Z25, Z3, Z15
	VFNMADD231PS Z24, Z4, Z16
	VFNMADD231PS Z25, Z5, Z17
	VFNMADD231PS Z24, Z6, Z18
	VFNMADD231PS Z25, Z7, Z19
	VFNMADD231PS Z24, Z8, Z20
	VFNMADD231PS Z25, Z9, Z21
	VFNMADD231PS Z24, Z10, Z22
	VFNMADD231PS Z25, Z11, Z23

	VMOVUPS Z12, 0(SP)
	VMOVUPS Z13, 64(SP)
	VMOVUPS Z14, 128(SP)
	VMOVUPS Z15, 192(SP)
	VMOVUPS Z16, 256(SP)
	VMOVUPS Z17, 320(SP)
	VMOVUPS Z18, 384(SP)
	VMOVUPS Z19, 448(SP)
	VMOVUPS Z20, 512(SP)
	VMOVUPS Z21, 576(SP)
	VMOVUPS Z22, 640(SP)
	VMOVUPS Z23, 704(SP)

	ADDQ $64, R11
	ADDQ $64, R13
	DECQ CX
	JNZ qd6x32q4k_super_loop

qd6x32q4k_epilogue:
	VMOVUPS 0(SP), Z0
	VMOVUPS 64(SP), Z1
	VMOVUPS 128(SP), Z2
	VMOVUPS 192(SP), Z3
	VMOVUPS 256(SP), Z4
	VMOVUPS 320(SP), Z5
	VMOVUPS 384(SP), Z6
	VMOVUPS 448(SP), Z7
	VMOVUPS 512(SP), Z8
	VMOVUPS 576(SP), Z9
	VMOVUPS 640(SP), Z10
	VMOVUPS 704(SP), Z11

	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32q4k_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32q4k_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32q4k_done

	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32q4k_mblock_loop

qd6x32q4k_done:
	VZEROUPPER
	RET

// One 32-K sub-block for 1x32 Q4_K with pure int32 sc*dot accumulation into (Z4, Z5)
// and float32 m*dxSum accumulation into (Z6, Z7).
#define Q4K_SUBBLOCK_1x32(LANE, SC0_Z, SC1_Z, M0_Z, M1_Z, DXSUM_OFF) \
	VPXORD Z12, Z12, Z12; \
	VPXORD Z13, Z13, Z13; \
	VPXORD Z14, Z14, Z14; \
	VPXORD Z15, Z15, Z15; \
	QUAD_PAIR_STEP_1x32_U4(0, 0); \
	QUAD_PAIR_STEP_1x32_U4(64, 8); \
	QUAD_PAIR_STEP_1x32_U4(128, 16); \
	QUAD_PAIR_STEP_1x32_U4(192, 24); \
	ADDQ $256, SI; \
	ADDQ $256, DI; \
	ADDQ $32, R8; \
	VPADDD Z14, Z12, Z12; \
	VPADDD Z15, Z13, Z13; \
	VEXTRACTI32X4 $LANE, SC0_Z, X24; \
	VEXTRACTI32X4 $LANE, SC1_Z, X25; \
	VPMOVZXBD X24, Z24; \
	VPMOVZXBD X25, Z25; \
	VPMULLD Z24, Z12, Z12; \
	VPMULLD Z25, Z13, Z13; \
	VPADDD Z12, Z4, Z4; \
	VPADDD Z13, Z5, Z5; \
	VEXTRACTI32X4 $LANE, M0_Z, X26; \
	VEXTRACTI32X4 $LANE, M1_Z, X27; \
	VPMOVZXBD X26, Z26; \
	VPMOVZXBD X27, Z27; \
	VCVTDQ2PS Z26, Z26; \
	VCVTDQ2PS Z27, Z27; \
	VBROADCASTSS DXSUM_OFF(R11), Z28; \
	VFMADD231PS Z26, Z28, Z6; \
	VFMADD231PS Z27, Z28, Z7

// ============================================================================
// func quantizedPanelKernel1x32Q4KAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numSuperBlocks int,       // +48(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32Q4KAVX512VNNIAsm(SB), NOSPLIT, $0-56
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numSuperBlocks+48(FP), CX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32q4k_epilogue

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31
	VPBROADCASTD ·qdAVX512Mask3F(SB), Z30
	VPBROADCASTD ·qdAVX512Mask30(SB), Z23

	PCALIGN $32
qd1x32q4k_super_loop:
	// Unpack all 8 6-bit scales and 8 6-bit mins for strip0 -> (Z16,Z20,Z18,Z22)
	// and strip1 -> (Z17,Z21,Z19,Z11) once per 256-K super-block.
	VMOVDQU32 64(SI), Z8
	VMOVDQU32 128(SI), Z9
	VMOVDQU32 192(SI), Z10
	VPANDD Z30, Z8, Z16
	VPANDD Z30, Z9, Z18
	VPSRLD $2, Z8, Z8
	VPANDD Z23, Z8, Z8
	VPANDD Z31, Z10, Z20
	VPORD Z8, Z20, Z20
	VPSRLD $2, Z9, Z9
	VPANDD Z23, Z9, Z9
	VPSRLD $4, Z10, Z22
	VPANDD Z31, Z22, Z22
	VPORD Z9, Z22, Z22

	VMOVDQU32 64(DI), Z8
	VMOVDQU32 128(DI), Z9
	VMOVDQU32 192(DI), Z10
	VPANDD Z30, Z8, Z17
	VPANDD Z30, Z9, Z19
	VPSRLD $2, Z8, Z8
	VPANDD Z23, Z8, Z8
	VPANDD Z31, Z10, Z21
	VPORD Z8, Z21, Z21
	VPSRLD $2, Z9, Z9
	VPANDD Z23, Z9, Z9
	VPSRLD $4, Z10, Z11
	VPANDD Z31, Z11, Z11
	VPORD Z9, Z11, Z11

	ADDQ $256, SI
	ADDQ $256, DI

	VPXORD Z4, Z4, Z4
	VPXORD Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7

	Q4K_SUBBLOCK_1x32(0, Z16, Z17, Z18, Z19, 4)
	Q4K_SUBBLOCK_1x32(1, Z16, Z17, Z18, Z19, 12)
	Q4K_SUBBLOCK_1x32(2, Z16, Z17, Z18, Z19, 20)
	Q4K_SUBBLOCK_1x32(3, Z16, Z17, Z18, Z19, 28)
	Q4K_SUBBLOCK_1x32(0, Z20, Z21, Z22, Z11, 36)
	Q4K_SUBBLOCK_1x32(1, Z20, Z21, Z22, Z11, 44)
	Q4K_SUBBLOCK_1x32(2, Z20, Z21, Z22, Z11, 52)
	Q4K_SUBBLOCK_1x32(3, Z20, Z21, Z22, Z11, 60)

	// One FP16->FP32 conversion & FMA pair per 256-K super-block:
	// acc += (dx * d) * float32(sumScDot) - dmin * sumM.
	VCVTDQ2PS Z4, Z4
	VCVTDQ2PS Z5, Z5
	VCVTPH2PS -2304(SI), Z24
	VCVTPH2PS -2304(DI), Z25
	VBROADCASTSS 0(R11), Z28
	VMULPS Z28, Z24, Z24
	VMULPS Z28, Z25, Z25
	VFMADD231PS Z24, Z4, Z0
	VFMADD231PS Z25, Z5, Z1
	VCVTPH2PS -2272(SI), Z26
	VCVTPH2PS -2272(DI), Z27
	VFNMADD231PS Z26, Z6, Z0
	VFNMADD231PS Z27, Z7, Z1

	ADDQ $64, R11
	DECQ CX
	JNZ qd1x32q4k_super_loop

qd1x32q4k_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8

	TESTQ BX, BX
	JZ qd1x32q4k_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1

qd1x32q4k_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// ============================================================================
// Multi-strip contiguous 1x16 decode kernels with PREFETCHNTA (+1536 B):
//
// For M == 1 (autoregressive decode), each worker streams a single contiguous
// memory region across numStrips consecutive 16-column strips with zero
// strip-boundary jumps, monotonic forward header/weight loads, one VZEROUPPER
// per worker chunk, and PREFETCHNTA (+1536 B ~= 90 ns DRAM latency at ~15 GB/s/core)
// to hide memory latency while bypassing L3 victim-cache pollution.
// ============================================================================

#define QUAD_PAIR_STEP_1x16_U4_NTA_ACC(WOFF, XOFF, ACC0, ACC1) \
	PREFETCHNTA (WOFF+1536)(SI); \
	VMOVDQU32 WOFF(SI), Z24; \
	VPANDD Z31, Z24, Z26; \
	VPSRLD $4, Z24, Z28; \
	VPANDD Z31, Z28, Z28; \
	VPBROADCASTD XOFF(R8), Z2; \
	VPBROADCASTD (XOFF+4)(R8), Z3; \
	VPDPBUSD Z2, Z26, ACC0; \
	VPDPBUSD Z3, Z28, ACC1

#define QUAD_PAIR_STEP_1x16_U4_NTA(WOFF, XOFF) \
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(WOFF, XOFF, Z12, Z14)

#define QUAD_STEP_1x16_NTA(WOFF, XOFF, ACC) \
	PREFETCHNTA (WOFF+1536)(SI); \
	VMOVDQU32 WOFF(SI), Z24; \
	VPBROADCASTD XOFF(R8), Z26; \
	VPDPBUSD Z26, Z24, ACC

#define SCALE_ROW_16(ACCI, ACCF, DX0, DX1) \
	VBROADCASTSS DX0, Z28; \
	VBROADCASTSS DX1, Z29; \
	VMULPS Z28, ACCI, ACCI; \
	VFMADD231PS Z24, ACCI, ACCF; \
	VFMADD231PS Z26, Z29, ACCF

#define Q4K_SUBBLOCK_1x16_NTA_BODY \
	VPXORD Z12, Z12, Z12; \
	VPXORD Z14, Z14, Z14; \
	QUAD_PAIR_STEP_1x16_U4_NTA(0, 0); \
	QUAD_PAIR_STEP_1x16_U4_NTA(64, 8); \
	QUAD_PAIR_STEP_1x16_U4_NTA(128, 16); \
	QUAD_PAIR_STEP_1x16_U4_NTA(192, 24); \
	ADDQ $256, SI; \
	ADDQ $32, R8; \
	VPADDD Z14, Z12, Z12

#define Q4K_SUBBLOCK_1x16_NTA_LANE0(SC_X, M_X, DXSUM_OFF) \
	Q4K_SUBBLOCK_1x16_NTA_BODY; \
	VPMOVZXBD SC_X, Z24; \
	VPMULLD Z24, Z12, Z12; \
	VPADDD Z12, Z4, Z4; \
	VPMOVZXBD M_X, Z26; \
	VCVTDQ2PS Z26, Z26; \
	VBROADCASTSS DXSUM_OFF(R11), Z28; \
	VFMADD231PS Z26, Z28, Z6

#define Q4K_SUBBLOCK_1x16_NTA(LANE, SC_Z, M_Z, DXSUM_OFF) \
	Q4K_SUBBLOCK_1x16_NTA_BODY; \
	VEXTRACTI32X4 $LANE, SC_Z, X24; \
	VPMOVZXBD X24, Z24; \
	VPMULLD Z24, Z12, Z12; \
	VPADDD Z12, Z4, Z4; \
	VEXTRACTI32X4 $LANE, M_Z, X26; \
	VPMOVZXBD X26, Z26; \
	VCVTDQ2PS Z26, Z26; \
	VBROADCASTSS DXSUM_OFF(R11), Z28; \
	VFMADD231PS Z26, Z28, Z6

// ============================================================================
// func quantizedPanelKernel1x16Q4KContigAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSuperBlocks int,       // +40(FP)
//     numStrips int,            // +48(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Q4KContigAVX512VNNIAsm(SB), NOSPLIT, $0-56
	MOVQ stripPtr+16(FP), SI
	MOVQ biasPtr+24(FP), BX
	MOVQ outPtr+32(FP), DI
	MOVQ numSuperBlocks+40(FP), DX
	MOVQ numStrips+48(FP), R9

	TESTQ R9, R9
	JLE qd1x16q4kc_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31
	VPBROADCASTD ·qdAVX512Mask3F(SB), Z30
	VPBROADCASTD ·qdAVX512Mask30(SB), Z23

	PCALIGN $32
qd1x16q4kc_strip_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ DX, CX
	VXORPS Z0, Z0, Z0

	TESTQ CX, CX
	JLE qd1x16q4kc_store

qd1x16q4kc_super_loop:
	PREFETCHNTA 1536(SI)
	PREFETCHNTA 1600(SI)
	PREFETCHNTA 1664(SI)
	PREFETCHNTA 1728(SI)
	// Strictly monotonic forward loads: FP16 d[16], dmin[16], then 12-byte packed 6-bit scales/mins.
	VCVTPH2PS 0(SI), Z17
	VCVTPH2PS 32(SI), Z19
	VMOVDQU32 64(SI), Z8
	VMOVDQU32 128(SI), Z9
	VMOVDQU32 192(SI), Z10
	VPANDD Z30, Z8, Z16
	VPANDD Z30, Z9, Z18
	VPSRLD $2, Z8, Z8
	VPANDD Z23, Z8, Z8
	VPANDD Z31, Z10, Z20
	VPORD Z8, Z20, Z20
	VPSRLD $2, Z9, Z9
	VPANDD Z23, Z9, Z9
	VPSRLD $4, Z10, Z22
	VPANDD Z31, Z22, Z22
	VPORD Z9, Z22, Z22

	ADDQ $256, SI
	VPXORD Z4, Z4, Z4
	VXORPS Z6, Z6, Z6

	Q4K_SUBBLOCK_1x16_NTA_LANE0(X16, X18, 4)
	Q4K_SUBBLOCK_1x16_NTA(1, Z16, Z18, 12)
	Q4K_SUBBLOCK_1x16_NTA(2, Z16, Z18, 20)
	Q4K_SUBBLOCK_1x16_NTA(3, Z16, Z18, 28)
	Q4K_SUBBLOCK_1x16_NTA_LANE0(X20, X22, 36)
	Q4K_SUBBLOCK_1x16_NTA(1, Z20, Z22, 44)
	Q4K_SUBBLOCK_1x16_NTA(2, Z20, Z22, 52)
	Q4K_SUBBLOCK_1x16_NTA(3, Z20, Z22, 60)

	VCVTDQ2PS Z4, Z4
	VBROADCASTSS 0(R11), Z28
	VMULPS Z28, Z17, Z17
	VFMADD231PS Z17, Z4, Z0
	VFNMADD231PS Z19, Z6, Z0

	ADDQ $64, R11
	DECQ CX
	JNZ qd1x16q4kc_super_loop

qd1x16q4kc_store:
	TESTQ BX, BX
	JZ qd1x16q4kc_nobias
	VADDPS 0(BX), Z0, Z0
	ADDQ $64, BX
qd1x16q4kc_nobias:
	VMOVUPS Z0, 0(DI)
	ADDQ $64, DI
	DECQ R9
	JNZ qd1x16q4kc_strip_loop

qd1x16q4kc_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint8F16SymContigAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numPairs int,             // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     numStrips int,            // +56(FP)
//     symOffset float32,        // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint8F16SymContigAVX512VNNIAsm(SB), NOSPLIT, $0-68
	MOVQ stripPtr+16(FP), SI
	MOVQ biasPtr+24(FP), R12
	MOVQ outPtr+32(FP), DI
	MOVQ numPairs+40(FP), R10
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ numStrips+56(FP), R9

	TESTQ R9, R9
	JLE qd1x16symc_done

	VBROADCASTSS symOffset+64(FP), Z31
	MOVQ DX, BX
	SHLQ $6, BX                   // BX = quads * 64 (for generic loop)

	PCALIGN $32
qd1x16symc_strip_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ R10, CX
	VXORPS Z0, Z0, Z0

	TESTQ CX, CX
	JLE qd1x16symc_store

	CMPQ DX, $8
	JEQ qd1x16symc_pair8_loop
	CMPQ DX, $4
	JEQ qd1x16symc_pair4_loop

qd1x16symc_gen_loop:
	VPXORD Z12, Z12, Z12
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16symc_gen_scale0
qd1x16symc_gen_q0:
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16symc_gen_q0
qd1x16symc_gen_scale0:
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 0(SI)(BX*1), Z24
	VMULPS Z31, Z24, Z26
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16symc_gen_scale1
qd1x16symc_gen_q1:
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16symc_gen_q1
qd1x16symc_gen_scale1:
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 32(SI), Z24
	VMULPS Z31, Z24, Z26
	ADDQ $64, SI
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16symc_gen_loop
	JMP qd1x16symc_store

	PCALIGN $32
qd1x16symc_pair8_loop:
	PREFETCHNTA 1024(SI)
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	QUAD_STEP_1x16_NTA(64, 4, Z14)
	QUAD_STEP_1x16_NTA(128, 8, Z12)
	QUAD_STEP_1x16_NTA(192, 12, Z14)
	QUAD_STEP_1x16_NTA(256, 16, Z12)
	QUAD_STEP_1x16_NTA(320, 20, Z14)
	QUAD_STEP_1x16_NTA(384, 24, Z12)
	QUAD_STEP_1x16_NTA(448, 28, Z14)
	ADDQ $32, R8
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 1024(SI), Z24
	VMULPS Z31, Z24, Z26
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	QUAD_STEP_1x16_NTA(512, 0, Z12)
	QUAD_STEP_1x16_NTA(576, 4, Z14)
	QUAD_STEP_1x16_NTA(640, 8, Z12)
	QUAD_STEP_1x16_NTA(704, 12, Z14)
	QUAD_STEP_1x16_NTA(768, 16, Z12)
	QUAD_STEP_1x16_NTA(832, 20, Z14)
	QUAD_STEP_1x16_NTA(896, 24, Z12)
	QUAD_STEP_1x16_NTA(960, 28, Z14)
	ADDQ $32, R8
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 1056(SI), Z24
	VMULPS Z31, Z24, Z26
	ADDQ $1088, SI
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16symc_pair8_loop
	JMP qd1x16symc_store

	PCALIGN $32
qd1x16symc_pair4_loop:
	PREFETCHNTA 512(SI)
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	QUAD_STEP_1x16_NTA(64, 4, Z14)
	QUAD_STEP_1x16_NTA(128, 8, Z12)
	QUAD_STEP_1x16_NTA(192, 12, Z14)
	ADDQ $16, R8
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 512(SI), Z24
	VMULPS Z31, Z24, Z26
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	QUAD_STEP_1x16_NTA(256, 0, Z12)
	QUAD_STEP_1x16_NTA(320, 4, Z14)
	QUAD_STEP_1x16_NTA(384, 8, Z12)
	QUAD_STEP_1x16_NTA(448, 12, Z14)
	ADDQ $16, R8
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 544(SI), Z24
	VMULPS Z31, Z24, Z26
	ADDQ $576, SI
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16symc_pair4_loop

qd1x16symc_store:
	TESTQ R12, R12
	JZ qd1x16symc_nobias
	VADDPS 0(R12), Z0, Z0
	ADDQ $64, R12
qd1x16symc_nobias:
	VMOVUPS Z0, 0(DI)
	ADDQ $64, DI
	DECQ R9
	JNZ qd1x16symc_strip_loop

qd1x16symc_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint4F16ContigAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSubBlocks int,         // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     numStrips int,            // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint4F16ContigAVX512VNNIAsm(SB), NOSPLIT, $0-64
	MOVQ stripPtr+16(FP), SI
	MOVQ biasPtr+24(FP), R12
	MOVQ outPtr+32(FP), DI
	MOVQ numSubBlocks+40(FP), R10
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ numStrips+56(FP), R9

	TESTQ R9, R9
	JLE qd1x16u4c_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31

	PCALIGN $32
qd1x16u4c_strip_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ R10, CX
	VXORPS Z0, Z0, Z0

	TESTQ CX, CX
	JLE qd1x16u4c_store

qd1x16u4c_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14

	CMPQ DX, $8
	JEQ qd1x16u4c_quads8
	CMPQ DX, $4
	JEQ qd1x16u4c_quads4

	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4c_scale
qd1x16u4c_quad_loop:
	QUAD_PAIR_STEP_1x16_U4_NTA(0, 0)
	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4c_quad_loop
	JMP qd1x16u4c_scale

qd1x16u4c_quads8:
	QUAD_PAIR_STEP_1x16_U4_NTA(0, 0)
	QUAD_PAIR_STEP_1x16_U4_NTA(64, 8)
	QUAD_PAIR_STEP_1x16_U4_NTA(128, 16)
	QUAD_PAIR_STEP_1x16_U4_NTA(192, 24)
	ADDQ $256, SI
	ADDQ $32, R8
	JMP qd1x16u4c_scale

qd1x16u4c_quads4:
	QUAD_PAIR_STEP_1x16_U4_NTA(0, 0)
	QUAD_PAIR_STEP_1x16_U4_NTA(64, 8)
	ADDQ $128, SI
	ADDQ $16, R8

qd1x16u4c_scale:
	PREFETCHNTA 512(SI)
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 32(SI), Z26
	ADDQ $64, SI
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16u4c_subblock_loop

qd1x16u4c_store:
	TESTQ R12, R12
	JZ qd1x16u4c_nobias
	VADDPS 0(R12), Z0, Z0
	ADDQ $64, R12
qd1x16u4c_nobias:
	VMOVUPS Z0, 0(DI)
	ADDQ $64, DI
	DECQ R9
	JNZ qd1x16u4c_strip_loop

qd1x16u4c_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint8F16ContigAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numSubBlocks int,         // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     numStrips int,            // +56(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint8F16ContigAVX512VNNIAsm(SB), NOSPLIT, $0-64
	MOVQ stripPtr+16(FP), SI
	MOVQ biasPtr+24(FP), R12
	MOVQ outPtr+32(FP), DI
	MOVQ numSubBlocks+40(FP), R10
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ numStrips+56(FP), R9

	TESTQ R9, R9
	JLE qd1x16u8c_done

	PCALIGN $32
qd1x16u8c_strip_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ R10, CX
	VXORPS Z0, Z0, Z0

	TESTQ CX, CX
	JLE qd1x16u8c_store

qd1x16u8c_subblock_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14

	CMPQ DX, $8
	JEQ qd1x16u8c_quads8
	CMPQ DX, $4
	JEQ qd1x16u8c_quads4

	MOVQ DX, AX
	TESTQ AX, AX
	JLE qd1x16u8c_scale
qd1x16u8c_quad_loop:
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	ADDQ $64, SI
	ADDQ $4, R8
	DECQ AX
	JNZ qd1x16u8c_quad_loop
	JMP qd1x16u8c_scale

qd1x16u8c_quads8:
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	QUAD_STEP_1x16_NTA(64, 4, Z14)
	QUAD_STEP_1x16_NTA(128, 8, Z12)
	QUAD_STEP_1x16_NTA(192, 12, Z14)
	QUAD_STEP_1x16_NTA(256, 16, Z12)
	QUAD_STEP_1x16_NTA(320, 20, Z14)
	QUAD_STEP_1x16_NTA(384, 24, Z12)
	QUAD_STEP_1x16_NTA(448, 28, Z14)
	ADDQ $512, SI
	ADDQ $32, R8
	JMP qd1x16u8c_scale

qd1x16u8c_quads4:
	QUAD_STEP_1x16_NTA(0, 0, Z12)
	QUAD_STEP_1x16_NTA(64, 4, Z14)
	QUAD_STEP_1x16_NTA(128, 8, Z12)
	QUAD_STEP_1x16_NTA(192, 12, Z14)
	ADDQ $256, SI
	ADDQ $16, R8

qd1x16u8c_scale:
	PREFETCHNTA 512(SI)
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	VCVTPH2PS 0(SI), Z24
	VCVTPH2PS 32(SI), Z26
	ADDQ $64, SI
	SCALE_ROW_16(Z12, Z0, 0(R11), 4(R11))
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16u8c_subblock_loop

qd1x16u8c_store:
	TESTQ R12, R12
	JZ qd1x16u8c_nobias
	VADDPS 0(R12), Z0, Z0
	ADDQ $64, R12
qd1x16u8c_nobias:
	VMOVUPS Z0, 0(DI)
	ADDQ $64, DI
	DECQ R9
	JNZ qd1x16u8c_strip_loop

qd1x16u8c_done:
	VZEROUPPER
	RET

// ============================================================================
// QuantizedPanelUint4F16Sym AVX-512 VNNI kernels (1.00x raw 4-bit symmetric):
// Paired sub-blocks (2p, 2p+1):
//   [halfQuads*64 B packed uint4 w0][halfQuads*64 B packed uint4 w1]
//   [32 B float16 d_w0][32 B float16 d_w1]
// m_w = symOffset * d_w reconstructed in-register.
// ============================================================================

#define SCALE_ROW_16_SYM(ACCI, ACCF, DW_MEM, DX0, DX1) \
	VCVTPH2PS DW_MEM, Z24; \
	VBROADCASTSS DX0, Z25; \
	VBROADCASTSS DX1, Z27; \
	VMULPS Z30, Z27, Z27; \
	VFMADD213PS Z27, Z25, ACCI; \
	VFMADD231PS Z24, ACCI, ACCF

// ============================================================================
// func quantizedPanelKernel6x32Uint4F16SymAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     qxRowBytes int,           // +8(FP)
//     dxPairPtr unsafe.Pointer, // +16(FP)
//     dxRowBytes int,           // +24(FP)
//     strip0Ptr unsafe.Pointer, // +32(FP)
//     strip1Ptr unsafe.Pointer, // +40(FP)
//     biasPtr unsafe.Pointer,   // +48(FP)
//     outPtr unsafe.Pointer,    // +56(FP)
//     outRowBytes int,          // +64(FP)
//     numPairs int,             // +72(FP)
//     quadsPerSubBlk int,       // +80(FP)
//     numMBlocks int,           // +88(FP)
//     symOffset float32,        // +96(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel6x32Uint4F16SymAVX512VNNIAsm(SB), NOSPLIT, $0-100
	MOVQ numMBlocks+88(FP), R15
	TESTQ R15, R15
	JLE qd6x32u4s_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31

qd6x32u4s_mblock_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ qxRowBytes+8(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	MOVQ dxPairPtr+16(FP), R11
	MOVQ dxRowBytes+24(FP), R12
	LEAQ (R11)(R12*2), R13
	ADDQ R12, R13

	MOVQ strip0Ptr+32(FP), SI
	MOVQ strip1Ptr+40(FP), DI
	MOVQ numPairs+72(FP), CX
	MOVQ quadsPerSubBlk+80(FP), DX
	MOVQ DX, BX
	SHLQ $5, BX                   // BX = (quads/2)*64 = wBytes per sub-block

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z10, Z10, Z10
	VXORPS Z11, Z11, Z11

	TESTQ CX, CX
	JLE qd6x32u4s_epilogue

	PCALIGN $32
qd6x32u4s_pair_loop:
	// --- Sub-block 0 ---
	ZERO_I32_ACC_6x32
	CMPQ DX, $8
	JEQ qd6x32u4s_q0_8
	CMPQ DX, $4
	JEQ qd6x32u4s_q0_4
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd6x32u4s_scale0
qd6x32u4s_q0_gen:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	ADDQ $8, R10
	DECQ AX
	JNZ qd6x32u4s_q0_gen
	JMP qd6x32u4s_scale0
qd6x32u4s_q0_8:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	QUAD_PAIR_STEP_6x32_U4(128, 16)
	QUAD_PAIR_STEP_6x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	ADDQ $32, R10
	JMP qd6x32u4s_scale0
qd6x32u4s_q0_4:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8
	ADDQ $16, R10

qd6x32u4s_scale0:
	VCVTPH2PS 0(SI)(BX*1), Z24
	VCVTPH2PS 0(DI)(BX*1), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13

	// --- Sub-block 1 ---
	ZERO_I32_ACC_6x32
	CMPQ DX, $8
	JEQ qd6x32u4s_q1_8
	CMPQ DX, $4
	JEQ qd6x32u4s_q1_4
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd6x32u4s_scale1
qd6x32u4s_q1_gen:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	ADDQ $8, R10
	DECQ AX
	JNZ qd6x32u4s_q1_gen
	JMP qd6x32u4s_scale1
qd6x32u4s_q1_8:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	QUAD_PAIR_STEP_6x32_U4(128, 16)
	QUAD_PAIR_STEP_6x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	ADDQ $32, R10
	JMP qd6x32u4s_scale1
qd6x32u4s_q1_4:
	QUAD_PAIR_STEP_6x32_U4(0, 0)
	QUAD_PAIR_STEP_6x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8
	ADDQ $16, R10

qd6x32u4s_scale1:
	VCVTPH2PS 32(SI), Z24
	VCVTPH2PS 32(DI), Z25
	VBROADCASTSS symOffset+96(FP), Z30
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	ADDQ $64, SI
	ADDQ $64, DI
	CVT_AND_SCALE_6x32_ROWS
	ADDQ $8, R11
	ADDQ $8, R13

	DECQ CX
	JNZ qd6x32u4s_pair_loop

qd6x32u4s_epilogue:
	MOVQ biasPtr+48(FP), BX
	MOVQ outPtr+56(FP), R8
	MOVQ outRowBytes+64(FP), R9
	LEAQ (R8)(R9*2), R10
	ADDQ R9, R10

	TESTQ BX, BX
	JZ qd6x32u4s_store

	VMOVUPS 0(BX), Z24
	VMOVUPS 64(BX), Z25
	VADDPS Z24, Z0, Z0
	VADDPS Z25, Z1, Z1
	VADDPS Z24, Z2, Z2
	VADDPS Z25, Z3, Z3
	VADDPS Z24, Z4, Z4
	VADDPS Z25, Z5, Z5
	VADDPS Z24, Z6, Z6
	VADDPS Z25, Z7, Z7
	VADDPS Z24, Z8, Z8
	VADDPS Z25, Z9, Z9
	VADDPS Z24, Z10, Z10
	VADDPS Z25, Z11, Z11

qd6x32u4s_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VMOVUPS Z2, 0(R8)(R9*1)
	VMOVUPS Z3, 64(R8)(R9*1)
	VMOVUPS Z4, 0(R8)(R9*2)
	VMOVUPS Z5, 64(R8)(R9*2)
	VMOVUPS Z6, 0(R10)
	VMOVUPS Z7, 64(R10)
	VMOVUPS Z8, 0(R10)(R9*1)
	VMOVUPS Z9, 64(R10)(R9*1)
	VMOVUPS Z10, 0(R10)(R9*2)
	VMOVUPS Z11, 64(R10)(R9*2)

	DECQ R15
	JZ qd6x32u4s_done

	LEAQ (R10)(R9*2), R8
	ADDQ R9, R8
	MOVQ R8, outPtr+56(FP)

	MOVQ qxRowBytes+8(FP), AX
	LEAQ (AX)(AX*2), AX
	ADDQ AX, AX
	ADDQ AX, qxPtr+0(FP)

	LEAQ (R12)(R12*2), AX
	ADDQ AX, AX
	ADDQ AX, dxPairPtr+16(FP)
	JMP qd6x32u4s_mblock_loop

qd6x32u4s_done:
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x32Uint4F16SymAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     strip0Ptr unsafe.Pointer, // +16(FP)
//     strip1Ptr unsafe.Pointer, // +24(FP)
//     biasPtr unsafe.Pointer,   // +32(FP)
//     outPtr unsafe.Pointer,    // +40(FP)
//     numPairs int,             // +48(FP)
//     quadsPerSubBlk int,       // +56(FP)
//     symOffset float32,        // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x32Uint4F16SymAVX512VNNIAsm(SB), NOSPLIT, $0-68
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ strip0Ptr+16(FP), SI
	MOVQ strip1Ptr+24(FP), DI
	MOVQ numPairs+48(FP), CX
	MOVQ quadsPerSubBlk+56(FP), DX
	MOVQ DX, BX
	SHLQ $5, BX                   // BX = (quads/2)*64 = wBytes per sub-block

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	TESTQ CX, CX
	JLE qd1x32u4s_epilogue

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31
	VBROADCASTSS symOffset+64(FP), Z30

	PCALIGN $32
qd1x32u4s_pair_loop:
	// --- Sub-block 0 ---
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	CMPQ DX, $8
	JEQ qd1x32u4s_q0_8
	CMPQ DX, $4
	JEQ qd1x32u4s_q0_4
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x32u4s_scale0
qd1x32u4s_q0_gen:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x32u4s_q0_gen
	JMP qd1x32u4s_scale0
qd1x32u4s_q0_8:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	QUAD_PAIR_STEP_1x32_U4(128, 16)
	QUAD_PAIR_STEP_1x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	JMP qd1x32u4s_scale0
qd1x32u4s_q0_4:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8

qd1x32u4s_scale0:
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 0(SI)(BX*1), Z24
	VCVTPH2PS 0(DI)(BX*1), Z25
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11

	// --- Sub-block 1 ---
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	CMPQ DX, $8
	JEQ qd1x32u4s_q1_8
	CMPQ DX, $4
	JEQ qd1x32u4s_q1_4
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x32u4s_scale1
qd1x32u4s_q1_gen:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x32u4s_q1_gen
	JMP qd1x32u4s_scale1
qd1x32u4s_q1_8:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	QUAD_PAIR_STEP_1x32_U4(128, 16)
	QUAD_PAIR_STEP_1x32_U4(192, 24)
	ADDQ $256, SI
	ADDQ $256, DI
	ADDQ $32, R8
	JMP qd1x32u4s_scale1
qd1x32u4s_q1_4:
	QUAD_PAIR_STEP_1x32_U4(0, 0)
	QUAD_PAIR_STEP_1x32_U4(64, 8)
	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $16, R8

qd1x32u4s_scale1:
	PREFETCHNTA 512(SI)
	PREFETCHNTA 512(DI)
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	VCVTPH2PS 32(SI), Z24
	VCVTPH2PS 32(DI), Z25
	VMULPS Z30, Z24, Z26
	VMULPS Z30, Z25, Z27
	ADDQ $64, SI
	ADDQ $64, DI
	SCALE_ROW_32(Z12, Z13, Z0, Z1, 0(R11), 4(R11))
	ADDQ $8, R11

	DECQ CX
	JNZ qd1x32u4s_pair_loop

qd1x32u4s_epilogue:
	MOVQ biasPtr+32(FP), BX
	MOVQ outPtr+40(FP), R8
	TESTQ BX, BX
	JZ qd1x32u4s_store
	VADDPS 0(BX), Z0, Z0
	VADDPS 64(BX), Z1, Z1
qd1x32u4s_store:
	VMOVUPS Z0, 0(R8)
	VMOVUPS Z1, 64(R8)
	VZEROUPPER
	RET

// ============================================================================
// func quantizedPanelKernel1x16Uint4F16SymContigAVX512VNNIAsm(
//     qxPtr unsafe.Pointer,     // +0(FP)
//     dxPairPtr unsafe.Pointer, // +8(FP)
//     stripPtr unsafe.Pointer,  // +16(FP)
//     biasPtr unsafe.Pointer,   // +24(FP)
//     outPtr unsafe.Pointer,    // +32(FP)
//     numPairs int,             // +40(FP)
//     quadsPerSubBlk int,       // +48(FP)
//     numStrips int,            // +56(FP)
//     symOffset float32,        // +64(FP)
// )
// ============================================================================
TEXT ·quantizedPanelKernel1x16Uint4F16SymContigAVX512VNNIAsm(SB), NOSPLIT, $0-68
	MOVQ stripPtr+16(FP), SI
	MOVQ biasPtr+24(FP), R12
	MOVQ outPtr+32(FP), DI
	MOVQ numPairs+40(FP), R10
	MOVQ quadsPerSubBlk+48(FP), DX
	MOVQ numStrips+56(FP), R9

	TESTQ R9, R9
	JLE qd1x16u4sc_done

	VPBROADCASTD ·qdAVX512Mask0F(SB), Z31
	VBROADCASTSS symOffset+64(FP), Z30
	MOVQ DX, BX
	SHLQ $5, BX                   // BX = (quads/2)*64 = wBytes per sub-block

	PCALIGN $32
qd1x16u4sc_strip_loop:
	MOVQ qxPtr+0(FP), R8
	MOVQ dxPairPtr+8(FP), R11
	MOVQ R10, CX
	VXORPS Z0, Z0, Z0

	TESTQ CX, CX
	JLE qd1x16u4sc_store

	CMPQ DX, $8
	JEQ qd1x16u4sc_pair8_loop
	CMPQ DX, $4
	JEQ qd1x16u4sc_pair4_loop

qd1x16u4sc_gen_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4sc_gen_s0
qd1x16u4sc_gen_q0:
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(0, 0, Z12, Z14)
	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4sc_gen_q0
qd1x16u4sc_gen_s0:
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	SCALE_ROW_16_SYM(Z12, Z0, 0(SI)(BX*1), 0(R11), 4(R11))
	ADDQ $8, R11

	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	MOVQ DX, AX
	SHRQ $1, AX
	TESTQ AX, AX
	JLE qd1x16u4sc_gen_s1
qd1x16u4sc_gen_q1:
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(0, 0, Z12, Z14)
	ADDQ $64, SI
	ADDQ $8, R8
	DECQ AX
	JNZ qd1x16u4sc_gen_q1
qd1x16u4sc_gen_s1:
	PREFETCHNTA 512(SI)
	VPADDD Z14, Z12, Z12
	VCVTDQ2PS Z12, Z12
	SCALE_ROW_16_SYM(Z12, Z0, 32(SI), 0(R11), 4(R11))
	ADDQ $64, SI
	ADDQ $8, R11
	DECQ CX
	JNZ qd1x16u4sc_gen_loop
	JMP qd1x16u4sc_store

	PCALIGN $32
qd1x16u4sc_pair8_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	VPXORD Z13, Z13, Z13
	VPXORD Z15, Z15, Z15
	// Sub-block 0 (256 B: offsets 0..192)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(0, 0, Z12, Z14)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(64, 8, Z12, Z14)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(128, 16, Z12, Z14)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(192, 24, Z12, Z14)
	// Sub-block 1 (256 B: offsets 256..448)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(256, 32, Z13, Z15)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(320, 40, Z13, Z15)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(384, 48, Z13, Z15)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(448, 56, Z13, Z15)
	PREFETCHNTA 1024(SI)
	// Strictly forward scale load at 512(SI) [d_w0 | d_w1]
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	SCALE_ROW_16_SYM(Z12, Z0, 512(SI), 0(R11), 4(R11))
	SCALE_ROW_16_SYM(Z13, Z0, 544(SI), 8(R11), 12(R11))
	ADDQ $576, SI
	ADDQ $64, R8
	ADDQ $16, R11
	DECQ CX
	JNZ qd1x16u4sc_pair8_loop
	JMP qd1x16u4sc_store

	PCALIGN $32
qd1x16u4sc_pair4_loop:
	VPXORD Z12, Z12, Z12
	VPXORD Z14, Z14, Z14
	VPXORD Z13, Z13, Z13
	VPXORD Z15, Z15, Z15
	// Sub-block 0 (128 B: offsets 0..64)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(0, 0, Z12, Z14)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(64, 8, Z12, Z14)
	// Sub-block 1 (128 B: offsets 128..192)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(128, 16, Z13, Z15)
	QUAD_PAIR_STEP_1x16_U4_NTA_ACC(192, 24, Z13, Z15)
	PREFETCHNTA 768(SI)
	VPADDD Z14, Z12, Z12
	VPADDD Z15, Z13, Z13
	VCVTDQ2PS Z12, Z12
	VCVTDQ2PS Z13, Z13
	SCALE_ROW_16_SYM(Z12, Z0, 256(SI), 0(R11), 4(R11))
	SCALE_ROW_16_SYM(Z13, Z0, 288(SI), 8(R11), 12(R11))
	ADDQ $320, SI
	ADDQ $32, R8
	ADDQ $16, R11
	DECQ CX
	JNZ qd1x16u4sc_pair4_loop

qd1x16u4sc_store:
	TESTQ R12, R12
	JZ qd1x16u4sc_nobias
	VADDPS 0(R12), Z0, Z0
	ADDQ $64, R12
qd1x16u4sc_nobias:
	VMOVUPS Z0, 0(DI)
	ADDQ $64, DI
	DECQ R9
	JNZ qd1x16u4sc_strip_loop

qd1x16u4sc_done:
	VZEROUPPER
	RET
