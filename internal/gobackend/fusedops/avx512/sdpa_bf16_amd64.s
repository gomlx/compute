// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// VDPBF16PS Zsrc2, Zsrc1, Zdst  (Intel: vdpbf16ps zmm_dst, zmm_src1, zmm_src2)
// Encoding: EVEX.512.F3.0F38.W0 52 /r
#define VDPBF16PS(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x06); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x52; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

// VCVTNE2PS2BF16 Zsrc2, Zsrc1, Zdst  (Intel: vcvtne2ps2bf16 zmm_dst, zmm_src1, zmm_src2)
// Converts src2[0..15] -> dst[0..15] (low 16 BF16) and src1[0..15] -> dst[16..31] (high 16 BF16).
// Encoding: EVEX.512.F2.0F38.W0 72 /r
#define VCVTNE2PS2BF16(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x07); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

// VCVTNEPS2BF16 Zsrc, Ydst  (Intel: vcvtneps2bf16 ymm_dst, zmm_src)
// Converts 16 float32s in src -> 16 BF16s in dst (256-bit YMM).
// Encoding: EVEX.512.F3.0F38.W0 72 /r (vvvv=1111, V'=1)
#define VCVTNEPS2BF16(src, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src)>>4)&1))<<6) | ((1^(((src)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $0x7E; \
	BYTE $0x48; \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src)&7))

// VPERMQ permutation index to restore linear order [0..31] after VPUNPCKLWD/VPUNPCKHWD + VCVTNE2PS2BF16:
// Before VPERMQ: [q0(0..3), q1(8..11), q2(16..19), q3(24..27), q4(4..7), q5(12..15), q6(20..23), q7(28..31)]
// After  VPERMQ: [q0, q4, q1, q5, q2, q6, q3, q7] = [0..31]
DATA ·sdpaBF16PermQIdx+0(SB)/8, $0
DATA ·sdpaBF16PermQIdx+8(SB)/8, $4
DATA ·sdpaBF16PermQIdx+16(SB)/8, $1
DATA ·sdpaBF16PermQIdx+24(SB)/8, $5
DATA ·sdpaBF16PermQIdx+32(SB)/8, $2
DATA ·sdpaBF16PermQIdx+40(SB)/8, $6
DATA ·sdpaBF16PermQIdx+48(SB)/8, $3
DATA ·sdpaBF16PermQIdx+56(SB)/8, $7
GLOBL ·sdpaBF16PermQIdx(SB), RODATA|NOPTR, $64

// Reduce 4 ZMM accumulators (Z_A, Z_B, Z_C, Z_D) into 4 packed float32 sums in X_A[0..3].
#define BF16_REDUCE_4ZMM_TO_X(Z_A, Z_B, Z_C, Z_D, Y_A, Y_B, Y_C, Y_D, X_A, X_B, X_C, X_D) \
	VEXTRACTF32X8 $1, Z_A, Y16; \
	VEXTRACTF32X8 $1, Z_B, Y17; \
	VEXTRACTF32X8 $1, Z_C, Y18; \
	VEXTRACTF32X8 $1, Z_D, Y19; \
	VADDPS Y16, Y_A, Y_A; \
	VADDPS Y17, Y_B, Y_B; \
	VADDPS Y18, Y_C, Y_C; \
	VADDPS Y19, Y_D, Y_D; \
	VEXTRACTF32X4 $1, Y_A, X16; \
	VEXTRACTF32X4 $1, Y_B, X17; \
	VEXTRACTF32X4 $1, Y_C, X18; \
	VEXTRACTF32X4 $1, Y_D, X19; \
	VADDPS X16, X_A, X_A; \
	VADDPS X17, X_B, X_B; \
	VADDPS X18, X_C, X_C; \
	VADDPS X19, X_D, X_D; \
	VUNPCKLPS X_B, X_A, X16; \
	VUNPCKHPS X_B, X_A, X17; \
	VUNPCKLPS X_D, X_C, X18; \
	VUNPCKHPS X_D, X_C, X19; \
	VADDPS X17, X16, X16; \
	VADDPS X19, X18, X18; \
	VSHUFPS $0x44, X18, X16, X20; \
	VSHUFPS $0xEE, X18, X16, X21; \
	VADDPS X21, X20, X_A

// ============================================================================
// STAGE 1 (4 Query Rows): Native BF16 Q[4, headDim] @ K[blockKVLen, headDim]^T
// Requires headDim >= 32 and headDim % 32 == 0.
// ============================================================================
// func sdpaQKT4RowsBFloat16BF16Asm(
//     qRow0, qRow1, qRow2, qRow3 unsafe.Pointer,
//     kPtr unsafe.Pointer,
//     kvByteStride, blockKVLen, headDim int,
//     sRow0, sRow1, sRow2, sRow3 unsafe.Pointer,
// )
TEXT ·sdpaQKT4RowsBFloat16BF16Asm(SB), NOSPLIT, $32-96
	MOVQ qRow0+0(FP), R8
	MOVQ qRow1+8(FP), R9
	MOVQ qRow2+16(FP), R10
	MOVQ qRow3+24(FP), R11
	MOVQ kPtr+32(FP), R12
	MOVQ kvByteStride+40(FP), R13
	MOVQ blockKVLen+48(FP), CX
	MOVQ headDim+56(FP), BX
	MOVQ sRow0+64(FP), R14
	MOVQ sRow1+72(FP), R15
	MOVQ sRow2+80(FP), DI
	MOVQ sRow3+88(FP), BP

	TESTQ CX, CX
	JLE qkt4_bf16_done

	// Save score pointers on stack while R14/R15 hold k2/k3 in 4x4 key loop.
	CMPQ CX, $4
	JL qkt4_bf16_key2_loop

	MOVQ R14, 0(SP)
	MOVQ R15, 8(SP)
	MOVQ DI, 16(SP)
	MOVQ BP, 24(SP)

	PCALIGN $32
qkt4_bf16_key4_loop:
	CMPQ CX, $4
	JL qkt4_bf16_key4_exit

	LEAQ (R12)(R13*1), DX  // k1
	LEAQ (R12)(R13*2), R14 // k2
	LEAQ (R14)(R13*1), R15 // k3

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
	VXORPS Z12, Z12, Z12
	VXORPS Z13, Z13, Z13
	VXORPS Z14, Z14, Z14
	VXORPS Z15, Z15, Z15

	XORQ SI, SI
	MOVQ BX, AX

qkt4_bf16_k4_d64_loop:
	CMPQ AX, $64
	JL qkt4_bf16_k4_d32_check

	// First 32 BF16 (64 bytes)
	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R9)(SI*1), Z17
	VMOVDQU32 0(R10)(SI*1), Z18
	VMOVDQU32 0(R11)(SI*1), Z19
	VMOVDQU32 0(R12)(SI*1), Z20
	VMOVDQU32 0(DX)(SI*1), Z21
	VMOVDQU32 0(R14)(SI*1), Z22
	VMOVDQU32 0(R15)(SI*1), Z23

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(21, 16, 1)
	VDPBF16PS(22, 16, 2)
	VDPBF16PS(23, 16, 3)

	VDPBF16PS(20, 17, 4)
	VDPBF16PS(21, 17, 5)
	VDPBF16PS(22, 17, 6)
	VDPBF16PS(23, 17, 7)

	VDPBF16PS(20, 18, 8)
	VDPBF16PS(21, 18, 9)
	VDPBF16PS(22, 18, 10)
	VDPBF16PS(23, 18, 11)

	VDPBF16PS(20, 19, 12)
	VDPBF16PS(21, 19, 13)
	VDPBF16PS(22, 19, 14)
	VDPBF16PS(23, 19, 15)

	// Second 32 BF16 (64 bytes)
	VMOVDQU32 64(R8)(SI*1), Z24
	VMOVDQU32 64(R9)(SI*1), Z25
	VMOVDQU32 64(R10)(SI*1), Z26
	VMOVDQU32 64(R11)(SI*1), Z27
	VMOVDQU32 64(R12)(SI*1), Z28
	VMOVDQU32 64(DX)(SI*1), Z29
	VMOVDQU32 64(R14)(SI*1), Z30
	VMOVDQU32 64(R15)(SI*1), Z31

	VDPBF16PS(28, 24, 0)
	VDPBF16PS(29, 24, 1)
	VDPBF16PS(30, 24, 2)
	VDPBF16PS(31, 24, 3)

	VDPBF16PS(28, 25, 4)
	VDPBF16PS(29, 25, 5)
	VDPBF16PS(30, 25, 6)
	VDPBF16PS(31, 25, 7)

	VDPBF16PS(28, 26, 8)
	VDPBF16PS(29, 26, 9)
	VDPBF16PS(30, 26, 10)
	VDPBF16PS(31, 26, 11)

	VDPBF16PS(28, 27, 12)
	VDPBF16PS(29, 27, 13)
	VDPBF16PS(30, 27, 14)
	VDPBF16PS(31, 27, 15)

	ADDQ $128, SI
	SUBQ $64, AX
	JMP qkt4_bf16_k4_d64_loop

qkt4_bf16_k4_d32_check:
	CMPQ AX, $32
	JL qkt4_bf16_k4_reduce

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R9)(SI*1), Z17
	VMOVDQU32 0(R10)(SI*1), Z18
	VMOVDQU32 0(R11)(SI*1), Z19
	VMOVDQU32 0(R12)(SI*1), Z20
	VMOVDQU32 0(DX)(SI*1), Z21
	VMOVDQU32 0(R14)(SI*1), Z22
	VMOVDQU32 0(R15)(SI*1), Z23

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(21, 16, 1)
	VDPBF16PS(22, 16, 2)
	VDPBF16PS(23, 16, 3)
	VDPBF16PS(20, 17, 4)
	VDPBF16PS(21, 17, 5)
	VDPBF16PS(22, 17, 6)
	VDPBF16PS(23, 17, 7)
	VDPBF16PS(20, 18, 8)
	VDPBF16PS(21, 18, 9)
	VDPBF16PS(22, 18, 10)
	VDPBF16PS(23, 18, 11)
	VDPBF16PS(20, 19, 12)
	VDPBF16PS(21, 19, 13)
	VDPBF16PS(22, 19, 14)
	VDPBF16PS(23, 19, 15)

qkt4_bf16_k4_reduce:
	BF16_REDUCE_4ZMM_TO_X(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	BF16_REDUCE_4ZMM_TO_X(Z4, Z5, Z6, Z7, Y4, Y5, Y6, Y7, X4, X5, X6, X7)
	BF16_REDUCE_4ZMM_TO_X(Z8, Z9, Z10, Z11, Y8, Y9, Y10, Y11, X8, X9, X10, X11)
	BF16_REDUCE_4ZMM_TO_X(Z12, Z13, Z14, Z15, Y12, Y13, Y14, Y15, X12, X13, X14, X15)

	MOVQ 0(SP), R14
	MOVQ 8(SP), R15
	MOVQ 16(SP), DI
	MOVQ 24(SP), BP

	VMOVUPS X0, (R14)
	VMOVUPS X4, (R15)
	VMOVUPS X8, (DI)
	VMOVUPS X12, (BP)

	ADDQ $16, R14
	ADDQ $16, R15
	ADDQ $16, DI
	ADDQ $16, BP
	MOVQ R14, 0(SP)
	MOVQ R15, 8(SP)
	MOVQ DI, 16(SP)
	MOVQ BP, 24(SP)

	LEAQ (R12)(R13*4), R12
	SUBQ $4, CX
	JMP qkt4_bf16_key4_loop

qkt4_bf16_key4_exit:
	MOVQ 0(SP), R14
	MOVQ 8(SP), R15
	MOVQ 16(SP), DI
	MOVQ 24(SP), BP

qkt4_bf16_key2_loop:
	CMPQ CX, $2
	JL qkt4_bf16_key1_rem

	LEAQ (R12)(R13*1), DX

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7

	XORQ SI, SI
	MOVQ BX, AX

qkt4_bf16_k2_d32_loop:
	CMPQ AX, $32
	JL qkt4_bf16_k2_reduce

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R9)(SI*1), Z17
	VMOVDQU32 0(R10)(SI*1), Z18
	VMOVDQU32 0(R11)(SI*1), Z19
	VMOVDQU32 0(R12)(SI*1), Z20
	VMOVDQU32 0(DX)(SI*1), Z21

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(21, 16, 1)
	VDPBF16PS(20, 17, 2)
	VDPBF16PS(21, 17, 3)
	VDPBF16PS(20, 18, 4)
	VDPBF16PS(21, 18, 5)
	VDPBF16PS(20, 19, 6)
	VDPBF16PS(21, 19, 7)

	ADDQ $64, SI
	SUBQ $32, AX
	JMP qkt4_bf16_k2_d32_loop

qkt4_bf16_k2_reduce:
	BF16_REDUCE_4ZMM_TO_X(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	BF16_REDUCE_4ZMM_TO_X(Z4, Z5, Z6, Z7, Y4, Y5, Y6, Y7, X4, X5, X6, X7)

	VMOVSD X0, (R14)
	VEXTRACTF32X4 $0, Y0, X16
	VMOVHPS X16, (R15)
	VMOVSD X4, (DI)
	VEXTRACTF32X4 $0, Y4, X17
	VMOVHPS X17, (BP)

	ADDQ $8, R14
	ADDQ $8, R15
	ADDQ $8, DI
	ADDQ $8, BP
	LEAQ (R12)(R13*2), R12
	SUBQ $2, CX
	JMP qkt4_bf16_key2_loop

qkt4_bf16_key1_rem:
	TESTQ CX, CX
	JLE qkt4_bf16_done

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	XORQ SI, SI
	MOVQ BX, AX

qkt4_bf16_k1_d32_loop:
	CMPQ AX, $32
	JL qkt4_bf16_k1_reduce

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R9)(SI*1), Z17
	VMOVDQU32 0(R10)(SI*1), Z18
	VMOVDQU32 0(R11)(SI*1), Z19
	VMOVDQU32 0(R12)(SI*1), Z20

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(20, 17, 1)
	VDPBF16PS(20, 18, 2)
	VDPBF16PS(20, 19, 3)

	ADDQ $64, SI
	SUBQ $32, AX
	JMP qkt4_bf16_k1_d32_loop

qkt4_bf16_k1_reduce:
	BF16_REDUCE_4ZMM_TO_X(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	VPERMILPS $0x01, X0, X1
	VPERMILPS $0x02, X0, X2
	VPERMILPS $0x03, X0, X3
	VMOVSS X0, (R14)
	VMOVSS X1, (R15)
	VMOVSS X2, (DI)
	VMOVSS X3, (BP)

qkt4_bf16_done:
	VZEROUPPER
	RET

// ============================================================================
// STAGE 1 (1 Query Row): Native BF16 Q[1, headDim] @ K[blockKVLen, headDim]^T
// Requires headDim >= 32 and headDim % 32 == 0.
// ============================================================================
// func sdpaQKT1RowBFloat16BF16Asm(
//     qRow0, kPtr unsafe.Pointer,
//     kvByteStride, blockKVLen, headDim int,
//     sRow0 unsafe.Pointer,
// )
TEXT ·sdpaQKT1RowBFloat16BF16Asm(SB), NOSPLIT, $0-48
	MOVQ qRow0+0(FP), R8
	MOVQ kPtr+8(FP), R12
	MOVQ kvByteStride+16(FP), R13
	MOVQ blockKVLen+24(FP), CX
	MOVQ headDim+32(FP), BX
	MOVQ sRow0+40(FP), R14

	TESTQ CX, CX
	JLE qkt1_bf16_done

	PCALIGN $32
qkt1_bf16_k4_loop:
	CMPQ CX, $4
	JL qkt1_bf16_k1_loop

	LEAQ (R12)(R13*1), DX
	LEAQ (R12)(R13*2), R9
	LEAQ (R9)(R13*1), R10

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	XORQ SI, SI
	MOVQ BX, AX

qkt1_bf16_k4_d64_loop:
	CMPQ AX, $64
	JL qkt1_bf16_k4_d32_check

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R12)(SI*1), Z20
	VMOVDQU32 0(DX)(SI*1), Z21
	VMOVDQU32 0(R9)(SI*1), Z22
	VMOVDQU32 0(R10)(SI*1), Z23

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(21, 16, 1)
	VDPBF16PS(22, 16, 2)
	VDPBF16PS(23, 16, 3)

	VMOVDQU32 64(R8)(SI*1), Z17
	VMOVDQU32 64(R12)(SI*1), Z24
	VMOVDQU32 64(DX)(SI*1), Z25
	VMOVDQU32 64(R9)(SI*1), Z26
	VMOVDQU32 64(R10)(SI*1), Z27

	VDPBF16PS(24, 17, 0)
	VDPBF16PS(25, 17, 1)
	VDPBF16PS(26, 17, 2)
	VDPBF16PS(27, 17, 3)

	ADDQ $128, SI
	SUBQ $64, AX
	JMP qkt1_bf16_k4_d64_loop

qkt1_bf16_k4_d32_check:
	CMPQ AX, $32
	JL qkt1_bf16_k4_reduce

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R12)(SI*1), Z20
	VMOVDQU32 0(DX)(SI*1), Z21
	VMOVDQU32 0(R9)(SI*1), Z22
	VMOVDQU32 0(R10)(SI*1), Z23

	VDPBF16PS(20, 16, 0)
	VDPBF16PS(21, 16, 1)
	VDPBF16PS(22, 16, 2)
	VDPBF16PS(23, 16, 3)

qkt1_bf16_k4_reduce:
	BF16_REDUCE_4ZMM_TO_X(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	VMOVUPS X0, (R14)
	ADDQ $16, R14
	LEAQ (R12)(R13*4), R12
	SUBQ $4, CX
	JMP qkt1_bf16_k4_loop

qkt1_bf16_k1_loop:
	TESTQ CX, CX
	JLE qkt1_bf16_done

	VXORPS Z0, Z0, Z0
	XORQ SI, SI
	MOVQ BX, AX

qkt1_bf16_k1_d32_loop:
	CMPQ AX, $32
	JL qkt1_bf16_k1_reduce

	VMOVDQU32 0(R8)(SI*1), Z16
	VMOVDQU32 0(R12)(SI*1), Z20
	VDPBF16PS(20, 16, 0)

	ADDQ $64, SI
	SUBQ $32, AX
	JMP qkt1_bf16_k1_d32_loop

qkt1_bf16_k1_reduce:
	VEXTRACTF32X8 $1, Z0, Y16
	VADDPS Y16, Y0, Y0
	VEXTRACTF32X4 $1, Y0, X16
	VADDPS X16, X0, X0
	VPERMILPS $0x4E, X0, X16
	VADDPS X16, X0, X0
	VPERMILPS $0xB1, X0, X16
	VADDPS X16, X0, X0
	VMOVSS X0, (R14)

	ADDQ $4, R14
	ADDQ R13, R12
	DECQ CX
	JMP qkt1_bf16_k1_loop

qkt1_bf16_done:
	VZEROUPPER
	RET

// ============================================================================
// Helper: Convert float32 softmax probabilities [0..n) -> BF16 [0..n),
// zero-padding dst[n] when n is odd so VPBROADCASTD pair loads stay clean.
// ============================================================================
// func sdpaF32ToBF16RowAVX512Asm(srcF32, dstBF16 unsafe.Pointer, n int)
TEXT ·sdpaF32ToBF16RowAVX512Asm(SB), NOSPLIT, $0-24
	MOVQ srcF32+0(FP), SI
	MOVQ dstBF16+8(FP), DI
	MOVQ n+16(FP), CX

	TESTQ CX, CX
	JLE f32tobf16_done

	MOVQ CX, R8 // save original n for odd zero-pad check

f32tobf16_loop32:
	CMPQ CX, $32
	JL f32tobf16_check16

	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VCVTNE2PS2BF16(0, 1, 2)
	VMOVDQU32 Z2, 0(DI)

	ADDQ $128, SI
	ADDQ $64, DI
	SUBQ $32, CX
	JMP f32tobf16_loop32

f32tobf16_check16:
	CMPQ CX, $16
	JL f32tobf16_tail

	VMOVUPS 0(SI), Z0
	VCVTNEPS2BF16(0, 1)
	VMOVDQU32 Y1, 0(DI)

	ADDQ $64, SI
	ADDQ $32, DI
	SUBQ $16, CX

f32tobf16_tail:
	TESTQ CX, CX
	JLE f32tobf16_pad

f32tobf16_scalar_loop:
	// Round-to-nearest-even float32 -> BF16:
	// bits = *(uint32*)SI; rounding = 0x7FFF + ((bits >> 16) & 1); bf16 = (bits + rounding) >> 16
	MOVL 0(SI), AX
	MOVL AX, DX
	SHRL $16, DX
	ANDL $1, DX
	ADDL $0x7FFF, DX
	ADDL DX, AX
	SHRL $16, AX
	MOVW AX, 0(DI)

	ADDQ $4, SI
	ADDQ $2, DI
	DECQ CX
	JNZ f32tobf16_scalar_loop

f32tobf16_pad:
	TESTQ $1, R8
	JZ f32tobf16_done
	MOVW $0, 0(DI)

f32tobf16_done:
	VZEROUPPER
	RET

// ============================================================================
// STAGE 3 (4 Query Rows): Native BF16 P[4, blockKVLen] @ V[blockKVLen, headDim] -> Out[4, headDim] BF16
// Requires headDim >= 32 and headDim % 32 == 0, and sRow0..sRow3 BF16 padded with 0 at blockKVLen if odd.
// Uses VDPBF16PS with VPUNPCKLWD/VPUNPCKHWD on V pairs + VCVTNE2PS2BF16 + VPERMQ on store!
// ============================================================================
// func sdpaValueAccum4RowsBFloat16BF16Asm(
//     sRow0, sRow1, sRow2, sRow3 unsafe.Pointer, // BF16 probabilities (even-padded)
//     vPtr unsafe.Pointer,                       // BF16 V matrix
//     blockKVLen, kvByteStride, headDim int,
//     outRow0, outRow1, outRow2, outRow3 unsafe.Pointer, // BF16 output rows
// )
TEXT ·sdpaValueAccum4RowsBFloat16BF16Asm(SB), NOSPLIT, $8-96
	MOVQ blockKVLen+40(FP), BX
	MOVQ kvByteStride+48(FP), R13
	MOVQ headDim+56(FP), AX
	MOVQ outRow0+64(FP), R14
	MOVQ outRow1+72(FP), R15
	MOVQ outRow2+80(FP), DI
	MOVQ outRow3+88(FP), BP

	TESTQ BX, BX
	JLE val4_bf16_done

	VMOVDQU64 ·sdpaBF16PermQIdx(SB), Z31

	XORQ DX, DX // DX = d byte offset (2 bytes per BF16)

val4_bf16_d64_loop:
	CMPQ AX, $64
	JL val4_bf16_d32_check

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
	VXORPS Z12, Z12, Z12
	VXORPS Z13, Z13, Z13
	VXORPS Z14, Z14, Z14
	VXORPS Z15, Z15, Z15

	MOVQ sRow0+0(FP), R8
	MOVQ sRow1+8(FP), R9
	MOVQ sRow2+16(FP), R10
	MOVQ sRow3+24(FP), R11
	MOVQ vPtr+32(FP), R12
	ADDQ DX, R12
	MOVQ BX, CX

	PCALIGN $32
val4_bf16_d64_k2_loop:
	CMPQ CX, $2
	JL val4_bf16_d64_k1_rem

	VPBROADCASTD 0(R8), Z16
	VPBROADCASTD 0(R9), Z17
	VPBROADCASTD 0(R10), Z18
	VPBROADCASTD 0(R11), Z19

	// First 32 BF16 cols (d..d+31)
	VMOVDQU32 0(R12), Z20
	VMOVDQU32 0(R12)(R13*1), Z21
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23

	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)
	VDPBF16PS(22, 17, 4)
	VDPBF16PS(23, 17, 5)
	VDPBF16PS(22, 18, 8)
	VDPBF16PS(23, 18, 9)
	VDPBF16PS(22, 19, 12)
	VDPBF16PS(23, 19, 13)

	// Second 32 BF16 cols (d+32..d+63)
	VMOVDQU32 64(R12), Z24
	VMOVDQU32 64(R12)(R13*1), Z25
	VPUNPCKLWD Z25, Z24, Z26
	VPUNPCKHWD Z25, Z24, Z27

	VDPBF16PS(26, 16, 2)
	VDPBF16PS(27, 16, 3)
	VDPBF16PS(26, 17, 6)
	VDPBF16PS(27, 17, 7)
	VDPBF16PS(26, 18, 10)
	VDPBF16PS(27, 18, 11)
	VDPBF16PS(26, 19, 14)
	VDPBF16PS(27, 19, 15)

	ADDQ $4, R8
	ADDQ $4, R9
	ADDQ $4, R10
	ADDQ $4, R11
	LEAQ (R12)(R13*2), R12
	SUBQ $2, CX
	JMP val4_bf16_d64_k2_loop

val4_bf16_d64_k1_rem:
	TESTQ CX, CX
	JLE val4_bf16_d64_store

	// Odd final key: sRow*[k] is followed by 0 (padded); zero Z21 so V[k+1] is never read.
	VPBROADCASTD 0(R8), Z16
	VPBROADCASTD 0(R9), Z17
	VPBROADCASTD 0(R10), Z18
	VPBROADCASTD 0(R11), Z19
	VPXORD Z21, Z21, Z21

	VMOVDQU32 0(R12), Z20
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)
	VDPBF16PS(22, 17, 4)
	VDPBF16PS(23, 17, 5)
	VDPBF16PS(22, 18, 8)
	VDPBF16PS(23, 18, 9)
	VDPBF16PS(22, 19, 12)
	VDPBF16PS(23, 19, 13)

	VMOVDQU32 64(R12), Z24
	VPUNPCKLWD Z21, Z24, Z26
	VPUNPCKHWD Z21, Z24, Z27
	VDPBF16PS(26, 16, 2)
	VDPBF16PS(27, 16, 3)
	VDPBF16PS(26, 17, 6)
	VDPBF16PS(27, 17, 7)
	VDPBF16PS(26, 18, 10)
	VDPBF16PS(27, 18, 11)
	VDPBF16PS(26, 19, 14)
	VDPBF16PS(27, 19, 15)

val4_bf16_d64_store:
	// Convert pairs of F32 accumulators -> BF16, un-permute with Z31, and store 128 bytes per row.
	VCVTNE2PS2BF16(0, 1, 20)
	VPERMQ Z20, Z31, Z20
	VMOVDQU32 Z20, 0(R14)(DX*1)
	VCVTNE2PS2BF16(2, 3, 21)
	VPERMQ Z21, Z31, Z21
	VMOVDQU32 Z21, 64(R14)(DX*1)

	VCVTNE2PS2BF16(4, 5, 22)
	VPERMQ Z22, Z31, Z22
	VMOVDQU32 Z22, 0(R15)(DX*1)
	VCVTNE2PS2BF16(6, 7, 23)
	VPERMQ Z23, Z31, Z23
	VMOVDQU32 Z23, 64(R15)(DX*1)

	VCVTNE2PS2BF16(8, 9, 24)
	VPERMQ Z24, Z31, Z24
	VMOVDQU32 Z24, 0(DI)(DX*1)
	VCVTNE2PS2BF16(10, 11, 25)
	VPERMQ Z25, Z31, Z25
	VMOVDQU32 Z25, 64(DI)(DX*1)

	VCVTNE2PS2BF16(12, 13, 26)
	VPERMQ Z26, Z31, Z26
	VMOVDQU32 Z26, 0(BP)(DX*1)
	VCVTNE2PS2BF16(14, 15, 27)
	VPERMQ Z27, Z31, Z27
	VMOVDQU32 Z27, 64(BP)(DX*1)

	ADDQ $128, DX
	SUBQ $64, AX
	JMP val4_bf16_d64_loop

val4_bf16_d32_check:
	CMPQ AX, $32
	JL val4_bf16_done

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z8, Z8, Z8
	VXORPS Z9, Z9, Z9
	VXORPS Z12, Z12, Z12
	VXORPS Z13, Z13, Z13

	MOVQ sRow0+0(FP), R8
	MOVQ sRow1+8(FP), R9
	MOVQ sRow2+16(FP), R10
	MOVQ sRow3+24(FP), R11
	MOVQ vPtr+32(FP), R12
	ADDQ DX, R12
	MOVQ BX, CX

val4_bf16_d32_k2_loop:
	CMPQ CX, $2
	JL val4_bf16_d32_k1_rem

	VPBROADCASTD 0(R8), Z16
	VPBROADCASTD 0(R9), Z17
	VPBROADCASTD 0(R10), Z18
	VPBROADCASTD 0(R11), Z19

	VMOVDQU32 0(R12), Z20
	VMOVDQU32 0(R12)(R13*1), Z21
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23

	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)
	VDPBF16PS(22, 17, 4)
	VDPBF16PS(23, 17, 5)
	VDPBF16PS(22, 18, 8)
	VDPBF16PS(23, 18, 9)
	VDPBF16PS(22, 19, 12)
	VDPBF16PS(23, 19, 13)

	ADDQ $4, R8
	ADDQ $4, R9
	ADDQ $4, R10
	ADDQ $4, R11
	LEAQ (R12)(R13*2), R12
	SUBQ $2, CX
	JMP val4_bf16_d32_k2_loop

val4_bf16_d32_k1_rem:
	TESTQ CX, CX
	JLE val4_bf16_d32_store

	VPBROADCASTD 0(R8), Z16
	VPBROADCASTD 0(R9), Z17
	VPBROADCASTD 0(R10), Z18
	VPBROADCASTD 0(R11), Z19
	VPXORD Z21, Z21, Z21

	VMOVDQU32 0(R12), Z20
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)
	VDPBF16PS(22, 17, 4)
	VDPBF16PS(23, 17, 5)
	VDPBF16PS(22, 18, 8)
	VDPBF16PS(23, 18, 9)
	VDPBF16PS(22, 19, 12)
	VDPBF16PS(23, 19, 13)

val4_bf16_d32_store:
	VCVTNE2PS2BF16(0, 1, 20)
	VPERMQ Z20, Z31, Z20
	VMOVDQU32 Z20, 0(R14)(DX*1)

	VCVTNE2PS2BF16(4, 5, 22)
	VPERMQ Z22, Z31, Z22
	VMOVDQU32 Z22, 0(R15)(DX*1)

	VCVTNE2PS2BF16(8, 9, 24)
	VPERMQ Z24, Z31, Z24
	VMOVDQU32 Z24, 0(DI)(DX*1)

	VCVTNE2PS2BF16(12, 13, 26)
	VPERMQ Z26, Z31, Z26
	VMOVDQU32 Z26, 0(BP)(DX*1)

val4_bf16_done:
	VZEROUPPER
	RET

// ============================================================================
// STAGE 3 (1 Query Row): Native BF16 P[1, blockKVLen] @ V[blockKVLen, headDim] -> Out[1, headDim] BF16
// Requires headDim >= 32 and headDim % 32 == 0.
// ============================================================================
// func sdpaValueAccum1RowBFloat16BF16Asm(
//     sRow0, vPtr unsafe.Pointer,
//     blockKVLen, kvByteStride, headDim int,
//     outRow0 unsafe.Pointer,
// )
TEXT ·sdpaValueAccum1RowBFloat16BF16Asm(SB), NOSPLIT, $0-48
	MOVQ blockKVLen+16(FP), BX
	MOVQ kvByteStride+24(FP), R13
	MOVQ headDim+32(FP), AX
	MOVQ outRow0+40(FP), R14

	TESTQ BX, BX
	JLE val1_bf16_done

	VMOVDQU64 ·sdpaBF16PermQIdx(SB), Z31
	XORQ DX, DX

val1_bf16_d128_loop:
	CMPQ AX, $128
	JL val1_bf16_d32_loop

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7

	MOVQ sRow0+0(FP), R8
	MOVQ vPtr+8(FP), R12
	ADDQ DX, R12
	MOVQ BX, CX

	PCALIGN $32
val1_bf16_d128_k2_loop:
	CMPQ CX, $2
	JL val1_bf16_d128_k1_rem

	VPBROADCASTD 0(R8), Z16

	VMOVDQU32 0(R12), Z20
	VMOVDQU32 0(R12)(R13*1), Z21
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)

	VMOVDQU32 64(R12), Z24
	VMOVDQU32 64(R12)(R13*1), Z25
	VPUNPCKLWD Z25, Z24, Z26
	VPUNPCKHWD Z25, Z24, Z27
	VDPBF16PS(26, 16, 2)
	VDPBF16PS(27, 16, 3)

	VMOVDQU32 128(R12), Z20
	VMOVDQU32 128(R12)(R13*1), Z21
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 4)
	VDPBF16PS(23, 16, 5)

	VMOVDQU32 192(R12), Z24
	VMOVDQU32 192(R12)(R13*1), Z25
	VPUNPCKLWD Z25, Z24, Z26
	VPUNPCKHWD Z25, Z24, Z27
	VDPBF16PS(26, 16, 6)
	VDPBF16PS(27, 16, 7)

	ADDQ $4, R8
	LEAQ (R12)(R13*2), R12
	SUBQ $2, CX
	JMP val1_bf16_d128_k2_loop

val1_bf16_d128_k1_rem:
	TESTQ CX, CX
	JLE val1_bf16_d128_store

	VPBROADCASTD 0(R8), Z16
	VPXORD Z21, Z21, Z21

	VMOVDQU32 0(R12), Z20
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)

	VMOVDQU32 64(R12), Z24
	VPUNPCKLWD Z21, Z24, Z26
	VPUNPCKHWD Z21, Z24, Z27
	VDPBF16PS(26, 16, 2)
	VDPBF16PS(27, 16, 3)

	VMOVDQU32 128(R12), Z20
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 4)
	VDPBF16PS(23, 16, 5)

	VMOVDQU32 192(R12), Z24
	VPUNPCKLWD Z21, Z24, Z26
	VPUNPCKHWD Z21, Z24, Z27
	VDPBF16PS(26, 16, 6)
	VDPBF16PS(27, 16, 7)

val1_bf16_d128_store:
	VCVTNE2PS2BF16(0, 1, 20)
	VPERMQ Z20, Z31, Z20
	VMOVDQU32 Z20, 0(R14)(DX*1)

	VCVTNE2PS2BF16(2, 3, 21)
	VPERMQ Z21, Z31, Z21
	VMOVDQU32 Z21, 64(R14)(DX*1)

	VCVTNE2PS2BF16(4, 5, 22)
	VPERMQ Z22, Z31, Z22
	VMOVDQU32 Z22, 128(R14)(DX*1)

	VCVTNE2PS2BF16(6, 7, 23)
	VPERMQ Z23, Z31, Z23
	VMOVDQU32 Z23, 192(R14)(DX*1)

	ADDQ $256, DX
	SUBQ $128, AX
	JMP val1_bf16_d128_loop

val1_bf16_d32_loop:
	CMPQ AX, $32
	JL val1_bf16_done

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1

	MOVQ sRow0+0(FP), R8
	MOVQ vPtr+8(FP), R12
	ADDQ DX, R12
	MOVQ BX, CX

val1_bf16_d32_k2_loop:
	CMPQ CX, $2
	JL val1_bf16_d32_k1_rem

	VPBROADCASTD 0(R8), Z16
	VMOVDQU32 0(R12), Z20
	VMOVDQU32 0(R12)(R13*1), Z21
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)

	ADDQ $4, R8
	LEAQ (R12)(R13*2), R12
	SUBQ $2, CX
	JMP val1_bf16_d32_k2_loop

val1_bf16_d32_k1_rem:
	TESTQ CX, CX
	JLE val1_bf16_d32_store

	VPBROADCASTD 0(R8), Z16
	VPXORD Z21, Z21, Z21
	VMOVDQU32 0(R12), Z20
	VPUNPCKLWD Z21, Z20, Z22
	VPUNPCKHWD Z21, Z20, Z23
	VDPBF16PS(22, 16, 0)
	VDPBF16PS(23, 16, 1)

val1_bf16_d32_store:
	VCVTNE2PS2BF16(0, 1, 20)
	VPERMQ Z20, Z31, Z20
	VMOVDQU32 Z20, 0(R14)(DX*1)

	ADDQ $64, DX
	SUBQ $32, AX
	JMP val1_bf16_d32_loop

val1_bf16_done:
	VZEROUPPER
	RET
