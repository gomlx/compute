// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// ============================================================================
// AVX2 + F16C Binary Trailing & Mid/Contiguous Kernels (Float16)
// ============================================================================
// Uses pure-VEX YMM VCVTPH2PS (8x F16->F32) and VCVTPS2PH $0 (8x F32->F16 RNE).

#define BINARY_TRAILING_RHS_BODY_F16_AVX2(VOP, SOP) \
	MOVQ vec+0(FP), SI \
	MOVQ scalar+8(FP), DX \
	MOVQ out+16(FP), DI \
	MOVQ A+24(FP), R8 \
	MOVQ B+32(FP), R9 \
	TESTQ R8, R8 \
	JLE done \
	TESTQ R9, R9 \
	JLE done \
	CMPQ R9, $16 \
	JE row_loop_16 \
	MOVQ R9, R11 \
	SHRQ $5, R11 \
	MOVQ R9, R12 \
	SHRQ $3, R12 \
	ANDQ $3, R12 \
row_loop: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Y0 \
	MOVQ R11, CX \
	TESTQ CX, CX \
	JZ tail8 \
loop32: \
	VCVTPH2PS (SI), Y1 \
	VCVTPH2PS 16(SI), Y2 \
	VCVTPH2PS 32(SI), Y3 \
	VCVTPH2PS 48(SI), Y4 \
	VOP Y0, Y1, Y1 \
	VOP Y0, Y2, Y2 \
	VOP Y0, Y3, Y3 \
	VOP Y0, Y4, Y4 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VCVTPS2PH $0, Y3, X3 \
	VCVTPS2PH $0, Y4, X4 \
	VMOVDQU X1, (DI) \
	VMOVDQU X2, 16(DI) \
	VMOVDQU X3, 32(DI) \
	VMOVDQU X4, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, DI \
	DECQ CX \
	JNZ loop32 \
tail8: \
	MOVQ R12, CX \
	TESTQ CX, CX \
	JZ tail4 \
loop8: \
	VCVTPH2PS (SI), Y1 \
	VOP Y0, Y1, Y1 \
	VCVTPS2PH $0, Y1, X1 \
	VMOVDQU X1, (DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
	DECQ CX \
	JNZ loop8 \
tail4: \
	TESTQ $4, R9 \
	JZ tail1 \
	VCVTPH2PS (SI), X1 \
	VOP X0, X1, X1 \
	VCVTPS2PH $0, X1, X1 \
	VMOVQ X1, (DI) \
	ADDQ $8, SI \
	ADDQ $8, DI \
tail1: \
	MOVQ R9, CX \
	ANDQ $3, CX \
	JZ next_row \
scalar_loop: \
	MOVWLZX (SI), AX \
	VMOVD AX, X1 \
	VCVTPH2PS X1, X1 \
	SOP X0, X1, X1 \
	VCVTPS2PH $0, X1, X1 \
	VMOVD X1, AX \
	MOVW AX, (DI) \
	ADDQ $2, SI \
	ADDQ $2, DI \
	DECQ CX \
	JNZ scalar_loop \
next_row: \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop \
	JMP done \
row_loop_16: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Y0 \
	VCVTPH2PS (SI), Y1 \
	VCVTPH2PS 16(SI), Y2 \
	VOP Y0, Y1, Y1 \
	VOP Y0, Y2, Y2 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VMOVDQU X1, (DI) \
	VMOVDQU X2, 16(DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop_16 \
done: \
	VZEROUPPER \
	RET

#define BINARY_TRAILING_LHS_BODY_F16_AVX2(VOP, SOP) \
	MOVQ vec+0(FP), SI \
	MOVQ scalar+8(FP), DX \
	MOVQ out+16(FP), DI \
	MOVQ A+24(FP), R8 \
	MOVQ B+32(FP), R9 \
	TESTQ R8, R8 \
	JLE done \
	TESTQ R9, R9 \
	JLE done \
	CMPQ R9, $16 \
	JE row_loop_16 \
	MOVQ R9, R11 \
	SHRQ $5, R11 \
	MOVQ R9, R12 \
	SHRQ $3, R12 \
	ANDQ $3, R12 \
row_loop: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Y0 \
	MOVQ R11, CX \
	TESTQ CX, CX \
	JZ tail8 \
loop32: \
	VCVTPH2PS (SI), Y1 \
	VCVTPH2PS 16(SI), Y2 \
	VCVTPH2PS 32(SI), Y3 \
	VCVTPH2PS 48(SI), Y4 \
	VOP Y1, Y0, Y1 \
	VOP Y2, Y0, Y2 \
	VOP Y3, Y0, Y3 \
	VOP Y4, Y0, Y4 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VCVTPS2PH $0, Y3, X3 \
	VCVTPS2PH $0, Y4, X4 \
	VMOVDQU X1, (DI) \
	VMOVDQU X2, 16(DI) \
	VMOVDQU X3, 32(DI) \
	VMOVDQU X4, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, DI \
	DECQ CX \
	JNZ loop32 \
tail8: \
	MOVQ R12, CX \
	TESTQ CX, CX \
	JZ tail4 \
loop8: \
	VCVTPH2PS (SI), Y1 \
	VOP Y1, Y0, Y1 \
	VCVTPS2PH $0, Y1, X1 \
	VMOVDQU X1, (DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
	DECQ CX \
	JNZ loop8 \
tail4: \
	TESTQ $4, R9 \
	JZ tail1 \
	VCVTPH2PS (SI), X1 \
	VOP X1, X0, X1 \
	VCVTPS2PH $0, X1, X1 \
	VMOVQ X1, (DI) \
	ADDQ $8, SI \
	ADDQ $8, DI \
tail1: \
	MOVQ R9, CX \
	ANDQ $3, CX \
	JZ next_row \
scalar_loop: \
	MOVWLZX (SI), AX \
	VMOVD AX, X1 \
	VCVTPH2PS X1, X1 \
	SOP X1, X0, X1 \
	VCVTPS2PH $0, X1, X1 \
	VMOVD X1, AX \
	MOVW AX, (DI) \
	ADDQ $2, SI \
	ADDQ $2, DI \
	DECQ CX \
	JNZ scalar_loop \
next_row: \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop \
	JMP done \
row_loop_16: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Y0 \
	VCVTPH2PS (SI), Y1 \
	VCVTPH2PS 16(SI), Y2 \
	VOP Y1, Y0, Y1 \
	VOP Y2, Y0, Y2 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VMOVDQU X1, (DI) \
	VMOVDQU X2, 16(DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop_16 \
done: \
	VZEROUPPER \
	RET

TEXT ·binaryTrailingAddFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX2(VADDPS, VADDSS)

TEXT ·binaryTrailingSubRHSFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX2(VSUBPS, VSUBSS)

TEXT ·binaryTrailingSubLHSFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_LHS_BODY_F16_AVX2(VSUBPS, VSUBSS)

TEXT ·binaryTrailingMulFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX2(VMULPS, VMULSS)

TEXT ·binaryTrailingDivRHSFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX2(VDIVPS, VDIVSS)

TEXT ·binaryTrailingDivLHSFloat16AVX2(SB), NOSPLIT, $0-40
	BINARY_TRAILING_LHS_BODY_F16_AVX2(VDIVPS, VDIVSS)

#define BINARY_MID_RHS_BODY_F16_AVX2(VOP, SOP) \
	MOVQ vec+0(FP), SI \
	MOVQ bcast+8(FP), DX \
	MOVQ out+16(FP), DI \
	MOVQ A+24(FP), R8 \
	MOVQ B+32(FP), R9 \
	MOVQ C+40(FP), R10 \
	TESTQ R8, R8 \
	JLE done \
	TESTQ R9, R9 \
	JLE done \
	TESTQ R10, R10 \
	JLE done \
a_loop: \
	MOVQ R9, R11 \
b_loop: \
	MOVQ DX, BX \
	MOVQ R10, CX \
	SHRQ $5, CX \
	JZ tail8 \
c32_loop: \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS 16(SI), Y1 \
	VCVTPH2PS 32(SI), Y2 \
	VCVTPH2PS 48(SI), Y3 \
	VCVTPH2PS (BX), Y4 \
	VCVTPH2PS 16(BX), Y5 \
	VCVTPH2PS 32(BX), Y6 \
	VCVTPH2PS 48(BX), Y7 \
	VOP Y4, Y0, Y0 \
	VOP Y5, Y1, Y1 \
	VOP Y6, Y2, Y2 \
	VOP Y7, Y3, Y3 \
	VCVTPS2PH $0, Y0, X0 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VCVTPS2PH $0, Y3, X3 \
	VMOVDQU X0, (DI) \
	VMOVDQU X1, 16(DI) \
	VMOVDQU X2, 32(DI) \
	VMOVDQU X3, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, BX \
	ADDQ $64, DI \
	DECQ CX \
	JNZ c32_loop \
tail8: \
	MOVQ R10, CX \
	SHRQ $3, CX \
	ANDQ $3, CX \
	JZ tail4 \
c8_loop: \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS (BX), Y4 \
	VOP Y4, Y0, Y0 \
	VCVTPS2PH $0, Y0, X0 \
	VMOVDQU X0, (DI) \
	ADDQ $16, SI \
	ADDQ $16, BX \
	ADDQ $16, DI \
	DECQ CX \
	JNZ c8_loop \
tail4: \
	TESTQ $4, R10 \
	JZ tail1 \
	VCVTPH2PS (SI), X0 \
	VCVTPH2PS (BX), X4 \
	VOP X4, X0, X0 \
	VCVTPS2PH $0, X0, X0 \
	VMOVQ X0, (DI) \
	ADDQ $8, SI \
	ADDQ $8, BX \
	ADDQ $8, DI \
tail1: \
	MOVQ R10, CX \
	ANDQ $3, CX \
	JZ next_b \
c1_loop: \
	MOVWLZX (SI), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	MOVWLZX (BX), AX \
	VMOVD AX, X4 \
	VCVTPH2PS X4, X4 \
	SOP X4, X0, X0 \
	VCVTPS2PH $0, X0, X0 \
	VMOVD X0, AX \
	MOVW AX, (DI) \
	ADDQ $2, SI \
	ADDQ $2, BX \
	ADDQ $2, DI \
	DECQ CX \
	JNZ c1_loop \
next_b: \
	DECQ R11 \
	JNZ b_loop \
	MOVQ BX, DX \
	DECQ R8 \
	JNZ a_loop \
done: \
	VZEROUPPER \
	RET

#define BINARY_MID_LHS_BODY_F16_AVX2(VOP, SOP) \
	MOVQ vec+0(FP), SI \
	MOVQ bcast+8(FP), DX \
	MOVQ out+16(FP), DI \
	MOVQ A+24(FP), R8 \
	MOVQ B+32(FP), R9 \
	MOVQ C+40(FP), R10 \
	TESTQ R8, R8 \
	JLE done \
	TESTQ R9, R9 \
	JLE done \
	TESTQ R10, R10 \
	JLE done \
a_loop: \
	MOVQ R9, R11 \
b_loop: \
	MOVQ DX, BX \
	MOVQ R10, CX \
	SHRQ $5, CX \
	JZ tail8 \
c32_loop: \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS 16(SI), Y1 \
	VCVTPH2PS 32(SI), Y2 \
	VCVTPH2PS 48(SI), Y3 \
	VCVTPH2PS (BX), Y4 \
	VCVTPH2PS 16(BX), Y5 \
	VCVTPH2PS 32(BX), Y6 \
	VCVTPH2PS 48(BX), Y7 \
	VOP Y0, Y4, Y0 \
	VOP Y1, Y5, Y1 \
	VOP Y2, Y6, Y2 \
	VOP Y3, Y7, Y3 \
	VCVTPS2PH $0, Y0, X0 \
	VCVTPS2PH $0, Y1, X1 \
	VCVTPS2PH $0, Y2, X2 \
	VCVTPS2PH $0, Y3, X3 \
	VMOVDQU X0, (DI) \
	VMOVDQU X1, 16(DI) \
	VMOVDQU X2, 32(DI) \
	VMOVDQU X3, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, BX \
	ADDQ $64, DI \
	DECQ CX \
	JNZ c32_loop \
tail8: \
	MOVQ R10, CX \
	SHRQ $3, CX \
	ANDQ $3, CX \
	JZ tail4 \
c8_loop: \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS (BX), Y4 \
	VOP Y0, Y4, Y0 \
	VCVTPS2PH $0, Y0, X0 \
	VMOVDQU X0, (DI) \
	ADDQ $16, SI \
	ADDQ $16, BX \
	ADDQ $16, DI \
	DECQ CX \
	JNZ c8_loop \
tail4: \
	TESTQ $4, R10 \
	JZ tail1 \
	VCVTPH2PS (SI), X0 \
	VCVTPH2PS (BX), X4 \
	VOP X0, X4, X0 \
	VCVTPS2PH $0, X0, X0 \
	VMOVQ X0, (DI) \
	ADDQ $8, SI \
	ADDQ $8, BX \
	ADDQ $8, DI \
tail1: \
	MOVQ R10, CX \
	ANDQ $3, CX \
	JZ next_b \
c1_loop: \
	MOVWLZX (SI), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	MOVWLZX (BX), AX \
	VMOVD AX, X4 \
	VCVTPH2PS X4, X4 \
	SOP X0, X4, X0 \
	VCVTPS2PH $0, X0, X0 \
	VMOVD X0, AX \
	MOVW AX, (DI) \
	ADDQ $2, SI \
	ADDQ $2, BX \
	ADDQ $2, DI \
	DECQ CX \
	JNZ c1_loop \
next_b: \
	DECQ R11 \
	JNZ b_loop \
	MOVQ BX, DX \
	DECQ R8 \
	JNZ a_loop \
done: \
	VZEROUPPER \
	RET

TEXT ·binaryMidAddFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX2(VADDPS, VADDSS)

TEXT ·binaryMidSubRHSFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX2(VSUBPS, VSUBSS)

TEXT ·binaryMidSubLHSFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_LHS_BODY_F16_AVX2(VSUBPS, VSUBSS)

TEXT ·binaryMidMulFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX2(VMULPS, VMULSS)

TEXT ·binaryMidDivRHSFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX2(VDIVPS, VDIVSS)

TEXT ·binaryMidDivLHSFloat16AVX2(SB), NOSPLIT, $0-48
	BINARY_MID_LHS_BODY_F16_AVX2(VDIVPS, VDIVSS)
