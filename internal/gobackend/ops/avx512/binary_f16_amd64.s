// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// ============================================================================
// AVX-512 + F16C Binary Trailing & Mid/Contiguous Kernels (Float16)
// ============================================================================
// All conversions use hardware VCVTPH2PS (F16->F32) and VCVTPS2PH $0 (F32->F16 RNE).

// Trailing RHS: out[a*B + b] = vec[a*B + b] OP scalar[a]
#define BINARY_TRAILING_RHS_BODY_F16_AVX512(VOP, SOP) \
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
	SHRQ $6, R11 \
	MOVQ R9, R12 \
	SHRQ $4, R12 \
	ANDQ $3, R12 \
row_loop: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Z0 \
	MOVQ R11, CX \
	TESTQ CX, CX \
	JZ tail16 \
loop64: \
	VCVTPH2PS (SI), Z1 \
	VCVTPH2PS 32(SI), Z2 \
	VCVTPH2PS 64(SI), Z3 \
	VCVTPH2PS 96(SI), Z4 \
	VOP Z0, Z1, Z1 \
	VOP Z0, Z2, Z2 \
	VOP Z0, Z3, Z3 \
	VOP Z0, Z4, Z4 \
	VCVTPS2PH $0, Z1, Y1 \
	VCVTPS2PH $0, Z2, Y2 \
	VCVTPS2PH $0, Z3, Y3 \
	VCVTPS2PH $0, Z4, Y4 \
	VMOVDQU Y1, (DI) \
	VMOVDQU Y2, 32(DI) \
	VMOVDQU Y3, 64(DI) \
	VMOVDQU Y4, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, DI \
	DECQ CX \
	JNZ loop64 \
tail16: \
	MOVQ R12, CX \
	TESTQ CX, CX \
	JZ tail8 \
loop16: \
	VCVTPH2PS (SI), Z1 \
	VOP Z0, Z1, Z1 \
	VCVTPS2PH $0, Z1, Y1 \
	VMOVDQU Y1, (DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	DECQ CX \
	JNZ loop16 \
tail8: \
	TESTQ $8, R9 \
	JZ tail4 \
	VCVTPH2PS (SI), Y1 \
	VOP Y0, Y1, Y1 \
	VCVTPS2PH $0, Y1, X1 \
	VMOVDQU X1, (DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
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
	VBROADCASTSS X0, Z0 \
	VCVTPH2PS (SI), Z1 \
	VOP Z0, Z1, Z1 \
	VCVTPS2PH $0, Z1, Y1 \
	VMOVDQU Y1, (DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop_16 \
done: \
	VZEROUPPER \
	RET

// Trailing LHS: out[a*B + b] = scalar[a] OP vec[a*B + b]
#define BINARY_TRAILING_LHS_BODY_F16_AVX512(VOP, SOP) \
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
	SHRQ $6, R11 \
	MOVQ R9, R12 \
	SHRQ $4, R12 \
	ANDQ $3, R12 \
row_loop: \
	MOVWLZX (DX), AX \
	VMOVD AX, X0 \
	VCVTPH2PS X0, X0 \
	VBROADCASTSS X0, Z0 \
	MOVQ R11, CX \
	TESTQ CX, CX \
	JZ tail16 \
loop64: \
	VCVTPH2PS (SI), Z1 \
	VCVTPH2PS 32(SI), Z2 \
	VCVTPH2PS 64(SI), Z3 \
	VCVTPH2PS 96(SI), Z4 \
	VOP Z1, Z0, Z1 \
	VOP Z2, Z0, Z2 \
	VOP Z3, Z0, Z3 \
	VOP Z4, Z0, Z4 \
	VCVTPS2PH $0, Z1, Y1 \
	VCVTPS2PH $0, Z2, Y2 \
	VCVTPS2PH $0, Z3, Y3 \
	VCVTPS2PH $0, Z4, Y4 \
	VMOVDQU Y1, (DI) \
	VMOVDQU Y2, 32(DI) \
	VMOVDQU Y3, 64(DI) \
	VMOVDQU Y4, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, DI \
	DECQ CX \
	JNZ loop64 \
tail16: \
	MOVQ R12, CX \
	TESTQ CX, CX \
	JZ tail8 \
loop16: \
	VCVTPH2PS (SI), Z1 \
	VOP Z1, Z0, Z1 \
	VCVTPS2PH $0, Z1, Y1 \
	VMOVDQU Y1, (DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	DECQ CX \
	JNZ loop16 \
tail8: \
	TESTQ $8, R9 \
	JZ tail4 \
	VCVTPH2PS (SI), Y1 \
	VOP Y1, Y0, Y1 \
	VCVTPS2PH $0, Y1, X1 \
	VMOVDQU X1, (DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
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
	VBROADCASTSS X0, Z0 \
	VCVTPH2PS (SI), Z1 \
	VOP Z1, Z0, Z1 \
	VCVTPS2PH $0, Z1, Y1 \
	VMOVDQU Y1, (DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	ADDQ $2, DX \
	DECQ R8 \
	JNZ row_loop_16 \
done: \
	VZEROUPPER \
	RET

TEXT ·binaryTrailingAddFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX512(VADDPS, VADDSS)

TEXT ·binaryTrailingSubRHSFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX512(VSUBPS, VSUBSS)

TEXT ·binaryTrailingSubLHSFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_LHS_BODY_F16_AVX512(VSUBPS, VSUBSS)

TEXT ·binaryTrailingMulFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX512(VMULPS, VMULSS)

TEXT ·binaryTrailingDivRHSFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_RHS_BODY_F16_AVX512(VDIVPS, VDIVSS)

TEXT ·binaryTrailingDivLHSFloat16AVX512(SB), NOSPLIT, $0-40
	BINARY_TRAILING_LHS_BODY_F16_AVX512(VDIVPS, VDIVSS)

// Mid / Leading / Contiguous RHS: out[(a*B+b)*C + c] = vec[(a*B+b)*C + c] OP bcast[a*C + c]
#define BINARY_MID_RHS_BODY_F16_AVX512(VOP, SOP) \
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
	SHRQ $6, CX \
	JZ tail16 \
c64_loop: \
	VCVTPH2PS (SI), Z0 \
	VCVTPH2PS 32(SI), Z1 \
	VCVTPH2PS 64(SI), Z2 \
	VCVTPH2PS 96(SI), Z3 \
	VCVTPH2PS (BX), Z4 \
	VCVTPH2PS 32(BX), Z5 \
	VCVTPH2PS 64(BX), Z6 \
	VCVTPH2PS 96(BX), Z7 \
	VOP Z4, Z0, Z0 \
	VOP Z5, Z1, Z1 \
	VOP Z6, Z2, Z2 \
	VOP Z7, Z3, Z3 \
	VCVTPS2PH $0, Z0, Y0 \
	VCVTPS2PH $0, Z1, Y1 \
	VCVTPS2PH $0, Z2, Y2 \
	VCVTPS2PH $0, Z3, Y3 \
	VMOVDQU Y0, (DI) \
	VMOVDQU Y1, 32(DI) \
	VMOVDQU Y2, 64(DI) \
	VMOVDQU Y3, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, BX \
	ADDQ $128, DI \
	DECQ CX \
	JNZ c64_loop \
tail16: \
	MOVQ R10, CX \
	SHRQ $4, CX \
	ANDQ $3, CX \
	JZ tail8 \
c16_loop: \
	VCVTPH2PS (SI), Z0 \
	VCVTPH2PS (BX), Z4 \
	VOP Z4, Z0, Z0 \
	VCVTPS2PH $0, Z0, Y0 \
	VMOVDQU Y0, (DI) \
	ADDQ $32, SI \
	ADDQ $32, BX \
	ADDQ $32, DI \
	DECQ CX \
	JNZ c16_loop \
tail8: \
	TESTQ $8, R10 \
	JZ tail4 \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS (BX), Y4 \
	VOP Y4, Y0, Y0 \
	VCVTPS2PH $0, Y0, X0 \
	VMOVDQU X0, (DI) \
	ADDQ $16, SI \
	ADDQ $16, BX \
	ADDQ $16, DI \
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

// Mid / Leading / Contiguous LHS: out[(a*B+b)*C + c] = bcast[a*C + c] OP vec[(a*B+b)*C + c]
#define BINARY_MID_LHS_BODY_F16_AVX512(VOP, SOP) \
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
	SHRQ $6, CX \
	JZ tail16 \
c64_loop: \
	VCVTPH2PS (SI), Z0 \
	VCVTPH2PS 32(SI), Z1 \
	VCVTPH2PS 64(SI), Z2 \
	VCVTPH2PS 96(SI), Z3 \
	VCVTPH2PS (BX), Z4 \
	VCVTPH2PS 32(BX), Z5 \
	VCVTPH2PS 64(BX), Z6 \
	VCVTPH2PS 96(BX), Z7 \
	VOP Z0, Z4, Z0 \
	VOP Z1, Z5, Z1 \
	VOP Z2, Z6, Z2 \
	VOP Z3, Z7, Z3 \
	VCVTPS2PH $0, Z0, Y0 \
	VCVTPS2PH $0, Z1, Y1 \
	VCVTPS2PH $0, Z2, Y2 \
	VCVTPS2PH $0, Z3, Y3 \
	VMOVDQU Y0, (DI) \
	VMOVDQU Y1, 32(DI) \
	VMOVDQU Y2, 64(DI) \
	VMOVDQU Y3, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, BX \
	ADDQ $128, DI \
	DECQ CX \
	JNZ c64_loop \
tail16: \
	MOVQ R10, CX \
	SHRQ $4, CX \
	ANDQ $3, CX \
	JZ tail8 \
c16_loop: \
	VCVTPH2PS (SI), Z0 \
	VCVTPH2PS (BX), Z4 \
	VOP Z0, Z4, Z0 \
	VCVTPS2PH $0, Z0, Y0 \
	VMOVDQU Y0, (DI) \
	ADDQ $32, SI \
	ADDQ $32, BX \
	ADDQ $32, DI \
	DECQ CX \
	JNZ c16_loop \
tail8: \
	TESTQ $8, R10 \
	JZ tail4 \
	VCVTPH2PS (SI), Y0 \
	VCVTPH2PS (BX), Y4 \
	VOP Y0, Y4, Y0 \
	VCVTPS2PH $0, Y0, X0 \
	VMOVDQU X0, (DI) \
	ADDQ $16, SI \
	ADDQ $16, BX \
	ADDQ $16, DI \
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

TEXT ·binaryMidAddFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX512(VADDPS, VADDSS)

TEXT ·binaryMidSubRHSFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX512(VSUBPS, VSUBSS)

TEXT ·binaryMidSubLHSFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_LHS_BODY_F16_AVX512(VSUBPS, VSUBSS)

TEXT ·binaryMidMulFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX512(VMULPS, VMULSS)

TEXT ·binaryMidDivRHSFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_RHS_BODY_F16_AVX512(VDIVPS, VDIVSS)

TEXT ·binaryMidDivLHSFloat16AVX512(SB), NOSPLIT, $0-48
	BINARY_MID_LHS_BODY_F16_AVX512(VDIVPS, VDIVSS)
