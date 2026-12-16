// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// Conv1x1DirectPostOp struct field offsets:
//   0:  BiasPtr      unsafe.Pointer
//   8:  ResidualPtr  unsafe.Pointer
//   16: BiasIsScalar int
//   24: ActKind      int (0=none, 1=ReLU, 2=Clamp)
//   32: ClampMin     float32
//   36: ClampMax     float32

// func conv1x1DirectFloat32AVX2Asm(
//     packedW, rhs, out unsafe.Pointer,
//     mRows, nCols, kLen, rhsStride, outStride, accumulate int,
//     postOp unsafe.Pointer)
//
// Computes out[r*outStride + c] (+)= sum_{k=0}^{kLen-1} packedW[k*4 + r] * rhs[k*rhsStride + c]
// for r in [0, mRows) (1 <= mRows <= 4) and c in [0, nCols) where nCols is a multiple of 8,
// reading unpacked NCHW rhs directly with row stride rhsStride (zero PackRHS) and optionally
// fusing Bias + Residual + ReLU/Clamp in registers before writing out once.
TEXT ·conv1x1DirectFloat32AVX2Asm(SB), NOSPLIT, $0-80
	MOVQ packedW+0(FP), R8       // R8 = packedW base
	MOVQ rhs+8(FP), R9           // R9 = rhs cursor
	MOVQ out+16(FP), R10         // R10 = out cursor
	MOVQ mRows+24(FP), R13       // R13 = mRows (1..4)
	MOVQ nCols+32(FP), R14       // R14 = remaining nCols (multiple of 8)
	MOVQ kLen+40(FP), R12        // R12 = kLen
	MOVQ rhsStride+48(FP), R15   // R15 = rhsStride (elems)
	MOVQ outStride+56(FP), R11   // R11 = outStride (elems)

	SHLQ $2, R15                 // R15 = rhsByteStride
	SHLQ $2, R11                 // R11 = outByteStride

	CMPQ R14, $16
	JL check_col8

	PCALIGN $32
loop_col16:
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7

	MOVQ R8, SI
	MOVQ R9, DI
	MOVQ R12, CX
	SHRQ $1, CX
	JZ k16_odd

	PCALIGN $32
k16_pair_loop:
	// Step 0
	VMOVUPS (DI), Y8
	VMOVUPS 32(DI), Y9
	VBROADCASTSS (SI), Y10
	VBROADCASTSS 4(SI), Y11
	VBROADCASTSS 8(SI), Y12
	VBROADCASTSS 12(SI), Y13

	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y9, Y10, Y1
	VFMADD231PS Y8, Y11, Y2
	VFMADD231PS Y9, Y11, Y3
	VFMADD231PS Y8, Y12, Y4
	VFMADD231PS Y9, Y12, Y5
	VFMADD231PS Y8, Y13, Y6
	VFMADD231PS Y9, Y13, Y7

	ADDQ $16, SI
	ADDQ R15, DI

	// Step 1
	VMOVUPS (DI), Y8
	VMOVUPS 32(DI), Y9
	VBROADCASTSS (SI), Y10
	VBROADCASTSS 4(SI), Y11
	VBROADCASTSS 8(SI), Y12
	VBROADCASTSS 12(SI), Y13

	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y9, Y10, Y1
	VFMADD231PS Y8, Y11, Y2
	VFMADD231PS Y9, Y11, Y3
	VFMADD231PS Y8, Y12, Y4
	VFMADD231PS Y9, Y12, Y5
	VFMADD231PS Y8, Y13, Y6
	VFMADD231PS Y9, Y13, Y7

	ADDQ $16, SI
	ADDQ R15, DI

	DECQ CX
	JNZ k16_pair_loop

k16_odd:
	TESTQ $1, R12
	JZ store_16

	VMOVUPS (DI), Y8
	VMOVUPS 32(DI), Y9
	VBROADCASTSS (SI), Y10
	VBROADCASTSS 4(SI), Y11
	VBROADCASTSS 8(SI), Y12
	VBROADCASTSS 12(SI), Y13

	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y9, Y10, Y1
	VFMADD231PS Y8, Y11, Y2
	VFMADD231PS Y9, Y11, Y3
	VFMADD231PS Y8, Y12, Y4
	VFMADD231PS Y9, Y12, Y5
	VFMADD231PS Y8, Y13, Y6
	VFMADD231PS Y9, Y13, Y7

store_16:
	// Stage 1: optional accumulate
	MOVQ accumulate+64(FP), AX
	TESTQ AX, AX
	JZ s16_check_postop

	MOVQ R10, BX
	VADDPS (BX), Y0, Y0
	VADDPS 32(BX), Y1, Y1
	CMPQ R13, $1
	JLE s16_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y2, Y2
	VADDPS 32(BX), Y3, Y3
	CMPQ R13, $2
	JLE s16_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y4, Y4
	VADDPS 32(BX), Y5, Y5
	CMPQ R13, $3
	JLE s16_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y6, Y6
	VADDPS 32(BX), Y7, Y7

s16_check_postop:
	MOVQ postOp+72(FP), AX
	TESTQ AX, AX
	JZ s16_write

	// Stage 2: optional Bias
	MOVQ 0(AX), SI
	TESTQ SI, SI
	JZ s16_res
	MOVQ 16(AX), DI
	TESTQ DI, DI
	JNZ s16_bias_scalar

	VBROADCASTSS 0(SI), Y14
	VADDPS Y14, Y0, Y0
	VADDPS Y14, Y1, Y1
	CMPQ R13, $1
	JLE s16_res
	VBROADCASTSS 4(SI), Y14
	VADDPS Y14, Y2, Y2
	VADDPS Y14, Y3, Y3
	CMPQ R13, $2
	JLE s16_res
	VBROADCASTSS 8(SI), Y14
	VADDPS Y14, Y4, Y4
	VADDPS Y14, Y5, Y5
	CMPQ R13, $3
	JLE s16_res
	VBROADCASTSS 12(SI), Y14
	VADDPS Y14, Y6, Y6
	VADDPS Y14, Y7, Y7
	JMP s16_res

s16_bias_scalar:
	VBROADCASTSS (SI), Y14
	VADDPS Y14, Y0, Y0
	VADDPS Y14, Y1, Y1
	VADDPS Y14, Y2, Y2
	VADDPS Y14, Y3, Y3
	VADDPS Y14, Y4, Y4
	VADDPS Y14, Y5, Y5
	VADDPS Y14, Y6, Y6
	VADDPS Y14, Y7, Y7

s16_res:
	// Stage 3: optional Residual
	MOVQ 8(AX), DX
	TESTQ DX, DX
	JZ s16_act
	SUBQ out+16(FP), DX
	ADDQ R10, DX

	VADDPS (DX), Y0, Y0
	VADDPS 32(DX), Y1, Y1
	CMPQ R13, $1
	JLE s16_act
	ADDQ R11, DX
	VADDPS (DX), Y2, Y2
	VADDPS 32(DX), Y3, Y3
	CMPQ R13, $2
	JLE s16_act
	ADDQ R11, DX
	VADDPS (DX), Y4, Y4
	VADDPS 32(DX), Y5, Y5
	CMPQ R13, $3
	JLE s16_act
	ADDQ R11, DX
	VADDPS (DX), Y6, Y6
	VADDPS 32(DX), Y7, Y7

s16_act:
	// Stage 4: optional ReLU / Clamp
	MOVQ 24(AX), CX
	TESTQ CX, CX
	JZ s16_write
	CMPQ CX, $2
	JE s16_clamp

	VXORPS Y14, Y14, Y14
	VMAXPS Y14, Y0, Y0
	VMAXPS Y14, Y1, Y1
	VMAXPS Y14, Y2, Y2
	VMAXPS Y14, Y3, Y3
	VMAXPS Y14, Y4, Y4
	VMAXPS Y14, Y5, Y5
	VMAXPS Y14, Y6, Y6
	VMAXPS Y14, Y7, Y7
	JMP s16_write

s16_clamp:
	VBROADCASTSS 32(AX), Y14
	VBROADCASTSS 36(AX), Y15
	VMAXPS Y14, Y0, Y0
	VMINPS Y15, Y0, Y0
	VMAXPS Y14, Y1, Y1
	VMINPS Y15, Y1, Y1
	VMAXPS Y14, Y2, Y2
	VMINPS Y15, Y2, Y2
	VMAXPS Y14, Y3, Y3
	VMINPS Y15, Y3, Y3
	VMAXPS Y14, Y4, Y4
	VMINPS Y15, Y4, Y4
	VMAXPS Y14, Y5, Y5
	VMINPS Y15, Y5, Y5
	VMAXPS Y14, Y6, Y6
	VMINPS Y15, Y6, Y6
	VMAXPS Y14, Y7, Y7
	VMINPS Y15, Y7, Y7

s16_write:
	MOVQ R10, BX
	VMOVUPS Y0, (BX)
	VMOVUPS Y1, 32(BX)
	CMPQ R13, $1
	JLE next_col16
	ADDQ R11, BX
	VMOVUPS Y2, (BX)
	VMOVUPS Y3, 32(BX)
	CMPQ R13, $2
	JLE next_col16
	ADDQ R11, BX
	VMOVUPS Y4, (BX)
	VMOVUPS Y5, 32(BX)
	CMPQ R13, $3
	JLE next_col16
	ADDQ R11, BX
	VMOVUPS Y6, (BX)
	VMOVUPS Y7, 32(BX)

next_col16:
	ADDQ $64, R9
	ADDQ $64, R10
	SUBQ $16, R14
	CMPQ R14, $16
	JGE loop_col16

check_col8:
	CMPQ R14, $8
	JL done

	VXORPS Y0, Y0, Y0
	VXORPS Y2, Y2, Y2
	VXORPS Y4, Y4, Y4
	VXORPS Y6, Y6, Y6

	MOVQ R8, SI
	MOVQ R9, DI
	MOVQ R12, CX

	PCALIGN $32
loop_k8:
	VMOVUPS (DI), Y8
	VBROADCASTSS (SI), Y10
	VBROADCASTSS 4(SI), Y11
	VBROADCASTSS 8(SI), Y12
	VBROADCASTSS 12(SI), Y13

	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y8, Y11, Y2
	VFMADD231PS Y8, Y12, Y4
	VFMADD231PS Y8, Y13, Y6

	ADDQ $16, SI
	ADDQ R15, DI
	DECQ CX
	JNZ loop_k8

	// Stage 1: optional accumulate
	MOVQ accumulate+64(FP), AX
	TESTQ AX, AX
	JZ s8_check_postop

	MOVQ R10, BX
	VADDPS (BX), Y0, Y0
	CMPQ R13, $1
	JLE s8_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y2, Y2
	CMPQ R13, $2
	JLE s8_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y4, Y4
	CMPQ R13, $3
	JLE s8_check_postop
	ADDQ R11, BX
	VADDPS (BX), Y6, Y6

s8_check_postop:
	MOVQ postOp+72(FP), AX
	TESTQ AX, AX
	JZ s8_write

	// Stage 2: optional Bias
	MOVQ 0(AX), SI
	TESTQ SI, SI
	JZ s8_res
	MOVQ 16(AX), DI
	TESTQ DI, DI
	JNZ s8_bias_scalar

	VBROADCASTSS 0(SI), Y14
	VADDPS Y14, Y0, Y0
	CMPQ R13, $1
	JLE s8_res
	VBROADCASTSS 4(SI), Y14
	VADDPS Y14, Y2, Y2
	CMPQ R13, $2
	JLE s8_res
	VBROADCASTSS 8(SI), Y14
	VADDPS Y14, Y4, Y4
	CMPQ R13, $3
	JLE s8_res
	VBROADCASTSS 12(SI), Y14
	VADDPS Y14, Y6, Y6
	JMP s8_res

s8_bias_scalar:
	VBROADCASTSS (SI), Y14
	VADDPS Y14, Y0, Y0
	VADDPS Y14, Y2, Y2
	VADDPS Y14, Y4, Y4
	VADDPS Y14, Y6, Y6

s8_res:
	// Stage 3: optional Residual
	MOVQ 8(AX), DX
	TESTQ DX, DX
	JZ s8_act
	SUBQ out+16(FP), DX
	ADDQ R10, DX

	VADDPS (DX), Y0, Y0
	CMPQ R13, $1
	JLE s8_act
	ADDQ R11, DX
	VADDPS (DX), Y2, Y2
	CMPQ R13, $2
	JLE s8_act
	ADDQ R11, DX
	VADDPS (DX), Y4, Y4
	CMPQ R13, $3
	JLE s8_act
	ADDQ R11, DX
	VADDPS (DX), Y6, Y6

s8_act:
	// Stage 4: optional ReLU / Clamp
	MOVQ 24(AX), CX
	TESTQ CX, CX
	JZ s8_write
	CMPQ CX, $2
	JE s8_clamp

	VXORPS Y14, Y14, Y14
	VMAXPS Y14, Y0, Y0
	VMAXPS Y14, Y2, Y2
	VMAXPS Y14, Y4, Y4
	VMAXPS Y14, Y6, Y6
	JMP s8_write

s8_clamp:
	VBROADCASTSS 32(AX), Y14
	VBROADCASTSS 36(AX), Y15
	VMAXPS Y14, Y0, Y0
	VMINPS Y15, Y0, Y0
	VMAXPS Y14, Y2, Y2
	VMINPS Y15, Y2, Y2
	VMAXPS Y14, Y4, Y4
	VMINPS Y15, Y4, Y4
	VMAXPS Y14, Y6, Y6
	VMINPS Y15, Y6, Y6

s8_write:
	MOVQ R10, BX
	VMOVUPS Y0, (BX)
	CMPQ R13, $1
	JLE done
	ADDQ R11, BX
	VMOVUPS Y2, (BX)
	CMPQ R13, $2
	JLE done
	ADDQ R11, BX
	VMOVUPS Y4, (BX)
	CMPQ R13, $3
	JLE done
	ADDQ R11, BX
	VMOVUPS Y6, (BX)

done:
	VZEROUPPER
	RET
