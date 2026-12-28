// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// Alternating [0, 4, 0, 4, 0, 4, 0, 4] shift counts for 8-nibble AVX2 unpack.
DATA lut4ShiftAVX2<>+0(SB)/4, $0
DATA lut4ShiftAVX2<>+4(SB)/4, $4
DATA lut4ShiftAVX2<>+8(SB)/4, $0
DATA lut4ShiftAVX2<>+12(SB)/4, $4
DATA lut4ShiftAVX2<>+16(SB)/4, $0
DATA lut4ShiftAVX2<>+20(SB)/4, $4
DATA lut4ShiftAVX2<>+24(SB)/4, $0
DATA lut4ShiftAVX2<>+28(SB)/4, $4
GLOBL lut4ShiftAVX2<>(SB), RODATA|NOPTR, $32

// Unpack 4 bytes (8 packed 4-bit nibbles) at (wPtr) into 8 float32 LUT values in yDst.
// Requires Y13 = lut4ShiftAVX2, Y14 = lut[0..7], Y15 = lut[8..15].
// Uses 256-bit VPERMPS (indexes low 3 bits) for low/high halves + VPSLLD $28 (moves bit 3
// to sign bit 31 while discarding upper nibble bits) + VBLENDVPS to select between halves.
#define UNPACK8_LUT4_AVX2(wPtr, xDst, yDst, yTmp1, yTmp2) \
	VMOVD 0(wPtr), xDst; \
	VPUNPCKLBW xDst, xDst, xDst; \
	VPMOVZXBD xDst, yDst; \
	VPSRLVD Y13, yDst, yDst; \
	VPERMPS Y14, yDst, yTmp1; \
	VPERMPS Y15, yDst, yTmp2; \
	VPSLLD $28, yDst, yDst; \
	VBLENDVPS yDst, yTmp2, yTmp1, yDst

// Load one scale value from (sPtr) according to scaleKind (0=F32, 1=BF16, 2=F16) into yScale
// and advance sPtr by 4 (F32) or 2 (BF16/F16) bytes. Clobbers AX.
#define LOAD_SCALE_AVX2(sPtr, kindReg, xScale, yScale, lblBF16, lblF16, lblDone) \
	CMPQ kindReg, $1; \
	JE lblBF16; \
	CMPQ kindReg, $2; \
	JE lblF16; \
	VBROADCASTSS 0(sPtr), yScale; \
	ADDQ $4, sPtr; \
	JMP lblDone; \
lblBF16: \
	MOVWLZX 0(sPtr), AX; \
	SHLL $16, AX; \
	VMOVD AX, xScale; \
	VBROADCASTSS xScale, yScale; \
	ADDQ $2, sPtr; \
	JMP lblDone; \
lblF16: \
	MOVWLZX 0(sPtr), AX; \
	VMOVD AX, xScale; \
	VCVTPH2PS xScale, xScale; \
	VBROADCASTSS xScale, yScale; \
	ADDQ $2, sPtr; \
lblDone:

// Reduce 1 YMM accumulator Y_A into scalar float32 in X_A[0]. Clobbers X10, X11.
#define LUT4_REDUCE_1YMM_TO_S(Y_A, X_A) \
	VEXTRACTF128 $1, Y_A, X10; \
	VADDPS X10, X_A, X_A; \
	VPERMILPS $0x4E, X_A, X10; \
	VADDPS X10, X_A, X_A; \
	VPERMILPS $0xB1, X_A, X11; \
	VADDSS X11, X_A, X_A

// ============================================================================
// 1. DequantRows (AVX2): [numRows, K] packed 4-bit LUT -> float32
// ============================================================================
// func quantLUT4DequantRowsAVX2Asm(
//     wPtr, sPtr, lutPtr, dstPtr unsafe.Pointer,
//     numRows, numColBlks, subBlocksPerScale, scaleKind int,
// )
TEXT ·quantLUT4DequantRowsAVX2Asm(SB), NOSPLIT, $0-64
	MOVQ wPtr+0(FP), SI
	MOVQ sPtr+8(FP), DI
	MOVQ lutPtr+16(FP), AX
	MOVQ dstPtr+24(FP), R8
	MOVQ numRows+32(FP), R9
	MOVQ numColBlks+40(FP), R10
	MOVQ subBlocksPerScale+48(FP), R11
	MOVQ scaleKind+56(FP), R12

	IMULQ R9, R10                   // R10 = totalBlocks = numRows * numColBlks
	TESTQ R10, R10
	JLE deq_done_avx2

	VMOVDQU lut4ShiftAVX2<>(SB), Y13
	VMOVUPS 0(AX), Y14              // Y14 = lut[0..7]
	VMOVUPS 32(AX), Y15             // Y15 = lut[8..15]

	PCALIGN $32
deq_blk_avx2:
	LOAD_SCALE_AVX2(DI, R12, X8, Y8, deq_s_bf16_avx2, deq_s_f16_avx2, deq_s_done_avx2)
	MOVQ R11, CX                    // CX = subBlocksPerScale (each subBlock = 16 elems = 2 x 8)
deq_sub_avx2:
	UNPACK8_LUT4_AVX2(SI, X9, Y9, Y10, Y11)
	VMULPS Y8, Y9, Y9
	VMOVUPS Y9, 0(R8)

	ADDQ $4, SI
	UNPACK8_LUT4_AVX2(SI, X9, Y9, Y10, Y11)
	VMULPS Y8, Y9, Y9
	VMOVUPS Y9, 32(R8)

	ADDQ $4, SI
	ADDQ $64, R8
	DECQ CX
	JNZ deq_sub_avx2

	DECQ R10
	JNZ deq_blk_avx2

deq_done_avx2:
	VZEROUPPER
	RET

// ============================================================================
// 2. MatVec (AVX2, M == 1): 2 output rows at a time sharing x[k:k+8] loads
// ============================================================================
// func quantLUT4MatVec2RowsAVX2Asm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, numRows int,
// )
TEXT ·quantLUT4MatVec2RowsAVX2Asm(SB), NOSPLIT, $16-80
	MOVQ lutPtr+24(FP), AX
	VMOVDQU lut4ShiftAVX2<>(SB), Y13
	VMOVUPS 0(AX), Y14
	VMOVUPS 32(AX), Y15

	MOVQ bytesPerRow+40(FP), R14    // R14 = wRowStride
	MOVQ numColBlks+48(FP), R15     // R15 = numColBlks
	MOVQ subBlocksPerScale+56(FP), R12
	MOVQ scaleKind+64(FP), R13
	MOVQ numRows+72(FP), BP

	MOVQ R15, AX
	SHLQ $1, AX
	TESTQ R13, R13
	JNZ mv_sstride_avx2
	SHLQ $1, AX
mv_sstride_avx2:
	MOVQ AX, 0(SP)                  // 0(SP) = sRowStride

	MOVQ wPtr+8(FP), R8
	MOVQ sPtr+16(FP), R9
	MOVQ outPtr+32(FP), R10

mv_loop2_avx2:
	CMPQ BP, $2
	JL mv_loop1_avx2

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	MOVQ xPtr+0(FP), SI
	MOVQ R8, DI
	MOVQ R9, BX                     // BX = s0
	MOVQ R9, DX
	ADDQ 0(SP), DX                  // DX = s1
	MOVQ R15, CX

	PCALIGN $32
mv2_blk_avx2:
	LOAD_SCALE_AVX2(BX, R13, X3, Y3, mv2_s0_bf16, mv2_s0_f16, mv2_s0_done)
	LOAD_SCALE_AVX2(DX, R13, X4, Y4, mv2_s1_bf16, mv2_s1_f16, mv2_s1_done)
	MOVQ R12, 8(SP)
mv2_sub_avx2:
	// First 8 elements
	VMOVUPS 0(SI), Y2
	UNPACK8_LUT4_AVX2(DI, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y3, Y9, Y0

	LEAQ (DI)(R14*1), AX
	UNPACK8_LUT4_AVX2(AX, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y4, Y9, Y1

	// Second 8 elements
	VMOVUPS 32(SI), Y2
	ADDQ $4, DI
	UNPACK8_LUT4_AVX2(DI, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y3, Y9, Y0

	LEAQ (DI)(R14*1), AX
	UNPACK8_LUT4_AVX2(AX, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y4, Y9, Y1

	ADDQ $4, DI
	ADDQ $64, SI
	DECQ 8(SP)
	JNZ mv2_sub_avx2

	DECQ CX
	JNZ mv2_blk_avx2

	LUT4_REDUCE_1YMM_TO_S(Y0, X0)
	LUT4_REDUCE_1YMM_TO_S(Y1, X1)
	VMOVSS X0, 0(R10)
	VMOVSS X1, 4(R10)

	LEAQ (R8)(R14*2), R8
	MOVQ 0(SP), AX
	LEAQ (R9)(AX*2), R9
	ADDQ $8, R10
	SUBQ $2, BP
	JMP mv_loop2_avx2

mv_loop1_avx2:
	TESTQ BP, BP
	JLE mv_done_avx2

	VXORPS Y0, Y0, Y0
	MOVQ xPtr+0(FP), SI
	MOVQ R8, DI
	MOVQ R9, BX
	MOVQ R15, CX

mv1_blk_avx2:
	LOAD_SCALE_AVX2(BX, R13, X3, Y3, mv1_s0_bf16, mv1_s0_f16, mv1_s0_done)
	MOVQ R12, 8(SP)
mv1_sub_avx2:
	VMOVUPS 0(SI), Y2
	UNPACK8_LUT4_AVX2(DI, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y3, Y9, Y0

	VMOVUPS 32(SI), Y2
	ADDQ $4, DI
	UNPACK8_LUT4_AVX2(DI, X9, Y9, Y10, Y11)
	VMULPS Y2, Y9, Y9
	VFMADD231PS Y3, Y9, Y0

	ADDQ $4, DI
	ADDQ $64, SI
	DECQ 8(SP)
	JNZ mv1_sub_avx2

	DECQ CX
	JNZ mv1_blk_avx2

	LUT4_REDUCE_1YMM_TO_S(Y0, X0)
	VMOVSS X0, 0(R10)

	ADDQ R14, R8
	ADDQ 0(SP), R9
	ADDQ $4, R10
	DECQ BP
	JMP mv_loop1_avx2

mv_done_avx2:
	VZEROUPPER
	RET

// ============================================================================
// 3. SmallGEMM (AVX2, 2 <= M <= 8): 1 output row x M accumulators (Y0..Y7)
// ============================================================================
// Streams each weight byte and scale once across all M input rows!
// func quantLUT4SmallGEMM1RowAVX2Asm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     xStrideBytes, outStrideBytes uintptr,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, M, numRows int,
// )
TEXT ·quantLUT4SmallGEMM1RowAVX2Asm(SB), NOSPLIT, $64-104
	MOVQ lutPtr+24(FP), AX
	VMOVDQU lut4ShiftAVX2<>(SB), Y13
	VMOVUPS 0(AX), Y14
	VMOVUPS 32(AX), Y15

	MOVQ xStrideBytes+40(FP), R11
	MOVQ outStrideBytes+48(FP), AX
	MOVQ AX, 40(SP)
	MOVQ bytesPerRow+56(FP), R14
	MOVQ numColBlks+64(FP), R15
	MOVQ subBlocksPerScale+72(FP), R12
	MOVQ scaleKind+80(FP), R13
	MOVQ M+88(FP), AX
	MOVQ AX, 32(SP)
	MOVQ numRows+96(FP), BP

	MOVQ R15, AX
	SHLQ $1, AX
	TESTQ R13, R13
	JNZ sg_sstride_avx2
	SHLQ $1, AX
sg_sstride_avx2:
	MOVQ AX, 0(SP)

	MOVQ xPtr+0(FP), AX
	MOVQ AX, 8(SP)                  // xRow0
	LEAQ (AX)(R11*4), BX
	MOVQ BX, 16(SP)                 // xRow4
	LEAQ (R11)(R11*2), BX
	MOVQ BX, 24(SP)                 // 3 * xStride

	MOVQ wPtr+8(FP), R8
	MOVQ sPtr+16(FP), R9
	MOVQ outPtr+32(FP), R10

sg_row_avx2:
	TESTQ BP, BP
	JLE sg_done_avx2

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7

	MOVQ 8(SP), SI                  // cur xRow0
	MOVQ 16(SP), DX                 // cur xRow4
	MOVQ R8, DI                     // cur w
	MOVQ R9, BX                     // cur s
	MOVQ R15, CX                    // blkLeft

	PCALIGN $32
sg_blk_avx2:
	LOAD_SCALE_AVX2(BX, R13, X8, Y8, sg_s_bf16_avx2, sg_s_f16_avx2, sg_s_done_avx2)
	MOVQ R12, AX
	SHLQ $1, AX                     // sub8Left = subBlocksPerScale * 2 (8 floats per iter)
	MOVQ AX, 48(SP)
sg_sub8_avx2:
	UNPACK8_LUT4_AVX2(DI, X9, Y9, Y10, Y11)
	VMULPS Y8, Y9, Y9

	MOVQ 32(SP), AX
	VFMADD231PS 0(SI), Y9, Y0
	VFMADD231PS 0(SI)(R11*1), Y9, Y1
	CMPQ AX, $2
	JE sg_sub8_next_avx2

	VFMADD231PS 0(SI)(R11*2), Y9, Y2
	CMPQ AX, $3
	JE sg_sub8_next_avx2

	MOVQ 24(SP), AX
	VFMADD231PS 0(SI)(AX*1), Y9, Y3
	MOVQ 32(SP), AX
	CMPQ AX, $4
	JE sg_sub8_next_avx2

	VFMADD231PS 0(DX), Y9, Y4
	CMPQ AX, $5
	JE sg_sub8_next_avx2

	VFMADD231PS 0(DX)(R11*1), Y9, Y5
	CMPQ AX, $6
	JE sg_sub8_next_avx2

	VFMADD231PS 0(DX)(R11*2), Y9, Y6
	CMPQ AX, $7
	JE sg_sub8_next_avx2

	MOVQ 24(SP), AX
	VFMADD231PS 0(DX)(AX*1), Y9, Y7

sg_sub8_next_avx2:
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $4, DI
	DECQ 48(SP)
	JNZ sg_sub8_avx2

	DECQ CX
	JNZ sg_blk_avx2

	// Horizontal reduce and store m = 0..M-1.
	MOVQ R10, SI
	MOVQ 40(SP), DX
	MOVQ 32(SP), CX

	LUT4_REDUCE_1YMM_TO_S(Y0, X0)
	VMOVSS X0, 0(SI)
	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y1, X1)
	VMOVSS X1, 0(SI)
	CMPQ CX, $2
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y2, X2)
	VMOVSS X2, 0(SI)
	CMPQ CX, $3
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y3, X3)
	VMOVSS X3, 0(SI)
	CMPQ CX, $4
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y4, X4)
	VMOVSS X4, 0(SI)
	CMPQ CX, $5
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y5, X5)
	VMOVSS X5, 0(SI)
	CMPQ CX, $6
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y6, X6)
	VMOVSS X6, 0(SI)
	CMPQ CX, $7
	JE sg_next_row_avx2

	ADDQ DX, SI
	LUT4_REDUCE_1YMM_TO_S(Y7, X7)
	VMOVSS X7, 0(SI)

sg_next_row_avx2:
	ADDQ R14, R8
	ADDQ 0(SP), R9
	ADDQ $4, R10
	DECQ BP
	JMP sg_row_avx2

sg_done_avx2:
	VZEROUPPER
	RET
