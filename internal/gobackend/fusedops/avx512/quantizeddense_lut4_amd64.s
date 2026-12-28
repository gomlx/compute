// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// Alternating [0, 4, 0, 4, ...] right-shift counts for unpacking 8 packed uint4 bytes
// into 16 interleaved nibble indices [lo0, hi0, lo1, hi1, ..., lo7, hi7] via VPSRLVD.
DATA lut4ShiftAVX512<>+0(SB)/4, $0
DATA lut4ShiftAVX512<>+4(SB)/4, $4
DATA lut4ShiftAVX512<>+8(SB)/4, $0
DATA lut4ShiftAVX512<>+12(SB)/4, $4
DATA lut4ShiftAVX512<>+16(SB)/4, $0
DATA lut4ShiftAVX512<>+20(SB)/4, $4
DATA lut4ShiftAVX512<>+24(SB)/4, $0
DATA lut4ShiftAVX512<>+28(SB)/4, $4
DATA lut4ShiftAVX512<>+32(SB)/4, $0
DATA lut4ShiftAVX512<>+36(SB)/4, $4
DATA lut4ShiftAVX512<>+40(SB)/4, $0
DATA lut4ShiftAVX512<>+44(SB)/4, $4
DATA lut4ShiftAVX512<>+48(SB)/4, $0
DATA lut4ShiftAVX512<>+52(SB)/4, $4
DATA lut4ShiftAVX512<>+56(SB)/4, $0
DATA lut4ShiftAVX512<>+60(SB)/4, $4
GLOBL lut4ShiftAVX512<>(SB), RODATA|NOPTR, $64

// VCVTNE2PS2BF16 Zsrc2_lo, Zsrc1_hi, Zdst  (Intel: vcvtne2ps2bf16 zmm_dst, zmm_src1, zmm_src2)
// Packs 16 FP32 from src2 into low 16 BF16 lanes and 16 FP32 from src1 into high 16 BF16 lanes.
// Encoding: EVEX.512.F2.0F38.W0 72 /r
#define VCVTNE2PS2BF16(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x07); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

// Unpack 8 bytes (16 packed 4-bit nibbles) at (wPtr) into 16 float32 LUT values in zDst.
// Requires Z29 = lut4ShiftAVX512, Z31 = lut[0..15].
// Note: 512-bit VPERMPS uses only bits [3:0] of each 32-bit index lane (bits [31:4] are ignored),
// so no explicit &0x0F mask is required after VPSRLVD.
#define UNPACK16_LUT4_AVX512(wPtr, xTmp, zDst) \
	VMOVQ 0(wPtr), xTmp; \
	VPUNPCKLBW xTmp, xTmp, xTmp; \
	VPMOVZXBD xTmp, zDst; \
	VPSRLVD Z29, zDst, zDst; \
	VPERMPS Z31, zDst, zDst

// Load one scale value from (sPtr) according to scaleKind (0=F32, 1=BF16, 2=F16) into zScale
// and advance sPtr by 4 (F32) or 2 (BF16/F16) bytes. Clobbers AX.
#define LOAD_SCALE_AVX512(sPtr, kindReg, xScale, zScale, lblBF16, lblF16, lblDone) \
	CMPQ kindReg, $1; \
	JE lblBF16; \
	CMPQ kindReg, $2; \
	JE lblF16; \
	VBROADCASTSS 0(sPtr), zScale; \
	ADDQ $4, sPtr; \
	JMP lblDone; \
lblBF16: \
	MOVWLZX 0(sPtr), AX; \
	SHLL $16, AX; \
	VMOVD AX, xScale; \
	VBROADCASTSS xScale, zScale; \
	ADDQ $2, sPtr; \
	JMP lblDone; \
lblF16: \
	MOVWLZX 0(sPtr), AX; \
	VMOVD AX, xScale; \
	VCVTPH2PS xScale, xScale; \
	VBROADCASTSS xScale, zScale; \
	ADDQ $2, sPtr; \
lblDone:

// Reduce 4 ZMM accumulators (Z_A..Z_D) into 4 packed float32 sums in X_A[0..3].
// Clobbers Z16..Z21.
#define LUT4_REDUCE_4ZMM_TO_X(Z_A, Z_B, Z_C, Z_D, Y_A, Y_B, Y_C, Y_D, X_A, X_B, X_C, X_D) \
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

// Reduce 1 ZMM accumulator Z_A into scalar float32 in X_A[0]. Clobbers Y16, X16, X17.
#define LUT4_REDUCE_1ZMM_TO_S(Z_A, Y_A, X_A) \
	VEXTRACTF32X8 $1, Z_A, Y16; \
	VADDPS Y16, Y_A, Y_A; \
	VEXTRACTF32X4 $1, Y_A, X16; \
	VADDPS X16, X_A, X_A; \
	VPERMILPS $0x4E, X_A, X16; \
	VADDPS X16, X_A, X_A; \
	VPERMILPS $0xB1, X_A, X17; \
	VADDSS X17, X_A, X_A

// ============================================================================
// 1. DequantRows: dequantize [numRows, K] packed 4-bit LUT weights -> float32
// ============================================================================
// func quantLUT4DequantRowsAVX512Asm(
//     wPtr, sPtr, lutPtr, dstPtr unsafe.Pointer,
//     numRows, numColBlks, subBlocksPerScale, scaleKind int,
// )
TEXT ·quantLUT4DequantRowsAVX512Asm(SB), NOSPLIT, $0-64
	MOVQ wPtr+0(FP), SI             // SI = wPtr (advances sequentially across all rows & blocks)
	MOVQ sPtr+8(FP), DI             // DI = sPtr (advances sequentially across all rows & blocks)
	MOVQ lutPtr+16(FP), AX
	MOVQ dstPtr+24(FP), R8          // R8 = dstPtr (advances sequentially)
	MOVQ numRows+32(FP), R9
	MOVQ numColBlks+40(FP), R10
	MOVQ subBlocksPerScale+48(FP), R11
	MOVQ scaleKind+56(FP), R12

	IMULQ R9, R10                   // R10 = totalBlocks = numRows * numColBlks
	TESTQ R10, R10
	JLE deq_done_avx512

	VMOVUPS 0(AX), Z31              // Z31 = lut[0..15]
	VMOVDQU32 lut4ShiftAVX512<>(SB), Z29

	// Fast path for subBlocksPerScale == 1 (blkSize == 16, NVFP4) with BF16 scales:
	// unroll 2 blocks (32 floats) per iteration.
	CMPQ R11, $1
	JNE deq_gen_blk_avx512
	CMPQ R12, $1
	JNE deq_gen_blk_avx512

	MOVQ R10, CX
	SHRQ $1, CX
	JZ deq_bf16_odd_avx512

	PCALIGN $64
deq_bf16_loop2_avx512:
	MOVWLZX 0(DI), AX
	MOVWLZX 2(DI), DX
	SHLL $16, AX
	SHLL $16, DX
	VMOVD AX, X26
	VMOVD DX, X27
	VBROADCASTSS X26, Z26
	VBROADCASTSS X27, Z27

	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	VMOVUPS Z24, 0(R8)

	ADDQ $8, SI
	UNPACK16_LUT4_AVX512(SI, X25, Z25)
	VMULPS Z27, Z25, Z25
	VMOVUPS Z25, 64(R8)

	ADDQ $8, SI
	ADDQ $4, DI
	ADDQ $128, R8
	DECQ CX
	JNZ deq_bf16_loop2_avx512

deq_bf16_odd_avx512:
	TESTQ $1, R10
	JZ deq_done_avx512

	MOVWLZX 0(DI), AX
	SHLL $16, AX
	VMOVD AX, X26
	VBROADCASTSS X26, Z26
	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	VMOVUPS Z24, 0(R8)
	JMP deq_done_avx512

	PCALIGN $64
deq_gen_blk_avx512:
	LOAD_SCALE_AVX512(DI, R12, X26, Z26, deq_sc_bf16, deq_sc_f16, deq_sc_done)
	MOVQ R11, CX
deq_sub_loop_avx512:
	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	VMOVUPS Z24, 0(R8)
	ADDQ $8, SI
	ADDQ $64, R8
	DECQ CX
	JNZ deq_sub_loop_avx512

	DECQ R10
	JNZ deq_gen_blk_avx512

deq_done_avx512:
	VZEROUPPER
	RET

// ============================================================================
// 2. MatVec (M == 1): 4 output rows at a time sharing x[k:k+16] loads
// ============================================================================
// func quantLUT4MatVec4RowsAVX512Asm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, numRows int,
// )
TEXT ·quantLUT4MatVec4RowsAVX512Asm(SB), NOSPLIT, $48-80
	MOVQ lutPtr+24(FP), AX
	VMOVUPS 0(AX), Z31              // Z31 = lut[0..15]
	VMOVDQU32 lut4ShiftAVX512<>(SB), Z29

	MOVQ bytesPerRow+40(FP), R14    // R14 = wRowStride (bytes)
	MOVQ numColBlks+48(FP), R15     // R15 = numColBlks
	MOVQ subBlocksPerScale+56(FP), R12 // R12 = subBlocksPerScale
	MOVQ scaleKind+64(FP), R13      // R13 = scaleKind
	MOVQ numRows+72(FP), BP         // BP = rowsLeft

	// sRowStride = numColBlks * (4 if F32 else 2)
	MOVQ R15, AX
	SHLQ $1, AX
	TESTQ R13, R13
	JNZ mv_sstride_ok
	SHLQ $1, AX
mv_sstride_ok:
	MOVQ AX, 0(SP)                  // 0(SP) = sRowStride

	MOVQ wPtr+8(FP), R8             // R8 = curWRow0
	MOVQ sPtr+16(FP), R9            // R9 = curSRow0
	MOVQ outPtr+32(FP), R10         // R10 = curOutPtr

	LEAQ (R14)(R14*2), BX           // BX = 3 * wRowStride
	MOVQ BX, 8(SP)                  // 8(SP) = 3 * wRowStride
	MOVQ 0(SP), DX
	LEAQ (DX)(DX*2), BX             // BX = 3 * sRowStride
	MOVQ BX, 16(SP)                 // 16(SP) = 3 * sRowStride

mv_loop4_rows:
	CMPQ BP, $4
	JL mv_loop1_rows

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

	MOVQ xPtr+0(FP), SI             // SI = curX
	MOVQ R8, DI                     // DI = w0
	MOVQ R9, R11                    // R11 = s0
	MOVQ R15, CX                    // CX = blkLeft
	MOVQ 0(SP), DX                  // DX = sRowStride

	// Fast path: subBlocksPerScale == 1 && scaleKind == 1 (NVFP4 with BF16 scales).
	CMPQ R12, $1
	JNE mv4_gen_blk
	CMPQ R13, $1
	JNE mv4_gen_blk

	PCALIGN $64
mv4_bf16_blk:
	VMOVUPS 0(SI), Z28              // Z28 = x[k:k+16] (loaded once for all 4 rows!)

	// Row 0
	MOVWLZX 0(R11), AX
	SHLL $16, AX
	VMOVD AX, X25
	VBROADCASTSS X25, Z25
	UNPACK16_LUT4_AVX512(DI, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z25, Z24, Z0

	// Row 1
	MOVWLZX 0(R11)(DX*1), AX
	SHLL $16, AX
	VMOVD AX, X25
	VBROADCASTSS X25, Z25
	LEAQ (DI)(R14*1), BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z25, Z24, Z1

	// Row 2
	MOVWLZX 0(R11)(DX*2), AX
	SHLL $16, AX
	VMOVD AX, X25
	VBROADCASTSS X25, Z25
	LEAQ (DI)(R14*2), BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z25, Z24, Z2

	// Row 3
	MOVQ 16(SP), BX
	MOVWLZX 0(R11)(BX*1), AX
	SHLL $16, AX
	VMOVD AX, X25
	VBROADCASTSS X25, Z25
	MOVQ 8(SP), BX
	LEAQ (DI)(BX*1), BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z25, Z24, Z3

	ADDQ $64, SI
	ADDQ $8, DI
	ADDQ $2, R11
	DECQ CX
	JNZ mv4_bf16_blk
	JMP mv4_reduce

mv4_gen_blk:
	// General path for arbitrary subBlocksPerScale >= 1 and F32/BF16/F16 scales.
	// Load all 4 rows' scales into Z20..Z23 for this scale block (use BX as ptr, AX as scratch).
	LEAQ (R11)(DX*1), BX
	LOAD_SCALE_AVX512(BX, R13, X21, Z21, mv4_s1_bf16, mv4_s1_f16, mv4_s1_done)
	LEAQ (R11)(DX*2), BX
	LOAD_SCALE_AVX512(BX, R13, X22, Z22, mv4_s2_bf16, mv4_s2_f16, mv4_s2_done)
	MOVQ 16(SP), BX
	ADDQ R11, BX
	LOAD_SCALE_AVX512(BX, R13, X23, Z23, mv4_s3_bf16, mv4_s3_f16, mv4_s3_done)
	LOAD_SCALE_AVX512(R11, R13, X20, Z20, mv4_s0_bf16, mv4_s0_f16, mv4_s0_done)

	MOVQ R12, AX                    // AX = subLeft
mv4_gen_sub:
	VMOVUPS 0(SI), Z28

	UNPACK16_LUT4_AVX512(DI, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z20, Z24, Z0

	LEAQ (DI)(R14*1), BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z21, Z24, Z1

	LEAQ (DI)(R14*2), BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z22, Z24, Z2

	MOVQ 8(SP), BX
	ADDQ DI, BX
	UNPACK16_LUT4_AVX512(BX, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z23, Z24, Z3

	ADDQ $64, SI
	ADDQ $8, DI
	DECQ AX
	JNZ mv4_gen_sub

	DECQ CX
	JNZ mv4_gen_blk

mv4_reduce:
	LUT4_REDUCE_4ZMM_TO_X(Z0, Z1, Z2, Z3, Y0, Y1, Y2, Y3, X0, X1, X2, X3)
	VMOVUPS X0, 0(R10)

	LEAQ (R8)(R14*4), R8
	LEAQ (R9)(DX*4), R9
	ADDQ $16, R10
	SUBQ $4, BP
	JMP mv_loop4_rows

mv_loop1_rows:
	TESTQ BP, BP
	JLE mv_done_avx512

	VXORPS Z0, Z0, Z0
	MOVQ xPtr+0(FP), SI
	MOVQ R8, DI
	MOVQ R9, R11
	MOVQ R15, CX

mv1_gen_blk:
	LOAD_SCALE_AVX512(R11, R13, X20, Z20, mv1_s_bf16, mv1_s_f16, mv1_s_done)
	MOVQ R12, AX
mv1_gen_sub:
	VMOVUPS 0(SI), Z28
	UNPACK16_LUT4_AVX512(DI, X24, Z24)
	VMULPS Z28, Z24, Z24
	VFMADD231PS Z20, Z24, Z0
	ADDQ $64, SI
	ADDQ $8, DI
	DECQ AX
	JNZ mv1_gen_sub
	DECQ CX
	JNZ mv1_gen_blk

	LUT4_REDUCE_1ZMM_TO_S(Z0, Y0, X0)
	VMOVSS X0, 0(R10)

	ADDQ R14, R8
	ADDQ 0(SP), R9
	ADDQ $4, R10
	DECQ BP
	JMP mv_loop1_rows

mv_done_avx512:
	VZEROUPPER
	RET

// ============================================================================
// 3. SmallGEMM (2 <= M <= 8): streams weights once across all M input rows!
// ============================================================================
// Processes 2 output rows simultaneously (Z0..Z7 for row 0, Z8..Z15 for row 1),
// sharing x[m, k:k+16] loads across both output rows, with a 1-row tail for odd numRows.
//
// func quantLUT4SmallGEMM2RowsAVX512Asm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     xStrideBytes, outStrideBytes uintptr,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, M, numRows int,
// )
//
// Stack frame (64 bytes):
//   0(SP)  = sRowStride
//   8(SP)  = xRow0 (base)
//  16(SP)  = xRow4 (base + 4*xStride)
//  24(SP)  = 3 * xStride
//  32(SP)  = M
//  40(SP)  = outStrideBytes
//  48(SP)  = curKOffset (byte offset into x rows)
//  56(SP)  = subLeft

// FMA macro: for 2 output rows (Z24 = w0*s0, Z25 = w1*s1) and M rows of x at (SI) + offset
#define SG2_FMA_ROW(xExpr, zA0, zA1) \
	VMOVUPS xExpr, Z28; \
	VFMADD231PS Z24, Z28, zA0; \
	VFMADD231PS Z25, Z28, zA1

#define SG1_FMA_ROW(xExpr, zA0) \
	VFMADD231PS xExpr, Z24, zA0

// Store 2 adjacent output scalars from Z_A0, Z_A1 into (R10 + m*outStride)
#define SG2_REDUCE_STORE(Z_A0, Y_A0, X_A0, Z_A1, Y_A1, X_A1, outPtrReg) \
	LUT4_REDUCE_1ZMM_TO_S(Z_A0, Y_A0, X_A0); \
	LUT4_REDUCE_1ZMM_TO_S(Z_A1, Y_A1, X_A1); \
	VMOVSS X_A0, 0(outPtrReg); \
	VMOVSS X_A1, 4(outPtrReg)

TEXT ·quantLUT4SmallGEMM2RowsAVX512Asm(SB), NOSPLIT, $64-104
	MOVQ lutPtr+24(FP), AX
	VMOVUPS 0(AX), Z31              // Z31 = lut[0..15]
	VMOVDQU32 lut4ShiftAVX512<>(SB), Z29

	MOVQ xStrideBytes+40(FP), R11   // R11 = xStrideBytes
	MOVQ outStrideBytes+48(FP), AX
	MOVQ AX, 40(SP)                 // 40(SP) = outStrideBytes
	MOVQ bytesPerRow+56(FP), R14    // R14 = wRowStride
	MOVQ numColBlks+64(FP), R15     // R15 = numColBlks
	MOVQ subBlocksPerScale+72(FP), R12 // R12 = subBlocksPerScale
	MOVQ scaleKind+80(FP), R13      // R13 = scaleKind
	MOVQ M+88(FP), AX
	MOVQ AX, 32(SP)                 // 32(SP) = M
	MOVQ numRows+96(FP), BP         // BP = rowsLeft

	// sRowStride = numColBlks * (4 if F32 else 2)
	MOVQ R15, AX
	SHLQ $1, AX
	TESTQ R13, R13
	JNZ sg_sstride_ok
	SHLQ $1, AX
sg_sstride_ok:
	MOVQ AX, 0(SP)                  // 0(SP) = sRowStride

	MOVQ xPtr+0(FP), AX
	MOVQ AX, 8(SP)                  // 8(SP) = xRow0
	LEAQ (AX)(R11*4), BX
	MOVQ BX, 16(SP)                 // 16(SP) = xRow4
	LEAQ (R11)(R11*2), BX
	MOVQ BX, 24(SP)                 // 24(SP) = 3 * xStride

	MOVQ wPtr+8(FP), R8             // R8 = curWRow0
	MOVQ sPtr+16(FP), R9            // R9 = curSRow0
	MOVQ outPtr+32(FP), R10         // R10 = curOutColPtr

sg_loop2_rows:
	CMPQ BP, $2
	JL sg_loop1_rows

	// Zero accumulators Z0..Z7 (row 0, m=0..7) and Z8..Z15 (row 1, m=0..7).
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

	MOVQ 8(SP), SI                  // SI = cur xRow0
	MOVQ 16(SP), DX                 // DX = cur xRow4
	MOVQ R8, DI                     // DI = cur w0
	MOVQ R9, BX                     // BX = cur s0
	MOVQ R9, R15
	ADDQ 0(SP), R15                 // R15 = cur s1
	MOVQ numColBlks+64(FP), CX      // CX = blkLeft

	PCALIGN $64
sg2_blk_loop:
	// Load scale for row 0 into Z20, row 1 into Z21; advance BX and R15 by scale element size.
	LOAD_SCALE_AVX512(BX, R13, X20, Z20, sg2_s0_bf16, sg2_s0_f16, sg2_s0_done)
	LOAD_SCALE_AVX512(R15, R13, X21, Z21, sg2_s1_bf16, sg2_s1_f16, sg2_s1_done)

	MOVQ R12, 56(SP)                // subLeft = subBlocksPerScale
sg2_sub_loop:
	// Unpack & scale 16 weights for row 0 -> Z24, row 1 -> Z25.
	UNPACK16_LUT4_AVX512(DI, X24, Z24)
	VMULPS Z20, Z24, Z24
	LEAQ (DI)(R14*1), AX
	UNPACK16_LUT4_AVX512(AX, X25, Z25)
	VMULPS Z21, Z25, Z25

	// Dispatch on M (2..8): zero wasted FMAs, zero weight re-reads!
	MOVQ 32(SP), AX
	// Always execute m=0, m=1 (since M >= 2).
	SG2_FMA_ROW(0(SI), Z0, Z8)
	SG2_FMA_ROW(0(SI)(R11*1), Z1, Z9)
	CMPQ AX, $2
	JE sg2_sub_next

	SG2_FMA_ROW(0(SI)(R11*2), Z2, Z10)
	CMPQ AX, $3
	JE sg2_sub_next

	MOVQ 24(SP), AX
	SG2_FMA_ROW(0(SI)(AX*1), Z3, Z11)
	MOVQ 32(SP), AX
	CMPQ AX, $4
	JE sg2_sub_next

	SG2_FMA_ROW(0(DX), Z4, Z12)
	CMPQ AX, $5
	JE sg2_sub_next

	SG2_FMA_ROW(0(DX)(R11*1), Z5, Z13)
	CMPQ AX, $6
	JE sg2_sub_next

	SG2_FMA_ROW(0(DX)(R11*2), Z6, Z14)
	CMPQ AX, $7
	JE sg2_sub_next

	MOVQ 24(SP), AX
	SG2_FMA_ROW(0(DX)(AX*1), Z7, Z15)

sg2_sub_next:
	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $8, DI
	DECQ 56(SP)
	JNZ sg2_sub_loop

	DECQ CX
	JNZ sg2_blk_loop

	// Horizontal reduce and store for m = 0..M-1.
	MOVQ R10, SI                    // SI = out ptr for current m
	MOVQ 40(SP), DX                 // DX = outStrideBytes
	MOVQ 32(SP), CX                 // CX = M

	SG2_REDUCE_STORE(Z0, Y0, X0, Z8, Y8, X8, SI)
	ADDQ DX, SI
	SG2_REDUCE_STORE(Z1, Y1, X1, Z9, Y9, X9, SI)
	CMPQ CX, $2
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z2, Y2, X2, Z10, Y10, X10, SI)
	CMPQ CX, $3
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z3, Y3, X3, Z11, Y11, X11, SI)
	CMPQ CX, $4
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z4, Y4, X4, Z12, Y12, X12, SI)
	CMPQ CX, $5
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z5, Y5, X5, Z13, Y13, X13, SI)
	CMPQ CX, $6
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z6, Y6, X6, Z14, Y14, X14, SI)
	CMPQ CX, $7
	JE sg2_next_rows

	ADDQ DX, SI
	SG2_REDUCE_STORE(Z7, Y7, X7, Z15, Y15, X15, SI)

sg2_next_rows:
	LEAQ (R8)(R14*2), R8
	MOVQ 0(SP), AX
	LEAQ (R9)(AX*2), R9
	ADDQ $8, R10
	SUBQ $2, BP
	JMP sg_loop2_rows

// Tail: 1 output row x M input rows (when numRows is odd).
sg_loop1_rows:
	TESTQ BP, BP
	JLE sg_done_avx512

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
	VXORPS Z4, Z4, Z4
	VXORPS Z5, Z5, Z5
	VXORPS Z6, Z6, Z6
	VXORPS Z7, Z7, Z7

	MOVQ 8(SP), SI
	MOVQ 16(SP), DX
	MOVQ R8, DI
	MOVQ R9, BX
	MOVQ numColBlks+64(FP), CX

sg1_blk_loop:
	LOAD_SCALE_AVX512(BX, R13, X20, Z20, sg1_s0_bf16, sg1_s0_f16, sg1_s0_done)
	MOVQ R12, 56(SP)
sg1_sub_loop:
	UNPACK16_LUT4_AVX512(DI, X24, Z24)
	VMULPS Z20, Z24, Z24

	MOVQ 32(SP), AX
	SG1_FMA_ROW(0(SI), Z0)
	SG1_FMA_ROW(0(SI)(R11*1), Z1)
	CMPQ AX, $2
	JE sg1_sub_next

	SG1_FMA_ROW(0(SI)(R11*2), Z2)
	CMPQ AX, $3
	JE sg1_sub_next

	MOVQ 24(SP), AX
	SG1_FMA_ROW(0(SI)(AX*1), Z3)
	MOVQ 32(SP), AX
	CMPQ AX, $4
	JE sg1_sub_next

	SG1_FMA_ROW(0(DX), Z4)
	CMPQ AX, $5
	JE sg1_sub_next

	SG1_FMA_ROW(0(DX)(R11*1), Z5)
	CMPQ AX, $6
	JE sg1_sub_next

	SG1_FMA_ROW(0(DX)(R11*2), Z6)
	CMPQ AX, $7
	JE sg1_sub_next

	MOVQ 24(SP), AX
	SG1_FMA_ROW(0(DX)(AX*1), Z7)

sg1_sub_next:
	ADDQ $64, SI
	ADDQ $64, DX
	ADDQ $8, DI
	DECQ 56(SP)
	JNZ sg1_sub_loop

	DECQ CX
	JNZ sg1_blk_loop

	MOVQ R10, SI
	MOVQ 40(SP), DX
	MOVQ 32(SP), CX

	LUT4_REDUCE_1ZMM_TO_S(Z0, Y0, X0)
	VMOVSS X0, 0(SI)
	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z1, Y1, X1)
	VMOVSS X1, 0(SI)
	CMPQ CX, $2
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z2, Y2, X2)
	VMOVSS X2, 0(SI)
	CMPQ CX, $3
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z3, Y3, X3)
	VMOVSS X3, 0(SI)
	CMPQ CX, $4
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z4, Y4, X4)
	VMOVSS X4, 0(SI)
	CMPQ CX, $5
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z5, Y5, X5)
	VMOVSS X5, 0(SI)
	CMPQ CX, $6
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z6, Y6, X6)
	VMOVSS X6, 0(SI)
	CMPQ CX, $7
	JE sg_done_avx512

	ADDQ DX, SI
	LUT4_REDUCE_1ZMM_TO_S(Z7, Y7, X7)
	VMOVSS X7, 0(SI)

sg_done_avx512:
	VZEROUPPER
	RET

// ============================================================================
// 4. DequantStridedToBF16: dequantize [numRows, tileK] strided 4-bit LUT slice -> BF16
// ============================================================================
// Requires AVX512_BF16 (VCVTNE2PS2BF16). Used to stream NVFP4 weight tiles directly into
// an L1d-resident [32, kTile] BF16 buffer before K2-packing and VDPBF16PS 6x64/6x32 GEMM.
//
// func quantLUT4DequantStridedToBF16AVX512Asm(
//     wPtr, sPtr, lutPtr, dstBF16Ptr unsafe.Pointer,
//     numRows, wRowStrideBytes, sRowStrideBytes, tileBlks, subBlocksPerScale, scaleKind int,
// )
TEXT ·quantLUT4DequantStridedToBF16AVX512Asm(SB), NOSPLIT, $0-80
	MOVQ wPtr+0(FP), R8             // R8 = curWRow
	MOVQ sPtr+8(FP), R9             // R9 = curSRow
	MOVQ lutPtr+16(FP), AX
	MOVQ dstBF16Ptr+24(FP), R10     // R10 = curDst (contiguous BF16)
	MOVQ numRows+32(FP), BP         // BP = rowsLeft
	MOVQ wRowStrideBytes+40(FP), R14
	MOVQ sRowStrideBytes+48(FP), R15
	MOVQ tileBlks+56(FP), R11
	MOVQ subBlocksPerScale+64(FP), R12
	MOVQ scaleKind+72(FP), R13

	TESTQ BP, BP
	JLE deqbf16_done
	TESTQ R11, R11
	JLE deqbf16_done

	VMOVUPS 0(AX), Z31              // Z31 = lut[0..15]
	VMOVDQU32 lut4ShiftAVX512<>(SB), Z29

	// Fast path: subBlocksPerScale == 1 && scaleKind == 1 (NVFP4 BF16 scales).
	CMPQ R12, $1
	JNE deqbf16_gen_row
	CMPQ R13, $1
	JNE deqbf16_gen_row

	PCALIGN $64
deqbf16_nvfp4_row:
	MOVQ R8, SI                     // SI = curW
	MOVQ R9, DI                     // DI = curS
	MOVQ R11, CX
	SHRQ $1, CX
	JZ deqbf16_nvfp4_odd

deqbf16_nvfp4_pair:
	MOVWLZX 0(DI), AX
	MOVWLZX 2(DI), DX
	SHLL $16, AX
	SHLL $16, DX
	VMOVD AX, X26
	VMOVD DX, X27
	VBROADCASTSS X26, Z26
	VBROADCASTSS X27, Z27

	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24

	ADDQ $8, SI
	UNPACK16_LUT4_AVX512(SI, X25, Z25)
	VMULPS Z27, Z25, Z25

	VCVTNE2PS2BF16(24, 25, 24)
	VMOVDQU32 Z24, 0(R10)

	ADDQ $8, SI
	ADDQ $4, DI
	ADDQ $64, R10
	DECQ CX
	JNZ deqbf16_nvfp4_pair

deqbf16_nvfp4_odd:
	TESTQ $1, R11
	JZ deqbf16_nvfp4_next_row

	MOVWLZX 0(DI), AX
	SHLL $16, AX
	VMOVD AX, X26
	VBROADCASTSS X26, Z26
	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	VXORPS Z25, Z25, Z25
	VCVTNE2PS2BF16(24, 25, 24)
	VMOVDQU32 Y24, 0(R10)
	ADDQ $32, R10

deqbf16_nvfp4_next_row:
	ADDQ R14, R8
	ADDQ R15, R9
	DECQ BP
	JNZ deqbf16_nvfp4_row
	JMP deqbf16_done

	PCALIGN $64
deqbf16_gen_row:
	MOVQ R8, SI
	MOVQ R9, DI
	MOVQ R11, BX                    // BX = blksLeft

deqbf16_gen_blk:
	LOAD_SCALE_AVX512(DI, R13, X26, Z26, deqbf16_s_bf16, deqbf16_s_f16, deqbf16_s_done)
	MOVQ R12, CX
	SHRQ $1, CX
	JZ deqbf16_gen_sub_odd

deqbf16_gen_sub_pair:
	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	ADDQ $8, SI
	UNPACK16_LUT4_AVX512(SI, X25, Z25)
	VMULPS Z26, Z25, Z25
	ADDQ $8, SI
	VCVTNE2PS2BF16(24, 25, 24)
	VMOVDQU32 Z24, 0(R10)
	ADDQ $64, R10
	DECQ CX
	JNZ deqbf16_gen_sub_pair

deqbf16_gen_sub_odd:
	TESTQ $1, R12
	JZ deqbf16_gen_next_blk

	UNPACK16_LUT4_AVX512(SI, X24, Z24)
	VMULPS Z26, Z24, Z24
	ADDQ $8, SI
	VXORPS Z25, Z25, Z25
	VCVTNE2PS2BF16(24, 25, 24)
	VMOVDQU32 Y24, 0(R10)
	ADDQ $32, R10

deqbf16_gen_next_blk:
	DECQ BX
	JNZ deqbf16_gen_blk

	ADDQ R14, R8
	ADDQ R15, R9
	DECQ BP
	JNZ deqbf16_gen_row

deqbf16_done:
	VZEROUPPER
	RET
