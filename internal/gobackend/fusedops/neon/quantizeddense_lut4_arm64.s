// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

#include "textflag.h"

// NEON 128-bit instruction encodings (ARMv8 A64).
#define AND_16B(Vd, Vn, Vm)      WORD $(0x4E201C00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define EOR_16B(Vd, Vn, Vm)      WORD $(0x6E201C00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define ADD_16B(Vd, Vn, Vm)      WORD $(0x4E208400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define USHR_16B_4(Vd, Vn)       WORD $(0x6F0C0400 | ((Vn)<<5) | (Vd))
#define SHL_16B_2(Vd, Vn)        WORD $(0x4F0A5400 | ((Vn)<<5) | (Vd))
#define ZIP1_16B(Vd, Vn, Vm)     WORD $(0x4E003800 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define EXT_16B_8(Vd, Vn, Vm)    WORD $(0x6E004000 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define TBL1_16B(Vd, Vn, Vm)     WORD $(0x4E000000 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define TBL4_16B(Vd, Vn, Vm)     WORD $(0x4E006000 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define DUP_4S_R(Vd, Rn)         WORD $(0x4E040C00 | ((Rn)<<5) | (Vd))
#define DUP_4S_LANE0(Vd, Vn)     WORD $(0x4E040400 | ((Vn)<<5) | (Vd))
#define FCVTL_4S_4H(Vd, Vn)      WORD $(0x0E217800 | ((Vn)<<5) | (Vd))
#define FMUL_4S(Vd, Vn, Vm)      WORD $(0x6E20DC00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMLA_4S(Vd, Vn, Vm)      WORD $(0x4E20CC00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADD_4S(Vd, Vn, Vm)      WORD $(0x4E20D400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADDP_4S(Vd, Vn, Vm)     WORD $(0x6E20D400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define INS_D0_R(Vd, Rn)         WORD $(0x4E081C00 | ((Rn)<<5) | (Vd))

// Constant byte-index tables for 4-register 64-byte TBL lookup of 16 float32s:
//   lut4ConstNEON[0..15]:  0x0F repeated 16x (V24)
//   lut4ConstNEON[16..31]: [4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7] (V25)
//   lut4ConstNEON[32..47]: [0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3] (V26)
//   lut4ConstNEON[48..63]: [0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3] (V27)
DATA lut4ConstNEON<>+0(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA lut4ConstNEON<>+8(SB)/8, $0x0f0f0f0f0f0f0f0f
DATA lut4ConstNEON<>+16(SB)/8, $0x0505050504040404
DATA lut4ConstNEON<>+24(SB)/8, $0x0707070706060606
DATA lut4ConstNEON<>+32(SB)/8, $0x0101010100000000
DATA lut4ConstNEON<>+40(SB)/8, $0x0303030302020202
DATA lut4ConstNEON<>+48(SB)/8, $0x0302010003020100
DATA lut4ConstNEON<>+56(SB)/8, $0x0302010003020100
GLOBL lut4ConstNEON<>(SB), RODATA|NOPTR, $64

// Load constants into V24..V27 and lut[0..15] into V28..V31. Clobbers R20.
#define INIT_LUT4_NEON(lutPtrReg) \
	MOVD $lut4ConstNEON<>(SB), R20; \
	VLD1 (R20), [V24.B16, V25.B16, V26.B16, V27.B16]; \
	VLD1 (lutPtrReg), [V28.S4, V29.S4, V30.S4, V31.S4]

// Unpack 8 bytes (16 packed 4-bit nibbles) at (wPtrReg) into 16 float32s in V16, V17, V18, V19.
// Requires V24..V27 = constants, V28..V31 = lut[0..15]. Clobbers R20, V20, V21, V22.
#define UNPACK16_LUT4_NEON(wPtrReg) \
	MOVD (wPtrReg), R20; \
	INS_D0_R(20, 20); \
	AND_16B(21, 20, 24); \
	USHR_16B_4(22, 20); \
	ZIP1_16B(20, 21, 22); \
	SHL_16B_2(20, 20); \
	TBL1_16B(16, 20, 26); \
	ADD_16B(16, 16, 27); \
	TBL4_16B(16, 28, 16); \
	TBL1_16B(17, 20, 25); \
	ADD_16B(17, 17, 27); \
	TBL4_16B(17, 28, 17); \
	EXT_16B_8(20, 20, 20); \
	TBL1_16B(18, 20, 26); \
	ADD_16B(18, 18, 27); \
	TBL4_16B(18, 28, 18); \
	TBL1_16B(19, 20, 25); \
	ADD_16B(19, 19, 27); \
	TBL4_16B(19, 28, 19)

// Load 1 scale from (sPtrReg) according to kindReg (0=F32, 1=BF16, 2=F16) into V_dst (all 4S lanes)
// and advance sPtrReg by 4 (F32) or 2 (BF16/F16). Clobbers R20.
#define LOAD_SCALE_NEON(sPtrReg, kindReg, V_dst, lblBF16, lblF16, lblDone) \
	CMP $1, kindReg; \
	BEQ lblBF16; \
	CMP $2, kindReg; \
	BEQ lblF16; \
	MOVWU.P 4(sPtrReg), R20; \
	DUP_4S_R(V_dst, 20); \
	B lblDone; \
lblBF16: \
	MOVHU.P 2(sPtrReg), R20; \
	LSL $16, R20, R20; \
	DUP_4S_R(V_dst, 20); \
	B lblDone; \
lblF16: \
	MOVHU.P 2(sPtrReg), R20; \
	DUP_4S_R(V_dst, 20); \
	FCVTL_4S_4H(V_dst, V_dst); \
	DUP_4S_LANE0(V_dst, V_dst); \
lblDone:

// ============================================================================
// 1. DequantRows (NEON): [numRows, K] packed 4-bit LUT -> float32
// ============================================================================
// func quantLUT4DequantRowsNEONAsm(
//     wPtr, sPtr, lutPtr, dstPtr unsafe.Pointer,
//     numRows, numColBlks, subBlocksPerScale, scaleKind int,
// )
TEXT ·quantLUT4DequantRowsNEONAsm(SB), NOSPLIT, $0-64
	MOVD wPtr+0(FP), R0
	MOVD sPtr+8(FP), R1
	MOVD lutPtr+16(FP), R2
	MOVD dstPtr+24(FP), R3
	MOVD numRows+32(FP), R4
	MOVD numColBlks+40(FP), R5
	MOVD subBlocksPerScale+48(FP), R6
	MOVD scaleKind+56(FP), R7

	MUL R4, R5, R5                  // R5 = totalBlocks = numRows * numColBlks
	CMP $0, R5
	BLE deq_done_neon

	INIT_LUT4_NEON(R2)

deq_blk_neon:
	LOAD_SCALE_NEON(R1, R7, 23, deq_s_bf16_neon, deq_s_f16_neon, deq_s_done_neon)
	MOVD R6, R8                     // R8 = subBlocksPerScale
deq_sub_neon:
	UNPACK16_LUT4_NEON(R0)
	FMUL_4S(16, 16, 23)
	FMUL_4S(17, 17, 23)
	FMUL_4S(18, 18, 23)
	FMUL_4S(19, 19, 23)
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R3)
	ADD $8, R0
	SUBS $1, R8
	BNE deq_sub_neon

	SUBS $1, R5
	BNE deq_blk_neon

deq_done_neon:
	RET

// ============================================================================
// 2. MatVec (NEON, M == 1): 4 output rows at a time sharing x[k:k+16] loads
// ============================================================================
// func quantLUT4MatVec4RowsNEONAsm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, numRows int,
// )
// Register plan:
//   V0..V3:   4 output row accumulators
//   V4..V7:   x[k:k+16] (loaded once for all 4 rows!)
//   V8..V11:  scales for rows 0..3
//   V16..V19: unpacked 16 weights
//   V20..V22: unpack scratch
//   V24..V27: unpack constants
//   V28..V31: lut[0..15]
TEXT ·quantLUT4MatVec4RowsNEONAsm(SB), NOSPLIT, $0-80
	MOVD xPtr+0(FP), R0
	MOVD wPtr+8(FP), R1
	MOVD sPtr+16(FP), R2
	MOVD lutPtr+24(FP), R3
	MOVD outPtr+32(FP), R4
	MOVD bytesPerRow+40(FP), R5     // wRowStride
	MOVD numColBlks+48(FP), R6
	MOVD subBlocksPerScale+56(FP), R7
	MOVD scaleKind+64(FP), R8
	MOVD numRows+72(FP), R9

	// R10 = sRowStride = numColBlks * (4 if F32 else 2)
	LSL $1, R6, R10
	CBNZ R8, mv_sstride_neon
	LSL $1, R10, R10
mv_sstride_neon:
	INIT_LUT4_NEON(R3)

mv_loop4_neon:
	CMP $4, R9
	BLT mv_loop1_neon

	EOR_16B(0, 0, 0)
	EOR_16B(1, 1, 1)
	EOR_16B(2, 2, 2)
	EOR_16B(3, 3, 3)

	MOVD R0, R11                    // curX
	MOVD R1, R12                    // w0
	ADD R5, R12, R13                // w1
	ADD R5, R13, R14                // w2
	ADD R5, R14, R15                // w3

	MOVD R2, R16                    // s0
	ADD R10, R16, R17               // s1
	ADD R10, R17, R19               // s2
	ADD R10, R19, R21               // s3

	MOVD R6, R22                    // blkLeft
mv4_blk_neon:
	LOAD_SCALE_NEON(R16, R8, 8, mv4_s0_bf16, mv4_s0_f16, mv4_s0_done)
	LOAD_SCALE_NEON(R17, R8, 9, mv4_s1_bf16, mv4_s1_f16, mv4_s1_done)
	LOAD_SCALE_NEON(R19, R8, 10, mv4_s2_bf16, mv4_s2_f16, mv4_s2_done)
	LOAD_SCALE_NEON(R21, R8, 11, mv4_s3_bf16, mv4_s3_f16, mv4_s3_done)

	MOVD R7, R23                    // subLeft
mv4_sub_neon:
	VLD1.P 64(R11), [V4.S4, V5.S4, V6.S4, V7.S4]

	// Row 0
	UNPACK16_LUT4_NEON(R12)
	FMUL_4S(16, 16, 4)
	FMLA_4S(16, 17, 5)
	FMLA_4S(16, 18, 6)
	FMLA_4S(16, 19, 7)
	FMLA_4S(0, 16, 8)
	ADD $8, R12

	// Row 1
	UNPACK16_LUT4_NEON(R13)
	FMUL_4S(16, 16, 4)
	FMLA_4S(16, 17, 5)
	FMLA_4S(16, 18, 6)
	FMLA_4S(16, 19, 7)
	FMLA_4S(1, 16, 9)
	ADD $8, R13

	// Row 2
	UNPACK16_LUT4_NEON(R14)
	FMUL_4S(16, 16, 4)
	FMLA_4S(16, 17, 5)
	FMLA_4S(16, 18, 6)
	FMLA_4S(16, 19, 7)
	FMLA_4S(2, 16, 10)
	ADD $8, R14

	// Row 3
	UNPACK16_LUT4_NEON(R15)
	FMUL_4S(16, 16, 4)
	FMLA_4S(16, 17, 5)
	FMLA_4S(16, 18, 6)
	FMLA_4S(16, 19, 7)
	FMLA_4S(3, 16, 11)
	ADD $8, R15

	SUBS $1, R23
	BNE mv4_sub_neon

	SUBS $1, R22
	BNE mv4_blk_neon

	// Horizontal reduce V0..V3 -> 4 scalar floats in V0.S4 and store.
	FADDP_4S(0, 0, 1)               // [r0_01, r0_23, r1_01, r1_23]
	FADDP_4S(2, 2, 3)               // [r2_01, r2_23, r3_01, r3_23]
	FADDP_4S(0, 0, 2)               // [r0, r1, r2, r3]
	VST1.P [V0.S4], 16(R4)

	ADD R5<<2, R1, R1
	ADD R10<<2, R2, R2
	SUB $4, R9
	B mv_loop4_neon

mv_loop1_neon:
	CMP $0, R9
	BLE mv_done_neon

	EOR_16B(0, 0, 0)
	MOVD R0, R11
	MOVD R1, R12
	MOVD R2, R16
	MOVD R6, R22
mv1_blk_neon:
	LOAD_SCALE_NEON(R16, R8, 8, mv1_s0_bf16, mv1_s0_f16, mv1_s0_done)
	MOVD R7, R23
mv1_sub_neon:
	VLD1.P 64(R11), [V4.S4, V5.S4, V6.S4, V7.S4]
	UNPACK16_LUT4_NEON(R12)
	FMUL_4S(16, 16, 4)
	FMLA_4S(16, 17, 5)
	FMLA_4S(16, 18, 6)
	FMLA_4S(16, 19, 7)
	FMLA_4S(0, 16, 8)
	ADD $8, R12
	SUBS $1, R23
	BNE mv1_sub_neon
	SUBS $1, R22
	BNE mv1_blk_neon

	FADDP_4S(0, 0, 0)
	FADDP_4S(0, 0, 0)
	FMOVS F0, (R4)
	ADD $4, R4
	ADD R5, R1
	ADD R10, R2
	SUB $1, R9
	B mv_loop1_neon

mv_done_neon:
	RET

// ============================================================================
// 3. SmallGEMM (NEON, 2 <= M <= 8): 1 output row x M accumulators (V0..V7)
// ============================================================================
// func quantLUT4SmallGEMM1RowNEONAsm(
//     xPtr, wPtr, sPtr, lutPtr, outPtr unsafe.Pointer,
//     xStrideBytes, outStrideBytes uintptr,
//     bytesPerRow, numColBlks, subBlocksPerScale, scaleKind, M, numRows int,
// )
// Accumulators: V0..V7 (m = 0..7)
// Unpacked+scaled 16 weights: V16..V19
// x load temps: V8..V11
// scale: V12
// scratch: V20..V22, consts: V24..V27, LUT: V28..V31
#define SG1_NEON_FMA(xRowPtrReg, V_acc) \
	VLD1 (xRowPtrReg), [V8.S4, V9.S4, V10.S4, V11.S4]; \
	FMLA_4S(V_acc, 16, 8); \
	FMLA_4S(V_acc, 17, 9); \
	FMLA_4S(V_acc, 18, 10); \
	FMLA_4S(V_acc, 19, 11)

#define SG1_NEON_STORE(V_acc, F_acc, outPtrReg, outStrideReg) \
	FADDP_4S(V_acc, V_acc, V_acc); \
	FADDP_4S(V_acc, V_acc, V_acc); \
	FMOVS F_acc, (outPtrReg); \
	ADD outStrideReg, outPtrReg

TEXT ·quantLUT4SmallGEMM1RowNEONAsm(SB), NOSPLIT, $0-104
	MOVD xPtr+0(FP), R0
	MOVD wPtr+8(FP), R1
	MOVD sPtr+16(FP), R2
	MOVD lutPtr+24(FP), R3
	MOVD outPtr+32(FP), R4
	MOVD xStrideBytes+40(FP), R5
	MOVD outStrideBytes+48(FP), R6
	MOVD bytesPerRow+56(FP), R7
	MOVD numColBlks+64(FP), R8
	MOVD subBlocksPerScale+72(FP), R9
	MOVD scaleKind+80(FP), R10
	MOVD M+88(FP), R11
	MOVD numRows+96(FP), R12

	// R13 = sRowStride
	LSL $1, R8, R13
	CBNZ R10, sg_sstride_neon
	LSL $1, R13, R13
sg_sstride_neon:
	INIT_LUT4_NEON(R3)

sg_row_neon:
	CMP $0, R12
	BLE sg_done_neon

	EOR_16B(0, 0, 0)
	EOR_16B(1, 1, 1)
	EOR_16B(2, 2, 2)
	EOR_16B(3, 3, 3)
	EOR_16B(4, 4, 4)
	EOR_16B(5, 5, 5)
	EOR_16B(6, 6, 6)
	EOR_16B(7, 7, 7)

	MOVD R0, R14                    // cur xRow0
	MOVD R1, R15                    // cur w
	MOVD R2, R16                    // cur s
	MOVD R8, R17                    // blkLeft

sg_blk_neon:
	LOAD_SCALE_NEON(R16, R10, 12, sg_s_bf16_neon, sg_s_f16_neon, sg_s_done_neon)
	MOVD R9, R19                    // subLeft
sg_sub_neon:
	UNPACK16_LUT4_NEON(R15)
	FMUL_4S(16, 16, 12)
	FMUL_4S(17, 17, 12)
	FMUL_4S(18, 18, 12)
	FMUL_4S(19, 19, 12)

	MOVD R14, R21
	SG1_NEON_FMA(R21, 0)
	ADD R5, R21
	SG1_NEON_FMA(R21, 1)
	CMP $2, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 2)
	CMP $3, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 3)
	CMP $4, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 4)
	CMP $5, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 5)
	CMP $6, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 6)
	CMP $7, R11
	BEQ sg_sub_next_neon

	ADD R5, R21
	SG1_NEON_FMA(R21, 7)

sg_sub_next_neon:
	ADD $64, R14
	ADD $8, R15
	SUBS $1, R19
	BNE sg_sub_neon

	SUBS $1, R17
	BNE sg_blk_neon

	MOVD R4, R21
	SG1_NEON_STORE(0, F0, R21, R6)
	SG1_NEON_STORE(1, F1, R21, R6)
	CMP $2, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(2, F2, R21, R6)
	CMP $3, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(3, F3, R21, R6)
	CMP $4, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(4, F4, R21, R6)
	CMP $5, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(5, F5, R21, R6)
	CMP $6, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(6, F6, R21, R6)
	CMP $7, R11
	BEQ sg_next_row_neon

	SG1_NEON_STORE(7, F7, R21, R6)

sg_next_row_neon:
	ADD R7, R1
	ADD R13, R2
	ADD $4, R4
	SUB $1, R12
	B sg_row_neon

sg_done_neon:
	RET
