// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

#include "textflag.h"

// NCHWcTileArgs struct field offsets (must match conv.NCHWcTileArgs):
//   0:   InPtr          8:   WPtr0          16:  WPtr1
//   24:  OutPtr0        32:  OutPtr1        40:  BiasPtr0
//   48:  BiasPtr1       56:  ResPtr0        64:  ResPtr1
//   72:  ICBlocks       80:  KyCount        88:  KxCount
//   96:  InStepBytes    104: InRowStride    112: InBlockStride
//   120: WKyStride      128: WBlockStride   136: Flags
//   144: ClampMin       148: ClampMax
//
// NCHW8c layout:
//   - Activation pixel = 8 float32 = 32 bytes (2 x V.S4).
//   - Packed weight = [ocBlocks, icBlocks, kH, kW, 8_ic, 8_oc]:
//       1 ic step (8 oc floats) = 32 bytes (2 x V.S4).
//       1 kx step (8 ic * 8 oc) = 256 bytes.
//   - Inner loop collapses (kx, ic) with 4-way ic unroll:
//       VLD1.P loads 4 ic floats per pixel (+16B) and 4 x 32B weights (+128B).
//       Running kxCount * 2 iterations advances inPtr by kxCount*32B (+kxCount pixels)
//       and WPtr by kxCount*256B (+kxCount in W_packed).
//
// NEVER clobber R18 (Darwin platform register), R27 (tmp), R28 (g), R29 (FP), R30 (LR).

#define FMLA_4S_LANE(Vd, Vn, Vm, lane) \
	WORD $(0x4F801000 | (((lane)&1)<<21) | (((lane)&2)<<10) | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADD_4S(Vd, Vn, Vm) WORD $(0x4E20D400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMAX_4S(Vd, Vn, Vm) WORD $(0x4E20F400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMIN_4S(Vd, Vn, Vm) WORD $(0x4EA0F400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define MOV_16B(Vd, Vn)     WORD $(0x4EA01C00 | ((Vn)<<16) | ((Vn)<<5) | (Vd))
#define DUP_4S_W(Vd, Rn)    WORD $(0x4E040C00 | ((Rn)<<5) | (Vd))

// 4 pixels x 2 OCblocks (16 OC): V0..V7 = ocb0 (p0..p3), V8..V15 = ocb1 (p0..p3),
// V16..V19 = 4 input pixels (4 ic each), W0 = (WL0,WH0), W1 = (WL1,WH1).
#define STEP_4x16_LANE(WL0, WH0, WL1, WH1, LANE) \
	FMLA_4S_LANE(0, WL0, 16, LANE); \
	FMLA_4S_LANE(1, WH0, 16, LANE); \
	FMLA_4S_LANE(8, WL1, 16, LANE); \
	FMLA_4S_LANE(9, WH1, 16, LANE); \
	FMLA_4S_LANE(2, WL0, 17, LANE); \
	FMLA_4S_LANE(3, WH0, 17, LANE); \
	FMLA_4S_LANE(10, WL1, 17, LANE); \
	FMLA_4S_LANE(11, WH1, 17, LANE); \
	FMLA_4S_LANE(4, WL0, 18, LANE); \
	FMLA_4S_LANE(5, WH0, 18, LANE); \
	FMLA_4S_LANE(12, WL1, 18, LANE); \
	FMLA_4S_LANE(13, WH1, 18, LANE); \
	FMLA_4S_LANE(6, WL0, 19, LANE); \
	FMLA_4S_LANE(7, WH0, 19, LANE); \
	FMLA_4S_LANE(14, WL1, 19, LANE); \
	FMLA_4S_LANE(15, WH1, 19, LANE)

// 2 pixels x 2 OCblocks (16 OC): V0..V3 = ocb0 (p0..p1), V4..V7 = ocb1 (p0..p1),
// V16..V17 = 2 input pixels.
#define STEP_2x16_LANE(WL0, WH0, WL1, WH1, LANE) \
	FMLA_4S_LANE(0, WL0, 16, LANE); \
	FMLA_4S_LANE(1, WH0, 16, LANE); \
	FMLA_4S_LANE(4, WL1, 16, LANE); \
	FMLA_4S_LANE(5, WH1, 16, LANE); \
	FMLA_4S_LANE(2, WL0, 17, LANE); \
	FMLA_4S_LANE(3, WH0, 17, LANE); \
	FMLA_4S_LANE(6, WL1, 17, LANE); \
	FMLA_4S_LANE(7, WH1, 17, LANE)

// 8 pixels x 1 OCblock (8 OC): V0..V15 = ocb0 (p0..p7), V16..V23 = 8 input pixels.
#define STEP_8x8_LANE(WL, WH, LANE) \
	FMLA_4S_LANE(0, WL, 16, LANE); \
	FMLA_4S_LANE(1, WH, 16, LANE); \
	FMLA_4S_LANE(2, WL, 17, LANE); \
	FMLA_4S_LANE(3, WH, 17, LANE); \
	FMLA_4S_LANE(4, WL, 18, LANE); \
	FMLA_4S_LANE(5, WH, 18, LANE); \
	FMLA_4S_LANE(6, WL, 19, LANE); \
	FMLA_4S_LANE(7, WH, 19, LANE); \
	FMLA_4S_LANE(8, WL, 20, LANE); \
	FMLA_4S_LANE(9, WH, 20, LANE); \
	FMLA_4S_LANE(10, WL, 21, LANE); \
	FMLA_4S_LANE(11, WH, 21, LANE); \
	FMLA_4S_LANE(12, WL, 22, LANE); \
	FMLA_4S_LANE(13, WH, 22, LANE); \
	FMLA_4S_LANE(14, WL, 23, LANE); \
	FMLA_4S_LANE(15, WH, 23, LANE)

// 4 pixels x 1 OCblock (8 OC): V0..V7 = ocb0 (p0..p3), V16..V19 = 4 input pixels.
#define STEP_4x8_LANE(WL, WH, LANE) \
	FMLA_4S_LANE(0, WL, 16, LANE); \
	FMLA_4S_LANE(1, WH, 16, LANE); \
	FMLA_4S_LANE(2, WL, 17, LANE); \
	FMLA_4S_LANE(3, WH, 17, LANE); \
	FMLA_4S_LANE(4, WL, 18, LANE); \
	FMLA_4S_LANE(5, WH, 18, LANE); \
	FMLA_4S_LANE(6, WL, 19, LANE); \
	FMLA_4S_LANE(7, WH, 19, LANE)

// func convNCHW8cRow16NEONAsm(args *conv.NCHWcTileArgs, nPixels int)
// Zero-stack-frame row-looping NEON microkernel for 2 OCblocks (16 OC): 4x16, 2x16, 1x16.
TEXT ·convNCHW8cRow16NEONAsm(SB), NOSPLIT, $0-16
	MOVD args+0(FP), R0
	MOVD nPixels+8(FP), R1
	CMP $0, R1
	BLE ret_row16_neon

	MOVD 0(R0), R2    // curInPtr
	MOVD 24(R0), R3   // curOutPtr0
	MOVD 32(R0), R4   // curOutPtr1
	MOVD 56(R0), R5   // curResPtr0
	MOVD 64(R0), R6   // curResPtr1
	MOVD 96(R0), R7   // InStepBytes (strideW * 32)
	MOVD 136(R0), R17 // Flags

	// Pin bias (or zero) in V28..V31 across the entire row.
	MOVD 40(R0), R8
	CBZ R8, row16_zero_bias_neon
	VLD1 (R8), [V28.S4, V29.S4]
	MOVD 48(R0), R8
	VLD1 (R8), [V30.S4, V31.S4]
	B row16_loop4_check_neon

row16_zero_bias_neon:
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

	// ==== 4x16 main loop ====
row16_loop4_check_neon:
	CMP $4, R1
	BLT row16_loop2_check_neon

row16_loop4_neon:
	TST $1, R17
	BNE row16_4_init_acc_neon

	MOV_16B(0, 28);  MOV_16B(1, 29);  MOV_16B(2, 28);  MOV_16B(3, 29)
	MOV_16B(4, 28);  MOV_16B(5, 29);  MOV_16B(6, 28);  MOV_16B(7, 29)
	MOV_16B(8, 30);  MOV_16B(9, 31);  MOV_16B(10, 30); MOV_16B(11, 31)
	MOV_16B(12, 30); MOV_16B(13, 31); MOV_16B(14, 30); MOV_16B(15, 31)
	B row16_4_work_neon

row16_4_init_acc_neon:
	MOVD R3, R19
	VLD1.P 64(R19), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R19), [V4.S4, V5.S4, V6.S4, V7.S4]
	MOVD R4, R19
	VLD1.P 64(R19), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R19), [V12.S4, V13.S4, V14.S4, V15.S4]

row16_4_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row16_4_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row16_4_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row16_4_epilogue_neon

	MOVD R2, R11     // icb InPtr
	MOVD 8(R0), R12  // icb WPtr0
	MOVD 16(R0), R13 // icb WPtr1

row16_4_icb_neon:
	MOVD R11, R14 // ky InPtr
	MOVD R12, R15 // ky WPtr0
	MOVD R13, R16 // ky WPtr1
	MOVD 80(R0), R9

row16_4_ky_neon:
	MOVD R14, R19
	ADD R7, R19, R20
	ADD R7, R20, R21
	ADD R7, R21, R22
	MOVD R15, R23
	MOVD R16, R24
	MOVD 88(R0), R10
	LSL $1, R10, R10 // kxCount * 2 (each iter processes 4 ic steps)

row16_4_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]
	VLD1.P 16(R21), [V18.S4]
	VLD1.P 16(R22), [V19.S4]

	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	STEP_4x16_LANE(20, 21, 22, 23, 0)

	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	STEP_4x16_LANE(24, 25, 26, 27, 1)

	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	STEP_4x16_LANE(20, 21, 22, 23, 2)

	STEP_4x16_LANE(24, 25, 26, 27, 3)

	SUBS $1, R10, R10
	BNE row16_4_kxic_neon

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15; ADD R25, R16, R16
	SUBS $1, R9, R9
	BNE row16_4_ky_neon

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12; ADD R25, R13, R13
	SUBS $1, R8, R8
	BNE row16_4_icb_neon

row16_4_epilogue_neon:
	CBZ R5, row16_4_act_neon
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21); FADD_4S(2, 2, 22); FADD_4S(3, 3, 23)
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(4, 4, 20); FADD_4S(5, 5, 21); FADD_4S(6, 6, 22); FADD_4S(7, 7, 23)
	VLD1.P 64(R6), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(8, 8, 20); FADD_4S(9, 9, 21); FADD_4S(10, 10, 22); FADD_4S(11, 11, 23)
	VLD1.P 64(R6), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(12, 12, 20); FADD_4S(13, 13, 21); FADD_4S(14, 14, 22); FADD_4S(15, 15, 23)

row16_4_act_neon:
	TST $2, R17
	BNE row16_4_relu_neon
	TST $4, R17
	BNE row16_4_clamp_neon
	B row16_4_store_neon

row16_4_relu_neon:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20);  FMAX_4S(1, 1, 20);  FMAX_4S(2, 2, 20);  FMAX_4S(3, 3, 20)
	FMAX_4S(4, 4, 20);  FMAX_4S(5, 5, 20);  FMAX_4S(6, 6, 20);  FMAX_4S(7, 7, 20)
	FMAX_4S(8, 8, 20);  FMAX_4S(9, 9, 20);  FMAX_4S(10, 10, 20); FMAX_4S(11, 11, 20)
	FMAX_4S(12, 12, 20); FMAX_4S(13, 13, 20); FMAX_4S(14, 14, 20); FMAX_4S(15, 15, 20)
	B row16_4_store_neon

row16_4_clamp_neon:
	MOVWU 144(R0), R25; DUP_4S_W(20, 25)
	MOVWU 148(R0), R25; DUP_4S_W(21, 25)
	FMAX_4S(0, 0, 20);  FMIN_4S(0, 0, 21);  FMAX_4S(1, 1, 20);  FMIN_4S(1, 1, 21)
	FMAX_4S(2, 2, 20);  FMIN_4S(2, 2, 21);  FMAX_4S(3, 3, 20);  FMIN_4S(3, 3, 21)
	FMAX_4S(4, 4, 20);  FMIN_4S(4, 4, 21);  FMAX_4S(5, 5, 20);  FMIN_4S(5, 5, 21)
	FMAX_4S(6, 6, 20);  FMIN_4S(6, 6, 21);  FMAX_4S(7, 7, 20);  FMIN_4S(7, 7, 21)
	FMAX_4S(8, 8, 20);  FMIN_4S(8, 8, 21);  FMAX_4S(9, 9, 20);  FMIN_4S(9, 9, 21)
	FMAX_4S(10, 10, 20); FMIN_4S(10, 10, 21); FMAX_4S(11, 11, 20); FMIN_4S(11, 11, 21)
	FMAX_4S(12, 12, 20); FMIN_4S(12, 12, 21); FMAX_4S(13, 13, 20); FMIN_4S(13, 13, 21)
	FMAX_4S(14, 14, 20); FMIN_4S(14, 14, 21); FMAX_4S(15, 15, 20); FMIN_4S(15, 15, 21)

row16_4_store_neon:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R3)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R4)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R4)

	ADD R7<<2, R2, R2
	SUB $4, R1, R1
	CMP $4, R1
	BGE row16_loop4_neon

	// ==== 2x16 tail loop ====
row16_loop2_check_neon:
	CMP $2, R1
	BLT row16_loop1_check_neon

row16_loop2_neon:
	TST $1, R17
	BNE row16_2_init_acc_neon

	MOV_16B(0, 28); MOV_16B(1, 29); MOV_16B(2, 28); MOV_16B(3, 29)
	MOV_16B(4, 30); MOV_16B(5, 31); MOV_16B(6, 30); MOV_16B(7, 31)
	B row16_2_work_neon

row16_2_init_acc_neon:
	VLD1 (R3), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R4), [V4.S4, V5.S4, V6.S4, V7.S4]

row16_2_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row16_2_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row16_2_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row16_2_epilogue_neon

	MOVD R2, R11
	MOVD 8(R0), R12
	MOVD 16(R0), R13

row16_2_icb_neon:
	MOVD R11, R14
	MOVD R12, R15
	MOVD R13, R16
	MOVD 80(R0), R9

row16_2_ky_neon:
	MOVD R14, R19
	ADD R7, R19, R20
	MOVD R15, R23
	MOVD R16, R24
	MOVD 88(R0), R10
	LSL $1, R10, R10

row16_2_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]

	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	STEP_2x16_LANE(20, 21, 22, 23, 0)

	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	STEP_2x16_LANE(24, 25, 26, 27, 1)

	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	STEP_2x16_LANE(20, 21, 22, 23, 2)

	STEP_2x16_LANE(24, 25, 26, 27, 3)

	SUBS $1, R10, R10
	BNE row16_2_kxic_neon

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15; ADD R25, R16, R16
	SUBS $1, R9, R9
	BNE row16_2_ky_neon

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12; ADD R25, R13, R13
	SUBS $1, R8, R8
	BNE row16_2_icb_neon

row16_2_epilogue_neon:
	CBZ R5, row16_2_act_neon
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21); FADD_4S(2, 2, 22); FADD_4S(3, 3, 23)
	VLD1.P 64(R6), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(4, 4, 20); FADD_4S(5, 5, 21); FADD_4S(6, 6, 22); FADD_4S(7, 7, 23)

row16_2_act_neon:
	TST $2, R17
	BNE row16_2_relu_neon
	TST $4, R17
	BNE row16_2_clamp_neon
	B row16_2_store_neon

row16_2_relu_neon:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20); FMAX_4S(1, 1, 20); FMAX_4S(2, 2, 20); FMAX_4S(3, 3, 20)
	FMAX_4S(4, 4, 20); FMAX_4S(5, 5, 20); FMAX_4S(6, 6, 20); FMAX_4S(7, 7, 20)
	B row16_2_store_neon

row16_2_clamp_neon:
	MOVWU 144(R0), R25; DUP_4S_W(20, 25)
	MOVWU 148(R0), R25; DUP_4S_W(21, 25)
	FMAX_4S(0, 0, 20); FMIN_4S(0, 0, 21); FMAX_4S(1, 1, 20); FMIN_4S(1, 1, 21)
	FMAX_4S(2, 2, 20); FMIN_4S(2, 2, 21); FMAX_4S(3, 3, 20); FMIN_4S(3, 3, 21)
	FMAX_4S(4, 4, 20); FMIN_4S(4, 4, 21); FMAX_4S(5, 5, 20); FMIN_4S(5, 5, 21)
	FMAX_4S(6, 6, 20); FMIN_4S(6, 6, 21); FMAX_4S(7, 7, 20); FMIN_4S(7, 7, 21)

row16_2_store_neon:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R4)

	ADD R7<<1, R2, R2
	SUB $2, R1, R1
	CMP $2, R1
	BGE row16_loop2_neon

	// ==== 1x16 tail loop (2-way ILP unroll) ====
row16_loop1_check_neon:
	CMP $1, R1
	BLT ret_row16_neon

row16_loop1_neon:
	TST $1, R17
	BNE row16_1_init_acc_neon

	MOV_16B(0, 28); MOV_16B(1, 29)
	MOV_16B(2, 30); MOV_16B(3, 31)
	B row16_1_work_neon

row16_1_init_acc_neon:
	VLD1 (R3), [V0.S4, V1.S4]
	VLD1 (R4), [V2.S4, V3.S4]

row16_1_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row16_1_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row16_1_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row16_1_epilogue_neon

	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

	MOVD R2, R11
	MOVD 8(R0), R12
	MOVD 16(R0), R13

row16_1_icb_neon:
	MOVD R11, R14
	MOVD R12, R15
	MOVD R13, R16
	MOVD 80(R0), R9

row16_1_ky_neon:
	MOVD R14, R19
	MOVD R15, R23
	MOVD R16, R24
	MOVD 88(R0), R10
	LSL $1, R10, R10

row16_1_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	FMLA_4S_LANE(0, 20, 16, 0); FMLA_4S_LANE(1, 21, 16, 0)
	FMLA_4S_LANE(2, 22, 16, 0); FMLA_4S_LANE(3, 23, 16, 0)
	FMLA_4S_LANE(4, 24, 16, 1); FMLA_4S_LANE(5, 25, 16, 1)
	FMLA_4S_LANE(6, 26, 16, 1); FMLA_4S_LANE(7, 27, 16, 1)

	VLD1.P 32(R23), [V20.S4, V21.S4]
	VLD1.P 32(R24), [V22.S4, V23.S4]
	VLD1.P 32(R23), [V24.S4, V25.S4]
	VLD1.P 32(R24), [V26.S4, V27.S4]
	FMLA_4S_LANE(0, 20, 16, 2); FMLA_4S_LANE(1, 21, 16, 2)
	FMLA_4S_LANE(2, 22, 16, 2); FMLA_4S_LANE(3, 23, 16, 2)
	FMLA_4S_LANE(4, 24, 16, 3); FMLA_4S_LANE(5, 25, 16, 3)
	FMLA_4S_LANE(6, 26, 16, 3); FMLA_4S_LANE(7, 27, 16, 3)

	SUBS $1, R10, R10
	BNE row16_1_kxic_neon

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15; ADD R25, R16, R16
	SUBS $1, R9, R9
	BNE row16_1_ky_neon

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12; ADD R25, R13, R13
	SUBS $1, R8, R8
	BNE row16_1_icb_neon

	FADD_4S(0, 0, 4); FADD_4S(1, 1, 5)
	FADD_4S(2, 2, 6); FADD_4S(3, 3, 7)

row16_1_epilogue_neon:
	CBZ R5, row16_1_act_neon
	VLD1.P 32(R5), [V20.S4, V21.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21)
	VLD1.P 32(R6), [V20.S4, V21.S4]
	FADD_4S(2, 2, 20); FADD_4S(3, 3, 21)

row16_1_act_neon:
	TST $2, R17
	BNE row16_1_relu_neon
	TST $4, R17
	BNE row16_1_clamp_neon
	B row16_1_store_neon

row16_1_relu_neon:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20); FMAX_4S(1, 1, 20)
	FMAX_4S(2, 2, 20); FMAX_4S(3, 3, 20)
	B row16_1_store_neon

row16_1_clamp_neon:
	MOVWU 144(R0), R25; DUP_4S_W(20, 25)
	MOVWU 148(R0), R25; DUP_4S_W(21, 25)
	FMAX_4S(0, 0, 20); FMIN_4S(0, 0, 21); FMAX_4S(1, 1, 20); FMIN_4S(1, 1, 21)
	FMAX_4S(2, 2, 20); FMIN_4S(2, 2, 21); FMAX_4S(3, 3, 20); FMIN_4S(3, 3, 21)

row16_1_store_neon:
	VST1.P [V0.S4, V1.S4], 32(R3)
	VST1.P [V2.S4, V3.S4], 32(R4)

	ADD R7, R2, R2
	SUBS $1, R1, R1
	BNE row16_loop1_neon

ret_row16_neon:
	RET

// func convNCHW8cRow8NEONAsm(args *conv.NCHWcTileArgs, nPixels int)
// Zero-stack-frame row-looping NEON microkernel for 1 OCblock (8 OC): 8x8, 4x8, 1x8.
TEXT ·convNCHW8cRow8NEONAsm(SB), NOSPLIT, $0-16
	MOVD args+0(FP), R0
	MOVD nPixels+8(FP), R1
	CMP $0, R1
	BLE ret_row8_neon

	MOVD 0(R0), R2    // curInPtr
	MOVD 24(R0), R3   // curOutPtr0
	MOVD 56(R0), R5   // curResPtr0
	MOVD 96(R0), R7   // InStepBytes (strideW * 32)
	MOVD 136(R0), R17 // Flags

	// Pin bias (or zero) in V28..V29 across the entire row.
	MOVD 40(R0), R8
	CBZ R8, row8_zero_bias_neon
	VLD1 (R8), [V28.S4, V29.S4]
	B row8_loop8_check_neon

row8_zero_bias_neon:
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16

	// ==== 8x8 main loop ====
row8_loop8_check_neon:
	CMP $8, R1
	BLT row8_loop4_check_neon

row8_loop8_neon:
	TST $1, R17
	BNE row8_8_init_acc_neon

	MOV_16B(0, 28);  MOV_16B(1, 29);  MOV_16B(2, 28);  MOV_16B(3, 29)
	MOV_16B(4, 28);  MOV_16B(5, 29);  MOV_16B(6, 28);  MOV_16B(7, 29)
	MOV_16B(8, 28);  MOV_16B(9, 29);  MOV_16B(10, 28); MOV_16B(11, 29)
	MOV_16B(12, 28); MOV_16B(13, 29); MOV_16B(14, 28); MOV_16B(15, 29)
	B row8_8_work_neon

row8_8_init_acc_neon:
	MOVD R3, R4
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R4), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R4), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R4), [V12.S4, V13.S4, V14.S4, V15.S4]

row8_8_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row8_8_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row8_8_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row8_8_epilogue_neon

	MOVD R2, R11    // icb InPtr
	MOVD 8(R0), R12 // icb WPtr0

row8_8_icb_neon:
	MOVD R11, R14 // ky InPtr
	MOVD R12, R15 // ky WPtr0
	MOVD 80(R0), R9

row8_8_ky_neon:
	MOVD R14, R19
	ADD R7, R19, R20
	ADD R7, R20, R21
	ADD R7, R21, R22
	ADD R7, R22, R23
	ADD R7, R23, R24
	ADD R7, R24, R25
	ADD R7, R25, R26
	MOVD R15, R4 // active WPtr0
	MOVD 88(R0), R10
	LSL $1, R10, R10

row8_8_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]
	VLD1.P 16(R21), [V18.S4]
	VLD1.P 16(R22), [V19.S4]
	VLD1.P 16(R23), [V20.S4]
	VLD1.P 16(R24), [V21.S4]
	VLD1.P 16(R25), [V22.S4]
	VLD1.P 16(R26), [V23.S4]

	VLD1.P 32(R4), [V24.S4, V25.S4]
	VLD1.P 32(R4), [V26.S4, V27.S4]
	STEP_8x8_LANE(24, 25, 0)

	VLD1.P 32(R4), [V24.S4, V25.S4]
	STEP_8x8_LANE(26, 27, 1)

	VLD1.P 32(R4), [V26.S4, V27.S4]
	STEP_8x8_LANE(24, 25, 2)

	STEP_8x8_LANE(26, 27, 3)

	SUBS $1, R10, R10
	BNE row8_8_kxic_neon

	MOVD 104(R0), R6; ADD R6, R14, R14
	MOVD 120(R0), R6; ADD R6, R15, R15
	SUBS $1, R9, R9
	BNE row8_8_ky_neon

	MOVD 112(R0), R6; ADD R6, R11, R11
	MOVD 128(R0), R6; ADD R6, R12, R12
	SUBS $1, R8, R8
	BNE row8_8_icb_neon

row8_8_epilogue_neon:
	CBZ R5, row8_8_act_neon
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(0, 0, 24); FADD_4S(1, 1, 25); FADD_4S(2, 2, 26); FADD_4S(3, 3, 27)
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(4, 4, 24); FADD_4S(5, 5, 25); FADD_4S(6, 6, 26); FADD_4S(7, 7, 27)
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(8, 8, 24); FADD_4S(9, 9, 25); FADD_4S(10, 10, 26); FADD_4S(11, 11, 27)
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(12, 12, 24); FADD_4S(13, 13, 25); FADD_4S(14, 14, 26); FADD_4S(15, 15, 27)

row8_8_act_neon:
	TST $2, R17
	BNE row8_8_relu_neon
	TST $4, R17
	BNE row8_8_clamp_neon
	B row8_8_store_neon

row8_8_relu_neon:
	VEOR V24.B16, V24.B16, V24.B16
	FMAX_4S(0, 0, 24);  FMAX_4S(1, 1, 24);  FMAX_4S(2, 2, 24);  FMAX_4S(3, 3, 24)
	FMAX_4S(4, 4, 24);  FMAX_4S(5, 5, 24);  FMAX_4S(6, 6, 24);  FMAX_4S(7, 7, 24)
	FMAX_4S(8, 8, 24);  FMAX_4S(9, 9, 24);  FMAX_4S(10, 10, 24); FMAX_4S(11, 11, 24)
	FMAX_4S(12, 12, 24); FMAX_4S(13, 13, 24); FMAX_4S(14, 14, 24); FMAX_4S(15, 15, 24)
	B row8_8_store_neon

row8_8_clamp_neon:
	MOVWU 144(R0), R6; DUP_4S_W(24, 6)
	MOVWU 148(R0), R6; DUP_4S_W(25, 6)
	FMAX_4S(0, 0, 24);  FMIN_4S(0, 0, 25);  FMAX_4S(1, 1, 24);  FMIN_4S(1, 1, 25)
	FMAX_4S(2, 2, 24);  FMIN_4S(2, 2, 25);  FMAX_4S(3, 3, 24);  FMIN_4S(3, 3, 25)
	FMAX_4S(4, 4, 24);  FMIN_4S(4, 4, 25);  FMAX_4S(5, 5, 24);  FMIN_4S(5, 5, 25)
	FMAX_4S(6, 6, 24);  FMIN_4S(6, 6, 25);  FMAX_4S(7, 7, 24);  FMIN_4S(7, 7, 25)
	FMAX_4S(8, 8, 24);  FMIN_4S(8, 8, 25);  FMAX_4S(9, 9, 24);  FMIN_4S(9, 9, 25)
	FMAX_4S(10, 10, 24); FMIN_4S(10, 10, 25); FMAX_4S(11, 11, 24); FMIN_4S(11, 11, 25)
	FMAX_4S(12, 12, 24); FMIN_4S(12, 12, 25); FMAX_4S(13, 13, 24); FMIN_4S(13, 13, 25)
	FMAX_4S(14, 14, 24); FMIN_4S(14, 14, 25); FMAX_4S(15, 15, 24); FMIN_4S(15, 15, 25)

row8_8_store_neon:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R3)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R3)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R3)

	ADD R7<<3, R2, R2
	SUB $8, R1, R1
	CMP $8, R1
	BGE row8_loop8_neon

	// ==== 4x8 tail loop ====
row8_loop4_check_neon:
	CMP $4, R1
	BLT row8_loop1_check_neon

row8_loop4_neon:
	TST $1, R17
	BNE row8_4_init_acc_neon

	MOV_16B(0, 28); MOV_16B(1, 29); MOV_16B(2, 28); MOV_16B(3, 29)
	MOV_16B(4, 28); MOV_16B(5, 29); MOV_16B(6, 28); MOV_16B(7, 29)
	B row8_4_work_neon

row8_4_init_acc_neon:
	MOVD R3, R4
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R4), [V4.S4, V5.S4, V6.S4, V7.S4]

row8_4_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row8_4_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row8_4_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row8_4_epilogue_neon

	MOVD R2, R11
	MOVD 8(R0), R12

row8_4_icb_neon:
	MOVD R11, R14
	MOVD R12, R15
	MOVD 80(R0), R9

row8_4_ky_neon:
	MOVD R14, R19
	ADD R7, R19, R20
	ADD R7, R20, R21
	ADD R7, R21, R22
	MOVD R15, R4
	MOVD 88(R0), R10
	LSL $1, R10, R10

row8_4_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]
	VLD1.P 16(R21), [V18.S4]
	VLD1.P 16(R22), [V19.S4]

	VLD1.P 32(R4), [V24.S4, V25.S4]
	VLD1.P 32(R4), [V26.S4, V27.S4]
	STEP_4x8_LANE(24, 25, 0)

	VLD1.P 32(R4), [V24.S4, V25.S4]
	STEP_4x8_LANE(26, 27, 1)

	VLD1.P 32(R4), [V26.S4, V27.S4]
	STEP_4x8_LANE(24, 25, 2)

	STEP_4x8_LANE(26, 27, 3)

	SUBS $1, R10, R10
	BNE row8_4_kxic_neon

	MOVD 104(R0), R6; ADD R6, R14, R14
	MOVD 120(R0), R6; ADD R6, R15, R15
	SUBS $1, R9, R9
	BNE row8_4_ky_neon

	MOVD 112(R0), R6; ADD R6, R11, R11
	MOVD 128(R0), R6; ADD R6, R12, R12
	SUBS $1, R8, R8
	BNE row8_4_icb_neon

row8_4_epilogue_neon:
	CBZ R5, row8_4_act_neon
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(0, 0, 24); FADD_4S(1, 1, 25); FADD_4S(2, 2, 26); FADD_4S(3, 3, 27)
	VLD1.P 64(R5), [V24.S4, V25.S4, V26.S4, V27.S4]
	FADD_4S(4, 4, 24); FADD_4S(5, 5, 25); FADD_4S(6, 6, 26); FADD_4S(7, 7, 27)

row8_4_act_neon:
	TST $2, R17
	BNE row8_4_relu_neon
	TST $4, R17
	BNE row8_4_clamp_neon
	B row8_4_store_neon

row8_4_relu_neon:
	VEOR V24.B16, V24.B16, V24.B16
	FMAX_4S(0, 0, 24); FMAX_4S(1, 1, 24); FMAX_4S(2, 2, 24); FMAX_4S(3, 3, 24)
	FMAX_4S(4, 4, 24); FMAX_4S(5, 5, 24); FMAX_4S(6, 6, 24); FMAX_4S(7, 7, 24)
	B row8_4_store_neon

row8_4_clamp_neon:
	MOVWU 144(R0), R6; DUP_4S_W(24, 6)
	MOVWU 148(R0), R6; DUP_4S_W(25, 6)
	FMAX_4S(0, 0, 24); FMIN_4S(0, 0, 25); FMAX_4S(1, 1, 24); FMIN_4S(1, 1, 25)
	FMAX_4S(2, 2, 24); FMIN_4S(2, 2, 25); FMAX_4S(3, 3, 24); FMIN_4S(3, 3, 25)
	FMAX_4S(4, 4, 24); FMIN_4S(4, 4, 25); FMAX_4S(5, 5, 24); FMIN_4S(5, 5, 25)
	FMAX_4S(6, 6, 24); FMIN_4S(6, 6, 25); FMAX_4S(7, 7, 24); FMIN_4S(7, 7, 25)

row8_4_store_neon:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R3)

	ADD R7<<2, R2, R2
	SUB $4, R1, R1
	CMP $4, R1
	BGE row8_loop4_neon

	// ==== 1x8 tail loop (2-way ILP unroll) ====
row8_loop1_check_neon:
	CMP $1, R1
	BLT ret_row8_neon

row8_loop1_neon:
	TST $1, R17
	BNE row8_1_init_acc_neon

	MOV_16B(0, 28); MOV_16B(1, 29)
	B row8_1_work_neon

row8_1_init_acc_neon:
	VLD1 (R3), [V0.S4, V1.S4]

row8_1_work_neon:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE row8_1_epilogue_neon
	MOVD 80(R0), R9
	CMP $0, R9
	BLE row8_1_epilogue_neon
	MOVD 88(R0), R10
	CMP $0, R10
	BLE row8_1_epilogue_neon

	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	MOVD R2, R11
	MOVD 8(R0), R12

row8_1_icb_neon:
	MOVD R11, R14
	MOVD R12, R15
	MOVD 80(R0), R9

row8_1_ky_neon:
	MOVD R14, R19
	MOVD R15, R4
	MOVD 88(R0), R10
	LSL $1, R10, R10

row8_1_kxic_neon:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 32(R4), [V24.S4, V25.S4]
	VLD1.P 32(R4), [V26.S4, V27.S4]
	FMLA_4S_LANE(0, 24, 16, 0); FMLA_4S_LANE(1, 25, 16, 0)
	FMLA_4S_LANE(2, 26, 16, 1); FMLA_4S_LANE(3, 27, 16, 1)

	VLD1.P 32(R4), [V24.S4, V25.S4]
	VLD1.P 32(R4), [V26.S4, V27.S4]
	FMLA_4S_LANE(0, 24, 16, 2); FMLA_4S_LANE(1, 25, 16, 2)
	FMLA_4S_LANE(2, 26, 16, 3); FMLA_4S_LANE(3, 27, 16, 3)

	SUBS $1, R10, R10
	BNE row8_1_kxic_neon

	MOVD 104(R0), R6; ADD R6, R14, R14
	MOVD 120(R0), R6; ADD R6, R15, R15
	SUBS $1, R9, R9
	BNE row8_1_ky_neon

	MOVD 112(R0), R6; ADD R6, R11, R11
	MOVD 128(R0), R6; ADD R6, R12, R12
	SUBS $1, R8, R8
	BNE row8_1_icb_neon

	FADD_4S(0, 0, 2); FADD_4S(1, 1, 3)

row8_1_epilogue_neon:
	CBZ R5, row8_1_act_neon
	VLD1.P 32(R5), [V24.S4, V25.S4]
	FADD_4S(0, 0, 24); FADD_4S(1, 1, 25)

row8_1_act_neon:
	TST $2, R17
	BNE row8_1_relu_neon
	TST $4, R17
	BNE row8_1_clamp_neon
	B row8_1_store_neon

row8_1_relu_neon:
	VEOR V24.B16, V24.B16, V24.B16
	FMAX_4S(0, 0, 24); FMAX_4S(1, 1, 24)
	B row8_1_store_neon

row8_1_clamp_neon:
	MOVWU 144(R0), R6; DUP_4S_W(24, 6)
	MOVWU 148(R0), R6; DUP_4S_W(25, 6)
	FMAX_4S(0, 0, 24); FMIN_4S(0, 0, 25)
	FMAX_4S(1, 1, 24); FMIN_4S(1, 1, 25)

row8_1_store_neon:
	VST1.P [V0.S4, V1.S4], 32(R3)

	ADD R7, R2, R2
	SUBS $1, R1, R1
	BNE row8_loop1_neon

ret_row8_neon:
	RET
