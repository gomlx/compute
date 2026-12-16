// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

#include "textflag.h"

// NEON macros
#define FMLA_4S_LANE(Vd, Vn, Vm, lane) \
	WORD $(0x4F801000 | (((lane)&1)<<21) | (((lane)&2)<<10) | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FADD_4S(Vd, Vn, Vm) WORD $(0x4E20D400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMAX_4S(Vd, Vn, Vm) WORD $(0x4E20F400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMIN_4S(Vd, Vn, Vm) WORD $(0x4EA0F400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define MOV_16B(Vd, Vn)     WORD $(0x4EA01C00 | ((Vn)<<16) | ((Vn)<<5) | (Vd))
#define DUP_4S_W(Vd, Rn)    WORD $(0x4E040C00 | ((Rn)<<5) | (Vd))
#define ZIP1_4S(Vd, Vn, Vm) WORD $(0x4E803800 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define ZIP2_4S(Vd, Vn, Vm) WORD $(0x4E807800 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define ZIP1_2D(Vd, Vn, Vm) WORD $(0x4EC03800 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define ZIP2_2D(Vd, Vn, Vm) WORD $(0x4EC07800 | ((Vm)<<16) | ((Vn)<<5) | (Vd))

#define TRANSPOSE_4x4_32(r0, r1, r2, r3, c0, c1, c2, c3, t0, t1, t2, t3) \
	ZIP1_4S(t0, r0, r1); \
	ZIP2_4S(t1, r0, r1); \
	ZIP1_4S(t2, r2, r3); \
	ZIP2_4S(t3, r2, r3); \
	ZIP1_2D(c0, t0, t2); \
	ZIP2_2D(c1, t0, t2); \
	ZIP1_2D(c2, t1, t3); \
	ZIP2_2D(c3, t1, t3)

// SVE / SME macros (SVL = 512-bit = 16 float32, P0 = all-true)
#define SVE_LD1W_P0(Zt, Xn, imm4) \
	WORD $(0xA540A000 | (((imm4)&0xF)<<16) | ((Xn)<<5) | (Zt))
#define SVE_ST1W_P0(Zt, Xn, imm4) \
	WORD $(0xE540E000 | (((imm4)&0xF)<<16) | ((Xn)<<5) | (Zt))
#define SVE_FADD_S(Zd, Zn, Zm) \
	WORD $(0x65800000 | ((Zm)<<16) | ((Zn)<<5) | (Zd))
#define SVE_FMAX_S(Zdn, Zm) \
	WORD $(0x65868000 | ((Zm)<<5) | (Zdn))
#define SVE_FMIN_S(Zdn, Zm) \
	WORD $(0x65878000 | ((Zm)<<5) | (Zdn))
#define SVE_DUP_S_W(Zd, Rn) \
	WORD $(0x05A03800 | ((Rn)<<5) | (Zd))
#define SVE_ZERO_S(Zd) \
	WORD $(0x25B8C000 | (Zd))
#define SME_FMOPA_S(Zda, Zn, Zm) \
	WORD $(0x80800000 | ((Zm)<<16) | ((Zn)<<5) | (Zda))

// smeAllOCArgs struct offsets (must match smeAllOCArgs in nchwc_sme_arm64.go):
//   0:  PackedIn       8:  WBase         16: OutBase
//   24: BiasBase       32: ResBase       40: OCBlocks
//   48: KTotal         56: WOCStride     64: OutOCStride
//   72: NPixels        80: Flags         88: ClampMin
//   92: ClampMax

// ===========================================================================
// 1. packNCHW16cKx32NEONAsm: Pack [kxCount, nPix4, 16_ic] -> [kxCount, 16_ic, 32_pix]
// ===========================================================================
// Packs nPix4 (MUST be a multiple of 4, <= 32 - colOffset) contiguous interior
// pixels into dstColPtr (= dstBase + colOffset*4) across kxCount filter taps.
//
// func packNCHW16cKx32NEONAsm(inPtr, dstColPtr unsafe.Pointer, inStepBytes, kxCount, nPix4 int)
TEXT ·packNCHW16cKx32NEONAsm(SB), NOSPLIT, $0-40
	MOVD inPtr+0(FP), R0
	MOVD dstColPtr+8(FP), R1
	MOVD inStepBytes+16(FP), R2
	MOVD kxCount+24(FP), R3
	MOVD nPix4+32(FP), R4

	CMP $0, R3
	BLE pack_kx32_ret
	CMP $4, R4
	BLT pack_kx32_ret

pack_kx32_kx_loop:
	MOVD R0, R5 // cur pixel ptr
	MOVD R1, R6 // cur dst col ptr
	MOVD R4, R7 // remaining pixels (multiple of 4)

pack_kx32_p4_loop:
	MOVD R5, R10
	ADD R2, R10, R11
	ADD R2, R11, R12
	ADD R2, R12, R13
	ADD R2, R13, R5

	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R11), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1 (R12), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R13), [V12.S4, V13.S4, V14.S4, V15.S4]

	MOVD R6, R14
	TRANSPOSE_4x4_32(0, 4, 8, 12, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1 [V20.S4], (R14); ADD $128, R14, R14
	VST1 [V21.S4], (R14); ADD $128, R14, R14
	VST1 [V22.S4], (R14); ADD $128, R14, R14
	VST1 [V23.S4], (R14); ADD $128, R14, R14

	TRANSPOSE_4x4_32(1, 5, 9, 13, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1 [V20.S4], (R14); ADD $128, R14, R14
	VST1 [V21.S4], (R14); ADD $128, R14, R14
	VST1 [V22.S4], (R14); ADD $128, R14, R14
	VST1 [V23.S4], (R14); ADD $128, R14, R14

	TRANSPOSE_4x4_32(2, 6, 10, 14, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1 [V20.S4], (R14); ADD $128, R14, R14
	VST1 [V21.S4], (R14); ADD $128, R14, R14
	VST1 [V22.S4], (R14); ADD $128, R14, R14
	VST1 [V23.S4], (R14); ADD $128, R14, R14

	TRANSPOSE_4x4_32(3, 7, 11, 15, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1 [V20.S4], (R14); ADD $128, R14, R14
	VST1 [V21.S4], (R14); ADD $128, R14, R14
	VST1 [V22.S4], (R14); ADD $128, R14, R14
	VST1 [V23.S4], (R14)

	ADD $16, R6, R6
	SUBS $4, R7, R7
	BGT pack_kx32_p4_loop

	ADD $64, R0, R0
	ADD $2048, R1, R1
	SUBS $1, R3, R3
	BNE pack_kx32_kx_loop

pack_kx32_ret:
	RET

// ===========================================================================
// 2. convNCHW16cSMEAllOCAsm: Single-SMSTART sweep over ALL OCblocks for <=32 pixels
// ===========================================================================
// Enters SMSTART ONCE, processes all OCblock pairs (32x32 via ZA0..ZA3) and any
// odd final OCblock (32x16 via ZA0+ZA2) with per-tile Darwin signal canary retry
// and in-register SVE Bias/Residual/ReLU/Clamp, then exits SMSTOP ONCE.
// KTotal must be a positive multiple of 16.
//
// func convNCHW16cSMEAllOCAsm(args *smeAllOCArgs)
TEXT ·convNCHW16cSMEAllOCAsm(SB), NOSPLIT, $0-8
	MOVD args+0(FP), R0
	MOVD 72(R0), R14 // nPixels (1..32)
	CMP $0, R14
	BLE sme_alloc_ret
	MOVD 40(R0), R5  // remaining OCBlocks
	CMP $0, R5
	BLE sme_alloc_ret
	MOVD 48(R0), R6  // KTotal (multiple of 16)
	CMP $0, R6
	BLE sme_alloc_ret

	MOVD 8(R0), R3   // cur W0
	MOVD 16(R0), R4  // cur Out0
	MOVD 24(R0), R7  // cur Bias0 (or 0)
	MOVD 32(R0), R26 // cur Res0 (or 0)
	MOVD 80(R0), R17 // Flags

	WORD $0xD503477F // SMSTART (ONCE for all OCblocks!)

	// ==== Pair loop: 2 OCblocks (32 OC) per iteration ====
sme_pair_check:
	CMP $2, R5
	BLT sme_odd_check

sme_pair_loop:
	MOVD 56(R0), R9
	ADD R9, R3, R10  // R10 = W1 = W0 + WOCStride

sme_pair_compute_retry:
	WORD $0x2598E3E7 // PTRUE P7.S
	WORD $0x25B8C03F // MOV Z31.S, #1 (signal canary)
	WORD $0x2598E3E0 // PTRUE P0.S
	WORD $0xC00800FF // ZERO {ZA}

	MOVD 0(R0), R8   // PackedIn
	MOVD R3, R1      // W0 cursor
	MOVD R10, R2     // W1 cursor
	MOVD R6, R11     // KTotal

sme_pair_k_loop4:
	// Step 0
	SVE_LD1W_P0(0, 8, 0)
	SVE_LD1W_P0(1, 8, 1)
	SVE_LD1W_P0(2, 1, 0)
	SVE_LD1W_P0(3, 2, 0)
	SME_FMOPA_S(0, 0, 2)
	SME_FMOPA_S(1, 0, 3)
	SME_FMOPA_S(2, 1, 2)
	SME_FMOPA_S(3, 1, 3)

	// Step 1
	SVE_LD1W_P0(4, 8, 2)
	SVE_LD1W_P0(5, 8, 3)
	SVE_LD1W_P0(6, 1, 1)
	SVE_LD1W_P0(7, 2, 1)
	SME_FMOPA_S(0, 4, 6)
	SME_FMOPA_S(1, 4, 7)
	SME_FMOPA_S(2, 5, 6)
	SME_FMOPA_S(3, 5, 7)

	// Step 2
	SVE_LD1W_P0(0, 8, 4)
	SVE_LD1W_P0(1, 8, 5)
	SVE_LD1W_P0(2, 1, 2)
	SVE_LD1W_P0(3, 2, 2)
	SME_FMOPA_S(0, 0, 2)
	SME_FMOPA_S(1, 0, 3)
	SME_FMOPA_S(2, 1, 2)
	SME_FMOPA_S(3, 1, 3)

	// Step 3
	SVE_LD1W_P0(4, 8, 6)
	SVE_LD1W_P0(5, 8, 7)
	SVE_LD1W_P0(6, 1, 3)
	SVE_LD1W_P0(7, 2, 3)
	SME_FMOPA_S(0, 4, 6)
	SME_FMOPA_S(1, 4, 7)
	SME_FMOPA_S(2, 5, 6)
	SME_FMOPA_S(3, 5, 7)

	ADD $512, R8, R8
	ADD $256, R1, R1
	ADD $256, R2, R2
	SUBS $4, R11, R11
	BNE sme_pair_k_loop4

	WORD $0x2598E3E7 // PTRUE P7.S
	WORD $0x05A1BFEB // LASTB W11, P7, Z31.S
	CBZ R11, sme_pair_compute_retry

	// ==== Store + epilogue for this pair ====
sme_pair_store_retry:
	WORD $0x2598E3E7
	WORD $0x25B8C03F
	WORD $0x2598E3E0

	CBZ R7, sme_pair_zero_bias
	SVE_LD1W_P0(28, 7, 0)
	SVE_LD1W_P0(29, 7, 1)
	B sme_pair_prep_act
sme_pair_zero_bias:
	SVE_ZERO_S(28)
	SVE_ZERO_S(29)

sme_pair_prep_act:
	TST $2, R17
	BNE sme_pair_prep_relu
	TST $4, R17
	BNE sme_pair_prep_clamp
	B sme_pair_store_begin
sme_pair_prep_relu:
	SVE_ZERO_S(26)
	B sme_pair_store_begin
sme_pair_prep_clamp:
	MOVWU 88(R0), R11; SVE_DUP_S_W(26, 11)
	MOVWU 92(R0), R11; SVE_DUP_S_W(27, 11)

sme_pair_store_begin:
	MOVD 64(R0), R9     // OutOCStride
	MOVD R4, R16        // Out0 top
	ADD R9, R4, R19     // Out1 top
	ADD $1024, R16, R20 // Out0 bot
	ADD $1024, R19, R21 // Out1 bot
	MOVD R26, R22       // Res0 top (or 0)
	ADD R9, R26, R23    // Res1 top
	ADD $1024, R22, R24 // Res0 bot
	ADD $1024, R23, R25 // Res1 bot

	MOVD $0, R12
	MOVD $16, R15

sme_pair_store_loop:
	CMP R14, R12
	BGE sme_pair_store_done

	WORD $0xC0820000 // MOVA Z0.S, P0/M, ZA0H.S[W12, 0]
	WORD $0xC0820081 // MOVA Z1.S, P0/M, ZA1H.S[W12, 0]
	SVE_FADD_S(0, 0, 28)
	SVE_FADD_S(1, 1, 29)
	CBZ R22, sme_pair_top_act
	SVE_LD1W_P0(4, 22, 0)
	SVE_LD1W_P0(5, 23, 0)
	SVE_FADD_S(0, 0, 4)
	SVE_FADD_S(1, 1, 5)
	ADD $64, R22, R22
	ADD $64, R23, R23
sme_pair_top_act:
	TST $2, R17
	BNE sme_pair_top_relu
	TST $4, R17
	BNE sme_pair_top_clamp
	B sme_pair_top_st
sme_pair_top_relu:
	SVE_FMAX_S(0, 26)
	SVE_FMAX_S(1, 26)
	B sme_pair_top_st
sme_pair_top_clamp:
	SVE_FMAX_S(0, 26); SVE_FMIN_S(0, 27)
	SVE_FMAX_S(1, 26); SVE_FMIN_S(1, 27)
sme_pair_top_st:
	SVE_ST1W_P0(0, 16, 0)
	SVE_ST1W_P0(1, 19, 0)

	CMP R14, R15
	BGE sme_pair_skip_bot

	WORD $0xC0820102 // MOVA Z2.S, P0/M, ZA2H.S[W12, 0]
	WORD $0xC0820183 // MOVA Z3.S, P0/M, ZA3H.S[W12, 0]
	SVE_FADD_S(2, 2, 28)
	SVE_FADD_S(3, 3, 29)
	CBZ R22, sme_pair_bot_act
	SVE_LD1W_P0(4, 24, 0)
	SVE_LD1W_P0(5, 25, 0)
	SVE_FADD_S(2, 2, 4)
	SVE_FADD_S(3, 3, 5)
	ADD $64, R24, R24
	ADD $64, R25, R25
sme_pair_bot_act:
	TST $2, R17
	BNE sme_pair_bot_relu
	TST $4, R17
	BNE sme_pair_bot_clamp
	B sme_pair_bot_st
sme_pair_bot_relu:
	SVE_FMAX_S(2, 26)
	SVE_FMAX_S(3, 26)
	B sme_pair_bot_st
sme_pair_bot_clamp:
	SVE_FMAX_S(2, 26); SVE_FMIN_S(2, 27)
	SVE_FMAX_S(3, 26); SVE_FMIN_S(3, 27)
sme_pair_bot_st:
	SVE_ST1W_P0(2, 20, 0)
	SVE_ST1W_P0(3, 21, 0)

sme_pair_skip_bot:
	ADD $1, R12, R12
	ADD $1, R15, R15
	ADD $64, R16, R16
	ADD $64, R19, R19
	ADD $64, R20, R20
	ADD $64, R21, R21
	CMP $16, R12
	BLT sme_pair_store_loop

sme_pair_store_done:
	WORD $0x2598E3E7
	WORD $0x05A1BFEB
	CBZ R11, sme_pair_store_retry

	// Advance pointers by 2 OCblocks
	MOVD 56(R0), R9; ADD R9<<1, R3, R3
	MOVD 64(R0), R9; ADD R9<<1, R4, R4
	CBZ R7, sme_pair_no_bias_adv
	ADD $128, R7, R7
sme_pair_no_bias_adv:
	CBZ R26, sme_pair_no_res_adv
	ADD R9<<1, R26, R26
sme_pair_no_res_adv:
	SUB $2, R5, R5
	CMP $2, R5
	BGE sme_pair_loop

	// ==== Optional odd final OCblock (16 OC via ZA0 + ZA2) ====
sme_odd_check:
	CBZ R5, sme_alloc_done

sme_odd_compute_retry:
	WORD $0x2598E3E7
	WORD $0x25B8C03F
	WORD $0x2598E3E0
	WORD $0xC00800FF

	MOVD 0(R0), R8
	MOVD R3, R1
	MOVD R6, R11

sme_odd_k_loop4:
	SVE_LD1W_P0(0, 8, 0); SVE_LD1W_P0(1, 8, 1); SVE_LD1W_P0(2, 1, 0)
	SME_FMOPA_S(0, 0, 2); SME_FMOPA_S(2, 1, 2)

	SVE_LD1W_P0(4, 8, 2); SVE_LD1W_P0(5, 8, 3); SVE_LD1W_P0(6, 1, 1)
	SME_FMOPA_S(0, 4, 6); SME_FMOPA_S(2, 5, 6)

	SVE_LD1W_P0(0, 8, 4); SVE_LD1W_P0(1, 8, 5); SVE_LD1W_P0(2, 1, 2)
	SME_FMOPA_S(0, 0, 2); SME_FMOPA_S(2, 1, 2)

	SVE_LD1W_P0(4, 8, 6); SVE_LD1W_P0(5, 8, 7); SVE_LD1W_P0(6, 1, 3)
	SME_FMOPA_S(0, 4, 6); SME_FMOPA_S(2, 5, 6)

	ADD $512, R8, R8
	ADD $256, R1, R1
	SUBS $4, R11, R11
	BNE sme_odd_k_loop4

	WORD $0x2598E3E7
	WORD $0x05A1BFEB
	CBZ R11, sme_odd_compute_retry

sme_odd_store_retry:
	WORD $0x2598E3E7
	WORD $0x25B8C03F
	WORD $0x2598E3E0

	CBZ R7, sme_odd_zero_bias
	SVE_LD1W_P0(28, 7, 0)
	B sme_odd_prep_act
sme_odd_zero_bias:
	SVE_ZERO_S(28)

sme_odd_prep_act:
	TST $2, R17
	BNE sme_odd_prep_relu
	TST $4, R17
	BNE sme_odd_prep_clamp
	B sme_odd_store_begin
sme_odd_prep_relu:
	SVE_ZERO_S(26)
	B sme_odd_store_begin
sme_odd_prep_clamp:
	MOVWU 88(R0), R11; SVE_DUP_S_W(26, 11)
	MOVWU 92(R0), R11; SVE_DUP_S_W(27, 11)

sme_odd_store_begin:
	MOVD R4, R16
	ADD $1024, R16, R20
	MOVD R26, R22
	ADD $1024, R22, R24
	MOVD $0, R12
	MOVD $16, R15

sme_odd_store_loop:
	CMP R14, R12
	BGE sme_odd_store_done

	WORD $0xC0820000 // MOVA Z0.S, P0/M, ZA0H.S[W12, 0]
	SVE_FADD_S(0, 0, 28)
	CBZ R22, sme_odd_top_act
	SVE_LD1W_P0(4, 22, 0)
	SVE_FADD_S(0, 0, 4)
	ADD $64, R22, R22
sme_odd_top_act:
	TST $2, R17
	BNE sme_odd_top_relu
	TST $4, R17
	BNE sme_odd_top_clamp
	B sme_odd_top_st
sme_odd_top_relu:
	SVE_FMAX_S(0, 26)
	B sme_odd_top_st
sme_odd_top_clamp:
	SVE_FMAX_S(0, 26); SVE_FMIN_S(0, 27)
sme_odd_top_st:
	SVE_ST1W_P0(0, 16, 0)

	CMP R14, R15
	BGE sme_odd_skip_bot

	WORD $0xC0820102 // MOVA Z2.S, P0/M, ZA2H.S[W12, 0]
	SVE_FADD_S(2, 2, 28)
	CBZ R22, sme_odd_bot_act
	SVE_LD1W_P0(4, 24, 0)
	SVE_FADD_S(2, 2, 4)
	ADD $64, R24, R24
sme_odd_bot_act:
	TST $2, R17
	BNE sme_odd_bot_relu
	TST $4, R17
	BNE sme_odd_bot_clamp
	B sme_odd_bot_st
sme_odd_bot_relu:
	SVE_FMAX_S(2, 26)
	B sme_odd_bot_st
sme_odd_bot_clamp:
	SVE_FMAX_S(2, 26); SVE_FMIN_S(2, 27)
sme_odd_bot_st:
	SVE_ST1W_P0(2, 20, 0)

sme_odd_skip_bot:
	ADD $1, R12, R12
	ADD $1, R15, R15
	ADD $64, R16, R16
	ADD $64, R20, R20
	CMP $16, R12
	BLT sme_odd_store_loop

sme_odd_store_done:
	WORD $0x2598E3E7
	WORD $0x05A1BFEB
	CBZ R11, sme_odd_store_retry

sme_alloc_done:
	WORD $0xD503467F // SMSTOP (ONCE for all OCblocks!)
sme_alloc_ret:
	RET

// ===========================================================================
// 3. convNCHW16cRow16NEONAsm: Direct unpacked NCHW16c NEON microkernel
// ===========================================================================
// Processes nPixels contiguous output pixels for 1 OCblock (16 OC = 4 x V.S4)
// in 4x16, 2x16, and 1x16 tiles. Used for small layers and hybrid NEON co-execution.
//
// func convNCHW16cRow16NEONAsm(args *conv.NCHWcTileArgs, nPixels int)
#define STEP_16c_4x16_LANE(W0, W1, W2, W3, LANE) \
	FMLA_4S_LANE(0, W0, 16, LANE);  FMLA_4S_LANE(1, W1, 16, LANE); \
	FMLA_4S_LANE(2, W2, 16, LANE);  FMLA_4S_LANE(3, W3, 16, LANE); \
	FMLA_4S_LANE(4, W0, 17, LANE);  FMLA_4S_LANE(5, W1, 17, LANE); \
	FMLA_4S_LANE(6, W2, 17, LANE);  FMLA_4S_LANE(7, W3, 17, LANE); \
	FMLA_4S_LANE(8, W0, 18, LANE);  FMLA_4S_LANE(9, W1, 18, LANE); \
	FMLA_4S_LANE(10, W2, 18, LANE); FMLA_4S_LANE(11, W3, 18, LANE); \
	FMLA_4S_LANE(12, W0, 19, LANE); FMLA_4S_LANE(13, W1, 19, LANE); \
	FMLA_4S_LANE(14, W2, 19, LANE); FMLA_4S_LANE(15, W3, 19, LANE)

#define STEP_16c_2x16_LANE(W0, W1, W2, W3, LANE) \
	FMLA_4S_LANE(0, W0, 16, LANE); FMLA_4S_LANE(1, W1, 16, LANE); \
	FMLA_4S_LANE(2, W2, 16, LANE); FMLA_4S_LANE(3, W3, 16, LANE); \
	FMLA_4S_LANE(4, W0, 17, LANE); FMLA_4S_LANE(5, W1, 17, LANE); \
	FMLA_4S_LANE(6, W2, 17, LANE); FMLA_4S_LANE(7, W3, 17, LANE)

TEXT ·convNCHW16cRow16NEONAsm(SB), NOSPLIT, $0-16
	MOVD args+0(FP), R0
	MOVD nPixels+8(FP), R1
	CMP $0, R1
	BLE ret_16c_neon

	MOVD 0(R0), R2
	MOVD 24(R0), R3
	MOVD 56(R0), R5
	MOVD 96(R0), R7
	MOVD 136(R0), R17

	MOVD 40(R0), R8
	CBZ R8, r16c_zero_bias
	VLD1 (R8), [V28.S4, V29.S4, V30.S4, V31.S4]
	B r16c_loop4_check

r16c_zero_bias:
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

r16c_loop4_check:
	CMP $4, R1
	BLT r16c_loop2_check

r16c_loop4:
	TST $1, R17
	BNE r16c_4_init_acc

	MOV_16B(0, 28);  MOV_16B(1, 29);  MOV_16B(2, 30);  MOV_16B(3, 31)
	MOV_16B(4, 28);  MOV_16B(5, 29);  MOV_16B(6, 30);  MOV_16B(7, 31)
	MOV_16B(8, 28);  MOV_16B(9, 29);  MOV_16B(10, 30); MOV_16B(11, 31)
	MOV_16B(12, 28); MOV_16B(13, 29); MOV_16B(14, 30); MOV_16B(15, 31)
	B r16c_4_work

r16c_4_init_acc:
	MOVD R3, R19
	VLD1.P 64(R19), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R19), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R19), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1 (R19), [V12.S4, V13.S4, V14.S4, V15.S4]

r16c_4_work:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE r16c_4_epilogue
	MOVD 80(R0), R9
	CMP $0, R9
	BLE r16c_4_epilogue
	MOVD 88(R0), R10
	CMP $0, R10
	BLE r16c_4_epilogue

	MOVD R2, R11
	MOVD 8(R0), R12

r16c_4_icb:
	MOVD R11, R14
	MOVD R12, R15
	MOVD 80(R0), R9

r16c_4_ky:
	MOVD R14, R19
	ADD R7, R19, R20
	ADD R7, R20, R21
	ADD R7, R21, R22
	MOVD R15, R23
	MOVD 88(R0), R10
	LSL $2, R10, R10

r16c_4_kxic:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]
	VLD1.P 16(R21), [V18.S4]
	VLD1.P 16(R22), [V19.S4]

	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	STEP_16c_4x16_LANE(20, 21, 22, 23, 0)

	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	STEP_16c_4x16_LANE(24, 25, 26, 27, 1)

	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	STEP_16c_4x16_LANE(20, 21, 22, 23, 2)

	STEP_16c_4x16_LANE(24, 25, 26, 27, 3)

	SUBS $1, R10, R10
	BNE r16c_4_kxic

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15
	SUBS $1, R9, R9
	BNE r16c_4_ky

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12
	SUBS $1, R8, R8
	BNE r16c_4_icb

r16c_4_epilogue:
	CBZ R5, r16c_4_act
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21); FADD_4S(2, 2, 22); FADD_4S(3, 3, 23)
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(4, 4, 20); FADD_4S(5, 5, 21); FADD_4S(6, 6, 22); FADD_4S(7, 7, 23)
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(8, 8, 20); FADD_4S(9, 9, 21); FADD_4S(10, 10, 22); FADD_4S(11, 11, 23)
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(12, 12, 20); FADD_4S(13, 13, 21); FADD_4S(14, 14, 22); FADD_4S(15, 15, 23)

r16c_4_act:
	TST $2, R17
	BNE r16c_4_relu
	TST $4, R17
	BNE r16c_4_clamp
	B r16c_4_store

r16c_4_relu:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20);  FMAX_4S(1, 1, 20);  FMAX_4S(2, 2, 20);  FMAX_4S(3, 3, 20)
	FMAX_4S(4, 4, 20);  FMAX_4S(5, 5, 20);  FMAX_4S(6, 6, 20);  FMAX_4S(7, 7, 20)
	FMAX_4S(8, 8, 20);  FMAX_4S(9, 9, 20);  FMAX_4S(10, 10, 20); FMAX_4S(11, 11, 20)
	FMAX_4S(12, 12, 20); FMAX_4S(13, 13, 20); FMAX_4S(14, 14, 20); FMAX_4S(15, 15, 20)
	B r16c_4_store

r16c_4_clamp:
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

r16c_4_store:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R3)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R3)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R3)

	ADD R7<<2, R2, R2
	SUB $4, R1, R1
	CMP $4, R1
	BGE r16c_loop4

r16c_loop2_check:
	CMP $2, R1
	BLT r16c_loop1_check

r16c_loop2:
	TST $1, R17
	BNE r16c_2_init_acc

	MOV_16B(0, 28); MOV_16B(1, 29); MOV_16B(2, 30); MOV_16B(3, 31)
	MOV_16B(4, 28); MOV_16B(5, 29); MOV_16B(6, 30); MOV_16B(7, 31)
	B r16c_2_work

r16c_2_init_acc:
	MOVD R3, R19
	VLD1.P 64(R19), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R19), [V4.S4, V5.S4, V6.S4, V7.S4]

r16c_2_work:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE r16c_2_epilogue
	MOVD 80(R0), R9
	CMP $0, R9
	BLE r16c_2_epilogue
	MOVD 88(R0), R10
	CMP $0, R10
	BLE r16c_2_epilogue

	MOVD R2, R11
	MOVD 8(R0), R12

r16c_2_icb:
	MOVD R11, R14
	MOVD R12, R15
	MOVD 80(R0), R9

r16c_2_ky:
	MOVD R14, R19
	ADD R7, R19, R20
	MOVD R15, R23
	MOVD 88(R0), R10
	LSL $2, R10, R10

r16c_2_kxic:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 16(R20), [V17.S4]

	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	STEP_16c_2x16_LANE(20, 21, 22, 23, 0)

	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	STEP_16c_2x16_LANE(24, 25, 26, 27, 1)

	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	STEP_16c_2x16_LANE(20, 21, 22, 23, 2)

	STEP_16c_2x16_LANE(24, 25, 26, 27, 3)

	SUBS $1, R10, R10
	BNE r16c_2_kxic

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15
	SUBS $1, R9, R9
	BNE r16c_2_ky

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12
	SUBS $1, R8, R8
	BNE r16c_2_icb

r16c_2_epilogue:
	CBZ R5, r16c_2_act
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21); FADD_4S(2, 2, 22); FADD_4S(3, 3, 23)
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(4, 4, 20); FADD_4S(5, 5, 21); FADD_4S(6, 6, 22); FADD_4S(7, 7, 23)

r16c_2_act:
	TST $2, R17
	BNE r16c_2_relu
	TST $4, R17
	BNE r16c_2_clamp
	B r16c_2_store

r16c_2_relu:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20); FMAX_4S(1, 1, 20); FMAX_4S(2, 2, 20); FMAX_4S(3, 3, 20)
	FMAX_4S(4, 4, 20); FMAX_4S(5, 5, 20); FMAX_4S(6, 6, 20); FMAX_4S(7, 7, 20)
	B r16c_2_store

r16c_2_clamp:
	MOVWU 144(R0), R25; DUP_4S_W(20, 25)
	MOVWU 148(R0), R25; DUP_4S_W(21, 25)
	FMAX_4S(0, 0, 20); FMIN_4S(0, 0, 21); FMAX_4S(1, 1, 20); FMIN_4S(1, 1, 21)
	FMAX_4S(2, 2, 20); FMIN_4S(2, 2, 21); FMAX_4S(3, 3, 20); FMIN_4S(3, 3, 21)
	FMAX_4S(4, 4, 20); FMIN_4S(4, 4, 21); FMAX_4S(5, 5, 20); FMIN_4S(5, 5, 21)
	FMAX_4S(6, 6, 20); FMIN_4S(6, 6, 21); FMAX_4S(7, 7, 20); FMIN_4S(7, 7, 21)

r16c_2_store:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R3)

	ADD R7<<1, R2, R2
	SUB $2, R1, R1
	CMP $2, R1
	BGE r16c_loop2

r16c_loop1_check:
	CMP $1, R1
	BLT ret_16c_neon

r16c_loop1:
	TST $1, R17
	BNE r16c_1_init_acc

	MOV_16B(0, 28); MOV_16B(1, 29); MOV_16B(2, 30); MOV_16B(3, 31)
	B r16c_1_work

r16c_1_init_acc:
	VLD1 (R3), [V0.S4, V1.S4, V2.S4, V3.S4]

r16c_1_work:
	MOVD 72(R0), R8
	CMP $0, R8
	BLE r16c_1_epilogue
	MOVD 80(R0), R9
	CMP $0, R9
	BLE r16c_1_epilogue
	MOVD 88(R0), R10
	CMP $0, R10
	BLE r16c_1_epilogue

	VEOR V4.B16, V4.B16, V4.B16; VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16; VEOR V7.B16, V7.B16, V7.B16

	MOVD R2, R11
	MOVD 8(R0), R12

r16c_1_icb:
	MOVD R11, R14
	MOVD R12, R15
	MOVD 80(R0), R9

r16c_1_ky:
	MOVD R14, R19
	MOVD R15, R23
	MOVD 88(R0), R10
	LSL $2, R10, R10

r16c_1_kxic:
	VLD1.P 16(R19), [V16.S4]
	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	FMLA_4S_LANE(0, 20, 16, 0); FMLA_4S_LANE(1, 21, 16, 0)
	FMLA_4S_LANE(2, 22, 16, 0); FMLA_4S_LANE(3, 23, 16, 0)
	FMLA_4S_LANE(4, 24, 16, 1); FMLA_4S_LANE(5, 25, 16, 1)
	FMLA_4S_LANE(6, 26, 16, 1); FMLA_4S_LANE(7, 27, 16, 1)

	VLD1.P 64(R23), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1.P 64(R23), [V24.S4, V25.S4, V26.S4, V27.S4]
	FMLA_4S_LANE(0, 20, 16, 2); FMLA_4S_LANE(1, 21, 16, 2)
	FMLA_4S_LANE(2, 22, 16, 2); FMLA_4S_LANE(3, 23, 16, 2)
	FMLA_4S_LANE(4, 24, 16, 3); FMLA_4S_LANE(5, 25, 16, 3)
	FMLA_4S_LANE(6, 26, 16, 3); FMLA_4S_LANE(7, 27, 16, 3)

	SUBS $1, R10, R10
	BNE r16c_1_kxic

	MOVD 104(R0), R25; ADD R25, R14, R14
	MOVD 120(R0), R25; ADD R25, R15, R15
	SUBS $1, R9, R9
	BNE r16c_1_ky

	MOVD 112(R0), R25; ADD R25, R11, R11
	MOVD 128(R0), R25; ADD R25, R12, R12
	SUBS $1, R8, R8
	BNE r16c_1_icb

	FADD_4S(0, 0, 4); FADD_4S(1, 1, 5)
	FADD_4S(2, 2, 6); FADD_4S(3, 3, 7)

r16c_1_epilogue:
	CBZ R5, r16c_1_act
	VLD1.P 64(R5), [V20.S4, V21.S4, V22.S4, V23.S4]
	FADD_4S(0, 0, 20); FADD_4S(1, 1, 21); FADD_4S(2, 2, 22); FADD_4S(3, 3, 23)

r16c_1_act:
	TST $2, R17
	BNE r16c_1_relu
	TST $4, R17
	BNE r16c_1_clamp
	B r16c_1_store

r16c_1_relu:
	VEOR V20.B16, V20.B16, V20.B16
	FMAX_4S(0, 0, 20); FMAX_4S(1, 1, 20); FMAX_4S(2, 2, 20); FMAX_4S(3, 3, 20)
	B r16c_1_store

r16c_1_clamp:
	MOVWU 144(R0), R25; DUP_4S_W(20, 25)
	MOVWU 148(R0), R25; DUP_4S_W(21, 25)
	FMAX_4S(0, 0, 20); FMIN_4S(0, 0, 21); FMAX_4S(1, 1, 20); FMIN_4S(1, 1, 21)
	FMAX_4S(2, 2, 20); FMIN_4S(2, 2, 21); FMAX_4S(3, 3, 20); FMIN_4S(3, 3, 21)

r16c_1_store:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)

	ADD R7, R2, R2
	SUBS $1, R1, R1
	BNE r16c_loop1

ret_16c_neon:
	RET
