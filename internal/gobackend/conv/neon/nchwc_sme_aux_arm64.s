// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

#include "textflag.h"

#define FADD_4S(Vd, Vn, Vm) WORD $(0x4E20D400 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
#define FMLA_4S(Vd, Vn, Vm) WORD $(0x4E20CC00 | ((Vm)<<16) | ((Vn)<<5) | (Vd))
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

// func convNCHW16cDepthwise3x3HalfRowNEONAsm(
//     r0, r1, r2, wPtr, outPtr, biasPtr, resPtr unsafe.Pointer,
//     nPixels, strideW int, flags int64, clampMin, clampMax float32)
//
// Zero-spill interior 3x3 depthwise row kernel processing one 8-channel half
// (lanes 0..7 or lanes 8..15) of an NCHW16c row (64-byte pixel stride).
// Pins all 9 x 2 = 18 weight V-regs (V14..V31) + bias (V8..V9) + 4 pixel
// accumulators (V0..V7) + sliding input pair (V10..V11) + scratch (V12..V13)
// = 32 V-registers exact fit. Called twice per interior row (+0B and +32B)
// so all 12 cores execute in parallel without SME lock contention.
TEXT ·convNCHW16cDepthwise3x3HalfRowNEONAsm(SB), NOSPLIT, $0-88
	MOVD r0+0(FP), R0
	MOVD r1+8(FP), R1
	MOVD r2+16(FP), R2
	MOVD wPtr+24(FP), R3
	MOVD outPtr+32(FP), R4
	MOVD biasPtr+40(FP), R5
	MOVD resPtr+48(FP), R6
	MOVD nPixels+56(FP), R7
	MOVD strideW+64(FP), R8
	MOVD flags+72(FP), R9

	CMP $0, R7
	BLE dw16c_ret

	// Load 9 taps (each tap is 64B apart in wBlock[9, 16]; read 32B = 8 channels per tap).
	VLD1 (R3), [V14.S4, V15.S4]; ADD $64, R3, R3 // w00
	VLD1 (R3), [V16.S4, V17.S4]; ADD $64, R3, R3 // w01
	VLD1 (R3), [V18.S4, V19.S4]; ADD $64, R3, R3 // w02
	VLD1 (R3), [V20.S4, V21.S4]; ADD $64, R3, R3 // w10
	VLD1 (R3), [V22.S4, V23.S4]; ADD $64, R3, R3 // w11
	VLD1 (R3), [V24.S4, V25.S4]; ADD $64, R3, R3 // w12
	VLD1 (R3), [V26.S4, V27.S4]; ADD $64, R3, R3 // w20
	VLD1 (R3), [V28.S4, V29.S4]; ADD $64, R3, R3 // w21
	VLD1 (R3), [V30.S4, V31.S4]                  // w22

	CBZ R5, dw16c_zero_bias
	VLD1 (R5), [V8.S4, V9.S4]
	B dw16c_dispatch

dw16c_zero_bias:
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16

dw16c_dispatch:
	CMP $1, R8
	BNE dw16c_s2_loop4_check

	// ==== strideW == 1: 4 pixels per iter (64B pixel step) ====
dw16c_s1_loop4_check:
	CMP $4, R7
	BLT dw16c_loop1_check

dw16c_s1_loop4:
	MOV_16B(0, 8); MOV_16B(1, 9); MOV_16B(2, 8); MOV_16B(3, 9)
	MOV_16B(4, 8); MOV_16B(5, 9); MOV_16B(6, 8); MOV_16B(7, 9)

	// Row 0
	MOVD R0, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 14); FMLA_4S(1, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 16); FMLA_4S(1, 11, 17); FMLA_4S(2, 10, 14); FMLA_4S(3, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 18); FMLA_4S(1, 11, 19); FMLA_4S(2, 10, 16); FMLA_4S(3, 11, 17); FMLA_4S(4, 10, 14); FMLA_4S(5, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(2, 10, 18); FMLA_4S(3, 11, 19); FMLA_4S(4, 10, 16); FMLA_4S(5, 11, 17); FMLA_4S(6, 10, 14); FMLA_4S(7, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(4, 10, 18); FMLA_4S(5, 11, 19); FMLA_4S(6, 10, 16); FMLA_4S(7, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4]
	FMLA_4S(6, 10, 18); FMLA_4S(7, 11, 19)

	// Row 1
	MOVD R1, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 20); FMLA_4S(1, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 22); FMLA_4S(1, 11, 23); FMLA_4S(2, 10, 20); FMLA_4S(3, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 24); FMLA_4S(1, 11, 25); FMLA_4S(2, 10, 22); FMLA_4S(3, 11, 23); FMLA_4S(4, 10, 20); FMLA_4S(5, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(2, 10, 24); FMLA_4S(3, 11, 25); FMLA_4S(4, 10, 22); FMLA_4S(5, 11, 23); FMLA_4S(6, 10, 20); FMLA_4S(7, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(4, 10, 24); FMLA_4S(5, 11, 25); FMLA_4S(6, 10, 22); FMLA_4S(7, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4]
	FMLA_4S(6, 10, 24); FMLA_4S(7, 11, 25)

	// Row 2
	MOVD R2, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 26); FMLA_4S(1, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 28); FMLA_4S(1, 11, 29); FMLA_4S(2, 10, 26); FMLA_4S(3, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(0, 10, 30); FMLA_4S(1, 11, 31); FMLA_4S(2, 10, 28); FMLA_4S(3, 11, 29); FMLA_4S(4, 10, 26); FMLA_4S(5, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(2, 10, 30); FMLA_4S(3, 11, 31); FMLA_4S(4, 10, 28); FMLA_4S(5, 11, 29); FMLA_4S(6, 10, 26); FMLA_4S(7, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10
	FMLA_4S(4, 10, 30); FMLA_4S(5, 11, 31); FMLA_4S(6, 10, 28); FMLA_4S(7, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4]
	FMLA_4S(6, 10, 30); FMLA_4S(7, 11, 31)

	CBZ R6, dw16c_s1_4_act
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(0, 0, 10); FADD_4S(1, 1, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(2, 2, 10); FADD_4S(3, 3, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(4, 4, 10); FADD_4S(5, 5, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(6, 6, 10); FADD_4S(7, 7, 11)

dw16c_s1_4_act:
	TST $2, R9
	BNE dw16c_s1_4_relu
	TST $4, R9
	BNE dw16c_s1_4_clamp
	B dw16c_s1_4_store

dw16c_s1_4_relu:
	VEOR V12.B16, V12.B16, V12.B16
	FMAX_4S(0, 0, 12); FMAX_4S(1, 1, 12); FMAX_4S(2, 2, 12); FMAX_4S(3, 3, 12)
	FMAX_4S(4, 4, 12); FMAX_4S(5, 5, 12); FMAX_4S(6, 6, 12); FMAX_4S(7, 7, 12)
	B dw16c_s1_4_store

dw16c_s1_4_clamp:
	MOVWU clampMin+80(FP), R10; DUP_4S_W(12, 10)
	MOVWU clampMax+84(FP), R10; DUP_4S_W(13, 10)
	FMAX_4S(0, 0, 12); FMIN_4S(0, 0, 13); FMAX_4S(1, 1, 12); FMIN_4S(1, 1, 13)
	FMAX_4S(2, 2, 12); FMIN_4S(2, 2, 13); FMAX_4S(3, 3, 12); FMIN_4S(3, 3, 13)
	FMAX_4S(4, 4, 12); FMIN_4S(4, 4, 13); FMAX_4S(5, 5, 12); FMIN_4S(5, 5, 13)
	FMAX_4S(6, 6, 12); FMIN_4S(6, 6, 13); FMAX_4S(7, 7, 12); FMIN_4S(7, 7, 13)

dw16c_s1_4_store:
	VST1 [V0.S4, V1.S4], (R4); ADD $64, R4, R4
	VST1 [V2.S4, V3.S4], (R4); ADD $64, R4, R4
	VST1 [V4.S4, V5.S4], (R4); ADD $64, R4, R4
	VST1 [V6.S4, V7.S4], (R4); ADD $64, R4, R4
	ADD $256, R0, R0
	ADD $256, R1, R1
	ADD $256, R2, R2
	SUB $4, R7, R7
	CMP $4, R7
	BGE dw16c_s1_loop4
	B dw16c_loop1_check

	// ==== strideW == 2: 4 pixels per iter ====
dw16c_s2_loop4_check:
	CMP $4, R7
	BLT dw16c_loop1_check

dw16c_s2_loop4:
	MOV_16B(0, 8); MOV_16B(1, 9); MOV_16B(2, 8); MOV_16B(3, 9)
	MOV_16B(4, 8); MOV_16B(5, 9); MOV_16B(6, 8); MOV_16B(7, 9)

	// Row 0
	MOVD R0, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 14); FMLA_4S(1, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 16); FMLA_4S(1, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 18); FMLA_4S(1, 11, 19); FMLA_4S(2, 10, 14); FMLA_4S(3, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 16); FMLA_4S(3, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 18); FMLA_4S(3, 11, 19); FMLA_4S(4, 10, 14); FMLA_4S(5, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 16); FMLA_4S(5, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 18); FMLA_4S(5, 11, 19); FMLA_4S(6, 10, 14); FMLA_4S(7, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(6, 10, 16); FMLA_4S(7, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(6, 10, 18); FMLA_4S(7, 11, 19)

	// Row 1
	MOVD R1, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 20); FMLA_4S(1, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 22); FMLA_4S(1, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 24); FMLA_4S(1, 11, 25); FMLA_4S(2, 10, 20); FMLA_4S(3, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 22); FMLA_4S(3, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 24); FMLA_4S(3, 11, 25); FMLA_4S(4, 10, 20); FMLA_4S(5, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 22); FMLA_4S(5, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 24); FMLA_4S(5, 11, 25); FMLA_4S(6, 10, 20); FMLA_4S(7, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(6, 10, 22); FMLA_4S(7, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(6, 10, 24); FMLA_4S(7, 11, 25)

	// Row 2
	MOVD R2, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 26); FMLA_4S(1, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 28); FMLA_4S(1, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 30); FMLA_4S(1, 11, 31); FMLA_4S(2, 10, 26); FMLA_4S(3, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 28); FMLA_4S(3, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(2, 10, 30); FMLA_4S(3, 11, 31); FMLA_4S(4, 10, 26); FMLA_4S(5, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 28); FMLA_4S(5, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(4, 10, 30); FMLA_4S(5, 11, 31); FMLA_4S(6, 10, 26); FMLA_4S(7, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(6, 10, 28); FMLA_4S(7, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(6, 10, 30); FMLA_4S(7, 11, 31)

	CBZ R6, dw16c_s2_4_act
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(0, 0, 10); FADD_4S(1, 1, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(2, 2, 10); FADD_4S(3, 3, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(4, 4, 10); FADD_4S(5, 5, 11)
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6; FADD_4S(6, 6, 10); FADD_4S(7, 7, 11)

dw16c_s2_4_act:
	TST $2, R9
	BNE dw16c_s2_4_relu
	TST $4, R9
	BNE dw16c_s2_4_clamp
	B dw16c_s2_4_store

dw16c_s2_4_relu:
	VEOR V12.B16, V12.B16, V12.B16
	FMAX_4S(0, 0, 12); FMAX_4S(1, 1, 12); FMAX_4S(2, 2, 12); FMAX_4S(3, 3, 12)
	FMAX_4S(4, 4, 12); FMAX_4S(5, 5, 12); FMAX_4S(6, 6, 12); FMAX_4S(7, 7, 12)
	B dw16c_s2_4_store

dw16c_s2_4_clamp:
	MOVWU clampMin+80(FP), R10; DUP_4S_W(12, 10)
	MOVWU clampMax+84(FP), R10; DUP_4S_W(13, 10)
	FMAX_4S(0, 0, 12); FMIN_4S(0, 0, 13); FMAX_4S(1, 1, 12); FMIN_4S(1, 1, 13)
	FMAX_4S(2, 2, 12); FMIN_4S(2, 2, 13); FMAX_4S(3, 3, 12); FMIN_4S(3, 3, 13)
	FMAX_4S(4, 4, 12); FMIN_4S(4, 4, 13); FMAX_4S(5, 5, 12); FMIN_4S(5, 5, 13)
	FMAX_4S(6, 6, 12); FMIN_4S(6, 6, 13); FMAX_4S(7, 7, 12); FMIN_4S(7, 7, 13)

dw16c_s2_4_store:
	VST1 [V0.S4, V1.S4], (R4); ADD $64, R4, R4
	VST1 [V2.S4, V3.S4], (R4); ADD $64, R4, R4
	VST1 [V4.S4, V5.S4], (R4); ADD $64, R4, R4
	VST1 [V6.S4, V7.S4], (R4); ADD $64, R4, R4
	ADD $512, R0, R0
	ADD $512, R1, R1
	ADD $512, R2, R2
	SUB $4, R7, R7
	CMP $4, R7
	BGE dw16c_s2_loop4

	// ==== 1-pixel tail ====
dw16c_loop1_check:
	CMP $0, R7
	BLE dw16c_ret
	LSL $6, R8, R11 // strideW * 64B

dw16c_loop1:
	MOV_16B(0, 8); MOV_16B(1, 9)

	MOVD R0, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 14); FMLA_4S(1, 11, 15)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 16); FMLA_4S(1, 11, 17)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(0, 10, 18); FMLA_4S(1, 11, 19)

	MOVD R1, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 20); FMLA_4S(1, 11, 21)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 22); FMLA_4S(1, 11, 23)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(0, 10, 24); FMLA_4S(1, 11, 25)

	MOVD R2, R10
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 26); FMLA_4S(1, 11, 27)
	VLD1 (R10), [V10.S4, V11.S4]; ADD $64, R10, R10; FMLA_4S(0, 10, 28); FMLA_4S(1, 11, 29)
	VLD1 (R10), [V10.S4, V11.S4];                    FMLA_4S(0, 10, 30); FMLA_4S(1, 11, 31)

	CBZ R6, dw16c_1_act
	VLD1 (R6), [V10.S4, V11.S4]; ADD $64, R6, R6
	FADD_4S(0, 0, 10); FADD_4S(1, 1, 11)

dw16c_1_act:
	TST $2, R9
	BNE dw16c_1_relu
	TST $4, R9
	BNE dw16c_1_clamp
	B dw16c_1_store

dw16c_1_relu:
	VEOR V12.B16, V12.B16, V12.B16
	FMAX_4S(0, 0, 12); FMAX_4S(1, 1, 12)
	B dw16c_1_store

dw16c_1_clamp:
	MOVWU clampMin+80(FP), R10; DUP_4S_W(12, 10)
	MOVWU clampMax+84(FP), R10; DUP_4S_W(13, 10)
	FMAX_4S(0, 0, 12); FMIN_4S(0, 0, 13)
	FMAX_4S(1, 1, 12); FMIN_4S(1, 1, 13)

dw16c_1_store:
	VST1 [V0.S4, V1.S4], (R4); ADD $64, R4, R4
	ADD R11, R0, R0
	ADD R11, R1, R1
	ADD R11, R2, R2
	SUBS $1, R7, R7
	BNE dw16c_loop1

dw16c_ret:
	RET

// func reorderBlockToNCHW16cFullNEONAsm(src, dst unsafe.Pointer, hw int)
// Transposes [16, hw] -> [hw, 16] in 4-pixel blocks using four in-register 4x4 NEON transposes.
TEXT ·reorderBlockToNCHW16cFullNEONAsm(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD hw+16(FP), R2

	LSR $2, R2, R3
	CBZ R3, reorder_to_16c_done
	LSL $2, R2, R4 // hwBytes

	MOVD R0, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
	ADD R4, R8, R9
	ADD R4, R9, R10
	ADD R4, R10, R11
	ADD R4, R11, R12
	ADD R4, R12, R13
	ADD R4, R13, R14
	ADD R4, R14, R15
	ADD R4, R15, R16
	ADD R4, R16, R19 // skip R18
	ADD R4, R19, R20
	ADD R4, R20, R21
	ADD R4, R21, R22

reorder_to_16c_loop:
	VLD1.P 16(R5), [V0.S4];  VLD1.P 16(R6), [V1.S4]
	VLD1.P 16(R7), [V2.S4];  VLD1.P 16(R8), [V3.S4]
	TRANSPOSE_4x4_32(0, 1, 2, 3, 16, 20, 24, 28, 8, 9, 10, 11)

	VLD1.P 16(R9), [V0.S4];  VLD1.P 16(R10), [V1.S4]
	VLD1.P 16(R11), [V2.S4]; VLD1.P 16(R12), [V3.S4]
	TRANSPOSE_4x4_32(0, 1, 2, 3, 17, 21, 25, 29, 8, 9, 10, 11)

	VLD1.P 16(R13), [V0.S4]; VLD1.P 16(R14), [V1.S4]
	VLD1.P 16(R15), [V2.S4]; VLD1.P 16(R16), [V3.S4]
	TRANSPOSE_4x4_32(0, 1, 2, 3, 18, 22, 26, 30, 8, 9, 10, 11)

	VLD1.P 16(R19), [V0.S4]; VLD1.P 16(R20), [V1.S4]
	VLD1.P 16(R21), [V2.S4]; VLD1.P 16(R22), [V3.S4]
	TRANSPOSE_4x4_32(0, 1, 2, 3, 19, 23, 27, 31, 8, 9, 10, 11)

	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R1)
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R1)
	VST1.P [V28.S4, V29.S4, V30.S4, V31.S4], 64(R1)

	SUBS $1, R3, R3
	BNE reorder_to_16c_loop

reorder_to_16c_done:
	RET

// func reorderBlockFromNCHW16cFullNEONAsm(src, dst unsafe.Pointer, hw int)
// Transposes [hw, 16] -> [16, hw] in 4-pixel blocks using four in-register 4x4 NEON transposes.
TEXT ·reorderBlockFromNCHW16cFullNEONAsm(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD hw+16(FP), R2

	LSR $2, R2, R3
	CBZ R3, reorder_from_16c_done
	LSL $2, R2, R4

	MOVD R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
	ADD R4, R8, R9
	ADD R4, R9, R10
	ADD R4, R10, R11
	ADD R4, R11, R12
	ADD R4, R12, R13
	ADD R4, R13, R14
	ADD R4, R14, R15
	ADD R4, R15, R16
	ADD R4, R16, R19
	ADD R4, R19, R20
	ADD R4, R20, R21
	ADD R4, R21, R22

reorder_from_16c_loop:
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R0), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P 64(R0), [V12.S4, V13.S4, V14.S4, V15.S4]

	TRANSPOSE_4x4_32(0, 4, 8, 12, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1.P [V20.S4], 16(R5);  VST1.P [V21.S4], 16(R6)
	VST1.P [V22.S4], 16(R7);  VST1.P [V23.S4], 16(R8)

	TRANSPOSE_4x4_32(1, 5, 9, 13, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1.P [V20.S4], 16(R9);  VST1.P [V21.S4], 16(R10)
	VST1.P [V22.S4], 16(R11); VST1.P [V23.S4], 16(R12)

	TRANSPOSE_4x4_32(2, 6, 10, 14, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1.P [V20.S4], 16(R13); VST1.P [V21.S4], 16(R14)
	VST1.P [V22.S4], 16(R15); VST1.P [V23.S4], 16(R16)

	TRANSPOSE_4x4_32(3, 7, 11, 15, 20, 21, 22, 23, 16, 17, 18, 19)
	VST1.P [V20.S4], 16(R19); VST1.P [V21.S4], 16(R20)
	VST1.P [V22.S4], 16(R21); VST1.P [V23.S4], 16(R22)

	SUBS $1, R3, R3
	BNE reorder_from_16c_loop

reorder_from_16c_done:
	RET
