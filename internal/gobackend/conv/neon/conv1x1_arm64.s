// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

#include "textflag.h"

// FMLA Vd.4S, Vn.4S, Vm.S[lane]
#define FMLA_4S_LANE(Vd, Vn, Vm, lane) \
	WORD $(0x4F801000 | (((lane)&1)<<21) | (((lane)&2)<<10) | ((Vm)<<16) | ((Vn)<<5) | (Vd))

// func conv1x1DirectFloat32NEONAsm(
//     packedW, rhs, out unsafe.Pointer,
//     mRows, nCols, kLen, rhsStride, outStride, accumulate int)
//
// Computes out[r*outStride + c] (+)= sum_{k=0}^{kLen-1} packedW[k*8 + r] * rhs[k*rhsStride + c]
// for r in [0, mRows) (1 <= mRows <= 8) and c in [0, nCols) where nCols is a multiple of 4,
// reading unpacked NCHW rhs directly with row stride rhsStride (zero PackRHS).
TEXT ·conv1x1DirectFloat32NEONAsm(SB), NOSPLIT, $0-72
	MOVD packedW+0(FP), R0       // R0 = packedW base
	MOVD rhs+8(FP), R1           // R1 = rhs cursor
	MOVD out+16(FP), R2          // R2 = out cursor
	MOVD mRows+24(FP), R3        // R3 = mRows (1..8)
	MOVD nCols+32(FP), R4        // R4 = remaining nCols (multiple of 4)
	MOVD kLen+40(FP), R5         // R5 = kLen
	MOVD rhsStride+48(FP), R6    // R6 = rhsStride (elems)
	MOVD outStride+56(FP), R7    // R7 = outStride (elems)
	MOVD accumulate+64(FP), R8   // R8 = accumulate (0 or 1)

	LSL $2, R6, R6               // R6 = rhsByteStride
	LSL $2, R7, R7               // R7 = outByteStride

	CMP $8, R4
	BLT check_col4_neon

loop_col8_neon:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

	MOVD R0, R11                 // R11 = packedW ptr
	MOVD R1, R12                 // R12 = rhs ptr
	MOVD R5, R13                 // R13 = kLen

loop_k8_neon:
	VLD1.P 32(R11), [V16.S4, V17.S4]
	VLD1 (R12), [V18.S4, V19.S4]
	ADD R6, R12, R12

	FMLA_4S_LANE(0, 18, 16, 0)
	FMLA_4S_LANE(1, 19, 16, 0)
	FMLA_4S_LANE(2, 18, 16, 1)
	FMLA_4S_LANE(3, 19, 16, 1)
	FMLA_4S_LANE(4, 18, 16, 2)
	FMLA_4S_LANE(5, 19, 16, 2)
	FMLA_4S_LANE(6, 18, 16, 3)
	FMLA_4S_LANE(7, 19, 16, 3)

	FMLA_4S_LANE(8, 18, 17, 0)
	FMLA_4S_LANE(9, 19, 17, 0)
	FMLA_4S_LANE(10, 18, 17, 1)
	FMLA_4S_LANE(11, 19, 17, 1)
	FMLA_4S_LANE(12, 18, 17, 2)
	FMLA_4S_LANE(13, 19, 17, 2)
	FMLA_4S_LANE(14, 18, 17, 3)
	FMLA_4S_LANE(15, 19, 17, 3)

	SUBS $1, R13, R13
	BNE loop_k8_neon

	MOVD R2, R14
	CBNZ R8, store_8_accum_neon

	VST1 [V0.S4, V1.S4], (R14)
	CMP $1, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V2.S4, V3.S4], (R14)
	CMP $2, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V4.S4, V5.S4], (R14)
	CMP $3, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V6.S4, V7.S4], (R14)
	CMP $4, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V8.S4, V9.S4], (R14)
	CMP $5, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V10.S4, V11.S4], (R14)
	CMP $6, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V12.S4, V13.S4], (R14)
	CMP $7, R3
	BLE next_col8_neon
	ADD R7, R14, R14
	VST1 [V14.S4, V15.S4], (R14)
	B next_col8_neon

store_8_accum_neon:
	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V0.S4, V0.S4
	VFADD V17.S4, V1.S4, V1.S4
	VST1 [V0.S4, V1.S4], (R14)
	CMP $1, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V2.S4, V2.S4
	VFADD V17.S4, V3.S4, V3.S4
	VST1 [V2.S4, V3.S4], (R14)
	CMP $2, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V4.S4, V4.S4
	VFADD V17.S4, V5.S4, V5.S4
	VST1 [V4.S4, V5.S4], (R14)
	CMP $3, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V6.S4, V6.S4
	VFADD V17.S4, V7.S4, V7.S4
	VST1 [V6.S4, V7.S4], (R14)
	CMP $4, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V8.S4, V8.S4
	VFADD V17.S4, V9.S4, V9.S4
	VST1 [V8.S4, V9.S4], (R14)
	CMP $5, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V10.S4, V10.S4
	VFADD V17.S4, V11.S4, V11.S4
	VST1 [V10.S4, V11.S4], (R14)
	CMP $6, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V12.S4, V12.S4
	VFADD V17.S4, V13.S4, V13.S4
	VST1 [V12.S4, V13.S4], (R14)
	CMP $7, R3
	BLE next_col8_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4, V17.S4]
	VFADD V16.S4, V14.S4, V14.S4
	VFADD V17.S4, V15.S4, V15.S4
	VST1 [V14.S4, V15.S4], (R14)

next_col8_neon:
	ADD $32, R1, R1
	ADD $32, R2, R2
	SUB $8, R4, R4
	CMP $8, R4
	BGE loop_col8_neon

check_col4_neon:
	CMP $4, R4
	BLT done_neon

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V14.B16, V14.B16, V14.B16

	MOVD R0, R11
	MOVD R1, R12
	MOVD R5, R13

loop_k4_neon:
	VLD1.P 32(R11), [V16.S4, V17.S4]
	VLD1 (R12), [V18.S4]
	ADD R6, R12, R12

	FMLA_4S_LANE(0, 18, 16, 0)
	FMLA_4S_LANE(2, 18, 16, 1)
	FMLA_4S_LANE(4, 18, 16, 2)
	FMLA_4S_LANE(6, 18, 16, 3)
	FMLA_4S_LANE(8, 18, 17, 0)
	FMLA_4S_LANE(10, 18, 17, 1)
	FMLA_4S_LANE(12, 18, 17, 2)
	FMLA_4S_LANE(14, 18, 17, 3)

	SUBS $1, R13, R13
	BNE loop_k4_neon

	MOVD R2, R14
	CBNZ R8, store_4_accum_neon

	VST1 [V0.S4], (R14)
	CMP $1, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V2.S4], (R14)
	CMP $2, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V4.S4], (R14)
	CMP $3, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V6.S4], (R14)
	CMP $4, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V8.S4], (R14)
	CMP $5, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V10.S4], (R14)
	CMP $6, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V12.S4], (R14)
	CMP $7, R3
	BLE done_neon
	ADD R7, R14, R14
	VST1 [V14.S4], (R14)
	B done_neon

store_4_accum_neon:
	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V0.S4, V0.S4
	VST1 [V0.S4], (R14)
	CMP $1, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V2.S4, V2.S4
	VST1 [V2.S4], (R14)
	CMP $2, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V4.S4, V4.S4
	VST1 [V4.S4], (R14)
	CMP $3, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V6.S4, V6.S4
	VST1 [V6.S4], (R14)
	CMP $4, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V8.S4, V8.S4
	VST1 [V8.S4], (R14)
	CMP $5, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V10.S4, V10.S4
	VST1 [V10.S4], (R14)
	CMP $6, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V12.S4, V12.S4
	VST1 [V12.S4], (R14)
	CMP $7, R3
	BLE done_neon
	ADD R7, R14, R14

	VLD1 (R14), [V16.S4]
	VFADD V16.S4, V14.S4, V14.S4
	VST1 [V14.S4], (R14)

done_neon:
	RET
