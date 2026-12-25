// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// VDPBF16PS Zsrc2, Zsrc1, Zdst  (Intel: vdpbf16ps zmm_dst, zmm_src1, zmm_src2)
// Encoding: EVEX.512.F3.0F38.W0 52 /r
#define VDPBF16PS(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x06); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x52; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

// VCVTNE2PS2BF16 Zsrc2, Zsrc1, Zdst  (Intel: vcvtne2ps2bf16 zmm_dst, zmm_src1, zmm_src2)
// Converts src2[0..15] -> dst[0..15] (low 16 BF16) and src1[0..15] -> dst[16..31] (high 16 BF16).
// Encoding: EVEX.512.F2.0F38.W0 72 /r
#define VCVTNE2PS2BF16(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x07); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

DATA ·rmsNormF64One(SB)/8, $0x3FF0000000000000
GLOBL ·rmsNormF64One(SB), RODATA|NOPTR, $8

// func rmsNormBFloat16RowsAVX512BF16Asm(
//     inPtr, outPtr, scalePtr unsafe.Pointer,
//     numRows, normSize int,
//     epsilon float64,
// )
//
// Fused BFloat16->BFloat16 RMSNorm over numRows contiguous rows of length normSize
// (requires normSize >= 32 and normSize % 32 == 0).
// Pass 1 computes sum(x^2) via 4x-unrolled VDPBF16PS (128 BF16s/iter).
// Pass 2 converts BF16->F32 in registers, scales by invRMS (* scale[i]), packs 32 F32->BF16 via
// VCVTNE2PS2BF16, and stores directly to outPtr with zero intermediate Float32 row buffer.
TEXT ·rmsNormBFloat16RowsAVX512BF16Asm(SB), NOSPLIT, $0-48
	MOVQ inPtr+0(FP), R8
	MOVQ outPtr+8(FP), R9
	MOVQ scalePtr+16(FP), R10
	MOVQ numRows+24(FP), R11
	MOVQ normSize+32(FP), R12
	VMOVSD epsilon+40(FP), X18

	TESTQ R11, R11
	JLE rms_bf16_done
	TESTQ R12, R12
	JLE rms_bf16_done

	// Precompute float64(normSize) in X19 and 1.0 in X20.
	VXORPD X19, X19, X19
	VCVTSI2SDQ R12, X19, X19
	VMOVSD ·rmsNormF64One(SB), X20
	MOVQ R12, R13
	SHLQ $1, R13 // row byte stride = normSize * 2

	PCALIGN $32
rms_bf16_row_loop:
	// --- Pass 1: sum of squares via VDPBF16PS ---
	MOVQ R8, SI
	MOVQ R12, CX
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

rms_bf16_p1_loop128:
	CMPQ CX, $128
	JL rms_bf16_p1_loop32

	VMOVDQU32 0(SI), Z4
	VMOVDQU32 64(SI), Z5
	VMOVDQU32 128(SI), Z6
	VMOVDQU32 192(SI), Z7
	VDPBF16PS(4, 4, 0)
	VDPBF16PS(5, 5, 1)
	VDPBF16PS(6, 6, 2)
	VDPBF16PS(7, 7, 3)

	ADDQ $256, SI
	SUBQ $128, CX
	JMP rms_bf16_p1_loop128

rms_bf16_p1_loop32:
	CMPQ CX, $32
	JL rms_bf16_p1_reduce

	VMOVDQU32 0(SI), Z4
	VDPBF16PS(4, 4, 0)
	ADDQ $64, SI
	SUBQ $32, CX
	JMP rms_bf16_p1_loop32

rms_bf16_p1_reduce:
	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z2, Z0, Z0
	VEXTRACTF32X8 $1, Z0, Y4
	VADDPS Y4, Y0, Y0
	VEXTRACTF32X4 $1, Y0, X4
	VADDPS X4, X0, X0
	VPERMILPS $0x4E, X0, X4
	VADDPS X4, X0, X0
	VPERMILPS $0xB1, X0, X4
	VADDPS X4, X0, X0

	// invRMS = float32(1.0 / sqrt(float64(sumSq)/float64(normSize) + epsilon))
	VCVTSS2SD X0, X0, X0
	VDIVSD X19, X0, X0
	VADDSD X18, X0, X0
	VSQRTSD X0, X0, X0
	VDIVSD X0, X20, X0
	VCVTSD2SS X0, X0, X0
	VBROADCASTSS X0, Z16

	// --- Pass 2: normalize (+ scale) and store BF16 ---
	MOVQ R8, SI
	MOVQ R9, DI
	MOVQ R12, CX
	TESTQ R10, R10
	JZ rms_bf16_p2_noscale

	MOVQ R10, BX

rms_bf16_p2_scale_loop64:
	CMPQ CX, $64
	JL rms_bf16_p2_scale_loop32

	VPMOVZXWD 0(SI), Z0
	VPMOVZXWD 32(SI), Z1
	VPMOVZXWD 64(SI), Z2
	VPMOVZXWD 96(SI), Z3
	VPSLLD $16, Z0, Z0
	VPSLLD $16, Z1, Z1
	VPSLLD $16, Z2, Z2
	VPSLLD $16, Z3, Z3

	VMULPS Z16, Z0, Z0
	VMULPS Z16, Z1, Z1
	VMULPS Z16, Z2, Z2
	VMULPS Z16, Z3, Z3

	VMULPS 0(BX), Z0, Z0
	VMULPS 64(BX), Z1, Z1
	VMULPS 128(BX), Z2, Z2
	VMULPS 192(BX), Z3, Z3

	VCVTNE2PS2BF16(0, 1, 4)
	VCVTNE2PS2BF16(2, 3, 5)
	VMOVDQU32 Z4, 0(DI)
	VMOVDQU32 Z5, 64(DI)

	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $256, BX
	SUBQ $64, CX
	JMP rms_bf16_p2_scale_loop64

rms_bf16_p2_scale_loop32:
	CMPQ CX, $32
	JL rms_bf16_next_row

	VPMOVZXWD 0(SI), Z0
	VPMOVZXWD 32(SI), Z1
	VPSLLD $16, Z0, Z0
	VPSLLD $16, Z1, Z1
	VMULPS Z16, Z0, Z0
	VMULPS Z16, Z1, Z1
	VMULPS 0(BX), Z0, Z0
	VMULPS 64(BX), Z1, Z1
	VCVTNE2PS2BF16(0, 1, 4)
	VMOVDQU32 Z4, 0(DI)

	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $128, BX
	SUBQ $32, CX
	JMP rms_bf16_p2_scale_loop32

rms_bf16_p2_noscale:
rms_bf16_p2_noscale_loop64:
	CMPQ CX, $64
	JL rms_bf16_p2_noscale_loop32

	VPMOVZXWD 0(SI), Z0
	VPMOVZXWD 32(SI), Z1
	VPMOVZXWD 64(SI), Z2
	VPMOVZXWD 96(SI), Z3
	VPSLLD $16, Z0, Z0
	VPSLLD $16, Z1, Z1
	VPSLLD $16, Z2, Z2
	VPSLLD $16, Z3, Z3

	VMULPS Z16, Z0, Z0
	VMULPS Z16, Z1, Z1
	VMULPS Z16, Z2, Z2
	VMULPS Z16, Z3, Z3

	VCVTNE2PS2BF16(0, 1, 4)
	VCVTNE2PS2BF16(2, 3, 5)
	VMOVDQU32 Z4, 0(DI)
	VMOVDQU32 Z5, 64(DI)

	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $64, CX
	JMP rms_bf16_p2_noscale_loop64

rms_bf16_p2_noscale_loop32:
	CMPQ CX, $32
	JL rms_bf16_next_row

	VPMOVZXWD 0(SI), Z0
	VPMOVZXWD 32(SI), Z1
	VPSLLD $16, Z0, Z0
	VPSLLD $16, Z1, Z1
	VMULPS Z16, Z0, Z0
	VMULPS Z16, Z1, Z1
	VCVTNE2PS2BF16(0, 1, 4)
	VMOVDQU32 Z4, 0(DI)

	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $32, CX
	JMP rms_bf16_p2_noscale_loop32

rms_bf16_next_row:
	ADDQ R13, R8
	ADDQ R13, R9
	DECQ R11
	JNZ rms_bf16_row_loop

rms_bf16_done:
	VZEROUPPER
	RET
