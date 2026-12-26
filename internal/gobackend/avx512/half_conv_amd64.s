// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// func float16ToFloat32AVX512Asm(dst, src unsafe.Pointer, n int)
// Converts n IEEE-754 float16 values from src to float32 in dst using F16C/AVX-512.
TEXT ·float16ToFloat32AVX512Asm(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX

	TESTQ CX, CX
	JLE   f16_to_f32_done

	PCALIGN $32
f16_to_f32_loop64:
	CMPQ CX, $64
	JL   f16_to_f32_loop16

	VCVTPH2PS (SI), Z0
	VCVTPH2PS 32(SI), Z1
	VCVTPH2PS 64(SI), Z2
	VCVTPH2PS 96(SI), Z3
	VMOVUPS   Z0, (DI)
	VMOVUPS   Z1, 64(DI)
	VMOVUPS   Z2, 128(DI)
	VMOVUPS   Z3, 192(DI)

	ADDQ $128, SI
	ADDQ $256, DI
	SUBQ $64, CX
	JMP  f16_to_f32_loop64

f16_to_f32_loop16:
	CMPQ CX, $16
	JL   f16_to_f32_check8

	VCVTPH2PS (SI), Z0
	VMOVUPS   Z0, (DI)
	ADDQ      $32, SI
	ADDQ      $64, DI
	SUBQ      $16, CX
	JMP       f16_to_f32_loop16

f16_to_f32_check8:
	CMPQ CX, $8
	JL   f16_to_f32_check4

	VCVTPH2PS (SI), Y0
	VMOVUPS   Y0, (DI)
	ADDQ      $16, SI
	ADDQ      $32, DI
	SUBQ      $8, CX

f16_to_f32_check4:
	CMPQ CX, $4
	JL   f16_to_f32_scalar

	VCVTPH2PS (SI), X0
	VMOVUPS   X0, (DI)
	ADDQ      $8, SI
	ADDQ      $16, DI
	SUBQ      $4, CX

f16_to_f32_scalar:
	TESTQ CX, CX
	JLE   f16_to_f32_done

f16_to_f32_scalar_loop:
	MOVWLZX   (SI), AX
	VMOVD     AX, X0
	VCVTPH2PS X0, X0
	VMOVSS    X0, (DI)
	ADDQ      $2, SI
	ADDQ      $4, DI
	DECQ      CX
	JNZ       f16_to_f32_scalar_loop

f16_to_f32_done:
	VZEROUPPER
	RET

// func float32ToFloat16AVX512Asm(dst, src unsafe.Pointer, n int)
// Converts n float32 values from src to IEEE-754 float16 (RNE, imm=0) in dst using F16C/AVX-512.
TEXT ·float32ToFloat16AVX512Asm(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX

	TESTQ CX, CX
	JLE   f32_to_f16_done

	PCALIGN $32
f32_to_f16_loop64:
	CMPQ CX, $64
	JL   f32_to_f16_loop16

	VMOVUPS   (SI), Z0
	VMOVUPS   64(SI), Z1
	VMOVUPS   128(SI), Z2
	VMOVUPS   192(SI), Z3
	VCVTPS2PH $0, Z0, Y0
	VCVTPS2PH $0, Z1, Y1
	VCVTPS2PH $0, Z2, Y2
	VCVTPS2PH $0, Z3, Y3
	VMOVDQU   Y0, (DI)
	VMOVDQU   Y1, 32(DI)
	VMOVDQU   Y2, 64(DI)
	VMOVDQU   Y3, 96(DI)

	ADDQ $256, SI
	ADDQ $128, DI
	SUBQ $64, CX
	JMP  f32_to_f16_loop64

f32_to_f16_loop16:
	CMPQ CX, $16
	JL   f32_to_f16_check8

	VMOVUPS   (SI), Z0
	VCVTPS2PH $0, Z0, Y0
	VMOVDQU   Y0, (DI)
	ADDQ      $64, SI
	ADDQ      $32, DI
	SUBQ      $16, CX
	JMP       f32_to_f16_loop16

f32_to_f16_check8:
	CMPQ CX, $8
	JL   f32_to_f16_check4

	VMOVUPS   (SI), Y0
	VCVTPS2PH $0, Y0, X0
	VMOVDQU   X0, (DI)
	ADDQ      $32, SI
	ADDQ      $16, DI
	SUBQ      $8, CX

f32_to_f16_check4:
	CMPQ CX, $4
	JL   f32_to_f16_scalar

	VMOVUPS   (SI), X0
	VCVTPS2PH $0, X0, X0
	VMOVQ     X0, (DI)
	ADDQ      $16, SI
	ADDQ      $8, DI
	SUBQ      $4, CX

f32_to_f16_scalar:
	TESTQ CX, CX
	JLE   f32_to_f16_done

f32_to_f16_scalar_loop:
	VMOVSS    (SI), X0
	VCVTPS2PH $0, X0, X0
	VMOVD     X0, AX
	MOVW      AX, (DI)
	ADDQ      $4, SI
	ADDQ      $2, DI
	DECQ      CX
	JNZ       f32_to_f16_scalar_loop

f32_to_f16_done:
	VZEROUPPER
	RET

// VCVTNE2PS2BF16 Zsrc2, Zsrc1, Zdst  (Intel: vcvtne2ps2bf16 zmm_dst, zmm_src1, zmm_src2)
// Encoding: EVEX.512.F2.0F38.W0 72 /r
#define VCVTNE2PS2BF16(src2, src1, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src2)>>4)&1))<<6) | ((1^(((src2)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $(((15-((src1)&15))<<3) | 0x07); \
	BYTE $(0x40 | ((1^(((src1)>>4)&1))<<3)); \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src2)&7))

// VCVTNEPS2BF16 Zsrc, Ydst  (Intel: vcvtneps2bf16 ymm_dst, zmm_src)
// Encoding: EVEX.512.F3.0F38.W0 72 /r
#define VCVTNEPS2BF16(src, dst) \
	BYTE $0x62; \
	BYTE $(((1^(((dst)>>3)&1))<<7) | ((1^(((src)>>4)&1))<<6) | ((1^(((src)>>3)&1))<<5) | ((1^(((dst)>>4)&1))<<4) | 0x02); \
	BYTE $0x7E; \
	BYTE $0x48; \
	BYTE $0x72; \
	BYTE $(0xC0 | (((dst)&7)<<3) | ((src)&7))

// func float32ToBFloat16AVX512BF16Asm(dst, src unsafe.Pointer, n int)
// Converts floor(n/16)*16 float32 values from src to BFloat16 in dst using AVX512_BF16
// VCVTNE2PS2BF16 (128 elements/iter) and VCVTNEPS2BF16 (16 elements/iter).
TEXT ·float32ToBFloat16AVX512BF16Asm(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX

	CMPQ CX, $16
	JL   f32_to_bf16_done

	PCALIGN $32
f32_to_bf16_loop128:
	CMPQ CX, $128
	JL   f32_to_bf16_loop32

	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VMOVUPS 128(SI), Z2
	VMOVUPS 192(SI), Z3
	VMOVUPS 256(SI), Z4
	VMOVUPS 320(SI), Z5
	VMOVUPS 384(SI), Z6
	VMOVUPS 448(SI), Z7

	VCVTNE2PS2BF16(0, 1, 8)
	VCVTNE2PS2BF16(2, 3, 9)
	VCVTNE2PS2BF16(4, 5, 10)
	VCVTNE2PS2BF16(6, 7, 11)

	VMOVDQU32 Z8, 0(DI)
	VMOVDQU32 Z9, 64(DI)
	VMOVDQU32 Z10, 128(DI)
	VMOVDQU32 Z11, 192(DI)

	ADDQ $512, SI
	ADDQ $256, DI
	SUBQ $128, CX
	JMP  f32_to_bf16_loop128

f32_to_bf16_loop32:
	CMPQ CX, $32
	JL   f32_to_bf16_check16

	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VCVTNE2PS2BF16(0, 1, 8)
	VMOVDQU32 Z8, 0(DI)

	ADDQ $128, SI
	ADDQ $64, DI
	SUBQ $32, CX
	JMP  f32_to_bf16_loop32

f32_to_bf16_check16:
	CMPQ CX, $16
	JL   f32_to_bf16_done

	VMOVUPS 0(SI), Z0
	VCVTNEPS2BF16(0, 8)
	VMOVDQU32 Y8, 0(DI)

f32_to_bf16_done:
	VZEROUPPER
	RET

// func float32ToBFloat16TileAVX512BF16Asm(
//     dst, src unsafe.Pointer,
//     dstStrideBytes, srcStrideBytes uintptr,
//     rows, cols int)
// Converts a [rows, cols] float32 tile (cols > 0, multiple of 16) to BFloat16 in a single
// assembly call with one VZEROUPPER, eliminating per-row call overhead in DirectTileStore.
TEXT ·float32ToBFloat16TileAVX512BF16Asm(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ dstStrideBytes+16(FP), R8
	MOVQ srcStrideBytes+24(FP), R9
	MOVQ rows+32(FP), R10
	MOVQ cols+40(FP), R11

	TESTQ R10, R10
	JLE   f32_to_bf16_tile_done
	CMPQ  R11, $16
	JL    f32_to_bf16_tile_done

	// Specialized fast loop for cols == 64 (the 6x64 microkernel tile width).
	CMPQ R11, $64
	JNE  f32_to_bf16_tile_row

	PCALIGN $32
f32_to_bf16_tile_row64:
	VMOVUPS 0(SI), Z0
	VMOVUPS 64(SI), Z1
	VMOVUPS 128(SI), Z2
	VMOVUPS 192(SI), Z3
	VCVTNE2PS2BF16(0, 1, 8)
	VCVTNE2PS2BF16(2, 3, 9)
	VMOVDQU32 Z8, 0(DI)
	VMOVDQU32 Z9, 64(DI)

	ADDQ R9, SI
	ADDQ R8, DI
	DECQ R10
	JNZ  f32_to_bf16_tile_row64
	VZEROUPPER
	RET

	PCALIGN $32
f32_to_bf16_tile_row:
	MOVQ DI, DX
	MOVQ SI, BX
	MOVQ R11, CX

f32_to_bf16_tile_c32:
	CMPQ CX, $32
	JL   f32_to_bf16_tile_c16

	VMOVUPS 0(BX), Z0
	VMOVUPS 64(BX), Z1
	VCVTNE2PS2BF16(0, 1, 8)
	VMOVDQU32 Z8, 0(DX)

	ADDQ $128, BX
	ADDQ $64, DX
	SUBQ $32, CX
	JMP  f32_to_bf16_tile_c32

f32_to_bf16_tile_c16:
	CMPQ CX, $16
	JL   f32_to_bf16_tile_next

	VMOVUPS 0(BX), Z0
	VCVTNEPS2BF16(0, 8)
	VMOVDQU32 Y8, 0(DX)

f32_to_bf16_tile_next:
	ADDQ R9, SI
	ADDQ R8, DI
	DECQ R10
	JNZ  f32_to_bf16_tile_row

f32_to_bf16_tile_done:
	VZEROUPPER
	RET
