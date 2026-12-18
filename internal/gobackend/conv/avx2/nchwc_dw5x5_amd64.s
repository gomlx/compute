// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

#include "textflag.h"

// nchwcDWKW5RowArgs layout (80 bytes):
//    0(DI): InPtr      (*float32) - input at (inY0+kyStart, xIntStart*strideW-padLeft)
//    8(DI): WPtr       (*float32) - packed weights at kyStart*5*8
//   16(DI): OutPtr     (*float32) - output at (outY, xIntStart)
//   24(DI): BiasPtr    (*float32) - [8]float32 bias or nil
//   32(DI): ResPtr     (*float32) - residual at (outY, xIntStart) or nil
//   40(DI): Count      (int64)    - interior pixels (xIntEnd - xIntStart)
//   48(DI): KyCount    (int64)    - active kernel rows (kyEnd - kyStart, >= 1)
//   56(DI): InRowBytes (int64)    - inW * 32
//   64(DI): Flags      (int64)    - bit1=Relu, bit2=Clamp
//   72(DI): ClampMin   (float32)
//   76(DI): ClampMax   (float32)
//
// Register budget (14 of 16 YMMs, zero stack spills, single-pass output store):
//   Y0..Y3:   4 output pixel accumulators (a0..a3)
//   Y4..Y8:   5 weights for current ky row (w0..w4)
//   Y9..Y10:  ping-pong input vector loads
//   Y11:      vInit (bias or 0)
//   Y12:      vLo (0 for ReLU, clampMin for Clamp)
//   Y13:      vHi (clampMax for Clamp)

#define DW8_KW5_S1_ROW4(PTR) \
	VMOVUPS 0(PTR), Y9; \
	VMOVUPS 32(PTR), Y10; \
	VFMADD231PS Y4, Y9, Y0; \
	VMOVUPS 64(PTR), Y9; \
	VFMADD231PS Y5, Y10, Y0; \
	VFMADD231PS Y4, Y10, Y1; \
	VMOVUPS 96(PTR), Y10; \
	VFMADD231PS Y6, Y9, Y0; \
	VFMADD231PS Y5, Y9, Y1; \
	VFMADD231PS Y4, Y9, Y2; \
	VMOVUPS 128(PTR), Y9; \
	VFMADD231PS Y7, Y10, Y0; \
	VFMADD231PS Y6, Y10, Y1; \
	VFMADD231PS Y5, Y10, Y2; \
	VFMADD231PS Y4, Y10, Y3; \
	VMOVUPS 160(PTR), Y10; \
	VFMADD231PS Y8, Y9, Y0; \
	VFMADD231PS Y7, Y9, Y1; \
	VFMADD231PS Y6, Y9, Y2; \
	VFMADD231PS Y5, Y9, Y3; \
	VMOVUPS 192(PTR), Y9; \
	VFMADD231PS Y8, Y10, Y1; \
	VFMADD231PS Y7, Y10, Y2; \
	VFMADD231PS Y6, Y10, Y3; \
	VMOVUPS 224(PTR), Y10; \
	VFMADD231PS Y8, Y9, Y2; \
	VFMADD231PS Y7, Y9, Y3; \
	VFMADD231PS Y8, Y10, Y3

#define DW8_KW5_S2_ROW4(PTR) \
	VMOVUPS 0(PTR), Y9; \
	VMOVUPS 32(PTR), Y10; \
	VFMADD231PS Y4, Y9, Y0; \
	VMOVUPS 64(PTR), Y9; \
	VFMADD231PS Y5, Y10, Y0; \
	VMOVUPS 96(PTR), Y10; \
	VFMADD231PS Y6, Y9, Y0; \
	VFMADD231PS Y4, Y9, Y1; \
	VMOVUPS 128(PTR), Y9; \
	VFMADD231PS Y7, Y10, Y0; \
	VFMADD231PS Y5, Y10, Y1; \
	VMOVUPS 160(PTR), Y10; \
	VFMADD231PS Y8, Y9, Y0; \
	VFMADD231PS Y6, Y9, Y1; \
	VFMADD231PS Y4, Y9, Y2; \
	VMOVUPS 192(PTR), Y9; \
	VFMADD231PS Y7, Y10, Y1; \
	VFMADD231PS Y5, Y10, Y2; \
	VMOVUPS 224(PTR), Y10; \
	VFMADD231PS Y8, Y9, Y1; \
	VFMADD231PS Y6, Y9, Y2; \
	VFMADD231PS Y4, Y9, Y3; \
	VMOVUPS 256(PTR), Y9; \
	VFMADD231PS Y7, Y10, Y2; \
	VFMADD231PS Y5, Y10, Y3; \
	VMOVUPS 288(PTR), Y10; \
	VFMADD231PS Y8, Y9, Y2; \
	VFMADD231PS Y6, Y9, Y3; \
	VMOVUPS 320(PTR), Y9; \
	VFMADD231PS Y7, Y10, Y3; \
	VFMADD231PS Y8, Y9, Y3

// func convNCHW8cDWKW5RowS1AVX2Asm(args *nchwcDWKW5RowArgs)
TEXT ·convNCHW8cDWKW5RowS1AVX2Asm(SB), NOSPLIT|NOFRAME, $0-8
	MOVQ args+0(FP), DI

	MOVQ 40(DI), CX        // Count
	TESTQ CX, CX
	JLE  dw8_kw5_s1_ret

	MOVQ 48(DI), R12       // KyCount
	TESTQ R12, R12
	JLE  dw8_kw5_s1_ret

	MOVQ 24(DI), AX
	TESTQ AX, AX
	JZ   dw8_kw5_s1_zero_bias
	VMOVUPS 0(AX), Y11
	JMP  dw8_kw5_s1_bias_done
dw8_kw5_s1_zero_bias:
	VXORPS Y11, Y11, Y11
dw8_kw5_s1_bias_done:

	MOVQ 64(DI), R11
	VXORPS Y12, Y12, Y12
	TESTQ $4, R11
	JZ   dw8_kw5_s1_ep_done
	VBROADCASTSS 72(DI), Y12
	VBROADCASTSS 76(DI), Y13
dw8_kw5_s1_ep_done:

	MOVQ 0(DI), R8
	MOVQ 8(DI), R9
	MOVQ 16(DI), R10
	MOVQ 32(DI), R13
	MOVQ 56(DI), R14

dw8_kw5_s1_loop4:
	CMPQ CX, $4
	JL   dw8_kw5_s1_loop1

	VMOVAPS Y11, Y0
	VMOVAPS Y11, Y1
	VMOVAPS Y11, Y2
	VMOVAPS Y11, Y3

	MOVQ R8, SI
	MOVQ R9, DX
	MOVQ R12, AX
dw8_kw5_s1_loop4_ky:
	VMOVUPS 0(DX), Y4
	VMOVUPS 32(DX), Y5
	VMOVUPS 64(DX), Y6
	VMOVUPS 96(DX), Y7
	VMOVUPS 128(DX), Y8
	DW8_KW5_S1_ROW4(SI)
	ADDQ R14, SI
	ADDQ $160, DX
	DECQ AX
	JNZ  dw8_kw5_s1_loop4_ky

	TESTQ R13, R13
	JZ   dw8_kw5_s1_loop4_no_res
	VADDPS 0(R13), Y0, Y0
	VADDPS 32(R13), Y1, Y1
	VADDPS 64(R13), Y2, Y2
	VADDPS 96(R13), Y3, Y3
	ADDQ $128, R13
dw8_kw5_s1_loop4_no_res:
	TESTQ $6, R11
	JZ   dw8_kw5_s1_loop4_store
	VMAXPS Y12, Y0, Y0
	VMAXPS Y12, Y1, Y1
	VMAXPS Y12, Y2, Y2
	VMAXPS Y12, Y3, Y3
	TESTQ $4, R11
	JZ   dw8_kw5_s1_loop4_store
	VMINPS Y13, Y0, Y0
	VMINPS Y13, Y1, Y1
	VMINPS Y13, Y2, Y2
	VMINPS Y13, Y3, Y3
dw8_kw5_s1_loop4_store:
	VMOVUPS Y0, 0(R10)
	VMOVUPS Y1, 32(R10)
	VMOVUPS Y2, 64(R10)
	VMOVUPS Y3, 96(R10)

	ADDQ $128, R8
	ADDQ $128, R10
	SUBQ $4, CX
	JMP  dw8_kw5_s1_loop4

dw8_kw5_s1_loop1:
	TESTQ CX, CX
	JLE  dw8_kw5_s1_done

	VMOVAPS Y11, Y0
	MOVQ R8, SI
	MOVQ R9, DX
	MOVQ R12, AX
dw8_kw5_s1_loop1_ky:
	VMOVUPS 0(DX), Y4
	VMOVUPS 32(DX), Y5
	VMOVUPS 64(DX), Y6
	VMOVUPS 96(DX), Y7
	VMOVUPS 128(DX), Y8
	VMOVUPS 0(SI), Y9
	VMOVUPS 32(SI), Y10
	VFMADD231PS Y4, Y9, Y0
	VMOVUPS 64(SI), Y9
	VFMADD231PS Y5, Y10, Y0
	VMOVUPS 96(SI), Y10
	VFMADD231PS Y6, Y9, Y0
	VMOVUPS 128(SI), Y9
	VFMADD231PS Y7, Y10, Y0
	VFMADD231PS Y8, Y9, Y0
	ADDQ R14, SI
	ADDQ $160, DX
	DECQ AX
	JNZ  dw8_kw5_s1_loop1_ky

	TESTQ R13, R13
	JZ   dw8_kw5_s1_loop1_no_res
	VADDPS 0(R13), Y0, Y0
	ADDQ $32, R13
dw8_kw5_s1_loop1_no_res:
	TESTQ $6, R11
	JZ   dw8_kw5_s1_loop1_store
	VMAXPS Y12, Y0, Y0
	TESTQ $4, R11
	JZ   dw8_kw5_s1_loop1_store
	VMINPS Y13, Y0, Y0
dw8_kw5_s1_loop1_store:
	VMOVUPS Y0, 0(R10)
	ADDQ $32, R8
	ADDQ $32, R10
	DECQ CX
	JMP  dw8_kw5_s1_loop1

dw8_kw5_s1_done:
	VZEROUPPER
dw8_kw5_s1_ret:
	RET

// func convNCHW8cDWKW5RowS2AVX2Asm(args *nchwcDWKW5RowArgs)
TEXT ·convNCHW8cDWKW5RowS2AVX2Asm(SB), NOSPLIT|NOFRAME, $0-8
	MOVQ args+0(FP), DI

	MOVQ 40(DI), CX
	TESTQ CX, CX
	JLE  dw8_kw5_s2_ret

	MOVQ 48(DI), R12
	TESTQ R12, R12
	JLE  dw8_kw5_s2_ret

	MOVQ 24(DI), AX
	TESTQ AX, AX
	JZ   dw8_kw5_s2_zero_bias
	VMOVUPS 0(AX), Y11
	JMP  dw8_kw5_s2_bias_done
dw8_kw5_s2_zero_bias:
	VXORPS Y11, Y11, Y11
dw8_kw5_s2_bias_done:

	MOVQ 64(DI), R11
	VXORPS Y12, Y12, Y12
	TESTQ $4, R11
	JZ   dw8_kw5_s2_ep_done
	VBROADCASTSS 72(DI), Y12
	VBROADCASTSS 76(DI), Y13
dw8_kw5_s2_ep_done:

	MOVQ 0(DI), R8
	MOVQ 8(DI), R9
	MOVQ 16(DI), R10
	MOVQ 32(DI), R13
	MOVQ 56(DI), R14

dw8_kw5_s2_loop4:
	CMPQ CX, $4
	JL   dw8_kw5_s2_loop1

	VMOVAPS Y11, Y0
	VMOVAPS Y11, Y1
	VMOVAPS Y11, Y2
	VMOVAPS Y11, Y3

	MOVQ R8, SI
	MOVQ R9, DX
	MOVQ R12, AX
dw8_kw5_s2_loop4_ky:
	VMOVUPS 0(DX), Y4
	VMOVUPS 32(DX), Y5
	VMOVUPS 64(DX), Y6
	VMOVUPS 96(DX), Y7
	VMOVUPS 128(DX), Y8
	DW8_KW5_S2_ROW4(SI)
	ADDQ R14, SI
	ADDQ $160, DX
	DECQ AX
	JNZ  dw8_kw5_s2_loop4_ky

	TESTQ R13, R13
	JZ   dw8_kw5_s2_loop4_no_res
	VADDPS 0(R13), Y0, Y0
	VADDPS 32(R13), Y1, Y1
	VADDPS 64(R13), Y2, Y2
	VADDPS 96(R13), Y3, Y3
	ADDQ $128, R13
dw8_kw5_s2_loop4_no_res:
	TESTQ $6, R11
	JZ   dw8_kw5_s2_loop4_store
	VMAXPS Y12, Y0, Y0
	VMAXPS Y12, Y1, Y1
	VMAXPS Y12, Y2, Y2
	VMAXPS Y12, Y3, Y3
	TESTQ $4, R11
	JZ   dw8_kw5_s2_loop4_store
	VMINPS Y13, Y0, Y0
	VMINPS Y13, Y1, Y1
	VMINPS Y13, Y2, Y2
	VMINPS Y13, Y3, Y3
dw8_kw5_s2_loop4_store:
	VMOVUPS Y0, 0(R10)
	VMOVUPS Y1, 32(R10)
	VMOVUPS Y2, 64(R10)
	VMOVUPS Y3, 96(R10)

	ADDQ $256, R8          // 4 pixels * strideW=2 * 32B = 256B
	ADDQ $128, R10
	SUBQ $4, CX
	JMP  dw8_kw5_s2_loop4

dw8_kw5_s2_loop1:
	TESTQ CX, CX
	JLE  dw8_kw5_s2_done

	VMOVAPS Y11, Y0
	MOVQ R8, SI
	MOVQ R9, DX
	MOVQ R12, AX
dw8_kw5_s2_loop1_ky:
	VMOVUPS 0(DX), Y4
	VMOVUPS 32(DX), Y5
	VMOVUPS 64(DX), Y6
	VMOVUPS 96(DX), Y7
	VMOVUPS 128(DX), Y8
	VMOVUPS 0(SI), Y9
	VMOVUPS 32(SI), Y10
	VFMADD231PS Y4, Y9, Y0
	VMOVUPS 64(SI), Y9
	VFMADD231PS Y5, Y10, Y0
	VMOVUPS 96(SI), Y10
	VFMADD231PS Y6, Y9, Y0
	VMOVUPS 128(SI), Y9
	VFMADD231PS Y7, Y10, Y0
	VFMADD231PS Y8, Y9, Y0
	ADDQ R14, SI
	ADDQ $160, DX
	DECQ AX
	JNZ  dw8_kw5_s2_loop1_ky

	TESTQ R13, R13
	JZ   dw8_kw5_s2_loop1_no_res
	VADDPS 0(R13), Y0, Y0
	ADDQ $32, R13
dw8_kw5_s2_loop1_no_res:
	TESTQ $6, R11
	JZ   dw8_kw5_s2_loop1_store
	VMAXPS Y12, Y0, Y0
	TESTQ $4, R11
	JZ   dw8_kw5_s2_loop1_store
	VMINPS Y13, Y0, Y0
dw8_kw5_s2_loop1_store:
	VMOVUPS Y0, 0(R10)
	ADDQ $64, R8           // strideW=2 * 32B
	ADDQ $32, R10
	DECQ CX
	JMP  dw8_kw5_s2_loop1

dw8_kw5_s2_done:
	VZEROUPPER
dw8_kw5_s2_ret:
	RET
