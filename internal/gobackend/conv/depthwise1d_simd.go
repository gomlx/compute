// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package conv

import "simd"

func init() {
	conv1DDepthwiseK4Float32Fn = conv1DDepthwiseK4Float32SIMD
	conv1DDepthwiseGeneralFloat32Fn = conv1DDepthwiseGeneralFloat32SIMD
}

func conv1DDepthwiseK4Float32SIMD(inFlat, kerFlat, outRow []float32, inBase, C int) {
	vLen := simd.BroadcastFloat32s(0).Len()
	in0 := inFlat[inBase : inBase+C]
	in1 := inFlat[inBase+C : inBase+2*C]
	in2 := inFlat[inBase+2*C : inBase+3*C]
	in3 := inFlat[inBase+3*C : inBase+4*C]
	w0 := kerFlat[0:C]
	w1 := kerFlat[C : 2*C]
	w2 := kerFlat[2*C : 3*C]
	w3 := kerFlat[3*C : 4*C]

	c := 0
	vLen2 := 2 * vLen
	for ; c+vLen2 <= C; c += vLen2 {
		a0 := simd.LoadFloat32s(in0[c:]).Mul(simd.LoadFloat32s(w0[c:]))
		a1 := simd.LoadFloat32s(in0[c+vLen:]).Mul(simd.LoadFloat32s(w0[c+vLen:]))
		a0 = simd.LoadFloat32s(in1[c:]).MulAdd(simd.LoadFloat32s(w1[c:]), a0)
		a1 = simd.LoadFloat32s(in1[c+vLen:]).MulAdd(simd.LoadFloat32s(w1[c+vLen:]), a1)
		a0 = simd.LoadFloat32s(in2[c:]).MulAdd(simd.LoadFloat32s(w2[c:]), a0)
		a1 = simd.LoadFloat32s(in2[c+vLen:]).MulAdd(simd.LoadFloat32s(w2[c+vLen:]), a1)
		a0 = simd.LoadFloat32s(in3[c:]).MulAdd(simd.LoadFloat32s(w3[c:]), a0)
		a1 = simd.LoadFloat32s(in3[c+vLen:]).MulAdd(simd.LoadFloat32s(w3[c+vLen:]), a1)
		a0.Store(outRow[c:])
		a1.Store(outRow[c+vLen:])
	}
	for ; c+vLen <= C; c += vLen {
		acc := simd.LoadFloat32s(in0[c:]).Mul(simd.LoadFloat32s(w0[c:]))
		acc = simd.LoadFloat32s(in1[c:]).MulAdd(simd.LoadFloat32s(w1[c:]), acc)
		acc = simd.LoadFloat32s(in2[c:]).MulAdd(simd.LoadFloat32s(w2[c:]), acc)
		acc = simd.LoadFloat32s(in3[c:]).MulAdd(simd.LoadFloat32s(w3[c:]), acc)
		acc.Store(outRow[c:])
	}
	for ; c < C; c++ {
		outRow[c] = in0[c]*w0[c] + in1[c]*w1[c] + in2[c]*w2[c] + in3[c]*w3[c]
	}
}

func conv1DDepthwiseGeneralFloat32SIMD(inFlat, kerFlat, outRow []float32, inBatchBase, inS, tStart, K, C int) {
	kStart := max(0, -tStart)
	kEnd := min(K, inS-tStart)
	if kStart >= kEnd {
		clear(outRow)
		return
	}
	vLen := simd.BroadcastFloat32s(0).Len()
	c := 0
	for ; c+vLen <= C; c += vLen {
		inOff := inBatchBase + (tStart+kStart)*C + c
		wOff := kStart*C + c
		acc := simd.LoadFloat32s(inFlat[inOff:]).Mul(simd.LoadFloat32s(kerFlat[wOff:]))
		for k := kStart + 1; k < kEnd; k++ {
			inOff += C
			wOff += C
			acc = simd.LoadFloat32s(inFlat[inOff:]).MulAdd(simd.LoadFloat32s(kerFlat[wOff:]), acc)
		}
		acc.Store(outRow[c:])
	}
	for ; c < C; c++ {
		inOff := inBatchBase + (tStart+kStart)*C + c
		wOff := kStart*C + c
		acc := inFlat[inOff] * kerFlat[wOff]
		for k := kStart + 1; k < kEnd; k++ {
			inOff += C
			wOff += C
			acc += inFlat[inOff] * kerFlat[wOff]
		}
		outRow[c] = acc
	}
}
