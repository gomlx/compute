// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package conv

import (
	"simd"

	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/fastmath"
	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	conv1DDepthwiseK4Float32Fn = conv1DDepthwiseK4Float32SIMD
	conv1DDepthwiseGeneralFloat32Fn = conv1DDepthwiseGeneralFloat32SIMD
	conv1DDepthwiseHalfVecLen = simd.BroadcastUint16s(0).Len()
	conv1DDepthwiseK4BF16Fn = conv1DDepthwiseK4BF16SIMD
	conv1DDepthwiseK4F16Fn = conv1DDepthwiseK4F16SIMD
}

func siluScalarF32(x float32) float32 {
	const minLogF = -88.02969187150841
	if x < minLogF {
		return 0
	}
	return x / (1.0 + fastmath.Exp32(-x))
}

func conv1DDepthwiseK4BF16SIMD(inFlat []bfloat16.BFloat16, kerPack []float32, outRow []bfloat16.BFloat16, inBase, C int, fuseSilu bool) {
	vecLen := simd.BroadcastUint16s(0).Len()
	half := vecLen / 2
	in0 := inFlat[inBase : inBase+C]
	in1 := inFlat[inBase+C : inBase+2*C]
	in2 := inFlat[inBase+2*C : inBase+3*C]
	in3 := inFlat[inBase+3*C : inBase+4*C]
	w0 := kerPack[0:C]
	w1 := kerPack[C : 2*C]
	w2 := kerPack[2*C : 3*C]
	w3 := kerPack[3*C : 4*C]

	c := 0
	if fuseSilu {
		for ; c+vecLen <= C; c += vecLen {
			e0, o0 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in0[c : c+vecLen]))
			accE := e0.Mul(simd.LoadFloat32s(w0[c:]))
			accO := o0.Mul(simd.LoadFloat32s(w0[c+half:]))

			e1, o1 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in1[c : c+vecLen]))
			accE = e1.MulAdd(simd.LoadFloat32s(w1[c:]), accE)
			accO = o1.MulAdd(simd.LoadFloat32s(w1[c+half:]), accO)

			e2, o2 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in2[c : c+vecLen]))
			accE = e2.MulAdd(simd.LoadFloat32s(w2[c:]), accE)
			accO = o2.MulAdd(simd.LoadFloat32s(w2[c+half:]), accO)

			e3, o3 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in3[c : c+vecLen]))
			accE = e3.MulAdd(simd.LoadFloat32s(w3[c:]), accE)
			accO = o3.MulAdd(simd.LoadFloat32s(w3[c+half:]), accO)

			accE = accE.Mul(simdmath.SigmoidFloat32(accE))
			accO = accO.Mul(simdmath.SigmoidFloat32(accO))
			bfloat16.StoreBFloat16s(bfloat16.FromFloat32SIMD(accE, accO), outRow[c:c+vecLen])
		}
		for ; c < C; c++ {
			v := in0[c].Float32()*w0[c] + in1[c].Float32()*w1[c] + in2[c].Float32()*w2[c] + in3[c].Float32()*w3[c]
			outRow[c] = bfloat16.FromFloat32(siluScalarF32(v))
		}
		return
	}

	for ; c+vecLen <= C; c += vecLen {
		e0, o0 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in0[c : c+vecLen]))
		accE := e0.Mul(simd.LoadFloat32s(w0[c:]))
		accO := o0.Mul(simd.LoadFloat32s(w0[c+half:]))

		e1, o1 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in1[c : c+vecLen]))
		accE = e1.MulAdd(simd.LoadFloat32s(w1[c:]), accE)
		accO = o1.MulAdd(simd.LoadFloat32s(w1[c+half:]), accO)

		e2, o2 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in2[c : c+vecLen]))
		accE = e2.MulAdd(simd.LoadFloat32s(w2[c:]), accE)
		accO = o2.MulAdd(simd.LoadFloat32s(w2[c+half:]), accO)

		e3, o3 := bfloat16.ToFloat32SIMD(bfloat16.LoadBFloat16s(in3[c : c+vecLen]))
		accE = e3.MulAdd(simd.LoadFloat32s(w3[c:]), accE)
		accO = o3.MulAdd(simd.LoadFloat32s(w3[c+half:]), accO)

		bfloat16.StoreBFloat16s(bfloat16.FromFloat32SIMD(accE, accO), outRow[c:c+vecLen])
	}
	for ; c < C; c++ {
		v := in0[c].Float32()*w0[c] + in1[c].Float32()*w1[c] + in2[c].Float32()*w2[c] + in3[c].Float32()*w3[c]
		outRow[c] = bfloat16.FromFloat32(v)
	}
}

func conv1DDepthwiseK4F16SIMD(inFlat []float16.Float16, kerPack []float32, outRow []float16.Float16, inBase, C int, fuseSilu bool) {
	vecLen := simd.BroadcastUint16s(0).Len()
	half := vecLen / 2
	in0 := inFlat[inBase : inBase+C]
	in1 := inFlat[inBase+C : inBase+2*C]
	in2 := inFlat[inBase+2*C : inBase+3*C]
	in3 := inFlat[inBase+3*C : inBase+4*C]
	w0 := kerPack[0:C]
	w1 := kerPack[C : 2*C]
	w2 := kerPack[2*C : 3*C]
	w3 := kerPack[3*C : 4*C]

	c := 0
	if fuseSilu {
		for ; c+vecLen <= C; c += vecLen {
			e0, o0 := float16.ToFloat32SIMD(float16.LoadFloat16s(in0[c : c+vecLen]))
			accE := e0.Mul(simd.LoadFloat32s(w0[c:]))
			accO := o0.Mul(simd.LoadFloat32s(w0[c+half:]))

			e1, o1 := float16.ToFloat32SIMD(float16.LoadFloat16s(in1[c : c+vecLen]))
			accE = e1.MulAdd(simd.LoadFloat32s(w1[c:]), accE)
			accO = o1.MulAdd(simd.LoadFloat32s(w1[c+half:]), accO)

			e2, o2 := float16.ToFloat32SIMD(float16.LoadFloat16s(in2[c : c+vecLen]))
			accE = e2.MulAdd(simd.LoadFloat32s(w2[c:]), accE)
			accO = o2.MulAdd(simd.LoadFloat32s(w2[c+half:]), accO)

			e3, o3 := float16.ToFloat32SIMD(float16.LoadFloat16s(in3[c : c+vecLen]))
			accE = e3.MulAdd(simd.LoadFloat32s(w3[c:]), accE)
			accO = o3.MulAdd(simd.LoadFloat32s(w3[c+half:]), accO)

			accE = accE.Mul(simdmath.SigmoidFloat32(accE))
			accO = accO.Mul(simdmath.SigmoidFloat32(accO))
			float16.StoreFloat16s(float16.FromFloat32SIMD(accE, accO), outRow[c:c+vecLen])
		}
		for ; c < C; c++ {
			v := in0[c].Float32()*w0[c] + in1[c].Float32()*w1[c] + in2[c].Float32()*w2[c] + in3[c].Float32()*w3[c]
			outRow[c] = float16.FromFloat32(siluScalarF32(v))
		}
		return
	}

	for ; c+vecLen <= C; c += vecLen {
		e0, o0 := float16.ToFloat32SIMD(float16.LoadFloat16s(in0[c : c+vecLen]))
		accE := e0.Mul(simd.LoadFloat32s(w0[c:]))
		accO := o0.Mul(simd.LoadFloat32s(w0[c+half:]))

		e1, o1 := float16.ToFloat32SIMD(float16.LoadFloat16s(in1[c : c+vecLen]))
		accE = e1.MulAdd(simd.LoadFloat32s(w1[c:]), accE)
		accO = o1.MulAdd(simd.LoadFloat32s(w1[c+half:]), accO)

		e2, o2 := float16.ToFloat32SIMD(float16.LoadFloat16s(in2[c : c+vecLen]))
		accE = e2.MulAdd(simd.LoadFloat32s(w2[c:]), accE)
		accO = o2.MulAdd(simd.LoadFloat32s(w2[c+half:]), accO)

		e3, o3 := float16.ToFloat32SIMD(float16.LoadFloat16s(in3[c : c+vecLen]))
		accE = e3.MulAdd(simd.LoadFloat32s(w3[c:]), accE)
		accO = o3.MulAdd(simd.LoadFloat32s(w3[c+half:]), accO)

		float16.StoreFloat16s(float16.FromFloat32SIMD(accE, accO), outRow[c:c+vecLen])
	}
	for ; c < C; c++ {
		v := in0[c].Float32()*w0[c] + in1[c].Float32()*w1[c] + in2[c].Float32()*w2[c] + in3[c].Float32()*w3[c]
		outRow[c] = float16.FromFloat32(v)
	}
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
