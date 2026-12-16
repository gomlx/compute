// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package simdmath_test

import (
	"math"
	"simd"
	"testing"

	"github.com/gomlx/compute/support/simdmath"
)

func TestFloat32Math(t *testing.T) {
	vLen := simd.BroadcastFloat32s(0).Len()
	in := make([]float32, vLen)
	for i := range in {
		in[i] = float32(i)*0.5 - 2.0
	}
	v := simd.LoadFloat32s(in)

	// Exp
	vExp := simdmath.ExpFloat32(v)
	outExp := make([]float32, vLen)
	vExp.Store(outExp)
	for i, x := range in {
		expected := float32(math.Exp(float64(x)))
		delta := float32(math.Abs(float64(outExp[i] - expected)))
		relDelta := delta / float32(math.Abs(float64(expected)))
		if relDelta > 1e-4 && delta > 1e-4 {
			t.Errorf("ExpFloat32(%v) = %v, expected %v (relDelta: %v)", x, outExp[i], expected, relDelta)
		}
	}

	// Tanh
	vTanh := simdmath.TanhFloat32(v)
	outTanh := make([]float32, vLen)
	vTanh.Store(outTanh)
	for i, x := range in {
		expected := float32(math.Tanh(float64(x)))
		delta := float32(math.Abs(float64(outTanh[i] - expected)))
		if delta > 1e-3 {
			t.Errorf("TanhFloat32(%v) = %v, expected %v (delta: %v)", x, outTanh[i], expected, delta)
		}
	}

	// Erf
	vErf := simdmath.ErfFloat32(v)
	outErf := make([]float32, vLen)
	vErf.Store(outErf)
	for i, x := range in {
		expected := float32(math.Erf(float64(x)))
		delta := float32(math.Abs(float64(outErf[i] - expected)))
		if delta > 1e-4 {
			t.Errorf("ErfFloat32(%v) = %v, expected %v (delta: %v)", x, outErf[i], expected, delta)
		}
	}

	// Sqrt & Inv
	posIn := make([]float32, vLen)
	for i := range posIn {
		posIn[i] = float32(i) + 1.0
	}
	vPos := simd.LoadFloat32s(posIn)
	vSqrt := simdmath.SqrtFloat32(vPos)
	outSqrt := make([]float32, vLen)
	vSqrt.Store(outSqrt)
	for i, x := range posIn {
		expected := float32(math.Sqrt(float64(x)))
		if math.Abs(float64(outSqrt[i]-expected)) > 1e-5 {
			t.Errorf("SqrtFloat32(%v) = %v, expected %v", x, outSqrt[i], expected)
		}
	}

	vInv := simdmath.InvFloat32(vPos)
	outInv := make([]float32, vLen)
	vInv.Store(outInv)
	for i, x := range posIn {
		expected := 1.0 / x
		if math.Abs(float64(outInv[i]-expected)) > 1e-5 {
			t.Errorf("InvFloat32(%v) = %v, expected %v", x, outInv[i], expected)
		}
	}

	// Edge cases for ExpFloat32 and TanhFloat32: near-overflow (88.03..88.72), subnormals, ±Inf, NaN.
	inf32 := float32(math.Inf(1))
	nan32 := float32(math.NaN())
	edgeIn32 := []float32{-inf32, -104.0, -95.0, 88.3, 88.72, 89.0, inf32, nan32}
	for _, x := range edgeIn32 {
		vX := simd.BroadcastFloat32s(x)
		out := make([]float32, vLen)
		simdmath.ExpFloat32(vX).Store(out)
		got := out[0]
		want := float32(math.Exp(float64(x)))
		if math.IsNaN(float64(want)) {
			if !math.IsNaN(float64(got)) {
				t.Errorf("ExpFloat32(%v) = %v, expected NaN", x, got)
			}
			continue
		}
		if math.IsInf(float64(want), 0) {
			if got != want {
				t.Errorf("ExpFloat32(%v) = %v, expected %v", x, got, want)
			}
			continue
		}
		delta := math.Abs(float64(got - want))
		relDelta := 0.0
		if want != 0 {
			relDelta = delta / math.Abs(float64(want))
		}
		if relDelta > 1e-4 && delta > 1e-42 {
			t.Errorf("ExpFloat32(%v) = %v, expected %v (relDelta: %v)", x, got, want, relDelta)
		}
	}
	outTanhNaN32 := make([]float32, vLen)
	simdmath.TanhFloat32(simd.BroadcastFloat32s(nan32)).Store(outTanhNaN32)
	if !math.IsNaN(float64(outTanhNaN32[0])) {
		t.Errorf("TanhFloat32(NaN) = %v, expected NaN", outTanhNaN32[0])
	}

	// Softplus (default beta=1 and custom beta=2.5) + edge cases.
	softplusCases32 := []float32{-inf32, -100, -10, -2, -0.5, 0, 0.5, 2, 10, 100, inf32, nan32}
	for _, x := range softplusCases32 {
		out := make([]float32, vLen)
		simdmath.SoftplusFloat32(simd.BroadcastFloat32s(x)).Store(out)
		got := out[0]
		var want float64
		switch {
		case math.IsNaN(float64(x)):
			if !math.IsNaN(float64(got)) {
				t.Errorf("SoftplusFloat32(NaN) = %v, expected NaN", got)
			}
			continue
		case x > 0:
			want = float64(x) + math.Log1p(math.Exp(-float64(x)))
		default:
			want = math.Log1p(math.Exp(float64(x)))
		}
		if math.IsInf(want, 1) {
			if !math.IsInf(float64(got), 1) {
				t.Errorf("SoftplusFloat32(+Inf) = %v, expected +Inf", got)
			}
			continue
		}
		if math.Abs(float64(got)-want) > 1e-5*(1+math.Abs(want)) {
			t.Errorf("SoftplusFloat32(%v) = %v, expected %v", x, got, want)
		}

		// Beta = 2.5
		const beta = float32(2.5)
		simdmath.SoftplusBetaFloat32(simd.BroadcastFloat32s(x), simd.BroadcastFloat32s(beta), simd.BroadcastFloat32s(1/beta)).Store(out)
		gotB := out[0]
		z := float64(beta) * float64(x)
		var wantB float64
		if z > 0 {
			wantB = (z + math.Log1p(math.Exp(-z))) / float64(beta)
		} else {
			wantB = math.Log1p(math.Exp(z)) / float64(beta)
		}
		if math.Abs(float64(gotB)-wantB) > 1e-5*(1+math.Abs(wantB)) {
			t.Errorf("SoftplusBetaFloat32(%v, 2.5) = %v, expected %v", x, gotB, wantB)
		}
	}
}

func TestFloat64Math(t *testing.T) {
	vLen := simd.BroadcastFloat64s(0).Len()
	in := make([]float64, vLen)
	for i := range in {
		in[i] = float64(i)*0.5 - 2.0
	}
	v := simd.LoadFloat64s(in)

	// Exp
	vExp := simdmath.ExpFloat64(v)
	outExp := make([]float64, vLen)
	vExp.Store(outExp)
	for i, x := range in {
		expected := math.Exp(x)
		delta := math.Abs(outExp[i] - expected)
		relDelta := delta / math.Abs(expected)
		if relDelta > 1e-5 && delta > 1e-5 {
			t.Errorf("ExpFloat64(%v) = %v, expected %v (relDelta: %v)", x, outExp[i], expected, relDelta)
		}
	}

	// Tanh
	vTanh := simdmath.TanhFloat64(v)
	outTanh := make([]float64, vLen)
	vTanh.Store(outTanh)
	for i, x := range in {
		expected := math.Tanh(x)
		delta := math.Abs(outTanh[i] - expected)
		if delta > 1e-4 {
			t.Errorf("TanhFloat64(%v) = %v, expected %v (delta: %v)", x, outTanh[i], expected, delta)
		}
	}

	// Erf
	vErf := simdmath.ErfFloat64(v)
	outErf := make([]float64, vLen)
	vErf.Store(outErf)
	for i, x := range in {
		expected := math.Erf(x)
		delta := math.Abs(outErf[i] - expected)
		if delta > 1e-4 {
			t.Errorf("ErfFloat64(%v) = %v, expected %v (delta: %v)", x, outErf[i], expected, delta)
		}
	}

	// Edge cases for ExpFloat64 and TanhFloat64: near-overflow (709.4..709.78), subnormals, ±Inf, NaN.
	edgeIn64 := []float64{math.Inf(-1), -746.0, -720.0, 709.4, 709.78, 710.0, math.Inf(1), math.NaN()}
	for _, x := range edgeIn64 {
		vX := simd.BroadcastFloat64s(x)
		out := make([]float64, vLen)
		simdmath.ExpFloat64(vX).Store(out)
		got := out[0]
		want := math.Exp(x)
		if x > 709.4 && x < 709.7827 {
			// Go's amd64 math.Exp assembly overflows early above 1023.5*ln(2) ≈ 709.436;
			// compute the reference without overflowing math.Exp.
			want = math.Exp(x-math.Ln2) * 2
		}
		if math.IsNaN(want) {
			if !math.IsNaN(got) {
				t.Errorf("ExpFloat64(%v) = %v, expected NaN", x, got)
			}
			continue
		}
		if math.IsInf(want, 0) {
			if got != want {
				t.Errorf("ExpFloat64(%v) = %v, expected %v", x, got, want)
			}
			continue
		}
		delta := math.Abs(got - want)
		relDelta := 0.0
		if want != 0 {
			relDelta = delta / math.Abs(want)
		}
		if relDelta > 1e-5 && delta > 1e-315 {
			t.Errorf("ExpFloat64(%v) = %v, expected %v (relDelta: %v)", x, got, want, relDelta)
		}
	}
	outTanhNaN64 := make([]float64, vLen)
	simdmath.TanhFloat64(simd.BroadcastFloat64s(math.NaN())).Store(outTanhNaN64)
	if !math.IsNaN(outTanhNaN64[0]) {
		t.Errorf("TanhFloat64(NaN) = %v, expected NaN", outTanhNaN64[0])
	}

	// Softplus (default beta=1 and custom beta=2.5) + edge cases.
	softplusCases64 := []float64{math.Inf(-1), -100, -10, -2, -0.5, 0, 0.5, 2, 10, 100, math.Inf(1), math.NaN()}
	for _, x := range softplusCases64 {
		out := make([]float64, vLen)
		simdmath.SoftplusFloat64(simd.BroadcastFloat64s(x)).Store(out)
		got := out[0]
		var want float64
		switch {
		case math.IsNaN(x):
			if !math.IsNaN(got) {
				t.Errorf("SoftplusFloat64(NaN) = %v, expected NaN", got)
			}
			continue
		case x > 0:
			want = x + math.Log1p(math.Exp(-x))
		default:
			want = math.Log1p(math.Exp(x))
		}
		if math.IsInf(want, 1) {
			if !math.IsInf(got, 1) {
				t.Errorf("SoftplusFloat64(+Inf) = %v, expected +Inf", got)
			}
			continue
		}
		if math.Abs(got-want) > 1e-10*(1+math.Abs(want)) {
			t.Errorf("SoftplusFloat64(%v) = %v, expected %v", x, got, want)
		}

		const beta = 2.5
		simdmath.SoftplusBetaFloat64(simd.BroadcastFloat64s(x), simd.BroadcastFloat64s(beta), simd.BroadcastFloat64s(1/beta)).Store(out)
		gotB := out[0]
		z := beta * x
		var wantB float64
		if z > 0 {
			wantB = (z + math.Log1p(math.Exp(-z))) / beta
		} else {
			wantB = math.Log1p(math.Exp(z)) / beta
		}
		if math.Abs(gotB-wantB) > 1e-10*(1+math.Abs(wantB)) {
			t.Errorf("SoftplusBetaFloat64(%v, 2.5) = %v, expected %v", x, gotB, wantB)
		}
	}
}

