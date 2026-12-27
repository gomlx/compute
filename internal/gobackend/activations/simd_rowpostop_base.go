// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package activations

import (
	"simd"

	"github.com/gomlx/compute/support/simdmath"
)

// RowAddFloat32SIMD applies copy/in-place scalar bias and/or elementwise vector addition: //alt:float32
//   dst[i] = src[i] + (bias if hasBias) + (res[i] if len(res) >= len(dst)) //alt:float32
func RowAddFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 // RowAddFloat64SIMD applies copy/in-place scalar bias and/or elementwise vector addition:
//alt:float64 //   dst[i] = src[i] + (bias if hasBias) + (res[i] if len(res) >= len(dst))
//alt:float64 func RowAddFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	} else if !hasBias {
		if &dst[0] != &src[0] {
			copy(dst, src[:n])
		}
		return
	}

	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	vLen := vBias.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0.Store(dst[i:])
		v1.Store(dst[i+vLen:])
		v2.Store(dst[i+vLen2:])
		v3.Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v.Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.StorePart(dst[i:])
	}
}

func RowPostOpReluFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpReluFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0.Max(vZero).Store(dst[i:])
		v1.Max(vZero).Store(dst[i+vLen:])
		v2.Max(vZero).Store(dst[i+vLen2:])
		v3.Max(vZero).Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v.Max(vZero).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.Max(vZero).StorePart(dst[i:])
	}
}

func RowPostOpRelu2Float32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpRelu2Float64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0 = v0.Max(vZero)
		v1 = v1.Max(vZero)
		v2 = v2.Max(vZero)
		v3 = v3.Max(vZero)
		v0.Mul(v0).Store(dst[i:])
		v1.Mul(v1).Store(dst[i+vLen:])
		v2.Mul(v2).Store(dst[i+vLen2:])
		v3.Mul(v3).Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v = v.Max(vZero)
		v.Mul(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v = v.Max(vZero)
		v.Mul(v).StorePart(dst[i:])
	}
}

func RowPostOpLeakyReluFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpLeakyReluFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vAlpha := simd.BroadcastFloat32s(0.3) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	//alt:float64 vAlpha := simd.BroadcastFloat64s(0.3)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0.IfElse(v0.GreaterEqual(vZero), v0.Mul(vAlpha)).Store(dst[i:])
		v1.IfElse(v1.GreaterEqual(vZero), v1.Mul(vAlpha)).Store(dst[i+vLen:])
		v2.IfElse(v2.GreaterEqual(vZero), v2.Mul(vAlpha)).Store(dst[i+vLen2:])
		v3.IfElse(v3.GreaterEqual(vZero), v3.Mul(vAlpha)).Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v.IfElse(v.GreaterEqual(vZero), v.Mul(vAlpha)).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.IfElse(v.GreaterEqual(vZero), v.Mul(vAlpha)).StorePart(dst[i:])
	}
}

func RowPostOpHardSigmoidFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpHardSigmoidFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vOne := simd.BroadcastFloat32s(1) //alt:float32
	vPointTwo := simd.BroadcastFloat32s(0.2) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	//alt:float64 vOne := simd.BroadcastFloat64s(1)
	//alt:float64 vPointTwo := simd.BroadcastFloat64s(0.2)
	//alt:float64 vHalf := simd.BroadcastFloat64s(0.5)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).Store(dst[i:])
		v1.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).Store(dst[i+vLen:])
		v2.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).Store(dst[i+vLen2:])
		v3.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.MulAdd(vPointTwo, vHalf).Max(vZero).Min(vOne).StorePart(dst[i:])
	}
}

func RowPostOpHardSwishFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpHardSwishFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vOne := simd.BroadcastFloat32s(1) //alt:float32
	vOneSixth := simd.BroadcastFloat32s(1.0 / 6.0) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	//alt:float64 vOne := simd.BroadcastFloat64s(1)
	//alt:float64 vOneSixth := simd.BroadcastFloat64s(1.0 / 6.0)
	//alt:float64 vHalf := simd.BroadcastFloat64s(0.5)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(src[i:]) //alt:float32
		v1 := simd.LoadFloat32s(src[i+vLen:]) //alt:float32
		v2 := simd.LoadFloat32s(src[i+vLen2:]) //alt:float32
		v3 := simd.LoadFloat32s(src[i+vLen3:]) //alt:float32
		//alt:float64 v0 := simd.LoadFloat64s(src[i:])
		//alt:float64 v1 := simd.LoadFloat64s(src[i+vLen:])
		//alt:float64 v2 := simd.LoadFloat64s(src[i+vLen2:])
		//alt:float64 v3 := simd.LoadFloat64s(src[i+vLen3:])
		if hasBias {
			v0 = v0.Add(vBias)
			v1 = v1.Add(vBias)
			v2 = v2.Add(vBias)
			v3 = v3.Add(vBias)
		}
		if hasRes {
			v0 = v0.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			v1 = v1.Add(simd.LoadFloat32s(res[i+vLen:])) //alt:float32
			v2 = v2.Add(simd.LoadFloat32s(res[i+vLen2:])) //alt:float32
			v3 = v3.Add(simd.LoadFloat32s(res[i+vLen3:])) //alt:float32
			//alt:float64 v0 = v0.Add(simd.LoadFloat64s(res[i:]))
			//alt:float64 v1 = v1.Add(simd.LoadFloat64s(res[i+vLen:]))
			//alt:float64 v2 = v2.Add(simd.LoadFloat64s(res[i+vLen2:]))
			//alt:float64 v3 = v3.Add(simd.LoadFloat64s(res[i+vLen3:]))
		}
		v0.Mul(v0.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).Store(dst[i:])
		v1.Mul(v1.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).Store(dst[i+vLen:])
		v2.Mul(v2.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).Store(dst[i+vLen2:])
		v3.Mul(v3.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).Store(dst[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		v.Mul(v.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.Mul(v.MulAdd(vOneSixth, vHalf).Max(vZero).Min(vOne)).StorePart(dst[i:])
	}
}

func RowPostOpSigmoidFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpSigmoidFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vMaxLog := simd.BroadcastFloat32s(89.0) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-104.0) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vInt1 := simd.BroadcastInt32s(1) //alt:float32
	v254 := simd.BroadcastUint32s(254) //alt:float32
	vLen := vOne.Len() //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		x := v.Neg() //alt:float32
		xClamped := vMinLog.IfElse(x.Less(vMinLog), vMaxLog.IfElse(x.Greater(vMaxLog), x)) //alt:float32
		z := xClamped.MulAdd(vLog2E, vHalf) //alt:float32
		intZ := z.ConvertToInt32() //alt:float32
		floatZ := intZ.ConvertToFloat32() //alt:float32
		adjMask := floatZ.Greater(z) //alt:float32
		zFloor := floatZ.Sub(vOne.Masked(adjMask)) //alt:float32
		intFloor := intZ.Sub(vInt1.Masked(adjMask)) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		sumExp := intFloor.ToBits().Add(v254) //alt:float32
		e1 := sumExp.ShiftAllRight(1) //alt:float32
		e2 := sumExp.Sub(e1) //alt:float32
		scale1 := e1.ShiftAllLeft(23).BitsToFloat32() //alt:float32
		scale2 := e2.ShiftAllLeft(23).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		expNeg := poly.Mul(scale1).Mul(scale2) //alt:float32
		vOne.Div(vOne.Add(expNeg)).Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.SigmoidFloat64(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		simdmath.SigmoidFloat32(v).StorePart(dst[i:]) //alt:float32
		//alt:float64 simdmath.SigmoidFloat64(v).StorePart(dst[i:])
	}
}

func RowPostOpSiluFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpSiluFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vMaxLog := simd.BroadcastFloat32s(89.0) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-104.0) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vInt1 := simd.BroadcastInt32s(1) //alt:float32
	v254 := simd.BroadcastUint32s(254) //alt:float32
	vLen := vOne.Len() //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		x := v.Neg() //alt:float32
		xClamped := vMinLog.IfElse(x.Less(vMinLog), vMaxLog.IfElse(x.Greater(vMaxLog), x)) //alt:float32
		z := xClamped.MulAdd(vLog2E, vHalf) //alt:float32
		intZ := z.ConvertToInt32() //alt:float32
		floatZ := intZ.ConvertToFloat32() //alt:float32
		adjMask := floatZ.Greater(z) //alt:float32
		zFloor := floatZ.Sub(vOne.Masked(adjMask)) //alt:float32
		intFloor := intZ.Sub(vInt1.Masked(adjMask)) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		sumExp := intFloor.ToBits().Add(v254) //alt:float32
		e1 := sumExp.ShiftAllRight(1) //alt:float32
		e2 := sumExp.Sub(e1) //alt:float32
		scale1 := e1.ShiftAllLeft(23).BitsToFloat32() //alt:float32
		scale2 := e2.ShiftAllLeft(23).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		expNeg := poly.Mul(scale1).Mul(scale2) //alt:float32
		v.Div(vOne.Add(expNeg)).Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.SigmoidFloat64(v).Mul(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		v.Mul(simdmath.SigmoidFloat32(v)).StorePart(dst[i:]) //alt:float32
		//alt:float64 v.Mul(simdmath.SigmoidFloat64(v)).StorePart(dst[i:])
	}
}

func RowPostOpSeluFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpSeluFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vScale := simd.BroadcastFloat32s(seluScale) //alt:float32
	vScaleAlpha := simd.BroadcastFloat32s(seluScaleAlpha) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-87.336544) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vZero := simd.BroadcastFloat64s(0)
	//alt:float64 vOne := simd.BroadcastFloat64s(1.0)
	//alt:float64 vScale := simd.BroadcastFloat64s(seluScale)
	//alt:float64 vScaleAlpha := simd.BroadcastFloat64s(seluScaleAlpha)
	vLen := vZero.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		pos := v.Mul(vScale)
		// For x <= 0 we clamp to [vMinLog, 0] so magicRound never overflows and exp(v) is exact. //alt:float32
		xClamped := vMinLog.IfElse(v.Less(vMinLog), vZero.IfElse(v.Greater(vZero), v)) //alt:float32
		zRound := xClamped.MulAdd(vLog2E, vMagic) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		neg := vScaleAlpha.Mul(poly.Mul(scale).Sub(vOne)) //alt:float32
		//alt:float64 neg := vScaleAlpha.Mul(simdmath.ExpFloat64(v).Sub(vOne))
		pos.IfElse(v.Greater(vZero), neg).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		pos := v.Mul(vScale)
		neg := vScaleAlpha.Mul(simdmath.ExpFloat32(v).Sub(vOne)) //alt:float32
		//alt:float64 neg := vScaleAlpha.Mul(simdmath.ExpFloat64(v).Sub(vOne))
		pos.IfElse(v.Greater(vZero), neg).StorePart(dst[i:])
	}
}

func RowPostOpTanhFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpTanhFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vNine := simd.BroadcastFloat32s(9.0) //alt:float32
	vNegNine := simd.BroadcastFloat32s(-9.0) //alt:float32
	vTwo := simd.BroadcastFloat32s(2.0) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vNegOne := simd.BroadcastFloat32s(-1.0) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	vLen := vOne.Len() //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		isGeNine := v.GreaterEqual(vNine) //alt:float32
		isLeNegNine := v.LessEqual(vNegNine) //alt:float32
		clamped := vNegNine.IfElse(isLeNegNine, vNine.IfElse(isGeNine, v)) //alt:float32
		twoX := clamped.Mul(vTwo) //alt:float32
		zRound := twoX.MulAdd(vLog2E, vMagic) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := twoX.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		exp2x := poly.Mul(scale) //alt:float32
		out := vOne.Sub(vTwo.Div(exp2x.Add(vOne))) //alt:float32
		out = vOne.IfElse(isGeNine, out) //alt:float32
		out = vNegOne.IfElse(isLeNegNine, out) //alt:float32
		out.Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.TanhFloat64(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		simdmath.TanhFloat32(v).StorePart(dst[i:]) //alt:float32
		//alt:float64 simdmath.TanhFloat64(v).StorePart(dst[i:])
	}
}

func RowPostOpGeluExactFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpGeluExactFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vRsqrt2 := simd.BroadcastFloat32s(0.7071067811865475) //alt:float32
	vSignMask := simd.BroadcastUint32s(0x80000000) //alt:float32
	vP := simd.BroadcastFloat32s(0.3275911) //alt:float32
	vA1 := simd.BroadcastFloat32s(0.254829592) //alt:float32
	vA2 := simd.BroadcastFloat32s(-0.284496736) //alt:float32
	vA3 := simd.BroadcastFloat32s(1.421413741) //alt:float32
	vA4 := simd.BroadcastFloat32s(-1.453152027) //alt:float32
	vA5 := simd.BroadcastFloat32s(1.061405429) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-87.336544) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vHalf := simd.BroadcastFloat64s(0.5)
	//alt:float64 vOne := simd.BroadcastFloat64s(1.0)
	//alt:float64 vRsqrt2 := simd.BroadcastFloat64s(0.7071067811865475)
	vLen := vHalf.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		x := v.Mul(vRsqrt2) //alt:float32
		absX := x.Abs() //alt:float32
		negX2 := absX.Mul(absX).Neg() //alt:float32
		xClamped := vMinLog.IfElse(negX2.Less(vMinLog), negX2) //alt:float32
		zRound := xClamped.MulAdd(vLog2E, vMagic) //alt:float32
		t := vOne.Div(vP.MulAdd(absX, vOne)) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		g2 := g.Mul(g) //alt:float32
		q67 := vP7.MulAdd(g, vP6) //alt:float32
		q45 := vP5.MulAdd(g, vP4) //alt:float32
		q23 := vP3.MulAdd(g, vP2) //alt:float32
		q01 := g.Add(vOne) //alt:float32
		g4 := g2.Mul(g2) //alt:float32
		q47 := q67.MulAdd(g2, q45) //alt:float32
		q03 := q23.MulAdd(g2, q01) //alt:float32
		expNegX2 := q47.MulAdd(g4, q03).Mul(scale) //alt:float32
		t2 := t.Mul(t) //alt:float32
		p45 := vA5.MulAdd(t, vA4) //alt:float32
		p23 := vA3.MulAdd(t, vA2) //alt:float32
		erfPoly := p45.MulAdd(t2, p23).MulAdd(t, vA1).Mul(t) //alt:float32
		out := vOne.Sub(erfPoly.Mul(expNegX2)) //alt:float32
		erfVal := out.ToBits().Xor(x.ToBits().And(vSignMask)).BitsToFloat32() //alt:float32
		//alt:float64 erfVal := simdmath.ErfFloat64(v.Mul(vRsqrt2))
		vHalf.Mul(v).Mul(vOne.Add(erfVal)).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		erfVal := simdmath.ErfFloat32(v.Mul(vRsqrt2)) //alt:float32
		//alt:float64 erfVal := simdmath.ErfFloat64(v.Mul(vRsqrt2))
		vHalf.Mul(v).Mul(vOne.Add(erfVal)).StorePart(dst[i:])
	}
}

func RowPostOpGeluApproxFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpGeluApproxFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vHalf := simd.BroadcastFloat32s(0.5) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vNegOne := simd.BroadcastFloat32s(-1.0) //alt:float32
	vTwo := simd.BroadcastFloat32s(2.0) //alt:float32
	vNine := simd.BroadcastFloat32s(9.0) //alt:float32
	vNegNine := simd.BroadcastFloat32s(-9.0) //alt:float32
	vSqrt2OverPi := simd.BroadcastFloat32s(0.7978845608) //alt:float32
	vCoeff := simd.BroadcastFloat32s(0.044715) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	vLen := vHalf.Len() //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		x3 := v.Mul(v).Mul(v) //alt:float32
		inner := vSqrt2OverPi.Mul(vCoeff.MulAdd(x3, v)) //alt:float32
		isGeNine := inner.GreaterEqual(vNine) //alt:float32
		isLeNegNine := inner.LessEqual(vNegNine) //alt:float32
		clamped := vNegNine.IfElse(isLeNegNine, vNine.IfElse(isGeNine, inner)) //alt:float32
		twoX := clamped.Mul(vTwo) //alt:float32
		zRound := twoX.MulAdd(vLog2E, vMagic) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := twoX.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		exp2x := poly.Mul(scale) //alt:float32
		t := vOne.Sub(vTwo.Div(exp2x.Add(vOne))) //alt:float32
		t = vOne.IfElse(isGeNine, t) //alt:float32
		t = vNegOne.IfElse(isLeNegNine, t) //alt:float32
		vHalf.Mul(v).Mul(vOne.Add(t)).Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.GeluApproxFloat64(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		simdmath.GeluApproxFloat32(v).StorePart(dst[i:]) //alt:float32
		//alt:float64 simdmath.GeluApproxFloat64(v).StorePart(dst[i:])
	}
}

func RowPostOpSoftplusFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32) { //alt:float32
//alt:float64 func RowPostOpSoftplusFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vTwo := simd.BroadcastFloat32s(2.0) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-87.336544) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	vC3 := simd.BroadcastFloat32s(1.0 / 3.0) //alt:float32
	vC5 := simd.BroadcastFloat32s(1.0 / 5.0) //alt:float32
	vC7 := simd.BroadcastFloat32s(1.0 / 7.0) //alt:float32
	vC9 := simd.BroadcastFloat32s(1.0 / 9.0) //alt:float32
	vC11 := simd.BroadcastFloat32s(1.0 / 11.0) //alt:float32
	vLen := vOne.Len() //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		negAbs := v.Abs().Neg() //alt:float32
		underflow := negAbs.Less(vMinLog) //alt:float32
		xClamped := vMinLog.IfElse(underflow, negAbs) //alt:float32
		zRound := xClamped.MulAdd(vLog2E, vMagic) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		u := vZero.IfElse(underflow, poly.Mul(scale)) //alt:float32
		t := u.Div(u.Add(vTwo)) //alt:float32
		t2 := t.Mul(t) //alt:float32
		lp := vC11.MulAdd(t2, vC9) //alt:float32
		lp = lp.MulAdd(t2, vC7) //alt:float32
		lp = lp.MulAdd(t2, vC5) //alt:float32
		lp = lp.MulAdd(t2, vC3) //alt:float32
		lp = lp.MulAdd(t2, vOne) //alt:float32
		log1pU := vTwo.Mul(t).Mul(lp) //alt:float32
		v.IfElse(v.Greater(vZero), vZero).Add(log1pU).Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.SoftplusFloat64(v).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		simdmath.SoftplusFloat32(v).StorePart(dst[i:]) //alt:float32
		//alt:float64 simdmath.SoftplusFloat64(v).StorePart(dst[i:])
	}
}

func RowPostOpSoftplusWithBetaFloat32SIMD(dst, src, res []float32, hasBias bool, bias float32, beta float64) { //alt:float32
//alt:float64 func RowPostOpSoftplusWithBetaFloat64SIMD(dst, src, res []float64, hasBias bool, bias float64, beta float64) {
	n := len(dst)
	if n == 0 {
		return
	}
	_ = src[n-1]
	hasRes := len(res) >= n
	if hasRes {
		_ = res[n-1]
	}
	vBias := simd.BroadcastFloat32s(bias) //alt:float32
	vBeta := simd.BroadcastFloat32s(float32(beta)) //alt:float32
	vInvBeta := simd.BroadcastFloat32s(float32(1.0 / beta)) //alt:float32
	vZero := simd.BroadcastFloat32s(0) //alt:float32
	vOne := simd.BroadcastFloat32s(1.0) //alt:float32
	vTwo := simd.BroadcastFloat32s(2.0) //alt:float32
	vMinLog := simd.BroadcastFloat32s(-87.336544) //alt:float32
	vLog2E := simd.BroadcastFloat32s(1.44269504088896341) //alt:float32
	vMagic := simd.BroadcastFloat32s(12582912.0) //alt:float32
	vLn2Hi := simd.BroadcastFloat32s(0.693359375) //alt:float32
	vLn2Lo := simd.BroadcastFloat32s(-2.12194440e-4) //alt:float32
	vP7 := simd.BroadcastFloat32s(1.9875691500e-4) //alt:float32
	vP6 := simd.BroadcastFloat32s(1.3981999507e-3) //alt:float32
	vP5 := simd.BroadcastFloat32s(8.3334519073e-3) //alt:float32
	vP4 := simd.BroadcastFloat32s(4.1665795894e-2) //alt:float32
	vP3 := simd.BroadcastFloat32s(1.6666665459e-1) //alt:float32
	vP2 := simd.BroadcastFloat32s(5.0000001201e-1) //alt:float32
	vShift23 := simd.BroadcastUint32s(1 << 23) //alt:float32
	vBias127 := simd.BroadcastUint32s(127 << 23) //alt:float32
	vC3 := simd.BroadcastFloat32s(1.0 / 3.0) //alt:float32
	vC5 := simd.BroadcastFloat32s(1.0 / 5.0) //alt:float32
	vC7 := simd.BroadcastFloat32s(1.0 / 7.0) //alt:float32
	vC9 := simd.BroadcastFloat32s(1.0 / 9.0) //alt:float32
	vC11 := simd.BroadcastFloat32s(1.0 / 11.0) //alt:float32
	//alt:float64 vBias := simd.BroadcastFloat64s(bias)
	//alt:float64 vBeta := simd.BroadcastFloat64s(beta)
	//alt:float64 vInvBeta := simd.BroadcastFloat64s(1.0 / beta)
	vLen := vBias.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		v := simd.LoadFloat32s(src[i:]) //alt:float32
		//alt:float64 v := simd.LoadFloat64s(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			v = v.Add(simd.LoadFloat32s(res[i:])) //alt:float32
			//alt:float64 v = v.Add(simd.LoadFloat64s(res[i:]))
		}
		negAbs := v.Mul(vBeta).Abs().Neg() //alt:float32
		underflow := negAbs.Less(vMinLog) //alt:float32
		xClamped := vMinLog.IfElse(underflow, negAbs) //alt:float32
		zRound := xClamped.MulAdd(vLog2E, vMagic) //alt:float32
		zFloor := zRound.Sub(vMagic) //alt:float32
		g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo)) //alt:float32
		scale := zRound.ToBits().Mul(vShift23).Add(vBias127).BitsToFloat32() //alt:float32
		poly := vP7.MulAdd(g, vP6) //alt:float32
		poly = poly.MulAdd(g, vP5) //alt:float32
		poly = poly.MulAdd(g, vP4) //alt:float32
		poly = poly.MulAdd(g, vP3) //alt:float32
		poly = poly.MulAdd(g, vP2) //alt:float32
		poly = poly.Mul(g).Mul(g).Add(g).Add(vOne) //alt:float32
		u := vZero.IfElse(underflow, poly.Mul(scale)) //alt:float32
		t := u.Div(u.Add(vTwo)) //alt:float32
		t2 := t.Mul(t) //alt:float32
		lp := vC11.MulAdd(t2, vC9) //alt:float32
		lp = lp.MulAdd(t2, vC7) //alt:float32
		lp = lp.MulAdd(t2, vC5) //alt:float32
		lp = lp.MulAdd(t2, vC3) //alt:float32
		lp = lp.MulAdd(t2, vOne) //alt:float32
		log1pU := vTwo.Mul(t).Mul(lp) //alt:float32
		v.IfElse(v.Greater(vZero), vZero).Add(log1pU.Mul(vInvBeta)).Store(dst[i:]) //alt:float32
		//alt:float64 simdmath.SoftplusBetaFloat64(v, vBeta, vInvBeta).Store(dst[i:])
	}
	if i < n {
		v, _ := simdmath.LoadFloat32sPart(src[i:]) //alt:float32
		//alt:float64 v, _ := simdmath.LoadFloat64sPart(src[i:])
		if hasBias {
			v = v.Add(vBias)
		}
		if hasRes {
			r, _ := simdmath.LoadFloat32sPart(res[i:]) //alt:float32
			//alt:float64 r, _ := simdmath.LoadFloat64sPart(res[i:])
			v = v.Add(r)
		}
		simdmath.SoftplusBetaFloat32(v, vBeta, vInvBeta).StorePart(dst[i:]) //alt:float32
		//alt:float64 simdmath.SoftplusBetaFloat64(v, vBeta, vInvBeta).StorePart(dst[i:])
	}
}
