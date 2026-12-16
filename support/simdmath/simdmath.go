// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package simdmath

import (
	"simd"
)

// -----------------------------------------------------------------------------
// Float32 SIMD Math Operations
// -----------------------------------------------------------------------------

// ExpFloat32 computes the element-wise exponential e^x using a degree-7 Cephes
// polynomial with range reduction.
func ExpFloat32(x simd.Float32s) simd.Float32s {
	const (
		maxLogF = 89.0
		minLogF = -104.0
		log2E   = 1.44269504088896341
		ln2Hi   = 0.693359375
		ln2Lo   = -2.12194440e-4

		p7 = 1.9875691500e-4
		p6 = 1.3981999507e-3
		p5 = 8.3334519073e-3
		p4 = 4.1665795894e-2
		p3 = 1.6666665459e-1
		p2 = 5.0000001201e-1
	)
	vMaxLog := simd.BroadcastFloat32s(maxLogF)
	vMinLog := simd.BroadcastFloat32s(minLogF)
	vLog2E := simd.BroadcastFloat32s(log2E)
	vHalf := simd.BroadcastFloat32s(0.5)
	vLn2Hi := simd.BroadcastFloat32s(ln2Hi)
	vLn2Lo := simd.BroadcastFloat32s(ln2Lo)

	vP7 := simd.BroadcastFloat32s(p7)
	vP6 := simd.BroadcastFloat32s(p6)
	vP5 := simd.BroadcastFloat32s(p5)
	vP4 := simd.BroadcastFloat32s(p4)
	vP3 := simd.BroadcastFloat32s(p3)
	vP2 := simd.BroadcastFloat32s(p2)
	vOne := simd.BroadcastFloat32s(1.0)
	v254 := simd.BroadcastUint32s(254)

	// Clamp to [minLogF, maxLogF] while preserving NaN (comparisons with NaN are false).
	xClamped := vMinLog.IfElse(x.Less(vMinLog), vMaxLog.IfElse(x.Greater(vMaxLog), x))
	z := xClamped.MulAdd(vLog2E, vHalf)
	intZ := z.ConvertToInt32()
	floatZ := intZ.ConvertToFloat32()
	adjMask := floatZ.Greater(z)
	zFloor := floatZ.Sub(vOne.Masked(adjMask))
	intFloor := intZ.Sub(simd.BroadcastInt32s(1).Masked(adjMask))

	g := xClamped.Sub(zFloor.Mul(vLn2Hi)).Sub(zFloor.Mul(vLn2Lo))

	// Split 2^n into 2^n1 * 2^n2 (biased exponents e1 + e2 = n + 254) so that
	// n = 128 (for x in [88.38, 88.72]) and n in [-150, -127] (subnormals) keep both
	// scale factors as normal float32 numbers.
	sumExp := intFloor.ToBits().Add(v254)
	e1 := sumExp.ShiftAllRight(1)
	e2 := sumExp.Sub(e1)
	scale1 := e1.ShiftAllLeft(23).BitsToFloat32()
	scale2 := e2.ShiftAllLeft(23).BitsToFloat32()

	poly := vP7.MulAdd(g, vP6)
	poly = poly.MulAdd(g, vP5)
	poly = poly.MulAdd(g, vP4)
	poly = poly.MulAdd(g, vP3)
	poly = poly.MulAdd(g, vP2)
	poly = poly.Mul(g).Mul(g).Add(g).Add(vOne)

	return poly.Mul(scale1).Mul(scale2)
}

// InvFloat32 computes element-wise reciprocal 1 / x.
func InvFloat32(x simd.Float32s) simd.Float32s {
	vOne := simd.BroadcastFloat32s(1.0)
	return vOne.Div(x)
}

// SqrtFloat32 computes element-wise square root sqrt(x).
func SqrtFloat32(x simd.Float32s) simd.Float32s {
	return x.Sqrt()
}

// RsqrtFloat32 computes element-wise reciprocal square root 1 / sqrt(x).
func RsqrtFloat32(x simd.Float32s) simd.Float32s {
	vOne := simd.BroadcastFloat32s(1.0)
	return vOne.Div(x.Sqrt())
}

// SigmoidFloat32 computes element-wise 1 / (1 + e^-x).
func SigmoidFloat32(x simd.Float32s) simd.Float32s {
	vOne := simd.BroadcastFloat32s(1.0)
	expNeg := ExpFloat32(x.Neg())
	return vOne.Div(vOne.Add(expNeg))
}

// TanhFloat32 computes element-wise hyperbolic tangent tanh(x).
func TanhFloat32(x simd.Float32s) simd.Float32s {
	vNine := simd.BroadcastFloat32s(9.0)
	vNegNine := simd.BroadcastFloat32s(-9.0)
	vTwo := simd.BroadcastFloat32s(2.0)
	vOne := simd.BroadcastFloat32s(1.0)
	vNegOne := simd.BroadcastFloat32s(-1.0)

	isGeNine := x.GreaterEqual(vNine)
	isLeNegNine := x.LessEqual(vNegNine)

	clamped := vNegNine.IfElse(isLeNegNine, vNine.IfElse(isGeNine, x))
	exp2x := ExpFloat32(clamped.Mul(vTwo))
	res := vOne.Sub(vTwo.Div(exp2x.Add(vOne)))

	res = vOne.IfElse(isGeNine, res)
	res = vNegOne.IfElse(isLeNegNine, res)
	return res
}

// ErfFloat32 computes element-wise error function erf(x) using Abramowitz and
// Stegun approximation formula 7.1.26 (maximum error < 1.5e-7).
func ErfFloat32(x simd.Float32s) simd.Float32s {
	vSignMask := simd.BroadcastUint32s(0x80000000)
	vOne := simd.BroadcastFloat32s(1.0)
	vP := simd.BroadcastFloat32s(0.3275911)
	vA1 := simd.BroadcastFloat32s(0.254829592)
	vA2 := simd.BroadcastFloat32s(-0.284496736)
	vA3 := simd.BroadcastFloat32s(1.421413741)
	vA4 := simd.BroadcastFloat32s(-1.453152027)
	vA5 := simd.BroadcastFloat32s(1.061405429)

	absX := x.Abs()
	t := vOne.Div(vOne.Add(vP.Mul(absX)))

	poly := vA5.MulAdd(t, vA4)
	poly = poly.MulAdd(t, vA3)
	poly = poly.MulAdd(t, vA2)
	poly = poly.MulAdd(t, vA1)
	poly = poly.Mul(t)

	expNegX2 := ExpFloat32(absX.Mul(absX).Neg())
	res := vOne.Sub(poly.Mul(expNegX2))

	return res.ToBits().Xor(x.ToBits().And(vSignMask)).BitsToFloat32()
}

// GeluApproxFloat32 computes element-wise approximate GELU:
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
func GeluApproxFloat32(x simd.Float32s) simd.Float32s {
	vHalf := simd.BroadcastFloat32s(0.5)
	vOne := simd.BroadcastFloat32s(1.0)
	vSqrt2OverPi := simd.BroadcastFloat32s(0.7978845608)
	vCoeff := simd.BroadcastFloat32s(0.044715)

	x3 := x.Mul(x).Mul(x)
	inner := vSqrt2OverPi.Mul(x.Add(vCoeff.Mul(x3)))
	return vHalf.Mul(x).Mul(vOne.Add(TanhFloat32(inner)))
}

// log1pUnitFloat32 computes log(1 + u) for u in [0, 1] using
// log(1 + u) = 2*t*(1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11) with t = u / (2 + u) in [0, 1/3].
// Accuracy is better than 1e-7 across [0, 1], with no range reduction.
func log1pUnitFloat32(u simd.Float32s) simd.Float32s {
	vOne := simd.BroadcastFloat32s(1.0)
	vTwo := simd.BroadcastFloat32s(2.0)
	vC3 := simd.BroadcastFloat32s(1.0 / 3.0)
	vC5 := simd.BroadcastFloat32s(1.0 / 5.0)
	vC7 := simd.BroadcastFloat32s(1.0 / 7.0)
	vC9 := simd.BroadcastFloat32s(1.0 / 9.0)
	vC11 := simd.BroadcastFloat32s(1.0 / 11.0)

	t := u.Div(u.Add(vTwo))
	t2 := t.Mul(t)
	poly := vC11.MulAdd(t2, vC9)
	poly = poly.MulAdd(t2, vC7)
	poly = poly.MulAdd(t2, vC5)
	poly = poly.MulAdd(t2, vC3)
	poly = poly.MulAdd(t2, vOne)
	return vTwo.Mul(t).Mul(poly)
}

// SoftplusFloat32 computes element-wise softplus: log(1 + exp(x)),
// evaluated stably as max(x, 0) + log1p(exp(-|x|)).
func SoftplusFloat32(x simd.Float32s) simd.Float32s {
	vZero := simd.BroadcastFloat32s(0)
	u := ExpFloat32(x.Abs().Neg())
	log1pU := log1pUnitFloat32(u)
	posPart := x.IfElse(x.Greater(vZero), vZero)
	return posPart.Add(log1pU)
}

// SoftplusBetaFloat32 computes element-wise parameterized softplus:
// (1/beta) * log(1 + exp(beta*x)) = max(x, 0) + invBeta * log1p(exp(-|beta*x|)).
func SoftplusBetaFloat32(x, beta, invBeta simd.Float32s) simd.Float32s {
	vZero := simd.BroadcastFloat32s(0)
	u := ExpFloat32(x.Mul(beta).Abs().Neg())
	log1pU := log1pUnitFloat32(u)
	posPart := x.IfElse(x.Greater(vZero), vZero)
	return posPart.Add(log1pU.Mul(invBeta))
}

// -----------------------------------------------------------------------------
// Float64 SIMD Math Operations
// -----------------------------------------------------------------------------

// ExpFloat64 computes element-wise exponential e^x for float64 vectors using
// branchless SIMD range reduction and a degree-11 Horner polynomial.
func ExpFloat64(x simd.Float64s) simd.Float64s {
	const (
		maxLogF    = 710.0
		minLogF    = -746.0
		log2E      = 1.442695040888963407359924681001892137
		ln2Hi      = 0.693147180559945309417232121458176568
		ln2Lo      = 2.31904681384629955841777123493867e-17
		magicRound = 6755399441055744.0 // 1.5 * 2^52
		magicBits  = 0x4338000000000000 // IEEE 754 bits of 1.5 * 2^52

		c11 = 2.505210838544172e-8
		c10 = 2.755731922398589e-7
		c9  = 2.755731922398589e-6
		c8  = 2.480158730158730e-5
		c7  = 1.984126984126984e-4
		c6  = 1.388888888888889e-3
		c5  = 8.333333333333333e-3
		c4  = 4.166666666666667e-2
		c3  = 1.666666666666667e-1
		c2  = 5.000000000000000e-1
	)
	vMaxLog := simd.BroadcastFloat64s(maxLogF)
	vMinLog := simd.BroadcastFloat64s(minLogF)
	vLog2E := simd.BroadcastFloat64s(log2E)
	vLn2Hi := simd.BroadcastFloat64s(ln2Hi)
	vLn2Lo := simd.BroadcastFloat64s(ln2Lo)
	vMagic := simd.BroadcastFloat64s(magicRound)
	vMagicBits := simd.BroadcastUint64s(magicBits)
	vOne := simd.BroadcastFloat64s(1.0)
	v2046 := simd.BroadcastUint64s(2046)

	vC11 := simd.BroadcastFloat64s(c11)
	vC10 := simd.BroadcastFloat64s(c10)
	vC9 := simd.BroadcastFloat64s(c9)
	vC8 := simd.BroadcastFloat64s(c8)
	vC7 := simd.BroadcastFloat64s(c7)
	vC6 := simd.BroadcastFloat64s(c6)
	vC5 := simd.BroadcastFloat64s(c5)
	vC4 := simd.BroadcastFloat64s(c4)
	vC3 := simd.BroadcastFloat64s(c3)
	vC2 := simd.BroadcastFloat64s(c2)

	// Clamp to [minLogF, maxLogF] while preserving NaN (comparisons with NaN are false).
	xClamped := vMinLog.IfElse(x.Less(vMinLog), vMaxLog.IfElse(x.Greater(vMaxLog), x))
	z := xClamped.Mul(vLog2E)

	// Round to nearest integer using IEEE-754 mantissa alignment.
	zRound := z.Add(vMagic)
	nFloat := zRound.Sub(vMagic)

	// Integer n in bits via two's complement subtraction, split into two normal scale factors
	// (biased exponents e1 + e2 = n + 2046) so n = 1024 and subnormals don't overflow/underflow early.
	nInt := zRound.ToBits().Sub(vMagicBits)
	sumExp := nInt.Add(v2046)
	e1 := sumExp.ShiftAllRight(1)
	e2 := sumExp.Sub(e1)
	scale1 := e1.ShiftAllLeft(52).BitsToFloat64()
	scale2 := e2.ShiftAllLeft(52).BitsToFloat64()

	// Reduced argument g = x - n*ln(2).
	g := xClamped.Sub(nFloat.Mul(vLn2Hi)).Sub(nFloat.Mul(vLn2Lo))

	// Horner polynomial for e^g.
	poly := vC11.MulAdd(g, vC10)
	poly = poly.MulAdd(g, vC9)
	poly = poly.MulAdd(g, vC8)
	poly = poly.MulAdd(g, vC7)
	poly = poly.MulAdd(g, vC6)
	poly = poly.MulAdd(g, vC5)
	poly = poly.MulAdd(g, vC4)
	poly = poly.MulAdd(g, vC3)
	poly = poly.MulAdd(g, vC2)
	poly = poly.Mul(g).Mul(g).Add(g).Add(vOne)

	return poly.Mul(scale1).Mul(scale2)
}

// InvFloat64 computes element-wise reciprocal 1 / x.
func InvFloat64(x simd.Float64s) simd.Float64s {
	vOne := simd.BroadcastFloat64s(1.0)
	return vOne.Div(x)
}

// SqrtFloat64 computes element-wise square root sqrt(x).
func SqrtFloat64(x simd.Float64s) simd.Float64s {
	return x.Sqrt()
}

// RsqrtFloat64 computes element-wise reciprocal square root 1 / sqrt(x).
func RsqrtFloat64(x simd.Float64s) simd.Float64s {
	vOne := simd.BroadcastFloat64s(1.0)
	return vOne.Div(x.Sqrt())
}

// SigmoidFloat64 computes element-wise 1 / (1 + e^-x).
func SigmoidFloat64(x simd.Float64s) simd.Float64s {
	vOne := simd.BroadcastFloat64s(1.0)
	expNeg := ExpFloat64(x.Neg())
	return vOne.Div(vOne.Add(expNeg))
}

// TanhFloat64 computes element-wise hyperbolic tangent tanh(x).
func TanhFloat64(x simd.Float64s) simd.Float64s {
	vNine := simd.BroadcastFloat64s(19.0)
	vNegNine := simd.BroadcastFloat64s(-19.0)
	vTwo := simd.BroadcastFloat64s(2.0)
	vOne := simd.BroadcastFloat64s(1.0)
	vNegOne := simd.BroadcastFloat64s(-1.0)

	isGeNine := x.GreaterEqual(vNine)
	isLeNegNine := x.LessEqual(vNegNine)

	clamped := vNegNine.IfElse(isLeNegNine, vNine.IfElse(isGeNine, x))
	exp2x := ExpFloat64(clamped.Mul(vTwo))
	res := vOne.Sub(vTwo.Div(exp2x.Add(vOne)))

	res = vOne.IfElse(isGeNine, res)
	res = vNegOne.IfElse(isLeNegNine, res)
	return res
}

// ErfFloat64 computes element-wise error function erf(x).
func ErfFloat64(x simd.Float64s) simd.Float64s {
	vSignMask := simd.BroadcastUint64s(0x8000000000000000)
	vOne := simd.BroadcastFloat64s(1.0)
	vP := simd.BroadcastFloat64s(0.3275911)
	vA1 := simd.BroadcastFloat64s(0.254829592)
	vA2 := simd.BroadcastFloat64s(-0.284496736)
	vA3 := simd.BroadcastFloat64s(1.421413741)
	vA4 := simd.BroadcastFloat64s(-1.453152027)
	vA5 := simd.BroadcastFloat64s(1.061405429)

	absX := x.Abs()
	t := vOne.Div(vOne.Add(vP.Mul(absX)))

	poly := vA5.MulAdd(t, vA4)
	poly = poly.MulAdd(t, vA3)
	poly = poly.MulAdd(t, vA2)
	poly = poly.MulAdd(t, vA1)
	poly = poly.Mul(t)

	expNegX2 := ExpFloat64(absX.Mul(absX).Neg())
	res := vOne.Sub(poly.Mul(expNegX2))

	return res.ToBits().Xor(x.ToBits().And(vSignMask)).BitsToFloat64()
}

// GeluApproxFloat64 computes element-wise approximate GELU:
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
func GeluApproxFloat64(x simd.Float64s) simd.Float64s {
	vHalf := simd.BroadcastFloat64s(0.5)
	vOne := simd.BroadcastFloat64s(1.0)
	vSqrt2OverPi := simd.BroadcastFloat64s(0.7978845608028654)
	vCoeff := simd.BroadcastFloat64s(0.044715)

	x3 := x.Mul(x).Mul(x)
	inner := vSqrt2OverPi.Mul(x.Add(vCoeff.Mul(x3)))
	return vHalf.Mul(x).Mul(vOne.Add(TanhFloat64(inner)))
}

// log1pUnitFloat64 computes log(1 + u) for u in [0, 1] using
// log(1 + u) = 2*t*(1 + t^2/3 + ... + t^26/27) with t = u / (2 + u) in [0, 1/3].
func log1pUnitFloat64(u simd.Float64s) simd.Float64s {
	vOne := simd.BroadcastFloat64s(1.0)
	vTwo := simd.BroadcastFloat64s(2.0)

	t := u.Div(u.Add(vTwo))
	t2 := t.Mul(t)
	poly := simd.BroadcastFloat64s(1.0 / 27.0)
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/25.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/23.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/21.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/19.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/17.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/15.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/13.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/11.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/9.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/7.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/5.0))
	poly = poly.MulAdd(t2, simd.BroadcastFloat64s(1.0/3.0))
	poly = poly.MulAdd(t2, vOne)
	return vTwo.Mul(t).Mul(poly)
}

// SoftplusFloat64 computes element-wise softplus: log(1 + exp(x)),
// evaluated stably as max(x, 0) + log1p(exp(-|x|)).
func SoftplusFloat64(x simd.Float64s) simd.Float64s {
	vZero := simd.BroadcastFloat64s(0)
	u := ExpFloat64(x.Abs().Neg())
	log1pU := log1pUnitFloat64(u)
	posPart := x.IfElse(x.Greater(vZero), vZero)
	return posPart.Add(log1pU)
}

// SoftplusBetaFloat64 computes element-wise parameterized softplus:
// (1/beta) * log(1 + exp(beta*x)) = max(x, 0) + invBeta * log1p(exp(-|beta*x|)).
func SoftplusBetaFloat64(x, beta, invBeta simd.Float64s) simd.Float64s {
	vZero := simd.BroadcastFloat64s(0)
	u := ExpFloat64(x.Mul(beta).Abs().Neg())
	log1pU := log1pUnitFloat64(u)
	posPart := x.IfElse(x.Greater(vZero), vZero)
	return posPart.Add(log1pU.Mul(invBeta))
}

