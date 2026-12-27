// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package fusedops

import (
	"math"
	"simd"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	l2NormScaleFloat32Fn = l2NormScaleFloat32SIMD
	scaleFloat32Fn = scaleFloat32SIMD
	l2NormScaleFloat64Fn = l2NormScaleFloat64SIMD
	scaleFloat64Fn = scaleFloat64SIMD
	linearAttnF64TileFn = linearAttnScalarTileFloat64SIMD
	linearAttnF64ChanFn = linearAttnChannelTileFloat64SIMD
	unitLowerTriSolveF32Fn = unitLowerTriSolveF32SIMD
	subSliceF32Fn = subSliceF32SIMD
	addSliceF32Fn = addSliceF32SIMD
	scaleAddSliceF32Fn = scaleAddSliceF32SIMD
	scaleCopySliceF32Fn = scaleCopySliceF32SIMD
	scaleRowMulAddMatF32Fn = scaleRowMulAddMatF32SIMD
	scaleRowAOnlyF32Fn = scaleRowAOnlyF32SIMD
	scaleRowLOnlyF32Fn = scaleRowLOnlyF32SIMD
	expAndInvF32Fn = expAndInvF32SIMD
	linearAttnDecode1DirectF32Fn = linearAttnDecode1DirectF32SIMD

	vLen := simd.BroadcastFloat32s(0).Len()
	// Use 2*vLen as the primary tile width (32 on AVX-512, 16 on AVX2, 8 on NEON):
	// fits state[Dk, 2*vLen] 100% in L1d cache while keeping accumulators and delta
	// pinned in vector registers with 4-row unrolling to hide FMA latency.
	gobackend.SetLinearAttentionArchKernels(gobackend.PrioritySIMD, gobackend.LinearAttentionArchKernels{
		PreferredTileV: vLen * 2,
		SmallTileV:     vLen,
		ScalarTile:     linearAttnScalarTileFloat32SIMD,
		ChannelTile:    linearAttnChannelTileFloat32SIMD,
	})
}

func l2NormScaleFloat32SIMD(x []float32, scale float32) {
	n := len(x)
	vLen := simd.BroadcastFloat32s(0).Len()
	vSum := simd.BroadcastFloat32s(0)
	i := 0
	for ; i+vLen <= n; i += vLen {
		vx := simd.LoadFloat32s(x[i:])
		vSum = vx.MulAdd(vx, vSum)
	}
	var sq float32
	var tmp [16]float32
	vSum.Store(tmp[:vLen])
	for k := range vLen {
		sq += tmp[k]
	}
	for ; i < n; i++ {
		sq += x[i] * x[i]
	}
	inv := scale / float32(math.Sqrt(float64(sq)+1e-6))
	vInv := simd.BroadcastFloat32s(inv)
	i = 0
	for ; i+vLen <= n; i += vLen {
		vx := simd.LoadFloat32s(x[i:])
		vx.Mul(vInv).Store(x[i:])
	}
	for ; i < n; i++ {
		x[i] *= inv
	}
}

func scaleFloat32SIMD(x []float32, scale float32) {
	n := len(x)
	vLen := simd.BroadcastFloat32s(0).Len()
	vScale := simd.BroadcastFloat32s(scale)
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(x[i:]).Mul(vScale).Store(x[i:])
	}
	for ; i < n; i++ {
		x[i] *= scale
	}
}
func l2NormScaleFloat64SIMD(x []float64, scale float64) {
	n := len(x)
	vLen := simd.BroadcastFloat64s(0).Len()
	vSum := simd.BroadcastFloat64s(0)
	i := 0
	for ; i+vLen <= n; i += vLen {
		vx := simd.LoadFloat64s(x[i:])
		vSum = vx.MulAdd(vx, vSum)
	}
	var sq float64
	var tmp [8]float64
	vSum.Store(tmp[:vLen])
	for k := range vLen {
		sq += tmp[k]
	}
	for ; i < n; i++ {
		sq += x[i] * x[i]
	}
	inv := scale / math.Sqrt(sq+1e-6)
	vInv := simd.BroadcastFloat64s(inv)
	i = 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Mul(vInv).Store(x[i:])
	}
	for ; i < n; i++ {
		x[i] *= inv
	}
}

func scaleFloat64SIMD(x []float64, scale float64) {
	n := len(x)
	vLen := simd.BroadcastFloat64s(0).Len()
	vScale := simd.BroadcastFloat64s(scale)
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Mul(vScale).Store(x[i:])
	}
	for ; i < n; i++ {
		x[i] *= scale
	}
}

// linearAttnDecode1DirectF32SIMD executes single-step (seqLen == 1) scalar-decay linear
// attention directly on srcState -> dstState (in-place when dstState == srcState) in L1d-hot
// 2*vLen column strips with 4-row unrolling and zero tile copies.
func linearAttnDecode1DirectF32SIMD(
	srcState, dstState, q, k, v, out []float32,
	headKDim, headVDim int,
	dec, beta float32,
	hasBeta bool,
) {
	if dec == 0 {
		srcState = nil
	}
	vLen := simd.BroadcastFloat32s(0).Len()
	tileV := vLen * 2
	vDec := simd.BroadcastFloat32s(dec)
	vBeta := simd.BroadcastFloat32s(beta)
	writeDst := dstState != nil

	if srcState == nil {
		var qk float32
		for i := range headKDim {
			qk += q[i] * k[i]
		}
		vQK := simd.BroadcastFloat32s(qk)
		j0 := 0
		for ; j0+tileV <= headVDim; j0 += tileV {
			d0 := simd.LoadFloat32s(v[j0:])
			d1 := simd.LoadFloat32s(v[j0+vLen:])
			if hasBeta {
				d0 = d0.Mul(vBeta)
				d1 = d1.Mul(vBeta)
			}
			d0.Mul(vQK).Store(out[j0:])
			d1.Mul(vQK).Store(out[j0+vLen:])
			if writeDst {
				sOff := j0
				for i := range headKDim {
					ki := simd.BroadcastFloat32s(k[i])
					ki.Mul(d0).Store(dstState[sOff:])
					ki.Mul(d1).Store(dstState[sOff+vLen:])
					sOff += headVDim
				}
			}
		}
		for ; j0+vLen <= headVDim; j0 += vLen {
			d0 := simd.LoadFloat32s(v[j0:])
			if hasBeta {
				d0 = d0.Mul(vBeta)
			}
			d0.Mul(vQK).Store(out[j0:])
			if writeDst {
				sOff := j0
				for i := range headKDim {
					simd.BroadcastFloat32s(k[i]).Mul(d0).Store(dstState[sOff:])
					sOff += headVDim
				}
			}
		}
		for ; j0 < headVDim; j0++ {
			d := v[j0]
			if hasBeta {
				d *= beta
			}
			out[j0] = qk * d
			if writeDst {
				for i := range headKDim {
					dstState[i*headVDim+j0] = k[i] * d
				}
			}
		}
		return
	}

	_ = srcState[headKDim*headVDim-1]
	if writeDst {
		_ = dstState[headKDim*headVDim-1]
	}

	j0 := 0
	for ; j0+tileV <= headVDim; j0 += tileV {
		var d0, d1 simd.Float32s
		if hasBeta {
			kv0 := simd.BroadcastFloat32s(0)
			kv1 := simd.BroadcastFloat32s(0)
			kv2 := simd.BroadcastFloat32s(0)
			kv3 := simd.BroadcastFloat32s(0)
			kv4 := simd.BroadcastFloat32s(0)
			kv5 := simd.BroadcastFloat32s(0)
			kv6 := simd.BroadcastFloat32s(0)
			kv7 := simd.BroadcastFloat32s(0)

			i := 0
			sOff := j0
			stride2 := 2 * headVDim
			stride3 := 3 * headVDim
			stride4 := 4 * headVDim
			for ; i+4 <= headKDim; i += 4 {
				k0 := simd.BroadcastFloat32s(k[i])
				k1 := simd.BroadcastFloat32s(k[i+1])
				k2 := simd.BroadcastFloat32s(k[i+2])
				k3 := simd.BroadcastFloat32s(k[i+3])

				kv0 = k0.MulAdd(simd.LoadFloat32s(srcState[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(srcState[sOff+vLen:]), kv1)
				kv2 = k1.MulAdd(simd.LoadFloat32s(srcState[sOff+headVDim:]), kv2)
				kv3 = k1.MulAdd(simd.LoadFloat32s(srcState[sOff+headVDim+vLen:]), kv3)
				kv4 = k2.MulAdd(simd.LoadFloat32s(srcState[sOff+stride2:]), kv4)
				kv5 = k2.MulAdd(simd.LoadFloat32s(srcState[sOff+stride2+vLen:]), kv5)
				kv6 = k3.MulAdd(simd.LoadFloat32s(srcState[sOff+stride3:]), kv6)
				kv7 = k3.MulAdd(simd.LoadFloat32s(srcState[sOff+stride3+vLen:]), kv7)
				sOff += stride4
			}
			for ; i < headKDim; i++ {
				k0 := simd.BroadcastFloat32s(k[i])
				kv0 = k0.MulAdd(simd.LoadFloat32s(srcState[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(srcState[sOff+vLen:]), kv1)
				sOff += headVDim
			}
			kv0 = kv0.Add(kv2).Add(kv4.Add(kv6))
			kv1 = kv1.Add(kv3).Add(kv5.Add(kv7))

			d0 = simd.LoadFloat32s(v[j0:]).Sub(vDec.Mul(kv0)).Mul(vBeta)
			d1 = simd.LoadFloat32s(v[j0+vLen:]).Sub(vDec.Mul(kv1)).Mul(vBeta)
		} else {
			d0 = simd.LoadFloat32s(v[j0:])
			d1 = simd.LoadFloat32s(v[j0+vLen:])
		}

		o0 := simd.BroadcastFloat32s(0)
		o1 := simd.BroadcastFloat32s(0)
		o2 := simd.BroadcastFloat32s(0)
		o3 := simd.BroadcastFloat32s(0)
		o4 := simd.BroadcastFloat32s(0)
		o5 := simd.BroadcastFloat32s(0)
		o6 := simd.BroadcastFloat32s(0)
		o7 := simd.BroadcastFloat32s(0)

		i := 0
		sOff := j0
		stride2 := 2 * headVDim
		stride3 := 3 * headVDim
		stride4 := 4 * headVDim
		if writeDst {
			for ; i+4 <= headKDim; i += 4 {
				k0 := simd.BroadcastFloat32s(k[i])
				k1 := simd.BroadcastFloat32s(k[i+1])
				k2 := simd.BroadcastFloat32s(k[i+2])
				k3 := simd.BroadcastFloat32s(k[i+3])
				q0 := simd.BroadcastFloat32s(q[i])
				q1 := simd.BroadcastFloat32s(q[i+1])
				q2 := simd.BroadcastFloat32s(q[i+2])
				q3 := simd.BroadcastFloat32s(q[i+3])

				s0 := k0.MulAdd(d0, simd.LoadFloat32s(srcState[sOff:]).Mul(vDec))
				s1 := k0.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+vLen:]).Mul(vDec))
				s0.Store(dstState[sOff:])
				s1.Store(dstState[sOff+vLen:])
				o0 = q0.MulAdd(s0, o0)
				o1 = q0.MulAdd(s1, o1)

				s2 := k1.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+headVDim:]).Mul(vDec))
				s3 := k1.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+headVDim+vLen:]).Mul(vDec))
				s2.Store(dstState[sOff+headVDim:])
				s3.Store(dstState[sOff+headVDim+vLen:])
				o2 = q1.MulAdd(s2, o2)
				o3 = q1.MulAdd(s3, o3)

				s4 := k2.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+stride2:]).Mul(vDec))
				s5 := k2.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+stride2+vLen:]).Mul(vDec))
				s4.Store(dstState[sOff+stride2:])
				s5.Store(dstState[sOff+stride2+vLen:])
				o4 = q2.MulAdd(s4, o4)
				o5 = q2.MulAdd(s5, o5)

				s6 := k3.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+stride3:]).Mul(vDec))
				s7 := k3.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+stride3+vLen:]).Mul(vDec))
				s6.Store(dstState[sOff+stride3:])
				s7.Store(dstState[sOff+stride3+vLen:])
				o6 = q3.MulAdd(s6, o6)
				o7 = q3.MulAdd(s7, o7)

				sOff += stride4
			}
			for ; i < headKDim; i++ {
				k0 := simd.BroadcastFloat32s(k[i])
				q0 := simd.BroadcastFloat32s(q[i])
				s0 := k0.MulAdd(d0, simd.LoadFloat32s(srcState[sOff:]).Mul(vDec))
				s1 := k0.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+vLen:]).Mul(vDec))
				s0.Store(dstState[sOff:])
				s1.Store(dstState[sOff+vLen:])
				o0 = q0.MulAdd(s0, o0)
				o1 = q0.MulAdd(s1, o1)
				sOff += headVDim
			}
		} else {
			for ; i+4 <= headKDim; i += 4 {
				k0 := simd.BroadcastFloat32s(k[i])
				k1 := simd.BroadcastFloat32s(k[i+1])
				k2 := simd.BroadcastFloat32s(k[i+2])
				k3 := simd.BroadcastFloat32s(k[i+3])
				q0 := simd.BroadcastFloat32s(q[i])
				q1 := simd.BroadcastFloat32s(q[i+1])
				q2 := simd.BroadcastFloat32s(q[i+2])
				q3 := simd.BroadcastFloat32s(q[i+3])

				s0 := k0.MulAdd(d0, simd.LoadFloat32s(srcState[sOff:]).Mul(vDec))
				s1 := k0.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+vLen:]).Mul(vDec))
				o0 = q0.MulAdd(s0, o0)
				o1 = q0.MulAdd(s1, o1)

				s2 := k1.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+headVDim:]).Mul(vDec))
				s3 := k1.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+headVDim+vLen:]).Mul(vDec))
				o2 = q1.MulAdd(s2, o2)
				o3 = q1.MulAdd(s3, o3)

				s4 := k2.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+stride2:]).Mul(vDec))
				s5 := k2.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+stride2+vLen:]).Mul(vDec))
				o4 = q2.MulAdd(s4, o4)
				o5 = q2.MulAdd(s5, o5)

				s6 := k3.MulAdd(d0, simd.LoadFloat32s(srcState[sOff+stride3:]).Mul(vDec))
				s7 := k3.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+stride3+vLen:]).Mul(vDec))
				o6 = q3.MulAdd(s6, o6)
				o7 = q3.MulAdd(s7, o7)

				sOff += stride4
			}
			for ; i < headKDim; i++ {
				k0 := simd.BroadcastFloat32s(k[i])
				q0 := simd.BroadcastFloat32s(q[i])
				s0 := k0.MulAdd(d0, simd.LoadFloat32s(srcState[sOff:]).Mul(vDec))
				s1 := k0.MulAdd(d1, simd.LoadFloat32s(srcState[sOff+vLen:]).Mul(vDec))
				o0 = q0.MulAdd(s0, o0)
				o1 = q0.MulAdd(s1, o1)
				sOff += headVDim
			}
		}
		o0.Add(o2).Add(o4.Add(o6)).Store(out[j0:])
		o1.Add(o3).Add(o5.Add(o7)).Store(out[j0+vLen:])
	}

	for ; j0+vLen <= headVDim; j0 += vLen {
		var d0 simd.Float32s
		if hasBeta {
			kv0 := simd.BroadcastFloat32s(0)
			sOff := j0
			for i := range headKDim {
				kv0 = simd.BroadcastFloat32s(k[i]).MulAdd(simd.LoadFloat32s(srcState[sOff:]), kv0)
				sOff += headVDim
			}
			d0 = simd.LoadFloat32s(v[j0:]).Sub(vDec.Mul(kv0)).Mul(vBeta)
		} else {
			d0 = simd.LoadFloat32s(v[j0:])
		}
		o0 := simd.BroadcastFloat32s(0)
		sOff := j0
		for i := range headKDim {
			s0 := simd.BroadcastFloat32s(k[i]).MulAdd(d0, simd.LoadFloat32s(srcState[sOff:]).Mul(vDec))
			if writeDst {
				s0.Store(dstState[sOff:])
			}
			o0 = simd.BroadcastFloat32s(q[i]).MulAdd(s0, o0)
			sOff += headVDim
		}
		o0.Store(out[j0:])
	}

	for ; j0 < headVDim; j0++ {
		d := v[j0]
		if hasBeta {
			var kv float32
			for i := range headKDim {
				kv += k[i] * srcState[i*headVDim+j0]
			}
			d = (d - dec*kv) * beta
		}
		var o float32
		for i := range headKDim {
			sNew := dec*srcState[i*headVDim+j0] + k[i]*d
			if writeDst {
				dstState[i*headVDim+j0] = sNew
			}
			o += q[i] * sNew
		}
		out[j0] = o
	}
}

// linearAttnScalarTile2VecSIMD executes seqLen steps on a tile of width 2*vLen
// keeping all accumulators and delta pinned in SIMD registers with 4-row unrolling.
func linearAttnScalarTile2VecSIMD(
	state, q, k, v, out []float32,
	alpha, scale, rescale []float32,
	action []uint8,
	seqLen, headKDim, vLen int,
	hasBeta bool,
) {
	tileV := vLen * 2
	totalState := headKDim * tileV
	_ = state[totalState-1]

	for t := range seqLen {
		switch action[t] {
		case 1:
			vRF := simd.BroadcastFloat32s(rescale[t])
			for idx := 0; idx < totalState; idx += tileV {
				simd.LoadFloat32s(state[idx:]).Mul(vRF).Store(state[idx:])
				simd.LoadFloat32s(state[idx+vLen:]).Mul(vRF).Store(state[idx+vLen:])
			}
		case 2:
			clear(state[:totalState])
		}

		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]
		vAlpha := simd.BroadcastFloat32s(alpha[t])
		vScale := simd.BroadcastFloat32s(scale[t])

		var d0, d1 simd.Float32s
		if hasBeta {
			kv0 := simd.BroadcastFloat32s(0)
			kv1 := simd.BroadcastFloat32s(0)
			kv2 := simd.BroadcastFloat32s(0)
			kv3 := simd.BroadcastFloat32s(0)
			kv4 := simd.BroadcastFloat32s(0)
			kv5 := simd.BroadcastFloat32s(0)
			kv6 := simd.BroadcastFloat32s(0)
			kv7 := simd.BroadcastFloat32s(0)

			i := 0
			sOff := 0
			for ; i+4 <= headKDim; i += 4 {
				k0 := simd.BroadcastFloat32s(kRow[i])
				k1 := simd.BroadcastFloat32s(kRow[i+1])
				k2 := simd.BroadcastFloat32s(kRow[i+2])
				k3 := simd.BroadcastFloat32s(kRow[i+3])

				kv0 = k0.MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				kv2 = k1.MulAdd(simd.LoadFloat32s(state[sOff+tileV:]), kv2)
				kv3 = k1.MulAdd(simd.LoadFloat32s(state[sOff+tileV+vLen:]), kv3)
				kv4 = k2.MulAdd(simd.LoadFloat32s(state[sOff+2*tileV:]), kv4)
				kv5 = k2.MulAdd(simd.LoadFloat32s(state[sOff+2*tileV+vLen:]), kv5)
				kv6 = k3.MulAdd(simd.LoadFloat32s(state[sOff+3*tileV:]), kv6)
				kv7 = k3.MulAdd(simd.LoadFloat32s(state[sOff+3*tileV+vLen:]), kv7)
				sOff += 4 * tileV
			}
			for ; i < headKDim; i++ {
				k0 := simd.BroadcastFloat32s(kRow[i])
				kv0 = k0.MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				sOff += tileV
			}
			kv0 = kv0.Add(kv2).Add(kv4.Add(kv6))
			kv1 = kv1.Add(kv3).Add(kv5.Add(kv7))

			d0 = simd.LoadFloat32s(vRow[0:]).Sub(vAlpha.Mul(kv0)).Mul(vScale)
			d1 = simd.LoadFloat32s(vRow[vLen:]).Sub(vAlpha.Mul(kv1)).Mul(vScale)
		} else {
			d0 = simd.LoadFloat32s(vRow[0:]).Mul(vScale)
			d1 = simd.LoadFloat32s(vRow[vLen:]).Mul(vScale)
		}

		o0 := simd.BroadcastFloat32s(0)
		o1 := simd.BroadcastFloat32s(0)
		o2 := simd.BroadcastFloat32s(0)
		o3 := simd.BroadcastFloat32s(0)
		o4 := simd.BroadcastFloat32s(0)
		o5 := simd.BroadcastFloat32s(0)
		o6 := simd.BroadcastFloat32s(0)
		o7 := simd.BroadcastFloat32s(0)

		i := 0
		sOff := 0
		for ; i+4 <= headKDim; i += 4 {
			k0 := simd.BroadcastFloat32s(kRow[i])
			k1 := simd.BroadcastFloat32s(kRow[i+1])
			k2 := simd.BroadcastFloat32s(kRow[i+2])
			k3 := simd.BroadcastFloat32s(kRow[i+3])
			q0 := simd.BroadcastFloat32s(qRow[i])
			q1 := simd.BroadcastFloat32s(qRow[i+1])
			q2 := simd.BroadcastFloat32s(qRow[i+2])
			q3 := simd.BroadcastFloat32s(qRow[i+3])

			s0 := k0.MulAdd(d0, simd.LoadFloat32s(state[sOff:]))
			s1 := k0.MulAdd(d1, simd.LoadFloat32s(state[sOff+vLen:]))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			o0 = q0.MulAdd(s0, o0)
			o1 = q0.MulAdd(s1, o1)

			s2 := k1.MulAdd(d0, simd.LoadFloat32s(state[sOff+tileV:]))
			s3 := k1.MulAdd(d1, simd.LoadFloat32s(state[sOff+tileV+vLen:]))
			s2.Store(state[sOff+tileV:])
			s3.Store(state[sOff+tileV+vLen:])
			o2 = q1.MulAdd(s2, o2)
			o3 = q1.MulAdd(s3, o3)

			s4 := k2.MulAdd(d0, simd.LoadFloat32s(state[sOff+2*tileV:]))
			s5 := k2.MulAdd(d1, simd.LoadFloat32s(state[sOff+2*tileV+vLen:]))
			s4.Store(state[sOff+2*tileV:])
			s5.Store(state[sOff+2*tileV+vLen:])
			o4 = q2.MulAdd(s4, o4)
			o5 = q2.MulAdd(s5, o5)

			s6 := k3.MulAdd(d0, simd.LoadFloat32s(state[sOff+3*tileV:]))
			s7 := k3.MulAdd(d1, simd.LoadFloat32s(state[sOff+3*tileV+vLen:]))
			s6.Store(state[sOff+3*tileV:])
			s7.Store(state[sOff+3*tileV+vLen:])
			o6 = q3.MulAdd(s6, o6)
			o7 = q3.MulAdd(s7, o7)

			sOff += 4 * tileV
		}
		for ; i < headKDim; i++ {
			k0 := simd.BroadcastFloat32s(kRow[i])
			q0 := simd.BroadcastFloat32s(qRow[i])
			s0 := k0.MulAdd(d0, simd.LoadFloat32s(state[sOff:]))
			s1 := k0.MulAdd(d1, simd.LoadFloat32s(state[sOff+vLen:]))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			o0 = q0.MulAdd(s0, o0)
			o1 = q0.MulAdd(s1, o1)
			sOff += tileV
		}
		o0 = o0.Add(o2).Add(o4.Add(o6))
		o1 = o1.Add(o3).Add(o5.Add(o7))
		o0.Mul(vAlpha).Store(oRow[0:])
		o1.Mul(vAlpha).Store(oRow[vLen:])
	}
}

// linearAttnScalarTile1VecSIMD executes seqLen steps on a tile of width vLen
// keeping all accumulators and delta pinned in SIMD registers with 4-row unrolling.
func linearAttnScalarTile1VecSIMD(
	state, q, k, v, out []float32,
	alpha, scale, rescale []float32,
	action []uint8,
	seqLen, headKDim, vLen int,
	hasBeta bool,
) {
	totalState := headKDim * vLen
	_ = state[totalState-1]

	for t := range seqLen {
		switch action[t] {
		case 1:
			vRF := simd.BroadcastFloat32s(rescale[t])
			for idx := 0; idx < totalState; idx += vLen {
				simd.LoadFloat32s(state[idx:]).Mul(vRF).Store(state[idx:])
			}
		case 2:
			clear(state[:totalState])
		}

		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		vRow := v[t*vLen : (t+1)*vLen]
		oRow := out[t*vLen : (t+1)*vLen]
		vAlpha := simd.BroadcastFloat32s(alpha[t])
		vScale := simd.BroadcastFloat32s(scale[t])

		var d0 simd.Float32s
		if hasBeta {
			kv0 := simd.BroadcastFloat32s(0)
			kv1 := simd.BroadcastFloat32s(0)
			kv2 := simd.BroadcastFloat32s(0)
			kv3 := simd.BroadcastFloat32s(0)

			i := 0
			sOff := 0
			for ; i+4 <= headKDim; i += 4 {
				kv0 = simd.BroadcastFloat32s(kRow[i]).MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = simd.BroadcastFloat32s(kRow[i+1]).MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				kv2 = simd.BroadcastFloat32s(kRow[i+2]).MulAdd(simd.LoadFloat32s(state[sOff+2*vLen:]), kv2)
				kv3 = simd.BroadcastFloat32s(kRow[i+3]).MulAdd(simd.LoadFloat32s(state[sOff+3*vLen:]), kv3)
				sOff += 4 * vLen
			}
			for ; i < headKDim; i++ {
				kv0 = simd.BroadcastFloat32s(kRow[i]).MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				sOff += vLen
			}
			kv0 = kv0.Add(kv1).Add(kv2.Add(kv3))
			d0 = simd.LoadFloat32s(vRow).Sub(vAlpha.Mul(kv0)).Mul(vScale)
		} else {
			d0 = simd.LoadFloat32s(vRow).Mul(vScale)
		}

		o0 := simd.BroadcastFloat32s(0)
		o1 := simd.BroadcastFloat32s(0)
		o2 := simd.BroadcastFloat32s(0)
		o3 := simd.BroadcastFloat32s(0)

		i := 0
		sOff := 0
		for ; i+4 <= headKDim; i += 4 {
			s0 := simd.BroadcastFloat32s(kRow[i]).MulAdd(d0, simd.LoadFloat32s(state[sOff:]))
			s1 := simd.BroadcastFloat32s(kRow[i+1]).MulAdd(d0, simd.LoadFloat32s(state[sOff+vLen:]))
			s2 := simd.BroadcastFloat32s(kRow[i+2]).MulAdd(d0, simd.LoadFloat32s(state[sOff+2*vLen:]))
			s3 := simd.BroadcastFloat32s(kRow[i+3]).MulAdd(d0, simd.LoadFloat32s(state[sOff+3*vLen:]))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			s2.Store(state[sOff+2*vLen:])
			s3.Store(state[sOff+3*vLen:])
			o0 = simd.BroadcastFloat32s(qRow[i]).MulAdd(s0, o0)
			o1 = simd.BroadcastFloat32s(qRow[i+1]).MulAdd(s1, o1)
			o2 = simd.BroadcastFloat32s(qRow[i+2]).MulAdd(s2, o2)
			o3 = simd.BroadcastFloat32s(qRow[i+3]).MulAdd(s3, o3)
			sOff += 4 * vLen
		}
		for ; i < headKDim; i++ {
			s0 := simd.BroadcastFloat32s(kRow[i]).MulAdd(d0, simd.LoadFloat32s(state[sOff:]))
			s0.Store(state[sOff:])
			o0 = simd.BroadcastFloat32s(qRow[i]).MulAdd(s0, o0)
			sOff += vLen
		}
		o0.Add(o1).Add(o2.Add(o3)).Mul(vAlpha).Store(oRow)
	}
}

func linearAttnScalarTileFloat32SIMD(
	state, q, k, v, out []float32,
	alpha, scale, rescale []float32,
	action []uint8,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) bool {
	vLen := simd.BroadcastFloat32s(0).Len()
	if tileV == vLen*2 {
		linearAttnScalarTile2VecSIMD(state, q, k, v, out, alpha, scale, rescale, action, seqLen, headKDim, vLen, hasBeta)
		return true
	}
	if tileV == vLen {
		linearAttnScalarTile1VecSIMD(state, q, k, v, out, alpha, scale, rescale, action, seqLen, headKDim, vLen, hasBeta)
		return true
	}
	return false
}

func linearAttnChannelTile2VecSIMD(
	state, q, k, dec, kd, v, out, beta []float32,
	seqLen, headKDim, vLen int,
	hasBeta bool,
) {
	tileV := vLen * 2
	_ = state[headKDim*tileV-1]

	for t := range seqLen {
		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		decRow := dec[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]

		var d0, d1 simd.Float32s
		if hasBeta {
			kdRow := kd[t*headKDim : (t+1)*headKDim]
			vBeta := simd.BroadcastFloat32s(beta[t])
			kv0 := simd.BroadcastFloat32s(0)
			kv1 := simd.BroadcastFloat32s(0)
			kv2 := simd.BroadcastFloat32s(0)
			kv3 := simd.BroadcastFloat32s(0)

			i := 0
			sOff := 0
			for ; i+2 <= headKDim; i += 2 {
				k0 := simd.BroadcastFloat32s(kdRow[i])
				k1 := simd.BroadcastFloat32s(kdRow[i+1])
				kv0 = k0.MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				kv2 = k1.MulAdd(simd.LoadFloat32s(state[sOff+tileV:]), kv2)
				kv3 = k1.MulAdd(simd.LoadFloat32s(state[sOff+tileV+vLen:]), kv3)
				sOff += 2 * tileV
			}
			for ; i < headKDim; i++ {
				k0 := simd.BroadcastFloat32s(kdRow[i])
				kv0 = k0.MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = k0.MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				sOff += tileV
			}
			kv0 = kv0.Add(kv2)
			kv1 = kv1.Add(kv3)
			d0 = simd.LoadFloat32s(vRow[0:]).Sub(kv0).Mul(vBeta)
			d1 = simd.LoadFloat32s(vRow[vLen:]).Sub(kv1).Mul(vBeta)
		} else {
			d0 = simd.LoadFloat32s(vRow[0:])
			d1 = simd.LoadFloat32s(vRow[vLen:])
		}

		o0 := simd.BroadcastFloat32s(0)
		o1 := simd.BroadcastFloat32s(0)
		o2 := simd.BroadcastFloat32s(0)
		o3 := simd.BroadcastFloat32s(0)

		i := 0
		sOff := 0
		for ; i+2 <= headKDim; i += 2 {
			dec0 := simd.BroadcastFloat32s(decRow[i])
			dec1 := simd.BroadcastFloat32s(decRow[i+1])
			k0 := simd.BroadcastFloat32s(kRow[i])
			k1 := simd.BroadcastFloat32s(kRow[i+1])
			q0 := simd.BroadcastFloat32s(qRow[i])
			q1 := simd.BroadcastFloat32s(qRow[i+1])

			s0 := k0.MulAdd(d0, simd.LoadFloat32s(state[sOff:]).Mul(dec0))
			s1 := k0.MulAdd(d1, simd.LoadFloat32s(state[sOff+vLen:]).Mul(dec0))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			o0 = q0.MulAdd(s0, o0)
			o1 = q0.MulAdd(s1, o1)

			s2 := k1.MulAdd(d0, simd.LoadFloat32s(state[sOff+tileV:]).Mul(dec1))
			s3 := k1.MulAdd(d1, simd.LoadFloat32s(state[sOff+tileV+vLen:]).Mul(dec1))
			s2.Store(state[sOff+tileV:])
			s3.Store(state[sOff+tileV+vLen:])
			o2 = q1.MulAdd(s2, o2)
			o3 = q1.MulAdd(s3, o3)
			sOff += 2 * tileV
		}
		for ; i < headKDim; i++ {
			dec0 := simd.BroadcastFloat32s(decRow[i])
			k0 := simd.BroadcastFloat32s(kRow[i])
			q0 := simd.BroadcastFloat32s(qRow[i])
			s0 := k0.MulAdd(d0, simd.LoadFloat32s(state[sOff:]).Mul(dec0))
			s1 := k0.MulAdd(d1, simd.LoadFloat32s(state[sOff+vLen:]).Mul(dec0))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			o0 = q0.MulAdd(s0, o0)
			o1 = q0.MulAdd(s1, o1)
			sOff += tileV
		}
		o0.Add(o2).Store(oRow[0:])
		o1.Add(o3).Store(oRow[vLen:])
	}
}

func linearAttnChannelTile1VecSIMD(
	state, q, k, dec, kd, v, out, beta []float32,
	seqLen, headKDim, vLen int,
	hasBeta bool,
) {
	_ = state[headKDim*vLen-1]

	for t := range seqLen {
		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		decRow := dec[t*headKDim : (t+1)*headKDim]
		vRow := v[t*vLen : (t+1)*vLen]
		oRow := out[t*vLen : (t+1)*vLen]

		var d0 simd.Float32s
		if hasBeta {
			kdRow := kd[t*headKDim : (t+1)*headKDim]
			vBeta := simd.BroadcastFloat32s(beta[t])
			kv0 := simd.BroadcastFloat32s(0)
			kv1 := simd.BroadcastFloat32s(0)
			i := 0
			sOff := 0
			for ; i+2 <= headKDim; i += 2 {
				kv0 = simd.BroadcastFloat32s(kdRow[i]).MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				kv1 = simd.BroadcastFloat32s(kdRow[i+1]).MulAdd(simd.LoadFloat32s(state[sOff+vLen:]), kv1)
				sOff += 2 * vLen
			}
			for ; i < headKDim; i++ {
				kv0 = simd.BroadcastFloat32s(kdRow[i]).MulAdd(simd.LoadFloat32s(state[sOff:]), kv0)
				sOff += vLen
			}
			d0 = simd.LoadFloat32s(vRow).Sub(kv0.Add(kv1)).Mul(vBeta)
		} else {
			d0 = simd.LoadFloat32s(vRow)
		}

		o0 := simd.BroadcastFloat32s(0)
		o1 := simd.BroadcastFloat32s(0)
		i := 0
		sOff := 0
		for ; i+2 <= headKDim; i += 2 {
			s0 := simd.BroadcastFloat32s(kRow[i]).MulAdd(d0, simd.LoadFloat32s(state[sOff:]).Mul(simd.BroadcastFloat32s(decRow[i])))
			s1 := simd.BroadcastFloat32s(kRow[i+1]).MulAdd(d0, simd.LoadFloat32s(state[sOff+vLen:]).Mul(simd.BroadcastFloat32s(decRow[i+1])))
			s0.Store(state[sOff:])
			s1.Store(state[sOff+vLen:])
			o0 = simd.BroadcastFloat32s(qRow[i]).MulAdd(s0, o0)
			o1 = simd.BroadcastFloat32s(qRow[i+1]).MulAdd(s1, o1)
			sOff += 2 * vLen
		}
		for ; i < headKDim; i++ {
			s0 := simd.BroadcastFloat32s(kRow[i]).MulAdd(d0, simd.LoadFloat32s(state[sOff:]).Mul(simd.BroadcastFloat32s(decRow[i])))
			s0.Store(state[sOff:])
			o0 = simd.BroadcastFloat32s(qRow[i]).MulAdd(s0, o0)
			sOff += vLen
		}
		o0.Add(o1).Store(oRow)
	}
}

func linearAttnChannelTileFloat32SIMD(
	state, q, k, dec, kd, v, out, beta []float32,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) bool {
	vLen := simd.BroadcastFloat32s(0).Len()
	if tileV == vLen*2 {
		linearAttnChannelTile2VecSIMD(state, q, k, dec, kd, v, out, beta, seqLen, headKDim, vLen, hasBeta)
		return true
	}
	if tileV == vLen {
		linearAttnChannelTile1VecSIMD(state, q, k, dec, kd, v, out, beta, seqLen, headKDim, vLen, hasBeta)
		return true
	}
	return false
}

func linearAttnScalarTileFloat64SIMD(
	state, q, k, v, out []float64,
	alpha, scale, rescale []float64,
	action []uint8,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	vLen := simd.BroadcastFloat64s(0).Len()
	if tileV < vLen {
		linearAttnScalarTileFloat64Generic(state, q, k, v, out, alpha, scale, rescale, action, seqLen, headKDim, tileV, hasBeta)
		return
	}

	var deltaBuf [32]float64
	var oBuf [32]float64
	delta := deltaBuf[:tileV]
	oVec := oBuf[:tileV]

	for t := range seqLen {
		switch action[t] {
		case 1:
			vRF := simd.BroadcastFloat64s(rescale[t])
			total := headKDim * tileV
			idx := 0
			for ; idx+vLen <= total; idx += vLen {
				simd.LoadFloat64s(state[idx:]).Mul(vRF).Store(state[idx:])
			}
			rf := rescale[t]
			for ; idx < total; idx++ {
				state[idx] *= rf
			}
		case 2:
			clear(state[:headKDim*tileV])
		}

		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]
		a := alpha[t]
		sc := scale[t]
		vAlpha := simd.BroadcastFloat64s(a)
		vScale := simd.BroadcastFloat64s(sc)

		if hasBeta {
			clear(delta)
			for i := range headKDim {
				ki := kRow[i]
				vK := simd.BroadcastFloat64s(ki)
				sRow := state[i*tileV : (i+1)*tileV]
				j := 0
				for ; j+vLen <= tileV; j += vLen {
					vK.MulAdd(simd.LoadFloat64s(sRow[j:]), simd.LoadFloat64s(delta[j:])).Store(delta[j:])
				}
				for ; j < tileV; j++ {
					delta[j] += ki * sRow[j]
				}
			}
			j := 0
			for ; j+vLen <= tileV; j += vLen {
				simd.LoadFloat64s(vRow[j:]).Sub(vAlpha.Mul(simd.LoadFloat64s(delta[j:]))).Mul(vScale).Store(delta[j:])
			}
			for ; j < tileV; j++ {
				delta[j] = (vRow[j] - a*delta[j]) * sc
			}
		} else {
			j := 0
			for ; j+vLen <= tileV; j += vLen {
				simd.LoadFloat64s(vRow[j:]).Mul(vScale).Store(delta[j:])
			}
			for ; j < tileV; j++ {
				delta[j] = vRow[j] * sc
			}
		}

		clear(oVec)
		for i := range headKDim {
			ki := kRow[i]
			qi := qRow[i]
			vK := simd.BroadcastFloat64s(ki)
			vQ := simd.BroadcastFloat64s(qi)
			sRow := state[i*tileV : (i+1)*tileV]
			j := 0
			for ; j+vLen <= tileV; j += vLen {
				vNew := vK.MulAdd(simd.LoadFloat64s(delta[j:]), simd.LoadFloat64s(sRow[j:]))
				vNew.Store(sRow[j:])
				vQ.MulAdd(vNew, simd.LoadFloat64s(oVec[j:])).Store(oVec[j:])
			}
			for ; j < tileV; j++ {
				s := sRow[j] + ki*delta[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		j := 0
		for ; j+vLen <= tileV; j += vLen {
			simd.LoadFloat64s(oVec[j:]).Mul(vAlpha).Store(oRow[j:])
		}
		for ; j < tileV; j++ {
			oRow[j] = a * oVec[j]
		}
	}
}

func linearAttnChannelTileFloat64SIMD(
	state, q, k, dec, kd, v, out, beta []float64,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	vLen := simd.BroadcastFloat64s(0).Len()
	if tileV < vLen {
		linearAttnChannelTileFloat64Generic(state, q, k, dec, kd, v, out, beta, seqLen, headKDim, tileV, hasBeta)
		return
	}

	var deltaBuf [32]float64
	var oBuf [32]float64
	delta := deltaBuf[:tileV]
	oVec := oBuf[:tileV]

	for t := range seqLen {
		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		decRow := dec[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]

		var upd []float64
		if hasBeta {
			kdRow := kd[t*headKDim : (t+1)*headKDim]
			bVal := beta[t]
			vBeta := simd.BroadcastFloat64s(bVal)
			clear(delta)
			for i := range headKDim {
				kdi := kdRow[i]
				vKD := simd.BroadcastFloat64s(kdi)
				sRow := state[i*tileV : (i+1)*tileV]
				j := 0
				for ; j+vLen <= tileV; j += vLen {
					vKD.MulAdd(simd.LoadFloat64s(sRow[j:]), simd.LoadFloat64s(delta[j:])).Store(delta[j:])
				}
				for ; j < tileV; j++ {
					delta[j] += kdi * sRow[j]
				}
			}
			j := 0
			for ; j+vLen <= tileV; j += vLen {
				simd.LoadFloat64s(vRow[j:]).Sub(simd.LoadFloat64s(delta[j:])).Mul(vBeta).Store(delta[j:])
			}
			for ; j < tileV; j++ {
				delta[j] = (vRow[j] - delta[j]) * bVal
			}
			upd = delta
		} else {
			upd = vRow
		}

		clear(oVec)
		for i := range headKDim {
			di := decRow[i]
			ki := kRow[i]
			qi := qRow[i]
			vDec := simd.BroadcastFloat64s(di)
			vK := simd.BroadcastFloat64s(ki)
			vQ := simd.BroadcastFloat64s(qi)
			sRow := state[i*tileV : (i+1)*tileV]
			j := 0
			for ; j+vLen <= tileV; j += vLen {
				vS := simd.LoadFloat64s(sRow[j:]).Mul(vDec)
				vNew := vK.MulAdd(simd.LoadFloat64s(upd[j:]), vS)
				vNew.Store(sRow[j:])
				vQ.MulAdd(vNew, simd.LoadFloat64s(oVec[j:])).Store(oVec[j:])
			}
			for ; j < tileV; j++ {
				s := sRow[j]*di + ki*upd[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		copy(oRow, oVec)
	}
}

// unitLowerTriSolveF32SIMD solves (I + L) X = X in-place for unit lower-triangular L [c, c]
// and X [c, D]. Processes 4 rows of X simultaneously across 2*vLen columns (8 independent FMA
// accumulators pinned in SIMD registers across j = 0..i-1) and resolves the 4x4 diagonal block
// entirely in registers, cutting X[j] loads by 4x and saturating dual FMA pipelines.
func unitLowerTriSolveF32SIMD(L, X []float32, c, D int) {
	if c <= 1 || D <= 0 {
		return
	}
	_ = L[c*c-1]
	_ = X[c*D-1]
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen2 := vLen * 2

	i := 1
	for ; i+3 < c; i += 4 {
		l0 := L[i*c:]
		l1 := L[(i+1)*c:]
		l2 := L[(i+2)*c:]
		l3 := L[(i+3)*c:]
		x0 := X[i*D:]
		x1 := X[(i+1)*D:]
		x2 := X[(i+2)*D:]
		x3 := X[(i+3)*D:]

		l10 := simd.BroadcastFloat32s(-l1[i])
		l20 := simd.BroadcastFloat32s(-l2[i])
		l21 := simd.BroadcastFloat32s(-l2[i+1])
		l30 := simd.BroadcastFloat32s(-l3[i])
		l31 := simd.BroadcastFloat32s(-l3[i+1])
		l32 := simd.BroadcastFloat32s(-l3[i+2])

		d := 0
		for ; d+vLen2 <= D; d += vLen2 {
			a00 := simd.LoadFloat32s(x0[d:])
			a01 := simd.LoadFloat32s(x0[d+vLen:])
			a10 := simd.LoadFloat32s(x1[d:])
			a11 := simd.LoadFloat32s(x1[d+vLen:])
			a20 := simd.LoadFloat32s(x2[d:])
			a21 := simd.LoadFloat32s(x2[d+vLen:])
			a30 := simd.LoadFloat32s(x3[d:])
			a31 := simd.LoadFloat32s(x3[d+vLen:])

			xjOff := d
			for j := range i {
				xj0 := simd.LoadFloat32s(X[xjOff:])
				xj1 := simd.LoadFloat32s(X[xjOff+vLen:])
				xjOff += D

				nl0 := simd.BroadcastFloat32s(-l0[j])
				a00 = nl0.MulAdd(xj0, a00)
				a01 = nl0.MulAdd(xj1, a01)

				nl1 := simd.BroadcastFloat32s(-l1[j])
				a10 = nl1.MulAdd(xj0, a10)
				a11 = nl1.MulAdd(xj1, a11)

				nl2 := simd.BroadcastFloat32s(-l2[j])
				a20 = nl2.MulAdd(xj0, a20)
				a21 = nl2.MulAdd(xj1, a21)

				nl3 := simd.BroadcastFloat32s(-l3[j])
				a30 = nl3.MulAdd(xj0, a30)
				a31 = nl3.MulAdd(xj1, a31)
			}

			// Resolve 4x4 unit lower-triangular diagonal block in registers.
			a10 = l10.MulAdd(a00, a10)
			a11 = l10.MulAdd(a01, a11)

			a20 = l20.MulAdd(a00, a20)
			a21 = l20.MulAdd(a01, a21)
			a20 = l21.MulAdd(a10, a20)
			a21 = l21.MulAdd(a11, a21)

			a30 = l30.MulAdd(a00, a30)
			a31 = l30.MulAdd(a01, a31)
			a30 = l31.MulAdd(a10, a30)
			a31 = l31.MulAdd(a11, a31)
			a30 = l32.MulAdd(a20, a30)
			a31 = l32.MulAdd(a21, a31)

			a00.Store(x0[d:])
			a01.Store(x0[d+vLen:])
			a10.Store(x1[d:])
			a11.Store(x1[d+vLen:])
			a20.Store(x2[d:])
			a21.Store(x2[d+vLen:])
			a30.Store(x3[d:])
			a31.Store(x3[d+vLen:])
		}
		for ; d+vLen <= D; d += vLen {
			a0 := simd.LoadFloat32s(x0[d:])
			a1 := simd.LoadFloat32s(x1[d:])
			a2 := simd.LoadFloat32s(x2[d:])
			a3 := simd.LoadFloat32s(x3[d:])

			xjOff := d
			for j := range i {
				xj := simd.LoadFloat32s(X[xjOff:])
				xjOff += D
				a0 = simd.BroadcastFloat32s(-l0[j]).MulAdd(xj, a0)
				a1 = simd.BroadcastFloat32s(-l1[j]).MulAdd(xj, a1)
				a2 = simd.BroadcastFloat32s(-l2[j]).MulAdd(xj, a2)
				a3 = simd.BroadcastFloat32s(-l3[j]).MulAdd(xj, a3)
			}

			a1 = l10.MulAdd(a0, a1)
			a2 = l21.MulAdd(a1, l20.MulAdd(a0, a2))
			a3 = l32.MulAdd(a2, l31.MulAdd(a1, l30.MulAdd(a0, a3)))

			a0.Store(x0[d:])
			a1.Store(x1[d:])
			a2.Store(x2[d:])
			a3.Store(x3[d:])
		}
		for ; d < D; d++ {
			a0, a1, a2, a3 := x0[d], x1[d], x2[d], x3[d]
			xjOff := d
			for j := range i {
				xj := X[xjOff]
				xjOff += D
				a0 -= l0[j] * xj
				a1 -= l1[j] * xj
				a2 -= l2[j] * xj
				a3 -= l3[j] * xj
			}
			a1 -= l1[i] * a0
			a2 -= l2[i]*a0 + l2[i+1]*a1
			a3 -= l3[i]*a0 + l3[i+1]*a1 + l3[i+2]*a2
			x0[d], x1[d], x2[d], x3[d] = a0, a1, a2, a3
		}
	}

	// Remainder 1..3 rows.
	for ; i < c; i++ {
		lRow := L[i*c : i*c+i]
		xI := X[i*D : (i+1)*D]
		d := 0
		for ; d+vLen2 <= D; d += vLen2 {
			a0 := simd.LoadFloat32s(xI[d:])
			a1 := simd.LoadFloat32s(xI[d+vLen:])
			xjOff := d
			for j := range i {
				nl := simd.BroadcastFloat32s(-lRow[j])
				a0 = nl.MulAdd(simd.LoadFloat32s(X[xjOff:]), a0)
				a1 = nl.MulAdd(simd.LoadFloat32s(X[xjOff+vLen:]), a1)
				xjOff += D
			}
			a0.Store(xI[d:])
			a1.Store(xI[d+vLen:])
		}
		for ; d+vLen <= D; d += vLen {
			a0 := simd.LoadFloat32s(xI[d:])
			xjOff := d
			for j := range i {
				a0 = simd.BroadcastFloat32s(-lRow[j]).MulAdd(simd.LoadFloat32s(X[xjOff:]), a0)
				xjOff += D
			}
			a0.Store(xI[d:])
		}
		for ; d < D; d++ {
			acc := xI[d]
			xjOff := d
			for j := range i {
				acc -= lRow[j] * X[xjOff]
				xjOff += D
			}
			xI[d] = acc
		}
	}
}

func subSliceF32SIMD(dst, src []float32) {
	n := len(dst)
	vLen := simd.BroadcastFloat32s(0).Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(dst[i:]).Sub(simd.LoadFloat32s(src[i:])).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] -= src[i]
	}
}

func addSliceF32SIMD(dst, src []float32) {
	n := len(dst)
	vLen := simd.BroadcastFloat32s(0).Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(dst[i:]).Add(simd.LoadFloat32s(src[i:])).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] += src[i]
	}
}

func scaleAddSliceF32SIMD(dst, src []float32, scale float32) {
	n := len(dst)
	vLen := simd.BroadcastFloat32s(0).Len()
	vScale := simd.BroadcastFloat32s(scale)
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(dst[i:]).MulAdd(vScale, simd.LoadFloat32s(src[i:])).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = dst[i]*scale + src[i]
	}
}

func scaleCopySliceF32SIMD(dst, src []float32, scale float32) {
	n := len(dst)
	vLen := simd.BroadcastFloat32s(0).Len()
	vScale := simd.BroadcastFloat32s(scale)
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(src[i:]).Mul(vScale).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = src[i] * scale
	}
}

func scaleRowMulAddMatF32SIMD(aRow, lRow, qkRow, kkRow, invExpG []float32, expGi, betaI float32, i int, hasBeta bool) {
	vLen := simd.BroadcastFloat32s(0).Len()
	vExp := simd.BroadcastFloat32s(expGi)
	j := 0
	if hasBeta {
		vBeta := simd.BroadcastFloat32s(betaI)
		for ; j+vLen <= i; j += vLen {
			vD := vExp.Mul(simd.LoadFloat32s(invExpG[j:]))
			simd.LoadFloat32s(qkRow[j:]).Mul(vD).Store(aRow[j:])
			simd.LoadFloat32s(kkRow[j:]).Mul(vD).Mul(vBeta).Store(lRow[j:])
		}
		bExp := betaI * expGi
		for ; j < i; j++ {
			invJ := invExpG[j]
			aRow[j] = qkRow[j] * (expGi * invJ)
			lRow[j] = kkRow[j] * (bExp * invJ)
		}
		aRow[i] = qkRow[i]
		return
	}
	for ; j+vLen <= i; j += vLen {
		vD := vExp.Mul(simd.LoadFloat32s(invExpG[j:]))
		simd.LoadFloat32s(qkRow[j:]).Mul(vD).Store(aRow[j:])
	}
	for ; j < i; j++ {
		aRow[j] = qkRow[j] * (expGi * invExpG[j])
	}
	aRow[i] = qkRow[i]
}

func scaleRowAOnlyF32SIMD(aRow, qkRow, invExpG []float32, expGi float32, i int) {
	vLen := simd.BroadcastFloat32s(0).Len()
	vExp := simd.BroadcastFloat32s(expGi)
	j := 0
	for ; j+vLen <= i; j += vLen {
		vD := vExp.Mul(simd.LoadFloat32s(invExpG[j:]))
		simd.LoadFloat32s(qkRow[j:]).Mul(vD).Store(aRow[j:])
	}
	for ; j < i; j++ {
		aRow[j] = qkRow[j] * (expGi * invExpG[j])
	}
	aRow[i] = qkRow[i]
}

func scaleRowLOnlyF32SIMD(lRow, kkRow, invExpG []float32, bExp float32, i int) {
	vLen := simd.BroadcastFloat32s(0).Len()
	vBExp := simd.BroadcastFloat32s(bExp)
	j := 0
	for ; j+vLen <= i; j += vLen {
		vD := vBExp.Mul(simd.LoadFloat32s(invExpG[j:]))
		simd.LoadFloat32s(kkRow[j:]).Mul(vD).Store(lRow[j:])
	}
	for ; j < i; j++ {
		lRow[j] = kkRow[j] * (bExp * invExpG[j])
	}
}

func expAndInvF32SIMD(expOut, invOut, in []float32) {
	n := len(in)
	vLen := simd.BroadcastFloat32s(0).Len()
	vOne := simd.BroadcastFloat32s(1.0)
	i := 0
	for ; i+vLen <= n; i += vLen {
		eg := simdmath.ExpFloat32(simd.LoadFloat32s(in[i:]))
		eg.Store(expOut[i:])
		vOne.Div(eg).Store(invOut[i:])
	}
	for ; i < n; i++ {
		eg := float32(math.Exp(float64(in[i])))
		expOut[i] = eg
		invOut[i] = 1.0 / eg
	}
}
