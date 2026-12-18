// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package ops

import "simd"

func init() {
	dequantI32AffineScalarKernel = dequantI32AffineScalarSIMD
	dequantI32AffineInner1Kernel = dequantI32AffineInner1SIMD
}

func dequantI32AffineScalarSIMD(src []int32, dst []float32, scale, bias float32, hasBias bool) {
	n := len(src)
	vScale := simd.BroadcastFloat32s(scale)
	vLen := vScale.Len()
	vLen4 := 4 * vLen
	i := 0
	if hasBias {
		vBias := simd.BroadcastFloat32s(bias)
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadInt32s(src[i:]).ConvertToFloat32().Mul(vScale).Add(vBias).Store(dst[i:])
			simd.LoadInt32s(src[i+vLen:]).ConvertToFloat32().Mul(vScale).Add(vBias).Store(dst[i+vLen:])
			simd.LoadInt32s(src[i+2*vLen:]).ConvertToFloat32().Mul(vScale).Add(vBias).Store(dst[i+2*vLen:])
			simd.LoadInt32s(src[i+3*vLen:]).ConvertToFloat32().Mul(vScale).Add(vBias).Store(dst[i+3*vLen:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadInt32s(src[i:]).ConvertToFloat32().Mul(vScale).Add(vBias).Store(dst[i:])
		}
		for ; i < n; i++ {
			dst[i] = float32(float32(src[i])*scale) + bias
		}
		return
	}
	for ; i+vLen4 <= n; i += vLen4 {
		simd.LoadInt32s(src[i:]).ConvertToFloat32().Mul(vScale).Store(dst[i:])
		simd.LoadInt32s(src[i+vLen:]).ConvertToFloat32().Mul(vScale).Store(dst[i+vLen:])
		simd.LoadInt32s(src[i+2*vLen:]).ConvertToFloat32().Mul(vScale).Store(dst[i+2*vLen:])
		simd.LoadInt32s(src[i+3*vLen:]).ConvertToFloat32().Mul(vScale).Store(dst[i+3*vLen:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadInt32s(src[i:]).ConvertToFloat32().Mul(vScale).Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i]) * scale
	}
}

func dequantI32AffineInner1SIMD(src []int32, dst []float32, scale, bias []float32, outer, C int, scaleScalar, biasScalar, hasBias bool) {
	vDummy := simd.BroadcastFloat32s(0)
	vLen := vDummy.Len()
	vScaleScalar := simd.BroadcastFloat32s(scale[0])
	var vBiasScalar simd.Float32s
	if hasBias && biasScalar {
		vBiasScalar = simd.BroadcastFloat32s(bias[0])
	}

	for o := range outer {
		base := o * C
		sRow := src[base : base+C]
		dRow := dst[base : base+C]
		c := 0
		for ; c+vLen <= C; c += vLen {
			vs := vScaleScalar
			if !scaleScalar {
				vs = simd.LoadFloat32s(scale[c:])
			}
			v := simd.LoadInt32s(sRow[c:]).ConvertToFloat32().Mul(vs)
			if hasBias {
				vb := vBiasScalar
				if !biasScalar {
					vb = simd.LoadFloat32s(bias[c:])
				}
				v = v.Add(vb)
			}
			v.Store(dRow[c:])
		}
		for ; c < C; c++ {
			s := scale[0]
			if !scaleScalar {
				s = scale[c]
			}
			v := float32(float32(sRow[c]) * s)
			if hasBias {
				if biasScalar {
					v = float32(v) + bias[0]
				} else {
					v = float32(v) + bias[c]
				}
			}
			dRow[c] = v
		}
	}
}
