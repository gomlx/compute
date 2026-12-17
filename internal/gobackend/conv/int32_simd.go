// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package conv

import "simd"

func init() {
	gemmInt32SIMDFn = gemmInt32SIMD
	dwPlaneInt32Fn = dwPlaneInt32SIMD
}

// gemmInt32SIMD computes C[M, N] = A[M, K] @ B[K, N] (where C has row stride ldc >= N)
// using portable Go 1.27 simd.Int32s (16-wide on AVX-512, 8-wide on AVX2, 4-wide on ARM64 NEON)
// with a 4x(2*vLen) register-blocked microkernel and L1/L2 N-blocking.
func gemmInt32SIMD(a, b, c []int32, M, N, K, ldc int) {
	if M == 0 || N == 0 {
		return
	}
	vZero := simd.BroadcastInt32s(0)
	vLen := vZero.Len()
	vLen2 := 2 * vLen

	// Tile N so K * nBlock fits comfortably in L1/L2 cache.
	nBlock := max(vLen2, (32768/max(1, K))&^(vLen2-1))
	nBlock = min(nBlock, max(vLen2, 256))

	for n0 := 0; n0 < N; n0 += nBlock {
		n1 := min(n0+nBlock, N)
		m := 0
		for ; m+4 <= M; m += 4 {
			a0 := a[m*K : (m+1)*K]
			a1 := a[(m+1)*K : (m+2)*K]
			a2 := a[(m+2)*K : (m+3)*K]
			a3 := a[(m+3)*K : (m+4)*K]
			c0 := c[m*ldc:]
			c1 := c[(m+1)*ldc:]
			c2 := c[(m+2)*ldc:]
			c3 := c[(m+3)*ldc:]

			n := n0
			for ; n+vLen2 <= n1; n += vLen2 {
				acc00, acc01 := vZero, vZero
				acc10, acc11 := vZero, vZero
				acc20, acc21 := vZero, vZero
				acc30, acc31 := vZero, vZero
				for k := range K {
					bOff := k*N + n
					vb0 := simd.LoadInt32s(b[bOff:])
					vb1 := simd.LoadInt32s(b[bOff+vLen:])

					va0 := simd.BroadcastInt32s(a0[k])
					acc00 = acc00.Add(va0.Mul(vb0))
					acc01 = acc01.Add(va0.Mul(vb1))

					va1 := simd.BroadcastInt32s(a1[k])
					acc10 = acc10.Add(va1.Mul(vb0))
					acc11 = acc11.Add(va1.Mul(vb1))

					va2 := simd.BroadcastInt32s(a2[k])
					acc20 = acc20.Add(va2.Mul(vb0))
					acc21 = acc21.Add(va2.Mul(vb1))

					va3 := simd.BroadcastInt32s(a3[k])
					acc30 = acc30.Add(va3.Mul(vb0))
					acc31 = acc31.Add(va3.Mul(vb1))
				}
				acc00.Store(c0[n:])
				acc01.Store(c0[n+vLen:])
				acc10.Store(c1[n:])
				acc11.Store(c1[n+vLen:])
				acc20.Store(c2[n:])
				acc21.Store(c2[n+vLen:])
				acc30.Store(c3[n:])
				acc31.Store(c3[n+vLen:])
			}
			for ; n+vLen <= n1; n += vLen {
				acc0, acc1, acc2, acc3 := vZero, vZero, vZero, vZero
				for k := range K {
					vb := simd.LoadInt32s(b[k*N+n:])
					acc0 = acc0.Add(simd.BroadcastInt32s(a0[k]).Mul(vb))
					acc1 = acc1.Add(simd.BroadcastInt32s(a1[k]).Mul(vb))
					acc2 = acc2.Add(simd.BroadcastInt32s(a2[k]).Mul(vb))
					acc3 = acc3.Add(simd.BroadcastInt32s(a3[k]).Mul(vb))
				}
				acc0.Store(c0[n:])
				acc1.Store(c1[n:])
				acc2.Store(c2[n:])
				acc3.Store(c3[n:])
			}
			for ; n < n1; n++ {
				var s0, s1, s2, s3 int32
				for k := range K {
					bv := b[k*N+n]
					s0 += a0[k] * bv
					s1 += a1[k] * bv
					s2 += a2[k] * bv
					s3 += a3[k] * bv
				}
				c0[n] = s0
				c1[n] = s1
				c2[n] = s2
				c3[n] = s3
			}
		}

		for ; m < M; m++ {
			am := a[m*K : (m+1)*K]
			cm := c[m*ldc:]
			n := n0
			for ; n+vLen2 <= n1; n += vLen2 {
				acc0, acc1 := vZero, vZero
				for k := range K {
					va := simd.BroadcastInt32s(am[k])
					bOff := k*N + n
					acc0 = acc0.Add(va.Mul(simd.LoadInt32s(b[bOff:])))
					acc1 = acc1.Add(va.Mul(simd.LoadInt32s(b[bOff+vLen:])))
				}
				acc0.Store(cm[n:])
				acc1.Store(cm[n+vLen:])
			}
			for ; n+vLen <= n1; n += vLen {
				acc := vZero
				for k := range K {
					acc = acc.Add(simd.BroadcastInt32s(am[k]).Mul(simd.LoadInt32s(b[k*N+n:])))
				}
				acc.Store(cm[n:])
			}
			for ; n < n1; n++ {
				var s int32
				for k := range K {
					s += am[k] * b[k*N+n]
				}
				cm[n] = s
			}
		}
	}
}

// dwPlaneInt32SIMD runs rows [yStart, yEnd) of a single (batch, channel) Int32 NCHW depthwise plane.
func dwPlaneInt32SIMD(
	inPlane, kerPlane, outPlane []int32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	if strideW != 1 || dilW != 1 {
		dwPlaneInt32Scalar(inPlane, kerPlane, outPlane, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW)
		return
	}

	vZero := simd.BroadcastInt32s(0)
	vLen := vZero.Len()
	vLen2 := 2 * vLen
	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, 1, padLeft, 1)

	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart, kyEnd := validKernelRange(inY0, kH, dilH, inH)
		outRow := outPlane[outY*outW : (outY+1)*outW]
		if kyStart >= kyEnd {
			clear(outRow)
			continue
		}

		// Left border (scalar).
		for outX := 0; outX < xIntStart; outX++ {
			inX0 := outX - padLeft
			kxStart, kxEnd := validKernelRange(inX0, kW, 1, inW)
			var acc int32
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := kxStart; kx < kxEnd; kx++ {
					acc += inPlane[inRowBase+inX0+kx] * kerPlane[kerRowBase+kx]
				}
			}
			outRow[outX] = acc
		}

		// Interior (SIMD vectorized, 2*vLen and vLen chunks).
		outX := xIntStart
		for ; outX+vLen2 <= xIntEnd; outX += vLen2 {
			acc0, acc1 := vZero, vZero
			inX0 := outX - padLeft
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := range kW {
					vw := simd.BroadcastInt32s(kerPlane[kerRowBase+kx])
					inOff := inRowBase + inX0 + kx
					acc0 = acc0.Add(vw.Mul(simd.LoadInt32s(inPlane[inOff:])))
					acc1 = acc1.Add(vw.Mul(simd.LoadInt32s(inPlane[inOff+vLen:])))
				}
			}
			acc0.Store(outRow[outX:])
			acc1.Store(outRow[outX+vLen:])
		}
		for ; outX+vLen <= xIntEnd; outX += vLen {
			acc := vZero
			inX0 := outX - padLeft
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := range kW {
					vw := simd.BroadcastInt32s(kerPlane[kerRowBase+kx])
					acc = acc.Add(vw.Mul(simd.LoadInt32s(inPlane[inRowBase+inX0+kx:])))
				}
			}
			acc.Store(outRow[outX:])
		}
		for ; outX < xIntEnd; outX++ {
			inX0 := outX - padLeft
			var acc int32
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := range kW {
					acc += inPlane[inRowBase+inX0+kx] * kerPlane[kerRowBase+kx]
				}
			}
			outRow[outX] = acc
		}

		// Right border (scalar).
		for outX := xIntEnd; outX < outW; outX++ {
			inX0 := outX - padLeft
			kxStart, kxEnd := validKernelRange(inX0, kW, 1, inW)
			var acc int32
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowBase := (inY0 + ky*dilH) * inW
				kerRowBase := ky * kW
				for kx := kxStart; kx < kxEnd; kx++ {
					acc += inPlane[inRowBase+inX0+kx] * kerPlane[kerRowBase+kx]
				}
			}
			outRow[outX] = acc
		}
	}
}
