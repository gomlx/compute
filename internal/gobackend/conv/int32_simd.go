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
// with a 6x(2*vLen) register-blocked microkernel, a vectorized N==1 dot-product fast path,
// and L1/L2 N-blocking.
func gemmInt32SIMD(a, b, c []int32, M, N, K, ldc int) {
	if M == 0 || N == 0 {
		return
	}
	vZero := simd.BroadcastInt32s(0)
	vLen := vZero.Len()

	// Fast path for N == 1 (e.g. 1x1 pointwise conv after global average pooling / SE blocks):
	// vectorize along the contiguous K dimension across 4 output rows simultaneously.
	if N == 1 {
		var tmpBuf [64]int32
		tmp := tmpBuf[:vLen]
		hsum := func(v simd.Int32s) int32 {
			v.Store(tmp)
			var s int32
			for _, x := range tmp {
				s += x
			}
			return s
		}
		m := 0
		for ; m+4 <= M; m += 4 {
			a0 := a[m*K : (m+1)*K]
			a1 := a[(m+1)*K : (m+2)*K]
			a2 := a[(m+2)*K : (m+3)*K]
			a3 := a[(m+3)*K : (m+4)*K]
			acc0, acc1, acc2, acc3 := vZero, vZero, vZero, vZero
			k := 0
			for ; k+vLen <= K; k += vLen {
				vb := simd.LoadInt32s(b[k:])
				acc0 = acc0.Add(simd.LoadInt32s(a0[k:]).Mul(vb))
				acc1 = acc1.Add(simd.LoadInt32s(a1[k:]).Mul(vb))
				acc2 = acc2.Add(simd.LoadInt32s(a2[k:]).Mul(vb))
				acc3 = acc3.Add(simd.LoadInt32s(a3[k:]).Mul(vb))
			}
			s0, s1, s2, s3 := hsum(acc0), hsum(acc1), hsum(acc2), hsum(acc3)
			for ; k < K; k++ {
				bv := b[k]
				s0 += a0[k] * bv
				s1 += a1[k] * bv
				s2 += a2[k] * bv
				s3 += a3[k] * bv
			}
			c[m*ldc] = s0
			c[(m+1)*ldc] = s1
			c[(m+2)*ldc] = s2
			c[(m+3)*ldc] = s3
		}
		for ; m < M; m++ {
			am := a[m*K : (m+1)*K]
			acc := vZero
			k := 0
			for ; k+vLen <= K; k += vLen {
				acc = acc.Add(simd.LoadInt32s(am[k:]).Mul(simd.LoadInt32s(b[k:])))
			}
			s := hsum(acc)
			for ; k < K; k++ {
				s += am[k] * b[k]
			}
			c[m*ldc] = s
		}
		return
	}

	vLen2 := 2 * vLen

	// Tile N so K * nBlock fits comfortably in L1/L2 cache.
	nBlock := max(vLen2, (32768/max(1, K))&^(vLen2-1))
	nBlock = min(nBlock, max(vLen2, 256))

	for n0 := 0; n0 < N; n0 += nBlock {
		n1 := min(n0+nBlock, N)
		m := 0
		for ; m+6 <= M; m += 6 {
			a0 := a[m*K : (m+1)*K]
			a1 := a[(m+1)*K : (m+2)*K]
			a2 := a[(m+2)*K : (m+3)*K]
			a3 := a[(m+3)*K : (m+4)*K]
			a4 := a[(m+4)*K : (m+5)*K]
			a5 := a[(m+5)*K : (m+6)*K]
			c0 := c[m*ldc:]
			c1 := c[(m+1)*ldc:]
			c2 := c[(m+2)*ldc:]
			c3 := c[(m+3)*ldc:]
			c4 := c[(m+4)*ldc:]
			c5 := c[(m+5)*ldc:]

			n := n0
			for ; n+vLen2 <= n1; n += vLen2 {
				acc00, acc01 := vZero, vZero
				acc10, acc11 := vZero, vZero
				acc20, acc21 := vZero, vZero
				acc30, acc31 := vZero, vZero
				acc40, acc41 := vZero, vZero
				acc50, acc51 := vZero, vZero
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

					va4 := simd.BroadcastInt32s(a4[k])
					acc40 = acc40.Add(va4.Mul(vb0))
					acc41 = acc41.Add(va4.Mul(vb1))

					va5 := simd.BroadcastInt32s(a5[k])
					acc50 = acc50.Add(va5.Mul(vb0))
					acc51 = acc51.Add(va5.Mul(vb1))
				}
				acc00.Store(c0[n:])
				acc01.Store(c0[n+vLen:])
				acc10.Store(c1[n:])
				acc11.Store(c1[n+vLen:])
				acc20.Store(c2[n:])
				acc21.Store(c2[n+vLen:])
				acc30.Store(c3[n:])
				acc31.Store(c3[n+vLen:])
				acc40.Store(c4[n:])
				acc41.Store(c4[n+vLen:])
				acc50.Store(c5[n:])
				acc51.Store(c5[n+vLen:])
			}
			for ; n+vLen <= n1; n += vLen {
				acc0, acc1, acc2, acc3, acc4, acc5 := vZero, vZero, vZero, vZero, vZero, vZero
				for k := range K {
					vb := simd.LoadInt32s(b[k*N+n:])
					acc0 = acc0.Add(simd.BroadcastInt32s(a0[k]).Mul(vb))
					acc1 = acc1.Add(simd.BroadcastInt32s(a1[k]).Mul(vb))
					acc2 = acc2.Add(simd.BroadcastInt32s(a2[k]).Mul(vb))
					acc3 = acc3.Add(simd.BroadcastInt32s(a3[k]).Mul(vb))
					acc4 = acc4.Add(simd.BroadcastInt32s(a4[k]).Mul(vb))
					acc5 = acc5.Add(simd.BroadcastInt32s(a5[k]).Mul(vb))
				}
				acc0.Store(c0[n:])
				acc1.Store(c1[n:])
				acc2.Store(c2[n:])
				acc3.Store(c3[n:])
				acc4.Store(c4[n:])
				acc5.Store(c5[n:])
			}
			for ; n < n1; n++ {
				var s0, s1, s2, s3, s4, s5 int32
				for k := range K {
					bv := b[k*N+n]
					s0 += a0[k] * bv
					s1 += a1[k] * bv
					s2 += a2[k] * bv
					s3 += a3[k] * bv
					s4 += a4[k] * bv
					s5 += a5[k] * bv
				}
				c0[n] = s0
				c1[n] = s1
				c2[n] = s2
				c3[n] = s3
				c4[n] = s4
				c5[n] = s5
			}
		}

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

// dwPlaneInt32SIMD runs rows [yStart, yEnd) of a single (batch, channel) Int32 NCHW depthwise plane
// using portable Go 1.27 simd.Int32s (16-wide on AVX-512, 8-wide on AVX2, 4-wide on NEON).
// Handles both strideW == 1 (including narrow planes like 7x7 and 14x14 via zero-padded L1 stack buffer)
// and strideW == 2 (via even/odd half-row deinterleaving into contiguous SIMD loads).
func dwPlaneInt32SIMD(
	inPlane, kerPlane, outPlane, scratch []int32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW int,
) {
	if dilW != 1 || padLeft < 0 || padTop < 0 || (strideW != 1 && strideW != 2) {
		dwPlaneInt32Scalar(inPlane, kerPlane, outPlane, nil, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft, dilH, dilW)
		return
	}
	if yStart >= yEnd || outW <= 0 || inH <= 0 || inW <= 0 {
		return
	}

	vZero := simd.BroadcastInt32s(0)
	vLen := vZero.Len()
	vLen2 := 2 * vLen

	if strideW == 2 {
		dwPlaneInt32Stride2SIMD(inPlane, kerPlane, outPlane, scratch, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, padTop, padLeft, dilH, vLen)
		return
	}

	// Fast path for strideW == 1 on small/medium planes (e.g. 7x7, 14x14, 28x28, 56x56):
	// zero-pad the required input Y range (including top/bottom zero rows) into the worker's
	// L1-hot scratch buffer with +vLen right slack so every output pixel and kernel tap is
	// unconditionally in-bounds with zero border branches or scalar tails.
	rawMinY := yStart*strideH - padTop
	rawMaxY := (yEnd-1)*strideH - padTop + (kH-1)*dilH + 1
	totalPadH := rawMaxY - rawMinY
	rightNeed := max(inW, outW-1+kW-padLeft)
	padW := padLeft + rightNeed + vLen
	if totalPadH > 0 && totalPadH*padW <= len(scratch) {
		padBuf := scratch[:totalPadH*padW]
		for r := range totalPadH {
			inY := rawMinY + r
			dstRow := padBuf[r*padW : (r+1)*padW]
			if inY < 0 || inY >= inH {
				clear(dstRow)
				continue
			}
			if padLeft > 0 {
				clear(dstRow[:padLeft])
			}
			copy(dstRow[padLeft:padLeft+inW], inPlane[inY*inW:(inY+1)*inW])
			clear(dstRow[padLeft+inW:])
		}
		// Narrow-plane fast path (e.g. 7x7, 14x14 on AVX-512): process 4 output rows at once
		// so each kernel weight broadcast is amortized across 4 independent accumulators.
		if outW <= vLen {
			rowStep := strideH * padW
			outY := yStart
			for ; outY+4 <= yEnd; outY += 4 {
				acc0, acc1, acc2, acc3 := vZero, vZero, vZero, vZero
				yOff0 := (outY*strideH - padTop - rawMinY) * padW
				yOff1 := yOff0 + rowStep
				yOff2 := yOff1 + rowStep
				yOff3 := yOff2 + rowStep
				for ky := range kH {
					dy := ky * dilH * padW
					kerBase := ky * kW
					r0, r1, r2, r3 := yOff0+dy, yOff1+dy, yOff2+dy, yOff3+dy
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						acc0 = acc0.Add(vw.Mul(simd.LoadInt32s(padBuf[r0+kx:])))
						acc1 = acc1.Add(vw.Mul(simd.LoadInt32s(padBuf[r1+kx:])))
						acc2 = acc2.Add(vw.Mul(simd.LoadInt32s(padBuf[r2+kx:])))
						acc3 = acc3.Add(vw.Mul(simd.LoadInt32s(padBuf[r3+kx:])))
					}
				}
				acc0.StorePart(outPlane[outY*outW : (outY+1)*outW])
				acc1.StorePart(outPlane[(outY+1)*outW : (outY+2)*outW])
				acc2.StorePart(outPlane[(outY+2)*outW : (outY+3)*outW])
				acc3.StorePart(outPlane[(outY+3)*outW : (outY+4)*outW])
			}
			for ; outY < yEnd; outY++ {
				acc := vZero
				yOff := (outY*strideH - padTop - rawMinY) * padW
				for ky := range kH {
					r := yOff + ky*dilH*padW
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						acc = acc.Add(vw.Mul(simd.LoadInt32s(padBuf[r+kx:])))
					}
				}
				acc.StorePart(outPlane[outY*outW : (outY+1)*outW])
			}
			return
		}
		for outY := yStart; outY < yEnd; outY++ {
			yOff := (outY*strideH - padTop - rawMinY) * padW
			outRow := outPlane[outY*outW : (outY+1)*outW]
			outX := 0
			for ; outX+vLen2 <= outW; outX += vLen2 {
				acc0, acc1 := vZero, vZero
				for ky := range kH {
					rowBase := yOff + ky*dilH*padW + outX
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						acc0 = acc0.Add(vw.Mul(simd.LoadInt32s(padBuf[rowBase+kx:])))
						acc1 = acc1.Add(vw.Mul(simd.LoadInt32s(padBuf[rowBase+kx+vLen:])))
					}
				}
				acc0.Store(outRow[outX:])
				acc1.Store(outRow[outX+vLen:])
			}
			for ; outX+vLen <= outW; outX += vLen {
				acc := vZero
				for ky := range kH {
					rowBase := yOff + ky*dilH*padW + outX
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						acc = acc.Add(vw.Mul(simd.LoadInt32s(padBuf[rowBase+kx:])))
					}
				}
				acc.Store(outRow[outX:])
			}
			if outX < outW {
				acc := vZero
				for ky := range kH {
					rowBase := yOff + ky*dilH*padW + outX
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						acc = acc.Add(vw.Mul(simd.LoadInt32s(padBuf[rowBase+kx:])))
					}
				}
				acc.StorePart(outRow[outX:])
			}
		}
		return
	}

	// Large-plane strideW == 1 path (e.g. 112x112, 224x224): zero-copy direct interior SIMD.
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

// dwPlaneInt32Stride2SIMD executes strideW == 2, dilW == 1 2D Int32 depthwise convolution
// by deinterleaving each active input row into zero-padded even/odd half-rows so every
// kernel tap kx reads contiguous simd.Int32s vectors across all outW pixels with zero borders.
func dwPlaneInt32Stride2SIMD(
	inPlane, kerPlane, outPlane, scratch []int32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, padTop, padLeft, dilH, vLen int,
) {
	padHalf := (padLeft + 1) / 2
	maxQ := (kW - 1 - padLeft) >> 1
	evenLen := (inW + 1) / 2
	oddLen := inW / 2
	halfStride := padHalf + max(evenLen, outW+max(0, maxQ)) + vLen

	deinterleaveRow := func(y int, evenRow, oddRow []int32) {
		inRow := inPlane[y*inW : (y+1)*inW]
		if padHalf > 0 {
			clear(evenRow[:padHalf])
			clear(oddRow[:padHalf])
		}
		for j := range oddLen {
			evenRow[padHalf+j] = inRow[2*j]
			oddRow[padHalf+j] = inRow[2*j+1]
		}
		if evenLen > oddLen {
			evenRow[padHalf+oddLen] = inRow[2*oddLen]
		}
		clear(evenRow[padHalf+evenLen:])
		clear(oddRow[padHalf+oddLen:])
	}

	vZero := simd.BroadcastInt32s(0)
	vLen2 := 2 * vLen

	var kxIsOddStack [16]bool
	var kxOffStack [16]int
	kxIsOdd := kxIsOddStack[:0]
	kxOff := kxOffStack[:0]
	if kW <= len(kxIsOddStack) {
		kxIsOdd = kxIsOddStack[:kW]
		kxOff = kxOffStack[:kW]
	} else {
		kxIsOdd = make([]bool, kW)
		kxOff = make([]int, kW)
	}
	for kx := range kW {
		shift := kx - padLeft
		kxIsOdd[kx] = (shift & 1) != 0
		kxOff[kx] = padHalf + (shift >> 1)
	}

	minInY := max(0, yStart*strideH-padTop)
	maxInY := min(inH, (yEnd-1)*strideH-padTop+(kH-1)*dilH+1)
	activeH := max(0, maxInY-minInY)
	rowPairStride := 2 * halfStride
	if activeH > 0 && activeH*rowPairStride <= len(scratch) {
		allRowsStack := scratch[:activeH*rowPairStride]
		for r := range activeH {
			base := r * rowPairStride
			deinterleaveRow(minInY+r, allRowsStack[base:base+halfStride], allRowsStack[base+halfStride:base+rowPairStride])
		}
		for outY := yStart; outY < yEnd; outY++ {
			inY0 := outY*strideH - padTop
			kyStart, kyEnd := validKernelRange(inY0, kH, dilH, inH)
			outRow := outPlane[outY*outW : (outY+1)*outW]
			if kyStart >= kyEnd {
				clear(outRow)
				continue
			}
			outX := 0
			for ; outX+vLen2 <= outW; outX += vLen2 {
				acc0, acc1 := vZero, vZero
				for ky := kyStart; ky < kyEnd; ky++ {
					base := (inY0 + ky*dilH - minInY) * rowPairStride
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						off := base + kxOff[kx] + outX
						if kxIsOdd[kx] {
							off += halfStride
						}
						acc0 = acc0.Add(vw.Mul(simd.LoadInt32s(allRowsStack[off:])))
						acc1 = acc1.Add(vw.Mul(simd.LoadInt32s(allRowsStack[off+vLen:])))
					}
				}
				acc0.Store(outRow[outX:])
				acc1.Store(outRow[outX+vLen:])
			}
			for ; outX+vLen <= outW; outX += vLen {
				acc := vZero
				for ky := kyStart; ky < kyEnd; ky++ {
					base := (inY0 + ky*dilH - minInY) * rowPairStride
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						off := base + kxOff[kx] + outX
						if kxIsOdd[kx] {
							off += halfStride
						}
						acc = acc.Add(vw.Mul(simd.LoadInt32s(allRowsStack[off:])))
					}
				}
				acc.Store(outRow[outX:])
			}
			if outX < outW {
				acc := vZero
				for ky := kyStart; ky < kyEnd; ky++ {
					base := (inY0 + ky*dilH - minInY) * rowPairStride
					kerBase := ky * kW
					for kx := range kW {
						vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
						off := base + kxOff[kx] + outX
						if kxIsOdd[kx] {
							off += halfStride
						}
						acc = acc.Add(vw.Mul(simd.LoadInt32s(allRowsStack[off:])))
					}
				}
				acc.StorePart(outRow[outX:])
			}
		}
		return
	}

	rowBuf := make([]int32, kH*rowPairStride)
	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart, kyEnd := validKernelRange(inY0, kH, dilH, inH)
		outRow := outPlane[outY*outW : (outY+1)*outW]
		if kyStart >= kyEnd {
			clear(outRow)
			continue
		}
		for ky := kyStart; ky < kyEnd; ky++ {
			base := ky * rowPairStride
			deinterleaveRow(inY0+ky*dilH, rowBuf[base:base+halfStride], rowBuf[base+halfStride:base+rowPairStride])
		}
		outX := 0
		for ; outX+vLen2 <= outW; outX += vLen2 {
			acc0, acc1 := vZero, vZero
			for ky := kyStart; ky < kyEnd; ky++ {
				base := ky * rowPairStride
				kerBase := ky * kW
				for kx := range kW {
					vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
					off := base + kxOff[kx] + outX
					if kxIsOdd[kx] {
						off += halfStride
					}
					acc0 = acc0.Add(vw.Mul(simd.LoadInt32s(rowBuf[off:])))
					acc1 = acc1.Add(vw.Mul(simd.LoadInt32s(rowBuf[off+vLen:])))
				}
			}
			acc0.Store(outRow[outX:])
			acc1.Store(outRow[outX+vLen:])
		}
		for ; outX+vLen <= outW; outX += vLen {
			acc := vZero
			for ky := kyStart; ky < kyEnd; ky++ {
				base := ky * rowPairStride
				kerBase := ky * kW
				for kx := range kW {
					vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
					off := base + kxOff[kx] + outX
					if kxIsOdd[kx] {
						off += halfStride
					}
					acc = acc.Add(vw.Mul(simd.LoadInt32s(rowBuf[off:])))
				}
			}
			acc.Store(outRow[outX:])
		}
		if outX < outW {
			acc := vZero
			for ky := kyStart; ky < kyEnd; ky++ {
				base := ky * rowPairStride
				kerBase := ky * kW
				for kx := range kW {
					vw := simd.BroadcastInt32s(kerPlane[kerBase+kx])
					off := base + kxOff[kx] + outX
					if kxIsOdd[kx] {
						off += halfStride
					}
					acc = acc.Add(vw.Mul(simd.LoadInt32s(rowBuf[off:])))
				}
			}
			acc.StorePart(outRow[outX:])
		}
	}
}
