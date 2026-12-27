// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"
	"sync"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/scheduler"
)

const (
	// linearAttnChunkMinSeqLen is the minimum sequence length at which scalar/no-decay
	// FusedLinearAttention switches from the token-by-token column-tiled recurrence to
	// the chunkwise WY representation backed by existing matmul kernels.
	// Benchmarks on both AMD Zen 5 (AVX-512) and Apple M6 (NEON+SME) show chunkwise
	// matmul beats token-by-token recurrence even at seqLen=8 (by 8x-21x).
	linearAttnChunkMinSeqLen = 4

	// linearAttnChunkSize is the standard chunk size for multi-chunk / stateful sequences.
	linearAttnChunkSize = 64

	// linearAttnSingleChunkMax is the maximum sequence length handled in a single chunk
	// when InitialState == nil and ReturnFinalState == false (skipping all state matmuls).
	// Above 96, two cache-hot chunks of 64 outperform a single 128x128 chunk.
	linearAttnSingleChunkMax = 96
)

// Vector helpers for the chunkwise WY path, upgraded to portable SIMD in linear_attention_simd.go.
var (
	unitLowerTriSolveF32Fn = unitLowerTriSolveF32Scalar
	subSliceF32Fn          = subSliceF32Scalar
	addSliceF32Fn          = addSliceF32Scalar
	scaleAddSliceF32Fn     = scaleAddSliceF32Scalar
	scaleCopySliceF32Fn    = scaleCopySliceF32Scalar
	scaleRowMulAddMatF32Fn = scaleRowMulAddMatF32Scalar
	scaleRowAOnlyF32Fn     = scaleRowAOnlyF32Scalar
	scaleRowLOnlyF32Fn     = scaleRowLOnlyF32Scalar
	expAndInvF32Fn         = expAndInvF32Scalar
)

var (
	linearAttnInlineOnce    sync.Once
	linearAttnInlineBackend *gobackend.Backend
)

func getLinearAttnInlineBackend() *gobackend.Backend {
	linearAttnInlineOnce.Do(func() {
		s := scheduler.New()
		s.SetMaxParallelism(0) // Single-threaded inline execution; never spawns workers.
		linearAttnInlineBackend = &gobackend.Backend{
			Scheduler: s,
		}
	})
	return linearAttnInlineBackend
}

type linearAttnChunkF32Scratch struct {
	qChunk      []float32 // [C * headKDim]
	qCompact    []float32 // [nNZ * headKDim] (sparse-Q fast path)
	qNonZero    []int     // [C] indices of non-zero Q rows in chunk
	kChunk      []float32 // [C * headKDim]
	rawQK       []float32 // [C * C] or [nNZ * C]
	rawKK       []float32 // [C * C]
	attnA       []float32 // [C * C] or [nNZ * C]
	utL         []float32 // [C * C]
	uMat        []float32 // [C * headVDim]
	wMat        []float32 // [C * headKDim]
	qDec        []float32 // [C * headKDim] or [nNZ * headKDim]
	kDecT       []float32 // [headKDim * C]
	wsMat       []float32 // [C * headVDim]
	oInter      []float32 // [C * headVDim] or [nNZ * headVDim]
	oIntra      []float32 // [C * headVDim] or [nNZ * headVDim]
	deltaS      []float32 // [headKDim * headVDim]
	state       []float32 // [headKDim * headVDim]
	extraStates [][]float32
	cumG        []float32 // [C]
	expG        []float32 // [C]
	invExpG     []float32 // [C]
	beta        []float32 // [C]
}

var linearAttnChunkF32ScratchPool = sync.Pool{
	New: func() any { return &linearAttnChunkF32Scratch{} },
}

func unitLowerTriSolveF32Scalar(L, X []float32, c, D int) {
	for i := 1; i < c; i++ {
		lRow := L[i*c : i*c+i]
		xI := X[i*D : (i+1)*D]
		for j := range i {
			lij := lRow[j]
			if lij == 0 {
				continue
			}
			xJ := X[j*D : (j+1)*D]
			for d := range D {
				xI[d] -= lij * xJ[d]
			}
		}
	}
}

func subSliceF32Scalar(dst, src []float32) {
	for i := range dst {
		dst[i] -= src[i]
	}
}

func addSliceF32Scalar(dst, src []float32) {
	for i := range dst {
		dst[i] += src[i]
	}
}

func scaleAddSliceF32Scalar(dst, src []float32, scale float32) {
	for i := range dst {
		dst[i] = dst[i]*scale + src[i]
	}
}

func scaleCopySliceF32Scalar(dst, src []float32, scale float32) {
	for i := range dst {
		dst[i] = src[i] * scale
	}
}

func scaleRowMulAddMatF32Scalar(aRow, lRow, qkRow, kkRow, invExpG []float32, expGi, betaI float32, i int, hasBeta bool) {
	if hasBeta {
		bExp := betaI * expGi
		for j := range i {
			invJ := invExpG[j]
			aRow[j] = qkRow[j] * (expGi * invJ)
			lRow[j] = kkRow[j] * (bExp * invJ)
		}
		aRow[i] = qkRow[i]
		return
	}
	for j := range i {
		aRow[j] = qkRow[j] * (expGi * invExpG[j])
	}
	aRow[i] = qkRow[i]
}

func scaleRowAOnlyF32Scalar(aRow, qkRow, invExpG []float32, expGi float32, i int) {
	for j := range i {
		aRow[j] = qkRow[j] * (expGi * invExpG[j])
	}
	aRow[i] = qkRow[i]
}

func scaleRowLOnlyF32Scalar(lRow, kkRow, invExpG []float32, bExp float32, i int) {
	for j := range i {
		lRow[j] = kkRow[j] * (bExp * invExpG[j])
	}
}

func expAndInvF32Scalar(expOut, invOut, in []float32) {
	for i, g := range in {
		eg := float32(math.Exp(float64(g)))
		expOut[i] = eg
		invOut[i] = 1.0 / eg
	}
}

func transposeF32Blocked(dst, src []float32, rows, cols int) {
	const blk = 8
	for r0 := 0; r0 < rows; r0 += blk {
		rEnd := min(r0+blk, rows)
		for c0 := 0; c0 < cols; c0 += blk {
			cEnd := min(c0+blk, cols)
			for r := r0; r < rEnd; r++ {
				srcRow := src[r*cols:]
				for c := c0; c < cEnd; c++ {
					dst[c*rows+r] = srcRow[c]
				}
			}
		}
	}
}

func isAllZeroF32(s []float32) bool {
	for _, v := range s {
		if v != 0 {
			return false
		}
	}
	return true
}

func clearBufSlice(buf *gobackend.Buffer, off, n int) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		clear(buf.Flat.([]float32)[off : off+n])
	case dtypes.BFloat16:
		clear(buf.Flat.([]bfloat16.BFloat16)[off : off+n])
	case dtypes.Float16:
		clear(buf.Flat.([]float16.Float16)[off : off+n])
	case dtypes.Float64:
		clear(buf.Flat.([]float64)[off : off+n])
	}
}

// execFusedLinearAttentionChunkedF32 executes scalar-decay / no-decay FusedLinearAttention
// using the chunkwise WY representation backed by existing matmul implementations
// (AVX-512, AVX2, ARM64 NEON, Apple SME, or NoSIMD).
//
// Returns false if matmul implementations are unavailable so the caller falls back
// to the column-tiled recurrent path.
func execFusedLinearAttentionChunkedF32(
	backend *gobackend.Backend,
	data *nodeFusedLinearAttention,
	qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf *gobackend.Buffer,
	batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat int,
	totalKGroups, totalHeads, effPar int,
	isBSHD, hasBeta, groupByKHead bool,
	scaleF32 float32,
) bool {
	regNT := dot.FindRegisteredImplementation(dot.LayoutNonTransposed, dtypes.Float32, dtypes.Float32)
	regT := dot.FindRegisteredImplementation(dot.LayoutTransposed, dtypes.Float32, dtypes.Float32)
	if regNT == nil || regT == nil {
		return false
	}
	matmulNT, ok1 := regNT.ImplFn().(dot.DotGeneralExecFn[float32, float32])
	matmulT, ok2 := regT.ImplFn().(dot.DotGeneralExecFn[float32, float32])
	if !ok1 || !ok2 {
		return false
	}

	inlineBackend := getLinearAttnInlineBackend()
	conv := gobackend.ActiveHalfSliceConverters()
	hasG := gBuf != nil

	var stateOutFlat []float32
	if stateBuf != nil {
		stateOutFlat = stateBuf.Flat.([]float32)
	}

	// Pick chunk size: when InitialState == nil and ReturnFinalState == false and
	// seqLen <= min(linearAttnSingleChunkMax, max(linearAttnChunkSize, headKDim)),
	// run as a single chunk to skip all state matmuls (W@S, Q_dec@S, K_dec^T@V_new).
	chunkSize := linearAttnChunkSize
	if headKDim < chunkSize {
		chunkSize = max(32, headKDim)
	}
	singleMax := min(linearAttnSingleChunkMax, max(linearAttnChunkSize, headKDim))
	if initStateBuf == nil && stateBuf == nil && seqLen <= singleMax {
		chunkSize = seqLen
	}

	// prepareChunkQK prepares Q, K, Q@K^T, (when hasBeta) K@K^T, and (when needKTranspose)
	// K^T [Dk, c] for chunk [tStart, tStart+c) of key head (b, hk).
	// When >= 25% of Q rows are identically zero (e.g., Gated Delta Product with m >= 2 Householder
	// sub-steps per token), compacts the non-zero Q rows into sc.qCompact so Q@K^T, A scaling,
	// Q_dec@S, and A@U skip all zero-Q rows with bit-for-bit identical output.
	prepareChunkQK := func(sc *linearAttnChunkF32Scratch, b, hk, tStart, c int, needKTranspose bool) (sparseQ bool, qNonZero []int) {
		prepareQKBlockF32(
			sc.qChunk, sc.kChunk, qBuf, kBuf,
			b, hk, seqLen, tStart, c, numKHeads, headKDim,
			isBSHD, data.useQKL2Norm, scaleF32, conv,
		)
		qNonZero = sc.qNonZero[:0]
		for i := range c {
			if !isAllZeroF32(sc.qChunk[i*headKDim : (i+1)*headKDim]) {
				qNonZero = append(qNonZero, i)
			}
		}
		sc.qNonZero = qNonZero
		sparseQ = len(qNonZero)*4 <= c*3
		if sparseQ {
			nNZ := len(qNonZero)
			if nNZ > 0 {
				for r, origI := range qNonZero {
					copy(
						sc.qCompact[r*headKDim:(r+1)*headKDim],
						sc.qChunk[origI*headKDim:(origI+1)*headKDim],
					)
				}
				matmulT(inlineBackend, dot.LayoutTransposed, sc.qCompact[:nNZ*headKDim], sc.kChunk[:c*headKDim], 1, nNZ, c, headKDim, sc.rawQK[:nNZ*c], nil)
			}
		} else {
			matmulT(inlineBackend, dot.LayoutTransposed, sc.qChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawQK[:c*c], nil)
		}
		if hasBeta {
			matmulT(inlineBackend, dot.LayoutTransposed, sc.kChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawKK[:c*c], nil)
		}
		if needKTranspose {
			transposeF32Blocked(sc.kDecT[:headKDim*c], sc.kChunk[:c*headKDim], c, headKDim)
		}
		return sparseQ, qNonZero
	}

	// processVHeadChunk processes chunk [tStart, tStart+c) for value head (b, h) using
	// already-prepared Q, K, rawQK, and rawKK from the key-head group.
	// Returns false only if an extreme positive log-decay triggers fallback for this head.
	processVHeadChunk := func(
		sc *linearAttnChunkF32Scratch,
		b, h, tStart, c int,
		isFirstChunk, isLastChunk bool,
		hasState, needNextState bool,
		sparseQ bool,
		qNonZero []int,
	) bool {
		// 1. Read g (cumulative sum) and beta for this chunk.
		var gbBase, gbStride int
		if isBSHD {
			gbBase = (b*seqLen+tStart)*numVHeads + h
			gbStride = numVHeads
		} else {
			gbBase = (b*numVHeads+h)*seqLen + tStart
			gbStride = 1
		}

		minG := float32(0)
		maxG := float32(0)
		if hasG {
			var acc float32
			for i := range c {
				acc += readFloat32At(gBuf, gbBase+i*gbStride)
				sc.cumG[i] = acc
				if acc < minG {
					minG = acc
				}
				if acc > maxG {
					maxG = acc
				}
			}
			// Guard against pathological positive log-decay that could overflow exp(G).
			if maxG > 40 {
				return false
			}
		}
		if hasBeta {
			for i := range c {
				sc.beta[i] = readFloat32At(betaBuf, gbBase+i*gbStride)
			}
		}

		// 2. Build causal intra-chunk attention A (and strictly lower L[c, c] if hasBeta).
		var utL []float32
		var rawKK []float32
		if hasBeta {
			utL = sc.utL[:c*c]
			rawKK = sc.rawKK[:c*c]
		}

		// fastExp uses exp(cumG[i]) and 1/exp(cumG[i]) directly when all cumG values lie in
		// [-80, 40], well within float32 normal range (exp(-80) ~= 1.8e-35, 1/exp(-80) ~= 5.5e34).
		fastExp := hasG && minG >= -80
		if fastExp {
			expAndInvF32Fn(sc.expG[:c], sc.invExpG[:c], sc.cumG[:c])
		}

		nNZ := len(qNonZero)
		var attnA []float32
		if sparseQ {
			// Build strictly lower L[c, c] for all rows when hasBeta, and causal A[nNZ, c]
			// only for non-zero Q rows.
			if hasBeta {
				if !hasG {
					for i := 1; i < c; i++ {
						scaleCopySliceF32Fn(utL[i*c:i*c+i], rawKK[i*c:i*c+i], sc.beta[i])
					}
				} else if fastExp {
					for i := 1; i < c; i++ {
						scaleRowLOnlyF32Fn(utL[i*c:(i+1)*c], rawKK[i*c:(i+1)*c], sc.invExpG, sc.beta[i]*sc.expG[i], i)
					}
				} else {
					for i := 1; i < c; i++ {
						lRow := utL[i*c : (i+1)*c]
						kkRow := rawKK[i*c : (i+1)*c]
						gi := sc.cumG[i]
						bi := sc.beta[i]
						for j := range i {
							diff := gi - sc.cumG[j]
							if diff < -88 {
								lRow[j] = 0
							} else {
								lRow[j] = bi * kkRow[j] * float32(math.Exp(float64(diff)))
							}
						}
					}
				}
			}
			if nNZ > 0 {
				attnA = sc.attnA[:nNZ*c]
				rawQK := sc.rawQK[:nNZ*c]
				if !hasG {
					for r, origI := range qNonZero {
						aRow := attnA[r*c : (r+1)*c]
						qkRow := rawQK[r*c : (r+1)*c]
						copy(aRow[:origI+1], qkRow[:origI+1])
						clear(aRow[origI+1:])
					}
				} else if fastExp {
					for r, origI := range qNonZero {
						aRow := attnA[r*c : (r+1)*c]
						qkRow := rawQK[r*c : (r+1)*c]
						scaleRowAOnlyF32Fn(aRow, qkRow, sc.invExpG, sc.expG[origI], origI)
						clear(aRow[origI+1:])
					}
				} else {
					for r, origI := range qNonZero {
						aRow := attnA[r*c : (r+1)*c]
						qkRow := rawQK[r*c : (r+1)*c]
						gi := sc.cumG[origI]
						for j := range origI {
							diff := gi - sc.cumG[j]
							if diff < -88 {
								aRow[j] = 0
							} else {
								aRow[j] = qkRow[j] * float32(math.Exp(float64(diff)))
							}
						}
						aRow[origI] = qkRow[origI]
						clear(aRow[origI+1:])
					}
				}
			}
		} else {
			attnA = sc.attnA[:c*c]
			rawQK := sc.rawQK[:c*c]
			if !hasG {
				for i := range c {
					aRow := attnA[i*c : (i+1)*c]
					qkRow := rawQK[i*c : (i+1)*c]
					copy(aRow[:i+1], qkRow[:i+1])
					clear(aRow[i+1:])
					if hasBeta {
						lRow := utL[i*c : (i+1)*c]
						kkRow := rawKK[i*c : (i+1)*c]
						bi := sc.beta[i]
						scaleCopySliceF32Fn(lRow[:i], kkRow[:i], bi)
					}
				}
			} else if fastExp {
				for i := range c {
					aRow := attnA[i*c : (i+1)*c]
					qkRow := rawQK[i*c : (i+1)*c]
					var lRow, kkRow []float32
					var bi float32
					if hasBeta {
						lRow = utL[i*c : (i+1)*c]
						kkRow = rawKK[i*c : (i+1)*c]
						bi = sc.beta[i]
					}
					scaleRowMulAddMatF32Fn(aRow, lRow, qkRow, kkRow, sc.invExpG, sc.expG[i], bi, i, hasBeta)
					clear(aRow[i+1:])
				}
			} else {
				for i := range c {
					aRow := attnA[i*c : (i+1)*c]
					qkRow := rawQK[i*c : (i+1)*c]
					gi := sc.cumG[i]
					if hasBeta {
						lRow := utL[i*c : (i+1)*c]
						kkRow := rawKK[i*c : (i+1)*c]
						bi := sc.beta[i]
						for j := range i {
							diff := gi - sc.cumG[j]
							var d float32
							if diff >= -88 {
								d = float32(math.Exp(float64(diff)))
							}
							aRow[j] = qkRow[j] * d
							lRow[j] = bi * kkRow[j] * d
						}
						aRow[i] = qkRow[i]
					} else {
						for j := range i {
							diff := gi - sc.cumG[j]
							var d float32
							if diff >= -88 {
								d = float32(math.Exp(float64(diff)))
							}
							aRow[j] = qkRow[j] * d
						}
						aRow[i] = qkRow[i]
					}
					clear(aRow[i+1:])
				}
			}
		}

		// 3. Unpack V[c, Dv] into U[c, Dv] (scaled by beta if hasBeta) and solve (I + L) U = U.
		uMat := sc.uMat[:c*headVDim]
		var vBase, vStride int
		if isBSHD {
			vBase = ((b*seqLen + tStart) * numVHeads + h) * headVDim
			vStride = numVHeads * headVDim
		} else {
			vBase = ((b*numVHeads + h) * seqLen + tStart) * headVDim
			vStride = headVDim
		}
		if isBSHD {
			for i := range c {
				uRow := uMat[i*headVDim : (i+1)*headVDim]
				copyBufSliceToF32(uRow, vBuf, vBase+i*vStride, headVDim, conv)
				if hasBeta {
					scaleFloat32Fn(uRow, sc.beta[i])
				}
			}
		} else {
			copyBufSliceToF32(uMat, vBuf, vBase, c*headVDim, conv)
			if hasBeta {
				for i := range c {
					scaleFloat32Fn(uMat[i*headVDim:(i+1)*headVDim], sc.beta[i])
				}
			}
		}
		if hasBeta {
			unitLowerTriSolveF32Fn(utL, uMat, c, headVDim)
		}

		// 4. Inter-chunk state interaction (skipped completely on chunk 0 when initState == nil).
		if hasState {
			if hasBeta {
				wMat := sc.wMat[:c*headKDim]
				for i := range c {
					factor := sc.beta[i]
					if hasG {
						if fastExp {
							factor *= sc.expG[i]
						} else {
							factor *= float32(math.Exp(float64(sc.cumG[i])))
						}
					}
					scaleCopySliceF32Fn(
						wMat[i*headKDim:(i+1)*headKDim],
						sc.kChunk[i*headKDim:(i+1)*headKDim],
						factor,
					)
				}
				unitLowerTriSolveF32Fn(utL, wMat, c, headKDim)

				// WS = W @ S: [c, Dk] @ [Dk, Dv] -> [c, Dv]
				wsMat := sc.wsMat[:c*headVDim]
				matmulNT(inlineBackend, dot.LayoutNonTransposed, wMat, sc.state, 1, c, headVDim, headKDim, wsMat, nil)
				subSliceF32Fn(uMat, wsMat)
			}

			// O_inter = Q_dec @ S
			if sparseQ {
				if nNZ > 0 {
					qSrc := sc.qCompact[:nNZ*headKDim]
					if hasG {
						qDec := sc.qDec[:nNZ*headKDim]
						for r, origI := range qNonZero {
							var eg float32
							if fastExp {
								eg = sc.expG[origI]
							} else {
								eg = float32(math.Exp(float64(sc.cumG[origI])))
							}
							scaleCopySliceF32Fn(
								qDec[r*headKDim:(r+1)*headKDim],
								qSrc[r*headKDim:(r+1)*headKDim],
								eg,
							)
						}
						qSrc = qDec
					}
					oInter := sc.oInter[:nNZ*headVDim]
					matmulNT(inlineBackend, dot.LayoutNonTransposed, qSrc, sc.state, 1, nNZ, headVDim, headKDim, oInter, nil)
				}
			} else {
				qSrc := sc.qChunk[:c*headKDim]
				if hasG {
					qDec := sc.qDec[:c*headKDim]
					for i := range c {
						var eg float32
						if fastExp {
							eg = sc.expG[i]
						} else {
							eg = float32(math.Exp(float64(sc.cumG[i])))
						}
						scaleCopySliceF32Fn(
							qDec[i*headKDim:(i+1)*headKDim],
							qSrc[i*headKDim:(i+1)*headKDim],
							eg,
						)
					}
					qSrc = qDec
				}
				oInter := sc.oInter[:c*headVDim]
				matmulNT(inlineBackend, dot.LayoutNonTransposed, qSrc, sc.state, 1, c, headVDim, headKDim, oInter, nil)
			}
		}

		// 5. Intra-chunk output: O = O_inter + A @ U, and pack directly into outBuf.
		if sparseQ {
			if nNZ > 0 {
				oIntra := sc.oIntra[:nNZ*headVDim]
				matmulNT(inlineBackend, dot.LayoutNonTransposed, attnA, uMat, 1, nNZ, headVDim, c, oIntra, nil)
				if hasState {
					addSliceF32Fn(oIntra, sc.oInter[:nNZ*headVDim])
				}
				r := 0
				for i := range c {
					if r < nNZ && qNonZero[r] == i {
						copyF32ToBufSlice(outBuf, vBase+i*vStride, oIntra[r*headVDim:(r+1)*headVDim], headVDim, conv)
						r++
					} else {
						clearBufSlice(outBuf, vBase+i*vStride, headVDim)
					}
				}
			} else {
				if isBSHD {
					for i := range c {
						clearBufSlice(outBuf, vBase+i*vStride, headVDim)
					}
				} else {
					clearBufSlice(outBuf, vBase, c*headVDim)
				}
			}
		} else {
			oIntra := sc.oIntra[:c*headVDim]
			matmulNT(inlineBackend, dot.LayoutNonTransposed, attnA, uMat, 1, c, headVDim, c, oIntra, nil)
			if hasState {
				addSliceF32Fn(oIntra, sc.oInter[:c*headVDim])
			}
			if isBSHD {
				for i := range c {
					copyF32ToBufSlice(outBuf, vBase+i*vStride, oIntra[i*headVDim:(i+1)*headVDim], headVDim, conv)
				}
			} else {
				copyF32ToBufSlice(outBuf, vBase, oIntra, c*headVDim, conv)
			}
		}

		// 6. State update (skipped completely on last chunk when !ReturnFinalState).
		// Uses K_dec^T @ U = K^T @ (fac[:, None] * U), reusing K^T (sc.kDecT) transposed once
		// per K-head sub-group and scaling U in-place with SIMD (uMat is dead after this step).
		if needNextState {
			kT := sc.kDecT[:headKDim*c]
			if hasG {
				if fastExp {
					egLast := sc.expG[c-1]
					for i := range c {
						fac := egLast * sc.invExpG[i]
						if fac != 1.0 {
							scaleFloat32Fn(uMat[i*headVDim:(i+1)*headVDim], fac)
						}
					}
				} else {
					gLast := sc.cumG[c-1]
					for i := range c {
						fac := float32(math.Exp(float64(gLast - sc.cumG[i])))
						if fac != 1.0 {
							scaleFloat32Fn(uMat[i*headVDim:(i+1)*headVDim], fac)
						}
					}
				}
			}

			if !hasState {
				// First chunk starting from zero state: write directly into sc.state.
				matmulNT(inlineBackend, dot.LayoutNonTransposed, kT, uMat, 1, headKDim, headVDim, c, sc.state, nil)
			} else {
				deltaS := sc.deltaS[:headKDim*headVDim]
				matmulNT(inlineBackend, dot.LayoutNonTransposed, kT, uMat, 1, headKDim, headVDim, c, deltaS, nil)
				if !hasG {
					addSliceF32Fn(sc.state, deltaS)
				} else {
					var chunkDec float32
					if fastExp {
						chunkDec = sc.expG[c-1]
					} else {
						chunkDec = float32(math.Exp(float64(sc.cumG[c-1])))
					}
					scaleAddSliceF32Fn(sc.state, deltaS, chunkDec)
				}
			}
		}

		return true
	}

	sizeScratch := func(sc *linearAttnChunkF32Scratch, maxC int, needStateBuf bool) {
		sc.qChunk = growF32(sc.qChunk, maxC*headKDim)
		sc.qCompact = growF32(sc.qCompact, maxC*headKDim)
		if cap(sc.qNonZero) < maxC {
			sc.qNonZero = make([]int, 0, maxC)
		}
		sc.kChunk = growF32(sc.kChunk, maxC*headKDim)
		sc.rawQK = growF32(sc.rawQK, maxC*maxC)
		sc.attnA = growF32(sc.attnA, maxC*maxC)
		sc.uMat = growF32(sc.uMat, maxC*headVDim)
		sc.oIntra = growF32(sc.oIntra, maxC*headVDim)
		if hasBeta {
			sc.rawKK = growF32(sc.rawKK, maxC*maxC)
			sc.utL = growF32(sc.utL, maxC*maxC)
			sc.beta = growF32(sc.beta, maxC)
		}
		if hasG {
			sc.cumG = growF32(sc.cumG, maxC)
			sc.expG = growF32(sc.expG, maxC)
			sc.invExpG = growF32(sc.invExpG, maxC)
		}
		if needStateBuf {
			sc.state = growF32(sc.state, headKDim*headVDim)
			sc.deltaS = growF32(sc.deltaS, headKDim*headVDim)
			sc.oInter = growF32(sc.oInter, maxC*headVDim)
			sc.kDecT = growF32(sc.kDecT, headKDim*maxC)
			if hasG {
				sc.qDec = growF32(sc.qDec, maxC*headKDim)
			}
			if hasBeta {
				sc.wMat = growF32(sc.wMat, maxC*headKDim)
				sc.wsMat = growF32(sc.wsMat, maxC*headVDim)
			}
		}
	}

	// Fallback helper for a single head if a pathological positive log-decay occurs.
	fallbackSingleHead := func(b, h, hk int) {
		execFusedLinearAttentionSingleHeadRecurrentF32(
			data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf,
			seqLen, numKHeads, numVHeads, headKDim, headVDim, b, h, hk,
			isBSHD, hasBeta, scaleF32, conv,
		)
	}

	multiChunk := seqLen > chunkSize
	needStateBuf := multiChunk || initStateBuf != nil || stateBuf != nil

	// Partition each K-head group into subGroups V-head slices so:
	//   1. totalTasks = totalKGroups * subGroups >= effPar (saturating all workers even when
	//      numKHeads < effPar, e.g. Dory2.0 numKHeads=8, numVHeads=96, headRepeat=12 -> 16 tasks of 6 V-heads).
	//   2. Each sub-group computes Q, K, Q@K^T, K@K^T ONCE per chunk and shares it across all
	//      V-heads in the sub-group while keeping per-V-head states L2-resident (<= 128 KiB).
	subGroups := 1
	if headRepeat > 1 {
		if totalKGroups < effPar {
			subGroups = (effPar + totalKGroups - 1) / totalKGroups
		}
		if multiChunk {
			stateBytes := headKDim * headVDim * 4
			maxStatesPerGroup := min(8, max(1, (128*1024)/max(1, stateBytes)))
			minSubGroups := (headRepeat + maxStatesPerGroup - 1) / maxStatesPerGroup
			if minSubGroups > subGroups {
				subGroups = minSubGroups
			}
		}
		if subGroups > headRepeat {
			subGroups = headRepeat
		}
	}
	totalTasks := totalKGroups * subGroups

	runSubGroupRange := func(start, end int) {
		sc := linearAttnChunkF32ScratchPool.Get().(*linearAttnChunkF32Scratch)
		defer linearAttnChunkF32ScratchPool.Put(sc)
		sizeScratch(sc, chunkSize, needStateBuf)

		var statesStack [8][]float32
		var failedStack [8]bool

		for taskIdx := start; taskIdx < end; taskIdx++ {
			gIdx := taskIdx / subGroups
			sgIdx := taskIdx % subGroups
			b := gIdx / numKHeads
			hk := gIdx % numKHeads

			rStart := sgIdx * headRepeat / subGroups
			rEnd := (sgIdx + 1) * headRepeat / subGroups
			nR := rEnd - rStart
			if nR <= 0 {
				continue
			}

			if !multiChunk {
				c := seqLen
				sparseQ, qNonZero := prepareChunkQK(sc, b, hk, 0, c, stateBuf != nil)
				for r := rStart; r < rEnd; r++ {
					var h int
					if data.tiledKVHeads {
						h = r*numKHeads + hk
					} else {
						h = hk*headRepeat + r
					}
					if initStateBuf != nil {
						base := (b*numVHeads + h) * headKDim * headVDim
						copyBufSliceToF32(sc.state, initStateBuf, base, headKDim*headVDim, conv)
					}
					if !processVHeadChunk(sc, b, h, 0, c, true, true, initStateBuf != nil, stateBuf != nil, sparseQ, qNonZero) {
						fallbackSingleHead(b, h, hk)
						continue
					}
					if stateOutFlat != nil {
						base := (b*numVHeads + h) * headKDim * headVDim
						copy(stateOutFlat[base:base+headKDim*headVDim], sc.state)
					}
				}
				continue
			}

			var states [][]float32
			var failed []bool
			if nR <= len(statesStack) {
				states = statesStack[:nR]
				failed = failedStack[:nR]
				clear(failed)
			} else {
				states = make([][]float32, nR)
				failed = make([]bool, nR)
			}
			if nR-1 > len(sc.extraStates) {
				extra := make([][]float32, nR-1)
				copy(extra, sc.extraStates)
				sc.extraStates = extra
			}
			for lr := range nR {
				r := rStart + lr
				var h int
				if data.tiledKVHeads {
					h = r*numKHeads + hk
				} else {
					h = hk*headRepeat + r
				}
				if lr == 0 {
					states[0] = sc.state
				} else {
					sc.extraStates[lr-1] = growF32(sc.extraStates[lr-1], headKDim*headVDim)
					states[lr] = sc.extraStates[lr-1]
				}
				if initStateBuf != nil {
					base := (b*numVHeads + h) * headKDim * headVDim
					copyBufSliceToF32(states[lr], initStateBuf, base, headKDim*headVDim, conv)
				}
			}
			savedState0 := sc.state
			for tStart := 0; tStart < seqLen; tStart += chunkSize {
				c := min(chunkSize, seqLen-tStart)
				isFirst := tStart == 0
				isLast := tStart+c == seqLen
				hasState := !isFirst || initStateBuf != nil
				needNext := !isLast || stateBuf != nil
				sparseQ, qNonZero := prepareChunkQK(sc, b, hk, tStart, c, needNext)
				for lr := range nR {
					if failed[lr] {
						continue
					}
					r := rStart + lr
					var h int
					if data.tiledKVHeads {
						h = r*numKHeads + hk
					} else {
						h = hk*headRepeat + r
					}
					sc.state = states[lr]
					if !processVHeadChunk(sc, b, h, tStart, c, isFirst, isLast, hasState, needNext, sparseQ, qNonZero) {
						failed[lr] = true
					}
				}
			}
			sc.state = savedState0
			for lr := range nR {
				r := rStart + lr
				var h int
				if data.tiledKVHeads {
					h = r*numKHeads + hk
				} else {
					h = hk*headRepeat + r
				}
				if failed[lr] {
					fallbackSingleHead(b, h, hk)
					continue
				}
				if stateOutFlat != nil {
					base := (b*numVHeads + h) * headKDim * headVDim
					copy(stateOutFlat[base:base+headKDim*headVDim], states[lr])
				}
			}
		}
	}

	if totalTasks > 1 && effPar > 1 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runSubGroupRange)
	} else {
		runSubGroupRange(0, totalTasks)
	}
	return true
}
