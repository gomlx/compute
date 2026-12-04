// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"
	"sync"

	"github.com/gomlx/compute/dtypes"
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
	unitLowerTriSolveF32Fn  = unitLowerTriSolveF32Scalar
	subSliceF32Fn           = subSliceF32Scalar
	addSliceF32Fn           = addSliceF32Scalar
	scaleAddSliceF32Fn      = scaleAddSliceF32Scalar
	scaleCopySliceF32Fn     = scaleCopySliceF32Scalar
	scaleRowMulAddMatF32Fn  = scaleRowMulAddMatF32Scalar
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
	qChunk   []float32 // [C * headKDim]
	kChunk   []float32 // [C * headKDim]
	rawQK    []float32 // [C * C]
	rawKK    []float32 // [C * C]
	attnA    []float32 // [C * C]
	utL      []float32 // [C * C]
	uMat     []float32 // [C * headVDim]
	wMat     []float32 // [C * headKDim]
	qDec     []float32 // [C * headKDim]
	kDecT    []float32 // [headKDim * C]
	wsMat    []float32 // [C * headVDim]
	oInter   []float32 // [C * headVDim]
	oIntra   []float32 // [C * headVDim]
	deltaS      []float32 // [headKDim * headVDim]
	state       []float32 // [headKDim * headVDim]
	extraStates [3][]float32
	cumG        []float32 // [C]
	expG     []float32 // [C]
	invExpG  []float32 // [C]
	beta     []float32 // [C]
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

	// runVHeadChunk processes chunk [tStart, tStart+c) for value head (b, h) using
	// already-prepared Q, K, rawQK, and rawKK from the key-head group.
	// Returns false only if an extreme positive log-decay triggers fallback for this head.
	processVHeadChunk := func(
		sc *linearAttnChunkF32Scratch,
		b, h, tStart, c int,
		isFirstChunk, isLastChunk bool,
		hasState, needNextState bool,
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

		// 2. Build causal intra-chunk attention A[c, c] (and strictly lower L[c, c] if hasBeta).
		attnA := sc.attnA[:c*c]
		var utL []float32
		if hasBeta {
			utL = sc.utL[:c*c]
		}
		rawQK := sc.rawQK[:c*c]
		var rawKK []float32
		if hasBeta {
			rawKK = sc.rawKK[:c*c]
		}

		fastExp := hasG && minG >= -40
		if fastExp {
			for i := range c {
				eg := float32(math.Exp(float64(sc.cumG[i])))
				sc.expG[i] = eg
				sc.invExpG[i] = 1.0 / eg
			}
		}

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
						d := float32(math.Exp(float64(gi - sc.cumG[j])))
						aRow[j] = qkRow[j] * d
						lRow[j] = bi * kkRow[j] * d
					}
					aRow[i] = qkRow[i]
				} else {
					for j := range i {
						d := float32(math.Exp(float64(gi - sc.cumG[j])))
						aRow[j] = qkRow[j] * d
					}
					aRow[i] = qkRow[i]
				}
				clear(aRow[i+1:])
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

			// O_inter = Q_dec @ S: [c, Dk] @ [Dk, Dv] -> [c, Dv]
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

		// 5. Intra-chunk output: O = O_inter + A @ U ([c, c] @ [c, Dv] -> [c, Dv]).
		oIntra := sc.oIntra[:c*headVDim]
		matmulNT(inlineBackend, dot.LayoutNonTransposed, attnA, uMat, 1, c, headVDim, c, oIntra, nil)
		if hasState {
			addSliceF32Fn(oIntra, sc.oInter[:c*headVDim])
		}

		// Pack O[c, Dv] directly into outBuf.
		if isBSHD {
			for i := range c {
				copyF32ToBufSlice(outBuf, vBase+i*vStride, oIntra[i*headVDim:(i+1)*headVDim], headVDim, conv)
			}
		} else {
			copyF32ToBufSlice(outBuf, vBase, oIntra, c*headVDim, conv)
		}

		// 6. State update (skipped completely on last chunk when !ReturnFinalState).
		if needNextState {
			// Build K_dec_T[Dk, c] where K_dec_T[d, i] = K[i, d] * exp(G[c-1] - G[i]).
			kDecT := sc.kDecT[:headKDim*c]
			if !hasG {
				for i := range c {
					kRow := sc.kChunk[i*headKDim : (i+1)*headKDim]
					for d := range headKDim {
						kDecT[d*c+i] = kRow[d]
					}
				}
			} else if fastExp {
				egLast := sc.expG[c-1]
				for i := range c {
					fac := egLast * sc.invExpG[i]
					kRow := sc.kChunk[i*headKDim : (i+1)*headKDim]
					for d := range headKDim {
						kDecT[d*c+i] = kRow[d] * fac
					}
				}
			} else {
				gLast := sc.cumG[c-1]
				for i := range c {
					fac := float32(math.Exp(float64(gLast - sc.cumG[i])))
					kRow := sc.kChunk[i*headKDim : (i+1)*headKDim]
					for d := range headKDim {
						kDecT[d*c+i] = kRow[d] * fac
					}
				}
			}

			if !hasState {
				// First chunk starting from zero state: write directly into sc.state.
				matmulNT(inlineBackend, dot.LayoutNonTransposed, kDecT, uMat, 1, headKDim, headVDim, c, sc.state, nil)
			} else {
				deltaS := sc.deltaS[:headKDim*headVDim]
				matmulNT(inlineBackend, dot.LayoutNonTransposed, kDecT, uMat, 1, headKDim, headVDim, c, deltaS, nil)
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

	runKGroupRange := func(start, end int) {
		sc := linearAttnChunkF32ScratchPool.Get().(*linearAttnChunkF32Scratch)
		defer linearAttnChunkF32ScratchPool.Put(sc)
		sizeScratch(sc, chunkSize, needStateBuf)

		for gIdx := start; gIdx < end; gIdx++ {
			b := gIdx / numKHeads
			hk := gIdx % numKHeads

			if !multiChunk {
				// Single-chunk fast path: prepare Q, K, Q@K^T, K@K^T ONCE and share across all headRepeat V-heads!
				c := seqLen
				prepareQKBlockF32(
					sc.qChunk, sc.kChunk, qBuf, kBuf,
					b, hk, seqLen, 0, c, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scaleF32, conv,
				)
				matmulT(inlineBackend, dot.LayoutTransposed, sc.qChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawQK[:c*c], nil)
				if hasBeta {
					matmulT(inlineBackend, dot.LayoutTransposed, sc.kChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawKK[:c*c], nil)
				}
				for r := range headRepeat {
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
					ok := processVHeadChunk(
						sc, b, h, 0, c,
						true, true, initStateBuf != nil, stateBuf != nil,
					)
					if !ok {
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

			// Multi-chunk path: if headRepeat > 1, we still share Q/K/QK/KK per chunk across
			// V-heads by keeping per-V-head state if headRepeat is small, OR looping V-head outer.
			// Looping chunk outer with headRepeat states keeps Q/K/QK/KK computed only once per chunk!
			// For headRepeat <= 4 (Qwen3.5 uses headRepeat=2), store per-r states cleanly;
			// otherwise iterate V-head outer to bound scratch memory.
			if headRepeat <= 4 {
				var states [4][]float32
				var failed [4]bool
				for r := range headRepeat {
					var h int
					if data.tiledKVHeads {
						h = r*numKHeads + hk
					} else {
						h = hk*headRepeat + r
					}
					// Reuse pooled state slices inside sc for zero allocations.
					if r == 0 {
						states[0] = sc.state
					} else {
						sc.extraStates[r-1] = growF32(sc.extraStates[r-1], headKDim*headVDim)
						states[r] = sc.extraStates[r-1]
					}
					if initStateBuf != nil {
						base := (b*numVHeads + h) * headKDim * headVDim
						copyBufSliceToF32(states[r], initStateBuf, base, headKDim*headVDim, conv)
					}
				}
				savedState0 := sc.state
				for tStart := 0; tStart < seqLen; tStart += chunkSize {
					c := min(chunkSize, seqLen-tStart)
					isFirst := tStart == 0
					isLast := tStart+c == seqLen
					prepareQKBlockF32(
						sc.qChunk, sc.kChunk, qBuf, kBuf,
						b, hk, seqLen, tStart, c, numKHeads, headKDim,
						isBSHD, data.useQKL2Norm, scaleF32, conv,
					)
					matmulT(inlineBackend, dot.LayoutTransposed, sc.qChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawQK[:c*c], nil)
					if hasBeta {
						matmulT(inlineBackend, dot.LayoutTransposed, sc.kChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawKK[:c*c], nil)
					}
					hasState := !isFirst || initStateBuf != nil
					needNext := !isLast || stateBuf != nil
					for r := range headRepeat {
						if failed[r] {
							continue
						}
						var h int
						if data.tiledKVHeads {
							h = r*numKHeads + hk
						} else {
							h = hk*headRepeat + r
						}
						sc.state = states[r]
						if !processVHeadChunk(sc, b, h, tStart, c, isFirst, isLast, hasState, needNext) {
							failed[r] = true
						}
					}
				}
				sc.state = savedState0
				for r := range headRepeat {
					var h int
					if data.tiledKVHeads {
						h = r*numKHeads + hk
					} else {
						h = hk*headRepeat + r
					}
					if failed[r] {
						fallbackSingleHead(b, h, hk)
						continue
					}
					if stateOutFlat != nil {
						base := (b*numVHeads + h) * headKDim * headVDim
						copy(stateOutFlat[base:base+headKDim*headVDim], states[r])
					}
				}
			} else {
				for r := range headRepeat {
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
					ok := true
					for tStart := 0; tStart < seqLen; tStart += chunkSize {
						c := min(chunkSize, seqLen-tStart)
						isFirst := tStart == 0
						isLast := tStart+c == seqLen
						prepareQKBlockF32(
							sc.qChunk, sc.kChunk, qBuf, kBuf,
							b, hk, seqLen, tStart, c, numKHeads, headKDim,
							isBSHD, data.useQKL2Norm, scaleF32, conv,
						)
						matmulT(inlineBackend, dot.LayoutTransposed, sc.qChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawQK[:c*c], nil)
						if hasBeta {
							matmulT(inlineBackend, dot.LayoutTransposed, sc.kChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawKK[:c*c], nil)
						}
						if !processVHeadChunk(sc, b, h, tStart, c, isFirst, isLast, !isFirst || initStateBuf != nil, !isLast || stateBuf != nil) {
							ok = false
							break
						}
					}
					if !ok {
						fallbackSingleHead(b, h, hk)
						continue
					}
					if stateOutFlat != nil {
						base := (b*numVHeads + h) * headKDim * headVDim
						copy(stateOutFlat[base:base+headKDim*headVDim], sc.state)
					}
				}
			}
		}
	}

	runHeadRange := func(start, end int) {
		sc := linearAttnChunkF32ScratchPool.Get().(*linearAttnChunkF32Scratch)
		defer linearAttnChunkF32ScratchPool.Put(sc)
		sizeScratch(sc, chunkSize, needStateBuf)

		for bh := start; bh < end; bh++ {
			b := bh / numVHeads
			h := bh % numVHeads
			hk := h / headRepeat
			if data.tiledKVHeads {
				hk = h % numKHeads
			}
			if initStateBuf != nil {
				base := (b*numVHeads + h) * headKDim * headVDim
				copyBufSliceToF32(sc.state, initStateBuf, base, headKDim*headVDim, conv)
			}
			ok := true
			for tStart := 0; tStart < seqLen; tStart += chunkSize {
				c := min(chunkSize, seqLen-tStart)
				isFirst := tStart == 0
				isLast := tStart+c == seqLen
				prepareQKBlockF32(
					sc.qChunk, sc.kChunk, qBuf, kBuf,
					b, hk, seqLen, tStart, c, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scaleF32, conv,
				)
				matmulT(inlineBackend, dot.LayoutTransposed, sc.qChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawQK[:c*c], nil)
				if hasBeta {
					matmulT(inlineBackend, dot.LayoutTransposed, sc.kChunk[:c*headKDim], sc.kChunk[:c*headKDim], 1, c, c, headKDim, sc.rawKK[:c*c], nil)
				}
				if !processVHeadChunk(sc, b, h, tStart, c, isFirst, isLast, !isFirst || initStateBuf != nil, !isLast || stateBuf != nil) {
					ok = false
					break
				}
			}
			if !ok {
				fallbackSingleHead(b, h, hk)
				continue
			}
			if stateOutFlat != nil {
				base := (b*numVHeads + h) * headKDim * headVDim
				copy(stateOutFlat[base:base+headKDim*headVDim], sc.state)
			}
		}
	}

	if groupByKHead {
		if totalKGroups > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalKGroups, 1, runKGroupRange)
		} else {
			runKGroupRange(0, totalKGroups)
		}
	} else {
		if totalHeads > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalHeads, 1, runHeadRange)
		} else {
			runHeadRange(0, totalHeads)
		}
	}
	return true
}
