// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

const preQuantPanelMaxSubBlockK = 256

// linearPreQuantPanelSpec reports whether a pre-quantized (hasXQuant == true) QuantLinear
// FusedQuantizedDense node can execute via the cached K4-interleaved QuantizedPanelUint8F32
// VNNI/AVX2/NEON/SME integer GEMM microkernel, returning the sub-block size kBlock along K.
func linearPreQuantPanelSpec(data *nodeFusedQuantizedDense) (kBlock int, ok bool) {
	if data == nil || data.weightScheme != compute.QuantLinear || !data.hasXQuant {
		return 0, false
	}
	K, N := data.info.K, data.info.N
	if K <= 0 || N <= 0 {
		return 0, false
	}
	switch data.weightDType {
	case dtypes.Int8, dtypes.Uint8, dtypes.Int4, dtypes.Uint4, dtypes.Int2, dtypes.Uint2:
	default:
		return 0, false
	}
	// Float zero-points are not supported by pre-quantized integer matmul;
	// check integer scale/ZP K-block alignment.
	isIO := data.weightLayout == compute.DenseLayoutInputOutputs
	xScaleKB := data.info.XScaleLayout.ColBlockSize
	xZPKB := K
	if data.hasXZP {
		xZPKB = data.info.XZeroPointLayout.ColBlockSize
	}
	wScaleKB := data.info.WeightScaleLayout.ColBlockSize
	if isIO {
		wScaleKB = data.info.WeightScaleLayout.RowBlockSize
	}
	wZPKB := K
	if data.hasWZP {
		if isIO {
			wZPKB = data.info.WeightZeroPointLayout.RowBlockSize
		} else {
			wZPKB = data.info.WeightZeroPointLayout.ColBlockSize
		}
	}

	baseKB := min(xScaleKB, min(xZPKB, min(wScaleKB, wZPKB)))
	if baseKB <= 0 {
		return 0, false
	}
	aligned := func(kb int) bool {
		return kb >= K || kb%baseKB == 0
	}
	if !aligned(xScaleKB) || !aligned(xZPKB) || !aligned(wScaleKB) || !aligned(wZPKB) {
		return 0, false
	}

	if baseKB >= K {
		if K <= 512 {
			return K, true
		}
		return preQuantPanelMaxSubBlockK, true
	}
	return baseKB, true
}

func canCacheQuantLinearPreQuantPanel(data *nodeFusedQuantizedDense) bool {
	_, ok := linearPreQuantPanelSpec(data)
	return ok
}

// preQuantPanelTotalBytes returns the byte size of the combined cached payload:
// [panelBytes (64B aligned)][numSubBlocks * N * 4 bytes of float32 colSums].
func preQuantPanelTotalBytes(K, N, kBlock int) (panelBytes, totalBytes int) {
	numSubBlocks := (K + kBlock - 1) / kBlock
	bPad := (kBlock + 3) &^ 3
	quads := bPad / 4
	stripBytes := gobackend.QuantizedPanelStripBytes(gobackend.QuantizedPanelUint8F32, numSubBlocks, quads)
	totalStrips := (N + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
	panelBytes = totalStrips * stripBytes
	totalBytes = panelBytes + numSubBlocks*N*4
	return panelBytes, totalBytes
}

// computeQuantLinearPanelColSums computes the per-sub-block dequantized weight column sums
// C_w[b*chunkCols + col] = sum_{k in block b} (dw[col] * u_w(k, col) + mw[col])
// directly from an unpacked QuantizedPanelUint8F32 panel chunk.
func computeQuantLinearPanelColSums(
	panel []uint8,
	K, chunkCols, kBlock, quadsPerSubBlk, numSubBlocks int,
	colSums []float32,
) {
	subBlkBytes := QuantizedPanelStripSubBlockBytes(quadsPerSubBlk)
	stripBytes := numSubBlocks * subBlkBytes
	numStrips := (chunkCols + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
	dwOff := quadsPerSubBlk * 64
	mwOff := dwOff + 64

	for s := range numStrips {
		colOff := s * QuantizedPanelStripCols
		validCols := min(QuantizedPanelStripCols, chunkCols-colOff)
		strip := panel[s*stripBytes : (s+1)*stripBytes]
		for b := range numSubBlocks {
			k0 := b * kBlock
			kLen := min(kBlock, K-k0)
			sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
			dw := unsafe.Slice((*float32)(unsafe.Pointer(&sb[dwOff])), QuantizedPanelStripCols)
			mw := unsafe.Slice((*float32)(unsafe.Pointer(&sb[mwOff])), QuantizedPanelStripCols)
			dstRow := colSums[b*chunkCols+colOff : b*chunkCols+colOff+validCols]
			for c := range validCols {
				var sumU int32
				for q := range quadsPerSubBlk {
					base := q*64 + 4*c
					sumU += int32(sb[base]) + int32(sb[base+1]) + int32(sb[base+2]) + int32(sb[base+3])
				}
				dstRow[c] = float32(sumU)*dw[c] + float32(kLen)*mw[c]
			}
		}
	}
}

// preparePreQuantInt8PanelRows converts pre-quantized Uint8/Int8 activations x [M, K] into
// canonical signed int8 Qx [M, kPadded] (shifting Uint8 via x ^ 0x80 so x_u8 - xZP = qx + (128 - xZP))
// and populates DxPairs [M, numSubBlocks*2] with {xScale, xScale * sum(qx)}.
func preparePreQuantInt8PanelRows(
	backend *gobackend.Backend,
	xBuf *gobackend.Buffer,
	xScales []float32,
	xSLayout interface{ Index(row, col int) int },
	qx []int8,
	dxPairs []float32,
	M, K, kBlock, kPadded, numSubBlocks int,
) {
	bPad := (kBlock + 3) &^ 3
	xIsUint8 := xBuf.RawShape.DType == dtypes.Uint8
	var xU8 []uint8
	var xI8 []int8
	if xIsUint8 {
		xU8 = xBuf.Flat.([]uint8)
	} else {
		xI8 = xBuf.Flat.([]int8)
	}

	runRows := func(mStart, mEnd int) {
		for m := mStart; m < mEnd; m++ {
			qRow := qx[m*kPadded : (m+1)*kPadded]
			dRow := dxPairs[m*numSubBlocks*2 : (m+1)*numSubBlocks*2]
			xRowBase := m * K
			for kb := range numSubBlocks {
				k0 := kb * kBlock
				k1 := min(k0+kBlock, K)
				kLen := k1 - k0
				dst := qRow[kb*bPad : (kb+1)*bPad]
				var sumQ int32
				if xIsUint8 {
					src := xU8[xRowBase+k0 : xRowBase+k1]
					i := 0
					for ; i+4 <= kLen; i += 4 {
						q0 := int8(src[i] ^ 0x80)
						q1 := int8(src[i+1] ^ 0x80)
						q2 := int8(src[i+2] ^ 0x80)
						q3 := int8(src[i+3] ^ 0x80)
						dst[i] = q0
						dst[i+1] = q1
						dst[i+2] = q2
						dst[i+3] = q3
						sumQ += int32(q0) + int32(q1) + int32(q2) + int32(q3)
					}
					for ; i < kLen; i++ {
						q := int8(src[i] ^ 0x80)
						dst[i] = q
						sumQ += int32(q)
					}
				} else {
					src := xI8[xRowBase+k0 : xRowBase+k1]
					copy(dst[:kLen], src)
					i := 0
					for ; i+4 <= kLen; i += 4 {
						sumQ += int32(src[i]) + int32(src[i+1]) + int32(src[i+2]) + int32(src[i+3])
					}
					for ; i < kLen; i++ {
						sumQ += int32(src[i])
					}
				}
				if kLen < bPad {
					clear(dst[kLen:])
				}
				xSc := xScales[xSLayout.Index(m, k0)]
				dRow[2*kb] = xSc
				dRow[2*kb+1] = xSc * float32(sumQ)
			}
		}
	}

	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		M*K >= quantizedDenseMinParallelizeChunk && M > 1 {
		backend.Scheduler.ParallelizeChunks(M, 1, runRows)
		return
	}
	runRows(0, M)
}

// execQuantizedDenseLinearPanelPreQuant executes pre-quantized QuantLinear (XQuantization != nil)
// via the unified K4-interleaved QuantizedPanelUint8F32 VNNI/AVX2/NEON/SME integer GEMM.
//
// Mathematical identity (exact for all Uint8/Int8 activations and weights):
//
//	x_q - z_x = q_x + delta_x,  where q_x = x_q^0x80 (Uint8, delta_x = 128 - z_x) or x_q (Int8, delta_x = -z_x)
//	sum_k s_x*(x_q - z_x) * W(k, n) = PanelGEMM(q_x, s_x, W) + sum_b (s_x(m, b) * delta_x(m, b) * C_w(b, n))
//
// When xScale and xZP are scalar (standard ONNX DynamicQuantizeLinear / QLinearMatMul), the
// weight-column-sum correction folds directly into cfg.Bias so no extra output pass is needed and
// in-tile activation (e.g. GELU) runs fused in L1 cache.
func execQuantizedDenseLinearPanelPreQuant(
	backend *gobackend.Backend,
	data *nodeFusedQuantizedDense,
	in unpackedQDInputs,
	M, K, N int,
	outF32 []float32,
	inTileAct activations.KernelFn[float32],
) (handled bool, appliedAct bool, err error) {
	if M < quantizedPanelMinM || K == 0 || N == 0 {
		return false, false, nil
	}
	xDT := in.x.RawShape.DType
	if xDT != dtypes.Uint8 && xDT != dtypes.Int8 {
		return false, false, nil
	}
	kBlock, ok := linearPreQuantPanelSpec(data)
	if !ok {
		return false, false, nil
	}

	xScales, releaseXScale, err := resolveCachedFloat32Slice(backend, in.xScale, data.xScaleConstantData)
	if err != nil {
		return false, false, err
	}
	defer releaseXScale()

	var xZPs []int32
	if in.xZP != nil || data.xZPConstantData != nil {
		var releaseXZP func()
		xZPs, releaseXZP, err = resolveCachedZeroPointInt32Slice(backend, in.xZP, data.xZPConstantData)
		if err != nil {
			return false, false, err
		}
		defer releaseXZP()
	}

	var biasI32 []int32
	var biasF32 []float32
	if in.bias != nil || data.biasConstantData != nil {
		if in.bias != nil && in.bias.RawShape.DType == dtypes.Int32 {
			biasI32 = in.bias.Flat.([]int32)
		} else {
			var releaseBias func()
			biasF32, releaseBias, err = resolveCachedFloat32Slice(backend, in.bias, data.biasConstantData)
			if err != nil {
				return false, false, err
			}
			defer releaseBias()
		}
	}

	wSLayout := data.info.WeightScaleLayout
	wZPLayout := data.info.WeightZeroPointLayout
	xSLayout := data.info.XScaleLayout
	xZPLayout := data.info.XZeroPointLayout
	isIO := data.weightLayout == compute.DenseLayoutInputOutputs

	numSubBlocks := (K + kBlock - 1) / kBlock
	bPad := (kBlock + 3) &^ 3
	quadsPerSubBlk := bPad / 4
	kPadded := numSubBlocks * bPad
	panelFmt := gobackend.QuantizedPanelUint8F32
	stripBytes := gobackend.QuantizedPanelStripBytes(panelFmt, numSubBlocks, quadsPerSubBlk)
	wideUnsigned := data.weightDType == dtypes.Int8 || data.weightDType == dtypes.Uint8
	xShift := int32(0)
	if xDT == dtypes.Uint8 {
		xShift = 128
	}

	// Prepare signed int8 Qx [M, kPadded] and DxPairs [M, numSubBlocks*2].
	qxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Int8, M*kPadded))
	if err != nil {
		return false, false, err
	}
	defer backend.PutBuffer(qxBuf)
	dxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, M*numSubBlocks*2))
	if err != nil {
		return false, false, err
	}
	defer backend.PutBuffer(dxBuf)
	qx := qxBuf.Flat.([]int8)
	dxPairs := dxBuf.Flat.([]float32)

	preparePreQuantInt8PanelRows(backend, in.x, xScales, xSLayout, qx, dxPairs, M, K, kBlock, kPadded, numSubBlocks)

	// Check whether xScale and xZP are scalar across all (M, K) so correction folds into cfg.Bias.
	scalarXScale := xSLayout.Kind == shapeinference.ActParamPerTensor
	scalarXZP := !data.hasXZP || xZPLayout.Kind == shapeinference.ActParamPerTensor
	canFoldIntoBias := scalarXScale && scalarXZP

	// Resolve wScales if biasI32 needs them at runtime (or if weights are not cached).
	var wScalesForBias []float32
	if biasI32 != nil {
		var releaseWS func()
		wScalesForBias, releaseWS, err = resolveCachedFloat32Slice(backend, in.wScale, data.wScaleConstantData)
		if err != nil {
			return false, false, err
		}
		defer releaseWS()
	}

	applyChunk := func(panel []uint8, colSums []float32, nStart, chunkCols int) (bool, error) {
		if canFoldIntoBias {
			xSc := xScales[0]
			deltaX := xShift
			if xZPs != nil {
				deltaX -= xZPs[0]
			}
			corrFactor := xSc * float32(deltaX)

			// Build effective per-column bias [chunkCols] = bias + corrFactor * sum_b colSums[b, c].
			var stackBias [1024]float32
			var effBias []float32
			var effBiasBuf *gobackend.Buffer
			if chunkCols <= len(stackBias) {
				effBias = stackBias[:chunkCols]
			} else {
				effBiasBuf, err = backend.GetBuffer(shapes.Make(dtypes.Float32, chunkCols))
				if err != nil {
					return false, err
				}
				defer backend.PutBuffer(effBiasBuf)
				effBias = effBiasBuf.Flat.([]float32)
			}

			if biasF32 != nil {
				copy(effBias, biasF32[nStart:nStart+chunkCols])
			} else {
				clear(effBias)
			}
			if biasI32 != nil {
				for c := range chunkCols {
					n := nStart + c
					var wSc float32
					if isIO {
						wSc = wScalesForBias[wSLayout.Index(0, n)]
					} else {
						wSc = wScalesForBias[wSLayout.Index(n, 0)]
					}
					effBias[c] += float32(biasI32[n]) * (xSc * wSc)
				}
			}
			if corrFactor != 0 {
				if numSubBlocks == 1 {
					for c := range chunkCols {
						effBias[c] += corrFactor * colSums[c]
					}
				} else {
					for b := range numSubBlocks {
						row := colSums[b*chunkCols : (b+1)*chunkCols]
						for c := range chunkCols {
							effBias[c] += corrFactor * row[c]
						}
					}
				}
			}

			cfg := QuantizedPanelGEMMConfig{
				Backend:        backend,
				Qx:             qx,
				DxPairs:        dxPairs,
				Panel:          panel,
				Bias:           effBias,
				Out:            outF32,
				M:              M,
				N:              N,
				NStart:         nStart,
				ChunkCols:      chunkCols,
				KPadded:        kPadded,
				NumSubBlocks:   numSubBlocks,
				QuadsPerSubBlk: quadsPerSubBlk,
				Format:         panelFmt,
				WideUnsigned:   wideUnsigned,
				ActFn:          inTileAct,
			}
			dispatchQuantizedPanelGEMM(&cfg)
			return inTileAct != nil, nil
		}

		// Non-scalar xScale or xZP (per-row or per-block): run PanelGEMM then apply row-wise
		// zero-point correction + optional biasI32.
		var chunkBias []float32
		if biasF32 != nil {
			chunkBias = biasF32[nStart : nStart+chunkCols]
		}
		cfg := QuantizedPanelGEMMConfig{
			Backend:        backend,
			Qx:             qx,
			DxPairs:        dxPairs,
			Panel:          panel,
			Bias:           chunkBias,
			Out:            outF32,
			M:              M,
			N:              N,
			NStart:         nStart,
			ChunkCols:      chunkCols,
			KPadded:        kPadded,
			NumSubBlocks:   numSubBlocks,
			QuadsPerSubBlk: quadsPerSubBlk,
			Format:         panelFmt,
			WideUnsigned:   wideUnsigned,
			ActFn:          nil,
		}
		dispatchQuantizedPanelGEMM(&cfg)

		applyRows := func(mStart, mEnd int) {
			for m := mStart; m < mEnd; m++ {
				outRow := outF32[m*N+nStart : m*N+nStart+chunkCols]
				for b := range numSubBlocks {
					k0 := b * kBlock
					xSc := xScales[xSLayout.Index(m, k0)]
					deltaX := xShift
					if xZPs != nil {
						deltaX -= xZPs[xZPLayout.Index(m, k0)]
					}
					corrFactor := xSc * float32(deltaX)
					if corrFactor != 0 {
						csRow := colSums[b*chunkCols : (b+1)*chunkCols]
						for c := range chunkCols {
							outRow[c] += corrFactor * csRow[c]
						}
					}
				}
				if biasI32 != nil {
					xSc0 := xScales[xSLayout.Index(m, 0)]
					for c := range chunkCols {
						n := nStart + c
						var wSc float32
						if isIO {
							wSc = wScalesForBias[wSLayout.Index(0, n)]
						} else {
							wSc = wScalesForBias[wSLayout.Index(n, 0)]
						}
						outRow[c] += float32(biasI32[n]) * (xSc0 * wSc)
					}
				}
			}
		}
		if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
			M*chunkCols >= quantizedDenseMinParallelizeChunk && M > 1 {
			backend.Scheduler.ParallelizeChunks(M, 1, applyRows)
		} else {
			applyRows(0, M)
		}
		return false, nil
	}

	// Fast cached constant weight panel + colSums path.
	if data.wConstantData != nil {
		panelBytes, totalBytes := preQuantPanelTotalBytes(K, N, kBlock)
		var buildErr error
		cached := gobackend.GetOrSetCachedForm(data.wConstantData, func() []uint8 {
			wScales, releaseWScale, sErr := bufferToFloat32Slice(backend, in.wScale)
			if sErr != nil {
				buildErr = sErr
				return nil
			}
			defer releaseWScale()
			var wZPF32 []float32
			if in.wZP != nil {
				var releaseZP func()
				wZPF32, releaseZP, buildErr = bufferToZeroPointFloat32Slice(backend, in.wZP)
				if buildErr != nil {
					return nil
				}
				defer releaseZP()
			}
			buf := backend.AllocConstantBytes(data.wConstantData, totalBytes)
			panel := buf[:panelBytes]
			unpackQuantLinearStrips(
				backend, in.weight, data.weightDType, isIO, wScales, wZPF32, wSLayout, wZPLayout,
				K, N, 0, N, kBlock, quadsPerSubBlk, numSubBlocks, panelFmt, panel,
			)
			colSums := unsafe.Slice((*float32)(unsafe.Pointer(&buf[panelBytes])), numSubBlocks*N)
			computeQuantLinearPanelColSums(panel, K, N, kBlock, quadsPerSubBlk, numSubBlocks, colSums)
			return buf
		})
		if buildErr != nil {
			return false, false, buildErr
		}
		if cached != nil {
			data.markBakedWeightSupportConstants()
		}
		panel := cached[:panelBytes]
		colSums := unsafe.Slice((*float32)(unsafe.Pointer(&cached[panelBytes])), numSubBlocks*N)
		applied, applyErr := applyChunk(panel, colSums, 0, N)
		return true, applied, applyErr
	}

	// Uncached / non-constant weights: stream in L2-sized column chunks.
	wScales, releaseWScale, err := resolveCachedFloat32Slice(backend, in.wScale, data.wScaleConstantData)
	if err != nil {
		return false, false, err
	}
	defer releaseWScale()

	var wZPF32 []float32
	if in.wZP != nil || data.wZPConstantData != nil {
		var releaseZP func()
		wZPF32, releaseZP, err = resolveCachedZeroPointFloat32Slice(backend, in.wZP, data.wZPConstantData)
		if err != nil {
			return false, false, err
		}
		defer releaseZP()
	}

	colChunk := selectQuantizedPanelColChunk(N, stripBytes)
	maxStrips := (colChunk + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols

	panelBuf, err := backend.GetBuffer(shapes.Make(dtypes.Uint8, maxStrips*stripBytes))
	if err != nil {
		return false, false, err
	}
	defer backend.PutBuffer(panelBuf)
	panel := panelBuf.Flat.([]uint8)

	colSumsBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, numSubBlocks*colChunk))
	if err != nil {
		return false, false, err
	}
	defer backend.PutBuffer(colSumsBuf)
	colSums := colSumsBuf.Flat.([]float32)

	allApplied := canFoldIntoBias && inTileAct != nil
	for nStart := 0; nStart < N; nStart += colChunk {
		chunkCols := min(colChunk, N-nStart)
		numStrips := (chunkCols + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
		chunkPanel := panel[:numStrips*stripBytes]
		unpackQuantLinearStrips(
			backend, in.weight, data.weightDType, isIO, wScales, wZPF32, wSLayout, wZPLayout,
			K, N, nStart, chunkCols, kBlock, quadsPerSubBlk, numSubBlocks, panelFmt,
			chunkPanel,
		)
		chunkColSums := colSums[:numSubBlocks*chunkCols]
		computeQuantLinearPanelColSums(chunkPanel, K, chunkCols, kBlock, quadsPerSubBlk, numSubBlocks, chunkColSums)
		applied, applyErr := applyChunk(chunkPanel, chunkColSums, nStart, chunkCols)
		if applyErr != nil {
			return false, false, applyErr
		}
		allApplied = allApplied && applied
	}
	return true, allApplied, nil
}
