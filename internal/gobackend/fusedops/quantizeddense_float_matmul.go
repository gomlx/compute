// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"runtime"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
)

// defaultQuantizedFloatMaxScratchFloats caps temporary pooled float32 weight dequantization
// and chunked output buffers to 1M float32 elements (4 MiB) when go:quantized_cache is off.
// This bounds peak RSS overhead for multi-billion-parameter weight matrices while allowing
// standard layers (N*K <= 1,048,576, e.g. 1536x384 or 1024x1024) to execute in a single
// zero-copy matmul.ExecuteWithEpilogue call.
const defaultQuantizedFloatMaxScratchFloats = 1024 * 1024

// quantizedFloatChunkSize computes a column/row chunk size in [1, totalCols] such that
// chunkCols * rowLen <= maxScratchFloats, aligned down to a multiple of 32 when >= 32
// so AVX-512 / AVX2 GEMM kernels avoid edge-tile output scratch buffers.
func quantizedFloatChunkSize(totalCols, rowLen, maxScratchFloats int) int {
	if maxScratchFloats <= 0 {
		maxScratchFloats = defaultQuantizedFloatMaxScratchFloats
	}
	if totalCols <= 0 || totalCols*rowLen <= maxScratchFloats {
		return totalCols
	}
	maxCols := max(1, maxScratchFloats/max(1, rowLen))
	if maxCols >= 32 {
		maxCols &^= 31
	}
	return min(totalCols, maxCols)
}

func buildQuantizedFloatMatmulEpilogue(actCfg compute.ActivationConfig, bias []float32) (epilogue matmul.Epilogue[float32], appliedAct bool) {
	epilogue.Bias = bias
	if actCfg.Type != compute.ActivationNone && actCfg.Type != compute.ActivationSwiGLU {
		actFn, actMeta := activations.GetForConfig[float32](actCfg)
		if actFn != nil {
			epilogue.Activation = actFn
			epilogue.ActivationMinParallelChunk = actMeta.EffectiveMinParallelChunk()
			epilogue.BiasTileActivation = activations.GetBiasTileForConfig[float32](actCfg)
			epilogue.RowPostOp = activations.GetRowPostOpForConfig[float32](actCfg)
			appliedAct = true
		}
	}
	return epilogue, appliedAct
}

// execQuantizedFloatChunkedMatmul executes out = epilogue(x @ dequant(W)) by dequantizing
// column chunks [nStart, nEnd) into a bounded pooled float32 buffer and dispatching to
// matmul.ExecuteWithEpilogue (AVX-512 / AVX2 / NEON / NoSIMD).
//
// When dotNodeData != nil (go:quantized_cache enabled on constant weights), the full weight
// matrix is dequantized once on cold start so matmul caches pre-packed RHS GEMM panels in
// dotNodeData.RHSConstantData, and subsequent calls skip dequantization completely.
func execQuantizedFloatChunkedMatmul(
	backend *gobackend.Backend,
	layout dot.Layout,
	xF32, biasF32, outF32 []float32,
	M, K, N int,
	actCfg compute.ActivationConfig,
	dotNodeData *dot.NodeData,
	maxScratchFloats int,
	dequantChunkFn func(nStart, nEnd int, dst []float32),
) (bool, error) {
	if M <= 0 || K <= 0 || N <= 0 {
		return false, nil
	}

	// Fast cached path (go:quantized_cache enabled on constant weights):
	// Once matmul has cached the packed RHS panels, pass rhs = nil directly.
	if dotNodeData != nil && dotNodeData.RHSConstantData != nil {
		epilogue, appliedAct := buildQuantizedFloatMatmulEpilogue(actCfg, biasF32)
		if dotNodeData.RHSConstantData.CachedForm() != nil {
			if err := matmul.ExecuteWithEpilogue(
				backend, layout, xF32, nil,
				1, M, N, K,
				outF32, epilogue, dotNodeData,
			); err != nil {
				return false, err
			}
			return appliedAct, nil
		}

		wDeqBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, N*K))
		if err != nil {
			return false, err
		}
		defer backend.PutBuffer(wDeqBuf)
		wDeq := wDeqBuf.Flat.([]float32)[:N*K]
		dequantChunkFn(0, N, wDeq)

		if err := matmul.ExecuteWithEpilogue(
			backend, layout, xF32, wDeq,
			1, M, N, K,
			outF32, epilogue, dotNodeData,
		); err != nil {
			return false, err
		}
		return appliedAct, nil
	}

	chunkN := quantizedFloatChunkSize(N, K, maxScratchFloats)

	// Single-chunk fast path (N * K <= maxScratchFloats): zero output copy, inline tile epilogue.
	if chunkN >= N {
		wDeqBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, N*K))
		if err != nil {
			return false, err
		}
		defer backend.PutBuffer(wDeqBuf)
		wDeq := wDeqBuf.Flat.([]float32)[:N*K]
		dequantChunkFn(0, N, wDeq)

		epilogue, appliedAct := buildQuantizedFloatMatmulEpilogue(actCfg, biasF32)
		if err := matmul.ExecuteWithEpilogue(
			backend, layout, xF32, wDeq,
			1, M, N, K,
			outF32, epilogue,
		); err != nil {
			return false, err
		}
		return appliedAct, nil
	}

	// Multi-chunk path (N * K > maxScratchFloats): reuse bounded pooled wDeqBuf and chunkOutBuf.
	wDeqBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, chunkN*K))
	if err != nil {
		return false, err
	}
	defer backend.PutBuffer(wDeqBuf)
	wDeqFull := wDeqBuf.Flat.([]float32)

	if maxScratchFloats <= 0 {
		maxScratchFloats = defaultQuantizedFloatMaxScratchFloats
	}

	var chunkOutBuf *gobackend.Buffer
	var chunkOutFull []float32
	mChunk := 1
	if M > 1 {
		mChunk = quantizedFloatChunkSize(M, chunkN, maxScratchFloats)
		chunkOutBuf, err = backend.GetBuffer(shapes.Make(dtypes.Float32, mChunk*chunkN))
		if err != nil {
			return false, err
		}
		defer backend.PutBuffer(chunkOutBuf)
		chunkOutFull = chunkOutBuf.Flat.([]float32)
	}

	var appliedAct bool
	for nStart := 0; nStart < N; nStart += chunkN {
		nEnd := min(nStart+chunkN, N)
		nLen := nEnd - nStart
		wDeq := wDeqFull[:nLen*K]
		dequantChunkFn(nStart, nEnd, wDeq)

		var chunkBias []float32
		if biasF32 != nil {
			chunkBias = biasF32[nStart:nEnd]
		}
		chunkEpilogue, chunkApplied := buildQuantizedFloatMatmulEpilogue(actCfg, chunkBias)
		appliedAct = chunkApplied

		if M == 1 {
			if err := matmul.ExecuteWithEpilogue(
				backend, layout, xF32, wDeq,
				1, 1, nLen, K,
				outF32[nStart:nEnd], chunkEpilogue,
			); err != nil {
				return false, err
			}
			continue
		}

		for mStart := 0; mStart < M; mStart += mChunk {
			mEnd := min(mStart+mChunk, M)
			mLen := mEnd - mStart
			chunkOut := chunkOutFull[:mLen*nLen]
			if err := matmul.ExecuteWithEpilogue(
				backend, layout, xF32[mStart*K:mEnd*K], wDeq,
				1, mLen, nLen, K,
				chunkOut, chunkEpilogue,
			); err != nil {
				return false, err
			}
			scatterContiguousColsFloat32(backend, chunkOut, outF32, mStart, mLen, N, nStart, nLen)
		}
	}
	return appliedAct, nil
}

func scatterContiguousColsFloat32(
	backend *gobackend.Backend,
	src, dst []float32,
	mStart, mLen, dstStride, colStart, colLen int,
) {
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		mLen > 1 && mLen*colLen >= 16384 {
		minRows := max(1, 16384/max(1, colLen))
		backend.Scheduler.ParallelizeChunks(mLen, minRows, func(r0, r1 int) {
			for r := r0; r < r1; r++ {
				dstOff := (mStart+r)*dstStride + colStart
				copy(dst[dstOff:dstOff+colLen], src[r*colLen:(r+1)*colLen])
			}
		})
		return
	}
	for r := range mLen {
		dstOff := (mStart+r)*dstStride + colStart
		copy(dst[dstOff:dstOff+colLen], src[r*colLen:(r+1)*colLen])
	}
}

func gatherContiguousColsFloat32(
	backend *gobackend.Backend,
	src, dst []float32,
	mStart, mLen, srcStride, colStart, colLen int,
) {
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		mLen > 1 && mLen*colLen >= 16384 {
		minRows := max(1, 16384/max(1, colLen))
		backend.Scheduler.ParallelizeChunks(mLen, minRows, func(r0, r1 int) {
			for r := r0; r < r1; r++ {
				srcOff := (mStart+r)*srcStride + colStart
				copy(dst[r*colLen:(r+1)*colLen], src[srcOff:srcOff+colLen])
			}
		})
		return
	}
	for r := range mLen {
		srcOff := (mStart+r)*srcStride + colStart
		copy(dst[r*colLen:(r+1)*colLen], src[srcOff:srcOff+colLen])
	}
}

func addSliceFloat32(backend *gobackend.Backend, dst, src []float32) {
	n := len(dst)
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && n >= 32768 {
		backend.Scheduler.ParallelizeChunks(n, 16384, func(start, end int) {
			d := dst[start:end]
			s := src[start:end]
			for i, v := range s {
				d[i] += v
			}
		})
		return
	}
	for i, v := range src {
		dst[i] += v
	}
}

// --- QuantGGML Mode A (Float Matmul) ---

func execQuantizedDenseGGMLFloatMatmul(
	backend *gobackend.Backend,
	data *nodeFusedQuantizedDense,
	xF32 []float32,
	weights []uint8,
	biasF32, outF32 []float32,
	M, K, N, bytesPerRow int,
	ggmlType compute.GGMLQuantType,
	maxScratchFloats int,
) (bool, error) {
	dequantFn, err := ggmlDequantFunc(ggmlType)
	if err != nil {
		return false, err
	}
	return execQuantizedFloatChunkedMatmul(
		backend,
		dot.LayoutTransposed,
		xF32, biasF32, outF32,
		M, K, N,
		data.activation,
		data.floatDotNodeData,
		maxScratchFloats,
		func(nStart, nEnd int, dst []float32) {
			dequantGGMLRowsChunk(backend, weights, bytesPerRow, nStart, nEnd, K, dequantFn, dst)
		},
	)
}

func dequantGGMLRowsChunk(
	backend *gobackend.Backend,
	weights []uint8,
	bytesPerRow, rStart, rEnd, rowLen int,
	dequantFn func(data []uint8, output []float32),
	dst []float32,
) {
	numRows := rEnd - rStart
	if numRows <= 0 {
		return
	}
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		numRows > 1 && numRows*rowLen >= quantizedDenseMinParallelizeChunk {
		minChunkRows := max(1, quantizedDenseMinParallelizeChunk/max(1, rowLen))
		backend.Scheduler.ParallelizeChunks(numRows, minChunkRows, func(c0, c1 int) {
			for r := c0; r < c1; r++ {
				row := rStart + r
				dequantFn(weights[row*bytesPerRow:(row+1)*bytesPerRow], dst[r*rowLen:(r+1)*rowLen])
			}
		})
		return
	}
	for r := range numRows {
		row := rStart + r
		dequantFn(weights[row*bytesPerRow:(row+1)*bytesPerRow], dst[r*rowLen:(r+1)*rowLen])
	}
}

func quantSchemeLUT(scheme compute.QuantizationScheme) *[16]float32 {
	switch scheme {
	case compute.QuantNF4:
		return &compute.NF4LookupTable
	case compute.QuantFP4:
		return &compute.FP4E2M1LookupTable
	default:
		return nil
	}
}

func resolveLUT4ScaleRaw(wScaleBuf *gobackend.Buffer, wScales []float32) (basePtr unsafe.Pointer, kind gobackend.QuantLUT4ScaleKind, elemBytes int, keepAlive any, ok bool) {
	if wScales != nil {
		if len(wScales) == 0 {
			return nil, 0, 0, nil, false
		}
		return unsafe.Pointer(unsafe.SliceData(wScales)), gobackend.QuantLUT4ScaleF32, 4, wScales, true
	}
	if wScaleBuf == nil {
		return nil, 0, 0, nil, false
	}
	switch wScaleBuf.RawShape.DType {
	case dtypes.Float32:
		s := wScaleBuf.Flat.([]float32)
		if len(s) == 0 {
			return nil, 0, 0, nil, false
		}
		return unsafe.Pointer(unsafe.SliceData(s)), gobackend.QuantLUT4ScaleF32, 4, s, true
	case dtypes.BFloat16:
		s := wScaleBuf.Flat.([]bfloat16.BFloat16)
		if len(s) == 0 {
			return nil, 0, 0, nil, false
		}
		return unsafe.Pointer(unsafe.SliceData(s)), gobackend.QuantLUT4ScaleBF16, 2, s, true
	case dtypes.Float16:
		s := wScaleBuf.Flat.([]float16.Float16)
		if len(s) == 0 {
			return nil, 0, 0, nil, false
		}
		return unsafe.Pointer(unsafe.SliceData(s)), gobackend.QuantLUT4ScaleF16, 2, s, true
	default:
		return nil, 0, 0, nil, false
	}
}

// execQuantizedDenseLUT4BitSmallMSIMD executes fused streaming 1 <= M <= 8 GEMV/SmallGEMM
// for packed 4-bit LUT weights (QuantFP4 / QuantNF4) using architecture SIMD kernels
// (AVX-512 / AVX2 / NEON). Each weight byte and scale is streamed once from DRAM/L3 with
// zero dequantization scratch buffers and inline L1-hot bias, activation, and half conversion.
func execQuantizedDenseLUT4BitSmallMSIMD(
	backend *gobackend.Backend,
	scheme compute.QuantizationScheme,
	xF32 []float32,
	wBuf, wScaleBuf *gobackend.Buffer,
	biasF32, outF32 []float32,
	M, K, N int,
	sLayout shapeinference.BlockParamLayout,
	inTileAct activations.KernelFn[float32],
	tilePostFn func(tileRow []float32, m, colStart int),
) (convertedHalf bool, ok bool) {
	ops := gobackend.GetQuantLUT4ArchOps()
	if ops == nil || ops.SmallGEMM == nil {
		return false, false
	}
	blkSize := sLayout.ColBlockSize
	if M < 1 || M > 8 || K <= 0 || N <= 0 || blkSize < 16 || blkSize%16 != 0 || K%blkSize != 0 {
		return false, false
	}
	lut := quantSchemeLUT(scheme)
	if lut == nil {
		return false, false
	}
	scaleBase, scaleKind, scaleElemBytes, scaleKeep, scaleOK := resolveLUT4ScaleRaw(wScaleBuf, nil)
	if !scaleOK {
		return false, false
	}
	wBytes := wBuf.Flat.([]uint8)
	bytesPerRow := K >> 1
	numColBlks := sLayout.NumColBlocks
	if numColBlks != K/blkSize || len(wBytes) < N*bytesPerRow || len(xF32) < M*K || len(outF32) < M*N {
		return false, false
	}
	subBlocksPerScale := blkSize >> 4
	scaleRowBytes := uintptr(numColBlks * scaleElemBytes)

	computeRows := func(n0, n1 int) {
		nRows := n1 - n0
		if nRows <= 0 {
			return
		}
		ops.SmallGEMM(
			xF32,
			wBytes[n0*bytesPerRow:n1*bytesPerRow],
			unsafe.Add(scaleBase, uintptr(n0)*scaleRowBytes),
			lut,
			outF32[n0:],
			M, K, N, nRows, numColBlks, subBlocksPerScale,
			scaleKind,
		)
		for m := range M {
			rowSlice := outF32[m*N+n0 : m*N+n1]
			if biasF32 != nil {
				b := biasF32[n0:n1]
				for i, bv := range b {
					rowSlice[i] += bv
				}
			}
			if inTileAct != nil {
				inTileAct(rowSlice, rowSlice)
			}
			if tilePostFn != nil {
				tilePostFn(rowSlice, m, n0)
			}
		}
	}

	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		N > 1 && N*K*M >= quantizedDenseMinParallelizeChunk {
		weightBytes := N * (bytesPerRow + numColBlks*scaleElemBytes)
		maxWorkers := min(backend.Scheduler.AdjustedMaxParallelism(), backend.DRAMWorkers(weightBytes))
		if maxWorkers > 1 {
			minChunk := max(4, quantizedDenseMinParallelizeChunk/max(1, K*M))
			minChunk = (minChunk + 3) &^ 3
			backend.Scheduler.ParallelizeChunksUpTo(N, minChunk, maxWorkers, computeRows)
			runtime.KeepAlive(scaleKeep)
			return tilePostFn != nil, true
		}
	}
	computeRows(0, N)
	runtime.KeepAlive(scaleKeep)
	return tilePostFn != nil, true
}

// execQuantizedDenseLUT4BitM1 computes M=1 y[n] = act(sum_k x[k] * LUT[w[n,k]] * scale[n, k/blk] + bias[n])
// directly from packed Uint8 4-bit weights and Float32/Float16/BFloat16 scales with zero intermediate
// allocations or weight dequantization buffers.
func execQuantizedDenseLUT4BitM1(
	backend *gobackend.Backend,
	scheme compute.QuantizationScheme,
	xF32 []float32,
	wBuf, wScaleBuf *gobackend.Buffer,
	biasF32, outF32 []float32,
	K, N int,
	sLayout shapeinference.BlockParamLayout,
	inTileAct activations.KernelFn[float32],
) {
	lut := *quantSchemeLUT(scheme)
	wBytes := wBuf.Flat.([]uint8)
	bytesPerRow := K >> 1
	blkSize := sLayout.ColBlockSize
	numColBlks := sLayout.NumColBlocks
	var bf16Scales []bfloat16.BFloat16
	var f16Scales []float16.Float16
	var f32Scales []float32
	switch wScaleBuf.RawShape.DType {
	case dtypes.BFloat16:
		bf16Scales = wScaleBuf.Flat.([]bfloat16.BFloat16)
	case dtypes.Float16:
		f16Scales = wScaleBuf.Flat.([]float16.Float16)
	case dtypes.Float32:
		f32Scales = wScaleBuf.Flat.([]float32)
	}
	scaleReader := makeFloat32ElemReader(wScaleBuf)

	computeRows := func(n0, n1 int) {
		if blkSize == 16 && K > 0 && K%16 == 0 && len(xF32) >= K {
			_ = xF32[K-1]
			for n := n0; n < n1; n++ {
				wRow := wBytes[n*bytesPerRow : (n+1)*bytesPerRow]
				sRowOff := n * numColBlks
				var acc float32
				if bf16Scales != nil {
					sRow := bf16Scales[sRowOff : sRowOff+numColBlks]
					for bIdx, rawS := range sRow {
						sc := rawS.Float32()
						wb := wRow[bIdx<<3 : (bIdx<<3)+8]
						xs := xF32[bIdx<<4 : (bIdx<<4)+16]
						_ = wb[7]
						_ = xs[15]
						b0, b1, b2, b3 := wb[0], wb[1], wb[2], wb[3]
						b4, b5, b6, b7 := wb[4], wb[5], wb[6], wb[7]
						sub0 := lut[b0&0x0F]*xs[0] + lut[b0>>4]*xs[1] + lut[b1&0x0F]*xs[2] + lut[b1>>4]*xs[3]
						sub1 := lut[b2&0x0F]*xs[4] + lut[b2>>4]*xs[5] + lut[b3&0x0F]*xs[6] + lut[b3>>4]*xs[7]
						sub2 := lut[b4&0x0F]*xs[8] + lut[b4>>4]*xs[9] + lut[b5&0x0F]*xs[10] + lut[b5>>4]*xs[11]
						sub3 := lut[b6&0x0F]*xs[12] + lut[b6>>4]*xs[13] + lut[b7&0x0F]*xs[14] + lut[b7>>4]*xs[15]
						acc += ((sub0 + sub1) + (sub2 + sub3)) * sc
					}
				} else if f32Scales != nil {
					sRow := f32Scales[sRowOff : sRowOff+numColBlks]
					for bIdx, sc := range sRow {
						wb := wRow[bIdx<<3 : (bIdx<<3)+8]
						xs := xF32[bIdx<<4 : (bIdx<<4)+16]
						_ = wb[7]
						_ = xs[15]
						b0, b1, b2, b3 := wb[0], wb[1], wb[2], wb[3]
						b4, b5, b6, b7 := wb[4], wb[5], wb[6], wb[7]
						sub0 := lut[b0&0x0F]*xs[0] + lut[b0>>4]*xs[1] + lut[b1&0x0F]*xs[2] + lut[b1>>4]*xs[3]
						sub1 := lut[b2&0x0F]*xs[4] + lut[b2>>4]*xs[5] + lut[b3&0x0F]*xs[6] + lut[b3>>4]*xs[7]
						sub2 := lut[b4&0x0F]*xs[8] + lut[b4>>4]*xs[9] + lut[b5&0x0F]*xs[10] + lut[b5>>4]*xs[11]
						sub3 := lut[b6&0x0F]*xs[12] + lut[b6>>4]*xs[13] + lut[b7&0x0F]*xs[14] + lut[b7>>4]*xs[15]
						acc += ((sub0 + sub1) + (sub2 + sub3)) * sc
					}
				} else if f16Scales != nil {
					sRow := f16Scales[sRowOff : sRowOff+numColBlks]
					for bIdx, rawS := range sRow {
						sc := rawS.Float32()
						wb := wRow[bIdx<<3 : (bIdx<<3)+8]
						xs := xF32[bIdx<<4 : (bIdx<<4)+16]
						_ = wb[7]
						_ = xs[15]
						b0, b1, b2, b3 := wb[0], wb[1], wb[2], wb[3]
						b4, b5, b6, b7 := wb[4], wb[5], wb[6], wb[7]
						sub0 := lut[b0&0x0F]*xs[0] + lut[b0>>4]*xs[1] + lut[b1&0x0F]*xs[2] + lut[b1>>4]*xs[3]
						sub1 := lut[b2&0x0F]*xs[4] + lut[b2>>4]*xs[5] + lut[b3&0x0F]*xs[6] + lut[b3>>4]*xs[7]
						sub2 := lut[b4&0x0F]*xs[8] + lut[b4>>4]*xs[9] + lut[b5&0x0F]*xs[10] + lut[b5>>4]*xs[11]
						sub3 := lut[b6&0x0F]*xs[12] + lut[b6>>4]*xs[13] + lut[b7&0x0F]*xs[14] + lut[b7>>4]*xs[15]
						acc += ((sub0 + sub1) + (sub2 + sub3)) * sc
					}
				} else {
					for bIdx := range numColBlks {
						sc := scaleReader(sRowOff + bIdx)
						wb := wRow[bIdx<<3 : (bIdx<<3)+8]
						xs := xF32[bIdx<<4 : (bIdx<<4)+16]
						_ = wb[7]
						_ = xs[15]
						b0, b1, b2, b3 := wb[0], wb[1], wb[2], wb[3]
						b4, b5, b6, b7 := wb[4], wb[5], wb[6], wb[7]
						sub0 := lut[b0&0x0F]*xs[0] + lut[b0>>4]*xs[1] + lut[b1&0x0F]*xs[2] + lut[b1>>4]*xs[3]
						sub1 := lut[b2&0x0F]*xs[4] + lut[b2>>4]*xs[5] + lut[b3&0x0F]*xs[6] + lut[b3>>4]*xs[7]
						sub2 := lut[b4&0x0F]*xs[8] + lut[b4>>4]*xs[9] + lut[b5&0x0F]*xs[10] + lut[b5>>4]*xs[11]
						sub3 := lut[b6&0x0F]*xs[12] + lut[b6>>4]*xs[13] + lut[b7&0x0F]*xs[14] + lut[b7>>4]*xs[15]
						acc += ((sub0 + sub1) + (sub2 + sub3)) * sc
					}
				}
				if biasF32 != nil {
					acc += biasF32[n]
				}
				outF32[n] = acc
			}
		} else {
			for n := n0; n < n1; n++ {
				wRow := wBytes[n*bytesPerRow : (n+1)*bytesPerRow]
				sRowOff := n * numColBlks
				var acc float32
				for k0, bIdx := 0, 0; k0 < K; k0, bIdx = k0+blkSize, bIdx+1 {
					sc := scaleReader(sRowOff + bIdx)
					bEnd := min((k0+blkSize)>>1, bytesPerRow)
					var sub float32
					xOff := k0
					for bi := k0 >> 1; bi < bEnd; bi++ {
						b := wRow[bi]
						sub += lut[b&0x0F]*xF32[xOff] + lut[b>>4]*xF32[xOff+1]
						xOff += 2
					}
					acc += sub * sc
				}
				if biasF32 != nil {
					acc += biasF32[n]
				}
				outF32[n] = acc
			}
		}
		if inTileAct != nil {
			inTileAct(outF32[n0:n1], outF32[n0:n1])
		}
	}

	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		N > 1 && N*K >= quantizedDenseMinParallelizeChunk {
		minChunk := max(1, quantizedDenseMinParallelizeChunk/max(1, K))
		backend.Scheduler.ParallelizeChunks(N, minChunk, computeRows)
		return
	}
	computeRows(0, N)
}

// --- QuantLinear, QuantNF4 & QuantFP4 Mode A (Float Matmul) ---

func execQuantizedDenseLinearOrNF4FloatMatmul(
	backend *gobackend.Backend,
	data *nodeFusedQuantizedDense,
	xF32 []float32,
	wBuf, wScaleBuf *gobackend.Buffer,
	wScales, wZPF32, biasF32, outF32 []float32,
	M, K, N int,
	maxScratchFloats int,
) (bool, error) {
	sLayout := data.info.WeightScaleLayout
	zpLayout := data.info.WeightZeroPointLayout
	scheme := data.weightScheme

	if data.weightLayout == compute.DenseLayoutInputOutputs {
		// Weight is [K, N]: dequantize column chunk [0..K, nStart..nEnd] into [K, nLen]
		// and execute with dot.LayoutNonTransposed.
		return execQuantizedFloatChunkedMatmul(
			backend,
			dot.LayoutNonTransposed,
			xF32, biasF32, outF32,
			M, K, N,
			data.activation,
			data.floatDotNodeData,
			maxScratchFloats,
			func(nStart, nEnd int, dst []float32) {
				dequantLinearOrNF4ColsChunk(backend, scheme, wBuf, data.weightDType, wScales, wZPF32, K, N, nStart, nEnd, sLayout, zpLayout, dst)
			},
		)
	}

	// DenseLayoutOutputsInput: Weight is [N, K]; dequantize rows [nStart..nEnd, 0..K] into [nLen, K]
	// and execute with dot.LayoutTransposed.
	return execQuantizedFloatChunkedMatmul(
		backend,
		dot.LayoutTransposed,
		xF32, biasF32, outF32,
		M, K, N,
		data.activation,
		data.floatDotNodeData,
		maxScratchFloats,
		func(nStart, nEnd int, dst []float32) {
			dequantLinearOrNF4RowsChunk(backend, scheme, wBuf, data.weightDType, wScaleBuf, wScales, wZPF32, nStart, nEnd, K, sLayout, zpLayout, dst)
		},
	)
}

// dequantLinearOrNF4RowsChunk dequantizes contiguous rows [rStart, rEnd) of a [TotalRows, RowLen]
// QuantLinear, QuantNF4, or QuantFP4 weight tensor into dst of shape [rEnd-rStart, RowLen].
func dequantLinearOrNF4RowsChunk(
	backend *gobackend.Backend,
	scheme compute.QuantizationScheme,
	wBuf *gobackend.Buffer,
	wDT dtypes.DType,
	wScaleBuf *gobackend.Buffer,
	wScales, wZPs []float32,
	rStart, rEnd, rowLen int,
	sLayout, zpLayout shapeinference.BlockParamLayout,
	dst []float32,
) {
	numRows := rEnd - rStart
	if numRows <= 0 || rowLen <= 0 {
		return
	}
	var bf16Scales []bfloat16.BFloat16
	var scaleAt func(int) float32
	if wScales != nil {
		scaleAt = func(i int) float32 { return wScales[i] }
	} else if wScaleBuf != nil && wScaleBuf.RawShape.DType == dtypes.BFloat16 {
		bf16Scales = wScaleBuf.Flat.([]bfloat16.BFloat16)
	} else {
		scaleAt = makeFloat32ElemReader(wScaleBuf)
	}
	lut := quantSchemeLUT(scheme)
	reader := makeWeightRowReaderWithDType(wBuf, wDT, rowLen)
	colStep := sLayout.ColBlockSize
	if wZPs != nil && zpLayout.ColBlockSize < colStep {
		colStep = zpLayout.ColBlockSize
	}
	if colStep <= 0 {
		colStep = rowLen
	}
	packed4BitDirect := lut != nil && (wDT == dtypes.Uint4 || wDT == dtypes.Int4) && rowLen%2 == 0 && colStep%2 == 0

	// Fast SIMD dequantization path for packed 4-bit LUT weights (QuantFP4 / QuantNF4).
	if packed4BitDirect && wZPs == nil && sLayout.RowBlockSize == 1 &&
		colStep >= 16 && colStep%16 == 0 && rowLen%colStep == 0 {
		if ops := gobackend.GetQuantLUT4ArchOps(); ops != nil && ops.DequantRows != nil {
			if scaleBase, scaleKind, scaleElemBytes, scaleKeep, scaleOK := resolveLUT4ScaleRaw(wScaleBuf, wScales); scaleOK {
				bytesPerRow := rowLen >> 1
				numColBlks := sLayout.NumColBlocks
				if numColBlks == rowLen/colStep {
					subBlocksPerScale := colStep >> 4
					scaleRowBytes := uintptr(numColBlks * scaleElemBytes)
					simdRange := func(c0, c1 int) {
						rows := c1 - c0
						if rows <= 0 {
							return
						}
						rOff := rStart + c0
						ops.DequantRows(
							reader.u8Data[rOff*bytesPerRow:(rOff+rows)*bytesPerRow],
							unsafe.Add(scaleBase, uintptr(rOff)*scaleRowBytes),
							lut,
							dst[c0*rowLen:c1*rowLen],
							rows, rowLen, numColBlks, subBlocksPerScale,
							scaleKind,
						)
					}
					if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
						numRows > 1 && numRows*rowLen >= quantizedDenseMinParallelizeChunk {
						minChunkRows := max(1, quantizedDenseMinParallelizeChunk/max(1, rowLen))
						backend.Scheduler.ParallelizeChunks(numRows, minChunkRows, simdRange)
					} else {
						simdRange(0, numRows)
					}
					runtime.KeepAlive(scaleKeep)
					return
				}
			}
		}
	}

	dequantRange := func(c0, c1 int) {
		var scratch []int8
		if !packed4BitDirect && reader.needsScratch() {
			scratch = make([]int8, rowLen)
		}
		for r := c0; r < c1; r++ {
			row := rStart + r
			dstRow := dst[r*rowLen : (r+1)*rowLen]
			sRowOff := (row / sLayout.RowBlockSize) * sLayout.NumColBlocks
			var zpRowOff int
			if wZPs != nil {
				zpRowOff = (row / zpLayout.RowBlockSize) * zpLayout.NumColBlocks
			}

			if lut != nil {
				if packed4BitDirect {
					lutVal := *lut
					bytesPerRow := rowLen >> 1
					wRow := reader.u8Data[row*bytesPerRow : (row+1)*bytesPerRow]
					if bf16Scales != nil {
						for k0 := 0; k0 < rowLen; k0 += colStep {
							k1 := min(k0+colStep, rowLen)
							sc := bf16Scales[sRowOff+k0/sLayout.ColBlockSize].Float32()
							bStart := k0 >> 1
							bEnd := k1 >> 1
							k := k0
							for bi := bStart; bi < bEnd; bi++ {
								b := wRow[bi]
								dstRow[k] = lutVal[b&0x0F] * sc
								dstRow[k+1] = lutVal[b>>4] * sc
								k += 2
							}
						}
					} else {
						for k0 := 0; k0 < rowLen; k0 += colStep {
							k1 := min(k0+colStep, rowLen)
							sc := scaleAt(sRowOff + k0/sLayout.ColBlockSize)
							bStart := k0 >> 1
							bEnd := k1 >> 1
							k := k0
							for bi := bStart; bi < bEnd; bi++ {
								b := wRow[bi]
								dstRow[k] = lutVal[b&0x0F] * sc
								dstRow[k+1] = lutVal[b>>4] * sc
								k += 2
							}
						}
					}
					continue
				}
				if reader.isUint8 {
					wRow := reader.rowUint8(row)
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						var sc float32
						if bf16Scales != nil {
							sc = bf16Scales[sRowOff+k0/sLayout.ColBlockSize].Float32()
						} else {
							sc = scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						}
						for k := k0; k < k1; k++ {
							dstRow[k] = lut[wRow[k]&0x0F] * sc
						}
					}
				} else {
					wRow := reader.rowInt8(row, scratch)
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						var sc float32
						if bf16Scales != nil {
							sc = bf16Scales[sRowOff+k0/sLayout.ColBlockSize].Float32()
						} else {
							sc = scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						}
						for k := k0; k < k1; k++ {
							dstRow[k] = lut[uint8(wRow[k])&0x0F] * sc
						}
					}
				}
				continue
			}

			// QuantLinear: real = (float32(q) - zp) * scale
			if reader.isUint8 {
				wRow := reader.rowUint8(row)
				if wZPs != nil {
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						sc := scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						zp := wZPs[zpRowOff+k0/zpLayout.ColBlockSize]
						for k := k0; k < k1; k++ {
							dstRow[k] = (float32(wRow[k]) - zp) * sc
						}
					}
				} else {
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						sc := scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						for k := k0; k < k1; k++ {
							dstRow[k] = float32(wRow[k]) * sc
						}
					}
				}
			} else {
				wRow := reader.rowInt8(row, scratch)
				if wZPs != nil {
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						sc := scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						zp := wZPs[zpRowOff+k0/zpLayout.ColBlockSize]
						for k := k0; k < k1; k++ {
							dstRow[k] = (float32(wRow[k]) - zp) * sc
						}
					}
				} else {
					for k0 := 0; k0 < rowLen; k0 += colStep {
						k1 := min(k0+colStep, rowLen)
						sc := scaleAt(sRowOff + k0/sLayout.ColBlockSize)
						for k := k0; k < k1; k++ {
							dstRow[k] = float32(wRow[k]) * sc
						}
					}
				}
			}
		}
	}

	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		numRows > 1 && numRows*rowLen >= quantizedDenseMinParallelizeChunk {
		minChunkRows := max(1, quantizedDenseMinParallelizeChunk/max(1, rowLen))
		backend.Scheduler.ParallelizeChunks(numRows, minChunkRows, dequantRange)
		return
	}
	dequantRange(0, numRows)
}

// dequantLinearOrNF4ColsChunk dequantizes column slice [0..K, nStart..nEnd) of a [K, N]
// QuantLinear, QuantNF4, or QuantFP4 weight tensor into dst of shape [K, nEnd-nStart].
func dequantLinearOrNF4ColsChunk(
	backend *gobackend.Backend,
	scheme compute.QuantizationScheme,
	wBuf *gobackend.Buffer,
	wDT dtypes.DType,
	wScales, wZPs []float32,
	K, N, nStart, nEnd int,
	sLayout, zpLayout shapeinference.BlockParamLayout,
	dst []float32,
) {
	colLen := nEnd - nStart
	if K <= 0 || colLen <= 0 {
		return
	}
	reader := makeWeightRowReaderWithDType(wBuf, wDT, N)
	colStep := sLayout.ColBlockSize
	if wZPs != nil && zpLayout.ColBlockSize < colStep {
		colStep = zpLayout.ColBlockSize
	}
	if colStep <= 0 {
		colStep = N
	}

	dequantRange := func(k0, k1 int) {
		var scratch []int8
		if reader.needsScratch() {
			scratch = make([]int8, colLen)
		}
		for k := k0; k < k1; k++ {
			dstRow := dst[k*colLen : (k+1)*colLen]
			sRowOff := (k / sLayout.RowBlockSize) * sLayout.NumColBlocks
			var zpRowOff int
			if wZPs != nil {
				zpRowOff = (k / zpLayout.RowBlockSize) * zpLayout.NumColBlocks
			}

			if lut := quantSchemeLUT(scheme); lut != nil {
				if reader.isUint8 {
					wSpan := reader.spanUint8(k, nStart, colLen)
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = lut[wSpan[c]&0x0F] * sc
						}
					}
				} else {
					wSpan := reader.spanInt8(k, nStart, colLen, scratch)
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = lut[uint8(wSpan[c])&0x0F] * sc
						}
					}
				}
				continue
			}

			if reader.isUint8 {
				wSpan := reader.spanUint8(k, nStart, colLen)
				if wZPs != nil {
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						zp := wZPs[zpRowOff+n/zpLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = (float32(wSpan[c]) - zp) * sc
						}
					}
				} else {
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = float32(wSpan[c]) * sc
						}
					}
				}
			} else {
				wSpan := reader.spanInt8(k, nStart, colLen, scratch)
				if wZPs != nil {
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						zp := wZPs[zpRowOff+n/zpLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = (float32(wSpan[c]) - zp) * sc
						}
					}
				} else {
					for n := nStart; n < nEnd; {
						blkEnd := min(((n/colStep)+1)*colStep, nEnd)
						sc := wScales[sRowOff+n/sLayout.ColBlockSize]
						for ; n < blkEnd; n++ {
							c := n - nStart
							dstRow[c] = float32(wSpan[c]) * sc
						}
					}
				}
			}
		}
	}

	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		K > 1 && K*colLen >= quantizedDenseMinParallelizeChunk {
		minChunkRows := max(1, quantizedDenseMinParallelizeChunk/max(1, colLen))
		backend.Scheduler.ParallelizeChunks(K, minChunkRows, dequantRange)
		return
	}
	dequantRange(0, K)
}

// --- FusedQuantizedDenseVJP Chunked Float Matmul ---

// execQuantizedVJPOutputsInputMatmul computes dx [M, K] = dZ [M, N] @ dequant(W [N, K])
// using bounded pooled float32 weight chunks and matmul.ExecuteWithEpilogue.
func execQuantizedVJPOutputsInputMatmul(
	backend *gobackend.Backend,
	dZ, dx []float32,
	M, K, N int,
	maxScratchFloats int,
	dequantRowsFn func(nStart, nEnd int, dst []float32),
) error {
	if maxScratchFloats <= 0 {
		maxScratchFloats = defaultQuantizedFloatMaxScratchFloats
	}
	chunkN := quantizedFloatChunkSize(N, K, maxScratchFloats)

	// Single-chunk fast path (N * K <= maxScratchFloats): single matmul straight into dx.
	if chunkN >= N {
		wDeqBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, N*K))
		if err != nil {
			return err
		}
		defer backend.PutBuffer(wDeqBuf)
		wDeq := wDeqBuf.Flat.([]float32)[:N*K]
		dequantRowsFn(0, N, wDeq)
		return matmul.ExecuteWithEpilogue(
			backend, dot.LayoutNonTransposed,
			dZ, wDeq,
			1, M, K, N,
			dx, matmul.Epilogue[float32]{},
		)
	}

	// Multi-chunk path along N: accumulate dx[mStart:mEnd, :] += dZ[mStart:mEnd, nStart:nEnd] @ W[nStart:nEnd, :].
	wDeqBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, chunkN*K))
	if err != nil {
		return err
	}
	defer backend.PutBuffer(wDeqBuf)
	wDeqFull := wDeqBuf.Flat.([]float32)

	mChunk := quantizedFloatChunkSize(M, max(K, chunkN), maxScratchFloats)
	dzSubBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, mChunk*chunkN))
	if err != nil {
		return err
	}
	defer backend.PutBuffer(dzSubBuf)
	dzSubFull := dzSubBuf.Flat.([]float32)

	tmpDXBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, mChunk*K))
	if err != nil {
		return err
	}
	defer backend.PutBuffer(tmpDXBuf)
	tmpDXFull := tmpDXBuf.Flat.([]float32)

	for nStart := 0; nStart < N; nStart += chunkN {
		nEnd := min(nStart+chunkN, N)
		nLen := nEnd - nStart
		wDeq := wDeqFull[:nLen*K]
		dequantRowsFn(nStart, nEnd, wDeq)

		for mStart := 0; mStart < M; mStart += mChunk {
			mEnd := min(mStart+mChunk, M)
			mLen := mEnd - mStart
			dzSub := dzSubFull[:mLen*nLen]
			gatherContiguousColsFloat32(backend, dZ, dzSub, mStart, mLen, N, nStart, nLen)

			dxSlice := dx[mStart*K : mEnd*K]
			if nStart == 0 {
				if err := matmul.ExecuteWithEpilogue(
					backend, dot.LayoutNonTransposed,
					dzSub, wDeq,
					1, mLen, K, nLen,
					dxSlice, matmul.Epilogue[float32]{},
				); err != nil {
					return err
				}
			} else {
				tmpDX := tmpDXFull[:mLen*K]
				if err := matmul.ExecuteWithEpilogue(
					backend, dot.LayoutNonTransposed,
					dzSub, wDeq,
					1, mLen, K, nLen,
					tmpDX, matmul.Epilogue[float32]{},
				); err != nil {
					return err
				}
				addSliceFloat32(backend, dxSlice, tmpDX)
			}
		}
	}
	return nil
}

// execQuantizedVJPInputOutputsMatmul computes dx [M, K] = dZ [M, N] @ dequant(W [K, N])^T
// by chunking along K (producing disjoint output column slices of dx without accumulation).
func execQuantizedVJPInputOutputsMatmul(
	backend *gobackend.Backend,
	dZ, dx []float32,
	M, K, N int,
	maxScratchFloats int,
	dequantRowsFn func(kStart, kEnd int, dst []float32),
) error {
	_, err := execQuantizedFloatChunkedMatmul(
		backend,
		dot.LayoutTransposed,
		dZ, nil, dx,
		M, N, K,
		compute.ActivationConfig{Type: compute.ActivationNone},
		nil,
		maxScratchFloats,
		dequantRowsFn,
	)
	return err
}
