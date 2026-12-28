// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

// This file is both an implementaton for the "f32" tag, and the source for the following alternatives
// (you will find annotationsin the form "alt:f32" or "alt:bf16" or "alt:f32|bf16" for both)
//
// - "bf16": Implements the MatMul for BFloat16 -> Float32 dtypes.
// - "f16": Implements the MatMul for Float16 -> Float32 dtypes.

import (
	"runtime"
	"simd/archsimd"
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
	"github.com/pkg/errors"
	//alt:bf16 "github.com/gomlx/compute/dtypes/bfloat16"
	//alt:f16 "github.com/gomlx/compute/dtypes/float16"
)

// avx512LargeFloat32 implements a "packing" version of the non-SIMD matrix, and parallelizes if possible.
func avx512LargeFloat32( //alt:f32
	//alt:bf16 func avx512LargeBFloat16(
	//alt:f16 func avx512LargeFloat16(
	//alt:f64 func avx512LargeFloat64(
	backend *gobackend.Backend,
	layout dot.Layout,
	lhs, rhs []float32, //alt:f32
	//alt:bf16 lhs, rhs []bfloat16.BFloat16,
	//alt:f16 lhs, rhs []float16.Float16,
	//alt:f64 lhs, rhs []float64,
	batchSize, lhsCrossSize, rhsCrossSize, contractingSize int,
	output []float32, //alt:f32|bf16|f16
	//alt:f64 output []float64,
	nodeData *dot.NodeData,
) {
	avx512LargeWithEpilogueFloat32( //alt:f32
		//alt:bf16 avx512LargeWithEpilogueBFloat16(
		//alt:f16 avx512LargeWithEpilogueFloat16(
		//alt:f64 avx512LargeWithEpilogueFloat64(
		backend, layout, lhs, rhs,
		batchSize, lhsCrossSize, rhsCrossSize, contractingSize,
		output, nodeData,
		matmul.Epilogue[float32]{}, //alt:f32|bf16|f16
		//alt:f64 matmul.Epilogue[float64]{},
	)
}

func avx512LargeWithEpilogueFloat32( //alt:f32
	//alt:bf16 func avx512LargeWithEpilogueBFloat16(
	//alt:f16 func avx512LargeWithEpilogueFloat16(
	//alt:f64 func avx512LargeWithEpilogueFloat64(
	backend *gobackend.Backend,
	layout dot.Layout,
	lhs, rhs []float32, //alt:f32
	//alt:bf16 lhs, rhs []bfloat16.BFloat16,
	//alt:f16 lhs, rhs []float16.Float16,
	//alt:f64 lhs, rhs []float64,
	batchSize, lhsCrossSize, rhsCrossSize, contractingSize int,
	output []float32, //alt:f32|bf16|f16
	//alt:f64 output []float64,
	nodeData *dot.NodeData,
	epilogue matmul.Epilogue[float32], //alt:f32|bf16|f16
	//alt:f64 epilogue matmul.Epilogue[float64],
) {
	params := AVX512ParamsFloat32 //alt:f32
	//alt:bf16 params := AVX512ParamsBFloat16
	//alt:f16 params := AVX512ParamsFloat16
	//alt:f64 params := AVX512ParamsFloat64
	if !AVX512UseAsm {
		params.LHSL1KernelRows = 4
	}
	flops := batchSize * lhsCrossSize * rhsCrossSize * contractingSize
	minFlopsPerWorker := matmul.MinLargeMatMulFlopsPerWorker
	if nodeData != nil && (nodeData.RHSConstantData.CachedForm() != nil || nodeData.LHSConstantData.CachedForm() != nil) {
		minFlopsPerWorker = matmul.MinCachedLargeMatMulFlopsPerWorker
	}
	maxWorkers := 1
	if (nodeData == nil || !nodeData.SingleThreaded) && backend != nil && backend.Scheduler != nil {
		maxWorkers = min(
			backend.Scheduler.AdjustedMaxParallelism(),
			max(1, (flops+minFlopsPerWorker-1)/minFlopsPerWorker),
		)
		dramBoundM := lhsCrossSize == 1 //alt:f32|f16|f64
		//alt:bf16 dramBoundM := lhsCrossSize == 1 || (AVX512UseBF16 && lhsCrossSize <= 8)
		if batchSize == 1 && dramBoundM && maxWorkers > 1 {
			elemBytes := 4 //alt:f32
			//alt:bf16|f16 elemBytes := 2
			//alt:f64 elemBytes := 8
			maxWorkers = min(maxWorkers, backend.DRAMWorkers(rhsCrossSize*contractingSize*elemBytes))
		}
	}

	// Strides for each matrix in the batch.
	lhsBatchStride := lhsCrossSize * contractingSize
	rhsBatchStride := rhsCrossSize * contractingSize
	outputBatchStride := lhsCrossSize * rhsCrossSize

	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
	rhsPanelsPerBatch := numKPanels * numColPanels
	numRowPanels := (lhsCrossSize + params.LHSPanelCrossSize - 1) / params.LHSPanelCrossSize
	lhsPanelsPerBatch := numKPanels * numRowPanels

	var cachedRHSPanels, cachedLHSPanels [][]float32 //alt:f32
	//alt:bf16 var cachedRHSPanels, cachedLHSPanels [][]bfloat16.BFloat16
	//alt:f16 var cachedRHSPanels, cachedLHSPanels [][]float16.Float16
	//alt:f64 var cachedRHSPanels, cachedLHSPanels [][]float64
	if nodeData != nil {
		if nodeData.RHSConstantData != nil {
			cachedRHSPanels = gobackend.GetOrSetCachedForm(nodeData.RHSConstantData, func() [][]float32 { //alt:f32
				//alt:bf16 cachedRHSPanels = gobackend.GetOrSetCachedForm(nodeData.RHSConstantData, func() [][]bfloat16.BFloat16 {
				//alt:f16 cachedRHSPanels = gobackend.GetOrSetCachedForm(nodeData.RHSConstantData, func() [][]float16.Float16 {
				//alt:f64 cachedRHSPanels = gobackend.GetOrSetCachedForm(nodeData.RHSConstantData, func() [][]float64 {
				_, panels := avx512PrepackRHSFloat32(backend, layout, rhs, batchSize, rhsCrossSize, contractingSize, params, nodeData.RHSConstantData) //alt:f32
				//alt:bf16 _, panels := avx512PrepackRHSBFloat16(backend, layout, rhs, batchSize, rhsCrossSize, contractingSize, params, nodeData.RHSConstantData)
				//alt:f16 _, panels := avx512PrepackRHSFloat16(backend, layout, rhs, batchSize, rhsCrossSize, contractingSize, params, nodeData.RHSConstantData)
				//alt:f64 _, panels := avx512PrepackRHSFloat64(backend, layout, rhs, batchSize, rhsCrossSize, contractingSize, params, nodeData.RHSConstantData)
				return panels
			})
		}

		if nodeData.LHSConstantData != nil {
			cachedLHSPanels = gobackend.GetOrSetCachedForm(nodeData.LHSConstantData, func() [][]float32 { //alt:f32
				//alt:bf16 cachedLHSPanels = gobackend.GetOrSetCachedForm(nodeData.LHSConstantData, func() [][]bfloat16.BFloat16 {
				//alt:f16 cachedLHSPanels = gobackend.GetOrSetCachedForm(nodeData.LHSConstantData, func() [][]float16.Float16 {
				//alt:f64 cachedLHSPanels = gobackend.GetOrSetCachedForm(nodeData.LHSConstantData, func() [][]float64 {
				_, panels := avx512PrepackLHSFloat32(backend, lhs, batchSize, lhsCrossSize, contractingSize, params, nodeData.LHSConstantData) //alt:f32
				//alt:bf16 _, panels := avx512PrepackLHSBFloat16(backend, lhs, batchSize, lhsCrossSize, contractingSize, params, nodeData.LHSConstantData)
				//alt:f16 _, panels := avx512PrepackLHSFloat16(backend, lhs, batchSize, lhsCrossSize, contractingSize, params, nodeData.LHSConstantData)
				//alt:f64 _, panels := avx512PrepackLHSFloat64(backend, lhs, batchSize, lhsCrossSize, contractingSize, params, nodeData.LHSConstantData)
				return panels
			})
		}
	}

	// Fast path for cached-RHS prefill / multi-token verify (M >= 8, or M >= 2 on AVX512_BF16):
	// Partition N into balanced disjoint strip blocks so each weight byte is read from DRAM
	// once, pack LHS in parallel once per M-block (or read raw BF16 LHS directly with zero
	// packing), and accumulate all K-panels into a private L2-resident tile buffer.
	minNTiledM := 8 //alt:f32|f16|f64
	//alt:bf16 minNTiledM := 8
	//alt:bf16 if AVX512UseBF16 {
	//alt:bf16 	minNTiledM = 2
	//alt:bf16 }
	if AVX512UseAsm && batchSize == 1 && maxWorkers > 1 &&
		len(cachedRHSPanels) > 0 && len(cachedLHSPanels) == 0 &&
		lhsCrossSize >= minNTiledM && len(epilogue.Residual) == 0 &&
		(rhsCrossSize+params.RHSL1KernelCols-1)/params.RHSL1KernelCols >= 2 {
		if avx512LargeNTiledCachedRHSFloat32( //alt:f32
			//alt:bf16 if avx512LargeNTiledCachedRHSBFloat16(
			//alt:f16 if avx512LargeNTiledCachedRHSFloat16(
			//alt:f64 if avx512LargeNTiledCachedRHSFloat64(
			backend, lhs, output,
			lhsCrossSize, rhsCrossSize, contractingSize,
			params, maxWorkers, cachedRHSPanels, epilogue,
		) {
			return
		}
	}

	var workBuf [256]matmul.WorkItem
	var workItems []matmul.WorkItem
	if maxWorkers > 1 {
		workItems = matmul.AppendWorkItems(
			workBuf[:0], batchSize, lhsCrossSize, rhsCrossSize, &params, maxWorkers)
		maxWorkers = min(maxWorkers, len(workItems))
	}

	paddedPanelK := params.PanelContractingSize //alt:f32|f16|f64
	//alt:bf16 paddedPanelK := avx512BFloat16PaddedK(params.PanelContractingSize)

	// Dedicated M=1 GEMV direct path reads raw contiguous 1-row LHS without packing or temp output
	// buffers (when N is a multiple of RHSL1KernelCols).
	useM1Direct := AVX512UseAsm && lhsCrossSize == 1 && len(cachedLHSPanels) == 0 //alt:f32|bf16|f64
	//alt:f16 useM1Direct := false

	// When M fits in a single microkernel strip (e.g. M=1..8) across multiple workers and is not
	// handled by the direct M=1 GEMV kernel, pack the tiny [M, K] LHS once before fanning out
	// instead of allocating and redundantly packing per-worker LHS buffers.
	var (
		sharedPrepackedLHSRef *gobackend.Buffer
		sharedPrepackedLHSArr [256][]float32 //alt:f32
		//alt:bf16 sharedPrepackedLHSArr [256][]bfloat16.BFloat16
		//alt:f16 sharedPrepackedLHSArr [256][]float16.Float16
		//alt:f64 sharedPrepackedLHSArr [256][]float64
	)
	if !useM1Direct && maxWorkers > 1 && len(cachedLHSPanels) == 0 && batchSize == 1 && lhsCrossSize <= params.LHSL1KernelRows && numKPanels <= len(sharedPrepackedLHSArr) {
		stripElems := params.LHSL1KernelRows * paddedPanelK
		var flat []float32 //alt:f32
		//alt:bf16 var flat []bfloat16.BFloat16
		//alt:f16 var flat []float16.Float16
		//alt:f64 var flat []float64
		var ok bool
		sharedPrepackedLHSRef, flat, ok = GetBuffer[float32](backend, numKPanels*stripElems) //alt:f32
		//alt:bf16 sharedPrepackedLHSRef, flat, ok = GetBuffer[bfloat16.BFloat16](backend, numKPanels*stripElems)
		//alt:f16 sharedPrepackedLHSRef, flat, ok = GetBuffer[float16.Float16](backend, numKPanels*stripElems)
		//alt:f64 sharedPrepackedLHSRef, flat, ok = GetBuffer[float64](backend, numKPanels*stripElems)
		if ok {
			defer ReleaseBuffer(sharedPrepackedLHSRef)
			for kPanelIdx := range numKPanels {
				contractingPanelIdx := kPanelIdx * params.PanelContractingSize
				contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
				panelBuf := flat[kPanelIdx*stripElems : (kPanelIdx+1)*stripElems]
				avx512PackLHSKernelRows4(lhs, panelBuf, 0, contractingPanelIdx, contractingSize, lhsCrossSize, contractingPanelWidth, params.LHSL1KernelRows) //alt:f32|f16|f64
				//alt:bf16 avx512PackLHSBFloat16(lhs, panelBuf, 0, contractingPanelIdx, contractingSize, lhsCrossSize, contractingPanelWidth, params.LHSL1KernelRows)
				sharedPrepackedLHSArr[kPanelIdx] = panelBuf
			}
			cachedLHSPanels = sharedPrepackedLHSArr[:numKPanels]
		}
	}

	lhsPanelBufSize := params.LHSPanelCrossSize * paddedPanelK
	rhsPanelBufSize := paddedPanelK * params.RHSPanelCrossSize
	maxMPanelsPerSubChunk := max(1, min(4, 16/max(1, numKPanels)))
	lhsAllocPanels := 1
	if numColPanels > 1 {
		lhsAllocPanels = maxMPanelsPerSubChunk * numKPanels
	}
	needTempOutput := (!useM1Direct && lhsCrossSize%params.LHSL1KernelRows != 0) || (rhsCrossSize%params.RHSL1KernelCols != 0)
	accumAllocRows := params.LHSPanelCrossSize
	if useM1Direct {
		accumAllocRows = 1
	} else if lhsCrossSize < params.LHSPanelCrossSize {
		accumAllocRows = ((lhsCrossSize + params.LHSL1KernelRows - 1) / params.LHSL1KernelRows) * params.LHSL1KernelRows
	}
	accumAllocCols := params.RHSPanelCrossSize
	if len(workItems) > 0 {
		maxItemCols := 0
		for _, item := range workItems {
			if w := item.RHSColEnd - item.RHSColStart; w > maxItemCols {
				maxItemCols = w
			}
		}
		if maxItemCols > 0 && maxItemCols < accumAllocCols {
			accumAllocCols = ((maxItemCols + params.RHSL1KernelCols - 1) / params.RHSL1KernelCols) * params.RHSL1KernelCols
		}
	} else if rhsCrossSize < accumAllocCols {
		accumAllocCols = ((rhsCrossSize + params.RHSL1KernelCols - 1) / params.RHSL1KernelCols) * params.RHSL1KernelCols
	}

	if maxWorkers <= 1 {
		// No parallelism, do each matrix multiplication in the batch sequentially.
		var (
			packedLHSRef *gobackend.Buffer
			packedLHS    []float32 //alt:f32
			//alt:bf16 packedLHS []bfloat16.BFloat16
			//alt:f16 packedLHS []float16.Float16
			//alt:f64 packedLHS []float64
		)
		if !useM1Direct && len(cachedLHSPanels) == 0 {
			var ok bool
			packedLHSRef, packedLHS, ok = GetBuffer[float32](backend, lhsAllocPanels*lhsPanelBufSize) //alt:f32
			//alt:bf16 packedLHSRef, packedLHS, ok = GetBuffer[bfloat16.BFloat16](backend, lhsAllocPanels*lhsPanelBufSize)
			//alt:f16 packedLHSRef, packedLHS, ok = GetBuffer[float16.Float16](backend, lhsAllocPanels*lhsPanelBufSize)
			//alt:f64 packedLHSRef, packedLHS, ok = GetBuffer[float64](backend, lhsAllocPanels*lhsPanelBufSize)
			if !ok {
				return
			}
			defer ReleaseBuffer(packedLHSRef)
		}
		var (
			packedRHSRef *gobackend.Buffer
			packedRHS    []float32 //alt:f32
			//alt:bf16 packedRHS []bfloat16.BFloat16
			//alt:f16 packedRHS []float16.Float16
			//alt:f64 packedRHS []float64
		)
		if len(cachedRHSPanels) == 0 {
			var ok bool
			packedRHSRef, packedRHS, ok = GetBuffer[float32](backend, rhsPanelBufSize) //alt:f32
			//alt:bf16 packedRHSRef, packedRHS, ok = GetBuffer[bfloat16.BFloat16](backend, rhsPanelBufSize)
			//alt:f16 packedRHSRef, packedRHS, ok = GetBuffer[float16.Float16](backend, rhsPanelBufSize)
			//alt:f64 packedRHSRef, packedRHS, ok = GetBuffer[float64](backend, rhsPanelBufSize)
			if !ok {
				return
			}
			defer ReleaseBuffer(packedRHSRef)
		}
		var (
			packedOutputRef, accumOutputRef *gobackend.Buffer
			packedOutput, accumOutput       []float32 //alt:f32|bf16|f16
			//alt:f64 packedOutput, accumOutput []float64
		)
		if needTempOutput {
			var ok bool
			maxAccumPanels := min(16, numRowPanels)
			alwaysUseAccum := numKPanels > 1 && numRowPanels <= maxAccumPanels
			if !alwaysUseAccum {
				packedOutputRef, packedOutput, ok = GetBuffer[float32](backend, accumAllocRows*params.RHSPanelCrossSize) //alt:f32|bf16|f16
				//alt:f64 packedOutputRef, packedOutput, ok = GetBuffer[float64](backend, accumAllocRows*params.RHSPanelCrossSize)
				if !ok {
					return
				}
				defer ReleaseBuffer(packedOutputRef)
			}
			if numKPanels > 1 {
				accumOutputRef, accumOutput, ok = GetBuffer[float32](backend, maxAccumPanels*accumAllocRows*accumAllocCols) //alt:f32|bf16|f16
				//alt:f64 accumOutputRef, accumOutput, ok = GetBuffer[float64](backend, maxAccumPanels*accumAllocRows*accumAllocCols)
				if !ok {
					return
				}
				defer ReleaseBuffer(accumOutputRef)
			}
		}
		lhsFlatIdx := 0
		rhsFlatIdx := 0
		outputFlatIdx := 0
		for b := range batchSize {
			var (
				batchLHS, batchRHS               []float32 //alt:f32
				//alt:bf16 batchLHS, batchRHS []bfloat16.BFloat16
				//alt:f16 batchLHS, batchRHS []float16.Float16
				//alt:f64 batchLHS, batchRHS []float64
				batchCachedLHSPanels [][]float32 //alt:f32
				//alt:bf16 batchCachedLHSPanels [][]bfloat16.BFloat16
				//alt:f16 batchCachedLHSPanels [][]float16.Float16
				//alt:f64 batchCachedLHSPanels [][]float64
				batchCachedRHSPanels [][]float32 //alt:f32
				//alt:bf16 batchCachedRHSPanels [][]bfloat16.BFloat16
				//alt:f16 batchCachedRHSPanels [][]float16.Float16
				//alt:f64 batchCachedRHSPanels [][]float64
			)
			if len(cachedLHSPanels) > 0 {
				batchCachedLHSPanels = cachedLHSPanels[b*lhsPanelsPerBatch : (b+1)*lhsPanelsPerBatch]
			} else {
				batchLHS = lhs[lhsFlatIdx : lhsFlatIdx+lhsBatchStride]
			}
			if len(cachedRHSPanels) > 0 {
				batchCachedRHSPanels = cachedRHSPanels[b*rhsPanelsPerBatch : (b+1)*rhsPanelsPerBatch]
			} else {
				batchRHS = rhs[rhsFlatIdx : rhsFlatIdx+rhsBatchStride]
			}
			batchOutput := output[outputFlatIdx : outputFlatIdx+outputBatchStride]
			avx512LargeMatrixSliceFloat32( //alt:f32
				//alt:bf16 avx512LargeMatrixSliceBFloat16(
				//alt:f16 avx512LargeMatrixSliceFloat16(
				//alt:f64 avx512LargeMatrixSliceFloat64(
				layout,
				batchLHS, batchRHS, batchOutput,
				lhsCrossSize, rhsCrossSize, contractingSize,
				0, lhsCrossSize, 0, rhsCrossSize,
				params,
				packedLHS, packedRHS, packedOutput,
				accumOutput,
				batchCachedLHSPanels, batchCachedRHSPanels,
				nil, nil,
				false,
				epilogue,
			)
			lhsFlatIdx += lhsBatchStride
			rhsFlatIdx += rhsBatchStride
			outputFlatIdx += outputBatchStride
		}
		return
	}

	// For multi-worker execution on uncached dynamic RHS inputs when workers split across M within a batch,
	// allocate shared RHS panel buffers with per-panel atomic state (0=unpacked, 1=packing, 2=ready)
	// so RHS panels are packed at most once across all workers instead of redundantly per worker.
	// When every work item covers the full M range (no M-splitting across workers), each worker owns
	// disjoint (batch, colPanel) ranges and reuses its L2-resident thread-local packedRHS buffer instead.
	rhsSharedAcrossWorkers := false
	for _, wi := range workItems {
		if wi.LHSRowStart > 0 || wi.LHSRowEnd < lhsCrossSize {
			rhsSharedAcrossWorkers = true
			break
		}
	}
	var (
		sharedRHSBufRef   *gobackend.Buffer
		sharedRHSPanels   [][]float32 //alt:f32
		//alt:bf16 sharedRHSPanels [][]bfloat16.BFloat16
		//alt:f16 sharedRHSPanels [][]float16.Float16
		//alt:f64 sharedRHSPanels [][]float64
		sharedRHSReadyBuf [2048]atomic.Uint32
		sharedRHSReady    []atomic.Uint32
	)
	if rhsSharedAcrossWorkers && batchSize < maxWorkers && len(cachedRHSPanels) == 0 && batchSize*rhsPanelsPerBatch <= len(sharedRHSReadyBuf) {
		totalPanels := batchSize * rhsPanelsPerBatch
		var flat []float32 //alt:f32
		//alt:bf16 var flat []bfloat16.BFloat16
		//alt:f16 var flat []float16.Float16
		//alt:f64 var flat []float64
		var ok bool
		sharedRHSBufRef, flat, ok = GetBuffer[float32](backend, totalPanels*rhsPanelBufSize) //alt:f32
		//alt:bf16 sharedRHSBufRef, flat, ok = GetBuffer[bfloat16.BFloat16](backend, totalPanels*rhsPanelBufSize)
		//alt:f16 sharedRHSBufRef, flat, ok = GetBuffer[float16.Float16](backend, totalPanels*rhsPanelBufSize)
		//alt:f64 sharedRHSBufRef, flat, ok = GetBuffer[float64](backend, totalPanels*rhsPanelBufSize)
		if ok {
			defer ReleaseBuffer(sharedRHSBufRef)
			sharedRHSPanels = make([][]float32, totalPanels) //alt:f32
			//alt:bf16 sharedRHSPanels = make([][]bfloat16.BFloat16, totalPanels)
			//alt:f16 sharedRHSPanels = make([][]float16.Float16, totalPanels)
			//alt:f64 sharedRHSPanels = make([][]float64, totalPanels)
			for i := range totalPanels {
				sharedRHSPanels[i] = flat[i*rhsPanelBufSize : (i+1)*rhsPanelBufSize]
			}
			sharedRHSReady = sharedRHSReadyBuf[:totalPanels]
		}
	}

	// 2. Fan-out up to maxWorkers workers on workItems.
	var nextItem atomic.Int32
	backend.Scheduler.SaturateUpTo(maxWorkers, func() {
		itemIdx := int(nextItem.Add(1) - 1)
		if itemIdx >= len(workItems) {
			return
		}
		var (
			packedLHSRef *gobackend.Buffer
			packedLHS    []float32 //alt:f32
			//alt:bf16 packedLHS []bfloat16.BFloat16
			//alt:f16 packedLHS []float16.Float16
			//alt:f64 packedLHS []float64
		)
		if !useM1Direct && len(cachedLHSPanels) == 0 {
			var ok bool
			packedLHSRef, packedLHS, ok = GetBuffer[float32](backend, lhsAllocPanels*lhsPanelBufSize) //alt:f32
			//alt:bf16 packedLHSRef, packedLHS, ok = GetBuffer[bfloat16.BFloat16](backend, lhsAllocPanels*lhsPanelBufSize)
			//alt:f16 packedLHSRef, packedLHS, ok = GetBuffer[float16.Float16](backend, lhsAllocPanels*lhsPanelBufSize)
			//alt:f64 packedLHSRef, packedLHS, ok = GetBuffer[float64](backend, lhsAllocPanels*lhsPanelBufSize)
			if !ok {
				return
			}
			defer ReleaseBuffer(packedLHSRef)
		}
		var (
			packedRHSRef *gobackend.Buffer
			packedRHS    []float32 //alt:f32
			//alt:bf16 packedRHS []bfloat16.BFloat16
			//alt:f16 packedRHS []float16.Float16
			//alt:f64 packedRHS []float64
		)
		if len(cachedRHSPanels) == 0 && len(sharedRHSPanels) == 0 {
			var ok bool
			packedRHSRef, packedRHS, ok = GetBuffer[float32](backend, rhsPanelBufSize) //alt:f32
			//alt:bf16 packedRHSRef, packedRHS, ok = GetBuffer[bfloat16.BFloat16](backend, rhsPanelBufSize)
			//alt:f16 packedRHSRef, packedRHS, ok = GetBuffer[float16.Float16](backend, rhsPanelBufSize)
			//alt:f64 packedRHSRef, packedRHS, ok = GetBuffer[float64](backend, rhsPanelBufSize)
			if !ok {
				return
			}
			defer ReleaseBuffer(packedRHSRef)
		}
		var (
			packedOutputRef, accumOutputRef *gobackend.Buffer
			packedOutput, accumOutput       []float32 //alt:f32|bf16|f16
			//alt:f64 packedOutput, accumOutput []float64
		)
		if needTempOutput {
			var ok bool
			useSubChunks := len(cachedLHSPanels) == 0 && (len(cachedRHSPanels) > 0 || len(sharedRHSPanels) > 0)
			maxAccumPanels := min(64, numRowPanels)
			if useSubChunks {
				maxAccumPanels = min(maxAccumPanels, maxMPanelsPerSubChunk)
			}
			alwaysUseAccum := numKPanels > 1 && (useSubChunks || numRowPanels <= maxAccumPanels)
			if !alwaysUseAccum {
				packedOutputRef, packedOutput, ok = GetBuffer[float32](backend, accumAllocRows*params.RHSPanelCrossSize) //alt:f32|bf16|f16
				//alt:f64 packedOutputRef, packedOutput, ok = GetBuffer[float64](backend, accumAllocRows*params.RHSPanelCrossSize)
				if !ok {
					return
				}
				defer ReleaseBuffer(packedOutputRef)
			}
			if numKPanels > 1 {
				accumOutputRef, accumOutput, ok = GetBuffer[float32](backend, maxAccumPanels*accumAllocRows*accumAllocCols) //alt:f32|bf16|f16
				//alt:f64 accumOutputRef, accumOutput, ok = GetBuffer[float64](backend, maxAccumPanels*accumAllocRows*accumAllocCols)
				if !ok {
					return
				}
				defer ReleaseBuffer(accumOutputRef)
			}
		}
		var prevBatchIdx, prevRowStart, prevRowEnd int
		hasPackedLHS := false
		for {
			item := workItems[itemIdx]
			for batchIdx := item.BatchStart; batchIdx < item.BatchEnd; batchIdx++ {
				var (
					batchLhs, batchRhs               []float32 //alt:f32
					//alt:bf16 batchLhs, batchRhs []bfloat16.BFloat16
					//alt:f16 batchLhs, batchRhs []float16.Float16
					//alt:f64 batchLhs, batchRhs []float64
					batchCachedLHSPanels [][]float32 //alt:f32
					//alt:bf16 batchCachedLHSPanels [][]bfloat16.BFloat16
					//alt:f16 batchCachedLHSPanels [][]float16.Float16
					//alt:f64 batchCachedLHSPanels [][]float64
					batchCachedRHSPanels [][]float32 //alt:f32
					//alt:bf16 batchCachedRHSPanels [][]bfloat16.BFloat16
					//alt:f16 batchCachedRHSPanels [][]float16.Float16
					//alt:f64 batchCachedRHSPanels [][]float64
					batchSharedRHSPanels [][]float32 //alt:f32
					//alt:bf16 batchSharedRHSPanels [][]bfloat16.BFloat16
					//alt:f16 batchSharedRHSPanels [][]float16.Float16
					//alt:f64 batchSharedRHSPanels [][]float64
					batchSharedRHSReady []atomic.Uint32
				)
				if len(cachedLHSPanels) > 0 {
					batchCachedLHSPanels = cachedLHSPanels[batchIdx*lhsPanelsPerBatch : (batchIdx+1)*lhsPanelsPerBatch]
				} else {
					batchLhs = lhs[batchIdx*lhsBatchStride : (batchIdx+1)*lhsBatchStride]
				}
				if len(cachedRHSPanels) > 0 {
					batchCachedRHSPanels = cachedRHSPanels[batchIdx*rhsPanelsPerBatch : (batchIdx+1)*rhsPanelsPerBatch]
				} else {
					batchRhs = rhs[batchIdx*rhsBatchStride : (batchIdx+1)*rhsBatchStride]
					if len(sharedRHSPanels) > 0 {
						batchSharedRHSPanels = sharedRHSPanels[batchIdx*rhsPanelsPerBatch : (batchIdx+1)*rhsPanelsPerBatch]
						batchSharedRHSReady = sharedRHSReady[batchIdx*rhsPanelsPerBatch : (batchIdx+1)*rhsPanelsPerBatch]
					}
				}
				batchOutput := output[batchIdx*outputBatchStride : (batchIdx+1)*outputBatchStride]
				if len(cachedLHSPanels) == 0 && (len(cachedRHSPanels) > 0 || len(sharedRHSPanels) > 0) {
					subChunkRows := maxMPanelsPerSubChunk * params.LHSPanelCrossSize
					singleSubChunk := numColPanels > 1 && item.LHSRowEnd-item.LHSRowStart <= subChunkRows
					reuseLHS := singleSubChunk && hasPackedLHS &&
						batchIdx == prevBatchIdx && item.LHSRowStart == prevRowStart && item.LHSRowEnd == prevRowEnd
					for subRowStart := item.LHSRowStart; subRowStart < item.LHSRowEnd; {
						subRowEnd := min(item.LHSRowEnd, subRowStart+subChunkRows)
						avx512LargeMatrixSliceFloat32( //alt:f32
							//alt:bf16 avx512LargeMatrixSliceBFloat16(
							//alt:f16 avx512LargeMatrixSliceFloat16(
							//alt:f64 avx512LargeMatrixSliceFloat64(
							layout,
							batchLhs, batchRhs, batchOutput,
							lhsCrossSize, rhsCrossSize, contractingSize,
							subRowStart, subRowEnd, item.RHSColStart, item.RHSColEnd,
							params,
							packedLHS, packedRHS, packedOutput,
							accumOutput,
							batchCachedLHSPanels, batchCachedRHSPanels,
							batchSharedRHSPanels, batchSharedRHSReady,
							reuseLHS,
							epilogue,
						)
						subRowStart = subRowEnd
					}
					if singleSubChunk {
						prevBatchIdx, prevRowStart, prevRowEnd = batchIdx, item.LHSRowStart, item.LHSRowEnd
						hasPackedLHS = true
					} else {
						hasPackedLHS = false
					}
				} else {
					hasPackedLHS = false
					avx512LargeMatrixSliceFloat32( //alt:f32
						//alt:bf16 avx512LargeMatrixSliceBFloat16(
						//alt:f16 avx512LargeMatrixSliceFloat16(
						//alt:f64 avx512LargeMatrixSliceFloat64(
						layout,
						batchLhs, batchRhs, batchOutput,
						lhsCrossSize, rhsCrossSize, contractingSize,
						item.LHSRowStart, item.LHSRowEnd, item.RHSColStart, item.RHSColEnd,
						params,
						packedLHS, packedRHS, packedOutput,
						accumOutput,
						batchCachedLHSPanels, batchCachedRHSPanels,
						batchSharedRHSPanels, batchSharedRHSReady,
						false,
						epilogue,
					)
				}
			}
			itemIdx = int(nextItem.Add(1) - 1)
			if itemIdx >= len(workItems) {
				break
			}
		}
	})
}

// avx512LargeMultiFloat32 executes multiple RHS matrix multiplications sharing the same LHS matrix,
// packing each LHS row-chunk only once into L2 cache and applying each target's epilogue inline.
func avx512LargeMultiFloat32( //alt:f32
	//alt:bf16 func avx512LargeMultiBFloat16(
	//alt:f16 func avx512LargeMultiFloat16(
	//alt:f64 func avx512LargeMultiFloat64(
	backend *gobackend.Backend,
	layout dot.Layout,
	lhs []float32, //alt:f32
	//alt:bf16 lhs []bfloat16.BFloat16,
	//alt:f16 lhs []float16.Float16,
	//alt:f64 lhs []float64,
	batchSize, lhsCrossSize, contractingSize int,
	targets []matmul.MultiRHSTarget[float32, float32], //alt:f32
	//alt:bf16 targets []matmul.MultiRHSTarget[bfloat16.BFloat16, float32],
	//alt:f16 targets []matmul.MultiRHSTarget[float16.Float16, float32],
	//alt:f64 targets []matmul.MultiRHSTarget[float64, float64],
) bool {
	params := AVX512ParamsFloat32 //alt:f32
	//alt:bf16 params := AVX512ParamsBFloat16
	//alt:f16 params := AVX512ParamsFloat16
	//alt:f64 params := AVX512ParamsFloat64
	if !AVX512UseAsm {
		params.LHSL1KernelRows = 4
	}

	totalRHSCrossSize := 0
	minRHSCrossSize := 0
	hasPackedCache := false
	mustUseLarge := false
	forcePack := false
	for i := range targets {
		t := &targets[i]
		totalRHSCrossSize += t.RHSCrossSize
		if i == 0 || t.RHSCrossSize < minRHSCrossSize {
			minRHSCrossSize = t.RHSCrossSize
		}
		if t.NodeData != nil {
			if t.NodeData.RHSConstantData.CachedForm() != nil {
				hasPackedCache = true
			}
			if t.RHS == nil && t.NodeData.RHSConstantData != nil {
				mustUseLarge = true
			}
			if t.NodeData.RHSConstantData.ForceCache() {
				forcePack = true
			}
		}
	}
	flops := batchSize * lhsCrossSize * totalRHSCrossSize * contractingSize
	const narrowMMinCols = 64 //alt:f32|bf16|f16
	//alt:f64 const narrowMMinCols = 32
	narrowMNoPack := AVX512UseAsm && batchSize == 1 && lhsCrossSize <= 4 && minRHSCrossSize >= narrowMMinCols
	useSmallVariant := !mustUseLarge && !matmul.ForceLargeVariant && (matmul.ForceSmallVariant || (!hasPackedCache && !forcePack && (flops < matmul.SmallMatMulSizeThreshold || narrowMNoPack)))
	if useSmallVariant {
		// Parallelize small Multi-RHS calls (e.g. batched 1x1 NCHW convolutions below SmallMatMulSizeThreshold)
		// across targets in a single wave instead of falling back to sequential per-target calls.
		if batchSize == 1 && len(targets) > 1 && lhs != nil && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			canParallelSmall := true
			for i := range targets {
				if targets[i].RHS == nil || targets[i].Epilogue.HasWork() {
					canParallelSmall = false
					break
				}
			}
			if canParallelSmall {
				flopsPerTarget := max(1, flops/len(targets))
				targetsPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+flopsPerTarget-1)/flopsPerTarget)
				if len(targets) > targetsPerWorker {
					backend.Scheduler.ParallelizeChunks(len(targets), targetsPerWorker, func(start, end int) {
						for i := start; i < end; i++ {
							t := &targets[i]
							if layout == dot.LayoutNonTransposed {
								avx512SmallFloat32( //alt:f32
									//alt:bf16 avx512SmallBFloat16(
									//alt:f16 avx512SmallFloat16(
									//alt:f64 avx512SmallFloat64(
									lhs, t.RHS, 0, 1, lhsCrossSize, t.RHSCrossSize, contractingSize, t.Output)
							} else {
								avx512SmallFloat32Transposed( //alt:f32
									//alt:bf16 avx512SmallBFloat16Transposed(
									//alt:f16 avx512SmallFloat16Transposed(
									//alt:f64 avx512SmallFloat64Transposed(
									lhs, t.RHS, 0, 1, lhsCrossSize, t.RHSCrossSize, contractingSize, t.Output)
							}
						}
					})
					return true
				}
			}
		}
		return false
	}
	if len(targets) == 1 {
		t := &targets[0]
		avx512LargeWithEpilogueFloat32( //alt:f32
			//alt:bf16 avx512LargeWithEpilogueBFloat16(
			//alt:f16 avx512LargeWithEpilogueFloat16(
			//alt:f64 avx512LargeWithEpilogueFloat64(
			backend, layout, lhs, t.RHS,
			batchSize, lhsCrossSize, t.RHSCrossSize, contractingSize,
			t.Output, t.NodeData, t.Epilogue,
		)
		return true
	}

	minFlopsPerWorker := matmul.MinLargeMatMulFlopsPerWorker
	if hasPackedCache {
		minFlopsPerWorker = matmul.MinCachedLargeMatMulFlopsPerWorker
	}
	maxWorkers := min(
		backend.Scheduler.AdjustedMaxParallelism(),
		max(1, (flops+minFlopsPerWorker-1)/minFlopsPerWorker),
	)
	dramBoundM := lhsCrossSize == 1 //alt:f32|f16|f64
	//alt:bf16 dramBoundM := lhsCrossSize == 1 || (AVX512UseBF16 && lhsCrossSize <= 8)
	if batchSize == 1 && dramBoundM && maxWorkers > 1 {
		elemBytes := 4 //alt:f32
		//alt:bf16|f16 elemBytes := 2
		//alt:f64 elemBytes := 8
		maxWorkers = min(maxWorkers, backend.DRAMWorkers(totalRHSCrossSize*contractingSize*elemBytes))
	}

	lhsBatchStride := lhsCrossSize * contractingSize
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	paddedPanelK := params.PanelContractingSize //alt:f32|f16|f64
	//alt:bf16 paddedPanelK := avx512BFloat16PaddedK(params.PanelContractingSize)
	lhsPanelBufSize := params.LHSPanelCrossSize * paddedPanelK
	rhsPanelBufSize := paddedPanelK * params.RHSPanelCrossSize

	numTargets := len(targets)
	cachedRHSPanels := make([][][]float32, numTargets) //alt:f32
	//alt:bf16 cachedRHSPanels := make([][][]bfloat16.BFloat16, numTargets)
	//alt:f16 cachedRHSPanels := make([][][]float16.Float16, numTargets)
	//alt:f64 cachedRHSPanels := make([][][]float64, numTargets)
	rhsPanelsPerBatch := make([]int, numTargets)
	needM1TempOutput := false
	needTempOutput := lhsCrossSize%params.LHSL1KernelRows != 0
	needPackedRHS := false

	for tIdx := range numTargets {
		t := &targets[tIdx]
		numColPanels := (t.RHSCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
		rhsPanelsPerBatch[tIdx] = numKPanels * numColPanels
		if t.RHSCrossSize%params.RHSL1KernelCols != 0 {
			needTempOutput = true
			needM1TempOutput = true
		}
		if t.NodeData != nil && t.NodeData.RHSConstantData != nil {
			rhsSlice := t.RHS
			rhsCross := t.RHSCrossSize
			cachedRHSPanels[tIdx] = gobackend.GetOrSetCachedForm(t.NodeData.RHSConstantData, func() [][]float32 { //alt:f32
				//alt:bf16 cachedRHSPanels[tIdx] = gobackend.GetOrSetCachedForm(t.NodeData.RHSConstantData, func() [][]bfloat16.BFloat16 {
				//alt:f16 cachedRHSPanels[tIdx] = gobackend.GetOrSetCachedForm(t.NodeData.RHSConstantData, func() [][]float16.Float16 {
				//alt:f64 cachedRHSPanels[tIdx] = gobackend.GetOrSetCachedForm(t.NodeData.RHSConstantData, func() [][]float64 {
				_, panels := avx512PrepackRHSFloat32(backend, layout, rhsSlice, batchSize, rhsCross, contractingSize, params, t.NodeData.RHSConstantData) //alt:f32
				//alt:bf16 _, panels := avx512PrepackRHSBFloat16(backend, layout, rhsSlice, batchSize, rhsCross, contractingSize, params, t.NodeData.RHSConstantData)
				//alt:f16 _, panels := avx512PrepackRHSFloat16(backend, layout, rhsSlice, batchSize, rhsCross, contractingSize, params, t.NodeData.RHSConstantData)
				//alt:f64 _, panels := avx512PrepackRHSFloat64(backend, layout, rhsSlice, batchSize, rhsCross, contractingSize, params, t.NodeData.RHSConstantData)
				return panels
			})
		}
		if len(cachedRHSPanels[tIdx]) == 0 {
			needPackedRHS = true
		}
	}

	// Dedicated M=1 Multi-RHS GEMV fast path: splits all targets' columns into a single
	// balanced SaturateUpTo wave with zero LHS packing and inline L1-hot epilogues.
	useM1Direct := AVX512UseAsm && batchSize == 1 && lhsCrossSize == 1 //alt:f32|bf16|f64
	//alt:f16 useM1Direct := false
	if useM1Direct {
		var targetSizesBuf [8]int
		targetSizes := targetSizesBuf[:0]
		for tIdx := range numTargets {
			targetSizes = append(targetSizes, targets[tIdx].RHSCrossSize)
		}
		var m1Buf [256]matmul.MultiRHSM1WorkItem
		m1Items := matmul.AppendMultiRHSM1WorkItems(m1Buf[:0], targetSizes, &params, maxWorkers)
		if len(m1Items) == 0 {
			return true
		}
		m1Workers := min(maxWorkers, len(m1Items))
		runM1Worker := func(itemIdx int, getNext func() (int, bool)) {
			var (
				packedRHSRef *gobackend.Buffer
				packedRHS    []float32 //alt:f32
				//alt:bf16 packedRHS []bfloat16.BFloat16
				//alt:f16 packedRHS []float16.Float16
				//alt:f64 packedRHS []float64
			)
			if needPackedRHS {
				var ok bool
				packedRHSRef, packedRHS, ok = GetBuffer[float32](backend, rhsPanelBufSize) //alt:f32
				//alt:bf16 packedRHSRef, packedRHS, ok = GetBuffer[bfloat16.BFloat16](backend, rhsPanelBufSize)
				//alt:f16 packedRHSRef, packedRHS, ok = GetBuffer[float16.Float16](backend, rhsPanelBufSize)
				//alt:f64 packedRHSRef, packedRHS, ok = GetBuffer[float64](backend, rhsPanelBufSize)
				if !ok {
					return
				}
				defer ReleaseBuffer(packedRHSRef)
			}
			var (
				packedOutputRef, accumOutputRef *gobackend.Buffer
				packedOutput, accumOutput       []float32 //alt:f32|bf16|f16
				//alt:f64 packedOutput, accumOutput []float64
			)
			if needM1TempOutput {
				var ok bool
				if numKPanels > 1 {
					accumOutputRef, accumOutput, ok = GetBuffer[float32](backend, params.RHSPanelCrossSize) //alt:f32|bf16|f16
					//alt:f64 accumOutputRef, accumOutput, ok = GetBuffer[float64](backend, params.RHSPanelCrossSize)
					if !ok {
						return
					}
					defer ReleaseBuffer(accumOutputRef)
				} else {
					packedOutputRef, packedOutput, ok = GetBuffer[float32](backend, params.RHSPanelCrossSize) //alt:f32|bf16|f16
					//alt:f64 packedOutputRef, packedOutput, ok = GetBuffer[float64](backend, params.RHSPanelCrossSize)
					if !ok {
						return
					}
					defer ReleaseBuffer(packedOutputRef)
				}
			}
			for {
				item := m1Items[itemIdx]
				t := &targets[item.TargetIdx]
				avx512LargeMatrixSliceFloat32( //alt:f32
					//alt:bf16 avx512LargeMatrixSliceBFloat16(
					//alt:f16 avx512LargeMatrixSliceFloat16(
					//alt:f64 avx512LargeMatrixSliceFloat64(
					layout,
					lhs, t.RHS, t.Output,
					1, t.RHSCrossSize, contractingSize,
					0, 1, item.ColStart, item.ColEnd,
					params,
					nil, packedRHS, packedOutput,
					accumOutput,
					nil, cachedRHSPanels[item.TargetIdx],
					nil, nil,
					false,
					t.Epilogue,
				)
				var ok bool
				itemIdx, ok = getNext()
				if !ok {
					return
				}
			}
		}
		if m1Workers <= 1 {
			nextIdx := 1
			runM1Worker(0, func() (int, bool) {
				if nextIdx >= len(m1Items) {
					return 0, false
				}
				idx := nextIdx
				nextIdx++
				return idx, true
			})
			return true
		}
		var nextItem atomic.Int32
		backend.Scheduler.SaturateUpTo(m1Workers, func() {
			first := int(nextItem.Add(1) - 1)
			if first >= len(m1Items) {
				return
			}
			runM1Worker(first, func() (int, bool) {
				idx := int(nextItem.Add(1) - 1)
				if idx >= len(m1Items) {
					return 0, false
				}
				return idx, true
			})
		})
		return true
	}

	// Fast path for AVX512_BF16 cached-RHS multi-target prefill & small-M verify (e.g. Q+K+V projections):
	// zero-pack direct-LHS 6x64/4x64/2x64/6x32 microkernel across all targets in a single affine wave.
	//alt:bf16 if batchSize == 1 && !needPackedRHS && maxWorkers > 1 && lhsCrossSize >= 2 {
	//alt:bf16 	if avx512LargeMultiBFloat16Direct(backend, lhs, lhsCrossSize, contractingSize, params, maxWorkers, targets, cachedRHSPanels) {
	//alt:bf16 		return true
	//alt:bf16 	}
	//alt:bf16 }

	var targetSizesBuf [8]int
	targetSizes := targetSizesBuf[:0]
	for tIdx := range numTargets {
		targetSizes = append(targetSizes, targets[tIdx].RHSCrossSize)
	}

	var workBuf [256]matmul.MultiRHSWorkItem
	workItems := matmul.AppendMultiRHS2DWorkItems(
		workBuf[:0], batchSize, lhsCrossSize, targetSizes, &params, maxWorkers)
	if len(workItems) == 0 {
		return true
	}
	maxWorkers = min(maxWorkers, len(workItems))

	// Tighten LHSPanelCrossSize and temporary output buffers for small-M prefills (e.g. M=15..64)
	// so workers do not over-allocate 96-row panels or unused packedOutput scratch buffers.
	maxItemRows := 0
	for _, wi := range workItems {
		if r := wi.LHSRowEnd - wi.LHSRowStart; r > maxItemRows {
			maxItemRows = r
		}
	}
	if maxItemRows > 0 && maxItemRows < params.LHSPanelCrossSize {
		roundedRows := ((maxItemRows + params.LHSL1KernelRows - 1) / params.LHSL1KernelRows) * params.LHSL1KernelRows
		params.LHSPanelCrossSize = min(params.LHSPanelCrossSize, roundedRows)
		lhsPanelBufSize = params.LHSPanelCrossSize * paddedPanelK
	}
	maxMPanelsPerSubChunk := max(1, min(4, 16/max(1, numKPanels)))
	if maxItemRows > 0 {
		neededMPanels := (maxItemRows + params.LHSPanelCrossSize - 1) / params.LHSPanelCrossSize
		maxMPanelsPerSubChunk = min(maxMPanelsPerSubChunk, max(1, neededMPanels))
	}
	lhsAllocPanels := maxMPanelsPerSubChunk * numKPanels

	// Shared RHS panels are only reused when either M is split across multiple workers or
	// a single work item loops over multiple M sub-chunks. When every work item covers the
	// full M in one sub-chunk (e.g. batched 1x1 convs with M <= 384), each worker owns
	// disjoint targets/columns and reuses a single L2-resident packedRHS buffer instead of
	// allocating large DRAM sharedRHSPanels buffers.
	needSharedRHS := maxItemRows > maxMPanelsPerSubChunk*params.LHSPanelCrossSize
	if !needSharedRHS {
		for _, wi := range workItems {
			if wi.LHSRowStart > 0 || wi.LHSRowEnd < lhsCrossSize {
				needSharedRHS = true
				break
			}
		}
	}

	sharedRHSPanels := make([][][]float32, numTargets) //alt:f32
	//alt:bf16 sharedRHSPanels := make([][][]bfloat16.BFloat16, numTargets)
	//alt:f16 sharedRHSPanels := make([][][]float16.Float16, numTargets)
	//alt:f64 sharedRHSPanels := make([][][]float64, numTargets)
	sharedRHSReady := make([][]atomic.Uint32, numTargets)
	if needSharedRHS && maxWorkers > 1 && batchSize < maxWorkers && needPackedRHS {
		needPackedRHS = false
		for tIdx := range numTargets {
			if len(cachedRHSPanels[tIdx]) > 0 {
				continue
			}
			totalPanels := batchSize * rhsPanelsPerBatch[tIdx]
			if totalPanels <= 2048 {
				ref, flat, ok := GetBuffer[float32](backend, totalPanels*rhsPanelBufSize) //alt:f32
				//alt:bf16 ref, flat, ok := GetBuffer[bfloat16.BFloat16](backend, totalPanels*rhsPanelBufSize)
				//alt:f16 ref, flat, ok := GetBuffer[float16.Float16](backend, totalPanels*rhsPanelBufSize)
				//alt:f64 ref, flat, ok := GetBuffer[float64](backend, totalPanels*rhsPanelBufSize)
				if ok {
					defer ReleaseBuffer(ref)
					panels := make([][]float32, totalPanels) //alt:f32
					//alt:bf16 panels := make([][]bfloat16.BFloat16, totalPanels)
					//alt:f16 panels := make([][]float16.Float16, totalPanels)
					//alt:f64 panels := make([][]float64, totalPanels)
					for i := range totalPanels {
						panels[i] = flat[i*rhsPanelBufSize : (i+1)*rhsPanelBufSize]
					}
					sharedRHSPanels[tIdx] = panels
					sharedRHSReady[tIdx] = make([]atomic.Uint32, totalPanels)
					continue
				}
			}
			needPackedRHS = true
		}
	}

	runWorker := func(itemIdx int, getNext func() (int, bool)) {
		packedLHSRef, packedLHS, ok := GetBuffer[float32](backend, lhsAllocPanels*lhsPanelBufSize) //alt:f32
		//alt:bf16 packedLHSRef, packedLHS, ok := GetBuffer[bfloat16.BFloat16](backend, lhsAllocPanels*lhsPanelBufSize)
		//alt:f16 packedLHSRef, packedLHS, ok := GetBuffer[float16.Float16](backend, lhsAllocPanels*lhsPanelBufSize)
		//alt:f64 packedLHSRef, packedLHS, ok := GetBuffer[float64](backend, lhsAllocPanels*lhsPanelBufSize)
		if !ok {
			return
		}
		defer ReleaseBuffer(packedLHSRef)

		var (
			packedRHSRef *gobackend.Buffer
			packedRHS    []float32 //alt:f32
			//alt:bf16 packedRHS []bfloat16.BFloat16
			//alt:f16 packedRHS []float16.Float16
			//alt:f64 packedRHS []float64
		)
		if needPackedRHS {
			packedRHSRef, packedRHS, ok = GetBuffer[float32](backend, rhsPanelBufSize) //alt:f32
			//alt:bf16 packedRHSRef, packedRHS, ok = GetBuffer[bfloat16.BFloat16](backend, rhsPanelBufSize)
			//alt:f16 packedRHSRef, packedRHS, ok = GetBuffer[float16.Float16](backend, rhsPanelBufSize)
			//alt:f64 packedRHSRef, packedRHS, ok = GetBuffer[float64](backend, rhsPanelBufSize)
			if !ok {
				return
			}
			defer ReleaseBuffer(packedRHSRef)
		}

		var (
			packedOutputRef, accumOutputRef *gobackend.Buffer
			packedOutput, accumOutput       []float32 //alt:f32|bf16|f16
			//alt:f64 packedOutput, accumOutput []float64
		)
		if needTempOutput {
			if numKPanels > 1 {
				accumOutputRef, accumOutput, ok = GetBuffer[float32](backend, maxMPanelsPerSubChunk*params.LHSPanelCrossSize*params.RHSPanelCrossSize) //alt:f32|bf16|f16
				//alt:f64 accumOutputRef, accumOutput, ok = GetBuffer[float64](backend, maxMPanelsPerSubChunk*params.LHSPanelCrossSize*params.RHSPanelCrossSize)
				if !ok {
					return
				}
				defer ReleaseBuffer(accumOutputRef)
			} else {
				packedOutputRef, packedOutput, ok = GetBuffer[float32](backend, params.LHSPanelCrossSize*params.RHSPanelCrossSize) //alt:f32|bf16|f16
				//alt:f64 packedOutputRef, packedOutput, ok = GetBuffer[float64](backend, params.LHSPanelCrossSize*params.RHSPanelCrossSize)
				if !ok {
					return
				}
				defer ReleaseBuffer(packedOutputRef)
			}
		}

		lastBatch, lastSubRowStart, lastSubRowEnd := -1, -1, -1
		for {
			item := workItems[itemIdx]
			for batchIdx := item.BatchStart; batchIdx < item.BatchEnd; batchIdx++ {
				batchLhs := lhs[batchIdx*lhsBatchStride : (batchIdx+1)*lhsBatchStride]
				for subRowStart := item.LHSRowStart; subRowStart < item.LHSRowEnd; {
					subRowEnd := min(item.LHSRowEnd, subRowStart+maxMPanelsPerSubChunk*params.LHSPanelCrossSize)
					lhsPacked := batchIdx == lastBatch && subRowStart == lastSubRowStart && subRowEnd == lastSubRowEnd
					tStart, tEnd := 0, numTargets
					if item.TargetIdx >= 0 {
						tStart, tEnd = item.TargetIdx, item.TargetIdx+1
					}
					for tIdx := tStart; tIdx < tEnd; tIdx++ {
						t := &targets[tIdx]
						rhsCross := t.RHSCrossSize
						if rhsCross == 0 {
							continue
						}
						colStart, colEnd := 0, rhsCross
						if item.TargetIdx >= 0 {
							colStart, colEnd = item.RHSColStart, item.RHSColEnd
						}
						var (
							batchRhs             []float32 //alt:f32
							//alt:bf16 batchRhs []bfloat16.BFloat16
							//alt:f16 batchRhs []float16.Float16
							//alt:f64 batchRhs []float64
							batchCachedRHSPanels [][]float32 //alt:f32
							//alt:bf16 batchCachedRHSPanels [][]bfloat16.BFloat16
							//alt:f16 batchCachedRHSPanels [][]float16.Float16
							//alt:f64 batchCachedRHSPanels [][]float64
							batchSharedRHSPanels [][]float32 //alt:f32
							//alt:bf16 batchSharedRHSPanels [][]bfloat16.BFloat16
							//alt:f16 batchSharedRHSPanels [][]float16.Float16
							//alt:f64 batchSharedRHSPanels [][]float64
							batchSharedRHSReady  []atomic.Uint32
						)
						panelsPerB := rhsPanelsPerBatch[tIdx]
						if len(cachedRHSPanels[tIdx]) > 0 {
							batchCachedRHSPanels = cachedRHSPanels[tIdx][batchIdx*panelsPerB : (batchIdx+1)*panelsPerB]
						} else {
							rhsBatchStride := rhsCross * contractingSize
							batchRhs = t.RHS[batchIdx*rhsBatchStride : (batchIdx+1)*rhsBatchStride]
							if len(sharedRHSPanels[tIdx]) > 0 {
								batchSharedRHSPanels = sharedRHSPanels[tIdx][batchIdx*panelsPerB : (batchIdx+1)*panelsPerB]
								batchSharedRHSReady = sharedRHSReady[tIdx][batchIdx*panelsPerB : (batchIdx+1)*panelsPerB]
							}
						}
						outBatchStride := lhsCrossSize * rhsCross
						batchOutput := t.Output[batchIdx*outBatchStride : (batchIdx+1)*outBatchStride]

						avx512LargeMatrixSliceFloat32( //alt:f32
							//alt:bf16 avx512LargeMatrixSliceBFloat16(
							//alt:f16 avx512LargeMatrixSliceFloat16(
							//alt:f64 avx512LargeMatrixSliceFloat64(
							layout,
							batchLhs, batchRhs, batchOutput,
							lhsCrossSize, rhsCross, contractingSize,
							subRowStart, subRowEnd, colStart, colEnd,
							params,
							packedLHS, packedRHS, packedOutput,
							accumOutput,
							nil, batchCachedRHSPanels,
							batchSharedRHSPanels, batchSharedRHSReady,
							lhsPacked,
							t.Epilogue,
						)
						lhsPacked = true
						lastBatch, lastSubRowStart, lastSubRowEnd = batchIdx, subRowStart, subRowEnd
					}
					subRowStart = subRowEnd
				}
			}
			var more bool
			itemIdx, more = getNext()
			if !more {
				break
			}
		}
	}

	if maxWorkers <= 1 {
		nextIdx := 1
		runWorker(0, func() (int, bool) {
			if nextIdx >= len(workItems) {
				return 0, false
			}
			idx := nextIdx
			nextIdx++
			return idx, true
		})
		return true
	}

	var nextItem atomic.Int32
	backend.Scheduler.SaturateUpTo(maxWorkers, func() {
		itemIdx := int(nextItem.Add(1) - 1)
		if itemIdx >= len(workItems) {
			return
		}
		runWorker(itemIdx, func() (int, bool) {
			idx := int(nextItem.Add(1) - 1)
			return idx, idx < len(workItems)
		})
	})
	return true
}

// avx512LargeMatrixSliceFloat32 performs a slice of the matrix multiplication on one example: lhs, rhs an output
// must already have sliced one example of the batch dimension.
//
// Here there are no batch dimensions anymore, it only applies to a slice of one matrix (2D).
//
// packedLHS and packedRHS must be pre-allocated buffers of appropriate size.
func avx512LargeMatrixSliceFloat32( //alt:f32
	//alt:bf16 func avx512LargeMatrixSliceBFloat16(
	//alt:f16 func avx512LargeMatrixSliceFloat16(
	//alt:f64 func avx512LargeMatrixSliceFloat64(
	layout dot.Layout,
	lhsMatrix, rhsMatrix []float32, outputMatrix []float32, //alt:f32
	//alt:bf16 lhsMatrix, rhsMatrix []bfloat16.BFloat16, outputMatrix []float32,
	//alt:f16 lhsMatrix, rhsMatrix []float16.Float16, outputMatrix []float32,
	//alt:f64 lhsMatrix, rhsMatrix []float64, outputMatrix []float64,
	lhsCrossSize, rhsCrossSize, contractingSize int,
	rowStart, rowEnd, colStart, colEnd int,
	params matmul.CacheParams,
	packedLHS, packedRHS []float32, packedOutput []float32, //alt:f32
	//alt:bf16 packedLHS, packedRHS []bfloat16.BFloat16, packedOutput []float32,
	//alt:f16 packedLHS, packedRHS []float16.Float16, packedOutput []float32,
	//alt:f64 packedLHS, packedRHS []float64, packedOutput []float64,
	accumBuffer []float32, //alt:f32|bf16|f16
	//alt:f64 accumBuffer []float64,
	cachedLHSPanels, cachedRHSPanels [][]float32, //alt:f32
	//alt:bf16 cachedLHSPanels, cachedRHSPanels [][]bfloat16.BFloat16,
	//alt:f16 cachedLHSPanels, cachedRHSPanels [][]float16.Float16,
	//alt:f64 cachedLHSPanels, cachedRHSPanels [][]float64,
	sharedRHSPanels [][]float32, //alt:f32
	//alt:bf16 sharedRHSPanels [][]bfloat16.BFloat16,
	//alt:f16 sharedRHSPanels [][]float16.Float16,
	//alt:f64 sharedRHSPanels [][]float64,
	sharedRHSReady []atomic.Uint32,
	lhsAlreadyPacked bool,
	epilogue matmul.Epilogue[float32], //alt:f32|bf16|f16
	//alt:f64 epilogue matmul.Epilogue[float64],
) {
	_ = lhsCrossSize // Not used, rowStart and rowEnd < lhsCrossSize are enough.
	hasEpilogue := epilogue.HasWork()

	if (params.LHSL1KernelRows != 4 && params.LHSL1KernelRows != 8) || (params.RHSL1KernelCols != 32 && params.RHSL1KernelCols != 64) { //alt:f32|bf16|f16
		//alt:f64 if (params.LHSL1KernelRows != 4 && params.LHSL1KernelRows != 8) || (params.RHSL1KernelCols != 16 && params.RHSL1KernelCols != 32) {
		panic(errors.Errorf("unsupported kernel L1 block sizes for avx512 kernel: lhsL1BlockRows=%d, rhsL1BlockCols=%d (params=%+v)", //alt:f32|bf16|f16|f64
			params.LHSL1KernelRows, params.RHSL1KernelCols, params))
	}

	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	paddedPanelK := params.PanelContractingSize //alt:f32|f16|f64
	//alt:bf16 paddedPanelK := avx512BFloat16PaddedK(params.PanelContractingSize)
	lhsPanelBufSize := params.LHSPanelCrossSize * paddedPanelK

	// Loop 5 (jc): Tiling RHS cross axis (N), the output columns.
	for rhsPanelColIdx := colStart; rhsPanelColIdx < colEnd; {
		colPanelIdx := rhsPanelColIdx / params.RHSPanelCrossSize
		panelEnd := (colPanelIdx + 1) * params.RHSPanelCrossSize
		rhsPanelWidth := min(colEnd, panelEnd) - rhsPanelColIdx

		numMPanels := 0
		if rowEnd > rowStart {
			if len(cachedLHSPanels) > 0 {
				numMPanels = ((rowEnd - 1) / params.LHSPanelCrossSize) - (rowStart / params.LHSPanelCrossSize) + 1
			} else {
				numMPanels = (rowEnd - rowStart + params.LHSPanelCrossSize - 1) / params.LHSPanelCrossSize
			}
		}
		canCacheAllLHS := len(packedLHS) >= numMPanels*numKPanels*lhsPanelBufSize
		useM1Direct := AVX512UseAsm && rowEnd-rowStart == 1 && len(cachedLHSPanels) == 0 //alt:f32|bf16|f64
		//alt:f16 useM1Direct := false
		accumPanelRows := params.LHSPanelCrossSize
		if useM1Direct {
			accumPanelRows = 1
		} else if numMPanels == 1 {
			accumPanelRows = ((rowEnd - rowStart + params.LHSL1KernelRows - 1) / params.LHSL1KernelRows) * params.LHSL1KernelRows
		}
		accumPanelStride := ((rhsPanelWidth + params.RHSL1KernelCols - 1) / params.RHSL1KernelCols) * params.RHSL1KernelCols
		panelSize := accumPanelRows * accumPanelStride
		useAccum := len(accumBuffer) >= numMPanels*panelSize

		// Loop 4 (p): Tiling the contracting axis (K)
		for contractingPanelIdx := 0; contractingPanelIdx < contractingSize; contractingPanelIdx += params.PanelContractingSize {
			contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
			paddedContractingWidth := contractingPanelWidth //alt:f32|f16|f64
			//alt:bf16 paddedContractingWidth := avx512BFloat16PaddedK(contractingPanelWidth)
			kPanelIdx := contractingPanelIdx / params.PanelContractingSize
			if len(cachedRHSPanels) > 0 {
				numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
				panel := cachedRHSPanels[kPanelIdx*numColPanels+colPanelIdx]
				stripOffset := (rhsPanelColIdx % params.RHSPanelCrossSize) / params.RHSL1KernelCols
				stripSize := paddedContractingWidth * params.RHSL1KernelCols
				packedRHS = panel[stripOffset*stripSize:]
			} else if len(sharedRHSPanels) > 0 {
				numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
				panelIdx := kPanelIdx*numColPanels + colPanelIdx
				panel := sharedRHSPanels[panelIdx]
				if sharedRHSReady[panelIdx].Load() != 2 {
					if sharedRHSReady[panelIdx].CompareAndSwap(0, 1) {
						fullColStart := colPanelIdx * params.RHSPanelCrossSize
						fullColWidth := min(params.RHSPanelCrossSize, rhsCrossSize-fullColStart)
						if layout == dot.LayoutNonTransposed {
							avx512PackRHSNonTransposed(rhsMatrix, panel, contractingPanelIdx, fullColStart, rhsCrossSize, contractingPanelWidth, fullColWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
							//alt:bf16 avx512PackRHSNonTransposedBFloat16(rhsMatrix, panel, contractingPanelIdx, fullColStart, rhsCrossSize, contractingPanelWidth, fullColWidth, params.RHSL1KernelCols)
						} else {
							avx512PackLHSKernelRows4(rhsMatrix, panel, fullColStart, contractingPanelIdx, contractingSize, fullColWidth, contractingPanelWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
							//alt:bf16 avx512PackLHSBFloat16(rhsMatrix, panel, fullColStart, contractingPanelIdx, contractingSize, fullColWidth, contractingPanelWidth, params.RHSL1KernelCols)
						}
						sharedRHSReady[panelIdx].Store(2)
					} else {
						for sharedRHSReady[panelIdx].Load() != 2 {
							helped := false
							for otherK := range numKPanels {
								for otherCol := range numColPanels {
									otherIdx := otherK*numColPanels + otherCol
									if sharedRHSReady[otherIdx].Load() == 0 && sharedRHSReady[otherIdx].CompareAndSwap(0, 1) {
										otherKStart := otherK * params.PanelContractingSize
										otherKWidth := min(params.PanelContractingSize, contractingSize-otherKStart)
										otherColStart := otherCol * params.RHSPanelCrossSize
										otherColWidth := min(params.RHSPanelCrossSize, rhsCrossSize-otherColStart)
										otherPanel := sharedRHSPanels[otherIdx]
										if layout == dot.LayoutNonTransposed {
											avx512PackRHSNonTransposed(rhsMatrix, otherPanel, otherKStart, otherColStart, rhsCrossSize, otherKWidth, otherColWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
											//alt:bf16 avx512PackRHSNonTransposedBFloat16(rhsMatrix, otherPanel, otherKStart, otherColStart, rhsCrossSize, otherKWidth, otherColWidth, params.RHSL1KernelCols)
										} else {
											avx512PackLHSKernelRows4(rhsMatrix, otherPanel, otherColStart, otherKStart, contractingSize, otherColWidth, otherKWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
											//alt:bf16 avx512PackLHSBFloat16(rhsMatrix, otherPanel, otherColStart, otherKStart, contractingSize, otherColWidth, otherKWidth, params.RHSL1KernelCols)
										}
										sharedRHSReady[otherIdx].Store(2)
										helped = true
										break
									}
								}
								if helped || sharedRHSReady[panelIdx].Load() == 2 {
									break
								}
							}
						}
					}
				}
				stripOffset := (rhsPanelColIdx % params.RHSPanelCrossSize) / params.RHSL1KernelCols
				stripSize := paddedContractingWidth * params.RHSL1KernelCols
				packedRHS = panel[stripOffset*stripSize:]
			} else if layout == dot.LayoutNonTransposed {
				avx512PackRHSNonTransposed(rhsMatrix, packedRHS, contractingPanelIdx, rhsPanelColIdx, rhsCrossSize, contractingPanelWidth, rhsPanelWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
				//alt:bf16 avx512PackRHSNonTransposedBFloat16(rhsMatrix, packedRHS, contractingPanelIdx, rhsPanelColIdx, rhsCrossSize, contractingPanelWidth, rhsPanelWidth, params.RHSL1KernelCols)
			} else {
				// For LayoutTransposed, the rhs has the same layout as the lhs, so we use packLHS instead.
				avx512PackLHSKernelRows4(rhsMatrix, packedRHS, rhsPanelColIdx, contractingPanelIdx, contractingSize, //alt:f32|f16|f64
					rhsPanelWidth, contractingPanelWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
				//alt:bf16 avx512PackLHSBFloat16(rhsMatrix, packedRHS, rhsPanelColIdx, contractingPanelIdx, contractingSize,
				//alt:bf16 	rhsPanelWidth, contractingPanelWidth, params.RHSL1KernelCols)
			}

			if useM1Direct { //alt:f32|bf16|f64
				lhsSlice := lhsMatrix[rowStart*contractingSize+contractingPanelIdx : rowStart*contractingSize+contractingPanelIdx+contractingPanelWidth] //alt:f32|bf16|f64
				isFirstContractingPanel := contractingPanelIdx == 0                                                                                        //alt:f32|bf16|f64
				isLastContractingPanel := contractingPanelIdx+contractingPanelWidth >= contractingSize                                                     //alt:f32|bf16|f64
				accumulate := !isFirstContractingPanel                                                                                                     //alt:f32|bf16|f64
				if rhsPanelWidth%params.RHSL1KernelCols == 0 {                                                                                             //alt:f32|bf16|f64
					outOffset := rowStart*rhsCrossSize + rhsPanelColIdx //alt:f32|bf16|f64
					avx512LargeKernelM1Float32Asm(lhsSlice, packedRHS, outputMatrix[outOffset:outOffset+rhsPanelWidth], contractingPanelWidth, rhsPanelWidth, accumulate) //alt:f32
					//alt:bf16 avx512LargeKernelM1BFloat16AsmDispatch(lhsSlice, packedRHS, outputMatrix[outOffset:outOffset+rhsPanelWidth], contractingPanelWidth, rhsPanelWidth, accumulate)
					//alt:f64 avx512LargeKernelM1Float64Asm(lhsSlice, packedRHS, outputMatrix[outOffset:outOffset+rhsPanelWidth], contractingPanelWidth, rhsPanelWidth, accumulate)
					if isLastContractingPanel && hasEpilogue { //alt:f32|bf16|f64
						matmul.ApplyEpilogueTile(outputMatrix, rhsCrossSize, rowStart, rowStart+1, rhsPanelColIdx, rhsPanelColIdx+rhsPanelWidth, epilogue) //alt:f32|bf16|f64
					} //alt:f32|bf16|f64
				} else if useAccum { //alt:f32|bf16|f64
					avx512LargeKernelM1Float32Asm(lhsSlice, packedRHS, accumBuffer[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, accumulate) //alt:f32
					//alt:bf16 avx512LargeKernelM1BFloat16AsmDispatch(lhsSlice, packedRHS, accumBuffer[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, accumulate)
					//alt:f64 avx512LargeKernelM1Float64Asm(lhsSlice, packedRHS, accumBuffer[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, accumulate)
				} else { //alt:f32|bf16|f64
					avx512LargeKernelM1Float32Asm(lhsSlice, packedRHS, packedOutput[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, false) //alt:f32
					//alt:bf16 avx512LargeKernelM1BFloat16AsmDispatch(lhsSlice, packedRHS, packedOutput[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, false)
					//alt:f64 avx512LargeKernelM1Float64Asm(lhsSlice, packedRHS, packedOutput[:accumPanelStride], contractingPanelWidth, rhsPanelWidth, false)
					avx512ApplyPackedOutputFloat32(packedOutput, outputMatrix, isFirstContractingPanel, params.RHSPanelCrossSize, rowStart, rhsPanelColIdx, rhsCrossSize, 1, rhsPanelWidth) //alt:f32|bf16
					//alt:f64 avx512ApplyPackedOutputFloat64(packedOutput, outputMatrix, isFirstContractingPanel, params.RHSPanelCrossSize, rowStart, rhsPanelColIdx, rhsCrossSize, 1, rhsPanelWidth)
					if isLastContractingPanel && hasEpilogue { //alt:f32|bf16|f64
						matmul.ApplyEpilogueTile(outputMatrix, rhsCrossSize, rowStart, rowStart+1, rhsPanelColIdx, rhsPanelColIdx+rhsPanelWidth, epilogue) //alt:f32|bf16|f64
					} //alt:f32|bf16|f64
				} //alt:f32|bf16|f64
				continue //alt:f32|bf16|f64
			} //alt:f32|bf16|f64

			// Loop 3 (ic): Tiling LHS cross axis (M), i.e. the output rows.
			for mIdx, lhsPanelRowIdx := 0, rowStart; lhsPanelRowIdx < rowEnd; mIdx++ {
				lhsPanelEnd := lhsPanelRowIdx + params.LHSPanelCrossSize
				if len(cachedLHSPanels) > 0 {
					rowPanelIdx := lhsPanelRowIdx / params.LHSPanelCrossSize
					lhsPanelEnd = (rowPanelIdx + 1) * params.LHSPanelCrossSize
				}
				lhsPanelHeight := min(rowEnd, lhsPanelEnd) - lhsPanelRowIdx

				curPackedLHS := packedLHS
				if len(cachedLHSPanels) > 0 {
					rowPanelIdx := lhsPanelRowIdx / params.LHSPanelCrossSize
					numRowPanels := (lhsCrossSize + params.LHSPanelCrossSize - 1) / params.LHSPanelCrossSize
					panel := cachedLHSPanels[kPanelIdx*numRowPanels+rowPanelIdx]
					stripOffset := (lhsPanelRowIdx % params.LHSPanelCrossSize) / params.LHSL1KernelRows
					stripSize := paddedContractingWidth * params.LHSL1KernelRows
					curPackedLHS = panel[stripOffset*stripSize:]
				} else if canCacheAllLHS {
					panelIdx := mIdx*numKPanels + kPanelIdx
					curPackedLHS = packedLHS[panelIdx*lhsPanelBufSize : (panelIdx+1)*lhsPanelBufSize]
					if rhsPanelColIdx == colStart && !lhsAlreadyPacked {
						avx512PackLHSKernelRows4(lhsMatrix, curPackedLHS, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows) //alt:f32|f16|f64
						//alt:bf16 avx512PackLHSBFloat16(lhsMatrix, curPackedLHS, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows)
					}
				} else {
					avx512PackLHSKernelRows4(lhsMatrix, curPackedLHS, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows) //alt:f32|f16|f64
					//alt:bf16 avx512PackLHSBFloat16(lhsMatrix, curPackedLHS, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows)
				}

				isFirstContractingPanel := contractingPanelIdx == 0
				isLastContractingPanel := contractingPanelIdx+contractingPanelWidth >= contractingSize
				accumulate := !isFirstContractingPanel
				canDirectOutput := (useM1Direct || lhsPanelHeight%params.LHSL1KernelRows == 0) && (rhsPanelWidth%params.RHSL1KernelCols == 0)

				if canDirectOutput {
					outOffset := lhsPanelRowIdx*rhsCrossSize + rhsPanelColIdx
					outSlice := outputMatrix[outOffset : outOffset+(lhsPanelHeight-1)*rhsCrossSize+rhsPanelWidth]
					if AVX512UseAsm { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32Asm( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
							//alt:f16 avx512LargeKernelFloat16Asm(
							//alt:f64 avx512LargeKernelFloat64Asm(
							curPackedLHS, packedRHS, outSlice,
							params.LHSPanelCrossSize, rhsCrossSize,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							accumulate,
						)
					} else { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16(
							//alt:f16 avx512LargeKernelFloat16(
							//alt:f64 avx512LargeKernelFloat64(
							curPackedLHS, packedRHS, outSlice,
							params.LHSPanelCrossSize, rhsCrossSize,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							accumulate,
						) //alt:bf16|f16|f64
					} //alt:f32|bf16|f16|f64
					if isLastContractingPanel && hasEpilogue {
						matmul.ApplyEpilogueTile(
							outputMatrix, rhsCrossSize,
							lhsPanelRowIdx, lhsPanelRowIdx+lhsPanelHeight,
							rhsPanelColIdx, rhsPanelColIdx+rhsPanelWidth,
							epilogue,
						)
					}
				} else if useAccum {
					accumOffset := mIdx * panelSize
					accumSlice := accumBuffer[accumOffset : accumOffset+panelSize]
					if AVX512UseAsm { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32Asm( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
							//alt:f16 avx512LargeKernelFloat16Asm(
							//alt:f64 avx512LargeKernelFloat64Asm(
							curPackedLHS, packedRHS, accumSlice,
							params.LHSPanelCrossSize, accumPanelStride,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							accumulate,
						)
					} else { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16(
							//alt:f16 avx512LargeKernelFloat16(
							//alt:f64 avx512LargeKernelFloat64(
							curPackedLHS, packedRHS, accumSlice,
							params.LHSPanelCrossSize, accumPanelStride,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							accumulate,
						) //alt:bf16|f16|f64
					} //alt:f32|bf16|f16|f64
				} else {
					if AVX512UseAsm { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32Asm( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
							//alt:f16 avx512LargeKernelFloat16Asm(
							//alt:f64 avx512LargeKernelFloat64Asm(
							curPackedLHS, packedRHS, packedOutput,
							params.LHSPanelCrossSize, params.RHSPanelCrossSize,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							false,
						)
					} else { //alt:f32|bf16|f16|f64
						avx512LargeKernelFloat32( //alt:f32
							//alt:bf16 avx512LargeKernelBFloat16(
							//alt:f16 avx512LargeKernelFloat16(
							//alt:f64 avx512LargeKernelFloat64(
							curPackedLHS, packedRHS, packedOutput,
							params.LHSPanelCrossSize, params.RHSPanelCrossSize,
							contractingPanelWidth,
							lhsPanelHeight, rhsPanelWidth,
							false,
						) //alt:bf16|f16|f64
					} //alt:f32|bf16|f16|f64

					// Accumulate (or write) packedOutput to outputMatrix.
					avx512ApplyPackedOutputFloat32( //alt:f32|bf16|f16
						//alt:f64 avx512ApplyPackedOutputFloat64(
						packedOutput, outputMatrix,
						isFirstContractingPanel,
						params.RHSPanelCrossSize,
						lhsPanelRowIdx, rhsPanelColIdx,
						rhsCrossSize,
						lhsPanelHeight, rhsPanelWidth)
					if isLastContractingPanel && hasEpilogue {
						matmul.ApplyEpilogueTile(
							outputMatrix, rhsCrossSize,
							lhsPanelRowIdx, lhsPanelRowIdx+lhsPanelHeight,
							rhsPanelColIdx, rhsPanelColIdx+rhsPanelWidth,
							epilogue,
						)
					}
				}
				lhsPanelRowIdx += lhsPanelHeight
			}
		}

		if useAccum {
			// Copy accumulated results from L2 cache to outputMatrix in a single pass (only for panels that could not direct output).
			for mIdx, lhsPanelRowIdx := 0, rowStart; lhsPanelRowIdx < rowEnd; mIdx++ {
				lhsPanelEnd := lhsPanelRowIdx + params.LHSPanelCrossSize
				if len(cachedLHSPanels) > 0 {
					rowPanelIdx := lhsPanelRowIdx / params.LHSPanelCrossSize
					lhsPanelEnd = (rowPanelIdx + 1) * params.LHSPanelCrossSize
				}
				lhsPanelHeight := min(rowEnd, lhsPanelEnd) - lhsPanelRowIdx

				canDirectOutput := (useM1Direct || lhsPanelHeight%params.LHSL1KernelRows == 0) && (rhsPanelWidth%params.RHSL1KernelCols == 0)
				if !canDirectOutput {
					accumOffset := mIdx * panelSize
					accumSlice := accumBuffer[accumOffset : accumOffset+lhsPanelHeight*accumPanelStride]
					avx512ApplyPackedOutputFloat32( //alt:f32|bf16|f16
						//alt:f64 avx512ApplyPackedOutputFloat64(
						accumSlice, outputMatrix,
						true,
						accumPanelStride,
						lhsPanelRowIdx, rhsPanelColIdx,
						rhsCrossSize,
						lhsPanelHeight, rhsPanelWidth)
					if hasEpilogue {
						matmul.ApplyEpilogueTile(
							outputMatrix, rhsCrossSize,
							lhsPanelRowIdx, lhsPanelRowIdx+lhsPanelHeight,
							rhsPanelColIdx, rhsPanelColIdx+rhsPanelWidth,
							epilogue,
						)
					}
				}
				lhsPanelRowIdx += lhsPanelHeight
			}
		}
		rhsPanelColIdx += rhsPanelWidth
	}
}

// avx512PrepackRHSFloat32 pre-packs the RHS matrix into a single flat buffer and returns panel slices.
func avx512PrepackRHSFloat32( //alt:f32
	//alt:bf16 func avx512PrepackRHSBFloat16(
	//alt:f16 func avx512PrepackRHSFloat16(
	//alt:f64 func avx512PrepackRHSFloat64(
	backend *gobackend.Backend,
	layout dot.Layout,
	rhs []float32, //alt:f32
	//alt:bf16 rhs []bfloat16.BFloat16,
	//alt:f16 rhs []float16.Float16,
	//alt:f64 rhs []float64,
	batchSize, rhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	constData *gobackend.ConstantData,
) (*gobackend.Buffer, [][]float32) { //alt:f32
	//alt:bf16 ) (*gobackend.Buffer, [][]bfloat16.BFloat16) {
	//alt:f16 ) (*gobackend.Buffer, [][]float16.Float16) {
	//alt:f64 ) (*gobackend.Buffer, [][]float64) {
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
	rhsPanelsPerBatch := numKPanels * numColPanels
	rhsBatchStride := rhsCrossSize * contractingSize

	totalElements := 0
	for colPanelIdx := range numColPanels {
		rhsPanelColIdx := colPanelIdx * params.RHSPanelCrossSize
		rhsPanelWidth := min(params.RHSPanelCrossSize, rhsCrossSize-rhsPanelColIdx)
		numStrips := (rhsPanelWidth + params.RHSL1KernelCols - 1) / params.RHSL1KernelCols
		for kPanelIdx := range numKPanels {
			contractingPanelIdx := kPanelIdx * params.PanelContractingSize
			contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
			paddedK := contractingPanelWidth //alt:f32|f16|f64
			//alt:bf16 paddedK := avx512BFloat16PaddedK(contractingPanelWidth)
			totalElements += paddedK * numStrips * params.RHSL1KernelCols
		}
	}
	totalElements *= batchSize

	ref, flatBuf, ok := GetExactBuffer[float32](backend, totalElements, constData) //alt:f32
	//alt:bf16 ref, flatBuf, ok := GetExactBuffer[bfloat16.BFloat16](backend, totalElements, constData)
	//alt:f16 ref, flatBuf, ok := GetExactBuffer[float16.Float16](backend, totalElements, constData)
	//alt:f64 ref, flatBuf, ok := GetExactBuffer[float64](backend, totalElements, constData)
	if !ok {
		return nil, nil
	}

	panels := make([][]float32, batchSize*rhsPanelsPerBatch) //alt:f32
	//alt:bf16 panels := make([][]bfloat16.BFloat16, batchSize*rhsPanelsPerBatch)
	//alt:f16 panels := make([][]float16.Float16, batchSize*rhsPanelsPerBatch)
	//alt:f64 panels := make([][]float64, batchSize*rhsPanelsPerBatch)

	offset := 0
	rhsFlatIdx := 0
	for b := range batchSize {
		batchRHS := rhs[rhsFlatIdx : rhsFlatIdx+rhsBatchStride]
		for colPanelIdx := range numColPanels {
			rhsPanelColIdx := colPanelIdx * params.RHSPanelCrossSize
			rhsPanelWidth := min(params.RHSPanelCrossSize, rhsCrossSize-rhsPanelColIdx)
			numStrips := (rhsPanelWidth + params.RHSL1KernelCols - 1) / params.RHSL1KernelCols
			for kPanelIdx := range numKPanels {
				contractingPanelIdx := kPanelIdx * params.PanelContractingSize
				contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
				paddedK := contractingPanelWidth //alt:f32|f16|f64
				//alt:bf16 paddedK := avx512BFloat16PaddedK(contractingPanelWidth)
				panelLen := paddedK * numStrips * params.RHSL1KernelCols
				panelBuf := flatBuf[offset : offset+panelLen]
				offset += panelLen

				if layout == dot.LayoutNonTransposed {
					avx512PackRHSNonTransposed(batchRHS, panelBuf, contractingPanelIdx, rhsPanelColIdx, rhsCrossSize, contractingPanelWidth, rhsPanelWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
					//alt:bf16 avx512PackRHSNonTransposedBFloat16(batchRHS, panelBuf, contractingPanelIdx, rhsPanelColIdx, rhsCrossSize, contractingPanelWidth, rhsPanelWidth, params.RHSL1KernelCols)
				} else {
					avx512PackLHSKernelRows4(batchRHS, panelBuf, rhsPanelColIdx, contractingPanelIdx, contractingSize, rhsPanelWidth, contractingPanelWidth, params.RHSL1KernelCols) //alt:f32|f16|f64
					//alt:bf16 avx512PackLHSBFloat16(batchRHS, panelBuf, rhsPanelColIdx, contractingPanelIdx, contractingSize, rhsPanelWidth, contractingPanelWidth, params.RHSL1KernelCols)
				}
				panels[b*rhsPanelsPerBatch+kPanelIdx*numColPanels+colPanelIdx] = panelBuf
			}
		}
		rhsFlatIdx += rhsBatchStride
	}
	return ref, panels
}

// avx512PrepackLHSFloat32 pre-packs the LHS matrix into a single flat buffer and returns panel slices.
func avx512PrepackLHSFloat32( //alt:f32
	//alt:bf16 func avx512PrepackLHSBFloat16(
	//alt:f16 func avx512PrepackLHSFloat16(
	//alt:f64 func avx512PrepackLHSFloat64(
	backend *gobackend.Backend,
	lhs []float32, //alt:f32
	//alt:bf16 lhs []bfloat16.BFloat16,
	//alt:f16 lhs []float16.Float16,
	//alt:f64 lhs []float64,
	batchSize, lhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	constData *gobackend.ConstantData,
) (*gobackend.Buffer, [][]float32) { //alt:f32
	//alt:bf16 ) (*gobackend.Buffer, [][]bfloat16.BFloat16) {
	//alt:f16 ) (*gobackend.Buffer, [][]float16.Float16) {
	//alt:f64 ) (*gobackend.Buffer, [][]float64) {
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numRowPanels := (lhsCrossSize + params.LHSPanelCrossSize - 1) / params.LHSPanelCrossSize
	lhsPanelsPerBatch := numKPanels * numRowPanels
	lhsBatchStride := lhsCrossSize * contractingSize

	totalElements := 0
	for rowPanelIdx := range numRowPanels {
		lhsPanelRowIdx := rowPanelIdx * params.LHSPanelCrossSize
		lhsPanelHeight := min(params.LHSPanelCrossSize, lhsCrossSize-lhsPanelRowIdx)
		numStrips := (lhsPanelHeight + params.LHSL1KernelRows - 1) / params.LHSL1KernelRows
		for kPanelIdx := range numKPanels {
			contractingPanelIdx := kPanelIdx * params.PanelContractingSize
			contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
			paddedK := contractingPanelWidth //alt:f32|f16|f64
			//alt:bf16 paddedK := avx512BFloat16PaddedK(contractingPanelWidth)
			totalElements += paddedK * numStrips * params.LHSL1KernelRows
		}
	}
	totalElements *= batchSize

	ref, flatBuf, ok := GetExactBuffer[float32](backend, totalElements, constData) //alt:f32
	//alt:bf16 ref, flatBuf, ok := GetExactBuffer[bfloat16.BFloat16](backend, totalElements, constData)
	//alt:f16 ref, flatBuf, ok := GetExactBuffer[float16.Float16](backend, totalElements, constData)
	//alt:f64 ref, flatBuf, ok := GetExactBuffer[float64](backend, totalElements, constData)
	if !ok {
		return nil, nil
	}

	panels := make([][]float32, batchSize*lhsPanelsPerBatch) //alt:f32
	//alt:bf16 panels := make([][]bfloat16.BFloat16, batchSize*lhsPanelsPerBatch)
	//alt:f16 panels := make([][]float16.Float16, batchSize*lhsPanelsPerBatch)
	//alt:f64 panels := make([][]float64, batchSize*lhsPanelsPerBatch)

	offset := 0
	lhsFlatIdx := 0
	for b := range batchSize {
		batchLHS := lhs[lhsFlatIdx : lhsFlatIdx+lhsBatchStride]
		for rowPanelIdx := range numRowPanels {
			lhsPanelRowIdx := rowPanelIdx * params.LHSPanelCrossSize
			lhsPanelHeight := min(params.LHSPanelCrossSize, lhsCrossSize-lhsPanelRowIdx)
			numStrips := (lhsPanelHeight + params.LHSL1KernelRows - 1) / params.LHSL1KernelRows
			for kPanelIdx := range numKPanels {
				contractingPanelIdx := kPanelIdx * params.PanelContractingSize
				contractingPanelWidth := min(params.PanelContractingSize, contractingSize-contractingPanelIdx)
				paddedK := contractingPanelWidth //alt:f32|f16|f64
				//alt:bf16 paddedK := avx512BFloat16PaddedK(contractingPanelWidth)
				panelLen := paddedK * numStrips * params.LHSL1KernelRows
				panelBuf := flatBuf[offset : offset+panelLen]
				offset += panelLen

				avx512PackLHSKernelRows4(batchLHS, panelBuf, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows) //alt:f32|f16|f64
				//alt:bf16 avx512PackLHSBFloat16(batchLHS, panelBuf, lhsPanelRowIdx, contractingPanelIdx, contractingSize, lhsPanelHeight, contractingPanelWidth, params.LHSL1KernelRows)
				panels[b*lhsPanelsPerBatch+kPanelIdx*numRowPanels+rowPanelIdx] = panelBuf
			}
		}
		lhsFlatIdx += lhsBatchStride
	}
	return ref, panels
}

// avx512LargeKernelFloat32 implements a kernel of the matrix multiplication for
// a lhs and rhs packed panels into an intermediate output panel.
//
// Memory safety note: We use raw unsafe pointers to avoid bounds-checking (BCE) overhead
// in the inner loops. Because the caller (parent function on the stack) owns and holds references
// to packedLHS, packedRHS, and packedOutput throughout execution, they remain reachable and
// do not need runtime.KeepAlive() calls at the end.
func avx512LargeKernelFloat32( //alt:f32
	//alt:bf16 func avx512LargeKernelBFloat16(
	//alt:f16 func avx512LargeKernelFloat16(
	//alt:f64 func avx512LargeKernelFloat64(
	packedLHS, packedRHS []float32, //alt:f32
	//alt:bf16 packedLHS, packedRHS []bfloat16.BFloat16,
	//alt:f16 packedLHS, packedRHS []float16.Float16,
	//alt:f64 packedLHS, packedRHS []float64,
	packedOutput []float32, //alt:f32|bf16|f16
	//alt:f64 packedOutput []float64,
	lhsPanelRows, rhsPanelCols int,
	contractingLen int,
	lhsActiveRows, rhsActiveCols int,
	accumulate bool,
) {
	defer func() {
		runtime.KeepAlive(packedLHS)
		runtime.KeepAlive(packedRHS)
		runtime.KeepAlive(packedOutput)
	}()
	_ = lhsPanelRows // Not needed.

	const (
		// These must match params.LHSL1KernelRows and params.RHSL1KernelCols.
		kernelRows = 4  //alt:f32|bf16|f16|f64
		kernelCols = 32 //alt:f32|bf16|f16
		//alt:f64 kernelCols = 16
		outputNumLanes = 16 //alt:f32|bf16|f16
		//alt:f64 outputNumLanes = 8
		bytesPerInputElement = 4 //alt:f32
		//alt:bf16 bytesPerInputElement = 2
		//alt:f16 bytesPerInputElement = 2
		//alt:f64 bytesPerInputElement = 8
		bytesPerOutputElement = 4 //alt:f32|bf16|f16
		//alt:f64 bytesPerOutputElement = 8
	)

	maxRow := (lhsActiveRows + kernelRows - 1) / kernelRows * kernelRows
	maxCol := (rhsActiveCols + kernelCols - 1) / kernelCols * kernelCols

	// BCE / bounds checks before unsafe pointer arithmetic.
	_ = packedLHS[contractingLen*maxRow-1]
	_ = packedRHS[contractingLen*maxCol-1]
	_ = packedOutput[(maxRow-1)*rhsPanelCols+maxCol-1]

	outputBasePtr := unsafe.Pointer(unsafe.SliceData(packedOutput))
	rhsBasePtr := unsafe.Pointer(unsafe.SliceData(packedRHS))
	lhsBasePtr := unsafe.Pointer(unsafe.SliceData(packedLHS))

	// Loop 1 (ir): Micro-Kernel Rows (Mr == lhsL1BlockRows)
	for lhsRowIdx := 0; lhsRowIdx < lhsActiveRows; lhsRowIdx += kernelRows {
		// Loop 2 (jr): Micro-Kernel Columns (Nr == rhsL1BlockCols)
		for rhsColIdx := 0; rhsColIdx < rhsActiveCols; rhsColIdx += kernelCols {
			// Output index calculation (relative to panel)
			outputRowStart := lhsRowIdx
			outputColStart := rhsColIdx
			outputStride := rhsPanelCols

			// ---------------------------------------------------------
			// MICRO KERNEL BODY
			// ---------------------------------------------------------

			// ---------------------------------------------------------
			// 2. Initialize Accumulators (Registers) to 0.0
			// ---------------------------------------------------------
			// We use 4 rows (Mr) worth of registers at a time.
			accum_lhs0_rhs0 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs0_rhs0 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs0_rhs1 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs0_rhs1 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs1_rhs0 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs1_rhs0 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs1_rhs1 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs1_rhs1 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs2_rhs0 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs2_rhs0 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs2_rhs1 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs2_rhs1 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs3_rhs0 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs3_rhs0 := archsimd.BroadcastFloat64x8(0.0)
			accum_lhs3_rhs1 := archsimd.BroadcastFloat32x16(0.0) //alt:f32|bf16|f16
			//alt:f64 accum_lhs3_rhs1 := archsimd.BroadcastFloat64x8(0.0)

			// ------------------------------------------------------------
			// Eliminate bound checks (BCE is not working well enough)
			// ------------------------------------------------------------

			// 1. Calculate the total range the loop will touch
			idxLHS := lhsRowIdx * contractingLen
			idxRHS := rhsColIdx * contractingLen

			// Get the base pointers once
			rhsRowPtr := unsafe.Add(rhsBasePtr, uintptr(idxRHS*bytesPerInputElement))
			lhsRowPtr := unsafe.Add(lhsBasePtr, uintptr(idxLHS*bytesPerInputElement))

			rOffset := uintptr(0)
			lOffset := uintptr(0)

			// Pre-calculate strides **in bytes**
			rhsStride := uintptr(kernelCols * bytesPerInputElement)
			lhsStride := uintptr(kernelRows * bytesPerInputElement)
			rhsRegisterStride := uintptr(outputNumLanes * bytesPerInputElement)
			//alt:bf16|f16 _ = rhsRegisterStride  // Not used by bf16/f16 path, since we load only one 512-bit register at a time.

			// ---------------------------------------------------------
			// 3. The K-Loop (Dot Product)
			// ---------------------------------------------------------
			for range contractingLen {
				// Load RHS (Broadcasting/Streaming)
				rhsPtr0 := unsafe.Add(rhsRowPtr, rOffset)
				rhsPtr1 := unsafe.Add(rhsPtr0, rhsRegisterStride)                //alt:f32|f64
				rhsVec0 := archsimd.LoadFloat32x16Array((*[16]float32)(rhsPtr0)) //alt:f32
				//alt:f64 rhsVec0 := archsimd.LoadFloat64x8Array((*[8]float64)(rhsPtr0))
				rhsVec1 := archsimd.LoadFloat32x16Array((*[16]float32)(rhsPtr1)) //alt:f32
				//alt:f64 rhsVec1 := archsimd.LoadFloat64x8Array((*[8]float64)(rhsPtr1))
				//alt:bf16 rhsBF16 := bfloat16.LoadBFloat16x32((*[32]bfloat16.BFloat16)(rhsPtr0))
				//alt:bf16 rhsVec0, rhsVec1 := rhsBF16.ToFloat32()
				//alt:f16 rhsF16 := float16.LoadFloat16x32((*[32]float16.Float16)(rhsPtr0))
				//alt:f16 rhsVec0, rhsVec1 := rhsF16.ToFloat32()
				rOffset += rhsStride

				lhsPtr := unsafe.Add(lhsRowPtr, lOffset)

				// Row 0
				lhsVal0 := *((*float32)(lhsPtr)) //alt:f32
				//alt:bf16 lhsVal0 := ((*bfloat16.BFloat16)(lhsPtr)).Float32()
				//alt:f16 lhsVal0 := ((*float16.Float16)(lhsPtr)).Float32()
				//alt:f64 lhsVal0 := *((*float64)(lhsPtr))
				lhsVec0 := archsimd.BroadcastFloat32x16(lhsVal0) //alt:f32|bf16|f16
				//alt:f64 lhsVec0 := archsimd.BroadcastFloat64x8(lhsVal0)
				accum_lhs0_rhs0 = rhsVec0.MulAdd(lhsVec0, accum_lhs0_rhs0) //alt:f32|bf16|f16|f64
				accum_lhs0_rhs1 = rhsVec1.MulAdd(lhsVec0, accum_lhs0_rhs1) //alt:f32|bf16|f16|f64

				// Row 1
				lhsVal1 := *((*float32)(unsafe.Add(lhsPtr, bytesPerInputElement))) //alt:f32
				//alt:bf16 lhsVal1 := ((*bfloat16.BFloat16)(unsafe.Add(lhsPtr, bytesPerInputElement))).Float32()
				//alt:f16 lhsVal1 := ((*float16.Float16)(unsafe.Add(lhsPtr, bytesPerInputElement))).Float32()
				//alt:f64 lhsVal1 := *((*float64)(unsafe.Add(lhsPtr, bytesPerInputElement)))
				lhsVec1 := archsimd.BroadcastFloat32x16(lhsVal1) //alt:f32|bf16|f16
				//alt:f64 lhsVec1 := archsimd.BroadcastFloat64x8(lhsVal1)
				accum_lhs1_rhs0 = rhsVec0.MulAdd(lhsVec1, accum_lhs1_rhs0) //alt:f32|bf16|f16|f64
				accum_lhs1_rhs1 = rhsVec1.MulAdd(lhsVec1, accum_lhs1_rhs1) //alt:f32|bf16|f16|f64

				// Row 2
				lhsVal2 := *((*float32)(unsafe.Add(lhsPtr, 2*bytesPerInputElement))) //alt:f32
				//alt:bf16 lhsVal2 := ((*bfloat16.BFloat16)(unsafe.Add(lhsPtr, 2*bytesPerInputElement))).Float32()
				//alt:f16 lhsVal2 := ((*float16.Float16)(unsafe.Add(lhsPtr, 2*bytesPerInputElement))).Float32()
				//alt:f64 lhsVal2 := *((*float64)(unsafe.Add(lhsPtr, 2*bytesPerInputElement)))
				lhsVec2 := archsimd.BroadcastFloat32x16(lhsVal2) //alt:f32|bf16|f16
				//alt:f64 lhsVec2 := archsimd.BroadcastFloat64x8(lhsVal2)
				accum_lhs2_rhs0 = rhsVec0.MulAdd(lhsVec2, accum_lhs2_rhs0) //alt:f32|bf16|f16|f64
				accum_lhs2_rhs1 = rhsVec1.MulAdd(lhsVec2, accum_lhs2_rhs1) //alt:f32|bf16|f16|f64

				// Row 3
				lhsVal3 := *((*float32)(unsafe.Add(lhsPtr, 3*bytesPerInputElement))) //alt:f32
				//alt:bf16 lhsVal3 := ((*bfloat16.BFloat16)(unsafe.Add(lhsPtr, 3*bytesPerInputElement))).Float32()
				//alt:f16 lhsVal3 := ((*float16.Float16)(unsafe.Add(lhsPtr, 3*bytesPerInputElement))).Float32()
				//alt:f64 lhsVal3 := *((*float64)(unsafe.Add(lhsPtr, 3*bytesPerInputElement)))
				lhsVec3 := archsimd.BroadcastFloat32x16(lhsVal3) //alt:f32|bf16|f16
				//alt:f64 lhsVec3 := archsimd.BroadcastFloat64x8(lhsVal3)
				accum_lhs3_rhs0 = rhsVec0.MulAdd(lhsVec3, accum_lhs3_rhs0) //alt:f32|bf16|f16|f64
				accum_lhs3_rhs1 = rhsVec1.MulAdd(lhsVec3, accum_lhs3_rhs1) //alt:f32|bf16|f16|f64

				lOffset += lhsStride
			}

			// ---------------------------------------------------------
			// 4. Write Back to Output
			// ---------------------------------------------------------
			outputIdx0 := uintptr((outputRowStart*outputStride + outputColStart) * bytesPerOutputElement)
			rowByteStride := uintptr(rhsPanelCols * bytesPerOutputElement)
			outPtr0 := unsafe.Add(outputBasePtr, outputIdx0)
			outPtr1 := unsafe.Add(outPtr0, rowByteStride)
			outPtr2 := unsafe.Add(outPtr1, rowByteStride)
			outPtr3 := unsafe.Add(outPtr2, rowByteStride)
			registerStride := uintptr(outputNumLanes * bytesPerOutputElement) // It should be 64 bytes (512 bits) for AVX512.

			if !accumulate {
				accum_lhs0_rhs0.StoreArray((*[16]float32)(outPtr0)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs0_rhs0.StoreArray((*[8]float64)(outPtr0))
				accum_lhs0_rhs1.StoreArray((*[16]float32)(unsafe.Add(outPtr0, registerStride))) //alt:f32|bf16|f16
				//alt:f64 accum_lhs0_rhs1.StoreArray((*[8]float64)(unsafe.Add(outPtr0, registerStride)))
				accum_lhs1_rhs0.StoreArray((*[16]float32)(outPtr1)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs1_rhs0.StoreArray((*[8]float64)(outPtr1))
				accum_lhs1_rhs1.StoreArray((*[16]float32)(unsafe.Add(outPtr1, registerStride))) //alt:f32|bf16|f16
				//alt:f64 accum_lhs1_rhs1.StoreArray((*[8]float64)(unsafe.Add(outPtr1, registerStride)))
				accum_lhs2_rhs0.StoreArray((*[16]float32)(outPtr2)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs2_rhs0.StoreArray((*[8]float64)(outPtr2))
				accum_lhs2_rhs1.StoreArray((*[16]float32)(unsafe.Add(outPtr2, registerStride))) //alt:f32|bf16|f16
				//alt:f64 accum_lhs2_rhs1.StoreArray((*[8]float64)(unsafe.Add(outPtr2, registerStride)))
				accum_lhs3_rhs0.StoreArray((*[16]float32)(outPtr3)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs3_rhs0.StoreArray((*[8]float64)(outPtr3))
				accum_lhs3_rhs1.StoreArray((*[16]float32)(unsafe.Add(outPtr3, registerStride))) //alt:f32|bf16|f16
				//alt:f64 accum_lhs3_rhs1.StoreArray((*[8]float64)(unsafe.Add(outPtr3, registerStride)))
			} else {
				accum_lhs0_rhs0.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr0))).StoreArray((*[16]float32)(outPtr0)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs0_rhs0.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr0))).StoreArray((*[8]float64)(outPtr0))
				outPtr0Hi := unsafe.Add(outPtr0, registerStride)
				accum_lhs0_rhs1.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr0Hi))).StoreArray((*[16]float32)(outPtr0Hi)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs0_rhs1.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr0Hi))).StoreArray((*[8]float64)(outPtr0Hi))
				accum_lhs1_rhs0.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr1))).StoreArray((*[16]float32)(outPtr1)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs1_rhs0.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr1))).StoreArray((*[8]float64)(outPtr1))
				outPtr1Hi := unsafe.Add(outPtr1, registerStride)
				accum_lhs1_rhs1.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr1Hi))).StoreArray((*[16]float32)(outPtr1Hi)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs1_rhs1.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr1Hi))).StoreArray((*[8]float64)(outPtr1Hi))
				accum_lhs2_rhs0.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr2))).StoreArray((*[16]float32)(outPtr2)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs2_rhs0.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr2))).StoreArray((*[8]float64)(outPtr2))
				outPtr2Hi := unsafe.Add(outPtr2, registerStride)
				accum_lhs2_rhs1.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr2Hi))).StoreArray((*[16]float32)(outPtr2Hi)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs2_rhs1.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr2Hi))).StoreArray((*[8]float64)(outPtr2Hi))
				accum_lhs3_rhs0.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr3))).StoreArray((*[16]float32)(outPtr3)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs3_rhs0.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr3))).StoreArray((*[8]float64)(outPtr3))
				outPtr3Hi := unsafe.Add(outPtr3, registerStride)
				accum_lhs3_rhs1.Add(archsimd.LoadFloat32x16Array((*[16]float32)(outPtr3Hi))).StoreArray((*[16]float32)(outPtr3Hi)) //alt:f32|bf16|f16
				//alt:f64 accum_lhs3_rhs1.Add(archsimd.LoadFloat64x8Array((*[8]float64)(outPtr3Hi))).StoreArray((*[8]float64)(outPtr3Hi))
			}
		}
	}
}

// avx512LargeNTiledCachedRHSFloat32 executes a single-batch cached-RHS prefill GEMM (M >= 64)
// by parallelizing across disjoint N strip blocks, packing LHS once in parallel per M-block,
// and accumulating all K-panels into a worker-private L2-resident buffer before applying
// bias/activation and storing directly (via DirectTileStore or into output).
func avx512LargeNTiledCachedRHSFloat32( //alt:f32
	//alt:bf16 func avx512LargeNTiledCachedRHSBFloat16(
	//alt:f16 func avx512LargeNTiledCachedRHSFloat16(
	//alt:f64 func avx512LargeNTiledCachedRHSFloat64(
	backend *gobackend.Backend,
	lhs []float32, //alt:f32
	//alt:bf16 lhs []bfloat16.BFloat16,
	//alt:f16 lhs []float16.Float16,
	//alt:f64 lhs []float64,
	output []float32, //alt:f32|bf16|f16
	//alt:f64 output []float64,
	lhsCrossSize, rhsCrossSize, contractingSize int,
	params matmul.CacheParams,
	maxWorkers int,
	cachedRHSPanels [][]float32, //alt:f32
	//alt:bf16 cachedRHSPanels [][]bfloat16.BFloat16,
	//alt:f16 cachedRHSPanels [][]float16.Float16,
	//alt:f64 cachedRHSPanels [][]float64,
	epilogue matmul.Epilogue[float32], //alt:f32|bf16|f16
	//alt:f64 epilogue matmul.Epilogue[float64],
) bool {
	// Fast path for AVX512_BF16: direct-LHS 6x64/6x32 microkernel reads raw row-major BF16 LHS
	// with zero PackLHS, zero packedLHS allocation, and worker-affine ParallelizeChunksUpTo.
	//alt:bf16 if avx512LargeNTiledCachedRHSBFloat16Direct(backend, lhs, output, lhsCrossSize, rhsCrossSize, contractingSize, params, maxWorkers, cachedRHSPanels, epilogue) {
	//alt:bf16 	return true
	//alt:bf16 }

	mr := params.LHSL1KernelRows
	nr := params.RHSL1KernelCols
	var blkBuf [256]avx512NTiledColBlock
	blocks, maxBlkStrips := avx512BuildNTiledColBlocks(blkBuf[:0], rhsCrossSize, nr, maxWorkers)
	if len(blocks) == 0 {
		return false
	}
	maxBlkCols := maxBlkStrips * nr
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
	stripsPerColPanel := params.RHSPanelCrossSize / nr
	paddedPanelK := params.PanelContractingSize //alt:f32|f16|f64
	//alt:bf16 paddedPanelK := avx512BFloat16PaddedK(params.PanelContractingSize)

	inElemBytes := 4 //alt:f32
	//alt:bf16|f16 inElemBytes := 2
	//alt:f64 inElemBytes := 8
	outElemBytes := 4 //alt:f32|bf16|f16
	//alt:f64 outElemBytes := 8

	// Size mBlock so per-worker accum fits in <= 512 KiB L2 and shared packedLHS fits in <= 32 MiB.
	mBlock := (512 * 1024) / (maxBlkCols * outElemBytes)
	maxMByLHS := (32 * 1024 * 1024) / max(1, numKPanels*paddedPanelK*inElemBytes)
	if maxMByLHS < mBlock {
		mBlock = maxMByLHS
	}
	mBlock = (mBlock / 32) * 32
	if mBlock < 64 {
		mBlock = 64
	}
	if mBlock > lhsCrossSize {
		mBlock = lhsCrossSize
	}

	paddedMBlockMax := ((mBlock + mr - 1) / mr) * mr
	lhsPanelElems := paddedMBlockMax * paddedPanelK
	packedLHSRef, packedLHSFlat, ok := GetBuffer[float32](backend, numKPanels*lhsPanelElems) //alt:f32
	//alt:bf16 packedLHSRef, packedLHSFlat, ok := GetBuffer[bfloat16.BFloat16](backend, numKPanels*lhsPanelElems)
	//alt:f16 packedLHSRef, packedLHSFlat, ok := GetBuffer[float16.Float16](backend, numKPanels*lhsPanelElems)
	//alt:f64 packedLHSRef, packedLHSFlat, ok := GetBuffer[float64](backend, numKPanels*lhsPanelElems)
	if !ok {
		return false
	}
	defer ReleaseBuffer(packedLHSRef)

	// Sub-tile M only when N has fewer blocks than maxWorkers (e.g. N=256 -> 8 strips on 16 cores)
	// so every worker is saturated without re-streaming large weight matrices multiple times from DRAM.
	mSubRows := mBlock
	if len(blocks) < maxWorkers && mBlock >= 64 {
		targetMSubs := min(max(1, mBlock/32), (maxWorkers+len(blocks)-1)/len(blocks))
		sub := ((mBlock/targetMSubs + 31) / 32) * 32
		if sub < 32 {
			sub = 32
		}
		if sub < mBlock {
			mSubRows = sub
		}
	}

	workers := min(maxWorkers, len(blocks)*((mBlock+mSubRows-1)/mSubRows))
	paddedMSubMax := ((mSubRows + mr - 1) / mr) * mr
	accumElems := paddedMSubMax * maxBlkCols
	hasEpilogue := epilogue.HasWork()
	directStore := epilogue.DirectTileStore

	for mBase := 0; mBase < lhsCrossSize; mBase += mBlock {
		mBlockRows := min(mBlock, lhsCrossSize-mBase)
		// Step 1: Pack LHS [mBase : mBase+mBlockRows, 0:K] once in parallel across (kp, mTile).
		const mTilePack = 64
		mTiles := (mBlockRows + mTilePack - 1) / mTilePack
		totalPack := numKPanels * mTiles
		backend.Scheduler.ParallelizeChunksUpTo(totalPack, 1, maxWorkers, func(start, end int) {
			for task := start; task < end; task++ {
				kp := task / mTiles
				mt := task % mTiles
				kStart := kp * params.PanelContractingSize
				kWidth := min(params.PanelContractingSize, contractingSize-kStart)
				pK := kWidth //alt:f32|f16|f64
				//alt:bf16 pK := avx512BFloat16PaddedK(kWidth)
				mOff := mt * mTilePack
				mRows := min(mTilePack, mBlockRows-mOff)
				dst := packedLHSFlat[kp*lhsPanelElems+mOff*pK:]
				avx512PackLHSKernelRows4(lhs, dst, mBase+mOff, kStart, contractingSize, mRows, kWidth, mr) //alt:f32|f16|f64
				//alt:bf16 avx512PackLHSBFloat16(lhs, dst, mBase+mOff, kStart, contractingSize, mRows, kWidth, mr)
			}
		})

		// Step 2: Stream (colBlock, mSub) tasks with worker-affine partitioning and K outer
		// into private L2 accum so consecutive layers preserve L2/L3 locality and weights stay hot.
		numMSubs := (mBlockRows + mSubRows - 1) / mSubRows
		totalTasks := numMSubs * len(blocks)
		backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, min(workers, totalTasks), func(start, end int) {
			accumRef, accum, aOK := GetBuffer[float32](backend, accumElems) //alt:f32|bf16|f16
			//alt:f64 accumRef, accum, aOK := GetBuffer[float64](backend, accumElems)
			if !aOK {
				return
			}
			defer ReleaseBuffer(accumRef)

			for taskIdx := start; taskIdx < end; taskIdx++ {
				bIdx := taskIdx / numMSubs
				mSubIdx := taskIdx % numMSubs
				mSubStart := mSubIdx * mSubRows
				mSubCount := min(mSubRows, mBlockRows-mSubStart)
				blk := blocks[bIdx]
				wCols := (blk.stripEnd - blk.stripStart) * nr
				for kp := range numKPanels {
					kStart := kp * params.PanelContractingSize
					kWidth := min(params.PanelContractingSize, contractingSize-kStart)
					pK := kWidth //alt:f32|f16|f64
					//alt:bf16 pK := avx512BFloat16PaddedK(kWidth)
					lhsPanel := packedLHSFlat[kp*lhsPanelElems+mSubStart*pK:]
					accumulate := kp > 0
					for s := blk.stripStart; s < blk.stripEnd; {
						cpIdx := s / stripsPerColPanel
						segEnd := min(blk.stripEnd, (cpIdx+1)*stripsPerColPanel)
						stripInPanel := s % stripsPerColPanel
						segCols := (segEnd - s) * nr
						segColOff := (s - blk.stripStart) * nr
						rhsPanel := cachedRHSPanels[kp*numColPanels+cpIdx]
						rhsSlice := rhsPanel[stripInPanel*pK*nr:]
						for mOff := 0; mOff < mSubCount; mOff += 256 {
							mRows := min(256, mSubCount-mOff)
							avx512LargeKernelFloat32Asm( //alt:f32
								//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
								//alt:f16 avx512LargeKernelFloat16Asm(
								//alt:f64 avx512LargeKernelFloat64Asm(
								lhsPanel[mOff*pK:], rhsSlice,
								accum[mOff*wCols+segColOff:],
								mRows, wCols,
								kWidth,
								mRows, segCols,
								accumulate,
							)
						}
						s = segEnd
					}
				}
				rowStart := mBase + mSubStart
				rowEnd := rowStart + mSubCount
				if hasEpilogue {
					matmul.ApplyEpilogueLocalTile(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols, epilogue)
				}
				if directStore != nil {
					directStore(accum, wCols, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
				} else {
					for r := range mSubCount {
						dstOff := (rowStart+r)*rhsCrossSize + blk.colStart
						copy(output[dstOff:dstOff+blk.validCols], accum[r*wCols:r*wCols+blk.validCols])
					}
					if epilogue.TilePostStore != nil {
						epilogue.TilePostStore(output, rhsCrossSize, rowStart, rowEnd, blk.colStart, blk.colStart+blk.validCols)
					}
				}
			}
		})
	}
	return true
}

// avx512LargeGatedMultiFloat32 executes a fused gated 2-target MLP:
//
//	out = ep0(lhs @ W0) * ep1(lhs @ W1)
//
// for cached-RHS single-batch prefill (M >= 64), packing LHS once in parallel and multiplying
// both targets' L2-resident accumulators in-place before storing directly (eliminating both
// intermediate full-tensor outputs and the separate Mul op).
func avx512LargeGatedMultiFloat32( //alt:f32
	//alt:bf16 func avx512LargeGatedMultiBFloat16(
	//alt:f16 func avx512LargeGatedMultiFloat16(
	//alt:f64 func avx512LargeGatedMultiFloat64(
	backend *gobackend.Backend,
	layout dot.Layout,
	lhs []float32, //alt:f32
	//alt:bf16 lhs []bfloat16.BFloat16,
	//alt:f16 lhs []float16.Float16,
	//alt:f64 lhs []float64,
	batchSize, lhsCrossSize, contractingSize int,
	target0, target1 matmul.MultiRHSTarget[float32, float32], //alt:f32
	//alt:bf16 target0, target1 matmul.MultiRHSTarget[bfloat16.BFloat16, float32],
	//alt:f16 target0, target1 matmul.MultiRHSTarget[float16.Float16, float32],
	//alt:f64 target0, target1 matmul.MultiRHSTarget[float64, float64],
	out []float32, //alt:f32|bf16|f16
	//alt:f64 out []float64,
	directTileStore func(tile []float32, tileStride, rowStart, rowEnd, colStart, colEnd int), //alt:f32|bf16|f16
	//alt:f64 directTileStore func(tile []float64, tileStride, rowStart, rowEnd, colStart, colEnd int),
) bool {
	minGatedM := 8 //alt:f32|f16|f64
	//alt:bf16 minGatedM := 8
	//alt:bf16 if AVX512UseBF16 {
	//alt:bf16 	minGatedM = 2
	//alt:bf16 }
	if !AVX512UseAsm || batchSize != 1 || lhsCrossSize < minGatedM || backend == nil || backend.Scheduler == nil {
		return false
	}
	rhsCrossSize := target0.RHSCrossSize
	if rhsCrossSize != target1.RHSCrossSize || rhsCrossSize <= 0 || contractingSize <= 0 {
		return false
	}
	if len(target0.Epilogue.Residual) > 0 || len(target1.Epilogue.Residual) > 0 {
		return false
	}
	if target0.NodeData == nil || target0.NodeData.RHSConstantData == nil ||
		target1.NodeData == nil || target1.NodeData.RHSConstantData == nil {
		return false
	}
	params := AVX512ParamsFloat32 //alt:f32
	//alt:bf16 params := AVX512ParamsBFloat16
	//alt:f16 params := AVX512ParamsFloat16
	//alt:f64 params := AVX512ParamsFloat64
	mr := params.LHSL1KernelRows
	nr := params.RHSL1KernelCols

	flops := 2 * lhsCrossSize * rhsCrossSize * contractingSize
	maxWorkers := min(
		backend.Scheduler.AdjustedMaxParallelism(),
		max(1, (flops+matmul.MinCachedLargeMatMulFlopsPerWorker-1)/matmul.MinCachedLargeMatMulFlopsPerWorker),
	)
	//alt:bf16 if AVX512UseBF16 && lhsCrossSize <= 8 && maxWorkers > 1 {
	//alt:bf16 	maxWorkers = min(maxWorkers, backend.DRAMWorkers(2*rhsCrossSize*contractingSize*2))
	//alt:bf16 }
	if maxWorkers <= 1 || (rhsCrossSize+nr-1)/nr < maxWorkers {
		return false
	}

	cachedRHS0 := gobackend.GetOrSetCachedForm(target0.NodeData.RHSConstantData, func() [][]float32 { //alt:f32
		//alt:bf16 cachedRHS0 := gobackend.GetOrSetCachedForm(target0.NodeData.RHSConstantData, func() [][]bfloat16.BFloat16 {
		//alt:f16 cachedRHS0 := gobackend.GetOrSetCachedForm(target0.NodeData.RHSConstantData, func() [][]float16.Float16 {
		//alt:f64 cachedRHS0 := gobackend.GetOrSetCachedForm(target0.NodeData.RHSConstantData, func() [][]float64 {
		_, panels := avx512PrepackRHSFloat32(backend, layout, target0.RHS, 1, rhsCrossSize, contractingSize, params, target0.NodeData.RHSConstantData) //alt:f32
		//alt:bf16 _, panels := avx512PrepackRHSBFloat16(backend, layout, target0.RHS, 1, rhsCrossSize, contractingSize, params, target0.NodeData.RHSConstantData)
		//alt:f16 _, panels := avx512PrepackRHSFloat16(backend, layout, target0.RHS, 1, rhsCrossSize, contractingSize, params, target0.NodeData.RHSConstantData)
		//alt:f64 _, panels := avx512PrepackRHSFloat64(backend, layout, target0.RHS, 1, rhsCrossSize, contractingSize, params, target0.NodeData.RHSConstantData)
		return panels
	})
	cachedRHS1 := gobackend.GetOrSetCachedForm(target1.NodeData.RHSConstantData, func() [][]float32 { //alt:f32
		//alt:bf16 cachedRHS1 := gobackend.GetOrSetCachedForm(target1.NodeData.RHSConstantData, func() [][]bfloat16.BFloat16 {
		//alt:f16 cachedRHS1 := gobackend.GetOrSetCachedForm(target1.NodeData.RHSConstantData, func() [][]float16.Float16 {
		//alt:f64 cachedRHS1 := gobackend.GetOrSetCachedForm(target1.NodeData.RHSConstantData, func() [][]float64 {
		_, panels := avx512PrepackRHSFloat32(backend, layout, target1.RHS, 1, rhsCrossSize, contractingSize, params, target1.NodeData.RHSConstantData) //alt:f32
		//alt:bf16 _, panels := avx512PrepackRHSBFloat16(backend, layout, target1.RHS, 1, rhsCrossSize, contractingSize, params, target1.NodeData.RHSConstantData)
		//alt:f16 _, panels := avx512PrepackRHSFloat16(backend, layout, target1.RHS, 1, rhsCrossSize, contractingSize, params, target1.NodeData.RHSConstantData)
		//alt:f64 _, panels := avx512PrepackRHSFloat64(backend, layout, target1.RHS, 1, rhsCrossSize, contractingSize, params, target1.NodeData.RHSConstantData)
		return panels
	})
	if len(cachedRHS0) == 0 || len(cachedRHS1) == 0 {
		return false
	}

	// Fast path for AVX512_BF16: direct-LHS 6x64/6x32 microkernel reads raw row-major BF16 LHS
	// with zero PackLHS and worker-affine ParallelizeChunksUpTo scheduling.
	//alt:bf16 if avx512LargeGatedMultiBFloat16Direct(backend, lhs, lhsCrossSize, rhsCrossSize, contractingSize, params, maxWorkers, cachedRHS0, cachedRHS1, target0.Epilogue, target1.Epilogue, out, directTileStore) {
	//alt:bf16 	return true
	//alt:bf16 }

	var blkBuf [256]avx512NTiledColBlock
	blocks, maxBlkStrips := avx512BuildNTiledColBlocks(blkBuf[:0], rhsCrossSize, nr, maxWorkers)
	if len(blocks) == 0 {
		return false
	}
	maxBlkCols := maxBlkStrips * nr
	numKPanels := (contractingSize + params.PanelContractingSize - 1) / params.PanelContractingSize
	numColPanels := (rhsCrossSize + params.RHSPanelCrossSize - 1) / params.RHSPanelCrossSize
	stripsPerColPanel := params.RHSPanelCrossSize / nr
	paddedPanelK := params.PanelContractingSize //alt:f32|f16|f64
	//alt:bf16 paddedPanelK := avx512BFloat16PaddedK(params.PanelContractingSize)

	inElemBytes := 4 //alt:f32
	//alt:bf16|f16 inElemBytes := 2
	//alt:f64 inElemBytes := 8
	outElemBytes := 4 //alt:f32|bf16|f16
	//alt:f64 outElemBytes := 8

	// Two L2-resident accum buffers per worker (accum0 + accum1 <= 512 KiB total).
	mBlock := (256 * 1024) / (maxBlkCols * outElemBytes)
	maxMByLHS := (32 * 1024 * 1024) / max(1, numKPanels*paddedPanelK*inElemBytes)
	if maxMByLHS < mBlock {
		mBlock = maxMByLHS
	}
	mBlock = (mBlock / 32) * 32
	if mBlock < 64 {
		mBlock = 64
	}
	if mBlock > lhsCrossSize {
		mBlock = lhsCrossSize
	}

	paddedMBlockMax := ((mBlock + mr - 1) / mr) * mr
	lhsPanelElems := paddedMBlockMax * paddedPanelK
	packedLHSRef, packedLHSFlat, ok := GetBuffer[float32](backend, numKPanels*lhsPanelElems) //alt:f32
	//alt:bf16 packedLHSRef, packedLHSFlat, ok := GetBuffer[bfloat16.BFloat16](backend, numKPanels*lhsPanelElems)
	//alt:f16 packedLHSRef, packedLHSFlat, ok := GetBuffer[float16.Float16](backend, numKPanels*lhsPanelElems)
	//alt:f64 packedLHSRef, packedLHSFlat, ok := GetBuffer[float64](backend, numKPanels*lhsPanelElems)
	if !ok {
		return false
	}
	defer ReleaseBuffer(packedLHSRef)

	workers := min(maxWorkers, len(blocks))
	accumElems := paddedMBlockMax * maxBlkCols
	hasEp0 := target0.Epilogue.HasWork()
	hasEp1 := target1.Epilogue.HasWork()

	for mBase := 0; mBase < lhsCrossSize; mBase += mBlock {
		mBlockRows := min(mBlock, lhsCrossSize-mBase)
		const mTilePack = 64
		mTiles := (mBlockRows + mTilePack - 1) / mTilePack
		totalPack := numKPanels * mTiles
		backend.Scheduler.ParallelizeChunksUpTo(totalPack, 1, maxWorkers, func(start, end int) {
			for task := start; task < end; task++ {
				kp := task / mTiles
				mt := task % mTiles
				kStart := kp * params.PanelContractingSize
				kWidth := min(params.PanelContractingSize, contractingSize-kStart)
				pK := kWidth //alt:f32|f16|f64
				//alt:bf16 pK := avx512BFloat16PaddedK(kWidth)
				mOff := mt * mTilePack
				mRows := min(mTilePack, mBlockRows-mOff)
				dst := packedLHSFlat[kp*lhsPanelElems+mOff*pK:]
				avx512PackLHSKernelRows4(lhs, dst, mBase+mOff, kStart, contractingSize, mRows, kWidth, mr) //alt:f32|f16|f64
				//alt:bf16 avx512PackLHSBFloat16(lhs, dst, mBase+mOff, kStart, contractingSize, mRows, kWidth, mr)
			}
		})

		backend.Scheduler.ParallelizeChunksUpTo(len(blocks), 1, workers, func(start, end int) {
			accumRef, accumBoth, aOK := GetBuffer[float32](backend, 2*accumElems) //alt:f32|bf16|f16
			//alt:f64 accumRef, accumBoth, aOK := GetBuffer[float64](backend, 2*accumElems)
			if !aOK {
				return
			}
			defer ReleaseBuffer(accumRef)
			accum0 := accumBoth[:accumElems]
			accum1 := accumBoth[accumElems:]

			for bIdx := start; bIdx < end; bIdx++ {
				blk := blocks[bIdx]
				wCols := (blk.stripEnd - blk.stripStart) * nr
				for kp := range numKPanels {
					kStart := kp * params.PanelContractingSize
					kWidth := min(params.PanelContractingSize, contractingSize-kStart)
					pK := kWidth //alt:f32|f16|f64
					//alt:bf16 pK := avx512BFloat16PaddedK(kWidth)
					lhsPanel := packedLHSFlat[kp*lhsPanelElems:]
					accumulate := kp > 0
					for s := blk.stripStart; s < blk.stripEnd; {
						cpIdx := s / stripsPerColPanel
						segEnd := min(blk.stripEnd, (cpIdx+1)*stripsPerColPanel)
						stripInPanel := s % stripsPerColPanel
						segCols := (segEnd - s) * nr
						segColOff := (s - blk.stripStart) * nr
						rhsSlice0 := cachedRHS0[kp*numColPanels+cpIdx][stripInPanel*pK*nr:]
						rhsSlice1 := cachedRHS1[kp*numColPanels+cpIdx][stripInPanel*pK*nr:]
						// Keep each RHS strip L1d-resident and lhsPanel[mOff:mOff+256] L2-resident
						// across all strips in the segment.
						for mOff := 0; mOff < mBlockRows; mOff += 256 {
							mRows := min(256, mBlockRows-mOff)
							avx512LargeKernelFloat32Asm( //alt:f32
								//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
								//alt:f16 avx512LargeKernelFloat16Asm(
								//alt:f64 avx512LargeKernelFloat64Asm(
								lhsPanel[mOff*pK:], rhsSlice0,
								accum0[mOff*wCols+segColOff:],
								mRows, wCols,
								kWidth,
								mRows, segCols,
								accumulate,
							)
						}
						for mOff := 0; mOff < mBlockRows; mOff += 256 {
							mRows := min(256, mBlockRows-mOff)
							avx512LargeKernelFloat32Asm( //alt:f32
								//alt:bf16 avx512LargeKernelBFloat16AsmDispatch(
								//alt:f16 avx512LargeKernelFloat16Asm(
								//alt:f64 avx512LargeKernelFloat64Asm(
								lhsPanel[mOff*pK:], rhsSlice1,
								accum1[mOff*wCols+segColOff:],
								mRows, wCols,
								kWidth,
								mRows, segCols,
								accumulate,
							)
						}
						s = segEnd
					}
				}
				if hasEp0 {
					matmul.ApplyEpilogueLocalTile(accum0, wCols, mBase, mBase+mBlockRows, blk.colStart, blk.colStart+blk.validCols, target0.Epilogue)
				}
				if hasEp1 {
					matmul.ApplyEpilogueLocalTile(accum1, wCols, mBase, mBase+mBlockRows, blk.colStart, blk.colStart+blk.validCols, target1.Epilogue)
				}
				avx512MulInPlaceFloat32(accum0[:mBlockRows*wCols], accum1[:mBlockRows*wCols]) //alt:f32|bf16|f16
				//alt:f64 avx512MulInPlaceFloat64(accum0[:mBlockRows*wCols], accum1[:mBlockRows*wCols])
				if directTileStore != nil {
					directTileStore(accum0, wCols, mBase, mBase+mBlockRows, blk.colStart, blk.colStart+blk.validCols)
				} else {
					for r := range mBlockRows {
						dstOff := (mBase+r)*rhsCrossSize + blk.colStart
						copy(out[dstOff:dstOff+blk.validCols], accum0[r*wCols:r*wCols+blk.validCols])
					}
				}
			}
		})
	}
	return true
}
