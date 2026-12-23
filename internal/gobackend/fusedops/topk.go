// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

//go:generate go run ../../cmd/gobackend_dtypemap

import (
	"slices"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/dtypes/gotype"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func init() {
	gobackend.RegisterFusedTopK.Register(FusedTopK, gobackend.PriorityGeneric)
	gobackend.MultiOutputsNodeExecutors[compute.OpTypeFusedTopK] = execFusedTopK
}

type nodeFusedTopK struct {
	k        int
	axis     int
	smallest bool
}

func (d *nodeFusedTopK) EqualNodeData(other gobackend.NodeDataComparable) bool {
	o := other.(*nodeFusedTopK)
	return d.k == o.k && d.axis == o.axis && d.smallest == o.smallest
}

// Recompute implements gobackend.RecomputableNodeData for nodeFusedTopK.
func (d *nodeFusedTopK) Recompute(_ *gobackend.Backend, _ []*gobackend.Node, _ *gobackend.Node) (any, error) {
	return d, nil
}

// FusedTopK builds a native FusedTopK node returning sorted top-k values and Int32 indices
// along cfg.Axis (breaking ties toward smaller original index).
func FusedTopK(f *gobackend.Function, operand compute.Value, k int, cfg compute.FusedTopKConfig) (values, indices compute.Value, err error) {
	inputs, err := f.VerifyAndCastValues("FusedTopK", operand)
	if err != nil {
		return nil, nil, err
	}
	opNode := inputs[0]
	valShape, idxShape, err := shapeinference.FusedTopK(opNode.Shape, k, cfg)
	if err != nil {
		return nil, nil, err
	}
	axis := cfg.Axis
	if axis < 0 {
		axis += opNode.Shape.Rank()
	}
	node := f.NewMultiOutputsNode(compute.OpTypeFusedTopK, []shapes.Shape{valShape, idxShape}, opNode)
	node.Data = &nodeFusedTopK{
		k:        k,
		axis:     axis,
		smallest: cfg.Smallest,
	}
	return node.MultiOutputsNodes[0], node.MultiOutputsNodes[1], nil
}

var (
	//gobackend:dtypemap execFusedTopKGeneric ints,uints,floats
	//gobackend:dtypemap execFusedTopKHalf half
	fusedTopKDTypeMap = gobackend.NewDTypeMap("FusedTopK")
)

func execFusedTopK(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) ([]*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedTopK)
	operand := inputs[0]
	dims := operand.RawShape.Dimensions
	axisSize := dims[data.axis]
	if data.k > axisSize {
		return nil, errors.Errorf("FusedTopK: k=%d exceeds runtime operand dimension %d at axis %d (shape %s)",
			data.k, axisSize, data.axis, operand.RawShape)
	}

	valShape := node.MultiOutputsShapes[0]
	idxShape := node.MultiOutputsShapes[1]
	if valShape.IsDynamic() || idxShape.IsDynamic() {
		outDims := slices.Clone(dims)
		outDims[data.axis] = data.k
		valShape = shapes.Make(operand.RawShape.DType, outDims...)
		idxShape = shapes.Make(dtypes.Int32, outDims...)
	}

	valBuf, err := backend.GetBuffer(valShape)
	if err != nil {
		return nil, errors.Wrapf(err, "FusedTopK: failed to allocate values buffer for %s", valShape)
	}
	idxBuf, err := backend.GetBuffer(idxShape)
	if err != nil {
		backend.PutBuffer(valBuf)
		return nil, errors.Wrapf(err, "FusedTopK: failed to allocate indices buffer for %s", idxShape)
	}
	if backend.NoOps || valShape.IsZeroSize() {
		return []*gobackend.Buffer{valBuf, idxBuf}, nil
	}

	prefixSize := 1
	for a := range data.axis {
		prefixSize *= dims[a]
	}
	suffixSize := 1
	for a := data.axis + 1; a < len(dims); a++ {
		suffixSize *= dims[a]
	}

	fnAny, err := fusedTopKDTypeMap.Get(operand.RawShape.DType)
	if err != nil {
		backend.PutBuffer(valBuf)
		backend.PutBuffer(idxBuf)
		return nil, err
	}
	fn := fnAny.(func(backend *gobackend.Backend, operand, valOut, idxOut *gobackend.Buffer, prefixSize, axisSize, suffixSize, k int, smallest bool))
	fn(backend, operand, valBuf, idxBuf, prefixSize, axisSize, suffixSize, data.k, data.smallest)
	return []*gobackend.Buffer{valBuf, idxBuf}, nil
}

type topKItem[T gobackend.PODNumericConstraints] struct {
	val T
	idx int32
}

// topKBetter reports whether (va, ia) ranks ahead of (vb, ib).
// NaNs always rank last; ties prefer the smaller original index.
func topKBetter[T gobackend.PODNumericConstraints](va T, ia int32, vb T, ib int32, smallest bool) bool {
	aNaN := va != va
	bNaN := vb != vb
	if aNaN || bNaN {
		if aNaN && bNaN {
			return ia < ib
		}
		return !aNaN
	}
	if smallest {
		return va < vb || (va == vb && ia < ib)
	}
	return va > vb || (va == vb && ia < ib)
}

func selectTopKSlice[T gobackend.PODNumericConstraints](
	inData []T,
	inBase, inStride, axisSize int,
	valOut []T,
	idxOut []int32,
	outBase, outStride, k int,
	smallest bool,
	scratch []topKItem[T],
) {
	if k == 1 {
		bestVal := inData[inBase]
		bestIdx := int32(0)
		if inStride == 1 {
			for i := 1; i < axisSize; i++ {
				v := inData[inBase+i]
				if topKBetter(v, int32(i), bestVal, bestIdx, smallest) {
					bestVal = v
					bestIdx = int32(i)
				}
			}
		} else {
			off := inBase + inStride
			for i := 1; i < axisSize; i++ {
				v := inData[off]
				if topKBetter(v, int32(i), bestVal, bestIdx, smallest) {
					bestVal = v
					bestIdx = int32(i)
				}
				off += inStride
			}
		}
		valOut[outBase] = bestVal
		idxOut[outBase] = bestIdx
		return
	}

	// Small k: maintain a sorted buffer of length k (insertion sort).
	// Most elements are rejected in a single comparison against buf[k-1].
	if k <= 16 {
		var stackBuf [16]topKItem[T]
		buf := stackBuf[:k]
		// Initialize with first k elements in sorted order.
		for i := range k {
			v := inData[inBase+i*inStride]
			item := topKItem[T]{val: v, idx: int32(i)}
			pos := i
			for pos > 0 && topKBetter(item.val, item.idx, buf[pos-1].val, buf[pos-1].idx, smallest) {
				buf[pos] = buf[pos-1]
				pos--
			}
			buf[pos] = item
		}
		// Scan remaining elements.
		for i := k; i < axisSize; i++ {
			v := inData[inBase+i*inStride]
			last := buf[k-1]
			if !topKBetter(v, int32(i), last.val, last.idx, smallest) {
				continue
			}
			pos := k - 1
			for pos > 0 && topKBetter(v, int32(i), buf[pos-1].val, buf[pos-1].idx, smallest) {
				buf[pos] = buf[pos-1]
				pos--
			}
			buf[pos] = topKItem[T]{val: v, idx: int32(i)}
		}
		for i := range k {
			valOut[outBase+i*outStride] = buf[i].val
			idxOut[outBase+i*outStride] = buf[i].idx
		}
		return
	}

	// Medium k (k*4 < axisSize): maintain a bounded heap of size k where root is the WORST
	// of the current top-k, then sort the k winners.
	if k*4 < axisSize {
		heap := scratch[:k]
		for i := range k {
			heap[i] = topKItem[T]{val: inData[inBase+i*inStride], idx: int32(i)}
		}
		// Heapify so heap[0] is the worst element (i.e. !topKBetter(parent, child)).
		siftDown := func(pos int) {
			for {
				left := 2*pos + 1
				if left >= k {
					break
				}
				worst := left
				right := left + 1
				if right < k && topKBetter(heap[worst].val, heap[worst].idx, heap[right].val, heap[right].idx, smallest) {
					worst = right
				}
				if !topKBetter(heap[pos].val, heap[pos].idx, heap[worst].val, heap[worst].idx, smallest) {
					break
				}
				heap[pos], heap[worst] = heap[worst], heap[pos]
				pos = worst
			}
		}
		for i := k/2 - 1; i >= 0; i-- {
			siftDown(i)
		}
		for i := k; i < axisSize; i++ {
			v := inData[inBase+i*inStride]
			if topKBetter(v, int32(i), heap[0].val, heap[0].idx, smallest) {
				heap[0] = topKItem[T]{val: v, idx: int32(i)}
				siftDown(0)
			}
		}
		slices.SortFunc(heap, func(a, b topKItem[T]) int {
			if topKBetter(a.val, a.idx, b.val, b.idx, smallest) {
				return -1
			}
			return 1
		})
		for i := range k {
			valOut[outBase+i*outStride] = heap[i].val
			idxOut[outBase+i*outStride] = heap[i].idx
		}
		return
	}

	// Large k: sort full slice and take first k.
	items := scratch[:axisSize]
	for i := range axisSize {
		items[i] = topKItem[T]{val: inData[inBase+i*inStride], idx: int32(i)}
	}
	slices.SortFunc(items, func(a, b topKItem[T]) int {
		if topKBetter(a.val, a.idx, b.val, b.idx, smallest) {
			return -1
		}
		return 1
	})
	for i := range k {
		valOut[outBase+i*outStride] = items[i].val
		idxOut[outBase+i*outStride] = items[i].idx
	}
}

var scanTopKFloat32RangeFn = scanTopKFloat32RangeScalar

func insertTopKF32(buf []topKItem[float32], k int, v float32, idx int32, smallest bool) {
	pos := k - 1
	for pos > 0 && topKBetter(v, idx, buf[pos-1].val, buf[pos-1].idx, smallest) {
		buf[pos] = buf[pos-1]
		pos--
	}
	buf[pos] = topKItem[float32]{val: v, idx: idx}
}

func scanTopKFloat32RangeScalar(vals []float32, baseIdx int, buf []topKItem[float32], k int, smallest bool) {
	for i, v := range vals {
		idx := int32(baseIdx + i)
		if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, smallest) {
			insertTopKF32(buf, k, v, idx, smallest)
		}
	}
}

func selectTopKFloat32Range(vals []float32, baseIdx, k int, smallest bool, out []topKItem[float32]) {
	for i := range k {
		v := vals[i]
		idx := int32(baseIdx + i)
		pos := i
		for pos > 0 && topKBetter(v, idx, out[pos-1].val, out[pos-1].idx, smallest) {
			out[pos] = out[pos-1]
			pos--
		}
		out[pos] = topKItem[float32]{val: v, idx: idx}
	}
	if len(vals) > k {
		scanTopKFloat32RangeFn(vals[k:], baseIdx+k, out, k, smallest)
	}
}

const topKHalfChunkElems = 4096

var topKHalfChunkPool = sync.Pool{
	New: func() any { return new([topKHalfChunkElems]float32) },
}

func selectTopKHalfChunked[T any](
	inSlice []T,
	baseIdx, k int,
	smallest bool,
	toF32 func([]float32, []T),
	chunkBuf []float32,
	out []topKItem[float32],
) {
	n := len(inSlice)
	first := min(n, len(chunkBuf))
	toF32(chunkBuf[:first], inSlice[:first])
	selectTopKFloat32Range(chunkBuf[:first], baseIdx, k, smallest, out)
	for off := first; off < n; off += len(chunkBuf) {
		end := min(off+len(chunkBuf), n)
		cLen := end - off
		toF32(chunkBuf[:cLen], inSlice[off:end])
		scanTopKFloat32RangeFn(chunkBuf[:cLen], baseIdx+off, out, k, smallest)
	}
}

func mergeTopKItems(candidates []topKItem[float32], k int, smallest bool, out []topKItem[float32]) {
	for i := range k {
		item := candidates[i]
		pos := i
		for pos > 0 && topKBetter(item.val, item.idx, out[pos-1].val, out[pos-1].idx, smallest) {
			out[pos] = out[pos-1]
			pos--
		}
		out[pos] = item
	}
	for i := k; i < len(candidates); i++ {
		item := candidates[i]
		if topKBetter(item.val, item.idx, out[k-1].val, out[k-1].idx, smallest) {
			insertTopKF32(out, k, item.val, item.idx, smallest)
		}
	}
}

func execFusedTopKGeneric[T gobackend.PODNumericConstraints](
	backend *gobackend.Backend,
	operand, valOut, idxOut *gobackend.Buffer,
	prefixSize, axisSize, suffixSize, k int,
	smallest bool,
) {
	inData := operand.Flat.([]T)
	outVals := valOut.Flat.([]T)
	outIdxs := idxOut.Flat.([]int32)
	totalSlices := prefixSize * suffixSize

	// Fast SIMD + 2-stage parallel axis split for contiguous Float32 with small k <= 64.
	if suffixSize == 1 && k <= 64 {
		if inF32, ok := any(inData).([]float32); ok {
			outF32 := any(outVals).([]float32)
			numWorkers := 1
			if backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
				numWorkers = backend.Scheduler.EffectiveParallelism()
			}
			if numWorkers > 1 && totalSlices < numWorkers && axisSize >= 32768 {
				splits := min(numWorkers/totalSlices, axisSize/16384)
				if splits >= 2 {
					partials := make([]topKItem[float32], totalSlices*splits*k)
					backend.Scheduler.ParallelizeChunks(totalSlices*splits, 1, func(tStart, tEnd int) {
						for t := tStart; t < tEnd; t++ {
							p := t / splits
							sp := t % splits
							cStart := sp * axisSize / splits
							cEnd := (sp + 1) * axisSize / splits
							selectTopKFloat32Range(inF32[p*axisSize+cStart:p*axisSize+cEnd], cStart, k, smallest, partials[t*k:(t+1)*k])
						}
					})
					var merged [64]topKItem[float32]
					for p := range totalSlices {
						mergeTopKItems(partials[p*splits*k:(p+1)*splits*k], k, smallest, merged[:k])
						outBase := p * k
						for i := range k {
							outF32[outBase+i] = merged[i].val
							outIdxs[outBase+i] = merged[i].idx
						}
					}
					return
				}
			}
			runF32 := func(start, end int) {
				var topBuf [64]topKItem[float32]
				for p := start; p < end; p++ {
					selectTopKFloat32Range(inF32[p*axisSize:(p+1)*axisSize], 0, k, smallest, topBuf[:k])
					outBase := p * k
					for i := range k {
						outF32[outBase+i] = topBuf[i].val
						outIdxs[outBase+i] = topBuf[i].idx
					}
				}
			}
			const minWorkPerWorker = 16384
			if numWorkers > 1 && totalSlices > 1 && totalSlices*axisSize >= 2*minWorkPerWorker {
				slicesPerWorker := max(1, (minWorkPerWorker+axisSize-1)/axisSize)
				backend.Scheduler.ParallelizeChunks(totalSlices, slicesPerWorker, runF32)
				return
			}
			runF32(0, totalSlices)
			return
		}
	}

	needScratch := 0
	if k > 16 {
		if k*4 < axisSize {
			needScratch = k
		} else {
			needScratch = axisSize
		}
	}

	runRange := func(start, end int) {
		var scratch []topKItem[T]
		if needScratch > 0 {
			scratch = make([]topKItem[T], needScratch)
		}
		inPrefixStride := axisSize * suffixSize
		outPrefixStride := k * suffixSize
		for sliceIdx := start; sliceIdx < end; sliceIdx++ {
			p := sliceIdx / suffixSize
			s := sliceIdx % suffixSize
			inBase := p*inPrefixStride + s
			outBase := p*outPrefixStride + s
			selectTopKSlice(inData, inBase, suffixSize, axisSize, outVals, outIdxs, outBase, suffixSize, k, smallest, scratch)
		}
	}

	const minWorkPerWorker = 16384
	totalWork := totalSlices * axisSize
	if backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalSlices > 1 && totalWork >= 2*minWorkPerWorker {
		slicesPerWorker := max(1, (minWorkPerWorker+axisSize-1)/axisSize)
		backend.Scheduler.ParallelizeChunks(totalSlices, slicesPerWorker, runRange)
		return
	}
	runRange(0, totalSlices)
}

func execFusedTopKHalf[T gotype.HalfPrecision[T], P gotype.HalfPrecisionPtr[T]](
	backend *gobackend.Backend,
	operand, valOut, idxOut *gobackend.Buffer,
	prefixSize, axisSize, suffixSize, k int,
	smallest bool,
) {
	inData := operand.Flat.([]T)
	outVals := valOut.Flat.([]T)
	outIdxs := idxOut.Flat.([]int32)
	totalSlices := prefixSize * suffixSize

	// Fast hardware-converted chunked SIMD + 2-stage parallel axis split for contiguous
	// Float16/BFloat16 with k <= 64 (zero per-slice heap allocation of full axisSize float32).
	if suffixSize == 1 && k <= 64 {
		conv := gobackend.ActiveHalfSliceConverters()
		var toF32 func([]float32, []T)
		switch any(inData).(type) {
		case []float16.Float16:
			toF32 = any(conv.Float16ToFloat32).(func([]float32, []T))
		case []bfloat16.BFloat16:
			toF32 = any(conv.BFloat16ToFloat32).(func([]float32, []T))
		}
		if toF32 != nil {
			numWorkers := 1
			if backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
				numWorkers = backend.Scheduler.EffectiveParallelism()
			}
			if numWorkers > 1 && totalSlices < numWorkers && axisSize >= 32768 {
				splits := min(numWorkers/totalSlices, axisSize/16384)
				if splits >= 2 {
					partials := make([]topKItem[float32], totalSlices*splits*k)
					backend.Scheduler.ParallelizeChunks(totalSlices*splits, 1, func(tStart, tEnd int) {
						chunkBuf := topKHalfChunkPool.Get().(*[topKHalfChunkElems]float32)
						defer topKHalfChunkPool.Put(chunkBuf)
						for t := tStart; t < tEnd; t++ {
							p := t / splits
							sp := t % splits
							cStart := sp * axisSize / splits
							cEnd := (sp + 1) * axisSize / splits
							selectTopKHalfChunked(inData[p*axisSize+cStart:p*axisSize+cEnd], cStart, k, smallest, toF32, chunkBuf[:], partials[t*k:(t+1)*k])
						}
					})
					var merged [64]topKItem[float32]
					for p := range totalSlices {
						mergeTopKItems(partials[p*splits*k:(p+1)*splits*k], k, smallest, merged[:k])
						outBase := p * k
						for i := range k {
							P(&outVals[outBase+i]).SetFloat32(merged[i].val)
							outIdxs[outBase+i] = merged[i].idx
						}
					}
					return
				}
			}
			runHalf := func(start, end int) {
				chunkBuf := topKHalfChunkPool.Get().(*[topKHalfChunkElems]float32)
				defer topKHalfChunkPool.Put(chunkBuf)
				var topBuf [64]topKItem[float32]
				for p := start; p < end; p++ {
					selectTopKHalfChunked(inData[p*axisSize:(p+1)*axisSize], 0, k, smallest, toF32, chunkBuf[:], topBuf[:k])
					outBase := p * k
					for i := range k {
						P(&outVals[outBase+i]).SetFloat32(topBuf[i].val)
						outIdxs[outBase+i] = topBuf[i].idx
					}
				}
			}
			const minWorkPerWorker = 16384
			if numWorkers > 1 && totalSlices > 1 && totalSlices*axisSize >= 2*minWorkPerWorker {
				slicesPerWorker := max(1, (minWorkPerWorker+axisSize-1)/axisSize)
				backend.Scheduler.ParallelizeChunks(totalSlices, slicesPerWorker, runHalf)
				return
			}
			runHalf(0, totalSlices)
			return
		}
	}

	runRange := func(start, end int) {
		inF32 := make([]float32, axisSize)
		outF32 := make([]float32, k)
		outI32 := make([]int32, k)
		var scratch []topKItem[float32]
		if k > 16 {
			if k*4 < axisSize {
				scratch = make([]topKItem[float32], k)
			} else {
				scratch = make([]topKItem[float32], axisSize)
			}
		}
		inPrefixStride := axisSize * suffixSize
		outPrefixStride := k * suffixSize
		for sliceIdx := start; sliceIdx < end; sliceIdx++ {
			p := sliceIdx / suffixSize
			s := sliceIdx % suffixSize
			inBase := p*inPrefixStride + s
			for i := range axisSize {
				inF32[i] = inData[inBase+i*suffixSize].Float32()
			}
			selectTopKSlice(inF32, 0, 1, axisSize, outF32, outI32, 0, 1, k, smallest, scratch)
			outBase := p*outPrefixStride + s
			for i := range k {
				P(&outVals[outBase+i*suffixSize]).SetFloat32(outF32[i])
				outIdxs[outBase+i*suffixSize] = outI32[i]
			}
		}
	}

	const minWorkPerWorker = 16384
	totalWork := totalSlices * axisSize
	if backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalSlices > 1 && totalWork >= 2*minWorkPerWorker {
		slicesPerWorker := max(1, (minWorkPerWorker+axisSize-1)/axisSize)
		backend.Scheduler.ParallelizeChunks(totalSlices, slicesPerWorker, runRange)
		return
	}
	runRange(0, totalSlices)
}
