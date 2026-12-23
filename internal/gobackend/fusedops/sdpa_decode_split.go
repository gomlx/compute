// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/fastmath"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

// sdpaDecodeSplitBlockFn is overridden by sdpa_decode_split_simd.go when built with Go SIMD.
var sdpaDecodeSplitBlockFn func(
	qGroup []float32,
	kChunk, vChunk []float32,
	kRowStride, vRowStride int,
	chunkLen, headDim, groupSize int,
	scale float32,
	scores []float32,
	outBlock []float32,
	maxBlock, sumBlock []float32,
)

func activeSDPADecodeSplitBlockFn() gobackend.SDPADecodeSplitBlockFn {
	if fn := gobackend.GetSDPADecodeSplitBlockArchDispatcher(); fn != nil {
		return fn
	}
	if sdpaDecodeSplitBlockFn != nil {
		return sdpaDecodeSplitBlockFn
	}
	return sdpaDecodeSplitBlockScalar
}

// sdpaDecodeSplitMaxWorkers returns the worker cap for Split-KV FlashDecoding.
// Small KV chunks are dominated by fan-out barrier latency rather than compute; scale workers
// with total MACs (~512K MACs per worker) and cap DRAM-bound low-GQA decode to DRAMWorkers.
func sdpaDecodeSplitMaxWorkers(backend *gobackend.Backend, info sdpaLayoutInfo, kvLimit, kvBytes int) int {
	eff := backend.Scheduler.EffectiveParallelism()
	totalMACs := info.numHeads * kvLimit * info.headDim * 2
	const minMACsPerWorker = 512 * 1024
	workCap := max(1, totalMACs/minMACsPerWorker)
	capW := min(eff, workCap)
	if info.groupSize < 4 && kvBytes >= gobackend.DefaultDRAMProbeMinOpBytes {
		capW = min(capW, backend.DRAMWorkers(kvBytes))
	}
	return capW
}

// sdpaDecodeSplitParams checks whether Split-KV FlashDecoding should run for this SDPA call.
func sdpaDecodeSplitParams(
	backend *gobackend.Backend,
	info sdpaLayoutInfo,
	data *nodeScaledDotProductAttention,
	mask, bias *gobackend.Buffer,
	querySeqLen, keyValueSeqLen []int32,
	elemBytes int,
) (kvLimit, numSplits, maxWorkers int, ok bool) {
	if info.batchSize != 1 || info.seqLen != 1 || data.causal || mask != nil || bias != nil {
		return 0, 0, 0, false
	}
	if backend == nil || backend.Scheduler == nil || !backend.Scheduler.IsEnabled() {
		return 0, 0, 0, false
	}
	if len(querySeqLen) > 0 && querySeqLen[0] <= 0 {
		return 0, 0, 0, false
	}
	kvLimit = info.kvLen
	if len(keyValueSeqLen) > 0 {
		kvLimit = max(0, min(int(keyValueSeqLen[0]), info.kvLen))
	}
	const minKVForSplit = 128
	minKVPerSplit := 64
	if info.groupSize >= 8 {
		minKVPerSplit = 32
	}
	if kvLimit < minKVForSplit {
		return 0, 0, 0, false
	}
	kvBytes := 2 * info.numKVHeads * kvLimit * info.headDim * elemBytes
	maxWorkers = sdpaDecodeSplitMaxWorkers(backend, info, kvLimit, kvBytes)
	if maxWorkers <= info.numKVHeads {
		return 0, 0, 0, false
	}
	numSplits = min(maxWorkers/info.numKVHeads, kvLimit/minKVPerSplit)
	if numSplits < 2 {
		return 0, 0, 0, false
	}
	return kvLimit, numSplits, maxWorkers, true
}

// trySDPADecodeSplitHalf implements Split-KV FlashDecoding for single-token (seqLen == 1)
// BFloat16/Float16 GQA/MQA decode when numKVHeads < EffectiveParallelism.
// Each worker converts and processes only its own [kvStart, kvEnd) chunk inside L1/L2 scratch,
// and partial online-softmax accumulators are merged across splits at the end.
func trySDPADecodeSplitHalf[T any](
	backend *gobackend.Backend,
	query, key, value, mask, bias, output *gobackend.Buffer,
	data *nodeScaledDotProductAttention,
	info sdpaLayoutInfo,
	querySeqLen, keyValueSeqLen []int32,
	toF32 func([]float32, []T),
	fromF32 func([]T, []float32),
) (bool, error) {
	kvLimit, numSplits, maxWorkers, ok := sdpaDecodeSplitParams(backend, info, data, mask, bias, querySeqLen, keyValueSeqLen, key.RawShape.DType.Size())
	if !ok {
		return false, nil
	}

	numHeads := info.numHeads
	numKVHeads := info.numKVHeads
	groupSize := info.groupSize
	headDim := info.headDim
	scale := float32(data.scale)

	// Pack Q [numHeads, headDim], Out [numHeads, headDim], partialOut [numKVHeads, numSplits, groupSize, headDim],
	// partialMax [numKVHeads, numSplits, groupSize], partialSum [numKVHeads, numSplits, groupSize] into one buffer.
	qElems := numHeads * headDim
	partialOutElems := numKVHeads * numSplits * groupSize * headDim
	partialStatElems := numKVHeads * numSplits * groupSize
	sharedElems := 2*qElems + partialOutElems + 2*partialStatElems

	sharedBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, sharedElems))
	if err != nil {
		return false, err
	}
	defer backend.PutBuffer(sharedBuf)
	shared := sharedBuf.Flat.([]float32)

	off := 0
	qAll := shared[off : off+qElems]
	off += qElems
	outAll := shared[off : off+qElems]
	off += qElems
	partialOut := shared[off : off+partialOutElems]
	off += partialOutElems
	partialMax := shared[off : off+partialStatElems]
	off += partialStatElems
	partialSum := shared[off : off+partialStatElems]

	// Convert Q [1, 1, numHeads, headDim] (contiguous for both BSHD and BHSD since seqLen==1).
	qHalf := query.Flat.([]T)
	toF32(qAll, qHalf[:qElems])

	kHalf := key.Flat.([]T)
	vHalf := value.Flat.([]T)

	chunkSize := (kvLimit + numSplits - 1) / numSplits
	totalTasks := numKVHeads * numSplits
	blockFn := activeSDPADecodeSplitBlockFn()

	// Per-worker L1/L2 scratch: kWork [chunkSize*headDim], vWork [chunkSize*headDim], scores [4*chunkSize].
	kvChunkElems := chunkSize * headDim
	scoresElems := 4 * chunkSize
	workerElems := 2*kvChunkElems + scoresElems
	workerShape := shapes.Make(dtypes.Float32, workerElems)

	backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, maxWorkers, func(startTask, endTask int) {
		var buf *gobackend.Buffer
		var flat []float32
		if b, bErr := backend.GetBuffer(workerShape); bErr == nil && b != nil {
			buf = b
			flat = b.Flat.([]float32)
			defer backend.PutBuffer(buf)
		} else {
			flat = make([]float32, workerElems)
		}
		kWork := flat[:kvChunkElems]
		vWork := flat[kvChunkElems : 2*kvChunkElems]
		scores := flat[2*kvChunkElems:]

		for taskIdx := startTask; taskIdx < endTask; taskIdx++ {
			kvHeadIdx := taskIdx / numSplits
			splitIdx := taskIdx % numSplits
			kvStart := splitIdx * chunkSize
			kvEnd := min(kvStart+chunkSize, kvLimit)
			chunkLen := kvEnd - kvStart

			statBase := (kvHeadIdx*numSplits + splitIdx) * groupSize
			outBase := statBase * headDim
			if chunkLen <= 0 {
				for g := range groupSize {
					partialMax[statBase+g] = float32(math.Inf(-1))
					partialSum[statBase+g] = 0
				}
				continue
			}

			kvOff := kvHeadIdx*info.kvHeadStride + kvStart*info.kvSeqStride
			sdpaConvertHeadRowsToF32(kWork, kHalf, kvOff, info.kvSeqStride, info.kvHeadStride, 1, chunkLen, headDim, toF32)
			sdpaConvertHeadRowsToF32(vWork, vHalf, kvOff, info.kvSeqStride, info.kvHeadStride, 1, chunkLen, headDim, toF32)

			qGroup := qAll[kvHeadIdx*groupSize*headDim : (kvHeadIdx+1)*groupSize*headDim]
			blockFn(
				qGroup,
				kWork, vWork,
				headDim, headDim,
				chunkLen, headDim, groupSize,
				scale,
				scores,
				partialOut[outBase:outBase+groupSize*headDim],
				partialMax[statBase:statBase+groupSize],
				partialSum[statBase:statBase+groupSize],
			)
		}
	})

	sdpaDecodeMergeSplits(outAll, partialOut, partialMax, partialSum, numKVHeads, groupSize, numSplits, headDim)
	outHalf := output.Flat.([]T)
	fromF32(outHalf[:qElems], outAll)
	return true, nil
}

// trySDPADecodeSplitFloat32 implements Split-KV FlashDecoding for single-token (seqLen == 1)
// Float32 GQA/MQA decode when numKVHeads < EffectiveParallelism.
func trySDPADecodeSplitFloat32(
	backend *gobackend.Backend,
	query, key, value, mask, bias, output *gobackend.Buffer,
	data *nodeScaledDotProductAttention,
	info sdpaLayoutInfo,
	querySeqLen, keyValueSeqLen []int32,
) bool {
	kvLimit, numSplits, maxWorkers, ok := sdpaDecodeSplitParams(backend, info, data, mask, bias, querySeqLen, keyValueSeqLen, key.RawShape.DType.Size())
	if !ok {
		return false
	}

	numKVHeads := info.numKVHeads
	groupSize := info.groupSize
	headDim := info.headDim
	scale := float32(data.scale)

	chunkSize := (kvLimit + numSplits - 1) / numSplits
	totalTasks := numKVHeads * numSplits
	scoresPerTask := 4 * chunkSize

	partialOutElems := totalTasks * groupSize * headDim
	partialStatElems := totalTasks * groupSize
	allScoresElems := totalTasks * scoresPerTask
	sharedElems := partialOutElems + 2*partialStatElems + allScoresElems

	sharedBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, sharedElems))
	if err != nil {
		return false
	}
	defer backend.PutBuffer(sharedBuf)
	shared := sharedBuf.Flat.([]float32)

	off := 0
	partialOut := shared[off : off+partialOutElems]
	off += partialOutElems
	partialMax := shared[off : off+partialStatElems]
	off += partialStatElems
	partialSum := shared[off : off+partialStatElems]
	off += partialStatElems
	allScores := shared[off : off+allScoresElems]

	qAll := query.Flat.([]float32)
	kAll := key.Flat.([]float32)
	vAll := value.Flat.([]float32)
	outAll := output.Flat.([]float32)

	blockFn := activeSDPADecodeSplitBlockFn()

	backend.Scheduler.ParallelizeChunksUpTo(totalTasks, 1, maxWorkers, func(startTask, endTask int) {
		for taskIdx := startTask; taskIdx < endTask; taskIdx++ {
			kvHeadIdx := taskIdx / numSplits
			splitIdx := taskIdx % numSplits
			kvStart := splitIdx * chunkSize
			kvEnd := min(kvStart+chunkSize, kvLimit)
			chunkLen := kvEnd - kvStart

			statBase := (kvHeadIdx*numSplits + splitIdx) * groupSize
			outBase := statBase * headDim
			if chunkLen <= 0 {
				for g := range groupSize {
					partialMax[statBase+g] = float32(math.Inf(-1))
					partialSum[statBase+g] = 0
				}
				continue
			}

			scores := allScores[taskIdx*scoresPerTask : (taskIdx+1)*scoresPerTask]
			kvOff := kvHeadIdx*info.kvHeadStride + kvStart*info.kvSeqStride
			qGroup := qAll[kvHeadIdx*groupSize*headDim : (kvHeadIdx+1)*groupSize*headDim]
			blockFn(
				qGroup,
				kAll[kvOff:], vAll[kvOff:],
				info.kvSeqStride, info.kvSeqStride,
				chunkLen, headDim, groupSize,
				scale,
				scores,
				partialOut[outBase:outBase+groupSize*headDim],
				partialMax[statBase:statBase+groupSize],
				partialSum[statBase:statBase+groupSize],
			)
		}
	})

	sdpaDecodeMergeSplits(outAll, partialOut, partialMax, partialSum, numKVHeads, groupSize, numSplits, headDim)
	return true
}

func sdpaDecodeMergeSplits(
	outAll []float32,
	partialOut, partialMax, partialSum []float32,
	numKVHeads, groupSize, numSplits, headDim int,
) {
	var alphaBuf [64]float32
	var alphas []float32
	if numSplits <= len(alphaBuf) {
		alphas = alphaBuf[:numSplits]
	} else {
		alphas = make([]float32, numSplits)
	}

	for kvHeadIdx := range numKVHeads {
		for g := range groupSize {
			headIdx := kvHeadIdx*groupSize + g
			dst := outAll[headIdx*headDim : (headIdx+1)*headDim]

			globalMax := float32(math.Inf(-1))
			for s := range numSplits {
				statIdx := (kvHeadIdx*numSplits+s)*groupSize + g
				if partialSum[statIdx] > 0 && partialMax[statIdx] > globalMax {
					globalMax = partialMax[statIdx]
				}
			}

			var totalSum float32
			for s := range numSplits {
				statIdx := (kvHeadIdx*numSplits+s)*groupSize + g
				if partialSum[statIdx] > 0 {
					a := fastmath.Exp32(partialMax[statIdx] - globalMax)
					alphas[s] = a
					totalSum += a * partialSum[statIdx]
				} else {
					alphas[s] = 0
				}
			}

			clear(dst)
			if totalSum == 0 {
				continue
			}
			invSum := 1.0 / totalSum
			for s := range numSplits {
				w := alphas[s] * invSum
				if w == 0 {
					continue
				}
				srcOff := ((kvHeadIdx*numSplits+s)*groupSize + g) * headDim
				src := partialOut[srcOff : srcOff+headDim]
				for d := range headDim {
					dst[d] += w * src[d]
				}
			}
		}
	}
}

func sdpaDecodeSplitBlockScalar(
	qGroup []float32,
	kChunk, vChunk []float32,
	kRowStride, vRowStride int,
	chunkLen, headDim, groupSize int,
	scale float32,
	scores []float32,
	outBlock []float32,
	maxBlock, sumBlock []float32,
) {
	sRow := scores[:chunkLen]
	for g := range groupSize {
		qRow := qGroup[g*headDim : (g+1)*headDim]
		outRow := outBlock[g*headDim : (g+1)*headDim]
		rowMax := float32(math.Inf(-1))
		for j := range chunkLen {
			kRow := kChunk[j*kRowStride : j*kRowStride+headDim]
			var dot float32
			for d := range headDim {
				dot += qRow[d] * kRow[d]
			}
			sc := dot * scale
			sRow[j] = sc
			if sc > rowMax {
				rowMax = sc
			}
		}
		var sumExp float32
		for j := range chunkLen {
			e := fastmath.Exp32(sRow[j] - rowMax)
			sRow[j] = e
			sumExp += e
		}
		maxBlock[g] = rowMax
		sumBlock[g] = sumExp
		clear(outRow)
		for j := range chunkLen {
			w := sRow[j]
			vRow := vChunk[j*vRowStride : j*vRowStride+headDim]
			for d := range headDim {
				outRow[d] += w * vRow[d]
			}
		}
	}
}
