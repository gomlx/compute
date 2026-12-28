// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"unsafe"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

// tryExecGatherSingleAxis implements a fast, parallel path for single-axis Gather (equivalent
// to numpy.take / ONNX Gather / nearest-neighbor Resize along one axis):
//   - len(startIndexMap) == 1 (axis = startIndexMap[0])
//   - len(collapsedSlicesAxes) == 1 && collapsedSlicesAxes[0] == axis
//   - sliceSizes[d] == operandDims[d] for all d != axis, and sliceSizes[axis] == 1
//   - offsetOutputAxes preserves operand axis order around the gathered index axes:
//     offsetOutputAxes[i] == i for i < axis, and offsetOutputAxes[i] == i + numIndexAxes for i >= axis
//
// Returns true if handled.
func tryExecGatherSingleAxis(
	backend *gobackend.Backend,
	operand, startIndices, output *gobackend.Buffer,
	params *gatherNode,
) bool {
	if len(params.startIndexMap) != 1 || len(params.collapsedSlicesAxes) != 1 {
		return false
	}
	axis := params.startIndexMap[0]
	if params.collapsedSlicesAxes[0] != axis {
		return false
	}
	opDims := operand.RawShape.Dimensions
	opRank := len(opDims)
	if axis < 0 || axis >= opRank || len(params.sliceSizes) != opRank {
		return false
	}
	for d := range opRank {
		want := opDims[d]
		if d == axis {
			want = 1
		}
		if params.sliceSizes[d] != want {
			return false
		}
	}

	idxShape := startIndices.RawShape
	numBatchIdxAxes := idxShape.Rank()
	if params.indexVectorAxis < idxShape.Rank() {
		if idxShape.Dimensions[params.indexVectorAxis] != 1 {
			return false
		}
		numBatchIdxAxes--
	}
	if len(params.offsetOutputAxes) != opRank-1 {
		return false
	}
	for i := range axis {
		if params.offsetOutputAxes[i] != i {
			return false
		}
	}
	for i := axis; i < opRank-1; i++ {
		if params.offsetOutputAxes[i] != i+numBatchIdxAxes {
			return false
		}
	}

	inAxisDim := opDims[axis]
	if inAxisDim <= 0 {
		return false
	}
	numIndices := startIndices.RawShape.Size()
	if numIndices == 0 {
		return true
	}

	// Read and clamp all gather indices once to [0, inAxisDim-1] per XLA/StableHLO semantics.
	var idxStack [256]int
	var clampedIdx []int
	if numIndices <= len(idxStack) {
		clampedIdx = idxStack[:numIndices]
	} else {
		clampedIdx = make([]int, numIndices)
	}
	if !readClampedGatherIndices(startIndices, inAxisDim-1, clampedIdx) {
		return false
	}

	elemSize := operand.RawShape.DType.Size()
	outer := 1
	for d := range axis {
		outer *= opDims[d]
	}
	innerElems := 1
	for d := axis + 1; d < opRank; d++ {
		innerElems *= opDims[d]
	}
	innerBytes := innerElems * elemSize

	inBytes, err := operand.MutableBytes()
	if err != nil {
		return false
	}
	outBytes, err := output.MutableBytes()
	if err != nil {
		return false
	}

	canParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		len(outBytes) >= minParallelCopyBytes

	// Specialized 4-byte element fast path (innerBytes == 4, e.g. Float32/Int32 gather on trailing axis).
	if innerBytes == 4 && len(inBytes) >= 4 && len(outBytes) >= 4 {
		inU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&inBytes[0])), len(inBytes)/4)
		outU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&outBytes[0])), len(outBytes)/4)
		runOuterU32 := func(oStart, oEnd int) {
			for o := oStart; o < oEnd; o++ {
				srcRow := inU32[o*inAxisDim : (o+1)*inAxisDim]
				dstRow := outU32[o*numIndices : (o+1)*numIndices]
				for i, srcIdx := range clampedIdx {
					dstRow[i] = srcRow[srcIdx]
				}
			}
		}
		if canParallel && outer > 1 {
			minOuter := max(1, (minParallelCopyChunkBytes/4)/max(1, numIndices))
			backend.Scheduler.ParallelizeChunks(outer, minOuter, runOuterU32)
		} else if canParallel && outer == 1 && numIndices > 1 {
			minIdx := max(1, minParallelCopyChunkBytes/4)
			backend.Scheduler.ParallelizeChunks(numIndices, minIdx, func(iStart, iEnd int) {
				for i := iStart; i < iEnd; i++ {
					outU32[i] = inU32[clampedIdx[i]]
				}
			})
		} else {
			runOuterU32(0, outer)
		}
		return true
	}

	inOuterStride := inAxisDim * innerBytes
	outOuterStride := numIndices * innerBytes

	if outer == 1 {
		if canParallel && numIndices == 1 && innerBytes >= minParallelCopyBytes {
			srcOff := clampedIdx[0] * innerBytes
			src := inBytes[srcOff : srcOff+innerBytes]
			maxWorkers := backend.DRAMWorkers(innerBytes)
			backend.Scheduler.ParallelizeChunksUpTo(innerBytes, minParallelCopyChunkBytes, maxWorkers, func(b0, b1 int) {
				copy(outBytes[b0:b1], src[b0:b1])
			})
			return true
		}
		runIdx := func(iStart, iEnd int) {
			for i := iStart; i < iEnd; i++ {
				srcOff := clampedIdx[i] * innerBytes
				dstOff := i * innerBytes
				copy(outBytes[dstOff:dstOff+innerBytes], inBytes[srcOff:srcOff+innerBytes])
			}
		}
		if canParallel && numIndices > 1 {
			minIdx := max(1, minParallelCopyChunkBytes/max(1, innerBytes))
			maxWorkers := backend.DRAMWorkers(len(outBytes))
			backend.Scheduler.ParallelizeChunksUpTo(numIndices, minIdx, maxWorkers, runIdx)
		} else {
			runIdx(0, numIndices)
		}
		return true
	}

	runOuter := func(oStart, oEnd int) {
		for o := oStart; o < oEnd; o++ {
			inBase := o * inOuterStride
			outBase := o * outOuterStride
			for i, srcIdx := range clampedIdx {
				srcOff := inBase + srcIdx*innerBytes
				dstOff := outBase + i*innerBytes
				copy(outBytes[dstOff:dstOff+innerBytes], inBytes[srcOff:srcOff+innerBytes])
			}
		}
	}
	if canParallel {
		minOuter := max(1, minParallelCopyChunkBytes/max(1, outOuterStride))
		backend.Scheduler.ParallelizeChunks(outer, minOuter, runOuter)
	} else {
		runOuter(0, outer)
	}
	return true
}

func readClampedGatherIndices(buf *gobackend.Buffer, maxIdx int, dst []int) bool {
	clamp := func(v int) int {
		if v < 0 {
			return 0
		}
		if v > maxIdx {
			return maxIdx
		}
		return v
	}
	switch buf.RawShape.DType {
	case dtypes.Int64:
		s := buf.Flat.([]int64)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	case dtypes.Int32:
		s := buf.Flat.([]int32)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	case dtypes.Int16:
		s := buf.Flat.([]int16)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	case dtypes.Int8:
		s := buf.Flat.([]int8)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	case dtypes.Uint64:
		s := buf.Flat.([]uint64)
		for i, v := range s {
			if v > uint64(maxIdx) {
				dst[i] = maxIdx
			} else {
				dst[i] = int(v)
			}
		}
	case dtypes.Uint32:
		s := buf.Flat.([]uint32)
		for i, v := range s {
			if uint64(v) > uint64(maxIdx) {
				dst[i] = maxIdx
			} else {
				dst[i] = int(v)
			}
		}
	case dtypes.Uint16:
		s := buf.Flat.([]uint16)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	case dtypes.Uint8:
		s := buf.Flat.([]uint8)
		for i, v := range s {
			dst[i] = clamp(int(v))
		}
	default:
		return false
	}
	return true
}
