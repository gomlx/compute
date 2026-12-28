package ops

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/sets"
	"github.com/pkg/errors"
)

func init() {
	gobackend.RegisterGather.Register(Gather, gobackend.PriorityGeneric)
	gobackend.SetNodeExecutor(compute.OpTypeGather, gobackend.PriorityGeneric, execGather)
}

type gatherNode struct {
	indexVectorAxis                                                  int
	offsetOutputAxes, collapsedSlicesAxes, startIndexMap, sliceSizes []int
	indicesAreSorted                                                 bool
}

// Recompute implements gobackend.RecomputableNodeData for gatherNode.
func (g *gatherNode) Recompute(backend *gobackend.Backend, resolvedNodes []*gobackend.Node, originalNode *gobackend.Node) (any, error) {
	operandShape := resolvedNodes[originalNode.Inputs[0].Index].Shape

	// Check if any sliceSize needs updating.
	needsUpdate := false
	for i, s := range g.sliceSizes {
		if s == shapes.DynamicDim {
			if operandShape.Dimensions[i] == shapes.DynamicDim {
				return nil, errors.Errorf("recomputeGatherData: operand axis %d is still DynamicDim after resolution", i)
			}
			needsUpdate = true
			break
		}
	}
	if !needsUpdate {
		return g, nil
	}

	newData := &gatherNode{
		indexVectorAxis:     g.indexVectorAxis,
		offsetOutputAxes:    slices.Clone(g.offsetOutputAxes),
		collapsedSlicesAxes: slices.Clone(g.collapsedSlicesAxes),
		startIndexMap:       slices.Clone(g.startIndexMap),
		sliceSizes:          slices.Clone(g.sliceSizes),
		indicesAreSorted:    g.indicesAreSorted,
	}
	for i, s := range newData.sliceSizes {
		if s == shapes.DynamicDim {
			newData.sliceSizes[i] = operandShape.Dimensions[i]
		}
	}
	return newData, nil
}

// EqualNodeData implements nodeDataComparable for gatherNode.
func (g *gatherNode) EqualNodeData(other gobackend.NodeDataComparable) bool {
	o := other.(*gatherNode)
	if g.indexVectorAxis != o.indexVectorAxis || g.indicesAreSorted != o.indicesAreSorted {
		return false
	}
	return slices.Equal(g.offsetOutputAxes, o.offsetOutputAxes) &&
		slices.Equal(g.collapsedSlicesAxes, o.collapsedSlicesAxes) &&
		slices.Equal(g.startIndexMap, o.startIndexMap) &&
		slices.Equal(g.sliceSizes, o.sliceSizes)
}

// Gather implements the compute.Builder.
// It's a complex operation, fully described in the compute.Builder.Gather documentation.
func Gather(
	f *gobackend.Function,
	operandValue, startIndicesValue compute.Value,
	indexVectorAxis int,
	offsetOutputAxes, collapsedSliceAxes, startIndexMap, sliceSizes []int,
	indicesAreSorted bool,
) (compute.Value, error) {
	inputs, err := f.VerifyAndCastValues("Gather", operandValue, startIndicesValue)
	if err != nil {
		return nil, err
	}
	operand, startIndices := inputs[0], inputs[1]
	if operand.Shape.DType.IsPacked() {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"Gather: packed sub-byte dtype %s is not supported; use QuantizedGather or Bitcast to Uint8 first",
			operand.Shape.DType)
	}

	shape, err := shapeinference.Gather(
		operand.Shape,
		startIndices.Shape,
		indexVectorAxis,
		offsetOutputAxes,
		collapsedSliceAxes,
		startIndexMap,
		sliceSizes,
		indicesAreSorted,
	)
	if err != nil {
		return nil, err
	}
	data := &gatherNode{
		indexVectorAxis,
		offsetOutputAxes,
		collapsedSliceAxes,
		startIndexMap,
		sliceSizes,
		indicesAreSorted,
	}
	node, _ := f.GetOrCreateNode(compute.OpTypeGather, shape, inputs, data)
	return node, nil
}

//gobackend:dtypemap execGatherGeneric ints,uints
var gatherDTypeMap = gobackend.NewDTypeMap("Gather")

func execGather(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (
	*gobackend.Buffer, error) {
	_ = inputsOwned // We don't reuse the inputs.
	operand, startIndices := inputs[0], inputs[1]
	if operand.RawShape.DType.IsPacked() {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"Gather: packed sub-byte dtype %s is not supported; use QuantizedGather or Bitcast to Uint8 first",
			operand.RawShape.DType)
	}
	gatherParams := node.Data.(*gatherNode)
	outputShape := node.Shape
	if outputShape.IsDynamic() {
		var err error
		outputShape, err = shapeinference.Gather(
			operand.RawShape,
			startIndices.RawShape,
			gatherParams.indexVectorAxis,
			gatherParams.offsetOutputAxes,
			gatherParams.collapsedSlicesAxes,
			gatherParams.startIndexMap,
			gatherParams.sliceSizes,
			gatherParams.indicesAreSorted,
		)
		if err != nil {
			return nil, errors.Wrapf(err, "runtime gather shapes: operand=%s indices=%s params=%+v", operand.RawShape, startIndices.RawShape, gatherParams)
		}
	}
	if !backend.NoOps && outputShape.Size() > 0 && !outputShape.DType.IsPacked() {
		if baseOffset, ok := gatherContiguousRowOffset(operand.RawShape, startIndices, outputShape, gatherParams); ok {
			return operand.NewSubView(outputShape, baseOffset), nil
		}
	}
	output, err := backend.GetBuffer(outputShape)
	if err != nil {
		return nil, err
	}
	if output.RawShape.Size() == 0 {
		return output, nil
	}

	if tryExecGatherSingleAxis(backend, operand, startIndices, output, gatherParams) {
		return output, nil
	}

	// Where to read/write the data.
	operandBytes, err := operand.MutableBytes()
	if err != nil {
		return nil, err
	}
	outputBytes, err := output.MutableBytes()
	if err != nil {
		return nil, err
	}

	// Outer-loop: loop over the start indices and outputBytesIdx to gather from:
	gatherIt := newGatherIterator(
		startIndices.RawShape, gatherParams.indexVectorAxis,
		output.RawShape, gatherParams.offsetOutputAxes)
	indirectStartIndices := make([]int, len(gatherParams.startIndexMap))
	operandShape := operand.RawShape
	operandRank := operandShape.Rank()
	dataSize := operandShape.DType.Size()
	operandStartIndices := make([]int, operandRank)

	// Inner-loop preparation: loop over the slices to copy given the starting indices.
	operandByteStrides := make([]int, operandRank)
	{
		stride := dataSize
		for axis := operandRank - 1; axis >= 0; axis-- {
			operandByteStrides[axis] = stride
			stride *= operandShape.Dimensions[axis]
		}
	}
	// fmt.Printf("operandByteStrides: %v\n", operandByteStrides)
	slicesSize := 1
	for _, sliceDim := range gatherParams.sliceSizes {
		slicesSize *= sliceDim
	}

	// For the inner-loop, calculate the strides for the output as we traverse the slices.
	sliceOutputBytesStride := make([]int, operandRank)
	{
		// - We first need to map each slice axis to the corresponding output axis: it doesn't matter if the slice size is 1,
		//   since these are not incremented.
		mapSliceToOutputAxes := make([]int, operandRank)
		offsetOutputAxesIdx := 0
		collapsedAxes := sets.MakeWith(gatherParams.collapsedSlicesAxes...)
		for sliceAxis := range operandRank {
			if collapsedAxes.Has(sliceAxis) {
				// Collapsed, we only care about the offset axes.
				continue
			}
			mapSliceToOutputAxes[sliceAxis] = gatherParams.offsetOutputAxes[offsetOutputAxesIdx]
			offsetOutputAxesIdx++
		}
		// Now we copy over the strides calculated for the gatherIterator.
		for sliceAxis := range operandRank {
			if collapsedAxes.Has(sliceAxis) {
				// Collapsed, we only care about the offset axes.
				continue
			}
			outputAxis := mapSliceToOutputAxes[sliceAxis]
			sliceOutputBytesStride[sliceAxis] = gatherIt.outputStrides[outputAxis]
		}
	}

	// The implementation is generic on the indices dtype.
	// The operand and the output are treated as raw bytes, so they don't need a generic parameter.
	fnAny, err := gatherDTypeMap.Get(startIndices.RawShape.DType)
	if err != nil {
		return nil, err
	}
	fn := fnAny.(func(
		backend *gobackend.Backend,
		gatherParams *gatherNode,
		operandBytes, outputBytes []byte, dataSize int,
		gatherIt *gatherIterator,
		indirectStartIndices []int,
		startIndices *gobackend.Buffer,
		operandStartIndices, operandByteStrides []int,
		slicesSize int, sliceOutputBytesStride []int,
		operandDimensions []int,
	))
	fn(
		backend,
		gatherParams,
		operandBytes, outputBytes, dataSize,
		gatherIt, indirectStartIndices, startIndices,
		operandStartIndices, operandByteStrides,
		slicesSize, sliceOutputBytesStride,
		operandShape.Dimensions,
	)
	return output, nil
}

// gatherContiguousRowOffset detects axis-0 full-slice Gather ops (of any rank >= 2) whose
// runtime startIndices form a contiguous in-bounds ascending run [start, start+1, ..., start+N-1]
// along axis 0 (e.g. shifted conv1d taps, last-token Gather, or speculative history-state Gather),
// returning the starting element offset for a zero-copy sub-view.
func gatherContiguousRowOffset(operandShape shapes.Shape, startIndices *gobackend.Buffer, outputShape shapes.Shape, params *gatherNode) (int, bool) {
	rank := operandShape.Rank()
	rowRank := rank - 1
	if rank < 2 ||
		len(params.startIndexMap) != 1 || params.startIndexMap[0] != 0 ||
		len(params.collapsedSlicesAxes) != 1 || params.collapsedSlicesAxes[0] != 0 ||
		len(params.offsetOutputAxes) != rowRank ||
		len(params.sliceSizes) != rank || params.sliceSizes[0] != 1 {
		return 0, false
	}
	outRank := outputShape.Rank()
	if outRank < rowRank {
		return 0, false
	}
	rowLen := 1
	for i := range rowRank {
		if params.offsetOutputAxes[i] != outRank-rowRank+i {
			return 0, false
		}
		dim := operandShape.Dimensions[i+1]
		if params.sliceSizes[i+1] != dim && params.sliceSizes[i+1] != shapes.DynamicDim {
			return 0, false
		}
		rowLen *= dim
	}
	numRows := operandShape.Dimensions[0]
	idxCount := startIndices.RawShape.Size()
	if idxCount <= 0 || outputShape.Size() != idxCount*rowLen {
		return 0, false
	}
	switch idxFlat := startIndices.Flat.(type) {
	case []int32:
		first := int(idxFlat[0])
		if first < 0 || first+idxCount > numRows {
			return 0, false
		}
		for i := 1; i < idxCount; i++ {
			if int(idxFlat[i]) != first+i {
				return 0, false
			}
		}
		return first * rowLen, true
	case []int64:
		first := int(idxFlat[0])
		if first < 0 || first+idxCount > numRows {
			return 0, false
		}
		for i := 1; i < idxCount; i++ {
			if int(idxFlat[i]) != first+i {
				return 0, false
			}
		}
		return first * rowLen, true
	default:
		return 0, false
	}
}

const gatherMinParallelBytes = 65536

// gatherBatchOutputIsContiguous reports whether outputBytesIdx for item b in [0, gatherIt.prefixSize)
// is strictly b * chunkBytes (true when all non-unit batch axes precede all non-unit offset axes).
func gatherBatchOutputIsContiguous(gatherIt *gatherIterator, chunkBytes, totalOutputBytes int) bool {
	if gatherIt.suffixSize != 1 || gatherIt.prefixSize*chunkBytes != totalOutputBytes {
		return false
	}
	expectedStride := chunkBytes
	for axis := len(gatherIt.outputDimsForBatch) - 1; axis >= 0; axis-- {
		dim := gatherIt.outputDimsForBatch[axis]
		if dim <= 1 {
			continue
		}
		if gatherIt.outputStrides[axis] != expectedStride {
			return false
		}
		expectedStride *= dim
	}
	return expectedStride == totalOutputBytes
}

// execGatherGeneric is specialized by startIndices DType: they need to be converted to int.
// The operand and output dtypes are treated as bytes.
func execGatherGeneric[T gobackend.PODIntegerConstraints](
	backend *gobackend.Backend,
	gatherParams *gatherNode,
	operandBytes, outputBytes []byte, dataSize int,
	gatherIt *gatherIterator,
	indirectStartIndices []int,
	startIndices *gobackend.Buffer,
	operandStartIndices, operandByteStrides []int,
	slicesSize int, sliceOutputBytesStride []int,
	operandDimensions []int,
) {
	if len(outputBytes) == 0 {
		return
	}
	startIndicesFlat := startIndices.Flat.([]T)
	sliceSizes := gatherParams.sliceSizes
	operandRank := len(sliceSizes)
	startIndexMap := gatherParams.startIndexMap

	// Determine the largest contiguous block of bytes in the slice window.
	chunkBytes := dataSize
	chunkElements := 1
	var leadingSliceAxes []int
	for axis := operandRank - 1; axis >= 0; axis-- {
		if sliceSizes[axis] == 1 {
			continue
		}
		// An axis is contiguous with the preceding accumulated chunk if:
		// 1) operandByteStrides[axis] == chunkBytes
		// 2) sliceOutputBytesStride[axis] == chunkBytes
		if operandByteStrides[axis] == chunkBytes && sliceOutputBytesStride[axis] == chunkBytes {
			chunkBytes *= sliceSizes[axis]
			chunkElements *= sliceSizes[axis]
		} else {
			// Found an axis that is not contiguous with the inner chunk.
			// All remaining axes must be stepped in the loop.
			for a := 0; a <= axis; a++ {
				if sliceSizes[a] > 1 {
					leadingSliceAxes = append(leadingSliceAxes, a)
				}
			}
			break
		}
	}
	numChunks := slicesSize / chunkElements

	// Fast path for contiguous slice gathers where batch axes lead in both startIndices and output
	// (e.g., embedding lookup, token/sequence gather, batch row gather).
	// Double-check startIndexMap has unique axes so direct stride accumulation matches operandStartIndices assignment.
	uniqueIndexAxes := true
	for i := 1; i < len(startIndexMap); i++ {
		for j := range i {
			if startIndexMap[i] == startIndexMap[j] {
				uniqueIndexAxes = false
				break
			}
		}
	}
	if numChunks == 1 && uniqueIndexAxes && gatherBatchOutputIsContiguous(gatherIt, chunkBytes, len(outputBytes)) {
		batchCount := gatherIt.prefixSize
		prefixStride := gatherIt.startIndicesPrefixStride
		copyRange := func(bStart, bEnd int) {
			for b := bStart; b < bEnd; b++ {
				base := b * prefixStride
				operandBytesIdx := 0
				for ii, axis := range startIndexMap {
					idx := int(startIndicesFlat[base+ii])
					maxIdx := max(0, operandDimensions[axis]-sliceSizes[axis])
					idx = max(0, min(maxIdx, idx))
					operandBytesIdx += operandByteStrides[axis] * idx
				}
				outOff := b * chunkBytes
				copy(outputBytes[outOff:outOff+chunkBytes], operandBytes[operandBytesIdx:operandBytesIdx+chunkBytes])
			}
		}
		if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
			len(outputBytes) >= gatherMinParallelBytes && batchCount > 1 {
			minBatch := max(1, (gatherMinParallelBytes/2)/max(chunkBytes, 1))
			backend.Scheduler.ParallelizeChunks(batchCount, minBatch, copyRange)
			return
		}
		copyRange(0, batchCount)
		return
	}

	// Outer-loop: loop over the start indices and outputBytesIdx to gather from.
	var operandBytesIdx, outputBytesIdx int
	sliceIndices := make([]int, operandRank)
	for gatherIt.Next(indirectStartIndices, &outputBytesIdx) {
		// Find operand indices:
		for ii, axis := range startIndexMap {
			startIndexForAxis := startIndicesFlat[indirectStartIndices[ii]]
			idx := int(startIndexForAxis)
			// Clamp indices to valid range [0, dim-sliceSize] to match XLA/StableHLO semantics.
			dim := operandDimensions[axis]
			maxIdx := dim - sliceSizes[axis]
			maxIdx = max(0, maxIdx)
			idx = max(0, min(maxIdx, idx))
			operandStartIndices[axis] = idx
		}
		operandBytesIdx = 0
		for axis, idx := range operandStartIndices {
			operandBytesIdx += operandByteStrides[axis] * idx
		}

		if numChunks == 1 {
			copy(outputBytes[outputBytesIdx:outputBytesIdx+chunkBytes],
				operandBytes[operandBytesIdx:operandBytesIdx+chunkBytes])
			continue
		}

		// Traverse remaining slice axes copying chunks.
		for ii := range sliceIndices {
			sliceIndices[ii] = 0
		}
		for range numChunks {
			copy(outputBytes[outputBytesIdx:outputBytesIdx+chunkBytes],
				operandBytes[operandBytesIdx:operandBytesIdx+chunkBytes])

			// Increment index across non-contiguous leading axes:
			for i := len(leadingSliceAxes) - 1; i >= 0; i-- {
				axis := leadingSliceAxes[i]
				sliceIndices[axis]++
				operandBytesIdx += operandByteStrides[axis]
				outputBytesIdx += sliceOutputBytesStride[axis]
				if sliceIndices[axis] != sliceSizes[axis] {
					break
				}
				sliceIndices[axis] = 0
				operandBytesIdx -= operandByteStrides[axis] * sliceSizes[axis]
				outputBytesIdx -= sliceOutputBytesStride[axis] * sliceSizes[axis]
			}
		}
	}
}

// gatherIterator controls iteration 2 sets of indices, that move together at each iteration.
//
//   - A. startIndices tensor, which points where to get the data from in the operand.
//   - B. the output tensor, where to store the data. It iterates over the bytes, and yields the byte position of the data.
//
// The startIndices tensor iterator (A) is split into:
//
//  1. "prefix indices": batch axes before the startVectorIndex (for startIndices)
//  2. "suffix indices": batch axes that come after the startVectorIndex (for startIndices)
//
// The output iterator (B) only iterate over the batch dimensions: the offset dimensions are all part of the slice
// that is gathered (copied over) in one go. Because the offsetOutputAxes can be interleaved with the batch dimensions
// we have to keep separate indices for each axis.
// TODO: reshape and merge axes in startIndices and operand before the gather, and later reshape back the output to separate them.
type gatherIterator struct {
	prefixIdx, suffixIdx   int
	prefixSize, suffixSize int

	// startIndices state.
	startIndicesFlatIdx      int
	startIndicesPrefixStride int

	// outputIndices state.
	outputBytesIdx     int
	outputIndices      []int // Index for each axis.
	outputDimsForBatch []int // Set to 1 for the offset axes, we are only iterating over the batch indices.
	outputStrides      []int // Calculated with the offset axes.
}

func newGatherIterator(
	startIndicesShape shapes.Shape,
	startVectorIndex int,
	outputShape shapes.Shape,
	offsetOutputAxes []int,
) *gatherIterator {
	it := &gatherIterator{
		prefixSize: 1,
		suffixSize: 1,

		startIndicesPrefixStride: 1,

		outputIndices:      make([]int, outputShape.Rank()),
		outputDimsForBatch: slices.Clone(outputShape.Dimensions),
		outputStrides:      make([]int, outputShape.Rank()),
	}

	// Initialize for startIndices.
	for axis, dim := range startIndicesShape.Dimensions {
		if axis < startVectorIndex {
			it.prefixSize *= dim
		} else {
			it.startIndicesPrefixStride *= dim
			if axis > startVectorIndex {
				it.suffixSize *= dim
			}
		}
	}

	// Initialize for output.
	dataSize := outputShape.DType.Size()
	outputStride := dataSize
	for axis := outputShape.Rank() - 1; axis >= 0; axis-- {
		it.outputStrides[axis] = outputStride
		outputStride *= outputShape.Dimensions[axis]
	}
	for _, outputAxis := range offsetOutputAxes {
		it.outputDimsForBatch[outputAxis] = 1 // We don't iterate over these.
	}
	return it
}

func (it *gatherIterator) Next(startIndicesFlatIndices []int, outputByteIdx *int) (hasNext bool) {
	// iterate on output bytes:
	*outputByteIdx = it.outputBytesIdx
	for axis := len(it.outputDimsForBatch) - 1; axis >= 0; axis-- {
		if it.outputDimsForBatch[axis] == 1 {
			// This axis has dimension 1, so it never changes.
			// TODO: during initialization remove this dimensions from outputDimsForBatch, outputIndices, etc.
			continue
		}
		it.outputIndices[axis]++
		it.outputBytesIdx += it.outputStrides[axis]
		if it.outputIndices[axis] < it.outputDimsForBatch[axis] {
			// If we haven't reached the end of the axis, we are done.
			break
		}
		if axis == 0 {
			// This is the last iteration.
			break
		}

		// Go back to the start of the current index.
		it.outputIndices[axis] = 0
		it.outputBytesIdx -= it.outputStrides[axis-1] // == it.outputStrides[axis] * it.outputDimsForBatch[axis]
	}

	// iterate on startIndices:
	if it.prefixIdx == it.prefixSize {
		return false
	}
	startIndicesFlatIdx := it.startIndicesFlatIdx
	for ii := range startIndicesFlatIndices {
		startIndicesFlatIndices[ii] = startIndicesFlatIdx
		startIndicesFlatIdx += it.suffixSize
	}
	if it.suffixSize > 1 {
		it.suffixIdx++
		it.startIndicesFlatIdx++
		if it.suffixIdx < it.suffixSize {
			return true
		}
		it.startIndicesFlatIdx -= it.suffixSize
		it.suffixIdx = 0
	}
	// Increment prefix index:
	it.prefixIdx++
	it.startIndicesFlatIdx += it.startIndicesPrefixStride
	return true
}
