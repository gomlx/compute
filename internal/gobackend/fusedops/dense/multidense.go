// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package dense

import (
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
	"github.com/pkg/errors"
)

func init() {
	gobackend.BuildFusedMultiDenseDataFn = buildFusedMultiDenseData
	gobackend.MultiOutputsNodeExecutors[compute.OpTypeFusedDense] = execFusedMultiDense
}

type multiDenseSibling struct {
	options         compute.DenseConfig
	rhsCrossSize    int
	weightInputSlot int // index in leaderNode.Inputs for weight matrix W_j
	biasInputSlot   int // index in leaderNode.Inputs for optional bias_j, or -1
	dotNodeData     *dot.NodeData
}

// nodeFusedMultiDense stores metadata for a compile-time fused group of sibling
// FusedDense projections sharing the same activation input x (node.Inputs[0]).
type nodeFusedMultiDense struct {
	layout          dot.Layout
	inputDType      dtypes.DType
	batchSize       int
	lhsCrossSize    int
	contractingSize int
	gatedMul        bool // true when fused with Mul(sib0, sib1) -> single output
	siblings        []multiDenseSibling
	slotToSibling   map[int]int // weightInputSlot -> sibling index
}

// Compile-time checks that *nodeFusedMultiDense implements caching, dynamic specialization,
// and gated-FFN Mul fusion hooks.
var (
	_ gobackend.ConstantCacheNodeData                  = (*nodeFusedMultiDense)(nil)
	_ gobackend.RecomputableNodeData                   = (*nodeFusedMultiDense)(nil)
	_ gobackend.FusedMultiQuantizedDenseGatedMulTarget = (*nodeFusedMultiDense)(nil)
)

// TryFuseGatedMul folds Mul(sib0, sib1) (e.g. SwiGLU/GeGLU) into a 2-sibling FusedMultiDense node.
func (d *nodeFusedMultiDense) TryFuseGatedMul() bool {
	if d == nil || d.gatedMul || len(d.siblings) != 2 || d.batchSize != 1 {
		return false
	}
	if d.siblings[0].rhsCrossSize != d.siblings[1].rhsCrossSize || d.siblings[0].rhsCrossSize <= 0 {
		return false
	}
	switch d.inputDType {
	case dtypes.Float32, dtypes.Float64, dtypes.BFloat16, dtypes.Float16:
		d.gatedMul = true
		return true
	default:
		return false
	}
}

func buildFusedMultiDenseData(siblings []*gobackend.Node, weightInputSlots, biasInputSlots []int) any {
	if len(siblings) < 2 || len(weightInputSlots) != len(siblings) || len(biasInputSlots) != len(siblings) {
		return nil
	}
	first, ok := siblings[0].Data.(*nodeFusedDense)
	if !ok || first == nil || first.dotNodeData == nil {
		return nil
	}
	md := &nodeFusedMultiDense{
		layout:          first.layout,
		inputDType:      first.dotNodeData.InputDType,
		batchSize:       first.batchSize,
		lhsCrossSize:    first.lhsCrossSize,
		contractingSize: first.contractingSize,
		siblings:        make([]multiDenseSibling, len(siblings)),
		slotToSibling:   make(map[int]int, len(siblings)),
	}
	for i, sibNode := range siblings {
		sibData, ok := sibNode.Data.(*nodeFusedDense)
		if !ok || sibData == nil || sibData.dotNodeData == nil {
			return nil
		}
		md.siblings[i] = multiDenseSibling{
			options:         sibData.options,
			rhsCrossSize:    sibData.rhsCrossSize,
			weightInputSlot: weightInputSlots[i],
			biasInputSlot:   biasInputSlots[i],
			dotNodeData:     sibData.dotNodeData,
		}
		md.slotToSibling[weightInputSlots[i]] = i
	}
	return md
}

func (d *nodeFusedMultiDense) CacheSignature(inputIdx int) string {
	if d == nil {
		return ""
	}
	sibIdx, ok := d.slotToSibling[inputIdx]
	if !ok {
		return ""
	}
	return d.siblings[sibIdx].dotNodeData.CacheSignature(1)
}

func (d *nodeFusedMultiDense) BindConstantData(inputIdx int, cd *gobackend.ConstantData) {
	if d == nil {
		return
	}
	if sibIdx, ok := d.slotToSibling[inputIdx]; ok {
		d.siblings[sibIdx].dotNodeData.BindConstantData(1, cd)
	}
}

func (d *nodeFusedMultiDense) IsInputCached(inputIdx int) bool {
	if d == nil {
		return false
	}
	if sibIdx, ok := d.slotToSibling[inputIdx]; ok {
		return d.siblings[sibIdx].dotNodeData.IsInputCached(1)
	}
	return false
}

// Recompute implements gobackend.RecomputableNodeData for dynamic shapes (e.g., variable seq_len prefill).
func (d *nodeFusedMultiDense) Recompute(
	_ *gobackend.Backend,
	resolvedNodes []*gobackend.Node,
	originalNode *gobackend.Node,
) (any, error) {
	resolvedX := resolvedNodes[originalNode.Inputs[0].Index].Shape
	inFeatures := resolvedX.Dimensions[resolvedX.Rank()-1]
	numOut := len(d.siblings)
	if d.gatedMul {
		numOut = 1
	}
	if len(originalNode.MultiOutputsShapes) == numOut {
		for i := range numOut {
			sib := d.siblings[i]
			resolvedW := resolvedNodes[originalNode.Inputs[sib.weightInputSlot].Index].Shape
			var biasShape shapes.Shape
			if sib.biasInputSlot >= 0 {
				biasShape = resolvedNodes[originalNode.Inputs[sib.biasInputSlot].Index].Shape
			}
			outShape, err := shapeinference.FusedDense(resolvedX, resolvedW, biasShape, sib.options)
			if err != nil {
				return nil, err
			}
			originalNode.MultiOutputsShapes[i] = outShape
			if i < len(originalNode.MultiOutputsNodes) && originalNode.MultiOutputsNodes[i] != nil {
				sibNode := originalNode.MultiOutputsNodes[i]
				if sibNode.Index < len(resolvedNodes) && resolvedNodes[sibNode.Index] != nil {
					resolvedNodes[sibNode.Index].Shape = outShape
				}
			}
		}
	}
	return &nodeFusedMultiDense{
		layout:          d.layout,
		inputDType:      d.inputDType,
		batchSize:       d.batchSize,
		lhsCrossSize:    resolvedX.Size() / inFeatures,
		contractingSize: d.contractingSize,
		gatedMul:        d.gatedMul,
		siblings:        d.siblings,
		slotToSibling:   d.slotToSibling,
	}, nil
}

// execFusedMultiDense executes a compile-time fused group of sibling FusedDense
// projections sharing x = inputs[0] via matmul.ExecuteMultiRHSWithEpilogue.
func execFusedMultiDense(
	backend *gobackend.Backend,
	node *gobackend.Node,
	inputs []*gobackend.Buffer,
	_ []bool,
) ([]*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedMultiDense)
	x := inputs[0]
	numOut := len(data.siblings)
	if data.gatedMul {
		numOut = 1
	}
	outputs := make([]*gobackend.Buffer, numOut)

	releaseOutputs := func(count int) {
		for i := range count {
			if outputs[i] != nil {
				backend.PutBuffer(outputs[i])
			}
		}
	}

	allEmpty := true
	for i := range numOut {
		sib := data.siblings[i]
		outShape := node.MultiOutputsShapes[i]
		if outShape.IsDynamic() {
			xShape := node.Inputs[0].Shape
			if x != nil {
				xShape = x.RawShape
			}
			wNode := node.Inputs[sib.weightInputSlot]
			wShape := wNode.Shape
			if wBuf := inputs[sib.weightInputSlot]; wBuf != nil {
				wShape = wBuf.RawShape
			}
			var biasShape shapes.Shape
			if sib.biasInputSlot >= 0 {
				biasShape = node.Inputs[sib.biasInputSlot].Shape
				if bBuf := inputs[sib.biasInputSlot]; bBuf != nil {
					biasShape = bBuf.RawShape
				}
			}
			var err error
			outShape, err = shapeinference.FusedDense(xShape, wShape, biasShape, sib.options)
			if err != nil {
				releaseOutputs(i)
				return nil, err
			}
		}
		buf, err := backend.GetBuffer(outShape)
		if err != nil {
			releaseOutputs(i)
			return nil, err
		}
		outputs[i] = buf
		if buf.RawShape.Size() > 0 {
			allEmpty = false
		}
	}

	if backend.NoOps || allEmpty {
		return outputs, nil
	}

	var err error
	switch data.inputDType {
	case dtypes.Float32:
		err = execFusedMultiDenseFloat[float32](backend, data, inputs, outputs)
	case dtypes.Float64:
		err = execFusedMultiDenseFloat[float64](backend, data, inputs, outputs)
	case dtypes.BFloat16:
		conv := gobackend.ActiveHalfSliceConverters()
		err = execFusedMultiDenseHalf[bfloat16.BFloat16](
			backend, data, inputs, outputs, conv.BFloat16ToFloat32, conv.Float32ToBFloat16)
	case dtypes.Float16:
		conv := gobackend.ActiveHalfSliceConverters()
		err = execFusedMultiDenseHalf[float16.Float16](
			backend, data, inputs, outputs, conv.Float16ToFloat32, conv.Float32ToFloat16)
	default:
		err = errors.Wrapf(compute.ErrNotImplemented, "FusedMultiDense: dtype %s", data.inputDType)
	}
	if err != nil {
		releaseOutputs(numOut)
		return nil, err
	}
	return outputs, nil
}

// multiDensePrefillWeightLimitBytes caps combined RHS weight size for fused multi-target
// prefill (M > 8). Above this threshold (e.g. gate+up 36–72 MiB), sweeping all sibling weight
// matrices simultaneously per row-chunk evicts weights from L3/SLC across chunks, whereas
// executing siblings one-by-one keeps each weight matrix L3-resident and reuses a single tmpF32
// buffer. M <= 8 (decode and small-M speculative verify) fits in one microkernel row block and
// never re-streams weights across M-chunks, so executing all siblings together avoids extra
// worker barriers and reads LHS once.
const multiDensePrefillWeightLimitBytes = 16 * 1024 * 1024

func shouldExecuteMultiRHSTogether(data *nodeFusedMultiDense) bool {
	if data.lhsCrossSize <= 8 {
		return true
	}
	totalCols := 0
	for _, sib := range data.siblings {
		totalCols += sib.rhsCrossSize
	}
	weightBytes := int64(data.contractingSize) * int64(totalCols) * int64(data.inputDType.Size())
	return weightBytes <= multiDensePrefillWeightLimitBytes
}

func execFusedMultiDenseFloat[T float32 | float64](
	backend *gobackend.Backend,
	data *nodeFusedMultiDense,
	inputs []*gobackend.Buffer,
	outputs []*gobackend.Buffer,
) error {
	var xFlat []T
	if x := inputs[0]; x != nil && x.Flat != nil {
		xFlat = x.Flat.([]T)
	}
	numSibs := len(data.siblings)
	var targetsBuf [8]matmul.MultiRHSTarget[T, T]
	var targets []matmul.MultiRHSTarget[T, T]
	if numSibs <= len(targetsBuf) {
		targets = targetsBuf[:numSibs]
	} else {
		targets = make([]matmul.MultiRHSTarget[T, T], numSibs)
	}

	for i, sib := range data.siblings {
		var wFlat, biasFlat []T
		if w := inputs[sib.weightInputSlot]; w != nil && w.Flat != nil {
			wFlat = w.Flat.([]T)
		}
		if sib.biasInputSlot >= 0 {
			if b := inputs[sib.biasInputSlot]; b != nil && b.Flat != nil {
				biasFlat = b.Flat.([]T)
			}
		}
		var actFn activations.InPlaceFn[T]
		var biasTileFn activations.BiasTileFn[T]
		var rowPostOpFn activations.RowPostOpFn[T]
		var actMinChunk int
		if sib.options.Activation.Type != compute.ActivationNone {
			var actMeta *activations.KernelMetadata
			actFn, actMeta = activations.GetForConfig[T](sib.options.Activation)
			if actFn == nil {
				return errors.Wrapf(compute.ErrNotImplemented,
					"FusedMultiDense: activation %s not implemented for %s",
					sib.options.Activation.Type, data.inputDType)
			}
			actMinChunk = actMeta.EffectiveMinParallelChunk()
			biasTileFn = activations.GetBiasTileForConfig[T](sib.options.Activation)
			rowPostOpFn = activations.GetRowPostOpForConfig[T](sib.options.Activation)
		}
		var outSlice []T
		if !data.gatedMul {
			outSlice = outputs[i].Flat.([]T)
		}
		targets[i] = matmul.MultiRHSTarget[T, T]{
			RHS:          wFlat,
			RHSCrossSize: sib.rhsCrossSize,
			Output:       outSlice,
			Epilogue: matmul.Epilogue[T]{
				Bias:                       biasFlat,
				Activation:                 actFn,
				RowPostOp:                  rowPostOpFn,
				BiasTileActivation:         biasTileFn,
				ActivationMinParallelChunk: actMinChunk,
			},
			NodeData: sib.dotNodeData,
		}
	}

	if data.gatedMul {
		outFlat := outputs[0].Flat.([]T)
		if matmul.ExecuteGatedMultiRHSWithEpilogue[T, T](
			backend, data.layout, xFlat,
			data.batchSize, data.lhsCrossSize, data.contractingSize,
			targets[0], targets[1], outFlat, nil,
		) {
			return nil
		}
		// Fallback (M == 1 decode, AVX2, NEON, small M, or uncached weights):
		// compute target0 directly into outFlat and target1 into a temporary buffer, then multiply.
		tmpBuf, err := backend.GetBuffer(outputs[0].RawShape)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(tmpBuf)
		tmp1 := tmpBuf.Flat.([]T)
		targets[0].Output = outFlat
		targets[1].Output = tmp1
		if shouldExecuteMultiRHSTogether(data) {
			if err := matmul.ExecuteMultiRHSWithEpilogue[T, T](
				backend, data.layout, xFlat,
				data.batchSize, data.lhsCrossSize, data.contractingSize,
				targets,
			); err != nil {
				return err
			}
		} else {
			for i := range targets {
				t := &targets[i]
				if err := matmul.ExecuteWithEpilogue[T, T](
					backend, data.layout, xFlat, t.RHS,
					data.batchSize, data.lhsCrossSize, t.RHSCrossSize, data.contractingSize,
					t.Output, t.Epilogue, t.NodeData,
				); err != nil {
					return err
				}
			}
		}
		mulSlicesInPlace(backend, outFlat, tmp1)
		return nil
	}

	if !shouldExecuteMultiRHSTogether(data) {
		for i := range targets {
			t := &targets[i]
			if err := matmul.ExecuteWithEpilogue[T, T](
				backend, data.layout, xFlat, t.RHS,
				data.batchSize, data.lhsCrossSize, t.RHSCrossSize, data.contractingSize,
				t.Output, t.Epilogue, t.NodeData,
			); err != nil {
				return err
			}
		}
		return nil
	}

	return matmul.ExecuteMultiRHSWithEpilogue[T, T](
		backend, data.layout, xFlat,
		data.batchSize, data.lhsCrossSize, data.contractingSize,
		targets,
	)
}

func execFusedMultiDenseHalf[T float16.Float16 | bfloat16.BFloat16](
	backend *gobackend.Backend,
	data *nodeFusedMultiDense,
	inputs []*gobackend.Buffer,
	outputs []*gobackend.Buffer,
	toF32 func([]float32, []T),
	fromF32 func([]T, []float32),
) error {
	var xFlat []T
	if x := inputs[0]; x != nil && x.Flat != nil {
		xFlat = x.Flat.([]T)
	}
	numSibs := len(data.siblings)
	fuseHalfStore := data.batchSize == 1

	if data.gatedMul {
		return execFusedMultiDenseHalfGated(backend, data, inputs, outputs[0], toF32, fromF32)
	}

	// For large-weight prefill (M > 1), execute each sibling sequentially so only one weight
	// matrix and one tmpF32 scratch buffer occupy L3/SLC at a time, while still using inline
	// TilePostStore / DirectTileStore (Float32 -> Half) conversion per tile.
	if !shouldExecuteMultiRHSTogether(data) {
		for i, sib := range data.siblings {
			var wFlat []T
			if w := inputs[sib.weightInputSlot]; w != nil && w.Flat != nil {
				wFlat = w.Flat.([]T)
			}
			tmpF32Shape := shapes.Make(dtypes.Float32, outputs[i].RawShape.Dimensions...)
			tmpBuf, err := backend.GetBuffer(tmpF32Shape)
			if err != nil {
				return err
			}
			tmpF32 := tmpBuf.Flat.([]float32)

			var biasF32 []float32
			var biasBuf *gobackend.Buffer
			if sib.biasInputSlot >= 0 {
				if bias := inputs[sib.biasInputSlot]; bias != nil {
					if biasHalf, ok := bias.Flat.([]T); ok && len(biasHalf) > 0 {
						biasBuf, err = backend.GetBuffer(shapes.Make(dtypes.Float32, len(biasHalf)))
						if err != nil {
							backend.PutBuffer(tmpBuf)
							return err
						}
						biasF32 = biasBuf.Flat.([]float32)
						toF32(biasF32, biasHalf)
					} else if bF32, ok := bias.Flat.([]float32); ok {
						biasF32 = bF32
					}
				}
			}

			var actFn activations.InPlaceFn[float32]
			var biasTileFn activations.BiasTileFn[float32]
			var rowPostOpFn activations.RowPostOpFn[float32]
			var actMinChunk int
			if sib.options.Activation.Type != compute.ActivationNone {
				var actMeta *activations.KernelMetadata
				actFn, actMeta = activations.GetForConfig[float32](sib.options.Activation)
				if actFn == nil {
					backend.PutBuffer(tmpBuf)
					if biasBuf != nil {
						backend.PutBuffer(biasBuf)
					}
					return errors.Wrapf(compute.ErrNotImplemented,
						"FusedMultiDense: activation %s not implemented for %s",
						sib.options.Activation.Type, data.inputDType)
				}
				actMinChunk = actMeta.EffectiveMinParallelChunk()
				biasTileFn = activations.GetBiasTileForConfig[float32](sib.options.Activation)
				rowPostOpFn = activations.GetRowPostOpForConfig[float32](sib.options.Activation)
			}

			epilogue := matmul.Epilogue[float32]{
				Bias:                       biasF32,
				Activation:                 actFn,
				ActivationType:             sib.options.Activation.Type,
				RowPostOp:                  rowPostOpFn,
				BiasTileActivation:         biasTileFn,
				ActivationMinParallelChunk: actMinChunk,
			}
			outHalf := outputs[i].Flat.([]T)
			if fuseHalfStore {
				epilogue.TilePostStore = makeHalfTilePostStore(outHalf, fromF32)
				epilogue.DirectTileStore = makeHalfDirectTileStore(outHalf, sib.rhsCrossSize, fromF32)
				epilogue.DirectOut = outHalf
			}

			err = matmul.ExecuteWithEpilogue[T, float32](
				backend, data.layout, xFlat, wFlat,
				data.batchSize, data.lhsCrossSize, sib.rhsCrossSize, data.contractingSize,
				tmpF32, epilogue, sib.dotNodeData,
			)
			if err == nil && !fuseHalfStore {
				gobackend.ParallelConvertSlice(backend, outHalf, tmpF32, fromF32)
			}
			backend.PutBuffer(tmpBuf)
			if biasBuf != nil {
				backend.PutBuffer(biasBuf)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}

	var targetsBuf [8]matmul.MultiRHSTarget[T, float32]
	var targets []matmul.MultiRHSTarget[T, float32]
	if numSibs <= len(targetsBuf) {
		targets = targetsBuf[:numSibs]
	} else {
		targets = make([]matmul.MultiRHSTarget[T, float32], numSibs)
	}

	var tmpF32BufsBuf [8]*gobackend.Buffer
	var tmpF32Bufs []*gobackend.Buffer
	if numSibs <= len(tmpF32BufsBuf) {
		tmpF32Bufs = tmpF32BufsBuf[:numSibs]
	} else {
		tmpF32Bufs = make([]*gobackend.Buffer, numSibs)
	}
	var biasF32Bufs []*gobackend.Buffer
	defer func() {
		for _, b := range tmpF32Bufs {
			if b != nil {
				backend.PutBuffer(b)
			}
		}
		for _, b := range biasF32Bufs {
			if b != nil {
				backend.PutBuffer(b)
			}
		}
	}()

	for i, sib := range data.siblings {
		var wFlat []T
		if w := inputs[sib.weightInputSlot]; w != nil && w.Flat != nil {
			wFlat = w.Flat.([]T)
		}
		tmpF32Shape := shapes.Make(dtypes.Float32, outputs[i].RawShape.Dimensions...)
		tmpBuf, err := backend.GetBuffer(tmpF32Shape)
		if err != nil {
			return err
		}
		tmpF32Bufs[i] = tmpBuf
		tmpF32 := tmpBuf.Flat.([]float32)

		var biasF32 []float32
		if sib.biasInputSlot >= 0 {
			if bias := inputs[sib.biasInputSlot]; bias != nil {
				if biasHalf, ok := bias.Flat.([]T); ok && len(biasHalf) > 0 {
					biasBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, len(biasHalf)))
					if err != nil {
						return err
					}
					biasF32Bufs = append(biasF32Bufs, biasBuf)
					biasF32 = biasBuf.Flat.([]float32)
					toF32(biasF32, biasHalf)
				} else if bF32, ok := bias.Flat.([]float32); ok {
					biasF32 = bF32
				}
			}
		}

		var actFn activations.InPlaceFn[float32]
		var biasTileFn activations.BiasTileFn[float32]
		var rowPostOpFn activations.RowPostOpFn[float32]
		var actMinChunk int
		if sib.options.Activation.Type != compute.ActivationNone {
			var actMeta *activations.KernelMetadata
			actFn, actMeta = activations.GetForConfig[float32](sib.options.Activation)
			if actFn == nil {
				return errors.Wrapf(compute.ErrNotImplemented,
					"FusedMultiDense: activation %s not implemented for %s",
					sib.options.Activation.Type, data.inputDType)
			}
			actMinChunk = actMeta.EffectiveMinParallelChunk()
			biasTileFn = activations.GetBiasTileForConfig[float32](sib.options.Activation)
			rowPostOpFn = activations.GetRowPostOpForConfig[float32](sib.options.Activation)
		}

		epilogue := matmul.Epilogue[float32]{
			Bias:                       biasF32,
			Activation:                 actFn,
			ActivationType:             sib.options.Activation.Type,
			RowPostOp:                  rowPostOpFn,
			BiasTileActivation:         biasTileFn,
			ActivationMinParallelChunk: actMinChunk,
		}
		if fuseHalfStore {
			outHalf := outputs[i].Flat.([]T)
			epilogue.TilePostStore = makeHalfTilePostStore(outHalf, fromF32)
			epilogue.DirectTileStore = makeHalfDirectTileStore(outHalf, sib.rhsCrossSize, fromF32)
			epilogue.DirectOut = outHalf
		}

		targets[i] = matmul.MultiRHSTarget[T, float32]{
			RHS:          wFlat,
			RHSCrossSize: sib.rhsCrossSize,
			Output:       tmpF32,
			Epilogue:     epilogue,
			NodeData:     sib.dotNodeData,
		}
	}

	if err := matmul.ExecuteMultiRHSWithEpilogue[T, float32](
		backend, data.layout, xFlat,
		data.batchSize, data.lhsCrossSize, data.contractingSize,
		targets,
	); err != nil {
		return err
	}

	if !fuseHalfStore {
		for i := range numSibs {
			outHalf := outputs[i].Flat.([]T)
			tmpF32 := tmpF32Bufs[i].Flat.([]float32)
			gobackend.ParallelConvertSlice(backend, outHalf, tmpF32, fromF32)
		}
	}
	return nil
}

func mulSlicesInPlace[T float32 | float64](backend *gobackend.Backend, dst, src []T) {
	n := len(dst)
	const minChunk = 16384
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && n > 2*minChunk {
		backend.Scheduler.ParallelizeChunks(n, minChunk, func(start, end int) {
			for i := start; i < end; i++ {
				dst[i] *= src[i]
			}
		})
		return
	}
	for i := range n {
		dst[i] *= src[i]
	}
}

func execFusedMultiDenseHalfGated[T float16.Float16 | bfloat16.BFloat16](
	backend *gobackend.Backend,
	data *nodeFusedMultiDense,
	inputs []*gobackend.Buffer,
	output *gobackend.Buffer,
	toF32 func([]float32, []T),
	fromF32 func([]T, []float32),
) error {
	var xFlat []T
	if x := inputs[0]; x != nil && x.Flat != nil {
		xFlat = x.Flat.([]T)
	}
	outHalf := output.Flat.([]T)
	rhsCrossSize := data.siblings[0].rhsCrossSize

	var targets [2]matmul.MultiRHSTarget[T, float32]
	var biasF32Bufs []*gobackend.Buffer
	defer func() {
		for _, b := range biasF32Bufs {
			if b != nil {
				backend.PutBuffer(b)
			}
		}
	}()

	for i, sib := range data.siblings {
		var wFlat []T
		if w := inputs[sib.weightInputSlot]; w != nil && w.Flat != nil {
			wFlat = w.Flat.([]T)
		}
		var biasF32 []float32
		if sib.biasInputSlot >= 0 {
			if bias := inputs[sib.biasInputSlot]; bias != nil {
				if biasHalf, ok := bias.Flat.([]T); ok && len(biasHalf) > 0 {
					biasBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, len(biasHalf)))
					if err != nil {
						return err
					}
					biasF32Bufs = append(biasF32Bufs, biasBuf)
					biasF32 = biasBuf.Flat.([]float32)
					toF32(biasF32, biasHalf)
				} else if bF32, ok := bias.Flat.([]float32); ok {
					biasF32 = bF32
				}
			}
		}
		var actFn activations.InPlaceFn[float32]
		var biasTileFn activations.BiasTileFn[float32]
		var rowPostOpFn activations.RowPostOpFn[float32]
		var actMinChunk int
		if sib.options.Activation.Type != compute.ActivationNone {
			var actMeta *activations.KernelMetadata
			actFn, actMeta = activations.GetForConfig[float32](sib.options.Activation)
			if actFn == nil {
				return errors.Wrapf(compute.ErrNotImplemented,
					"FusedMultiDense: activation %s not implemented for %s",
					sib.options.Activation.Type, data.inputDType)
			}
			actMinChunk = actMeta.EffectiveMinParallelChunk()
			biasTileFn = activations.GetBiasTileForConfig[float32](sib.options.Activation)
			rowPostOpFn = activations.GetRowPostOpForConfig[float32](sib.options.Activation)
		}
		targets[i] = matmul.MultiRHSTarget[T, float32]{
			RHS:          wFlat,
			RHSCrossSize: sib.rhsCrossSize,
			Epilogue: matmul.Epilogue[float32]{
				Bias:                       biasF32,
				Activation:                 actFn,
				RowPostOp:                  rowPostOpFn,
				BiasTileActivation:         biasTileFn,
				ActivationMinParallelChunk: actMinChunk,
			},
			NodeData: sib.dotNodeData,
		}
	}

	// Fast path: L2-resident fused gated prefill (zero tmpF32 allocation, zero intermediate writes).
	directStore := makeHalfDirectTileStore(outHalf, rhsCrossSize, fromF32)
	targets[0].Epilogue.DirectOut = outHalf
	if matmul.ExecuteGatedMultiRHSWithEpilogue[T, float32](
		backend, data.layout, xFlat,
		data.batchSize, data.lhsCrossSize, data.contractingSize,
		targets[0], targets[1], nil, directStore,
	) {
		return nil
	}

	// Fallback (M == 1 decode, AVX2, NEON, small M, or uncached weights):
	// accumulate both targets in Float32, multiply in Float32, and convert once to Half.
	tmpF32Shape := shapes.Make(dtypes.Float32, output.RawShape.Dimensions...)
	tmp0Buf, err := backend.GetBuffer(tmpF32Shape)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(tmp0Buf)
	tmp1Buf, err := backend.GetBuffer(tmpF32Shape)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(tmp1Buf)
	tmp0 := tmp0Buf.Flat.([]float32)
	tmp1 := tmp1Buf.Flat.([]float32)
	targets[0].Output = tmp0
	targets[1].Output = tmp1

	if shouldExecuteMultiRHSTogether(data) {
		if err := matmul.ExecuteMultiRHSWithEpilogue[T, float32](
			backend, data.layout, xFlat,
			data.batchSize, data.lhsCrossSize, data.contractingSize,
			targets[:],
		); err != nil {
			return err
		}
	} else {
		for i := range targets {
			t := &targets[i]
			if err := matmul.ExecuteWithEpilogue[T, float32](
				backend, data.layout, xFlat, t.RHS,
				data.batchSize, data.lhsCrossSize, t.RHSCrossSize, data.contractingSize,
				t.Output, t.Epilogue, t.NodeData,
			); err != nil {
				return err
			}
		}
	}
	mulSlicesInPlace(backend, tmp0, tmp1)
	gobackend.ParallelConvertSlice(backend, outHalf, tmp0, fromF32)
	return nil
}
