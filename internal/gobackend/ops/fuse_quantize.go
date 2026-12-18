// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	gobackend.RegisterTransformation(80, &quantizeFusion{})
}

// quantizeFusion fuses three common bit-exact quantization/dequantization subgraphs into
// single-pass SIMD CustomExecutor nodes (eliminating redundant DRAM round-trips and
// scheduler barriers in quantized vision and transformer models):
//
//  1. QuantizeLinear (Float32 -> Uint8|Int8):
//     ConvertDType(Clamp(lo, [Add(] Round(Div|Mul(x, scale)) [, zp)], hi), Uint8|Int8)
//     where scale, zp (optional), lo, hi are scalar Float32 tensors.
//
//  2. ConvertSubScalarInt32 (Uint8|Int8 -> Int32 - zp):
//     Sub(ConvertDType(x, Int32), scalar_zp)
//
//  3. DequantizeInt32Affine (Int32 -> Float32 * scale [+ bias]):
//     [Add(] Mul(ConvertDType(x, Float32), scale) [, bias)]
//     where scale and bias are scalar or single-axis per-channel Float32 tensors.
type quantizeFusion struct{}

func (p *quantizeFusion) Name() string { return "QuantizeFusion" }

func (p *quantizeFusion) Apply(b *gobackend.Builder) (bool, error) {
	for _, f := range b.Functions {
		fuseQuantizeInFunction(f)
	}
	return false, nil
}

// Arch-specific / SIMD kernel hooks populated in fuse_quantize_{simd,amd64,arm64}.go.
var (
	quantizeLinearF32ToU8Kernel func(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool)
	quantizeLinearF32ToI8Kernel func(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool)

	convertSubU8ToI32Kernel func(src []uint8, dst []int32, zp int32)
	convertSubI8ToI32Kernel func(src []int8, dst []int32, zp int32)

	dequantI32AffineScalarKernel  func(src []int32, dst []float32, scale, bias float32, hasBias bool)
	dequantI32AffineInner1Kernel  func(src []int32, dst []float32, scale, bias []float32, outer, C int, scaleScalar, biasScalar, hasBias bool)
)

const (
	quantizeFusionMinParallelElems = 65536
	quantizeFusionParallelBlock    = 64
)

type fusedQuantizeLinearData struct {
	dstDType dtypes.DType
	hasZP    bool
	isMul    bool
}

type fusedConvertSubInt32Data struct {
	srcDType dtypes.DType
}

type fusedDequantizeAffineData struct {
	hasBias   bool
	scaleAxis int // -1 for scalar, >= 0 for per-channel axis
	biasAxis  int // -1 for scalar, >= 0 for per-channel axis (only valid when hasBias)
}

func fuseQuantizeInFunction(f *gobackend.Function) {
	if len(f.Nodes) == 0 {
		return
	}

	// Count live references to each node (inputs, closure captures, and function outputs).
	refCount := make(map[*gobackend.Node]int, len(f.Nodes))
	pinned := make(map[*gobackend.Node]bool, len(f.Outputs))
	for _, out := range f.Outputs {
		refCount[out]++
		pinned[out] = true
	}
	for _, n := range f.Nodes {
		for _, in := range n.Inputs {
			refCount[in]++
		}
		for _, caps := range n.CapturedInputs {
			for _, in := range caps {
				refCount[in]++
				pinned[in] = true
			}
		}
	}

	absorbed := make(map[*gobackend.Node]bool)
	canAbsorb := func(n *gobackend.Node) bool {
		return n != nil && !pinned[n] && !absorbed[n] && refCount[n] == 1 && n.CustomExecutor == nil
	}
	markAbsorbed := func(nodes ...*gobackend.Node) {
		for _, n := range nodes {
			if n != nil {
				absorbed[n] = true
			}
		}
	}

	for _, node := range f.Nodes {
		if node.CustomExecutor != nil || absorbed[node] {
			continue
		}
		switch node.OpType {
		case compute.OpTypeConvertDType:
			tryFuseQuantizeLinear(node, canAbsorb, markAbsorbed)
		case compute.OpTypeSub:
			tryFuseConvertSubInt32(node, canAbsorb, markAbsorbed)
		case compute.OpTypeAdd:
			tryFuseDequantizeInt32Affine(node, canAbsorb, markAbsorbed, true)
		case compute.OpTypeMul:
			if !canAbsorb(node) {
				tryFuseDequantizeInt32Affine(node, canAbsorb, markAbsorbed, false)
			}
		}
	}

	// Second pass: fuse standalone Mul(ConvertDType(Int32->Float32), scale) whose consumer was
	// not a fusible Add (e.g. consumed by HardSwish, Conv, etc.).
	for _, node := range f.Nodes {
		if node.CustomExecutor != nil || absorbed[node] || node.OpType != compute.OpTypeMul {
			continue
		}
		if refCount[node] > 0 {
			tryFuseDequantizeInt32Affine(node, canAbsorb, markAbsorbed, false)
		}
	}
}

// unwrapScalarNode unwraps trivial identity/reshape/broadcast wrappers around a scalar (size-1) node.
func unwrapScalarNode(n *gobackend.Node) *gobackend.Node {
	for n != nil {
		if !n.Shape.IsDynamic() && n.Shape.Size() == 1 {
			// Still unwrap trivial BroadcastInDim/Reshape/Identity to reach the underlying scalar.
			if (n.OpType == compute.OpTypeIdentity || n.OpType == compute.OpTypeReshape ||
				n.OpType == compute.OpTypeBroadcastInDim || n.OpType == compute.OpTypeDynamicBroadcastInDim) &&
				len(n.Inputs) >= 1 && !n.Inputs[0].Shape.IsDynamic() && n.Inputs[0].Shape.Size() == 1 {
				n = n.Inputs[0]
				continue
			}
			return n
		}
		if (n.OpType == compute.OpTypeBroadcastInDim || n.OpType == compute.OpTypeDynamicBroadcastInDim) &&
			len(n.Inputs) >= 1 && !n.Inputs[0].Shape.IsDynamic() && n.Inputs[0].Shape.Size() == 1 {
			n = n.Inputs[0]
			continue
		}
		return nil
	}
	return nil
}

// matchQuantizeLinearOp checks:
//
//	node = ConvertDType(clampNode, Uint8|Int8)
//	clampNode = Clamp(lo, addOrRoundNode, hi)
//	addOrRoundNode = Add(roundNode, zp) | Add(zp, roundNode) | roundNode
//	roundNode = Round(divOrMulNode)
//	divOrMulNode = Div(x, scale) | Mul(x, scale) | Mul(scale, x)
func tryFuseQuantizeLinear(node *gobackend.Node, canAbsorb func(*gobackend.Node) bool, markAbsorbed func(...*gobackend.Node)) {
	dstDType := node.Shape.DType
	if dstDType != dtypes.Uint8 && dstDType != dtypes.Int8 {
		return
	}
	if len(node.Inputs) != 1 {
		return
	}
	clampNode := node.Inputs[0]
	if !canAbsorb(clampNode) || clampNode.OpType != compute.OpTypeClamp || clampNode.Shape.DType != dtypes.Float32 || len(clampNode.Inputs) != 3 {
		return
	}
	loNode := unwrapScalarNode(clampNode.Inputs[0])
	midNode := clampNode.Inputs[1]
	hiNode := unwrapScalarNode(clampNode.Inputs[2])
	if loNode == nil || hiNode == nil || loNode.Shape.DType != dtypes.Float32 || hiNode.Shape.DType != dtypes.Float32 {
		return
	}

	var addNode, zpNode, roundNode *gobackend.Node
	if midNode.OpType == compute.OpTypeAdd && canAbsorb(midNode) && len(midNode.Inputs) == 2 {
		addNode = midNode
		if s := unwrapScalarNode(addNode.Inputs[1]); s != nil && s.Shape.DType == dtypes.Float32 {
			roundNode = addNode.Inputs[0]
			zpNode = s
		} else if s := unwrapScalarNode(addNode.Inputs[0]); s != nil && s.Shape.DType == dtypes.Float32 {
			roundNode = addNode.Inputs[1]
			zpNode = s
		} else {
			return
		}
	} else {
		roundNode = midNode
	}

	if !canAbsorb(roundNode) || roundNode.OpType != compute.OpTypeRound || roundNode.Shape.DType != dtypes.Float32 || len(roundNode.Inputs) != 1 {
		return
	}

	scaleOp := roundNode.Inputs[0]
	if !canAbsorb(scaleOp) || len(scaleOp.Inputs) != 2 || scaleOp.Shape.DType != dtypes.Float32 {
		return
	}

	var xNode, scaleNode *gobackend.Node
	var isMul bool
	switch scaleOp.OpType {
	case compute.OpTypeDiv:
		s := unwrapScalarNode(scaleOp.Inputs[1])
		if s == nil || s.Shape.DType != dtypes.Float32 {
			return
		}
		xNode = scaleOp.Inputs[0]
		scaleNode = s
		isMul = false
	case compute.OpTypeMul:
		if s := unwrapScalarNode(scaleOp.Inputs[1]); s != nil && s.Shape.DType == dtypes.Float32 {
			xNode = scaleOp.Inputs[0]
			scaleNode = s
			isMul = true
		} else if s := unwrapScalarNode(scaleOp.Inputs[0]); s != nil && s.Shape.DType == dtypes.Float32 {
			xNode = scaleOp.Inputs[1]
			scaleNode = s
			isMul = true
		} else {
			return
		}
	default:
		return
	}

	if xNode.Shape.DType != dtypes.Float32 || xNode.Shape.Rank() != node.Shape.Rank() {
		return
	}
	// Ensure xNode has the exact same dimensions as node (no hidden non-scalar broadcasting).
	for axis := range node.Shape.Rank() {
		if xNode.Shape.Dimensions[axis] != node.Shape.Dimensions[axis] {
			return
		}
	}

	node.MergeAnnotationsFrom(clampNode, compute.OpTypeClamp)
	if addNode != nil {
		node.MergeAnnotationsFrom(addNode, compute.OpTypeAdd)
	}
	node.MergeAnnotationsFrom(roundNode, compute.OpTypeRound)
	node.MergeAnnotationsFrom(scaleOp, scaleOp.OpType)

	if zpNode != nil {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, zpNode, loNode, hiNode}
	} else {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, loNode, hiNode}
	}
	node.Data = &fusedQuantizeLinearData{
		dstDType: dstDType,
		hasZP:    zpNode != nil,
		isMul:    isMul,
	}
	markAbsorbed(clampNode, addNode, roundNode, scaleOp)
	node.CustomExecutor = execFusedQuantizeLinear
}

// tryFuseConvertSubInt32 matches:
//
//	node = Sub(ConvertDType(x_u8_or_i8, Int32), scalar_zp_i32)
func tryFuseConvertSubInt32(node *gobackend.Node, canAbsorb func(*gobackend.Node) bool, markAbsorbed func(...*gobackend.Node)) {
	if node.Shape.DType != dtypes.Int32 || len(node.Inputs) != 2 {
		return
	}
	convNode := node.Inputs[0]
	zpNode := unwrapScalarNode(node.Inputs[1])
	if zpNode == nil || zpNode.Shape.DType != dtypes.Int32 {
		return
	}
	if !canAbsorb(convNode) || convNode.OpType != compute.OpTypeConvertDType || len(convNode.Inputs) != 1 {
		return
	}
	xNode := convNode.Inputs[0]
	srcDT := xNode.Shape.DType
	if srcDT != dtypes.Uint8 && srcDT != dtypes.Int8 {
		return
	}
	if xNode.Shape.Rank() != node.Shape.Rank() {
		return
	}
	for axis := range node.Shape.Rank() {
		if xNode.Shape.Dimensions[axis] != node.Shape.Dimensions[axis] {
			return
		}
	}

	node.MergeAnnotationsFrom(convNode, compute.OpTypeConvertDType)
	node.Inputs = []*gobackend.Node{xNode, zpNode}
	node.Data = &fusedConvertSubInt32Data{srcDType: srcDT}
	markAbsorbed(convNode)
	node.CustomExecutor = execFusedConvertSubInt32
}

// matchBroadcastParam checks whether param is either a scalar (axis=-1) or a 1-axis per-channel
// Float32 broadcast matching x along a single static axis (axis >= 0).
// Returns (unwrappedParam, axis, true) on match.
func matchBroadcastParam(param, x *gobackend.Node) (*gobackend.Node, int, bool) {
	if param == nil || param.Shape.DType != dtypes.Float32 {
		return nil, -1, false
	}
	if s := unwrapScalarNode(param); s != nil {
		return s, -1, true
	}
	// Check BroadcastInDim of a 1D [C] tensor onto a single axis of x.
	if param.OpType == compute.OpTypeBroadcastInDim && len(param.Inputs) == 1 {
		if axes, ok := param.Data.([]int); ok && len(axes) == 1 {
			base := param.Inputs[0]
			chAxis := axes[0]
			if !base.Shape.IsDynamic() && base.Shape.Rank() == 1 && chAxis >= 0 && chAxis < x.Shape.Rank() {
				if x.Shape.Dimensions[chAxis] == base.Shape.Dimensions[0] && base.Shape.Dimensions[0] > 0 {
					return base, chAxis, true
				}
			}
		}
	}
	if param.Shape.IsDynamic() || param.Shape.Rank() != x.Shape.Rank() {
		return nil, -1, false
	}
	chAxis := -1
	for axis, dim := range param.Shape.Dimensions {
		if dim == 1 {
			continue
		}
		if chAxis != -1 || dim <= 0 || x.Shape.Dimensions[axis] != dim {
			return nil, -1, false
		}
		chAxis = axis
	}
	if chAxis == -1 {
		return param, -1, true
	}
	return param, chAxis, true
}

// tryFuseDequantizeInt32Affine matches:
//   - withAdd=true:  Add(Mul(ConvertDType(x_i32, Float32), scale), bias) (commuted variants allowed)
//   - withAdd=false: Mul(ConvertDType(x_i32, Float32), scale) (commuted variants allowed)
func tryFuseDequantizeInt32Affine(node *gobackend.Node, canAbsorb func(*gobackend.Node) bool, markAbsorbed func(...*gobackend.Node), withAdd bool) {
	if node.Shape.DType != dtypes.Float32 || len(node.Inputs) != 2 {
		return
	}

	var mulNode, biasNode *gobackend.Node
	biasAxis := -1

	if withAdd {
		// One input must be a fusible Mul, the other a scalar or per-channel bias.
		cand0, cand1 := node.Inputs[0], node.Inputs[1]
		if cand0.OpType == compute.OpTypeMul && canAbsorb(cand0) {
			if b, ax, ok := matchBroadcastParam(cand1, node); ok {
				mulNode = cand0
				biasNode = b
				biasAxis = ax
			}
		}
		if mulNode == nil && cand1.OpType == compute.OpTypeMul && canAbsorb(cand1) {
			if b, ax, ok := matchBroadcastParam(cand0, node); ok {
				mulNode = cand1
				biasNode = b
				biasAxis = ax
			}
		}
		if mulNode == nil {
			return
		}
	} else {
		mulNode = node
	}

	if len(mulNode.Inputs) != 2 || mulNode.Shape.DType != dtypes.Float32 {
		return
	}

	var convNode, scaleNode *gobackend.Node
	scaleAxis := -1
	c0, c1 := mulNode.Inputs[0], mulNode.Inputs[1]
	if c0.OpType == compute.OpTypeConvertDType && canAbsorb(c0) && len(c0.Inputs) == 1 && c0.Inputs[0].Shape.DType == dtypes.Int32 {
		if s, ax, ok := matchBroadcastParam(c1, node); ok {
			convNode = c0
			scaleNode = s
			scaleAxis = ax
		}
	}
	if convNode == nil && c1.OpType == compute.OpTypeConvertDType && canAbsorb(c1) && len(c1.Inputs) == 1 && c1.Inputs[0].Shape.DType == dtypes.Int32 {
		if s, ax, ok := matchBroadcastParam(c0, node); ok {
			convNode = c1
			scaleNode = s
			scaleAxis = ax
		}
	}
	if convNode == nil {
		return
	}

	// If both scale and bias are per-channel, require them to broadcast along the same axis.
	if withAdd && scaleAxis >= 0 && biasAxis >= 0 && scaleAxis != biasAxis {
		return
	}

	xNode := convNode.Inputs[0]
	if xNode.Shape.Rank() != node.Shape.Rank() {
		return
	}
	for axis := range node.Shape.Rank() {
		if xNode.Shape.Dimensions[axis] != node.Shape.Dimensions[axis] {
			return
		}
	}

	if withAdd {
		node.MergeAnnotationsFrom(mulNode, compute.OpTypeMul)
	}
	node.MergeAnnotationsFrom(convNode, compute.OpTypeConvertDType)

	if withAdd {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, biasNode}
	} else {
		node.Inputs = []*gobackend.Node{xNode, scaleNode}
	}
	node.Data = &fusedDequantizeAffineData{
		hasBias:   withAdd,
		scaleAxis: scaleAxis,
		biasAxis:  biasAxis,
	}
	if withAdd {
		markAbsorbed(mulNode, convNode)
	} else {
		markAbsorbed(convNode)
	}
	node.CustomExecutor = execFusedDequantizeInt32Affine
}

// --- Executors ---

func execFusedQuantizeLinear(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedQuantizeLinearData)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = cfg.dstDType

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	src := xBuf.Flat.([]float32)
	scale := inputs[1].Flat.([]float32)[0]
	var zp, lo, hi float32
	if cfg.hasZP {
		zp = inputs[2].Flat.([]float32)[0]
		lo = inputs[3].Flat.([]float32)[0]
		hi = inputs[4].Flat.([]float32)[0]
	} else {
		lo = inputs[2].Flat.([]float32)[0]
		hi = inputs[3].Flat.([]float32)[0]
	}

	n := len(src)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	if cfg.dstDType == dtypes.Uint8 {
		dst := output.Flat.([]uint8)
		runChunk := func(start, end int) {
			if quantizeLinearF32ToU8Kernel != nil {
				quantizeLinearF32ToU8Kernel(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
				return
			}
			quantizeLinearF32ToU8Scalar(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				loIdx := bStart * quantizeFusionParallelBlock
				hiIdx := min(bEnd*quantizeFusionParallelBlock, n)
				runChunk(loIdx, hiIdx)
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	dst := output.Flat.([]int8)
	runChunk := func(start, end int) {
		if quantizeLinearF32ToI8Kernel != nil {
			quantizeLinearF32ToI8Kernel(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
			return
		}
		quantizeLinearF32ToI8Scalar(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
	}
	if useParallel {
		numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
		minBlocks := max(1, 32768/quantizeFusionParallelBlock)
		backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
			loIdx := bStart * quantizeFusionParallelBlock
			hiIdx := min(bEnd*quantizeFusionParallelBlock, n)
			runChunk(loIdx, hiIdx)
		})
	} else {
		runChunk(0, n)
	}
	return output, nil
}

func quantizeLinearF32ToU8Scalar(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool) {
	for i, x := range src {
		var v float32
		if isMul {
			v = x * scale
		} else {
			v = x / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = uint8(v)
	}
}

func quantizeLinearF32ToI8Scalar(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool) {
	for i, x := range src {
		var v float32
		if isMul {
			v = x * scale
		} else {
			v = x / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = int8(v)
	}
}

func execFusedConvertSubInt32(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedConvertSubInt32Data)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = dtypes.Int32

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	zp := inputs[1].Flat.([]int32)[0]
	dst := output.Flat.([]int32)
	n := len(dst)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	if cfg.srcDType == dtypes.Uint8 {
		src := xBuf.Flat.([]uint8)
		runChunk := func(start, end int) {
			if convertSubU8ToI32Kernel != nil {
				convertSubU8ToI32Kernel(src[start:end], dst[start:end], zp)
				return
			}
			for i := start; i < end; i++ {
				dst[i] = int32(src[i]) - zp
			}
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	src := xBuf.Flat.([]int8)
	runChunk := func(start, end int) {
		if convertSubI8ToI32Kernel != nil {
			convertSubI8ToI32Kernel(src[start:end], dst[start:end], zp)
			return
		}
		for i := start; i < end; i++ {
			dst[i] = int32(src[i]) - zp
		}
	}
	if useParallel {
		numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
		minBlocks := max(1, 32768/quantizeFusionParallelBlock)
		backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
			runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
		})
	} else {
		runChunk(0, n)
	}
	return output, nil
}

func execFusedDequantizeInt32Affine(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedDequantizeAffineData)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = dtypes.Float32

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	src := xBuf.Flat.([]int32)
	dst := output.Flat.([]float32)
	scaleFlat := inputs[1].Flat.([]float32)
	var biasFlat []float32
	if cfg.hasBias {
		biasFlat = inputs[2].Flat.([]float32)
	}

	chAxis := cfg.scaleAxis
	if chAxis < 0 && cfg.hasBias {
		chAxis = cfg.biasAxis
	}

	n := len(src)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	// Case 1: Both scale and (optional) bias are scalars.
	if chAxis < 0 {
		s := scaleFlat[0]
		var b float32
		if cfg.hasBias {
			b = biasFlat[0]
		}
		runChunk := func(start, end int) {
			if dequantI32AffineScalarKernel != nil {
				dequantI32AffineScalarKernel(src[start:end], dst[start:end], s, b, cfg.hasBias)
				return
			}
			dequantI32AffineScalarFallback(src[start:end], dst[start:end], s, b, cfg.hasBias)
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	// Case 2: Per-channel along chAxis (outer, C, inner).
	dims := xBuf.RawShape.Dimensions
	outer := 1
	for i := range chAxis {
		outer *= dims[i]
	}
	C := dims[chAxis]
	inner := 1
	for i := chAxis + 1; i < len(dims); i++ {
		inner *= dims[i]
	}

	scaleScalar := cfg.scaleAxis < 0
	biasScalar := !cfg.hasBias || cfg.biasAxis < 0

	if inner == 1 {
		runRows := func(rStart, rEnd int) {
			off := rStart * C
			rows := rEnd - rStart
			if dequantI32AffineInner1Kernel != nil {
				dequantI32AffineInner1Kernel(src[off:off+rows*C], dst[off:off+rows*C], scaleFlat, biasFlat, rows, C, scaleScalar, biasScalar, cfg.hasBias)
				return
			}
			dequantI32AffineInner1Fallback(src[off:off+rows*C], dst[off:off+rows*C], scaleFlat, biasFlat, rows, C, scaleScalar, biasScalar, cfg.hasBias)
		}
		if useParallel && outer > 1 {
			backend.Scheduler.ParallelizeChunks(outer, 1, runRows)
		} else {
			runRows(0, outer)
		}
		return output, nil
	}

	// NCHW-style planes: (outer * C) contiguous planes of length inner.
	totalPlanes := outer * C
	runPlanes := func(pStart, pEnd int) {
		for p := pStart; p < pEnd; p++ {
			c := p % C
			s := scaleFlat[0]
			if !scaleScalar {
				s = scaleFlat[c]
			}
			var b float32
			if cfg.hasBias {
				if biasScalar {
					b = biasFlat[0]
				} else {
					b = biasFlat[c]
				}
			}
			off := p * inner
			if dequantI32AffineScalarKernel != nil {
				dequantI32AffineScalarKernel(src[off:off+inner], dst[off:off+inner], s, b, cfg.hasBias)
			} else {
				dequantI32AffineScalarFallback(src[off:off+inner], dst[off:off+inner], s, b, cfg.hasBias)
			}
		}
	}
	if useParallel && totalPlanes > 1 {
		minPlanes := max(1, 32768/max(1, inner))
		backend.Scheduler.ParallelizeChunks(totalPlanes, minPlanes, runPlanes)
	} else {
		runPlanes(0, totalPlanes)
	}
	return output, nil
}

func dequantI32AffineScalarFallback(src []int32, dst []float32, scale, bias float32, hasBias bool) {
	if hasBias {
		for i, v := range src {
			dst[i] = float32(float32(v)*scale) + bias
		}
		return
	}
	for i, v := range src {
		dst[i] = float32(v) * scale
	}
}

func dequantI32AffineInner1Fallback(src []int32, dst []float32, scale, bias []float32, outer, C int, scaleScalar, biasScalar, hasBias bool) {
	for o := range outer {
		base := o * C
		for c := range C {
			s := scale[0]
			if !scaleScalar {
				s = scale[c]
			}
			v := float32(float32(src[base+c]) * s)
			if hasBias {
				if biasScalar {
					v += bias[0]
				} else {
					v += bias[c]
				}
			}
			dst[base+c] = v
		}
	}
}
