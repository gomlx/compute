// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func init() {
	gobackend.RegisterLayoutOptimizationPass(optimizeNCHWc)
}

type reduceAxesProvider interface {
	ReduceAxes() []int
}

type reduceWindowConfigProvider interface {
	ReduceWindowConfig() (compute.ReduceOpType, []int, []int, []int, []int, [][2]int)
}

func isStatic4DFloatOrHalf(s shapes.Shape) bool {
	return isFloatOrHalfDType(s.DType) && s.Rank() == 4 && !s.IsDynamic() &&
		s.Dimensions[0] > 0 && s.Dimensions[1] > 0 && s.Dimensions[2] > 0 && s.Dimensions[3] > 0
}

// isNCHWcActivationShape matches 4D Float32/Float16/BFloat16 NCHW activations with static C, H, W (> 0)
// and either a static (> 0) or dynamic batch dimension B.
func isNCHWcActivationShape(s shapes.Shape) bool {
	return isFloatOrHalfDType(s.DType) && s.Rank() == 4 &&
		(s.Dimensions[0] > 0 || s.Dimensions[0] == shapes.DynamicDim) &&
		s.Dimensions[1] > 0 && s.Dimensions[2] > 0 && s.Dimensions[3] > 0
}

// nchwcPhysicalShape returns the physical 5D Float32 NCHWc buffer shape
// [B, ceil(C/cBlk), H, W, cBlk] corresponding to a logical 4D NCHW shape [B, C, H, W],
// preserving any dynamic batch axis name on axis 0.
func nchwcPhysicalShape(logical shapes.Shape, cBlk int) shapes.Shape {
	dims := []int{
		logical.Dimensions[0],
		nchwcBlocks(logical.Dimensions[1], cBlk),
		logical.Dimensions[2],
		logical.Dimensions[3],
		cBlk,
	}
	if batchName := logical.AxisName(0); batchName != "" {
		return shapes.MakeDynamic(dtypes.Float32, dims, []string{batchName, "", "", "", ""})
	}
	return shapes.Make(dtypes.Float32, dims...)
}

func isChannelOrScalarBiasFor(s, ref4D shapes.Shape) bool {
	if s.DType != ref4D.DType || !isFloatOrHalfDType(s.DType) {
		return false
	}
	if s.IsScalar() {
		return true
	}
	if s.Rank() != 4 {
		return false
	}
	if s.Dimensions[0] == 1 {
		return (s.Dimensions[1] == 1 || s.Dimensions[1] == ref4D.Dimensions[1]) &&
			s.Dimensions[2] == 1 && s.Dimensions[3] == 1
	}
	batchMatch := s.Dimensions[0] == ref4D.Dimensions[0] &&
		(s.Dimensions[0] > 0 || s.AxisName(0) == ref4D.AxisName(0))
	return batchMatch && s.Dimensions[1] == ref4D.Dimensions[1] &&
		s.Dimensions[2] == 1 && s.Dimensions[3] == 1
}

// classifyConvForNCHWc checks if a ConvGeneral node is eligible for NCHWc execution
// under channel block size cBlk and returns its kind plus optional concat branch channel counts.
func classifyConvForNCHWc(node *gobackend.Node, cBlk int) (kind nchwcConvKind, branchInCs []int, ok bool) {
	if node.OpType != compute.OpTypeConvGeneral || len(node.Inputs) < 2 {
		return 0, nil, false
	}
	c, isConv := node.Data.(*convNode)
	if !isConv || c.batchGroupCount != 1 || c.hasInputDilations || c.hasKernelDilations {
		return 0, nil, false
	}
	if !isNCHWcActivationShape(node.Shape) {
		return 0, nil, false
	}
	axes := c.axes
	if len(axes.InputSpatial) != 2 || len(axes.OutputSpatial) != 2 || len(axes.KernelSpatial) != 2 {
		return 0, nil, false
	}
	if axes.InputBatch != 0 || axes.InputChannels != 1 || axes.InputSpatial[0] != 2 || axes.InputSpatial[1] != 3 ||
		axes.KernelOutputChannels != 0 || axes.KernelInputChannels != 1 || axes.KernelSpatial[0] != 2 || axes.KernelSpatial[1] != 3 ||
		axes.OutputBatch != 0 || axes.OutputChannels != 1 || axes.OutputSpatial[0] != 2 || axes.OutputSpatial[1] != 3 {
		return 0, nil, false
	}
	in0 := node.Inputs[0]
	ker := node.Inputs[1]
	if !isNCHWcActivationShape(in0.Shape) || !isStatic4DFloatOrHalf(ker.Shape) ||
		in0.Shape.DType != node.Shape.DType || ker.Shape.DType != node.Shape.DType {
		return 0, nil, false
	}
	if len(c.paddings) == 2 && (c.paddings[0][0] < 0 || c.paddings[0][1] < 0 || c.paddings[1][0] < 0 || c.paddings[1][1] < 0) {
		return 0, nil, false
	}

	kH, kW := ker.Shape.Dimensions[2], ker.Shape.Dimensions[3]
	strideH, strideW := 1, 1
	if len(c.strides) == 2 {
		strideH, strideW = c.strides[0], c.strides[1]
	}
	if strideH < 1 || strideW < 1 {
		return 0, nil, false
	}

	// Fused Concat -> 1x1 conv: all branches must be 4D Float32 NCHW activations.
	// Unaligned branch channel counts (C % cBlk != 0) are handled cleanly by packing each
	// branch's slice of the kernel on a fresh icBlock boundary with zero-padded tail lanes.
	if c.hasConcatInputs() {
		if c.channelGroupCount != 1 || kH != 1 || kW != 1 || strideH != 1 || strideW != 1 {
			return 0, nil, false
		}
		if len(c.paddings) == 2 && (c.paddings[0][0] != 0 || c.paddings[0][1] != 0 || c.paddings[1][0] != 0 || c.paddings[1][1] != 0) {
			return 0, nil, false
		}
		numBranches := 1 + c.concatExtraCount
		branchInCs = make([]int, numBranches)
		totalC := 0
		for br := range numBranches {
			var brNode *gobackend.Node
			if br == 0 {
				brNode = node.Inputs[0]
			} else {
				brNode = node.Inputs[c.concatExtraStartIdx+br-1]
			}
			if !isNCHWcActivationShape(brNode.Shape) || brNode.Shape.DType != node.Shape.DType {
				return 0, nil, false
			}
			branchInCs[br] = brNode.Shape.Dimensions[1]
			totalC += brNode.Shape.Dimensions[1]
		}
		if totalC != ker.Shape.Dimensions[1] {
			return 0, nil, false
		}
		return nchwcKindConcat1x1, branchInCs, true
	}

	inC := in0.Shape.Dimensions[1]
	outC := node.Shape.Dimensions[1]

	// Depthwise 2D conv (groups == inC == outC).
	if c.channelGroupCount == inC && inC == outC && ker.Shape.Dimensions[1] == 1 {
		return nchwcKindDepthwise, nil, true
	}
	if c.channelGroupCount != 1 {
		return 0, nil, false
	}

	// Pointwise 1x1 (unit stride, zero pad).
	padTop, padLeft, padBottom, padRight := 0, 0, 0, 0
	if len(c.paddings) == 2 {
		padTop, padBottom = c.paddings[0][0], c.paddings[0][1]
		padLeft, padRight = c.paddings[1][0], c.paddings[1][1]
	}
	if kH == 1 && kW == 1 && strideH == 1 && strideW == 1 && padTop == 0 && padBottom == 0 && padLeft == 0 && padRight == 0 {
		return nchwcKindPointwise1x1, nil, true
	}

	// Stem conv (IC < cBlk, e.g. RGB input): read NCHW directly, write NCHWc directly.
	if inC < cBlk {
		return nchwcKindStem, nil, true
	}

	return nchwcKindStandard, nil, true
}

func isSpatialReduceSum(node *gobackend.Node) bool {
	if node.OpType != compute.OpTypeReduceSum || len(node.Inputs) != 1 {
		return false
	}
	if !isNCHWcActivationShape(node.Inputs[0].Shape) || node.Shape.DType != node.Inputs[0].Shape.DType || node.Shape.Rank() != 2 ||
		node.Shape.Dimensions[1] <= 0 {
		return false
	}
	rp, ok := node.Data.(reduceAxesProvider)
	if !ok {
		return false
	}
	axes := rp.ReduceAxes()
	return len(axes) == 2 && axes[0] == 2 && axes[1] == 3
}

func isSpatialReduceWindow(node *gobackend.Node) (compute.ReduceOpType, int, int, int, int, int, int, bool) {
	if node.OpType != compute.OpTypeReduceWindow || len(node.Inputs) != 1 {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	if !isNCHWcActivationShape(node.Inputs[0].Shape) || !isNCHWcActivationShape(node.Shape) ||
		node.Inputs[0].Shape.DType != node.Shape.DType {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	if node.Inputs[0].Shape.Dimensions[0] != node.Shape.Dimensions[0] ||
		node.Inputs[0].Shape.Dimensions[1] != node.Shape.Dimensions[1] {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	rw, ok := node.Data.(reduceWindowConfigProvider)
	if !ok {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	redType, winDims, strides, inDil, winDil, pads := rw.ReduceWindowConfig()
	if redType != compute.ReduceOpMax && redType != compute.ReduceOpMin && redType != compute.ReduceOpSum {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	if len(winDims) != 4 || winDims[0] != 1 || winDims[1] != 1 {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	for _, d := range inDil {
		if d > 1 {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
	}
	for _, d := range winDil {
		if d > 1 {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
	}
	strideH, strideW := winDims[2], winDims[3]
	if len(strides) == 4 {
		if strides[0] != 1 || strides[1] != 1 {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
		strideH, strideW = strides[2], strides[3]
	}
	padTop, padLeft := 0, 0
	if len(pads) == 4 {
		if pads[0][0] != 0 || pads[0][1] != 0 || pads[1][0] != 0 || pads[1][1] != 0 {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
		if pads[2][0] < 0 || pads[2][1] < 0 || pads[3][0] < 0 || pads[3][1] < 0 {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
		padTop, padLeft = pads[2][0], pads[3][0]
	}
	return redType, winDims[2], winDims[3], strideH, strideW, padTop, padLeft, true
}

// optimizeNCHWc rewrites eligible Float32 2D NCHW convolution subgraphs to execute in
// blocked NCHWc layout ([B, ceil(C/cBlk), H, W, cBlk]), where cBlk is determined by the
// highest-priority registered architecture kernel set (16 on AVX-512, 8 on AVX2).
func optimizeNCHWc(fe *gobackend.FunctionExecutable) bool {
	ks := activeNCHWcKernels()
	if ks == nil {
		return false
	}
	cBlk := ks.BlockSize
	f := fe.Function
	nNodes := fe.NumNodesToProcess
	if nNodes == 0 {
		return false
	}

	// Phase 1: Identify eligible ConvGeneral nodes.
	type convInfo struct {
		kind       nchwcConvKind
		branchInCs []int
	}
	eligibleConvs := make(map[int]convInfo)
	hasSpatialStandardConv := false
	for idx := range nNodes {
		if fe.NumUses[idx] == 0 {
			continue
		}
		node := f.Nodes[idx]
		if kind, branches, ok := classifyConvForNCHWc(node, cBlk); ok {
			eligibleConvs[idx] = convInfo{kind: kind, branchInCs: branches}
			if kind == nchwcKindStandard || kind == nchwcKindStem {
				hasSpatialStandardConv = true
			}
		}
	}
	if len(eligibleConvs) == 0 || (len(eligibleConvs) == 1 && !hasSpatialStandardConv) {
		return false
	}

	// Phase 2: Mark nodes that produce NCHWc buffers.
	isBlocked := make([]bool, nNodes)
	for idx := range eligibleConvs {
		isBlocked[idx] = true
	}

	// Propagate NCHWc forward through layout-preserving ops when their inputs are already blocked.
	for idx := range nNodes {
		if fe.NumUses[idx] == 0 || isBlocked[idx] {
			continue
		}
		node := f.Nodes[idx]
		if !isNCHWcActivationShape(node.Shape) {
			continue
		}
		switch node.OpType {
		case compute.OpTypeFusedActivation:
			if len(node.Inputs) == 1 && isBlocked[node.Inputs[0].Index] {
				if src, ok := node.Data.(gobackend.FusedActivationSource); ok {
					cfg := src.ActivationConfig()
					if cfg.Type != compute.ActivationNone && cfg.Type != compute.ActivationSwiGLU {
						isBlocked[idx] = true
					}
				}
			}
		case compute.OpTypeClamp:
			if len(node.Inputs) == 3 && isBlocked[node.Inputs[1].Index] &&
				node.Inputs[0].Shape.DType == node.Shape.DType && node.Inputs[0].Shape.IsScalar() &&
				node.Inputs[2].Shape.DType == node.Shape.DType && node.Inputs[2].Shape.IsScalar() {
				isBlocked[idx] = true
			}
		case compute.OpTypeIdentity:
			if len(node.Inputs) == 1 && isBlocked[node.Inputs[0].Index] {
				isBlocked[idx] = true
			}
		case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
			if len(node.Inputs) == 2 {
				in0, in1 := node.Inputs[0], node.Inputs[1]
				if isBlocked[in0.Index] && isBlocked[in1.Index] && in0.Shape.Equal(in1.Shape) {
					isBlocked[idx] = true
				} else if isBlocked[in0.Index] && in0.Shape.Equal(node.Shape) && isChannelOrScalarBiasFor(in1.Shape, node.Shape) {
					isBlocked[idx] = true
				} else if isBlocked[in1.Index] && in1.Shape.Equal(node.Shape) && isChannelOrScalarBiasFor(in0.Shape, node.Shape) {
					isBlocked[idx] = true
				}
			}
		case compute.OpTypeConcatenate:
			if axis, ok := node.Data.(int); ok && axis == 1 && len(node.Inputs) >= 2 {
				allValid := true
				allBlocked := true
				anyBlocked := false
				for _, in := range node.Inputs {
					if !isNCHWcActivationShape(in.Shape) || in.Shape.DType != node.Shape.DType {
						allValid = false
						break
					}
					if isBlocked[in.Index] {
						anyBlocked = true
					} else {
						allBlocked = false
					}
				}
				if allValid && allBlocked {
					isBlocked[idx] = true
				} else if allValid && anyBlocked {
					// If at least one input is already blocked and a downstream eligible conv
					// consumes this Concat, keep Concat in NCHWc to avoid reordering all
					// blocked inputs out and the combined output back in.
					for cIdx := idx + 1; cIdx < nNodes; cIdx++ {
						if _, isConv := eligibleConvs[cIdx]; !isConv {
							continue
						}
						if slices.Contains(f.Nodes[cIdx].Inputs, node) {
							isBlocked[idx] = true
							break
						}
					}
				}
			}
		case compute.OpTypeReduceWindow:
			if len(node.Inputs) == 1 && isBlocked[node.Inputs[0].Index] {
				if _, _, _, _, _, _, _, ok := isSpatialReduceWindow(node); ok {
					isBlocked[idx] = true
				}
			}
		}
	}

	// Detect spatial ReduceSum(axes=[2,3]) consuming an NCHWc node (outputs standard [B, C]).
	reduceSumBlocked := make([]bool, nNodes)
	for idx := range nNodes {
		if fe.NumUses[idx] == 0 {
			continue
		}
		node := f.Nodes[idx]
		if isSpatialReduceSum(node) && isBlocked[node.Inputs[0].Index] {
			reduceSumBlocked[idx] = true
		}
	}

	// Phase 3: Lazily create deduplicated boundary Reorder nodes.
	var newNodes []*gobackend.Node
	toBlockedMap := make(map[*gobackend.Node]*gobackend.Node)
	fromBlockedMap := make(map[*gobackend.Node]*gobackend.Node)

	getToBlocked := func(src *gobackend.Node) *gobackend.Node {
		if src.Index < nNodes && isBlocked[src.Index] {
			return src
		}
		if existing, ok := toBlockedMap[src]; ok {
			return existing
		}
		reorderNode := &gobackend.Node{
			Index:          len(f.Nodes) + len(newNodes),
			Inputs:         []*gobackend.Node{src},
			OpType:         compute.OpTypeTranspose,
			Shape:          nchwcPhysicalShape(src.Shape, cBlk),
			Builder:        f.RawBuilder,
			Function:       f,
			Data:           &nchwcReorderData{ks: ks, cBlk: cBlk, logicalShape: src.Shape.Clone()},
			CustomExecutor: execReorderToNCHWc,
		}
		newNodes = append(newNodes, reorderNode)
		toBlockedMap[src] = reorderNode
		return reorderNode
	}

	getFromBlocked := func(src *gobackend.Node) *gobackend.Node {
		if src.Index >= nNodes || !isBlocked[src.Index] {
			return src
		}
		if existing, ok := fromBlockedMap[src]; ok {
			return existing
		}
		reorderNode := &gobackend.Node{
			Index:          len(f.Nodes) + len(newNodes),
			Inputs:         []*gobackend.Node{src},
			OpType:         compute.OpTypeTranspose,
			Shape:          src.Shape,
			Builder:        f.RawBuilder,
			Function:       f,
			Data:           &nchwcReorderData{ks: ks, cBlk: cBlk, logicalShape: src.Shape.Clone()},
			CustomExecutor: execReorderFromNCHWc,
		}
		newNodes = append(newNodes, reorderNode)
		fromBlockedMap[src] = reorderNode
		return reorderNode
	}

	// Phase 4: Rewrite NCHWc nodes and rewire all boundaries.
	origNodes := slices.Clone(f.Nodes[:nNodes])

	for idx, node := range origNodes {
		if fe.NumUses[idx] == 0 {
			continue
		}

		// Case A: ConvGeneral in NCHWc.
		if info, ok := eligibleConvs[idx]; ok {
			c := node.Data.(*convNode)
			inShape := node.Inputs[0].Shape
			kerShape := node.Inputs[1].Shape
			outShape := node.Shape

			inC := inShape.Dimensions[1]
			if info.kind == nchwcKindConcat1x1 {
				inC = kerShape.Dimensions[1]
			}
			strideH, strideW := 1, 1
			if len(c.strides) == 2 {
				strideH, strideW = c.strides[0], c.strides[1]
			}
			padTop, padLeft := 0, 0
			if len(c.paddings) == 2 {
				padTop, padLeft = c.paddings[0][0], c.paddings[1][0]
			}

			kind := info.kind
			if kind == nchwcKindStem && node.Inputs[0].Index < nNodes && isBlocked[node.Inputs[0].Index] {
				kind = nchwcKindStandard
			}

			data := &nchwcConvData{
				orig:       c,
				ks:         ks,
				cBlk:       cBlk,
				kind:       kind,
				logicalOut: outShape.Clone(),
				inC:        inC,
				inH:        inShape.Dimensions[2],
				inW:        inShape.Dimensions[3],
				outC:       outShape.Dimensions[1],
				outH:       outShape.Dimensions[2],
				outW:       outShape.Dimensions[3],
				kH:         kerShape.Dimensions[2],
				kW:         kerShape.Dimensions[3],
				strideH:    strideH,
				strideW:    strideW,
				padTop:     padTop,
				padLeft:    padLeft,
				postOp:     c.postOp,
				branchInCs: info.branchInCs,
			}

			// Pre-pack constant kernel once at compile time (converting Half -> Float32 once),
			// or enable per-node runtime packing cache for parameter/captured weight buffers.
			if node.Inputs[1].OpType == compute.OpTypeConstant {
				if cd, ok := node.Inputs[1].Data.(*gobackend.ConstantData); ok && cd.Buffer() != nil {
					wFlat := bufferToFloat32Copy(cd.Buffer())
					ocBlocks := nchwcBlocks(data.outC, cBlk)
					switch kind {
					case nchwcKindDepthwise:
						data.cachedW = allocAlignedFloat32(ocBlocks * data.kH * data.kW * cBlk)
						packKernelDepthwiseNCHWc(wFlat, data.cachedW, data.outC, data.kH, data.kW, cBlk)
					case nchwcKindStem:
						data.cachedW = allocAlignedFloat32(ocBlocks * data.inC * data.kH * data.kW * cBlk)
						packKernelStemNCHWc(wFlat, data.cachedW, data.outC, data.inC, data.kH, data.kW, cBlk)
					case nchwcKindConcat1x1:
						totalICBlocks := 0
						for _, brC := range data.branchInCs {
							totalICBlocks += nchwcBlocks(brC, cBlk)
						}
						data.cachedW = allocAlignedFloat32(ocBlocks * totalICBlocks * cBlk * cBlk)
						packKernelConcat1x1NCHWc(nil, ks.ReorderTo, wFlat, data.cachedW, data.outC, data.branchInCs, cBlk)
					default:
						icBlocks := nchwcBlocks(data.inC, cBlk)
						data.cachedW = allocAlignedFloat32(ocBlocks * icBlocks * data.kH * data.kW * cBlk * cBlk)
						packKernelStandardNCHWc(nil, ks.ReorderTo, wFlat, data.cachedW, data.outC, data.inC, data.kH, data.kW, cBlk)
					}
				}
			} else if node.Inputs[1].OpType == compute.OpTypeParameter || node.Inputs[1].OpType == compute.OpTypeCapturedValue {
				data.cacheParamW = true
			}

			// Pre-pad constant bias once at compile time (converting Half -> Float32 once),
			// unwrapping trivial Reshape/Identity views around a constant buffer.
			if c.postOp.biasInputIdx >= 0 {
				bNode := node.Inputs[c.postOp.biasInputIdx]
				for bNode != nil && (bNode.OpType == compute.OpTypeReshape || bNode.OpType == compute.OpTypeIdentity) && len(bNode.Inputs) == 1 {
					bNode = bNode.Inputs[0]
				}
				if bNode != nil && bNode.OpType == compute.OpTypeConstant {
					if cd, ok := bNode.Data.(*gobackend.ConstantData); ok && cd.Buffer() != nil {
						data.cachedBias = make([]float32, nchwcBlocks(data.outC, cBlk)*cBlk)
						buildPaddedBiasNCHWc(bufferToFloat32Copy(cd.Buffer()), data.outC, data.cachedBias)
					}
				}
			}

			if kind != nchwcKindStem {
				node.Inputs[0] = getToBlocked(node.Inputs[0])
			}
			node.Inputs[1] = getFromBlocked(node.Inputs[1])
			if kind == nchwcKindConcat1x1 {
				for br := range c.concatExtraCount {
					inIdx := c.concatExtraStartIdx + br
					node.Inputs[inIdx] = getToBlocked(node.Inputs[inIdx])
				}
			}
			if c.postOp.biasInputIdx >= 0 {
				node.Inputs[c.postOp.biasInputIdx] = getFromBlocked(node.Inputs[c.postOp.biasInputIdx])
			}
			if c.postOp.residualInputIdx >= 0 {
				node.Inputs[c.postOp.residualInputIdx] = getToBlocked(node.Inputs[c.postOp.residualInputIdx])
			}
			if c.postOp.clampMinInputIdx >= 0 {
				node.Inputs[c.postOp.clampMinInputIdx] = getFromBlocked(node.Inputs[c.postOp.clampMinInputIdx])
			}
			if c.postOp.clampMaxInputIdx >= 0 {
				node.Inputs[c.postOp.clampMaxInputIdx] = getFromBlocked(node.Inputs[c.postOp.clampMaxInputIdx])
			}

			node.Data = data
			node.CustomExecutor = execConvNCHWc
			continue
		}

		// Case B: Layout-preserving non-conv ops running natively in NCHWc.
		if isBlocked[idx] {
			switch node.OpType {
			case compute.OpTypeFusedActivation:
				cfg := node.Data.(gobackend.FusedActivationSource).ActivationConfig()
				node.Data = &nchwcUnaryData{
					cBlk:         cBlk,
					isClamp:      false,
					actCfg:       cfg,
					logicalShape: node.Shape.Clone(),
				}
				node.CustomExecutor = execUnaryNCHWc
			case compute.OpTypeClamp:
				node.Data = &nchwcUnaryData{
					cBlk:         cBlk,
					isClamp:      true,
					logicalShape: node.Shape.Clone(),
				}
				node.CustomExecutor = execUnaryNCHWc
			case compute.OpTypeIdentity:
				// execIdentity operates transparently on operand.RawShape (NCHWc).
			case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
				in0, in1 := node.Inputs[0], node.Inputs[1]
				var mode nchwcBinaryMode
				var scalarInput bool
				if isBlocked[in0.Index] && isBlocked[in1.Index] && in0.Shape.Equal(in1.Shape) {
					mode = nchwcBinarySameShape
				} else if isBlocked[in0.Index] && in0.Shape.Equal(node.Shape) {
					mode = nchwcBinaryLHSBlockedRHSChan
					scalarInput = in1.Shape.DynamicSize() == 1
				} else {
					mode = nchwcBinaryLHSChanRHSBlocked
					scalarInput = in0.Shape.DynamicSize() == 1
				}
				node.Data = &nchwcBinaryData{
					cBlk:         cBlk,
					op:           node.OpType,
					mode:         mode,
					scalarInput:  scalarInput,
					logicalShape: node.Shape.Clone(),
				}
				node.CustomExecutor = execBinaryNCHWc
			case compute.OpTypeConcatenate:
				branchCs := make([]int, len(node.Inputs))
				for i, in := range node.Inputs {
					branchCs[i] = in.Shape.Dimensions[1]
					node.Inputs[i] = getToBlocked(in)
				}
				node.Data = &nchwcConcatData{
					cBlk:         cBlk,
					logicalShape: node.Shape.Clone(),
					branchCs:     branchCs,
					plans:        buildConcatBlockPlans(branchCs, cBlk),
				}
				node.CustomExecutor = execConcatNCHWc
			case compute.OpTypeReduceWindow:
				redType, winH, winW, strideH, strideW, padTop, padLeft, _ := isSpatialReduceWindow(node)
				node.Data = &nchwcReduceWindowData{
					ks:            ks,
					cBlk:          cBlk,
					reductionType: redType,
					logicalIn:     node.Inputs[0].Shape.Clone(),
					logicalOut:    node.Shape.Clone(),
					winH:          winH,
					winW:          winW,
					strideH:       strideH,
					strideW:       strideW,
					padTop:        padTop,
					padLeft:       padLeft,
				}
				node.CustomExecutor = execReduceWindowNCHWc
			}
			continue
		}

		// Case C: Spatial ReduceSum(axes=[2,3]) consuming NCHWc directly -> standard [B, C].
		if reduceSumBlocked[idx] {
			node.Data = &nchwcReduceSumData{
				ks:        ks,
				cBlk:      cBlk,
				logicalIn: node.Inputs[0].Shape.Clone(),
				outShape:  node.Shape.Clone(),
			}
			node.CustomExecutor = execReduceSumSpatialNCHWc
			continue
		}

		// Case D: Non-NCHWc consumer — reorder any NCHWc inputs back to standard NCHW.
		for i, in := range node.Inputs {
			if in != nil && in.Index < nNodes && isBlocked[in.Index] {
				node.Inputs[i] = getFromBlocked(in)
			}
		}
		for cIdx, capList := range node.CapturedInputs {
			for i, capNode := range capList {
				if capNode != nil && capNode.Index < nNodes && isBlocked[capNode.Index] {
					node.CapturedInputs[cIdx][i] = getFromBlocked(capNode)
				}
			}
		}
	}

	// Phase 5: Reorder any graph Outputs that are in NCHWc back to standard NCHW.
	for i, out := range f.Outputs {
		if out != nil && out.Index < nNodes && isBlocked[out.Index] {
			f.Outputs[i] = getFromBlocked(out)
		}
	}

	// Phase 6: Update node.Shape on blocked nodes to their physical 5D Float32 NCHWc shape
	// [B, ceil(C/cBlk), H, W, cBlk] so per-node dynamic shape specialization
	// (specializeNode / AxisBindings.Extract) matches the actual 5D buffer RawShape.
	for idx, node := range origNodes {
		if isBlocked[idx] {
			node.Shape = nchwcPhysicalShape(node.Shape, cBlk)
		}
	}

	if len(newNodes) > 0 {
		f.Nodes = append(f.Nodes, newNodes...)
	}
	return true
}
