// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/shapes"
)

func init() {
	gobackend.RegisterTransformation(110, &WhileLoopInvariantMotion{})
}

// WhileLoopInvariantMotion optimizes While loops in two stages:
//
//  1. Pass-through state elimination: any loop-carried state variable i where
//     body.Outputs[i] == body.Parameters[i] is unchanged across iterations. Its
//     uses inside cond/body are rewired to CapturedValues of the initial value
//     in the parent function, its uses after While are rewired directly to the
//     initial value, and the redundant slot is removed from the While state
//     tuple (keeping at least 1 state slot).
//  2. Loop-invariant code motion (LICM): pure, non-trapping ops inside the loop
//     body whose inputs are all loop-invariant (constants, captured values, or
//     other loop-invariant ops) are hoisted into the parent function before the
//     While node so they execute once instead of on every iteration, and their
//     results are captured by the loop body.
//
// Running at priority 110 ensures hoisted ops can participate in parent-function
// fusions and constant folding, and that WhileCondOptimization (priority 70)
// sees the compacted state/capture indices.
type WhileLoopInvariantMotion struct{}

// Name implements gobackend.GraphTransformation.
func (p *WhileLoopInvariantMotion) Name() string {
	return "WhileLoopInvariantMotion"
}

// Apply implements gobackend.GraphTransformation.
func (p *WhileLoopInvariantMotion) Apply(b *gobackend.Builder) (bool, error) {
	// Count references to each closure so we never mutate a closure shared by
	// multiple While ops.
	closureRefs := make(map[*gobackend.Function]int)
	for _, f := range b.Functions {
		if f == nil {
			continue
		}
		for _, node := range f.Nodes {
			if node == nil || node.OpType != compute.OpTypeWhile || node.IsNodeSelectOutput {
				continue
			}
			if data, ok := node.Data.(*ops.WhileNode); ok && data != nil {
				if data.Cond != nil {
					closureRefs[data.Cond]++
				}
				if data.Body != nil {
					closureRefs[data.Body]++
				}
			}
		}
	}

	modified := false
	// Process functions in reverse order (innermost closures first) so hoisted ops
	// from nested While loops can propagate outward across multiple loop levels.
	for fi := len(b.Functions) - 1; fi >= 0; fi-- {
		parentFn := b.Functions[fi]
		if parentFn == nil {
			continue
		}
		// Snapshot original nodes since hoisting appends new nodes to parentFn.Nodes.
		origNodes := slices.Clone(parentFn.Nodes)
		for _, node := range origNodes {
			if node == nil || node.OpType != compute.OpTypeWhile || node.IsNodeSelectOutput {
				continue
			}
			data, ok := node.Data.(*ops.WhileNode)
			if !ok || data == nil || data.Cond == nil || data.Body == nil {
				continue
			}
			if closureRefs[data.Cond] != 1 || closureRefs[data.Body] != 1 {
				continue
			}
			if data.Cond.RawParent != parentFn || data.Body.RawParent != parentFn {
				continue
			}
			if len(node.CapturedInputs) < 2 {
				continue
			}

			changed := false
			if eliminateWhilePassThroughState(b, parentFn, node, data) {
				// Re-sort bodyFn before LICM so newly created CapturedValue nodes
				// (appended at the end of bodyFn.Nodes) precede their consumers.
				if err := data.Body.DAGSort(); err != nil {
					return true, err
				}
				changed = true
			}
			if hoistWhileBodyInvariants(b, parentFn, node, data) {
				changed = true
			}
			if changed {
				// Compact now-unused captures in cond and body and resync CapturedInputs.
				data.Cond.CompactUnusedCaptures()
				data.Body.CompactUnusedCaptures()
				node.CapturedInputs[0] = slices.Clone(data.Cond.CapturedParentNodes)
				node.CapturedInputs[1] = slices.Clone(data.Body.CapturedParentNodes)

				// Keep functions topologically sorted immediately so any enclosing
				// While processed next sees a valid DAG.
				if err := data.Cond.DAGSort(); err != nil {
					return true, err
				}
				if err := data.Body.DAGSort(); err != nil {
					return true, err
				}
				if err := parentFn.DAGSort(); err != nil {
					return true, err
				}
				modified = true
			}
		}
	}
	return modified, nil
}

// eliminateWhilePassThroughState removes loop-carried state slots whose body output
// is identical to the corresponding body parameter (body.Outputs[i] == body.Parameters[i]).
func eliminateWhilePassThroughState(
	b *gobackend.Builder,
	parentFn *gobackend.Function,
	whileNode *gobackend.Node,
	data *ops.WhileNode,
) bool {
	stateCount := data.StateCount
	condFn := data.Cond
	bodyFn := data.Body
	if stateCount <= 1 ||
		len(whileNode.Inputs) != stateCount ||
		len(whileNode.MultiOutputsNodes) != stateCount ||
		len(whileNode.MultiOutputsShapes) != stateCount ||
		len(condFn.Parameters) != stateCount ||
		len(bodyFn.Parameters) != stateCount ||
		len(bodyFn.Outputs) != stateCount {
		return false
	}

	isPassThrough := make([]bool, stateCount)
	passThroughCount := 0
	for i := range stateCount {
		if bodyFn.Outputs[i] == bodyFn.Parameters[i] &&
			bodyFn.Parameters[i].Shape.Equal(whileNode.Inputs[i].Shape) {
			isPassThrough[i] = true
			passThroughCount++
		}
	}
	if passThroughCount == 0 {
		return false
	}
	// Preserve at least one state slot so While always has >= 1 state value.
	if passThroughCount == stateCount {
		isPassThrough[0] = false
		passThroughCount--
		if passThroughCount == 0 {
			return false
		}
	}

	parentRepl := make(map[*gobackend.Node]*gobackend.Node, passThroughCount)
	condRepl := make(map[*gobackend.Node]*gobackend.Node, passThroughCount)
	bodyRepl := make(map[*gobackend.Node]*gobackend.Node, passThroughCount)

	removedSelectNodes := make(map[*gobackend.Node]bool, passThroughCount)
	removedCondParams := make(map[*gobackend.Node]bool, passThroughCount)
	removedBodyParams := make(map[*gobackend.Node]bool, passThroughCount)

	for i := range stateCount {
		if !isPassThrough[i] {
			continue
		}
		initNode := whileNode.Inputs[i]
		selNode := whileNode.MultiOutputsNodes[i]
		parentRepl[selNode] = initNode
		removedSelectNodes[selNode] = true

		condParam := condFn.Parameters[i]
		removedCondParams[condParam] = true
		if isNodeReferencedInFunction(condFn, b, condParam) {
			condRepl[condParam] = condFn.GetOrCreateCaptureNode(initNode)
		}

		bodyParam := bodyFn.Parameters[i]
		removedBodyParams[bodyParam] = true
		// Check whether bodyParam is used anywhere other than its own pass-through output slot.
		if isNodeReferencedInBodyExcludingPassThrough(bodyFn, b, bodyParam, i) {
			bodyRepl[bodyParam] = bodyFn.GetOrCreateCaptureNode(initNode)
		}
	}

	// Rewire references before compacting slots.
	replaceNodesInFunction(parentFn, b, parentRepl)
	if len(condRepl) > 0 {
		replaceNodesInFunction(condFn, b, condRepl)
	}
	if len(bodyRepl) > 0 {
		replaceNodesInFunction(bodyFn, b, bodyRepl)
	}

	// Compact While state inputs/outputs and closure parameters/outputs.
	newCount := stateCount - passThroughCount
	newInputs := make([]*gobackend.Node, 0, newCount)
	newShapes := make([]shapes.Shape, 0, newCount)
	newSelects := make([]*gobackend.Node, 0, newCount)
	newCondParams := make([]*gobackend.Node, 0, newCount)
	newBodyParams := make([]*gobackend.Node, 0, newCount)
	newBodyOutputs := make([]*gobackend.Node, 0, newCount)

	for i := range stateCount {
		if isPassThrough[i] {
			continue
		}
		newIdx := len(newInputs)
		newInputs = append(newInputs, whileNode.Inputs[i])
		newShapes = append(newShapes, whileNode.MultiOutputsShapes[i])

		sel := whileNode.MultiOutputsNodes[i]
		sel.SelectOutputIdx = newIdx
		newSelects = append(newSelects, sel)

		cp := condFn.Parameters[i]
		if pd, ok := cp.Data.(*gobackend.NodeParameter); ok && pd != nil {
			pd.InputIdx = newIdx
		}
		newCondParams = append(newCondParams, cp)

		bp := bodyFn.Parameters[i]
		if pd, ok := bp.Data.(*gobackend.NodeParameter); ok && pd != nil {
			pd.InputIdx = newIdx
		}
		newBodyParams = append(newBodyParams, bp)
		newBodyOutputs = append(newBodyOutputs, bodyFn.Outputs[i])
	}

	whileNode.Inputs = newInputs
	whileNode.MultiOutputsShapes = newShapes
	whileNode.MultiOutputsNodes = newSelects
	data.StateCount = newCount
	condFn.Parameters = newCondParams
	bodyFn.Parameters = newBodyParams
	bodyFn.Outputs = newBodyOutputs

	// Remove the eliminated select/parameter nodes from their functions' Nodes slices
	// so no stale out-of-range SelectOutputIdx / InputIdx remains.
	removeDeadNodes(parentFn, removedSelectNodes)
	removeDeadNodes(condFn, removedCondParams)
	removeDeadNodes(bodyFn, removedBodyParams)

	whileNode.CapturedInputs[0] = slices.Clone(condFn.CapturedParentNodes)
	whileNode.CapturedInputs[1] = slices.Clone(bodyFn.CapturedParentNodes)
	return true
}

// hoistWhileBodyInvariants hoists pure, non-trapping loop-invariant subgraphs
// out of data.Body into parentFn (before whileNode) and captures their results.
func hoistWhileBodyInvariants(
	b *gobackend.Builder,
	parentFn *gobackend.Function,
	whileNode *gobackend.Node,
	data *ops.WhileNode,
) bool {
	bodyFn := data.Body
	if len(bodyFn.Nodes) == 0 {
		return false
	}

	// 1. Compute reachability from bodyFn.Outputs so we ignore dead nodes.
	reachable := markReachableNodes(bodyFn)

	// 2. Identify all loop-invariant nodes in topological order.
	invariant := make([]bool, len(bodyFn.Nodes))
	for i, n := range bodyFn.Nodes {
		if n == nil || !reachable[i] {
			continue
		}
		switch n.OpType {
		case compute.OpTypeConstant:
			invariant[i] = true
		case compute.OpTypeCapturedValue:
			if capIdx, ok := n.CaptureIndex(); ok && capIdx >= 0 && capIdx < len(bodyFn.CapturedParentNodes) {
				invariant[i] = true
			}
		case compute.OpTypeParameter:
			// Loop-carried state (pass-through states were already eliminated).
		default:
			if !isHoistableLoopInvariantOp(n) {
				continue
			}
			allInv := len(n.Inputs) > 0
			for _, in := range n.Inputs {
				if in == nil || in.Function != bodyFn || in.Index < 0 || in.Index >= len(bodyFn.Nodes) || !invariant[in.Index] {
					allInv = false
					break
				}
			}
			if allInv {
				invariant[i] = true
			}
		}
	}

	// 3. Find the hoist frontier: invariant compute nodes consumed by at least one
	// non-invariant node, a nested closure capture, or bodyFn.Outputs.
	isFrontier := make([]bool, len(bodyFn.Nodes))
	hasFrontier := false
	markIfHoistableFrontier := func(n *gobackend.Node) {
		if n == nil || n.Function != bodyFn || n.Index < 0 || n.Index >= len(bodyFn.Nodes) {
			return
		}
		if !invariant[n.Index] || n.OpType == compute.OpTypeConstant || n.OpType == compute.OpTypeCapturedValue {
			return
		}
		if !isFrontier[n.Index] {
			isFrontier[n.Index] = true
			hasFrontier = true
		}
	}

	for i, n := range bodyFn.Nodes {
		if n == nil || !reachable[i] || invariant[i] {
			continue
		}
		for _, in := range n.Inputs {
			markIfHoistableFrontier(in)
		}
		for _, capGroup := range n.CapturedInputs {
			for _, in := range capGroup {
				markIfHoistableFrontier(in)
			}
		}
	}
	for _, out := range bodyFn.Outputs {
		markIfHoistableFrontier(out)
	}
	if !hasFrontier {
		return false
	}

	// 4. Collect the transitive closure of invariant nodes needed to compute the frontier.
	needHoist := make([]bool, len(bodyFn.Nodes))
	var markNeeded func(n *gobackend.Node)
	markNeeded = func(n *gobackend.Node) {
		if n == nil || n.Function != bodyFn || n.Index < 0 || n.Index >= len(bodyFn.Nodes) || needHoist[n.Index] {
			return
		}
		needHoist[n.Index] = true
		if n.OpType == compute.OpTypeConstant || n.OpType == compute.OpTypeCapturedValue {
			return
		}
		for _, in := range n.Inputs {
			markNeeded(in)
		}
	}
	for i, f := range isFrontier {
		if f {
			markNeeded(bodyFn.Nodes[i])
		}
	}

	// 5. Materialize needed invariant nodes in parentFn in topological order.
	hoistMap := make(map[*gobackend.Node]*gobackend.Node)
	var transferredNodes []*gobackend.Node
	for i, n := range bodyFn.Nodes {
		if !needHoist[i] {
			continue
		}
		switch n.OpType {
		case compute.OpTypeCapturedValue:
			capIdx, _ := n.CaptureIndex()
			hoistMap[n] = bodyFn.CapturedParentNodes[capIdx]
		case compute.OpTypeConstant:
			// Constants share immutable *ConstantData safely across nodes in the same Builder.
			cNode := parentFn.NewNode(compute.OpTypeConstant, n.Shape)
			cNode.Data = n.Data
			cNode.Annotations = slices.Clone(n.Annotations)
			hoistMap[n] = cNode
		default:
			parentInputs := make([]*gobackend.Node, len(n.Inputs))
			for j, in := range n.Inputs {
				parentInputs[j] = hoistMap[in]
			}
			hNode := parentFn.NewNode(n.OpType, n.Shape, parentInputs...)
			hNode.Data = n.Data
			hNode.CustomExecutor = n.CustomExecutor
			hNode.IsZeroSizeShapeOnly = n.IsZeroSizeShapeOnly
			hNode.Annotations = slices.Clone(n.Annotations)
			hoistMap[n] = hNode
			transferredNodes = append(transferredNodes, n)
		}
	}

	// 6. Replace frontier nodes in bodyFn with CapturedValues of their hoisted counterparts.
	bodyRepl := make(map[*gobackend.Node]*gobackend.Node)
	for i, f := range isFrontier {
		if !f {
			continue
		}
		n := bodyFn.Nodes[i]
		bodyRepl[n] = bodyFn.GetOrCreateCaptureNode(hoistMap[n])
	}
	replaceNodesInFunction(bodyFn, b, bodyRepl)

	// Detach transferred Data/Inputs from the now-dead body nodes so Finalize never
	// double-finalizes any WithFinalize payload.
	for _, n := range transferredNodes {
		n.Data = nil
		n.Inputs = nil
		n.CustomExecutor = nil
	}

	whileNode.CapturedInputs[1] = slices.Clone(bodyFn.CapturedParentNodes)
	return true
}

// isHoistableLoopInvariantOp reports whether n is a single-output, side-effect-free,
// non-trapping op that is safe to evaluate once before a While loop (even if the loop
// ends up executing 0 iterations).
func isHoistableLoopInvariantOp(n *gobackend.Node) bool {
	if n == nil || n.IsMultiOutputs() || n.IsNodeSelectOutput || len(n.CapturedInputs) > 0 {
		return false
	}
	switch n.OpType {
	case compute.OpTypeDotGeneral,
		compute.OpTypeConvGeneral,
		compute.OpTypeFusedDense,
		compute.OpTypeFusedActivation,
		compute.OpTypeFusedSoftmax,
		compute.OpTypeFusedLayerNorm,
		compute.OpTypeFusedRoPE,
		compute.OpTypeFusedQuantizedDense,
		compute.OpTypeTranspose,
		compute.OpTypeReshape,
		compute.OpTypeBroadcastInDim,
		compute.OpTypeSlice,
		compute.OpTypeConcatenate,
		compute.OpTypePad,
		compute.OpTypeReverse,
		compute.OpTypeIdentity,
		compute.OpTypeConvertDType,
		compute.OpTypeBitcast,
		compute.OpTypeIota,
		compute.OpTypeGather,
		compute.OpTypeAbs,
		compute.OpTypeCeil,
		compute.OpTypeClz,
		compute.OpTypeCos,
		compute.OpTypeErf,
		compute.OpTypeExp,
		compute.OpTypeExpm1,
		compute.OpTypeFloor,
		compute.OpTypeLog,
		compute.OpTypeLog1p,
		compute.OpTypeLogistic,
		compute.OpTypeNeg,
		compute.OpTypeRound,
		compute.OpTypeRsqrt,
		compute.OpTypeSign,
		compute.OpTypeSin,
		compute.OpTypeSqrt,
		compute.OpTypeTanh,
		compute.OpTypeAdd,
		compute.OpTypeSub,
		compute.OpTypeMul,
		compute.OpTypeMin,
		compute.OpTypeMax,
		compute.OpTypeClamp,
		compute.OpTypePow,
		compute.OpTypeAtan2,
		compute.OpTypeEqual,
		compute.OpTypeNotEqual,
		compute.OpTypeGreaterThan,
		compute.OpTypeGreaterOrEqual,
		compute.OpTypeLessThan,
		compute.OpTypeLessOrEqual,
		compute.OpTypeEqualTotalOrder,
		compute.OpTypeNotEqualTotalOrder,
		compute.OpTypeGreaterThanTotalOrder,
		compute.OpTypeGreaterOrEqualTotalOrder,
		compute.OpTypeLessThanTotalOrder,
		compute.OpTypeLessOrEqualTotalOrder,
		compute.OpTypeLogicalAnd,
		compute.OpTypeLogicalOr,
		compute.OpTypeLogicalXor,
		compute.OpTypeLogicalNot,
		compute.OpTypeBitwiseAnd,
		compute.OpTypeBitwiseOr,
		compute.OpTypeBitwiseXor,
		compute.OpTypeBitwiseNot,
		compute.OpTypeBitCount,
		compute.OpTypeWhere,
		compute.OpTypeIsFinite,
		compute.OpTypeIsNaN,
		compute.OpTypeReduceSum,
		compute.OpTypeReduceMax,
		compute.OpTypeReduceMin,
		compute.OpTypeReduceProduct,
		compute.OpTypeReduceLogicalAnd,
		compute.OpTypeReduceLogicalOr,
		compute.OpTypeReduceLogicalXor,
		compute.OpTypeReduceBitwiseAnd,
		compute.OpTypeReduceBitwiseOr,
		compute.OpTypeReduceBitwiseXor,
		compute.OpTypeArgMinMax,
		compute.OpTypeCumSum,
		compute.OpTypeCumMax,
		compute.OpTypeReduceWindow:
		return true
	case compute.OpTypeDiv:
		// IEEE 754 floating-point division cannot trap on zero (unlike integer Div/Rem).
		return n.Shape.DType.IsFloat()
	default:
		return false
	}
}

func markReachableNodes(f *gobackend.Function) []bool {
	reachable := make([]bool, len(f.Nodes))
	var visit func(n *gobackend.Node)
	visit = func(n *gobackend.Node) {
		if n == nil || n.Function != f || n.Index < 0 || n.Index >= len(f.Nodes) || reachable[n.Index] {
			return
		}
		reachable[n.Index] = true
		for _, in := range n.Inputs {
			visit(in)
		}
		for _, capGroup := range n.CapturedInputs {
			for _, in := range capGroup {
				visit(in)
			}
		}
	}
	for _, out := range f.Outputs {
		visit(out)
	}
	return reachable
}

func isNodeReferencedInFunction(f *gobackend.Function, b *gobackend.Builder, target *gobackend.Node) bool {
	for _, n := range f.Nodes {
		if n == nil {
			continue
		}
		if slices.Contains(n.Inputs, target) {
			return true
		}
		for _, capGroup := range n.CapturedInputs {
			if slices.Contains(capGroup, target) {
				return true
			}
		}
	}
	if slices.Contains(f.Outputs, target) {
		return true
	}
	for _, child := range b.Functions {
		if child != nil && child.RawParent == f && slices.Contains(child.CapturedParentNodes, target) {
			return true
		}
	}
	return false
}

func isNodeReferencedInBodyExcludingPassThrough(bodyFn *gobackend.Function, b *gobackend.Builder, target *gobackend.Node, passThroughOutIdx int) bool {
	for _, n := range bodyFn.Nodes {
		if n == nil {
			continue
		}
		if slices.Contains(n.Inputs, target) {
			return true
		}
		for _, capGroup := range n.CapturedInputs {
			if slices.Contains(capGroup, target) {
				return true
			}
		}
	}
	for i, out := range bodyFn.Outputs {
		if i != passThroughOutIdx && out == target {
			return true
		}
	}
	for _, child := range b.Functions {
		if child != nil && child.RawParent == bodyFn && slices.Contains(child.CapturedParentNodes, target) {
			return true
		}
	}
	return false
}

func replaceNodesInFunction(f *gobackend.Function, b *gobackend.Builder, repl map[*gobackend.Node]*gobackend.Node) {
	if len(repl) == 0 {
		return
	}
	for _, n := range f.Nodes {
		if n == nil {
			continue
		}
		for i, in := range n.Inputs {
			if r, ok := repl[in]; ok {
				n.Inputs[i] = r
			}
		}
		for c, capGroup := range n.CapturedInputs {
			for j, in := range capGroup {
				if r, ok := repl[in]; ok {
					n.CapturedInputs[c][j] = r
				}
			}
		}
	}
	for i, out := range f.Outputs {
		if r, ok := repl[out]; ok {
			f.Outputs[i] = r
		}
	}
	for _, child := range b.Functions {
		if child == nil || child.RawParent != f {
			continue
		}
		for i, parentNode := range child.CapturedParentNodes {
			if r, ok := repl[parentNode]; ok {
				child.CapturedParentNodes[i] = r
			}
		}
	}
}

func removeDeadNodes(f *gobackend.Function, dead map[*gobackend.Node]bool) {
	if len(dead) == 0 {
		return
	}
	kept := make([]*gobackend.Node, 0, len(f.Nodes)-len(dead))
	for _, n := range f.Nodes {
		if dead[n] {
			n.Inputs = nil
			n.CapturedInputs = nil
			n.Data = nil
			continue
		}
		n.Index = len(kept)
		kept = append(kept, n)
	}
	f.Nodes = kept
}
