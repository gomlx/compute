// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
)

func init() {
	gobackend.RegisterTransformation(70, &WhileCondOptimization{})
}

// WhileCondOptimization detects counted-loop condition patterns in While ops
// (`state[c] <cmp> limit` or `LogicalAnd` conjunctions containing one, where
// `limit` is a scalar Constant, CapturedValue, or [ConvertDType(]DynamicDimensionSize(captured, axis)[)]`)
// and attaches a compiled ops.FastWhileCond descriptor to WhileNode.FastCond.
//
// At execution time, execWhile evaluates pure counted-loop conditions directly in Go
// without invoking the condition closure, and short-circuits LogicalAnd conjunctions
// on loop exit without evaluating the remaining condition ops.
type WhileCondOptimization struct{}

// Name implements gobackend.GraphTransformation.
func (p *WhileCondOptimization) Name() string {
	return "WhileCondOptimization"
}

// Apply implements gobackend.GraphTransformation.
func (p *WhileCondOptimization) Apply(b *gobackend.Builder) (bool, error) {
	for _, f := range b.Functions {
		if f == nil {
			continue
		}
		for _, node := range f.Nodes {
			if node == nil || node.OpType != compute.OpTypeWhile || node.IsNodeSelectOutput {
				continue
			}
			data, ok := node.Data.(*ops.WhileNode)
			if !ok || data == nil {
				continue
			}
			data.FastCond = detectFastWhileCond(data.Cond)
		}
	}
	return false, nil
}

func detectFastWhileCond(condFn *gobackend.Function) *ops.FastWhileCond {
	if condFn == nil || len(condFn.Outputs) != 1 || condFn.Outputs[0] == nil {
		return nil
	}
	out := condFn.Outputs[0]
	if fc := matchScalarBoundCmp(out); fc != nil {
		fc.IsPure = true
		return fc
	}
	if out.OpType == compute.OpTypeLogicalAnd {
		if fc := findLogicalAndGuard(out); fc != nil {
			fc.IsPure = false
			return fc
		}
	}
	return nil
}

func findLogicalAndGuard(node *gobackend.Node) *ops.FastWhileCond {
	if node == nil {
		return nil
	}
	if fc := matchScalarBoundCmp(node); fc != nil {
		return fc
	}
	if node.OpType == compute.OpTypeLogicalAnd && len(node.Inputs) == 2 {
		if fc := findLogicalAndGuard(node.Inputs[0]); fc != nil {
			return fc
		}
		return findLogicalAndGuard(node.Inputs[1])
	}
	return nil
}

func matchScalarBoundCmp(node *gobackend.Node) *ops.FastWhileCond {
	if node == nil || len(node.Inputs) != 2 {
		return nil
	}
	op := node.OpType
	switch op {
	case compute.OpTypeLessThan,
		compute.OpTypeLessOrEqual,
		compute.OpTypeGreaterThan,
		compute.OpTypeGreaterOrEqual,
		compute.OpTypeEqual,
		compute.OpTypeNotEqual:
	default:
		return nil
	}
	lhs, rhs := node.Inputs[0], node.Inputs[1]
	if lhs == nil || rhs == nil || !lhs.Shape.IsScalar() || !rhs.Shape.IsScalar() {
		return nil
	}
	dtype := lhs.Shape.DType
	if rhs.Shape.DType != dtype || !ops.IsSupportedFastWhileDType(dtype) {
		return nil
	}

	if lhs.OpType == compute.OpTypeParameter {
		if pd, ok := lhs.Data.(*gobackend.NodeParameter); ok {
			if fc := matchLoopInvariantLimit(rhs, pd.InputIdx, dtype, op); fc != nil {
				return fc
			}
		}
	}
	if rhs.OpType == compute.OpTypeParameter {
		if pd, ok := rhs.Data.(*gobackend.NodeParameter); ok {
			if fc := matchLoopInvariantLimit(lhs, pd.InputIdx, dtype, flipCmpOp(op)); fc != nil {
				return fc
			}
		}
	}
	return nil
}

func matchLoopInvariantLimit(limitNode *gobackend.Node, stateIdx int, dtype dtypes.DType, cmpOp compute.OpType) *ops.FastWhileCond {
	switch limitNode.OpType {
	case compute.OpTypeConstant:
		cd, ok := limitNode.Data.(*gobackend.ConstantData)
		if !ok || cd == nil || cd.Buffer() == nil {
			return nil
		}
		return &ops.FastWhileCond{
			StateIdx:  stateIdx,
			DType:     dtype,
			CmpOp:     cmpOp,
			LimitKind: ops.WhileLimitConstant,
			ConstBuf:  cd.Buffer(),
		}

	case compute.OpTypeCapturedValue:
		capIdx, ok := limitNode.CaptureIndex()
		if !ok {
			return nil
		}
		return &ops.FastWhileCond{
			StateIdx:  stateIdx,
			DType:     dtype,
			CmpOp:     cmpOp,
			LimitKind: ops.WhileLimitCaptured,
			CapIdx:    capIdx,
		}

	case compute.OpTypeDynamicDimensionSize:
		return matchCapturedDimSizeLimit(limitNode, stateIdx, dtype, cmpOp)

	case compute.OpTypeConvertDType:
		if len(limitNode.Inputs) == 1 && limitNode.Inputs[0].OpType == compute.OpTypeDynamicDimensionSize {
			return matchCapturedDimSizeLimit(limitNode.Inputs[0], stateIdx, dtype, cmpOp)
		}
	}
	return nil
}

func matchCapturedDimSizeLimit(dimNode *gobackend.Node, stateIdx int, dtype dtypes.DType, cmpOp compute.OpType) *ops.FastWhileCond {
	if len(dimNode.Inputs) != 1 {
		return nil
	}
	capIdx, ok := dimNode.Inputs[0].CaptureIndex()
	if !ok {
		return nil
	}
	axis, ok := dimNode.Data.(int)
	if !ok || axis < 0 {
		return nil
	}
	return &ops.FastWhileCond{
		StateIdx:  stateIdx,
		DType:     dtype,
		CmpOp:     cmpOp,
		LimitKind: ops.WhileLimitCapturedDimSize,
		CapIdx:    capIdx,
		DimAxis:   axis,
	}
}

func flipCmpOp(op compute.OpType) compute.OpType {
	switch op {
	case compute.OpTypeLessThan:
		return compute.OpTypeGreaterThan
	case compute.OpTypeLessOrEqual:
		return compute.OpTypeGreaterOrEqual
	case compute.OpTypeGreaterThan:
		return compute.OpTypeLessThan
	case compute.OpTypeGreaterOrEqual:
		return compute.OpTypeLessOrEqual
	default:
		return op
	}
}
