// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/fusedops"
)

func init() {
	gobackend.RegisterTransformation(90, &RMSNormFusion{})
}

type reduceAxesProvider interface {
	ReduceAxes() []int
}

// RMSNormFusion matches decomposed trailing-axis RMSNorm subgraphs (as emitted by
// gomlx/ml/layers/norm.RMSNorm) and rewrites them into a single OpTypeFusedLayerNorm
// node executed by fusedops (see internal/gobackend/fusedops/rmsnorm.go).
//
// Matched pattern (after ImplicitBroadcastFusion at priority 100):
//
//	xNorm  = xOrig  (or ConvertDType(xOrig, Float32) for BFloat16/Float16)
//	x2     = Mul(xNorm, xNorm)
//	sum    = ReduceSum(x2, axis=rank-1)
//	mean   = Mul(sum, 1/N) | Div(sum, N | ConvertDType(DynamicDimensionSize(x2, rank-1)))
//	meanK  = Reshape/DynamicReshape(mean, [..., 1])   (optional)
//	varEps = Add(meanK, eps)                          (optional; eps=0 if omitted)
//	rms    = Sqrt(varEps)
//	normed = Div(xNorm, rms)
//	scaled = Mul(normed, Reshape/Broadcast([Add(ConvertDType(scale, F32), offset)])) (optional)
//	out    = ConvertDType(scaled, xOrig.DType)        (optional)
//
// Replacing ~11 separate ops per layer with a single L1-resident SIMD pass (and caching
// constant Float32 scales with offset baked in) removes ~1,900 op dispatches/token on
// 35-layer Gemma/Llama/Qwen transformers.
type RMSNormFusion struct{}

// Name implements gobackend.GraphTransformation.
func (p *RMSNormFusion) Name() string { return "RMSNormFusion" }

// Apply implements gobackend.GraphTransformation.
func (p *RMSNormFusion) Apply(b *gobackend.Builder) (bool, error) {
	rewired := false
	for _, f := range b.Functions {
		if fuseRMSNormInFunction(f) {
			rewired = true
		}
	}
	return rewired, nil
}

func extractScalarFloat64(n *gobackend.Node) (float64, bool) {
	for n != nil && n.OpType == compute.OpTypeConvertDType && len(n.Inputs) == 1 {
		n = n.Inputs[0]
	}
	if n == nil || n.OpType != compute.OpTypeConstant || n.Shape.Size() != 1 {
		return 0, false
	}
	cd, ok := n.Data.(*gobackend.ConstantData)
	if !ok || cd == nil {
		return 0, false
	}
	buf := cd.Buffer()
	if buf == nil || buf.Flat == nil {
		return 0, false
	}
	switch v := buf.Flat.(type) {
	case []float32:
		return float64(v[0]), true
	case []float64:
		return v[0], true
	case []bfloat16.BFloat16:
		return float64(v[0].Float32()), true
	case []float16.Float16:
		return float64(v[0].Float32()), true
	case []int64:
		return float64(v[0]), true
	case []int32:
		return float64(v[0]), true
	default:
		return 0, false
	}
}

func unwrapReshapeOrBroadcast(n *gobackend.Node) *gobackend.Node {
	for n != nil && len(n.Inputs) >= 1 &&
		(n.OpType == compute.OpTypeReshape ||
			n.OpType == compute.OpTypeDynamicReshape ||
			n.OpType == compute.OpTypeBroadcastInDim ||
			n.OpType == compute.OpTypeDynamicBroadcastInDim) {
		n = n.Inputs[0]
	}
	return n
}

func isDynamicDimSizeOfAxis(n *gobackend.Node, target *gobackend.Node, axis int) bool {
	n = unwrapReshapeOrBroadcast(n)
	if n == nil {
		return false
	}
	if n.OpType == compute.OpTypeConvertDType && len(n.Inputs) == 1 {
		n = n.Inputs[0]
	}
	if n.OpType != compute.OpTypeDynamicDimensionSize || len(n.Inputs) != 1 {
		return false
	}
	nodeAxis, ok := n.Data.(int)
	if !ok || nodeAxis != axis {
		return false
	}
	// Accept any node whose trailing axis matches target's trailing axis (x2, xNorm, xOrig).
	in := n.Inputs[0]
	return in == target || (in.Shape.Rank() == target.Shape.Rank() &&
		in.Shape.Dimensions[axis] == target.Shape.Dimensions[axis])
}

func unwrapScaleExpr(scaleExpr *gobackend.Node, normSize int, normDType dtypes.DType) (scaleInput *gobackend.Node, scaleOffset float64, ok bool) {
	if scaleExpr == nil || scaleExpr.Shape.Rank() < 1 || scaleExpr.Shape.Dimensions[scaleExpr.Shape.Rank()-1] != normSize {
		return nil, 0, false
	}

	cur := scaleExpr
	for cur != nil && len(cur.Inputs) >= 1 &&
		(cur.OpType == compute.OpTypeReshape ||
			cur.OpType == compute.OpTypeDynamicReshape ||
			cur.OpType == compute.OpTypeBroadcastInDim ||
			cur.OpType == compute.OpTypeDynamicBroadcastInDim) {
		next := cur.Inputs[0]
		if !next.Shape.IsDynamic() && next.Shape.Size() != normSize {
			return nil, 0, false
		}
		cur = next
	}
	if cur == nil || cur.Shape.IsDynamic() || cur.Shape.Size() != normSize {
		return nil, 0, false
	}

	// Optional Add(scale, scalarOffset) — e.g. Gemma 1/2/3 WithScaleOffset(1.0).
	if cur.OpType == compute.OpTypeAdd && len(cur.Inputs) == 2 {
		if off, isConst := extractScalarFloat64(unwrapReshapeOrBroadcast(cur.Inputs[1])); isConst && cur.Inputs[0].Shape.Size() == normSize {
			scaleOffset = off
			cur = cur.Inputs[0]
		} else if off, isConst := extractScalarFloat64(unwrapReshapeOrBroadcast(cur.Inputs[0])); isConst && cur.Inputs[1].Shape.Size() == normSize {
			scaleOffset = off
			cur = cur.Inputs[1]
		}
	}

	// Optional ConvertDType(scaleOrig, normDType).
	if cur.OpType == compute.OpTypeConvertDType && len(cur.Inputs) == 1 && cur.Shape.DType == normDType {
		srcDT := cur.Inputs[0].Shape.DType
		if srcDT == dtypes.BFloat16 || srcDT == dtypes.Float16 || srcDT == dtypes.Float32 || srcDT == dtypes.Float64 {
			cur = cur.Inputs[0]
		}
	}

	if cur.Shape.IsDynamic() || cur.Shape.Size() != normSize {
		return nil, 0, false
	}
	dt := cur.Shape.DType
	if dt != dtypes.BFloat16 && dt != dtypes.Float16 && dt != dtypes.Float32 && dt != dtypes.Float64 {
		return nil, 0, false
	}
	return cur, scaleOffset, true
}

func fuseRMSNormInFunction(f *gobackend.Function) bool {
	if len(f.Nodes) == 0 {
		return false
	}

	// Build consumer counts and output membership so we only fold single-consumer tail ops.
	consumers := make([][]*gobackend.Node, len(f.Nodes))
	isOutput := make([]bool, len(f.Nodes))
	for _, out := range f.Outputs {
		if out != nil && out.Index >= 0 && out.Index < len(isOutput) {
			isOutput[out.Index] = true
		}
	}
	for _, node := range f.Nodes {
		if node == nil {
			continue
		}
		for _, in := range node.Inputs {
			if in != nil && in.Function == f && in.Index >= 0 && in.Index < len(consumers) {
				consumers[in.Index] = append(consumers[in.Index], node)
			}
		}
		for _, captures := range node.CapturedInputs {
			for _, in := range captures {
				if in != nil && in.Function == f && in.Index >= 0 && in.Index < len(consumers) {
					consumers[in.Index] = append(consumers[in.Index], node)
				}
			}
		}
	}

	rewired := false
	for _, divNode := range f.Nodes {
		if divNode == nil || divNode.OpType != compute.OpTypeDiv || len(divNode.Inputs) != 2 {
			continue
		}
		xNorm := divNode.Inputs[0]
		sqrtNode := unwrapReshapeOrBroadcast(divNode.Inputs[1])
		if xNorm == nil || sqrtNode == nil || sqrtNode.OpType != compute.OpTypeSqrt || len(sqrtNode.Inputs) != 1 {
			continue
		}
		normDType := xNorm.Shape.DType
		if normDType != dtypes.Float32 && normDType != dtypes.Float64 {
			continue
		}
		rank := xNorm.Shape.Rank()
		if rank < 1 {
			continue
		}
		normSize := xNorm.Shape.Dimensions[rank-1]
		if normSize <= 0 {
			// Trailing axis must be statically known (> 0). Leading axes may be dynamic.
			continue
		}

		// Match optional Add(mean, epsilon) before Sqrt.
		epsilon := 0.0
		meanShaped := sqrtNode.Inputs[0]
		if meanShaped.OpType == compute.OpTypeAdd && len(meanShaped.Inputs) == 2 {
			if eps, ok := extractScalarFloat64(unwrapReshapeOrBroadcast(meanShaped.Inputs[1])); ok {
				epsilon = eps
				meanShaped = meanShaped.Inputs[0]
			} else if eps, ok := extractScalarFloat64(unwrapReshapeOrBroadcast(meanShaped.Inputs[0])); ok {
				epsilon = eps
				meanShaped = meanShaped.Inputs[1]
			}
		}

		// Verify meanShaped has trailing dim 1 (from ReduceAndKeep) before unwrapping Reshape/Broadcast.
		if meanShaped.Shape.Rank() != rank || meanShaped.Shape.Dimensions[rank-1] != 1 {
			continue
		}
		meanNode := unwrapReshapeOrBroadcast(meanShaped)
		if meanNode == nil {
			continue
		}

		// Match mean = Mul(sum, 1/normSize) or Div(sum, normSize | DynamicDimensionSize(rank-1)).
		var sumNode *gobackend.Node
		switch meanNode.OpType {
		case compute.OpTypeMul:
			if len(meanNode.Inputs) != 2 {
				continue
			}
			invN := 1.0 / float64(normSize)
			if c, ok := extractScalarFloat64(unwrapReshapeOrBroadcast(meanNode.Inputs[1])); ok && math.Abs(c-invN) <= 1e-5*invN {
				sumNode = meanNode.Inputs[0]
			} else if c, ok := extractScalarFloat64(unwrapReshapeOrBroadcast(meanNode.Inputs[0])); ok && math.Abs(c-invN) <= 1e-5*invN {
				sumNode = meanNode.Inputs[1]
			}
		case compute.OpTypeDiv:
			if len(meanNode.Inputs) != 2 {
				continue
			}
			cand := meanNode.Inputs[0]
			denom := unwrapReshapeOrBroadcast(meanNode.Inputs[1])
			if c, ok := extractScalarFloat64(denom); ok && math.Abs(c-float64(normSize)) <= 1e-5*float64(normSize) {
				sumNode = cand
			} else if isDynamicDimSizeOfAxis(denom, xNorm, rank-1) {
				sumNode = cand
			}
		default:
			continue
		}
		if sumNode == nil || sumNode.OpType != compute.OpTypeReduceSum || len(sumNode.Inputs) != 1 {
			continue
		}
		// Verify ReduceSum reduces ONLY the trailing axis (rank-1).
		axesProv, ok := sumNode.Data.(reduceAxesProvider)
		if !ok {
			continue
		}
		redAxes := axesProv.ReduceAxes()
		if len(redAxes) != 1 || redAxes[0] != rank-1 {
			continue
		}

		// Verify sumNode.Inputs[0] is Mul(xNorm, xNorm).
		x2 := sumNode.Inputs[0]
		if x2 == nil || x2.OpType != compute.OpTypeMul || len(x2.Inputs) != 2 || x2.Inputs[0] != xNorm || x2.Inputs[1] != xNorm {
			continue
		}

		// Unwrap optional leading ConvertDType(xOrig, Float32) for half-precision inputs.
		xOrig := xNorm
		if xNorm.OpType == compute.OpTypeConvertDType && len(xNorm.Inputs) == 1 && normDType == dtypes.Float32 {
			srcDT := xNorm.Inputs[0].Shape.DType
			if srcDT == dtypes.BFloat16 || srcDT == dtypes.Float16 {
				xOrig = xNorm.Inputs[0]
			}
		}

		// Walk forward to fold optional scale Mul and optional trailing ConvertDType.
		tailNode := divNode
		var scaleInput *gobackend.Node
		scaleOffset := 0.0
		if !isOutput[tailNode.Index] && len(consumers[tailNode.Index]) == 1 {
			c := consumers[tailNode.Index][0]
			if c.OpType == compute.OpTypeMul && len(c.Inputs) == 2 {
				other := c.Inputs[1]
				if other == tailNode {
					other = c.Inputs[0]
				}
				if sIn, sOff, sOK := unwrapScaleExpr(other, normSize, normDType); sOK {
					scaleInput = sIn
					scaleOffset = sOff
					tailNode = c
				}
			}
		}

		if !isOutput[tailNode.Index] && len(consumers[tailNode.Index]) == 1 {
			c := consumers[tailNode.Index][0]
			if c.OpType == compute.OpTypeConvertDType && len(c.Inputs) == 1 && c.Inputs[0] == tailNode {
				dstDT := c.Shape.DType
				if dstDT == xOrig.Shape.DType && (dstDT == dtypes.BFloat16 || dstDT == dtypes.Float16) {
					tailNode = c
				}
			}
		}

		// Rewrite tailNode in-place as a fused RMSNorm (using OpTypeFusedLayerNorm with isRMSNorm=true).
		fusedops.RewriteNodeAsFusedRMSNorm(tailNode, xOrig, scaleInput, rank-1, epsilon, scaleOffset)
		rewired = true
	}
	return rewired
}
