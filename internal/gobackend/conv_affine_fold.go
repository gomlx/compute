// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
)

const (
	maxAffineFoldChannels = 65536
	maxAffineEvalNodes    = 64
)

// evalConstantChannelFloat64 evaluates a small pure-constant node whose value represents
// either a scalar (len 1) or a per-channel vector (len outC) in float64 precision.
// Returns (vals, true) where len(vals) is either 1 or outC, or (nil, false) if unsupported.
func evalConstantChannelFloat64(root *Node, outC int) ([]float64, bool) {
	if root == nil || !root.IsConstant() || outC <= 0 || outC > maxAffineFoldChannels {
		return nil, false
	}
	if root.Shape.IsDynamic() {
		return nil, false
	}
	sz := root.Shape.Size()
	if sz != 1 && sz != outC {
		return nil, false
	}

	memo := make(map[*Node][]float64, 8)
	visited := 0

	var eval func(n *Node) ([]float64, bool)
	eval = func(n *Node) ([]float64, bool) {
		if v, ok := memo[n]; ok {
			return v, true
		}
		visited++
		if visited > maxAffineEvalNodes || n == nil || n.Shape.IsDynamic() {
			return nil, false
		}
		nsz := n.Shape.Size()
		if nsz != 1 && nsz != outC {
			return nil, false
		}

		var res []float64
		switch n.OpType {
		case compute.OpTypeConstant:
			cd, ok := n.Data.(*ConstantData)
			if !ok {
				return nil, false
			}
			buf := cd.Buffer()
			if buf == nil {
				return nil, false
			}
			vals, ok := bufferToFloat64Slice(buf)
			if !ok || len(vals) != nsz {
				return nil, false
			}
			res = vals

		case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBroadcastInDim:
			if len(n.Inputs) != 1 {
				return nil, false
			}
			inVals, ok := eval(n.Inputs[0])
			if !ok {
				return nil, false
			}
			if len(inVals) == nsz {
				res = inVals
			} else if len(inVals) == 1 && nsz == outC {
				res = make([]float64, outC)
				for i := range res {
					res[i] = inVals[0]
				}
			} else {
				return nil, false
			}

		case compute.OpTypeConvertDType:
			if len(n.Inputs) != 1 {
				return nil, false
			}
			inVals, ok := eval(n.Inputs[0])
			if !ok {
				return nil, false
			}
			res = make([]float64, len(inVals))
			switch n.Shape.DType {
			case dtypes.Float32:
				for i, v := range inVals {
					res[i] = float64(float32(v))
				}
			case dtypes.Float64:
				copy(res, inVals)
			case dtypes.Float16:
				for i, v := range inVals {
					res[i] = float64(float16.FromFloat32(float32(v)).Float32())
				}
			case dtypes.BFloat16:
				for i, v := range inVals {
					res[i] = float64(bfloat16.FromFloat32(float32(v)).Float32())
				}
			default:
				return nil, false
			}

		case compute.OpTypeSqrt, compute.OpTypeRsqrt, compute.OpTypeNeg, compute.OpTypeAbs:
			if len(n.Inputs) != 1 {
				return nil, false
			}
			inVals, ok := eval(n.Inputs[0])
			if !ok {
				return nil, false
			}
			res = make([]float64, len(inVals))
			switch n.OpType {
			case compute.OpTypeSqrt:
				for i, v := range inVals {
					if v < 0 {
						return nil, false
					}
					res[i] = math.Sqrt(v)
				}
			case compute.OpTypeRsqrt:
				for i, v := range inVals {
					if v <= 0 {
						return nil, false
					}
					res[i] = 1.0 / math.Sqrt(v)
				}
			case compute.OpTypeNeg:
				for i, v := range inVals {
					res[i] = -v
				}
			case compute.OpTypeAbs:
				for i, v := range inVals {
					res[i] = math.Abs(v)
				}
			}

		case compute.OpTypeAdd, compute.OpTypeSub, compute.OpTypeMul, compute.OpTypeDiv:
			if len(n.Inputs) != 2 {
				return nil, false
			}
			lhs, ok0 := eval(n.Inputs[0])
			rhs, ok1 := eval(n.Inputs[1])
			if !ok0 || !ok1 {
				return nil, false
			}
			nOut := max(len(lhs), len(rhs))
			if (len(lhs) != 1 && len(lhs) != nOut) || (len(rhs) != 1 && len(rhs) != nOut) {
				return nil, false
			}
			res = make([]float64, nOut)
			for i := range nOut {
				a := lhs[0]
				if len(lhs) > 1 {
					a = lhs[i]
				}
				b := rhs[0]
				if len(rhs) > 1 {
					b = rhs[i]
				}
				switch n.OpType {
				case compute.OpTypeAdd:
					res[i] = a + b
				case compute.OpTypeSub:
					res[i] = a - b
				case compute.OpTypeMul:
					res[i] = a * b
				case compute.OpTypeDiv:
					if b == 0 {
						return nil, false
					}
					res[i] = a / b
				}
			}

		default:
			return nil, false
		}

		for _, v := range res {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, false
			}
		}
		memo[n] = res
		return res, true
	}

	return eval(root)
}

func bufferToFloat64Slice(buf *Buffer) ([]float64, bool) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		src := buf.Flat.([]float32)
		out := make([]float64, len(src))
		for i, v := range src {
			out[i] = float64(v)
		}
		return out, true
	case dtypes.Float64:
		src := buf.Flat.([]float64)
		out := make([]float64, len(src))
		copy(out, src)
		return out, true
	case dtypes.Float16:
		src := buf.Flat.([]float16.Float16)
		out := make([]float64, len(src))
		for i, v := range src {
			out[i] = float64(v.Float32())
		}
		return out, true
	case dtypes.BFloat16:
		src := buf.Flat.([]bfloat16.BFloat16)
		out := make([]float64, len(src))
		for i, v := range src {
			out[i] = float64(v.Float32())
		}
		return out, true
	default:
		return nil, false
	}
}

// foldConstantConvAffine scales a constant OIHW/OIW convolution kernel W by per-channel scale a
// and creates new OpTypeConstant nodes for the folded kernel and (if non-zero) per-channel bias b.
// Returns (foldedWNode, foldedBiasNode, ok). If all bias values are zero, foldedBiasNode is nil.
func foldConstantConvAffine(
	f *Function,
	kernelNode *Node,
	convOutShape shapes.Shape,
	a, b []float64,
) (*Node, *Node, bool) {
	if kernelNode == nil || kernelNode.OpType != compute.OpTypeConstant || kernelNode.Shape.IsDynamic() {
		return nil, nil, false
	}
	dt := convOutShape.DType
	if kernelNode.Shape.DType != dt {
		return nil, nil, false
	}
	outC := convOutShape.Dimensions[1]
	if outC <= 0 || kernelNode.Shape.Dimensions[0] != outC || len(a) != outC || len(b) != outC {
		return nil, nil, false
	}
	cd, ok := kernelNode.Data.(*ConstantData)
	if !ok || cd.Buffer() == nil {
		return nil, nil, false
	}

	// Guard against half-precision underflow/overflow when folding scale into Float16/BFloat16 kernels.
	for oc := range outC {
		av, bv := a[oc], b[oc]
		if math.IsNaN(av) || math.IsInf(av, 0) || math.IsNaN(bv) || math.IsInf(bv, 0) {
			return nil, nil, false
		}
		absA := math.Abs(av)
		if dt == dtypes.Float32 {
			if absA != 0 && (absA < 1e-20 || absA > 1e20) {
				return nil, nil, false
			}
		} else {
			if absA != 0 && (absA < 1e-2 || absA > 1e2) {
				return nil, nil, false
			}
		}
	}

	rawBuf := cd.Buffer()
	totalElems := kernelNode.Shape.Size()
	perOC := totalElems / outC
	if perOC <= 0 || perOC*outC != totalElems {
		return nil, nil, false
	}

	var foldedWFlat any
	switch dt {
	case dtypes.Float32:
		src := rawBuf.Flat.([]float32)
		dst := make([]float32, totalElems)
		for oc := range outC {
			scale := a[oc]
			base := oc * perOC
			for i := range perOC {
				v := float32(float64(src[base+i]) * scale)
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return nil, nil, false
				}
				dst[base+i] = v
			}
		}
		foldedWFlat = dst
	case dtypes.Float16:
		src := rawBuf.Flat.([]float16.Float16)
		dst := make([]float16.Float16, totalElems)
		for oc := range outC {
			scale := a[oc]
			base := oc * perOC
			for i := range perOC {
				fv := float64(src[base+i].Float32()) * scale
				if math.IsNaN(fv) || math.IsInf(fv, 0) || math.Abs(fv) > 65504 {
					return nil, nil, false
				}
				dst[base+i] = float16.FromFloat32(float32(fv))
			}
		}
		foldedWFlat = dst
	case dtypes.BFloat16:
		src := rawBuf.Flat.([]bfloat16.BFloat16)
		dst := make([]bfloat16.BFloat16, totalElems)
		for oc := range outC {
			scale := a[oc]
			base := oc * perOC
			for i := range perOC {
				fv := float64(src[base+i].Float32()) * scale
				if math.IsNaN(fv) || math.IsInf(fv, 0) {
					return nil, nil, false
				}
				dst[base+i] = bfloat16.FromFloat32(float32(fv))
			}
		}
		foldedWFlat = dst
	default:
		return nil, nil, false
	}

	// Check if folded bias is non-zero and build its flat slice.
	hasNonZeroBias := false
	for _, bv := range b {
		if bv != 0 {
			hasNonZeroBias = true
			break
		}
	}
	var foldedBiasFlat any
	if hasNonZeroBias {
		switch dt {
		case dtypes.Float32:
			dst := make([]float32, outC)
			for oc, bv := range b {
				v := float32(bv)
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return nil, nil, false
				}
				dst[oc] = v
			}
			foldedBiasFlat = dst
		case dtypes.Float16:
			dst := make([]float16.Float16, outC)
			for oc, bv := range b {
				if math.IsNaN(bv) || math.IsInf(bv, 0) || math.Abs(bv) > 65504 {
					return nil, nil, false
				}
				dst[oc] = float16.FromFloat32(float32(bv))
			}
			foldedBiasFlat = dst
		case dtypes.BFloat16:
			dst := make([]bfloat16.BFloat16, outC)
			for oc, bv := range b {
				if math.IsNaN(bv) || math.IsInf(bv, 0) {
					return nil, nil, false
				}
				dst[oc] = bfloat16.FromFloat32(float32(bv))
			}
			foldedBiasFlat = dst
		}
	}

	backend := f.RawBuilder.Backend
	wCD, err := NewConstantData(backend, kernelNode.Shape, foldedWFlat)
	if err != nil {
		return nil, nil, false
	}
	var biasNode *Node
	if hasNonZeroBias {
		biasDims := make([]int, convOutShape.Rank())
		for i := range biasDims {
			biasDims[i] = 1
		}
		biasDims[1] = outC
		biasShape := shapes.Make(dt, biasDims...)
		bCD, err := NewConstantData(backend, biasShape, foldedBiasFlat)
		if err != nil {
			return nil, nil, false
		}
		biasNode = f.NewNode(compute.OpTypeConstant, biasShape)
		biasNode.Data = bCD
	}

	wNode := f.NewNode(compute.OpTypeConstant, kernelNode.Shape.Clone())
	wNode.Data = wCD
	return wNode, biasNode, true
}
