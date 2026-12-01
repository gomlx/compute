// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func ropeDimCompatible(cosDim, xDim int) bool {
	if cosDim == 1 || cosDim == shapes.DynamicDim || xDim == shapes.DynamicDim {
		return true
	}
	return cosDim == xDim
}

// FusedRoPE validates inputs and infers the output shape of FusedRoPE.
//
// Supported cos/sin shapes (with last axis rotaryHalfDim > 0):
//   - 2D: [seqLen, rotaryHalfDim] (broadcast across all non-seq, non-feature axes)
//   - (seqAxis+2)D: [b_0, ..., b_{seqAxis-1}, seqLen, rotaryHalfDim] (batched positions)
//   - Full rank (x.Rank()): [d_0, ..., d_{rank-2}, rotaryHalfDim] (size-1 broadcast axes allowed)
//
// Output shape is identical to xShape.
func FusedRoPE(xShape, cosShape, sinShape shapes.Shape, config compute.FusedRoPEConfig) (shapes.Shape, error) {
	if !xShape.DType.IsFloat() {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: x must have floating-point dtype, got %s", xShape.DType)
	}
	rank := xShape.Rank()
	if rank < 2 {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: x must have rank >= 2, got shape %s", xShape)
	}

	seqAxis := config.SeqAxis
	if seqAxis < 0 {
		seqAxis += rank
	}
	if seqAxis < 0 || seqAxis >= rank-1 {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: SeqAxis %d (normalized %d) out of valid range [0, %d) for shape %s",
			config.SeqAxis, seqAxis, rank-1, xShape)
	}

	if cosShape.DType != sinShape.DType || !slices.Equal(cosShape.Dimensions, sinShape.Dimensions) {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: cos shape %s and sin shape %s must match", cosShape, sinShape)
	}
	validCosDType := cosShape.DType == xShape.DType || (xShape.DType.IsHalfPrecision() && cosShape.DType == dtypes.Float32)
	if !validCosDType {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: cos/sin dtype %s incompatible with x dtype %s (must match x, or Float32 for half-precision x)",
			cosShape.DType, xShape.DType)
	}

	cosRank := cosShape.Rank()
	if cosRank < 2 || cosRank > rank {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: cos/sin rank %d must be 2, %d (seqAxis+2), or %d (x.Rank()) for x shape %s",
			cosRank, seqAxis+2, rank, xShape)
	}

	rotaryHalfDim := cosShape.Dimensions[cosRank-1]
	if rotaryHalfDim == shapes.DynamicDim || rotaryHalfDim <= 0 {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: cos/sin last dimension (rotaryHalfDim) must be positive and static, got %d in %s",
			rotaryHalfDim, cosShape)
	}
	if config.DimStart < 0 {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: DimStart must be >= 0, got %d", config.DimStart)
	}
	headDim := xShape.Dimensions[rank-1]
	if headDim != shapes.DynamicDim && config.DimStart+2*rotaryHalfDim > headDim {
		return shapes.Invalid(), errors.Errorf("FusedRoPE: DimStart(%d) + 2*rotaryHalfDim(%d) = %d exceeds headDim %d of x shape %s",
			config.DimStart, rotaryHalfDim, config.DimStart+2*rotaryHalfDim, headDim, xShape)
	}

	switch {
	case cosRank == 2:
		if !ropeDimCompatible(cosShape.Dimensions[0], xShape.Dimensions[seqAxis]) {
			return shapes.Invalid(), errors.Errorf("FusedRoPE: 2D cos/sin seq dim %d incompatible with x seq dim %d (axis %d) of %s",
				cosShape.Dimensions[0], xShape.Dimensions[seqAxis], seqAxis, xShape)
		}
	case cosRank == seqAxis+2:
		for d := range seqAxis + 1 {
			if !ropeDimCompatible(cosShape.Dimensions[d], xShape.Dimensions[d]) {
				return shapes.Invalid(), errors.Errorf("FusedRoPE: cos/sin dim[%d]=%d incompatible with x dim[%d]=%d in %s",
					d, cosShape.Dimensions[d], d, xShape.Dimensions[d], xShape)
			}
		}
	case cosRank == rank:
		for d := range rank - 1 {
			if !ropeDimCompatible(cosShape.Dimensions[d], xShape.Dimensions[d]) {
				return shapes.Invalid(), errors.Errorf("FusedRoPE: cos/sin dim[%d]=%d incompatible with x dim[%d]=%d in %s",
					d, cosShape.Dimensions[d], d, xShape.Dimensions[d], xShape)
			}
		}
	default:
		return shapes.Invalid(), errors.Errorf("FusedRoPE: unsupported cos/sin rank %d for x shape %s with SeqAxis=%d (expected 2, %d, or %d)",
			cosRank, xShape, seqAxis, seqAxis+2, rank)
	}

	return xShape.Clone(), nil
}
