// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func linAttnDimCompatible(a, b int) bool {
	return a == shapes.DynamicDim || b == shapes.DynamicDim || a == b
}

// FusedLinearAttention validates inputs and infers the output and optional finalState shapes
// for FusedLinearAttention.
//
// Optional inputs (logDecay, beta, initialState) should be passed as shapes.Invalid() when nil.
// When returnFinalState is false, finalStateShape is shapes.Invalid().
func FusedLinearAttention(
	query, key, value shapes.Shape,
	axesLayout compute.AttentionAxesLayout,
	logDecay, beta, initialState shapes.Shape,
	returnFinalState bool,
) (outShape, finalStateShape shapes.Shape, err error) {
	if !query.Ok() || !key.Ok() || !value.Ok() {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: query, key, and value must be valid shapes")
	}
	if !query.DType.IsFloat() || key.DType != query.DType || value.DType != query.DType {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: query (%s), key (%s), and value (%s) must have matching floating-point dtype",
			query.DType, key.DType, value.DType)
	}
	if query.Rank() != 4 || key.Rank() != 4 || value.Rank() != 4 {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: query (%s), key (%s), and value (%s) must all be rank-4 tensors",
			query, key, value)
	}
	if axesLayout != compute.AttentionAxesLayoutBSHD && axesLayout != compute.AttentionAxesLayoutBHSD {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: unsupported axesLayout %v", axesLayout)
	}

	seqAxis := axesLayout.SeqAxis()
	headsAxis := axesLayout.HeadsAxis()

	batchDim := query.Dimensions[0]
	seqDim := query.Dimensions[seqAxis]
	numKHeads := query.Dimensions[headsAxis]
	headKDim := query.Dimensions[3]

	if !linAttnDimCompatible(batchDim, key.Dimensions[0]) || !linAttnDimCompatible(batchDim, value.Dimensions[0]) {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: batch dimensions mismatch: query=%s, key=%s, value=%s", query, key, value)
	}
	if !linAttnDimCompatible(seqDim, key.Dimensions[seqAxis]) || !linAttnDimCompatible(seqDim, value.Dimensions[seqAxis]) {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: sequence dimensions mismatch: query=%s, key=%s, value=%s", query, key, value)
	}
	if numKHeads <= 0 || key.Dimensions[headsAxis] != numKHeads {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: query (%s) and key (%s) must have identical positive static numKHeads", query, key)
	}
	if headKDim <= 0 || key.Dimensions[3] != headKDim {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: query (%s) and key (%s) must have identical positive static headKDim", query, key)
	}
	numVHeads := value.Dimensions[headsAxis]
	headVDim := value.Dimensions[3]
	if numVHeads <= 0 || numVHeads%numKHeads != 0 {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: numVHeads (%d) must be a positive multiple of numKHeads (%d)", numVHeads, numKHeads)
	}
	if headVDim <= 0 {
		return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
			"FusedLinearAttention: headVDim (%d) must be positive and static", headVDim)
	}

	// Validate optional LogDecay: [B, S, numVHeads] / [B, S, numVHeads, headKDim] (BSHD)
	// or [B, numVHeads, S] / [B, numVHeads, S, headKDim] (BHSD).
	if logDecay.Ok() {
		if !logDecay.DType.IsFloat() {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: LogDecay must be floating-point, got %s", logDecay.DType)
		}
		if logDecay.Rank() != 3 && logDecay.Rank() != 4 {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: LogDecay must be rank 3 or 4, got %s", logDecay)
		}
		if !linAttnDimCompatible(logDecay.Dimensions[0], batchDim) ||
			!linAttnDimCompatible(logDecay.Dimensions[seqAxis], seqDim) ||
			logDecay.Dimensions[headsAxis] != numVHeads {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
				"FusedLinearAttention: LogDecay shape %s incompatible with value shape %s (layout=%v)", logDecay, value, axesLayout)
		}
		if logDecay.Rank() == 4 && logDecay.Dimensions[3] != headKDim {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
				"FusedLinearAttention: channel-wise LogDecay last dim %d != headKDim %d", logDecay.Dimensions[3], headKDim)
		}
	}

	// Validate optional Beta: [B, S, numVHeads] (BSHD) or [B, numVHeads, S] (BHSD).
	if beta.Ok() {
		if !beta.DType.IsFloat() {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: Beta must be floating-point, got %s", beta.DType)
		}
		if beta.Rank() != 3 {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: Beta must be rank 3, got %s", beta)
		}
		if !linAttnDimCompatible(beta.Dimensions[0], batchDim) ||
			!linAttnDimCompatible(beta.Dimensions[seqAxis], seqDim) ||
			beta.Dimensions[headsAxis] != numVHeads {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
				"FusedLinearAttention: Beta shape %s incompatible with value shape %s (layout=%v)", beta, value, axesLayout)
		}
	}

	// Validate optional InitialState: [B, numVHeads, headKDim, headVDim].
	if initialState.Ok() {
		if !initialState.DType.IsFloat() {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf("FusedLinearAttention: InitialState must be floating-point, got %s", initialState.DType)
		}
		if initialState.Rank() != 4 ||
			!linAttnDimCompatible(initialState.Dimensions[0], batchDim) ||
			initialState.Dimensions[1] != numVHeads ||
			initialState.Dimensions[2] != headKDim ||
			initialState.Dimensions[3] != headVDim {
			return shapes.Invalid(), shapes.Invalid(), errors.Errorf(
				"FusedLinearAttention: InitialState shape %s incompatible with expected [B=%d, H=%d, Dk=%d, Dv=%d]",
				initialState, batchDim, numVHeads, headKDim, headVDim)
		}
	}

	outShape = value.Clone()
	finalStateShape = shapes.Invalid()
	if returnFinalState {
		stateDType := dtypes.Float32
		if query.DType == dtypes.Float64 {
			stateDType = dtypes.Float64
		}
		stateDims := []int{value.Dimensions[0], numVHeads, headKDim, headVDim}
		if stateDims[0] == shapes.DynamicDim {
			bName := value.AxisName(0)
			if bName == "" {
				bName = query.AxisName(0)
			}
			finalStateShape = shapes.MakeDynamic(stateDType, stateDims, []string{bName, "", "", ""})
		} else {
			finalStateShape = shapes.Make(stateDType, stateDims...)
		}
	}
	return outShape, finalStateShape, nil
}
