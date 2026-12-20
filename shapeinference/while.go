// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"fmt"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// While validates a While loop's compile-time state shapes and computes the output shapes
// of the While op.
//
// When allowDynamicState is false (static-shape backends), initialStates[i], condParams[i],
// bodyParams[i], and bodyOutputs[i] must all have the exact same compile-time shape
// (shapes.Shape.Equal).
//
// When allowDynamicState is true (backends with DynamicShapesNative), condParams[i] and
// bodyParams[i] must still have the exact same compile-time symbolic shape (same dtype, rank,
// static dims, and dynamic axis names), and any dynamic axis declared on those parameters may
// change its concrete runtime dimension from one iteration to the next. Accordingly,
// initialStates[i] and bodyOutputs[i] only need to match the parameter's dtype, rank, and
// static axes (any static >= 0 or dynamic axis matches a dynamic parameter axis). Dynamic
// axes unchanged across initialStates[i], bodyParams[i], and bodyOutputs[i] preserve their
// axis name on the output; varying dynamic axes receive fresh unique dynamic axis names
// (shared across slots with the same parameter axis name, initial axis, and body output axis).
func While(
	initialStates, condParams, condOutputs, bodyParams, bodyOutputs []shapes.Shape,
	allowDynamicState bool,
) (outputShapes []shapes.Shape, hasVaryingShape bool, err error) {
	n := len(initialStates)
	if n == 0 {
		return nil, false, errors.Errorf("While: requires at least one initial state value")
	}
	if len(condParams) != n {
		return nil, false, errors.Errorf("While: cond must have %d parameters matching initialState, got %d", n, len(condParams))
	}
	if len(bodyParams) != n {
		return nil, false, errors.Errorf("While: body must have %d parameters matching initialState, got %d", n, len(bodyParams))
	}
	if len(condOutputs) != 1 {
		return nil, false, errors.Errorf("While: cond must return exactly one value, got %d", len(condOutputs))
	}
	if !condOutputs[0].IsScalar() || condOutputs[0].DType != dtypes.Bool {
		return nil, false, errors.Errorf("While: cond must return a scalar boolean, got %s", condOutputs[0])
	}
	if len(bodyOutputs) != n {
		return nil, false, errors.Errorf("While: body must return %d values matching initialState, got %d", n, len(bodyOutputs))
	}

	type varyingAxisKey struct {
		paramAxis string
		initDim   int
		initAxis  string
		outDim    int
		outAxis   string
	}
	varyingOutAxes := make(map[varyingAxisKey]string)
	outputShapes = make([]shapes.Shape, n)

	for i := range n {
		initS := initialStates[i]
		condP := condParams[i]
		bodyP := bodyParams[i]
		bodyO := bodyOutputs[i]

		if !allowDynamicState {
			if !condP.Equal(initS) {
				return nil, false, errors.Errorf("While: cond parameter %d shape %s must match initialState shape %s", i, condP, initS)
			}
			if !bodyP.Equal(initS) {
				return nil, false, errors.Errorf("While: body parameter %d shape %s must match initialState shape %s", i, bodyP, initS)
			}
			if !bodyO.Equal(initS) {
				return nil, false, errors.Errorf("While: body output %d shape %s must match initialState shape %s", i, bodyO, initS)
			}
			outputShapes[i] = initS.Clone()
			continue
		}

		if !condP.Equal(bodyP) {
			return nil, false, errors.Errorf("While: cond parameter %d shape %s must match body parameter shape %s", i, condP, bodyP)
		}
		if err := checkLoopStateCompatible(initS, bodyP, fmt.Sprintf("initialState %d", i)); err != nil {
			return nil, false, err
		}
		if err := checkLoopStateCompatible(bodyO, bodyP, fmt.Sprintf("body output %d", i)); err != nil {
			return nil, false, err
		}

		// Fast path: all four shapes are identical (static or invariant dynamic).
		if bodyP.Equal(initS) && bodyO.Equal(initS) {
			outputShapes[i] = initS.Clone()
			continue
		}

		hasVaryingShape = true
		outDims := make([]int, bodyP.Rank())
		var outAxisNames []string
		for d := range bodyP.Rank() {
			pDim := bodyP.Dimensions[d]
			if pDim >= 0 {
				outDims[d] = pDim
				continue
			}
			outDims[d] = shapes.DynamicDim
			if outAxisNames == nil {
				outAxisNames = make([]string, bodyP.Rank())
			}
			pName := bodyP.AxisName(d)
			iDim, iName := initS.Dimensions[d], initS.AxisName(d)
			oDim, oName := bodyO.Dimensions[d], bodyO.AxisName(d)
			if iDim == shapes.DynamicDim && oDim == shapes.DynamicDim && iName != "" && iName == pName && oName == pName {
				// Dynamic axis that is invariant across iterations (e.g. outer batch axis).
				outAxisNames[d] = iName
				continue
			}
			if pName != "" {
				key := varyingAxisKey{
					paramAxis: pName,
					initDim:   iDim,
					initAxis:  iName,
					outDim:    oDim,
					outAxis:   oName,
				}
				name, ok := varyingOutAxes[key]
				if !ok {
					name = shapes.UniqueAxisName("#while_out")
					varyingOutAxes[key] = name
				}
				outAxisNames[d] = name
			} else {
				outAxisNames[d] = shapes.UniqueAxisName("#while_out")
			}
		}
		outputShapes[i] = shapes.Shape{
			DType:      bodyP.DType,
			Dimensions: outDims,
			AxisNames:  outAxisNames,
		}
	}

	return outputShapes, hasVaryingShape, nil
}

func checkLoopStateCompatible(candidate, param shapes.Shape, role string) error {
	if candidate.DType != param.DType {
		return errors.Errorf("While: %s dtype %s must match loop parameter dtype %s", role, candidate.DType, param.DType)
	}
	if candidate.Rank() != param.Rank() {
		return errors.Errorf("While: %s shape %s rank (%d) must match loop parameter shape %s rank (%d)",
			role, candidate, candidate.Rank(), param, param.Rank())
	}
	for d, pDim := range param.Dimensions {
		if pDim >= 0 && candidate.Dimensions[d] != pDim {
			return errors.Errorf("While: %s shape %s axis %d (%d) must match static loop parameter shape %s (%d)",
				role, candidate, d, candidate.Dimensions[d], param, pDim)
		}
	}
	return nil
}
