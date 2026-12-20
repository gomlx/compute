// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/stretchr/testify/require"
)

func TestWhile(t *testing.T) {
	scalarBool := shapes.Make(dtypes.Bool)
	scalarI64 := shapes.Make(dtypes.Int64)

	t.Run("static_invariant", func(t *testing.T) {
		s := shapes.Make(dtypes.Float32, 2, 3)
		outs, varying, err := While(
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarI64, s},
			false,
		)
		require.NoError(t, err)
		require.False(t, varying)
		require.Len(t, outs, 2)
		require.True(t, outs[1].Equal(s))
	})

	t.Run("dynamic_varying_rejected_when_disallowed", func(t *testing.T) {
		initKV := shapes.Make(dtypes.Float32, 1, 4, 0, 8)
		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, -1, 8}, []string{"", "", "past", ""})
		outKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, -1, 8}, []string{"", "", "past+1", ""})
		_, _, err := While(
			[]shapes.Shape{initKV},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{outKV},
			false,
		)
		require.Error(t, err)
	})

	t.Run("dynamic_varying_and_shared_axes", func(t *testing.T) {
		// Two KV caches sharing "batch" (invariant) and "past" (varying 0 -> past+1),
		// plus an independent history tensor starting at 1 -> hist+1.
		initK := shapes.MakeDynamic(dtypes.Float32, []int{-1, 4, 0, 8}, []string{"batch", "", "", ""})
		initV := shapes.MakeDynamic(dtypes.Float32, []int{-1, 4, 0, 8}, []string{"batch", "", "", ""})
		initHist := shapes.MakeDynamic(dtypes.Int64, []int{-1, 1}, []string{"batch", ""})

		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{-1, 4, -1, 8}, []string{"batch", "", "past", ""})
		paramHist := shapes.MakeDynamic(dtypes.Int64, []int{-1, -1}, []string{"batch", "hist"})

		outKV := shapes.MakeDynamic(dtypes.Float32, []int{-1, 4, -1, 8}, []string{"batch", "", "past+1", ""})
		outHist := shapes.MakeDynamic(dtypes.Int64, []int{-1, -1}, []string{"batch", "hist+1"})

		outs, varying, err := While(
			[]shapes.Shape{initK, initV, initHist},
			[]shapes.Shape{paramKV, paramKV, paramHist},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV, paramKV, paramHist},
			[]shapes.Shape{outKV, outKV, outHist},
			true,
		)
		require.NoError(t, err)
		require.True(t, varying)
		require.Len(t, outs, 3)

		// Batch axis preserved on all outputs.
		require.Equal(t, "batch", outs[0].AxisName(0))
		require.Equal(t, "batch", outs[1].AxisName(0))
		require.Equal(t, "batch", outs[2].AxisName(0))

		// Static dims preserved.
		require.Equal(t, []int{-1, 4, -1, 8}, outs[0].Dimensions)
		require.Equal(t, []int{-1, -1}, outs[2].Dimensions)

		// Varying axis gets fresh unique names, shared between K and V, distinct from param "past" and from hist.
		kvOutAxis := outs[0].AxisName(2)
		require.NotEmpty(t, kvOutAxis)
		require.NotEqual(t, "past", kvOutAxis)
		require.Equal(t, kvOutAxis, outs[1].AxisName(2))

		histOutAxis := outs[2].AxisName(1)
		require.NotEmpty(t, histOutAxis)
		require.NotEqual(t, "hist", histOutAxis)
		require.NotEqual(t, kvOutAxis, histOutAxis)
	})

	t.Run("static_axis_mismatch_rejected", func(t *testing.T) {
		initKV := shapes.Make(dtypes.Float32, 1, 4, 0, 8)
		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, -1, 8}, []string{"", "", "past", ""})
		badOutKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 5, -1, 8}, []string{"", "", "past+1", ""})
		_, _, err := While(
			[]shapes.Shape{initKV},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{badOutKV},
			true,
		)
		require.Error(t, err)
	})
}
