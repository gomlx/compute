// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"slices"
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestWhile(t *testing.T) {
	scalarBool := shapes.Make(dtypes.Bool)
	scalarI64 := shapes.Make(dtypes.Int64)

	t.Run("StaticInvariant", func(t *testing.T) {
		s := shapes.Make(dtypes.Float32, 2, 3)
		outs, varying, err := While(
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{scalarI64, s},
			[]shapes.Shape{scalarI64, s},
			false,
		)
		if err != nil {
			t.Fatalf("While failed: %+v", err)
		}
		if varying {
			t.Fatalf("expected hasVaryingShape=false, got true")
		}
		if len(outs) != 2 {
			t.Fatalf("expected 2 output shapes, got %d", len(outs))
		}
		if !outs[1].Equal(s) {
			t.Fatalf("expected output[1] shape %s, got %s", s, outs[1])
		}
	})

	t.Run("DynamicVaryingRejectedWhenDisallowed", func(t *testing.T) {
		initKV := shapes.Make(dtypes.Float32, 1, 4, 0, 8)
		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, shapes.DynamicDim, 8}, []string{"", "", "past", ""})
		outKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, shapes.DynamicDim, 8}, []string{"", "", "past+1", ""})
		_, _, err := While(
			[]shapes.Shape{initKV},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{outKV},
			false,
		)
		if err == nil {
			t.Fatalf("expected error when allowDynamicState=false for varying state shapes, got nil")
		}
	})

	t.Run("DynamicVaryingAndSharedAxes", func(t *testing.T) {
		// Two KV caches sharing "batch" (invariant) and "past" (varying 0 -> past+1),
		// plus an independent history tensor starting at 1 -> hist+1.
		initK := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 4, 0, 8}, []string{"batch", "", "", ""})
		initV := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 4, 0, 8}, []string{"batch", "", "", ""})
		initHist := shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim, 1}, []string{"batch", ""})

		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 4, shapes.DynamicDim, 8}, []string{"batch", "", "past", ""})
		paramHist := shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim, shapes.DynamicDim}, []string{"batch", "hist"})

		outKV := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 4, shapes.DynamicDim, 8}, []string{"batch", "", "past+1", ""})
		outHist := shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim, shapes.DynamicDim}, []string{"batch", "hist+1"})

		outs, varying, err := While(
			[]shapes.Shape{initK, initV, initHist},
			[]shapes.Shape{paramKV, paramKV, paramHist},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV, paramKV, paramHist},
			[]shapes.Shape{outKV, outKV, outHist},
			true,
		)
		if err != nil {
			t.Fatalf("While failed: %+v", err)
		}
		if !varying {
			t.Fatalf("expected hasVaryingShape=true, got false")
		}
		if len(outs) != 3 {
			t.Fatalf("expected 3 output shapes, got %d", len(outs))
		}

		// Batch axis preserved on all outputs.
		for i, out := range outs {
			if got := out.AxisName(0); got != "batch" {
				t.Fatalf("output[%d] axis 0 name = %q, want %q", i, got, "batch")
			}
		}

		// Static dims preserved.
		wantKVDims := []int{shapes.DynamicDim, 4, shapes.DynamicDim, 8}
		if !slices.Equal(outs[0].Dimensions, wantKVDims) {
			t.Fatalf("output[0] dimensions = %v, want %v", outs[0].Dimensions, wantKVDims)
		}
		wantHistDims := []int{shapes.DynamicDim, shapes.DynamicDim}
		if !slices.Equal(outs[2].Dimensions, wantHistDims) {
			t.Fatalf("output[2] dimensions = %v, want %v", outs[2].Dimensions, wantHistDims)
		}

		// Varying axis gets fresh unique names, shared between K and V, distinct from param "past" and from hist.
		kvOutAxis := outs[0].AxisName(2)
		if !shapes.IsGeneratedAxisName(kvOutAxis) || kvOutAxis == "past" {
			t.Fatalf("expected fresh generated axis name for KV output axis 2, got %q", kvOutAxis)
		}
		if got := outs[1].AxisName(2); got != kvOutAxis {
			t.Fatalf("expected K and V outputs to share varying axis name %q, got %q", kvOutAxis, got)
		}

		histOutAxis := outs[2].AxisName(1)
		if !shapes.IsGeneratedAxisName(histOutAxis) || histOutAxis == "hist" {
			t.Fatalf("expected fresh generated axis name for hist output axis 1, got %q", histOutAxis)
		}
		if histOutAxis == kvOutAxis {
			t.Fatalf("expected distinct varying axis names for KV and hist, both got %q", kvOutAxis)
		}
	})

	t.Run("StaticAxisMismatchRejected", func(t *testing.T) {
		initKV := shapes.Make(dtypes.Float32, 1, 4, 0, 8)
		paramKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 4, shapes.DynamicDim, 8}, []string{"", "", "past", ""})
		badOutKV := shapes.MakeDynamic(dtypes.Float32, []int{1, 5, shapes.DynamicDim, 8}, []string{"", "", "past+1", ""})
		_, _, err := While(
			[]shapes.Shape{initKV},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{scalarBool},
			[]shapes.Shape{paramKV},
			[]shapes.Shape{badOutKV},
			true,
		)
		if err == nil {
			t.Fatalf("expected error on static axis mismatch, got nil")
		}
	})
}
