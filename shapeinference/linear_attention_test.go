// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestFusedLinearAttention(t *testing.T) {
	t.Run("BSHD_GatedDeltaNet_GVA_WithState", func(t *testing.T) {
		q := shapes.Make(dtypes.BFloat16, 2, 16, 4, 64)
		k := shapes.Make(dtypes.BFloat16, 2, 16, 4, 64)
		v := shapes.Make(dtypes.BFloat16, 2, 16, 8, 128)
		g := shapes.Make(dtypes.Float32, 2, 16, 8)
		beta := shapes.Make(dtypes.Float32, 2, 16, 8)
		initSt := shapes.Make(dtypes.Float32, 2, 8, 64, 128)

		out, st, err := FusedLinearAttention(q, k, v, compute.AttentionAxesLayoutBSHD, g, beta, initSt, true)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !out.Equal(v) {
			t.Errorf("out = %s, want %s", out, v)
		}
		wantSt := shapes.Make(dtypes.Float32, 2, 8, 64, 128)
		if !st.Equal(wantSt) {
			t.Errorf("finalState = %s, want %s", st, wantSt)
		}
	})

	t.Run("BHSD_KDA_NoReturnState_Float64", func(t *testing.T) {
		q := shapes.Make(dtypes.Float64, 1, 4, 32, 16)
		k := shapes.Make(dtypes.Float64, 1, 4, 32, 16)
		v := shapes.Make(dtypes.Float64, 1, 4, 32, 16)
		g := shapes.Make(dtypes.Float64, 1, 4, 32, 16)

		out, st, err := FusedLinearAttention(q, k, v, compute.AttentionAxesLayoutBHSD, g, shapes.Invalid(), shapes.Invalid(), false)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !out.Equal(v) {
			t.Errorf("out = %s, want %s", out, v)
		}
		if st.Ok() {
			t.Errorf("expected invalid finalState when returnFinalState=false, got %s", st)
		}
	})

	t.Run("DynamicBatchAndSeq", func(t *testing.T) {
		q := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 2, 32}, []string{"B", "S", "", ""})
		k := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 2, 32}, []string{"B", "S", "", ""})
		v := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 4, 32}, []string{"B", "S", "", ""})
		g := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 4}, []string{"B", "S", ""})

		out, st, err := FusedLinearAttention(q, k, v, compute.AttentionAxesLayoutBSHD, g, shapes.Invalid(), shapes.Invalid(), true)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !out.Equal(v) {
			t.Errorf("out = %s, want %s", out, v)
		}
		wantSt := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 4, 32, 32}, []string{"B", "", "", ""})
		if !st.Equal(wantSt) {
			t.Errorf("finalState = %s, want %s", st, wantSt)
		}
	})

	t.Run("Errors", func(t *testing.T) {
		q := shapes.Make(dtypes.Float32, 1, 8, 3, 16)
		k := shapes.Make(dtypes.Float32, 1, 8, 3, 16)
		vBadHeads := shapes.Make(dtypes.Float32, 1, 8, 4, 16)
		if _, _, err := FusedLinearAttention(q, k, vBadHeads, compute.AttentionAxesLayoutBSHD, shapes.Invalid(), shapes.Invalid(), shapes.Invalid(), false); err == nil {
			t.Errorf("expected error for non-divisible numVHeads")
		}
		vGood := shapes.Make(dtypes.Float32, 1, 8, 6, 16)
		badBeta := shapes.Make(dtypes.Float32, 1, 8, 3)
		if _, _, err := FusedLinearAttention(q, k, vGood, compute.AttentionAxesLayoutBSHD, shapes.Invalid(), badBeta, shapes.Invalid(), false); err == nil {
			t.Errorf("expected error for beta head count mismatch")
		}
	})
}
