// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestFusedRoPE(t *testing.T) {
	t.Run("ValidCases", func(t *testing.T) {
		cases := []struct {
			name string
			x    shapes.Shape
			cos  shapes.Shape
			cfg  compute.FusedRoPEConfig
		}{
			{
				name: "BSHD_2D_BF16",
				x:    shapes.Make(dtypes.BFloat16, 4, 32, 8, 256),
				cos:  shapes.Make(dtypes.BFloat16, 32, 128),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "BSHD_2D_BF16_F32Tables",
				x:    shapes.Make(dtypes.BFloat16, 4, 32, 8, 256),
				cos:  shapes.Make(dtypes.Float32, 32, 128),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "BHSD_NegativeSeqAxis_F16",
				x:    shapes.Make(dtypes.Float16, 2, 8, 16, 64),
				cos:  shapes.Make(dtypes.Float16, 16, 32),
				cfg:  compute.FusedRoPEConfig{SeqAxis: -2, Interleaved: true},
			},
			{
				name: "BatchedPositions_BSHD",
				x:    shapes.Make(dtypes.Float32, 4, 32, 8, 128),
				cos:  shapes.Make(dtypes.Float32, 4, 32, 64),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "FullRankBroadcast_BSHD",
				x:    shapes.Make(dtypes.Float32, 4, 32, 8, 128),
				cos:  shapes.Make(dtypes.Float32, 1, 32, 1, 64),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "PartialRoPE_DimStart",
				x:    shapes.Make(dtypes.Float64, 2, 16, 4, 128),
				cos:  shapes.Make(dtypes.Float64, 16, 16),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1, DimStart: 32, Inverse: true},
			},
			{
				name: "DynamicBatchAndSeq",
				x:    shapes.MakeDynamic(dtypes.BFloat16, []int{shapes.DynamicDim, shapes.DynamicDim, 8, 256}, []string{"B", "S", "", ""}),
				cos:  shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 128}, []string{"S", ""}),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := FusedRoPE(tc.x, tc.cos, tc.cos, tc.cfg)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if !got.Equal(tc.x) {
					t.Errorf("got shape %s, want %s", got, tc.x)
				}
			})
		}
	})

	t.Run("ErrorCases", func(t *testing.T) {
		cases := []struct {
			name string
			x    shapes.Shape
			cos  shapes.Shape
			sin  shapes.Shape
			cfg  compute.FusedRoPEConfig
		}{
			{
				name: "NonFloat",
				x:    shapes.Make(dtypes.Int32, 4, 8),
				cos:  shapes.Make(dtypes.Int32, 4, 4),
				sin:  shapes.Make(dtypes.Int32, 4, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 0},
			},
			{
				name: "SeqAxisIsLast",
				x:    shapes.Make(dtypes.Float32, 4, 8),
				cos:  shapes.Make(dtypes.Float32, 4, 4),
				sin:  shapes.Make(dtypes.Float32, 4, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: -1},
			},
			{
				name: "CosSinMismatch",
				x:    shapes.Make(dtypes.Float32, 2, 4, 8),
				cos:  shapes.Make(dtypes.Float32, 4, 4),
				sin:  shapes.Make(dtypes.Float32, 3, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "ExceedsHeadDim",
				x:    shapes.Make(dtypes.Float32, 2, 4, 8),
				cos:  shapes.Make(dtypes.Float32, 4, 4),
				sin:  shapes.Make(dtypes.Float32, 4, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1, DimStart: 2},
			},
			{
				name: "SeqDimMismatch",
				x:    shapes.Make(dtypes.Float32, 2, 4, 8),
				cos:  shapes.Make(dtypes.Float32, 5, 4),
				sin:  shapes.Make(dtypes.Float32, 5, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
			{
				name: "IncompatibleDType",
				x:    shapes.Make(dtypes.Float64, 2, 4, 8),
				cos:  shapes.Make(dtypes.Float32, 4, 4),
				sin:  shapes.Make(dtypes.Float32, 4, 4),
				cfg:  compute.FusedRoPEConfig{SeqAxis: 1},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := FusedRoPE(tc.x, tc.cos, tc.sin, tc.cfg); err == nil {
					t.Errorf("expected error for %s, got nil", tc.name)
				}
			})
		}
	})
}
