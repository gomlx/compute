// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import "slices"

// LinearAttentionScalarTileFn executes seqLen recurrent steps on a contiguous [headKDim, tileV]
// float32 state tile using lazy scalar decay scaling (covering Simple Linear Attention,
// Mamba-2/SSD, DeltaNet, and Gated DeltaNet).
//
// Inputs:
//   - state:   [headKDim * tileV] float32 (updated in-place, row-major with tileV stride)
//   - q:       [seqLen * headKDim] float32 (pre-normalized & pre-scaled, contiguous per step)
//   - k:       [seqLen * headKDim] float32 (pre-normalized, contiguous per step)
//   - v:       [seqLen * tileV] float32 (contiguous per step, zero-padded past valid columns)
//   - out:     [seqLen * tileV] float32 (contiguous per step, output for this tile)
//   - alpha:   [seqLen] float32 (active lazy state scale per step)
//   - scale:   [seqLen] float32 (beta[t]/alpha[t] when hasBeta, else 1/alpha[t])
//   - rescale: [seqLen] float32 (state multiplier when action[t] == 1)
//   - action:  [seqLen] uint8 (0 = none, 1 = state *= rescale[t], 2 = clear state to 0)
//   - seqLen, headKDim, tileV: dimensions
//   - hasBeta: true for delta rule, false for associative write
//
// Returns true if executed, false to fall back to lower-priority or generic kernels.
type LinearAttentionScalarTileFn func(
	state, q, k, v, out []float32,
	alpha, scale, rescale []float32,
	action []uint8,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) bool

// LinearAttentionChannelTileFn executes seqLen recurrent steps on a contiguous [headKDim, tileV]
// float32 state tile with per-key-channel decay (covering GLA and KDA).
//
// Inputs:
//   - state: [headKDim * tileV] float32 (updated in-place)
//   - q:     [seqLen * headKDim] float32 (pre-normalized & pre-scaled)
//   - k:     [seqLen * headKDim] float32 (pre-normalized)
//   - dec:   [seqLen * headKDim] float32 (exp(logDecay[t, i]))
//   - kd:    [seqLen * headKDim] float32 (k[t, i] * dec[t, i], used when hasBeta)
//   - v:     [seqLen * tileV] float32
//   - out:   [seqLen * tileV] float32
//   - beta:  [seqLen] float32 (nil when !hasBeta)
//   - seqLen, headKDim, tileV: dimensions
//   - hasBeta: true for KDA, false for GLA
//
// Returns true if executed, false to fall back to lower-priority or generic kernels.
type LinearAttentionChannelTileFn func(
	state, q, k, dec, kd, v, out, beta []float32,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) bool

// LinearAttentionArchKernels bundles architecture-specific tile kernels and their
// preferred column tile widths for FusedLinearAttention.
type LinearAttentionArchKernels struct {
	// PreferredTileV is the primary column tile width (e.g. 32 for AVX-512, 16 for AVX2/NEON).
	PreferredTileV int
	// SmallTileV is an optional smaller column tile width for small headVDim or remainder tiles
	// (e.g. 16 for AVX-512, 8 for AVX2/NEON). If <= 0, PreferredTileV is used for all tiles.
	SmallTileV int
	ScalarTile LinearAttentionScalarTileFn
	ChannelTile LinearAttentionChannelTileFn
}

type linearAttentionArchEntry struct {
	priority RegisterPriority
	kernels  LinearAttentionArchKernels
}

var (
	linearAttentionArchEntries []linearAttentionArchEntry
	linearAttentionArchKernels LinearAttentionArchKernels
)

// SetLinearAttentionArchKernels registers architecture-specific FusedLinearAttention tile kernels
// with a priority. Higher-priority registrations take precedence; if a higher-priority kernel
// returns false, lower-priority kernels are tried in descending priority order.
func SetLinearAttentionArchKernels(priority RegisterPriority, kernels LinearAttentionArchKernels) {
	if priority < 0 {
		return
	}
	idx := 0
	for idx < len(linearAttentionArchEntries) && linearAttentionArchEntries[idx].priority > priority {
		idx++
	}
	if idx < len(linearAttentionArchEntries) && linearAttentionArchEntries[idx].priority == priority {
		linearAttentionArchEntries[idx].kernels = kernels
	} else {
		linearAttentionArchEntries = slices.Insert(linearAttentionArchEntries, idx, linearAttentionArchEntry{
			priority: priority,
			kernels:  kernels,
		})
	}
	rebuildLinearAttentionArchKernels()
}

func rebuildLinearAttentionArchKernels() {
	if len(linearAttentionArchEntries) == 0 {
		linearAttentionArchKernels = LinearAttentionArchKernels{}
		return
	}
	top := linearAttentionArchEntries[0].kernels
	if len(linearAttentionArchEntries) == 1 {
		linearAttentionArchKernels = top
		return
	}
	entries := slices.Clone(linearAttentionArchEntries)
	linearAttentionArchKernels = LinearAttentionArchKernels{
		PreferredTileV: top.PreferredTileV,
		SmallTileV:     top.SmallTileV,
		ScalarTile: func(
			state, q, k, v, out []float32,
			alpha, scale, rescale []float32,
			action []uint8,
			seqLen, headKDim, tileV int,
			hasBeta bool,
		) bool {
			for _, e := range entries {
				if e.kernels.ScalarTile != nil && e.kernels.ScalarTile(
					state, q, k, v, out, alpha, scale, rescale, action,
					seqLen, headKDim, tileV, hasBeta,
				) {
					return true
				}
			}
			return false
		},
		ChannelTile: func(
			state, q, k, dec, kd, v, out, beta []float32,
			seqLen, headKDim, tileV int,
			hasBeta bool,
		) bool {
			for _, e := range entries {
				if e.kernels.ChannelTile != nil && e.kernels.ChannelTile(
					state, q, k, dec, kd, v, out, beta,
					seqLen, headKDim, tileV, hasBeta,
				) {
					return true
				}
			}
			return false
		},
	}
}

// GetLinearAttentionArchKernels returns the active architecture-specific FusedLinearAttention kernels.
func GetLinearAttentionArchKernels() LinearAttentionArchKernels {
	return linearAttentionArchKernels
}
