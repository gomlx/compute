// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64

package xsync

const (
	// DefaultSpinEnabled reports whether adaptive spin-waiting is recommended by default on
	// this architecture. Disabled by default on arm64 because on heterogeneous Apple Silicon
	// (P+E cores + shared SME clusters), spinning helpers keep E-cores awake, draw SoC power
	// headroom away from SME/P-cores, and regressed end-to-end LLM generation by 1-7% on M6.
	DefaultSpinEnabled = false

	// DefaultSpinPauseIters is the default number of tight ISB iterations (~15-18 ns each on
	// Apple Silicon / ARM64, ~40-45 µs total) performed when spin-waiting is enabled.
	DefaultSpinPauseIters = 2500

	// DefaultSpinYieldIters is the default number of cooperative runtime.Gosched() iterations
	// executed after tight spinning expires and before parking at 0% CPU.
	DefaultSpinYieldIters = 4
)

// CPUPause executes ARM64 ISB $15 (~15-18 ns, matching Go's runtime.procyieldAsm), throttling
// speculative loads in a spin-wait loop without hammering cache coherency.
//
//go:noescape
func CPUPause()
