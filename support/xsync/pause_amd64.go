// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64

package xsync

const (
	// DefaultSpinEnabled reports whether adaptive spin-waiting is recommended by default on
	// this architecture. Enabled on amd64 where homogeneous cores and hardware PAUSE make
	// tight spinning a consistent win on parallel fan-out workloads.
	DefaultSpinEnabled = true

	// DefaultSpinPauseIters is the default number of tight PAUSE iterations (~5-8 ns each on
	// Zen 5, ~40-60 µs total) performed while polling before yielding.
	DefaultSpinPauseIters = 8000

	// DefaultSpinYieldIters is the default number of cooperative runtime.Gosched() iterations
	// executed after tight spinning expires and before parking at 0% CPU.
	DefaultSpinYieldIters = 4
)

// CPUPause executes the x86 PAUSE instruction, hinting to the CPU that the thread is in a
// spin-wait loop. This avoids memory-order pipeline flushes when the watched atomic changes,
// reduces power consumption, and yields execution resources to any SMT sibling thread.
//
//go:noescape
func CPUPause()
