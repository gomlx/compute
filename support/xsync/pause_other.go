// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !amd64 && !arm64

package xsync

import "runtime"

const (
	// DefaultSpinEnabled reports whether adaptive spin-waiting is recommended by default on
	// this architecture. Disabled by default on architectures without a dedicated hardware
	// spin-wait instruction.
	DefaultSpinEnabled = false

	// DefaultSpinPauseIters is 0 on architectures without a hardware PAUSE/ISB stub so
	// spin-wait loops skip tight spinning and go directly to cooperative yielding.
	DefaultSpinPauseIters = 0

	// DefaultSpinYieldIters is the default number of cooperative runtime.Gosched() iterations
	// executed before parking at 0% CPU.
	DefaultSpinYieldIters = 8
)

// CPUPause yields the Go processor cooperatively on architectures without a PAUSE/ISB stub.
func CPUPause() {
	runtime.Gosched()
}
