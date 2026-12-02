// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64

#include "textflag.h"

// func CPUPause()
//
// Uses ISB $15 (matching Go's runtime.procyieldAsm in runtime/asm_arm64.s) rather than YIELD:
// on Apple Silicon and many ARM64 cores, YIELD is a 1-cycle NOP, whereas ISB stalls the
// pipeline for ~15-18 ns and throttles speculative loads in a spin-wait loop.
TEXT ·CPUPause(SB), NOSPLIT, $0-0
	ISB	$15
	RET
