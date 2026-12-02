// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64

#include "textflag.h"

// func CPUPause()
TEXT ·CPUPause(SB), NOSPLIT, $0-0
	PAUSE
	RET
