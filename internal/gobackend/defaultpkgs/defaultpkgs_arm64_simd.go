// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package defaultpkgs

// Imports only for arch ARM64 SIMD

import (
	_ "github.com/gomlx/compute/internal/gobackend/activations/neon"
	_ "github.com/gomlx/compute/internal/gobackend/conv/neon"
	_ "github.com/gomlx/compute/internal/gobackend/dot/matmul/neon"
	_ "github.com/gomlx/compute/internal/gobackend/fusedops/neon"
	_ "github.com/gomlx/compute/internal/gobackend/neon"
	_ "github.com/gomlx/compute/internal/gobackend/ops/neon"
)
