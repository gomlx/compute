// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/simdarch"
)

func init() {
	if simdarch.IsNEONAllowed {
		if !simdarch.IsSMEAllowed {
			registerConv1x1DirectNEON()
		}
		registerNCHWcNEON()
		gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityNEON, execConvGeneralNEON)
	}
	if simdarch.IsSMEAllowed {
		registerNCHWcSME()
		gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PrioritySME, execConvGeneralSME)
	}
}
