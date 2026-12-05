// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !linux && !darwin

package gobackend

import "runtime"

func detectCPUModel() string {
	return runtime.GOOS + "/" + runtime.GOARCH
}

func detectTotalLastLevelCacheBytes() int64 {
	return 0
}
