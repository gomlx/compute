// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build darwin

package gobackend

import (
	"runtime"
	"strings"
	"syscall"
)

// detectCPUModel returns the CPU brand string via macOS sysctl.
func detectCPUModel() string {
	if s, err := syscall.Sysctl("machdep.cpu.brand_string"); err == nil {
		if s = strings.TrimSpace(strings.TrimRight(s, "\x00")); s != "" {
			return s
		}
	}
	return runtime.GOOS + "/" + runtime.GOARCH
}

// detectTotalLastLevelCacheBytes queries macOS sysctl for L3 (Intel) or summed
// perflevel L2 cache sizes (Apple Silicon). Returns 0 if unavailable.
func detectTotalLastLevelCacheBytes() int64 {
	if l3, err := syscall.SysctlUint32("hw.l3cachesize"); err == nil && l3 > 0 {
		return int64(l3)
	}
	var total int64
	if l2p0, err := syscall.SysctlUint32("hw.perflevel0.l2cachesize"); err == nil && l2p0 > 0 {
		total += int64(l2p0)
	}
	if l2p1, err := syscall.SysctlUint32("hw.perflevel1.l2cachesize"); err == nil && l2p1 > 0 {
		total += int64(l2p1)
	}
	if total > 0 {
		return total
	}
	if l2, err := syscall.SysctlUint32("hw.l2cachesize"); err == nil && l2 > 0 {
		return int64(l2)
	}
	return 0
}
