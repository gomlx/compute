// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux

package gobackend

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// detectCPUModel returns the CPU brand/model name from /proc/cpuinfo on Linux.
func detectCPUModel() string {
	data, err := os.ReadFile("/proc/cpuinfo")
	if err == nil {
		for line := range strings.SplitSeq(string(data), "\n") {
			if k, v, ok := strings.Cut(line, ":"); ok {
				k = strings.TrimSpace(k)
				if k == "model name" || k == "Model" || k == "Hardware" {
					if model := strings.TrimSpace(v); model != "" {
						return model
					}
				}
			}
		}
	}
	return runtime.GOOS + "/" + runtime.GOARCH
}

// detectTotalLastLevelCacheBytes sums the byte size of all unique last-level cache instances
// exposed under /sys/devices/system/cpu/cpu*/cache/index*. For example, on a dual-CCD
// Ryzen 9 9950X3D (96 MiB L3 on CCD0 + 32 MiB L3 on CCD1), it returns 128 MiB.
// Returns 0 if sysfs cache metadata is unavailable.
func detectTotalLastLevelCacheBytes() int64 {
	cpuEntries, err := os.ReadDir("/sys/devices/system/cpu")
	if err != nil {
		return 0
	}

	type cacheInstanceKey struct {
		level      int
		sharedList string
	}
	maxLevel := 0
	instances := make(map[cacheInstanceKey]int64)

	for _, cpuEntry := range cpuEntries {
		name := cpuEntry.Name()
		if !strings.HasPrefix(name, "cpu") || len(name) <= 3 {
			continue
		}
		allDigits := true
		for i := 3; i < len(name); i++ {
			if name[i] < '0' || name[i] > '9' {
				allDigits = false
				break
			}
		}
		if !allDigits {
			continue
		}

		cacheDir := filepath.Join("/sys/devices/system/cpu", name, "cache")
		idxEntries, err := os.ReadDir(cacheDir)
		if err != nil {
			continue
		}
		for _, idxEntry := range idxEntries {
			if !strings.HasPrefix(idxEntry.Name(), "index") {
				continue
			}
			idxPath := filepath.Join(cacheDir, idxEntry.Name())
			levelBytes, err := os.ReadFile(filepath.Join(idxPath, "level"))
			if err != nil {
				continue
			}
			level, err := strconv.Atoi(strings.TrimSpace(string(levelBytes)))
			if err != nil || level <= 0 {
				continue
			}
			if typeBytes, err := os.ReadFile(filepath.Join(idxPath, "type")); err == nil {
				if strings.EqualFold(strings.TrimSpace(string(typeBytes)), "Instruction") {
					continue
				}
			}
			sizeBytes, err := os.ReadFile(filepath.Join(idxPath, "size"))
			if err != nil {
				continue
			}
			sz := parseSysfsCacheSize(string(sizeBytes))
			if sz <= 0 {
				continue
			}
			shared := name + ":" + idxEntry.Name()
			if sharedBytes, err := os.ReadFile(filepath.Join(idxPath, "shared_cpu_list")); err == nil {
				if s := strings.TrimSpace(string(sharedBytes)); s != "" {
					shared = s
				}
			} else if idBytes, err := os.ReadFile(filepath.Join(idxPath, "id")); err == nil {
				if s := strings.TrimSpace(string(idBytes)); s != "" {
					shared = "id:" + s
				}
			}
			if level > maxLevel {
				maxLevel = level
			}
			instances[cacheInstanceKey{level: level, sharedList: shared}] = sz
		}
	}

	if maxLevel == 0 {
		return 0
	}
	var total int64
	for k, sz := range instances {
		if k.level == maxLevel {
			total += sz
		}
	}
	return total
}

func parseSysfsCacheSize(s string) int64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0
	}
	mult := int64(1)
	switch s[len(s)-1] {
	case 'K', 'k':
		mult = 1024
		s = s[:len(s)-1]
	case 'M', 'm':
		mult = 1024 * 1024
		s = s[:len(s)-1]
	case 'G', 'g':
		mult = 1024 * 1024 * 1024
		s = s[:len(s)-1]
	}
	v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil || v <= 0 {
		return 0
	}
	return v * mult
}
