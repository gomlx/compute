// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux

package scheduler

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

type physicalCoreKey struct {
	pkg  int
	die  int
	l3   int
	core int
}

type linuxCPUInfo struct {
	cpuID int
	key   physicalCoreKey
}

const cpuAffinityMaskWords = 16 // supports up to 1024 logical CPUs

func getThreadAffinityMask() ([cpuAffinityMaskWords]uint64, bool) {
	var mask [cpuAffinityMaskWords]uint64
	_, _, errno := syscall.RawSyscall(
		syscall.SYS_SCHED_GETAFFINITY,
		0,
		uintptr(len(mask)*8),
		uintptr(unsafe.Pointer(&mask[0])),
	)
	if errno != 0 {
		return mask, false
	}
	return mask, true
}

func setThreadAffinityMask(mask *[cpuAffinityMaskWords]uint64) bool {
	_, _, errno := syscall.RawSyscall(
		syscall.SYS_SCHED_SETAFFINITY,
		0,
		uintptr(len(*mask)*8),
		uintptr(unsafe.Pointer(&mask[0])),
	)
	return errno == 0
}

func cpuInMask(mask *[cpuAffinityMaskWords]uint64, cpu int) bool {
	if cpu < 0 || cpu >= len(*mask)*64 {
		return false
	}
	return (mask[cpu/64] & (uint64(1) << (uint(cpu) % 64))) != 0
}

func readSysfsInt(path string, defaultVal int) (int, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return defaultVal, false
	}
	v, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil {
		return defaultVal, false
	}
	return v, true
}

// pinCurrentThreadToCPU pins the calling OS thread (which MUST already be locked via
// runtime.LockOSThread) to a single logical CPU, returning a restore function that
// reinstates the previous affinity mask.
func pinCurrentThreadToCPU(cpu int) (restore func(), ok bool) {
	if cpu < 0 || cpu >= cpuAffinityMaskWords*64 {
		return nil, false
	}
	prevMask, gotPrev := getThreadAffinityMask()
	if !gotPrev || !cpuInMask(&prevMask, cpu) {
		return nil, false
	}
	var nextMask [cpuAffinityMaskWords]uint64
	nextMask[cpu/64] = uint64(1) << (uint(cpu) % 64)
	if prevMask == nextMask {
		return nil, true
	}
	if !setThreadAffinityMask(&nextMask) {
		return nil, false
	}
	return func() {
		saved := prevMask
		setThreadAffinityMask(&saved)
	}, true
}

// enumerateAllowedLinuxCPUs inspects /sys/devices/system/cpu and the current process
// affinity mask, returning online allowed CPUs ordered by (package, die, L3/CCD, core, cpuID).
func enumerateAllowedLinuxCPUs() []linuxCPUInfo {
	entries, err := os.ReadDir("/sys/devices/system/cpu")
	if err != nil {
		return nil
	}
	mask, hasMask := getThreadAffinityMask()
	infos := make([]linuxCPUInfo, 0, runtime.NumCPU())
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasPrefix(name, "cpu") || len(name) <= 3 {
			continue
		}
		cpuID, err := strconv.Atoi(name[3:])
		if err != nil || cpuID < 0 {
			continue
		}
		if hasMask && !cpuInMask(&mask, cpuID) {
			continue
		}
		cpuDir := filepath.Join("/sys/devices/system/cpu", name)
		if online, ok := readSysfsInt(filepath.Join(cpuDir, "online"), 1); ok && online == 0 {
			continue
		}
		coreID, ok := readSysfsInt(filepath.Join(cpuDir, "topology", "core_id"), -1)
		if !ok {
			continue
		}
		pkgID, _ := readSysfsInt(filepath.Join(cpuDir, "topology", "physical_package_id"), 0)
		dieID, _ := readSysfsInt(filepath.Join(cpuDir, "topology", "die_id"), 0)
		l3ID, _ := readSysfsInt(filepath.Join(cpuDir, "cache", "index3", "id"), 0)
		infos = append(infos, linuxCPUInfo{
			cpuID: cpuID,
			key: physicalCoreKey{
				pkg:  pkgID,
				die:  dieID,
				l3:   l3ID,
				core: coreID,
			},
		})
	}
	slices.SortFunc(infos, func(a, b linuxCPUInfo) int {
		if a.key.pkg != b.key.pkg {
			return a.key.pkg - b.key.pkg
		}
		if a.key.die != b.key.die {
			return a.key.die - b.key.die
		}
		if a.key.l3 != b.key.l3 {
			return a.key.l3 - b.key.l3
		}
		if a.key.core != b.key.core {
			return a.key.core - b.key.core
		}
		return a.cpuID - b.cpuID
	})
	return infos
}

// detectPhysicalCores counts unique online physical CPU cores on Linux by inspecting
// /sys/devices/system/cpu/cpu*/topology/{physical_package_id,die_id,core_id}.
// Falls back to runtime.NumCPU() if sysfs topology information is unavailable.
func detectPhysicalCores() int {
	infos := enumerateAllowedLinuxCPUs()
	if len(infos) == 0 {
		return max(runtime.NumCPU(), 1)
	}
	seen := make(map[physicalCoreKey]struct{}, len(infos))
	for _, info := range infos {
		seen[info.key] = struct{}{}
	}
	return max(len(seen), 1)
}

// detectPhysicalCoreCPUs returns an ordered slice of allowed logical CPU IDs on Linux:
// first one logical CPU per unique physical core (grouped contiguously by L3/CCD so
// worker-affine partitioning keeps adjacent slices on the same LLC), followed by any
// remaining allowed SMT sibling logical CPUs.
func detectPhysicalCoreCPUs() []int {
	infos := enumerateAllowedLinuxCPUs()
	if len(infos) < 2 {
		return nil
	}
	seen := make(map[physicalCoreKey]struct{}, len(infos))
	primary := make([]int, 0, len(infos))
	siblings := make([]int, 0, len(infos))
	for _, info := range infos {
		if _, dup := seen[info.key]; !dup {
			seen[info.key] = struct{}{}
			primary = append(primary, info.cpuID)
		} else {
			siblings = append(siblings, info.cpuID)
		}
	}
	return append(primary, siblings...)
}
