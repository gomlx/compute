// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux

package scheduler

import (
	"testing"
)

func TestWorkerPhysicalCorePinning(t *testing.T) {
	physCPUs := detectPhysicalCoreCPUs()
	if len(physCPUs) < 2 {
		t.Skipf("only %d allowed CPUs; skipping pinning test", len(physCPUs))
	}
	numPhys := detectPhysicalCores()
	if len(physCPUs) < numPhys {
		t.Fatalf("expected at least %d physical core CPUs, got %v", numPhys, physCPUs)
	}

	// Verify the first numPhys CPUs are distinct and allowed.
	seen := make(map[int]bool, numPhys)
	for _, cpu := range physCPUs[:numPhys] {
		if seen[cpu] {
			t.Fatalf("duplicate CPU %d in primary physical core list %v", cpu, physCPUs[:numPhys])
		}
		seen[cpu] = true
	}

	s := New()
	s.SetMaxParallelism(DefaultPhysicalParallelism())
	defer s.Close()

	// Verify EnterExecution pins caller to physCPUs[0] and restores original affinity on exit.
	beforeMask, ok := getThreadAffinityMask()
	if !ok {
		t.Skip("sched_getaffinity unavailable")
	}

	leave := s.EnterExecution()
	// Run a parallel wave and confirm every participating worker runs on its pinned single-CPU mask.
	s.ParallelizeChunks(numPhys*4, 1, func(start, end int) {
		mask, got := getThreadAffinityMask()
		if !got {
			return
		}
		// Count bits set in mask (should be 1 when pinned).
		bits := 0
		for _, w := range mask {
			for w != 0 {
				w &= w - 1
				bits++
			}
		}
		if s.pinWorkers && bits != 1 {
			t.Errorf("expected pinned worker to have 1 CPU in affinity mask, got %d", bits)
		}
	})
	leave()

	afterMask, ok := getThreadAffinityMask()
	if !ok {
		t.Fatal("sched_getaffinity failed after leave")
	}
	if afterMask != beforeMask {
		t.Fatalf("caller affinity mask was not restored after EnterExecution cleanup")
	}
}
