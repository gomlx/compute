// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gomlx/compute/support/testutil"
	"github.com/gomlx/compute/support/xsync"
)

func TestScheduler_Saturate(t *testing.T) {
	// Test saturation where all workers (caller + helpers) participate.
	sched := New()
	wantTasks := min(5, runtime.GOMAXPROCS(0))
	sched.SetMaxParallelism(wantTasks)

	var count atomic.Int32
	doneNewTasks := xsync.NewLatch()
	doneTest := xsync.NewLatch()

	go func() {
		sched.Saturate(func() {
			got := count.Add(1)
			runtime.Gosched()
			if int(got) == wantTasks {
				doneNewTasks.Trigger()
				return
			}
			doneNewTasks.Wait()
		})
		doneTest.Trigger()
	}()

	select {
	case <-doneTest.WaitChan():
		// Success
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("Timeout before all tasks were executed (count=%d, want=%d).", count.Load(), wantTasks)
	}
	if int(count.Load()) != wantTasks {
		t.Fatalf("Expected %d tasks, got %d", wantTasks, count.Load())
	}

	// Test No Parallelism
	schedNoPar := New()
	schedNoPar.SetMaxParallelism(0)
	count.Store(0)
	schedNoPar.Saturate(func() { count.Add(1) })
	if ok, diff := testutil.IsEqual(int32(1), count.Load()); !ok {
		t.Errorf("Scheduler with parallelism 0 result mismatch:\n%s", diff)
	}

	// Test Unlimited
	schedUnlimited := New()
	schedUnlimited.SetMaxParallelism(-1)
	wantUnlimited := runtime.GOMAXPROCS(0)
	var started atomic.Int32
	doneUnlimited := xsync.NewLatch()
	doneTestUnlimited := xsync.NewLatch()

	go func() {
		schedUnlimited.Saturate(func() {
			got := started.Add(1)
			runtime.Gosched()
			if int(got) == wantUnlimited {
				doneUnlimited.Trigger()
				return
			}
			doneUnlimited.Wait()
		})
		doneTestUnlimited.Trigger()
	}()

	select {
	case <-doneTestUnlimited.WaitChan():
		// Success
	case <-time.After(500 * time.Millisecond):
		t.Fatal("Timeout before all unlimited tasks were executed.")
	}

	if runtime.GOMAXPROCS(0) > 1 && started.Load() <= 1 {
		t.Errorf("Expected more than 1 started task for unlimited parallelism, got %d", started.Load())
	}
	if int(started.Load()) != wantUnlimited {
		t.Errorf("Expected started %d to match wantUnlimited %d", started.Load(), wantUnlimited)
	}
}

func TestScheduler_ParallelizeChunks(t *testing.T) {
	sched := New()
	sched.SetMaxParallelism(4)

	const total = 1000
	out := make([]int, total)
	sched.ParallelizeChunks(total, 64, func(start, end int) {
		for i := start; i < end; i++ {
			out[i] = i * 2
		}
	})

	for i := range total {
		if out[i] != i*2 {
			t.Fatalf("out[%d] = %d, want %d", i, out[i], i*2)
		}
	}
}

func TestScheduler_InterCallScaling(t *testing.T) {
	sched := New()
	targetP := min(4, runtime.GOMAXPROCS(0))
	sched.SetMaxParallelism(targetP)

	if got := sched.EffectiveParallelism(); got != targetP {
		t.Fatalf("EffectiveParallelism() = %d, want %d", got, targetP)
	}

	// Simulate targetP concurrent Execute() calls.
	var exits []func()
	for range targetP {
		exits = append(exits, sched.EnterExecution())
	}
	if got := sched.EffectiveParallelism(); got != 1 {
		t.Fatalf("With %d active calls, EffectiveParallelism() = %d, want 1", targetP, got)
	}

	for _, exit := range exits {
		exit()
	}
	if got := sched.EffectiveParallelism(); got != targetP {
		t.Fatalf("After exiting calls, EffectiveParallelism() = %d, want %d", got, targetP)
	}
}

func TestScheduler_PhysicalCores(t *testing.T) {
	phys := PhysicalCores()
	if phys < 1 {
		t.Fatalf("PhysicalCores() = %d, want >= 1", phys)
	}
	def := DefaultPhysicalParallelism()
	if def < 1 || def > runtime.GOMAXPROCS(0) || def > phys {
		t.Fatalf("DefaultPhysicalParallelism() = %d out of bounds (phys=%d, GOMAXPROCS=%d)",
			def, phys, runtime.GOMAXPROCS(0))
	}
	t.Logf("PhysicalCores=%d, GOMAXPROCS=%d, DefaultPhysicalParallelism=%d",
		phys, runtime.GOMAXPROCS(0), def)
}

func TestScheduler_ExecutionThrottling(t *testing.T) {
	sched := New()
	limit := min(4, runtime.GOMAXPROCS(0))
	sched.SetMaxParallelism(limit)

	const totalRequests = 24
	var active atomic.Int32
	var maxActive atomic.Int32
	var completed atomic.Int32
	var wg sync.WaitGroup

	for range totalRequests {
		wg.Add(1)
		go func() {
			defer wg.Done()
			exit := sched.EnterExecution()
			defer exit()
			cur := active.Add(1)
			for {
				prev := maxActive.Load()
				if cur <= prev || maxActive.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(2 * time.Millisecond)
			active.Add(-1)
			completed.Add(1)
		}()
	}
	wg.Wait()

	if got := completed.Load(); got != totalRequests {
		t.Fatalf("completed = %d, want %d", got, totalRequests)
	}
	if got := int(maxActive.Load()); got > limit {
		t.Fatalf("max concurrent active executions = %d, exceeded limit %d", got, limit)
	}
	if limit > 1 && int(maxActive.Load()) < 2 {
		t.Fatalf("expected concurrent executions up to limit=%d, got maxActive=%d", limit, maxActive.Load())
	}
}

func TestScheduler_MaxIntraCallParallelism(t *testing.T) {
	sched := New()
	total := min(8, runtime.GOMAXPROCS(0))
	if total < 4 {
		t.Skip("requires GOMAXPROCS >= 4")
	}
	intraCap := 2
	sched.SetMaxParallelism(total)
	sched.SetMaxIntraCallParallelism(intraCap)

	if got := sched.MaxIntraCallParallelism(); got != intraCap {
		t.Fatalf("MaxIntraCallParallelism() = %d, want %d", got, intraCap)
	}
	if got := sched.UnscaledParallelism(); got != intraCap {
		t.Fatalf("UnscaledParallelism() = %d, want %d", got, intraCap)
	}
	if got := sched.EffectiveParallelism(); got != intraCap {
		t.Fatalf("EffectiveParallelism() with 0 active calls = %d, want %d", got, intraCap)
	}

	// Verify Saturate caps workers at intraCap (2) even though maxParallelism is total (8).
	var workers atomic.Int32
	latch := xsync.NewLatch()
	done := make(chan struct{})
	go func() {
		sched.Saturate(func() {
			if int(workers.Add(1)) == intraCap {
				latch.Trigger()
				return
			}
			latch.Wait()
		})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("Saturate timed out (workers=%d, want=%d)", workers.Load(), intraCap)
	}
	if got := int(workers.Load()); got != intraCap {
		t.Fatalf("Saturate workers = %d, want %d", got, intraCap)
	}

	// Verify EnterExecution still allows up to `total` concurrent calls (NOT capped by intraCap!).
	exits := make([]func(), 0, total)
	for range total {
		exits = append(exits, sched.EnterExecution())
	}
	// With total active calls, EffectiveParallelism drops to total/total == 1.
	if got := sched.EffectiveParallelism(); got != 1 {
		t.Fatalf("EffectiveParallelism() with %d active calls = %d, want 1", total, got)
	}
	for _, exit := range exits {
		exit()
	}

	// Passing 0 restores default (same as maxParallelism).
	sched.SetMaxIntraCallParallelism(0)
	if got := sched.EffectiveParallelism(); got != total {
		t.Fatalf("EffectiveParallelism() after resetting intraCap to 0 = %d, want %d", got, total)
	}
}

func TestScheduler_NestedInterOpAndIntraOp_NoDeadlock(t *testing.T) {
	for _, maxP := range []int{1, 2, 4, 8} {
		sched := New()
		sched.SetMaxParallelism(maxP)

		const numInterOpTasks = 16
		const numIntraOpChunks = 32
		var totalCompleted atomic.Int32
		var wg sync.WaitGroup

		for range numInterOpTasks {
			wg.Add(1)
			interTask := func() {
				defer wg.Done()
				tasks := make([]func(), numIntraOpChunks)
				for c := range numIntraOpChunks {
					tasks[c] = func() {
						totalCompleted.Add(1)
					}
				}
				sched.RunIntraOpTasks(tasks)
			}
			if !sched.SubmitInterOp(interTask) {
				interTask()
			}
		}

		done := make(chan struct{})
		go func() {
			wg.Wait()
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatalf("Deadlock detected with maxParallelism=%d", maxP)
		}

		want := int32(numInterOpTasks * numIntraOpChunks)
		if got := totalCompleted.Load(); got != want {
			t.Fatalf("maxParallelism=%d: totalCompleted = %d, want %d", maxP, got, want)
		}
	}
}

func TestScheduler_WholeChipGate(t *testing.T) {
	sched := New()
	targetP := min(4, runtime.GOMAXPROCS(0))
	if targetP < 2 {
		t.Skip("requires GOMAXPROCS >= 2")
	}
	sched.SetMaxParallelism(targetP)

	// Simulate targetP concurrent active Execute() calls so EffectiveParallelism() == 1,
	// while UnscaledParallelism() remains targetP.
	numCalls := targetP
	exits := make([]func(), numCalls)
	for i := range numCalls {
		exits[i] = sched.EnterExecution()
	}
	defer func() {
		for _, exit := range exits {
			exit()
		}
	}()

	if got := sched.EffectiveParallelism(); got != 1 {
		t.Fatalf("EffectiveParallelism() = %d, want 1", got)
	}
	if got := sched.UnscaledParallelism(); got != targetP {
		t.Fatalf("UnscaledParallelism() = %d, want %d", got, targetP)
	}

	var activeHolders atomic.Int32
	var maxHolders atomic.Int32
	var wg sync.WaitGroup
	for range numCalls {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 5 {
				acquired := sched.AcquireWholeChip()
				if !acquired {
					t.Errorf("expected AcquireWholeChip() == true")
				}
				cur := activeHolders.Add(1)
				for {
					prev := maxHolders.Load()
					if cur <= prev || maxHolders.CompareAndSwap(prev, cur) {
						break
					}
				}
				if !sched.IsWholeChipHeld() {
					t.Errorf("expected IsWholeChipHeld() == true while holding gate")
				}
				var workersRan atomic.Int32
				sched.SaturateUpTo(targetP, func() {
					workersRan.Add(1)
				})
				if workersRan.Load() < 1 {
					t.Errorf("expected SaturateUpTo to run at least 1 worker, got %d", workersRan.Load())
				}
				activeHolders.Add(-1)
				sched.ReleaseWholeChip(acquired)
			}
		}()
	}
	wg.Wait()

	if got := maxHolders.Load(); got != 1 {
		t.Fatalf("max concurrent whole-chip holders = %d, want 1", got)
	}
	if sched.IsWholeChipHeld() {
		t.Fatalf("expected IsWholeChipHeld() == false after all callers released gate")
	}
}

func TestScheduler_SpinTightWaves(t *testing.T) {
	s := New().WithSpinPool(true)
	s.SetMaxParallelism(8)
	defer s.Close()

	exit := s.EnterExecution()
	defer exit()

	const numWaves = 200
	const itemsPerWave = 64
	counts := make([]atomic.Int32, itemsPerWave)

	for wave := range numWaves {
		for i := range counts {
			counts[i].Store(0)
		}
		var next atomic.Int32
		s.SaturateUpTo(8, func() {
			for {
				idx := int(next.Add(1) - 1)
				if idx >= itemsPerWave {
					return
				}
				counts[idx].Add(1)
			}
		})
		for i := range counts {
			if got := counts[i].Load(); got != 1 {
				t.Fatalf("wave %d item %d: executed %d times, want 1", wave, i, got)
			}
		}
	}
}

func TestScheduler_SpinParkAndWake(t *testing.T) {
	// Exercise Phase 3 parking (numActiveCalls == 0 -> shouldSpin == false) followed by cold
	// wakeups to verify Dekker ordering prevents missed wakeups.
	s := New().WithSpinPool(true)
	s.SetMaxParallelism(4)
	defer s.Close()

	for wave := range 50 {
		var done atomic.Int32
		var next atomic.Int32
		const total = 16
		s.SaturateUpTo(4, func() {
			for {
				idx := int(next.Add(1) - 1)
				if idx >= total {
					return
				}
				done.Add(1)
			}
		})
		if got := done.Load(); got != total {
			t.Fatalf("wave %d: got %d completed items, want %d", wave, got, total)
		}
		if wave%10 == 0 {
			// Give workers time to settle into Phase 3 parking.
			time.Sleep(time.Millisecond)
		}
	}
}

func TestScheduler_SpinConcurrentOverlap(t *testing.T) {
	// Multiple concurrent callers exercising SaturateUpTo, ParallelizeChunks, and RunIntraOpTasks
	// simultaneously with spinning enabled.
	s := New().WithSpinPool(true)
	s.SetMaxParallelism(8)
	defer s.Close()

	const numCallers = 6
	const iters = 30
	var wg sync.WaitGroup
	wg.Add(numCallers)
	for c := range numCallers {
		go func(callerID int) {
			defer wg.Done()
			exit := s.EnterExecution()
			defer exit()
			for iter := range iters {
				switch (callerID + iter) % 3 {
				case 0:
					var sum atomic.Int64
					s.ParallelizeChunks(64, 4, func(start, end int) {
						for i := start; i < end; i++ {
							sum.Add(int64(i))
						}
					})
					const want = 64 * 63 / 2
					if got := sum.Load(); got != want {
						t.Errorf("caller %d iter %d ParallelizeChunks sum=%d, want %d", callerID, iter, got, want)
					}
				case 1:
					var sum atomic.Int64
					tasks := make([]func(), 16)
					for i := range tasks {
						v := int64(i + 1)
						tasks[i] = func() { sum.Add(v) }
					}
					s.RunIntraOpTasks(tasks)
					const want = 16 * 17 / 2
					if got := sum.Load(); got != want {
						t.Errorf("caller %d iter %d RunIntraOpTasks sum=%d, want %d", callerID, iter, got, want)
					}
				case 2:
					var next atomic.Int32
					var sum atomic.Int64
					s.SaturateUpTo(4, func() {
						for {
							idx := int(next.Add(1) - 1)
							if idx >= 32 {
								return
							}
							sum.Add(int64(idx))
						}
					})
					const want = 32 * 31 / 2
					if got := sum.Load(); got != want {
						t.Errorf("caller %d iter %d SaturateUpTo sum=%d, want %d", callerID, iter, got, want)
					}
				}
			}
		}(c)
	}
	wg.Wait()
}

func TestScheduler_CloseIdempotent(t *testing.T) {
	s := New().WithSpinPool(true)
	s.SetMaxParallelism(4)

	exit := s.EnterExecution()
	var ran atomic.Int32
	s.SaturateUpTo(4, func() {
		ran.Add(1)
	})
	exit()
	if ran.Load() == 0 {
		t.Fatalf("expected SaturateUpTo to run at least once")
	}

	s.Close()
	s.Close() // idempotent

	// Even after Close, SaturateUpTo falls back cleanly to inline execution without panicking.
	ran.Store(0)
	s.SaturateUpTo(4, func() {
		ran.Add(1)
	})
	if ran.Load() == 0 {
		t.Fatalf("expected post-Close SaturateUpTo fallback to run")
	}
}

func TestScheduler_CloseStopsInterOpWorkers(t *testing.T) {
	s := New().WithSpinPool(true)
	s.SetMaxParallelism(4)
	// Start workers explicitly so this test covers inter-op teardown even under GOMAXPROCS=1.
	s.ensureWorkersStarted()
	if got := s.interOpWorkersAlive.Load(); got <= 0 {
		t.Fatalf("expected live inter-op workers before Close, got %d", got)
	}

	s.Close()
	s.Close() // idempotent
	s.SetMaxParallelism(4)
	if s.IsEnabled() {
		t.Fatal("SetMaxParallelism should not re-enable a closed Scheduler")
	}
	if s.SubmitInterOp(func() {}) {
		t.Fatal("SubmitInterOp should return false after Close")
	}
	deadline := time.Now().Add(2 * time.Second)
	for s.interOpWorkersAlive.Load() > 0 {
		if time.Now().After(deadline) {
			t.Fatalf("%d inter-op workers still running after Close", s.interOpWorkersAlive.Load())
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Closing a fresh Scheduler before any parallel work must prevent lazy worker startup.
	s2 := New().WithSpinPool(true)
	s2.SetMaxParallelism(4)
	s2.Close()
	var ran atomic.Int32
	s2.SaturateUpTo(4, func() { ran.Add(1) })
	if ran.Load() != 1 {
		t.Fatalf("expected inline fallback after Close-before-start, got ran=%d", ran.Load())
	}
	if s2.SubmitInterOp(func() {}) {
		t.Fatal("SubmitInterOp should return false after Close-before-start")
	}
	if s2.intraOpQueue != nil || s2.interOpWorkersAlive.Load() != 0 {
		t.Fatalf("expected no workers started after Close-before-start (intraOpQueue=%v, interOpWorkersAlive=%d)",
			s2.intraOpQueue != nil, s2.interOpWorkersAlive.Load())
	}
}

func TestScheduler_ParallelizeChunksAffineAndGuided(t *testing.T) {
	s := New()
	s.SetMaxParallelism(8)
	defer s.Close()

	exit := s.EnterExecution()
	defer exit()

	cases := []struct {
		total, minChunk int
	}{
		{0, 1},
		{1, 1},
		{5, 1},
		{8, 1},
		{16, 1},
		{17, 1},
		{64, 3},
		{512, 1},
		{1000, 17},
	}

	for _, tc := range cases {
		for _, guided := range []bool{false, true} {
			counts := make([]atomic.Int32, tc.total)
			fn := func(start, end int) {
				if start < 0 || end > tc.total || start >= end {
					t.Errorf("invalid range [%d, %d) for total=%d", start, end, tc.total)
					return
				}
				for i := start; i < end; i++ {
					counts[i].Add(1)
				}
			}
			if guided {
				s.ParallelizeChunksGuided(tc.total, tc.minChunk, fn)
			} else {
				s.ParallelizeChunks(tc.total, tc.minChunk, fn)
			}
			for i := range counts {
				if got := counts[i].Load(); got != 1 {
					t.Fatalf("guided=%v total=%d minChunk=%d item %d: executed %d times, want 1",
						guided, tc.total, tc.minChunk, i, got)
				}
			}
		}
	}

	// Verify nested ParallelizeChunks (exercises affineSlotsPool fallback while fastAffineInUse is held)
	// and work-stealing when one home slot is artificially slow (simulating a hybrid E-core).
	const outerN = 64
	outerCounts := make([]atomic.Int32, outerN)
	s.ParallelizeChunks(outerN, 1, func(start, end int) {
		for i := start; i < end; i++ {
			if i == 0 {
				// Artificially stall slot 0 so helpers steal remaining work from slot 0.
				time.Sleep(2 * time.Millisecond)
			}
			outerCounts[i].Add(1)
			// Nested ParallelizeChunks call: must safely fall back to affineSlotsPool without race.
			innerCounts := make([]atomic.Int32, 16)
			s.ParallelizeChunks(16, 1, func(is, ie int) {
				for j := is; j < ie; j++ {
					innerCounts[j].Add(1)
				}
			})
			for j := range innerCounts {
				if got := innerCounts[j].Load(); got != 1 {
					t.Errorf("nested item (%d,%d): executed %d times, want 1", i, j, got)
				}
			}
		}
	})
	for i := range outerCounts {
		if got := outerCounts[i].Load(); got != 1 {
			t.Fatalf("outer item %d: executed %d times, want 1", i, got)
		}
	}
}

func BenchmarkScheduler_SaturateDispatch(b *testing.B) {
	p := DefaultPhysicalParallelism()
	for _, useSpin := range []bool{false, true} {
		name := fmt.Sprintf("P%d_spin=%v", p, useSpin)
		b.Run(name, func(b *testing.B) {
			s := New().WithSpinPool(useSpin)
			s.SetMaxParallelism(p)
			defer s.Close()

			exit := s.EnterExecution()
			defer exit()

			// Warm up workers.
			for range 10 {
				var c atomic.Int32
				s.SaturateUpTo(p, func() {
					for c.Add(1) <= int32(p*4) {
					}
				})
			}

			for b.Loop() {
				var c atomic.Int32
				s.SaturateUpTo(p, func() {
					for c.Add(1) <= int32(p*4) {
					}
				})
			}
		})
	}
}
