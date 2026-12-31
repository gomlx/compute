// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package scheduler implements the runtime execution scheduler for the Go compute backend.
//
// It manages a persistent pool of worker goroutines and schedules tasks across three
// hierarchical levels of parallelism:
//  1. Inter-Call: across concurrent calls to Executable.Execute() (highest priority).
//  2. Intra-Op: across contiguous memory chunks within a single operation.
//  3. Inter-Op: across independent graph branches within a single Execute() call (lowest priority).
//
// When an operation spawns intra-op subtasks (via RunIntraOpTasks, ParallelizeChunks, or Saturate),
// the calling goroutine immediately participates in executing its own op's subtasks (work-helping)
// before waiting on the completion barrier. This guarantees forward progress and prevents deadlocks
// even under nested inter-op and intra-op parallelism.
//
// See design details in https://github.com/gomlx/compute/blob/main/docs/GoBackendScheduler.md
package scheduler

import (
	"context"
	"runtime"
	"runtime/pprof"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gomlx/compute/support/envutil"
	"github.com/gomlx/compute/support/xsync"
)

// WaveProfileHook optionally instruments intra-op worker waves during profiling.
// When nil on Scheduler (the default), fanOut incurs only a single atomic pointer load.
type WaveProfileHook struct {
	LabelCtx      context.Context
	WorkerCPUNs   *atomic.Int64
	NowNs         func() int64
	OnHelperSpan  func(workerID int32, startNs, durNs int64)
	OnConcurrency func(tsNs int64, activeWorkers int32)
}

var emptyLabelCtx = context.Background()

const defaultQueueSize = 1024

var cachedPhysicalCores = sync.OnceValue(detectPhysicalCores)
var cachedPhysicalCoreCPUs = sync.OnceValue(detectPhysicalCoreCPUs)

// PhysicalCores returns the detected number of online physical CPU cores on this machine
// (excluding SMT/Hyper-Threading sibling threads on Linux and macOS; falls back to runtime.NumCPU()
// on other platforms).
func PhysicalCores() int {
	return max(cachedPhysicalCores(), 1)
}

// DefaultPhysicalParallelism returns min(PhysicalCores(), runtime.GOMAXPROCS(0)),
// respecting container/cgroup GOMAXPROCS limits while avoiding SMT oversubscription.
func DefaultPhysicalParallelism() int {
	procs := max(runtime.GOMAXPROCS(0), 1)
	return min(PhysicalCores(), procs)
}

// Scheduler manages persistent worker goroutines and dispatches intra-op and inter-op tasks.
type Scheduler struct {
	// maxParallelism is the configured target limit of parallel workers:
	//   > 0: explicit limit (also throttles concurrent EnterExecution calls to maxInterCallParallelism)
	//   == 0: parallelism disabled
	//   < 0: unlimited (uses runtime.GOMAXPROCS(0))
	maxParallelism atomic.Int32

	// maxIntraCallParallelism optionally caps the maximum number of workers used inside a single
	// Execute() call (intra-op + inter-op) without reducing the inter-call concurrency limit in
	// EnterExecution(). Values <= 0 disable the separate cap (defaulting to maxParallelism).
	maxIntraCallParallelism atomic.Int32

	// gomaxprocs caches runtime.GOMAXPROCS(0) to avoid acquiring runtime.sched.lock
	// on every UnscaledParallelism() / EffectiveParallelism() call.
	gomaxprocs atomic.Int32

	// numActiveCalls tracks the number of concurrent top-level Executable.Execute() calls
	// for inter-call parallelism scaling.
	numActiveCalls atomic.Int32

	// execGateMu / execGateCond / activeExecs throttle concurrent top-level Executable.Execute()
	// calls to UnscaledParallelism() when maxParallelism > 0, preventing oversubscription when
	// callers spawn more concurrent requests than available physical cores.
	// execGateMu also guards spawnedIntraWorkers when SetMaxParallelism grows the pool dynamically.
	execGateMu          sync.Mutex
	execGateCond        *sync.Cond
	activeExecs         int
	spawnedIntraWorkers int

	// maxInterOpWorkers tracks the maximum number of persistent background workers that
	// may concurrently execute inter-op tasks, reserving at least 1 persistent worker
	// (when numWorkers > 1) exclusively for intra-op tasks.
	maxInterOpWorkers int32

	// activeInterOpWorkers tracks the number of persistent workers currently executing
	// an inter-op task submitted via SubmitInterOp.
	activeInterOpWorkers atomic.Int32

	// wholeChipHeld tracks whether a large operation currently holds the whole-chip gate.
	wholeChipHeld atomic.Int32

	// activeIntraOp tracks the number of intra-op fan-outs currently in flight so
	// SubmitInterOp avoids launching concurrent inter-op branches mid-wave.
	activeIntraOp atomic.Int32

	// spinPoolEnabled controls whether adaptive spin-waiting is enabled on intraOpQueue
	// (configured at creation via GOMLX_GO_SPIN_POOL or WithSpinPool; defaults to
	// xsync.DefaultSpinEnabled: true on amd64, false on arm64/other).
	spinPoolEnabled bool

	// affinePartitioning controls whether ParallelizeChunks partitions [0, totalItems) into
	// worker-affine home ranges (indexed by persistent workerID) with lock-free work-stealing
	// fallback, preserving per-core L2 / local-CCD L3 cache affinity across consecutive layers.
	affinePartitioning bool

	// pinWorkers pins persistent intra-op worker threads (and worker 0 during EnterExecution)
	// 1-to-1 to distinct physical CPU cores (grouped by L3/CCD) on Linux, preventing the OS
	// scheduler from co-scheduling workers onto SMT siblings or migrating them across CCDs
	// while leaving remaining logical CPUs free for Go runtime/GC/OS threads.
	pinWorkers          bool
	physCoreCPUs        []int
	worker0Pinned       atomic.Bool
	fanOutWorker0Pinned atomic.Bool

	// fastAffineSlots is a pre-allocated, zero-alloc slot array used by ParallelizeChunksUpTo
	// when uncontended (acquired via fastAffineInUse CAS); concurrent/nested calls fall back
	// to affineSlotsPool.
	fastAffineInUse atomic.Bool
	fastAffineSlots [maxAffineSlots]affineSlot
	affineSlotsPool sync.Pool

	initOnce            sync.Once
	closeOnce           sync.Once
	closed              bool // guarded by execGateMu
	interOpWorkersAlive atomic.Int32
	intraOpQueue        *xsync.SpinChan[func(int) bool]
	interOpQueue        chan func()
	wholeChipGate       chan struct{}

	// waveHook holds an optional profiling hook for intra-op fan-out waves (nil when inactive).
	waveHook atomic.Pointer[WaveProfileHook]
}

// SetWaveProfileHook swaps the active intra-op profiling hook and returns the previous hook.
func (s *Scheduler) SetWaveProfileHook(hook *WaveProfileHook) *WaveProfileHook {
	if s == nil {
		return nil
	}
	return s.waveHook.Swap(hook)
}

// New returns a new Scheduler with the default parallelism set to runtime.GOMAXPROCS(0).
func New() *Scheduler {
	procs := max(runtime.GOMAXPROCS(0), 1)
	physCPUs := cachedPhysicalCoreCPUs()
	s := &Scheduler{
		spinPoolEnabled:    envutil.MustReadBool(envutil.GoBackendSpinPool, xsync.DefaultSpinEnabled),
		affinePartitioning: envutil.MustReadBool(envutil.GoBackendAffineSched, true),
		pinWorkers:         len(physCPUs) > 1 && envutil.MustReadBool(envutil.GoBackendPinWorkers, true),
		physCoreCPUs:       physCPUs,
	}
	s.maxParallelism.Store(int32(procs))
	s.gomaxprocs.Store(int32(procs))
	s.execGateCond = sync.NewCond(&s.execGateMu)
	return s
}

// IsSpinPoolEnabled reports whether adaptive spin-waiting is enabled on the intra-op queue.
func (s *Scheduler) IsSpinPoolEnabled() bool {
	return s.spinPoolEnabled
}

// WithSpinPool configures whether adaptive spin-waiting is enabled on the intra-op queue
// and returns s for chaining. Must be called at creation time before workers start executing.
func (s *Scheduler) WithSpinPool(enabled bool) *Scheduler {
	s.spinPoolEnabled = enabled
	return s
}

// Close shuts down the persistent intra-op and inter-op worker goroutines cleanly. Safe to call
// multiple times after all in-flight executions have drained.
func (s *Scheduler) Close() {
	if s == nil {
		return
	}
	s.closeOnce.Do(func() {
		// Disabling maxParallelism makes all entry points (SubmitInterOp, SaturateUpTo,
		// ParallelizeChunks, RunIntraOpTasks, WaitToStart, AcquireWholeChip) take their existing
		// !IsEnabled() fast path without adding an extra atomic load on hot paths, and prevents
		// ensureWorkersStarted() from lazily spawning workers after Close().
		s.execGateMu.Lock()
		s.closed = true
		s.maxParallelism.Store(0)
		if s.execGateCond != nil {
			s.execGateCond.Broadcast()
		}
		s.execGateMu.Unlock()
		if s.intraOpQueue != nil {
			s.intraOpQueue.Close()
		}
		if s.interOpQueue != nil {
			close(s.interOpQueue)
		}
	})
}

func (s *Scheduler) cachedGOMAXPROCS() int {
	if procs := int(s.gomaxprocs.Load()); procs > 0 {
		return procs
	}
	procs := max(runtime.GOMAXPROCS(0), 1)
	s.gomaxprocs.Store(int32(procs))
	return procs
}

// ensureWorkersStarted lazily starts the persistent worker goroutines on first parallel use.
func (s *Scheduler) ensureWorkersStarted() {
	s.initOnce.Do(func() {
		q := xsync.NewSpinChan[func(int) bool](defaultQueueSize).
			WithShouldSpin(func() bool {
				return s.numActiveCalls.Load() == 1
			})
		if !s.spinPoolEnabled {
			q.WithPauseIters(0).WithYieldIters(0)
		}
		s.intraOpQueue = q
		s.interOpQueue = make(chan func(), defaultQueueSize)
		s.wholeChipGate = make(chan struct{}, 1)
		// Size the intra-op pool strictly to maxInterCallParallelism()-1 helpers (the calling
		// goroutine is worker 0) so we never keep excess parked goroutines on SMT sibling
		// threads. If SetMaxParallelism later increases the limit, additional helpers are spawned
		// on demand.
		numIntra := max(s.maxInterCallParallelism()-1, 1)
		numInter := max(s.cachedGOMAXPROCS()-1, 1)
		s.maxInterOpWorkers = int32(numInter)
		s.execGateMu.Lock()
		s.spawnedIntraWorkers = numIntra
		s.execGateMu.Unlock()
		for workerID := 1; workerID <= numIntra; workerID++ {
			go s.workerLoop(workerID)
		}
		s.interOpWorkersAlive.Add(int32(numInter))
		for range numInter {
			go s.interOpWorkerLoop()
		}
	})
}

// workerLoop is the main loop of each persistent intra-op worker goroutine.
// Each worker has a stable 1-based workerID (caller goroutine is 0) used for
// worker-affine home-range partitioning across consecutive graph layers.
// Workers only spin between waves when they actually participated in the previous task
// (task() returned true); workers that received a cancelled helper park immediately so
// unneeded workers on partial-width waves do not burn CPU/power headroom.
func (s *Scheduler) workerLoop(workerID int) {
	if s.pinWorkers && workerID > 0 && workerID < len(s.physCoreCPUs) {
		runtime.LockOSThread()
		restore, ok := pinCurrentThreadToCPU(s.physCoreCPUs[workerID])
		if ok {
			defer func() {
				if restore != nil {
					restore()
				}
				runtime.UnlockOSThread()
			}()
		} else {
			runtime.UnlockOSThread()
		}
	}
	participated := false
	for {
		var (
			task func(int) bool
			ok   bool
		)
		if participated {
			task, ok = s.intraOpQueue.Receive()
		} else {
			task, ok = s.intraOpQueue.ReceiveWithSpin(0, 0, nil)
		}
		if !ok {
			return
		}
		participated = task(workerID)
	}
}

// interOpWorkerLoop executes coarse-grained inter-op branch tasks on a separate pool so
// parked inter-op branch executors (e.g., waiting on AcquireWholeChip or child barriers)
// never deplete the intra-op worker pool.
func (s *Scheduler) interOpWorkerLoop() {
	defer s.interOpWorkersAlive.Add(-1)
	for task := range s.interOpQueue {
		task()
	}
}

// IsEnabled returns whether parallelism is enabled (maxParallelism != 0).
func (s *Scheduler) IsEnabled() bool {
	return s.maxParallelism.Load() != 0
}

// IsUnlimited returns whether parallelism is unlimited (maxParallelism < 0).
func (s *Scheduler) IsUnlimited() bool {
	return s.maxParallelism.Load() < 0
}

// MaxParallelism returns the configured target for parallelism.
// If set to 0, parallelism is disabled.
// If set to -1, parallelism is unlimited.
func (s *Scheduler) MaxParallelism() int {
	return int(s.maxParallelism.Load())
}

// SetMaxParallelism sets the target maxParallelism.
//
// This should typically be configured before workers start executing; calling it dynamically
// safely wakes any executions parked in EnterExecution.
func (s *Scheduler) SetMaxParallelism(maxParallelism int) {
	s.execGateMu.Lock()
	if s.closed {
		s.execGateMu.Unlock()
		return
	}
	s.maxParallelism.Store(int32(maxParallelism))
	s.gomaxprocs.Store(int32(max(runtime.GOMAXPROCS(0), 1)))
	if s.intraOpQueue != nil && !s.intraOpQueue.IsClosed() {
		want := max(s.maxInterCallParallelism()-1, 1)
		if want > s.spawnedIntraWorkers {
			prev := s.spawnedIntraWorkers
			extra := want - prev
			s.spawnedIntraWorkers = want
			for i := range extra {
				go s.workerLoop(prev + 1 + i)
			}
		}
	}
	if s.execGateCond != nil {
		s.execGateCond.Broadcast()
	}
	s.execGateMu.Unlock()
}

// MaxIntraCallParallelism returns the configured per-call (intra-op + inter-op) worker cap.
// A value <= 0 means no separate cap (same limit as MaxParallelism).
func (s *Scheduler) MaxIntraCallParallelism() int {
	return int(s.maxIntraCallParallelism.Load())
}

// SetMaxIntraCallParallelism sets an upper bound on the number of workers used within any single
// Execute() call (intra-op + inter-op) without reducing inter-call concurrency in EnterExecution().
// Pass 0 (the default) to use the same limit as MaxParallelism.
func (s *Scheduler) SetMaxIntraCallParallelism(maxIntraCall int) {
	if maxIntraCall < 0 {
		maxIntraCall = 0
	}
	s.maxIntraCallParallelism.Store(int32(maxIntraCall))
}

// maxInterCallParallelism returns the total concurrency budget across all concurrent Execute() calls
// (not capped by maxIntraCallParallelism).
func (s *Scheduler) maxInterCallParallelism() int {
	maxP := int(s.maxParallelism.Load())
	if maxP == 0 {
		return 1
	}
	procs := s.cachedGOMAXPROCS()
	if maxP < 0 {
		return procs
	}
	return min(max(maxP, 1), procs)
}

func (s *Scheduler) pinCaller() func() {
	if !s.pinWorkers || len(s.physCoreCPUs) <= 1 || !s.IsEnabled() || s.maxInterCallParallelism() <= 1 {
		return nil
	}
	if !s.worker0Pinned.CompareAndSwap(false, true) {
		return nil
	}
	runtime.LockOSThread()
	restore, ok := pinCurrentThreadToCPU(s.physCoreCPUs[0])
	if !ok {
		runtime.UnlockOSThread()
		s.worker0Pinned.Store(false)
		return nil
	}
	return func() {
		if restore != nil {
			restore()
		}
		runtime.UnlockOSThread()
		s.worker0Pinned.Store(false)
	}
}

// EnterExecution registers the start of a top-level Executable.Execute() call (inter-call tracking).
// When maxParallelism > 0, it also throttles concurrent active executions to maxInterCallParallelism()
// so callers launching more concurrent requests than available cores do not oversubscribe the CPU.
// Note that maxIntraCallParallelism does NOT reduce this inter-call concurrency limit.
// It returns a function that must be deferred to unregister the call when Execute() finishes.
func (s *Scheduler) EnterExecution() func() {
	if s.maxParallelism.Load() > 0 {
		s.execGateMu.Lock()
		if s.execGateCond == nil {
			s.execGateCond = sync.NewCond(&s.execGateMu)
		}
		for s.maxParallelism.Load() > 0 && s.activeExecs >= s.maxInterCallParallelism() {
			s.execGateCond.Wait()
		}
		s.activeExecs++
		s.execGateMu.Unlock()
		s.numActiveCalls.Add(1)
		unpin := s.pinCaller()
		return func() {
			if unpin != nil {
				unpin()
			}
			s.numActiveCalls.Add(-1)
			s.execGateMu.Lock()
			s.activeExecs--
			s.execGateCond.Signal()
			s.execGateMu.Unlock()
		}
	}
	s.numActiveCalls.Add(1)
	unpin := s.pinCaller()
	return func() {
		if unpin != nil {
			unpin()
		}
		s.numActiveCalls.Add(-1)
	}
}

// EffectiveParallelism returns the target number of workers an operation within the current
// Execute() call should use, dynamically scaled by the number of concurrent active executions
// and capped by MaxIntraCallParallelism (when > 0):
//
//	min(maxIntraCallParallelism, max(1, maxInterCallParallelism / numActiveCalls))
func (s *Scheduler) EffectiveParallelism() int {
	total := s.maxInterCallParallelism()
	activeCalls := max(int(s.numActiveCalls.Load()), 1)
	eff := max(1, total/activeCalls)
	if intraCap := int(s.maxIntraCallParallelism.Load()); intraCap > 0 {
		eff = min(eff, intraCap)
	}
	return eff
}

// UnscaledParallelism returns the full target number of workers for a single Execute() call
// without dividing by numActiveCalls (still respecting MaxIntraCallParallelism when > 0).
// This is used by large operations that acquire the fair FIFO whole-chip gate via
// AcquireWholeChip() so each large op utilizes its allowed workers sequentially rather than
// thrashing shared L2/L3 caches concurrently.
func (s *Scheduler) UnscaledParallelism() int {
	total := s.maxInterCallParallelism()
	if intraCap := int(s.maxIntraCallParallelism.Load()); intraCap > 0 {
		return min(total, intraCap)
	}
	return total
}

// AcquireWholeChip acquires the fair FIFO whole-chip gate for a large operation so that
// concurrent large ops (across inter-op branches or concurrent Execute() calls) queue in
// strict FIFO order without starving or thrashing shared L2/L3 caches and SME units.
// The caller MUST call ReleaseWholeChip(acquired) when the operation finishes.
func (s *Scheduler) AcquireWholeChip() bool {
	if !s.IsEnabled() || s.UnscaledParallelism() <= 1 {
		return false
	}
	s.ensureWorkersStarted()
	s.wholeChipGate <- struct{}{}
	s.wholeChipHeld.Add(1)
	return true
}

// ReleaseWholeChip releases the whole-chip gate previously acquired via AcquireWholeChip.
func (s *Scheduler) ReleaseWholeChip(acquired bool) {
	if !acquired {
		return
	}
	s.wholeChipHeld.Add(-1)
	<-s.wholeChipGate
}

// IsWholeChipHeld reports whether a large operation currently holds the whole-chip gate.
func (s *Scheduler) IsWholeChipHeld() bool {
	return s.wholeChipHeld.Load() > 0
}

// IsBusy reports whether multiple top-level Execute() calls are active concurrently
// or a large operation holds the whole-chip gate.
func (s *Scheduler) IsBusy() bool {
	return s.numActiveCalls.Load() > 1 || s.wholeChipHeld.Load() > 0
}

// AdjustedMaxParallelism returns the effective parallelism for the current execution.
// It is an alias for EffectiveParallelism() kept for convenience across op implementations.
func (s *Scheduler) AdjustedMaxParallelism() int {
	return s.EffectiveParallelism()
}

// RunIntraOpTasks executes the given intra-op tasks for the current operation and waits for all
// of them to finish.
//
// Invariant (Deadlock-Free Work-Helping): The calling goroutine immediately participates in
// executing tasks from this slice itself at highest priority, while available persistent workers
// in the scheduler assist concurrently.
func (s *Scheduler) RunIntraOpTasks(tasks []func()) {
	n := len(tasks)
	if n == 0 {
		return
	}
	if n == 1 || !s.IsEnabled() {
		for _, task := range tasks {
			task()
		}
		return
	}

	eff := s.EffectiveParallelism()
	if s.IsUnlimited() {
		eff = s.UnscaledParallelism()
	}
	if eff <= 1 {
		for _, task := range tasks {
			task()
		}
		return
	}

	s.ensureWorkersStarted()

	var nextIdx atomic.Int32
	// Number of helper workers to recruit (the caller is 1 worker itself).
	numHelpers := min(n-1, eff-1)

	drainTasks := func() {
		for {
			idx := int(nextIdx.Add(1) - 1)
			if idx >= n {
				return
			}
			tasks[idx]()
		}
	}
	s.fanOut(numHelpers, drainTasks)
}

// ParallelizeChunks partitions [0, totalItems) into contiguous, cache-friendly ranges based on
// EffectiveParallelism() and minChunkSize, and executes fn(start, end) across the calling goroutine
// and available intra-op workers.
//
// Each worker processes contiguous ranges of items to prevent false sharing and preserve L1/L2
// cache locality. If EffectiveParallelism() <= 1 or totalItems <= minChunkSize, it calls
// fn(0, totalItems) directly inline with zero allocations.
func (s *Scheduler) ParallelizeChunks(totalItems, minChunkSize int, fn func(start, end int)) {
	s.ParallelizeChunksUpTo(totalItems, minChunkSize, 0, fn)
}

// ParallelizeChunksGuided partitions [0, totalItems) using shared-front guided self-scheduling
// without worker-affine home ranges. Use this for high-reuse multi-branch ops (such as large
// Concat->1x1 projections) whose aggregate input across all batch items exceeds L3, so all
// workers sweep the same batch item together and share its input in LLC instead of streaming
// all batch items concurrently from DRAM.
func (s *Scheduler) ParallelizeChunksGuided(totalItems, minChunkSize int, fn func(start, end int)) {
	s.parallelizeChunks(totalItems, minChunkSize, 0, false, fn)
}

// ParallelizeChunksUpTo is like ParallelizeChunks, but caps the total number of participating
// workers (including the calling goroutine) to maxWorkers when maxWorkers > 0.
// This is used by memory-bandwidth-bound ops (e.g. M == 1 decode) to avoid waking extra workers
// past DRAM saturation.
func (s *Scheduler) ParallelizeChunksUpTo(totalItems, minChunkSize, maxWorkers int, fn func(start, end int)) {
	s.parallelizeChunks(totalItems, minChunkSize, maxWorkers, s.affinePartitioning, fn)
}

func (s *Scheduler) parallelizeChunks(totalItems, minChunkSize, maxWorkers int, useAffine bool, fn func(start, end int)) {
	if totalItems <= 0 {
		return
	}
	minChunkSize = max(minChunkSize, 1)
	if !s.IsEnabled() || totalItems <= minChunkSize {
		fn(0, totalItems)
		return
	}

	numWorkers := s.EffectiveParallelism()
	if maxWorkers > 0 && maxWorkers < numWorkers {
		numWorkers = maxWorkers
	}
	if numWorkers <= 1 {
		fn(0, totalItems)
		return
	}
	if s.numActiveCalls.Load() > 1 {
		minChunkSize *= 4
	}

	maxChunksBySize := (totalItems + minChunkSize - 1) / minChunkSize
	if maxChunksBySize <= 1 {
		fn(0, totalItems)
		return
	}

	s.ensureWorkersStarted()

	numHelpers := min(maxChunksBySize-1, numWorkers-1)
	numSlots := numHelpers + 1

	// Worker-affine partitioning with lock-free work-stealing fallback:
	// Partition [0, totalItems) into numSlots contiguous home ranges so persistent worker k
	// consistently processes the same slice (e.g., same batch items b or channel blocks cb)
	// across consecutive layers, preserving private L2 and local-CCD L3 cache residency.
	// Fast cores that finish their home range steal remaining chunks from slower cores
	// (preventing straggler tails on hybrid P+E CPUs).
	// Only active on full-width waves (numSlots == numWorkers) so persistent workerIDs
	// map 1-to-1 to slots with zero modulo collisions on tiny partial waves.
	if useAffine && s.numActiveCalls.Load() <= 1 && numSlots == numWorkers && numSlots <= maxAffineSlots {
		var slots *[maxAffineSlots]affineSlot
		usingFast := s.fastAffineInUse.CompareAndSwap(false, true)
		if usingFast {
			slots = &s.fastAffineSlots
		} else if pooled := s.affineSlotsPool.Get(); pooled != nil {
			slots = pooled.(*[maxAffineSlots]affineSlot)
		} else {
			slots = new([maxAffineSlots]affineSlot)
		}
		defer func() {
			if usingFast {
				s.fastAffineInUse.Store(false)
			} else {
				s.affineSlotsPool.Put(slots)
			}
		}()

		for w := range numSlots {
			start := (w * totalItems) / numSlots
			end := ((w + 1) * totalItems) / numSlots
			slots[w].cur.Store(int64(start))
			slots[w].end = int64(end)
		}

		claimFrom := func(slotIdx int) (int, int, bool) {
			sl := &slots[slotIdx]
			end := sl.end
			for {
				cur := sl.cur.Load()
				rem := int(end - cur)
				if rem <= 0 {
					return 0, 0, false
				}
				chunk := max(minChunkSize, rem/8)
				if chunk > rem {
					chunk = rem
				}
				if sl.cur.CompareAndSwap(cur, cur+int64(chunk)) {
					return int(cur), int(cur) + chunk, true
				}
			}
		}

		drainAffine := func(workerID int) {
			home := workerID
			if home >= numSlots {
				home = workerID % numSlots
			}
			// Phase 1: drain this worker's own affine home range.
			for {
				start, end, ok := claimFrom(home)
				if !ok {
					break
				}
				fn(start, end)
			}
			// Phase 2: work-steal remaining chunks from other slots (staggered by home).
			for off := 1; off < numSlots; off++ {
				victim := (home + off) % numSlots
				for {
					start, end, ok := claimFrom(victim)
					if !ok {
						break
					}
					fn(start, end)
				}
			}
		}
		s.fanOutWithID(numHelpers, drainAffine)
		return
	}

	var nextIdx atomic.Int64

	// Guided self-scheduling (tapered chunks): early chunks are ~remaining/(2*numWorkers)
	// for cache locality and low atomic traffic, tapering down to minChunkSize at the tail
	// so slower cores (e.g. E-cores on hybrid x86/ARM64 CPUs) never hold a large tail chunk.
	divisor := 2 * numWorkers
	claimChunk := func() (int, int, bool) {
		for {
			cur := int(nextIdx.Load())
			rem := totalItems - cur
			if rem <= 0 {
				return 0, 0, false
			}
			chunk := max(minChunkSize, (rem+divisor-1)/divisor)
			if chunk > rem {
				chunk = rem
			}
			if nextIdx.CompareAndSwap(int64(cur), int64(cur+chunk)) {
				return cur, cur + chunk, true
			}
		}
	}

	drainChunks := func() {
		for {
			start, end, ok := claimChunk()
			if !ok {
				return
			}
			fn(start, end)
		}
	}
	s.fanOut(numHelpers, drainChunks)
}

// Saturate fans out workerFn across the calling goroutine and up to EffectiveParallelism()-1
// available scheduler workers (used by work-pulling ops like MatMul).
//
// Each workerFn pulls work from a shared queue until no work remains and then returns.
func (s *Scheduler) Saturate(workerFn func()) {
	s.SaturateUpTo(0, workerFn)
}

// SaturateUpTo is like Saturate, but caps the total number of participating workers
// (including the calling goroutine) to maxWorkers when maxWorkers > 0.
func (s *Scheduler) SaturateUpTo(maxWorkers int, workerFn func()) {
	if !s.IsEnabled() {
		workerFn()
		return
	}

	limit := s.EffectiveParallelism()
	if s.IsUnlimited() || s.wholeChipHeld.Load() > 0 {
		limit = s.UnscaledParallelism()
	}
	if maxWorkers > 0 && maxWorkers < limit {
		limit = maxWorkers
	}
	if limit <= 1 {
		workerFn()
		return
	}

	s.ensureWorkersStarted()
	s.fanOut(limit-1, workerFn)
}

const maxAffineSlots = 64

type affineSlot struct {
	cur atomic.Int64
	end int64
	_   [48]byte // cache-line padding to prevent false sharing between workers
}

// fanOut dispatches workerFn across the calling goroutine plus up to numHelpers persistent
// intra-op workers via s.intraOpQueue, cancels any unstarted helper slots once the caller
// finishes its share, and waits for all active helpers to finish before returning.
func (s *Scheduler) fanOut(numHelpers int, workerFn func()) {
	s.fanOutWithID(numHelpers, func(_ int) {
		workerFn()
	})
}

func (s *Scheduler) fanOutWithID(numHelpers int, workerFn func(workerID int)) {
	if numHelpers <= 0 {
		workerFn(0)
		return
	}
	// If an inter-op branch goroutine (not the caller pinned in EnterExecution) initiates a
	// parallel wave while the main caller is parked on wg.Wait(), pin it to physical core 0
	// for the wave so worker 0 never collides with pinned helpers on cores 1..N-1.
	if s.pinWorkers && len(s.physCoreCPUs) > 1 && s.activeInterOpWorkers.Load() > 0 && s.fanOutWorker0Pinned.CompareAndSwap(false, true) {
		runtime.LockOSThread()
		restore, _ := pinCurrentThreadToCPU(s.physCoreCPUs[0])
		defer func() {
			if restore != nil {
				restore()
			}
			runtime.UnlockOSThread()
			s.fanOutWorker0Pinned.Store(false)
		}()
	}
	s.activeIntraOp.Add(1)
	defer s.activeIntraOp.Add(-1)

	hook := s.waveHook.Load()
	var (
		helperWorkerFn = workerFn
		helperIDGen    atomic.Int32
		liveWorkers    atomic.Int32
	)
	if hook != nil {
		liveWorkers.Store(1) // coordinator goroutine
		if hook.OnConcurrency != nil && hook.NowNs != nil {
			hook.OnConcurrency(hook.NowNs(), 1)
		}
		helperWorkerFn = func(workerID int) {
			if hook.LabelCtx != nil {
				pprof.SetGoroutineLabels(hook.LabelCtx)
				defer pprof.SetGoroutineLabels(emptyLabelCtx)
			}
			wID := helperIDGen.Add(1)
			if hook.OnConcurrency != nil && hook.NowNs != nil {
				hook.OnConcurrency(hook.NowNs(), liveWorkers.Add(1))
			}
			var startNs int64
			if hook.OnHelperSpan != nil && hook.NowNs != nil {
				startNs = hook.NowNs()
			}
			t0 := time.Now()
			workerFn(workerID)
			durNs := time.Since(t0).Nanoseconds()
			if hook.WorkerCPUNs != nil {
				hook.WorkerCPUNs.Add(durNs)
			}
			if hook.OnHelperSpan != nil {
				hook.OnHelperSpan(wID, startNs, durNs)
			}
			if hook.OnConcurrency != nil && hook.NowNs != nil {
				hook.OnConcurrency(hook.NowNs(), liveWorkers.Add(-1))
			}
		}
	}

	if s.spinPoolEnabled && s.numActiveCalls.Load() <= 1 {
		// Dekker-ordered active/cancelled barrier:
		//   Helper:      active.Add(1) -> cancelled.Load()
		//   Coordinator: cancelled.Store(true) -> active.Load()
		// Guarantees that either the coordinator waits for the helper, or the helper observes
		// cancelled == true and exits without invoking workerFn (zero CAS retry loops).
		var active atomic.Int32
		var cancelled atomic.Bool
		helperFn := func(workerID int) bool {
			active.Add(1)
			if cancelled.Load() {
				active.Add(-1)
				return false
			}
			defer active.Add(-1)
			helperWorkerFn(workerID)
			return true
		}
		s.intraOpQueue.TrySendMany(helperFn, numHelpers)

		defer func() {
			cancelled.Store(true)
			for i := 0; active.Load() != 0; i++ {
				if i < xsync.DefaultSpinPauseIters {
					xsync.CPUPause()
				} else {
					runtime.Gosched()
				}
			}
		}()
		workerFn(0)
		return
	}

	// Non-spinning join (sync.WaitGroup) when spinning is disabled or concurrent Execute() calls overlap.
	var wg sync.WaitGroup
	var unstarted atomic.Int32
	unstarted.Store(int32(numHelpers))
	wg.Add(numHelpers)

	decrementUnstarted := func() bool {
		for {
			u := unstarted.Load()
			if u <= 0 {
				return false
			}
			if unstarted.CompareAndSwap(u, u-1) {
				return true
			}
		}
	}
	cancelUnstarted := func() {
		for {
			u := unstarted.Load()
			if u <= 0 {
				return
			}
			if unstarted.CompareAndSwap(u, 0) {
				wg.Add(-int(u))
				return
			}
		}
	}

	helperFn := func(workerID int) bool {
		if !decrementUnstarted() {
			return false
		}
		defer wg.Done()
		helperWorkerFn(workerID)
		return true
	}
	sent := s.intraOpQueue.TrySendMany(helperFn, numHelpers)
	for range numHelpers - sent {
		if decrementUnstarted() {
			wg.Done()
		}
	}

	defer func() {
		cancelUnstarted()
		wg.Wait()
	}()
	workerFn(0)
}

// SubmitInterOp enqueues a coarse-grained inter-op task (such as a ready branch in executeParallel)
// to be executed by an available persistent worker when no higher-priority intra-op tasks are waiting.
// It returns true if an inter-op worker slot was claimed and the task was enqueued, or false if
// parallelism is disabled, the scheduler is closed, the inter-op worker budget is full, intra-op
// tasks are already waiting, or the queue is full (so the caller can execute the branch locally
// or leave it in readyQueue).
func (s *Scheduler) SubmitInterOp(task func()) bool {
	if !s.IsEnabled() || s.EffectiveParallelism() <= 1 {
		return false
	}
	s.ensureWorkersStarted()
	if s.intraOpQueue.Len() > 0 || s.activeIntraOp.Load() > 0 {
		return false
	}
	maxInterOp := min(s.maxInterOpWorkers, int32(max(s.EffectiveParallelism()-1, 1)))
	for {
		curr := s.activeInterOpWorkers.Load()
		if curr >= maxInterOp {
			return false
		}
		if s.activeInterOpWorkers.CompareAndSwap(curr, curr+1) {
			break
		}
	}
	wrapped := func() {
		defer s.activeInterOpWorkers.Add(-1)
		task()
	}
	select {
	case s.interOpQueue <- wrapped:
		return true
	default:
		s.activeInterOpWorkers.Add(-1)
		return false
	}
}

// WaitToStart runs the task using an available worker from the intra-op queue, or inline if
// parallelism is disabled or the queue is full.
//
// Prefer ParallelizeChunks or RunIntraOpTasks for new intra-op code so the calling goroutine
// participates in work-helping automatically.
func (s *Scheduler) WaitToStart(task func()) {
	if !s.IsEnabled() || s.EffectiveParallelism() <= 1 {
		task()
		return
	}
	s.ensureWorkersStarted()
	if !s.intraOpQueue.TrySend(func(_ int) bool {
		task()
		return true
	}) {
		// If the queue is full or closed, run inline on the caller goroutine (work-helping).
		task()
	}
}
