// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package xsync

import (
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	// closedBit is stored in the MSB of SpinChan.tail when Close() is called.
	// Encoding closure in tail lets TrySend / TrySendMany check closure with zero
	// extra atomic operations and gives receivers an exact, linearizable final tail
	// position to drain before reporting EOF.
	closedBit = uint64(1) << 63

	// cancelCheckMask controls how often the tight hardware spin loop polls an
	// external cancellation channel (every 64 PAUSE iterations ≈ 300-1000 ns),
	// keeping select overhead negligible on the hot path.
	cancelCheckMask = 63
)

// paddedAtomicUint64 isolates each ring-buffer sequence number onto its own
// 64-byte cache line to avoid false sharing when multiple workers pop adjacent slots.
type paddedAtomicUint64 struct {
	v atomic.Uint64
	_ [56]byte
}

// SpinChan is a bounded, lock-free multi-producer multi-consumer (MPMC) channel
// with adaptive three-phase spin-before-park receiving.
//
// Compared to Go's built-in chan, SpinChan avoids OS futex sleep/wakeup latency
// (~15-25 µs) when producers and consumers exchange bursts of work separated by
// short gaps (e.g., 10-40 µs between consecutive neural-network ops):
//
//  1. Tight spin (pauseIters iterations of CPUPause()):
//     Receivers poll the lock-free ring buffer with hardware spin-wait hints
//     (PAUSE on amd64, ISB on arm64), observing new items in ~100-300 ns with
//     zero mutexes and zero syscalls.
//  2. Cooperative yield (yieldIters iterations of runtime.Gosched()):
//     Briefly yields the Go processor so GC or other goroutines make progress.
//  3. Park (0% CPU):
//     Parks on a per-waiter channel (LIFO wakeup order for warmer CPU caches)
//     and supports immediate wake on Close() or an external cancellation channel
//     with zero goroutine leaks.
//
// Configure optional parameters using the builder methods before sharing the channel:
//
//	ch := xsync.NewSpinChan[func()](1024).
//	    WithPauseIters(4000).
//	    WithYieldIters(4).
//	    WithShouldSpin(pred).
//	    WithCancel(ctx.Done())
type SpinChan[T any] struct {
	// --- Producer-side hot cache line ---
	// Bit 63 is closedBit; bits [0..62] hold the monotonically increasing tail index.
	tail atomic.Uint64
	_    [56]byte

	// --- Consumer-side hot cache line ---
	head atomic.Uint64
	_    [56]byte

	// --- Read-mostly immutable ring storage and config ---
	seqs       []paddedAtomicUint64
	vals       []T
	mask       uint64
	pauseIters int
	yieldIters int
	shouldSpin func() bool
	cancel     <-chan struct{}

	// --- Receiver parking state (isolated from hot head/tail cache lines) ---
	_           [56]byte
	parkedRecv  atomic.Int32
	_           [60]byte
	recvParkMu  sync.Mutex
	recvWaiters []chan struct{}

	// --- Sender parking state ---
	_           [56]byte
	parkedSend  atomic.Int32
	_           [60]byte
	sendParkMu  sync.Mutex
	sendWaiters []chan struct{}
}

// NewSpinChan creates a new SpinChan with at least the requested buffer capacity
// (rounded up to the next power of 2, minimum 2).
//
// By default, pauseIters is DefaultSpinPauseIters and yieldIters is
// DefaultSpinYieldIters. Use WithPauseIters / WithYieldIters / WithShouldSpin /
// WithCancel to customize behavior before sharing the channel across goroutines.
func NewSpinChan[T any](capacity int) *SpinChan[T] {
	capPow2 := nextPowerOfTwo(max(capacity, 2))
	c := &SpinChan[T]{
		seqs:       make([]paddedAtomicUint64, capPow2),
		vals:       make([]T, capPow2),
		mask:       uint64(capPow2 - 1),
		pauseIters: DefaultSpinPauseIters,
		yieldIters: DefaultSpinYieldIters,
	}
	for i := range capPow2 {
		c.seqs[i].v.Store(uint64(i))
	}
	return c
}

func nextPowerOfTwo(n int) int {
	if n <= 2 {
		return 2
	}
	return 1 << bits.Len(uint(n-1))
}

// WithPauseIters configures the number of hardware CPUPause() iterations a receiver
// performs before yielding. Passing 0 disables tight hardware spinning.
// Must be called before sharing the channel across goroutines.
func (c *SpinChan[T]) WithPauseIters(iters int) *SpinChan[T] {
	c.pauseIters = max(iters, 0)
	return c
}

// WithYieldIters configures the number of cooperative runtime.Gosched() iterations a
// receiver performs after tight spinning and before parking at 0% CPU.
// Must be called before sharing the channel across goroutines.
func (c *SpinChan[T]) WithYieldIters(iters int) *SpinChan[T] {
	c.yieldIters = max(iters, 0)
	return c
}

// WithShouldSpin configures an optional predicate consulted before a receiver enters
// the spin/yield phases. When fn returns false, receivers park immediately at 0% CPU
// without spinning (e.g., when no computation is currently active).
// Must be called before sharing the channel across goroutines.
func (c *SpinChan[T]) WithShouldSpin(fn func() bool) *SpinChan[T] {
	c.shouldSpin = fn
	return c
}

// WithCancel attaches an external cancellation channel (such as ctx.Done() or
// Latch.WaitChan()). When cancel is closed, blocked or spinning Send/Receive calls
// abort promptly and return false.
// Must be called before sharing the channel across goroutines.
func (c *SpinChan[T]) WithCancel(cancel <-chan struct{}) *SpinChan[T] {
	c.cancel = cancel
	return c
}

// Cap returns the buffer capacity of the channel (always a power of 2 >= 2).
func (c *SpinChan[T]) Cap() int {
	return len(c.vals)
}

// Len returns an approximate count of items currently buffered in the channel.
func (c *SpinChan[T]) Len() int {
	tail := c.tail.Load() &^ closedBit
	head := c.head.Load()
	if tail <= head {
		return 0
	}
	diff := int(tail - head)
	if diff > len(c.vals) {
		return len(c.vals)
	}
	return diff
}

// IsClosed reports whether Close() has been called on the channel.
func (c *SpinChan[T]) IsClosed() bool {
	return c.tail.Load()&closedBit != 0
}

// Close closes the channel and wakes all parked receivers and senders.
// Safe to call multiple times concurrently. Subsequent Send/TrySend calls return false;
// receivers continue draining any buffered items before returning (zero, false).
func (c *SpinChan[T]) Close() {
	if c.tail.Or(closedBit)&closedBit != 0 {
		return
	}
	c.wakeAllReceivers()
	c.wakeAllSenders()
}

// TrySend attempts to enqueue value without blocking.
// Returns true if value was enqueued, or false if the channel is full, closed, or cancelled.
func (c *SpinChan[T]) TrySend(value T) bool {
	if c.isCancelled(nil) {
		return false
	}
	for {
		pos := c.tail.Load()
		if pos&closedBit != 0 {
			return false
		}
		idx := pos & c.mask
		seq := c.seqs[idx].v.Load()
		diff := int64(seq) - int64(pos)
		if diff == 0 {
			if c.tail.CompareAndSwap(pos, pos+1) {
				c.vals[idx] = value
				c.seqs[idx].v.Store(pos + 1)
				c.wakeReceivers(1)
				return true
			}
		} else if diff < 0 {
			return false
		}
	}
}

// TrySendMany atomically enqueues up to count copies of value without blocking, using
// a single tail CAS and a single receiver wake check.
// Returns the number of copies actually enqueued (0 if count <= 0, full, closed, or cancelled).
func (c *SpinChan[T]) TrySendMany(value T, count int) int {
	if count <= 0 {
		return 0
	}
	if count == 1 {
		if c.TrySend(value) {
			return 1
		}
		return 0
	}
	if c.isCancelled(nil) {
		return 0
	}
	maxBatch := min(count, len(c.vals))
	for {
		pos := c.tail.Load()
		if pos&closedBit != 0 {
			return 0
		}
		seq0 := c.seqs[pos&c.mask].v.Load()
		diff0 := int64(seq0) - int64(pos)
		if diff0 < 0 {
			return 0
		}
		if diff0 > 0 {
			continue
		}
		n := 1
		for n < maxBatch {
			p := pos + uint64(n)
			if c.seqs[p&c.mask].v.Load() != p {
				break
			}
			n++
		}
		if c.tail.CompareAndSwap(pos, pos+uint64(n)) {
			for k := range uint64(n) {
				p := pos + k
				idx := p & c.mask
				c.vals[idx] = value
				c.seqs[idx].v.Store(p + 1)
			}
			c.wakeReceivers(n)
			return n
		}
	}
}

// Send enqueues value, blocking if the buffer is full until space becomes available,
// the channel is closed, or the channel's cancel channel closes.
// Returns true if value was enqueued, or false if closed or cancelled.
func (c *SpinChan[T]) Send(value T) bool {
	return c.SendWithCancel(value, nil)
}

// SendWithCancel is like Send, also aborting and returning false if cancel is closed.
func (c *SpinChan[T]) SendWithCancel(value T, cancel <-chan struct{}) bool {
	for {
		if c.isCancelled(cancel) {
			return false
		}
		if c.TrySend(value) {
			return true
		}
		if c.IsClosed() {
			return false
		}
		if c.parkSender(cancel) {
			return false
		}
	}
}

// TryReceive attempts to dequeue one item without spinning or blocking.
// Returns (value, true) if an item was received, or (zero, false) if currently empty.
func (c *SpinChan[T]) TryReceive() (T, bool) {
	for {
		pos := c.head.Load()
		idx := pos & c.mask
		seq := c.seqs[idx].v.Load()
		diff := int64(seq) - int64(pos+1)
		if diff == 0 {
			if c.head.CompareAndSwap(pos, pos+1) {
				val := c.vals[idx]
				var zero T
				c.vals[idx] = zero // clear reference for GC
				c.seqs[idx].v.Store(pos + c.mask + 1)
				c.wakeSenders(1)
				return val, true
			}
		} else if diff < 0 {
			var zero T
			return zero, false
		}
	}
}

// Receive blocks until an item is available, the channel is closed and drained,
// or the channel's cancel channel closes.
// Uses the spin/yield budget configured via WithPauseIters / WithYieldIters / WithShouldSpin.
func (c *SpinChan[T]) Receive() (T, bool) {
	return c.ReceiveWithSpin(c.pauseIters, c.yieldIters, nil)
}

// ReceiveWithCancel is like Receive, also aborting and returning (zero, false) if cancel closes.
func (c *SpinChan[T]) ReceiveWithCancel(cancel <-chan struct{}) (T, bool) {
	return c.ReceiveWithSpin(c.pauseIters, c.yieldIters, cancel)
}

// ReceiveWithSpin receives one item using an explicit per-call spin/yield budget and
// optional per-call cancellation channel (combined with any channel-wide WithCancel).
// Passing pauseIters=0, yieldIters=0 skips spinning and parks immediately when empty.
func (c *SpinChan[T]) ReceiveWithSpin(pauseIters, yieldIters int, cancel <-chan struct{}) (T, bool) {
	// Fast path: item already buffered.
	if val, ok := c.TryReceive(); ok {
		return val, true
	}
	if c.isClosedAndDrained() || c.isCancelled(cancel) {
		var zero T
		return zero, false
	}

	// Phases 1 & 2: adaptive spin -> yield while allowed.
	if (pauseIters > 0 || yieldIters > 0) && c.allowSpin() {
		val, ok, done := c.spinReceive(pauseIters, yieldIters, cancel)
		if ok {
			return val, true
		}
		if done {
			var zero T
			return zero, false
		}
	}

	// Phase 3: park at 0% CPU until woken by a sender, Close(), or cancellation.
	for {
		if val, ok := c.TryReceive(); ok {
			return val, true
		}
		if c.isClosedAndDrained() || c.isCancelled(cancel) {
			var zero T
			return zero, false
		}
		// If a producer already reserved a tail slot and is finishing its write,
		// pause/yield briefly rather than parking.
		if c.hasInFlightSend() {
			runtime.Gosched()
			continue
		}
		if c.parkReceiver(cancel) {
			var zero T
			return zero, false
		}
	}
}

// spinReceive executes Phase 1 (hardware PAUSE/ISB spin) and Phase 2 (cooperative yield).
// Returns (val, true, false) on success, (zero, false, true) if closed+drained or cancelled,
// or (zero, false, false) when the caller should proceed to Phase 3 (park).
func (c *SpinChan[T]) spinReceive(pauseIters, yieldIters int, cancel <-chan struct{}) (val T, ok bool, done bool) {
	initTail := c.tail.Load()
	inFlight := initTail&closedBit != 0 || c.head.Load() < initTail

	// Phase 1: tight hardware-hinted spin watching only tail (a single shared read-only
	// cache line while the queue is empty).
	for i := range pauseIters {
		if !inFlight {
			CPUPause()
		}
		curTail := c.tail.Load()
		if inFlight || curTail != initTail {
			inFlight = false
			if val, ok = c.TryReceive(); ok {
				return val, true, false
			}
			tailPos := curTail &^ closedBit
			if curTail&closedBit != 0 && c.head.Load() >= tailPos {
				return val, false, true
			}
			// If a wave arrived (curTail != initTail) and was already completely claimed
			// by other workers (head >= tailPos), stop spinning and park immediately so
			// unneeded workers on partial-width waves do not burn CPU/power headroom.
			if curTail != initTail && c.head.Load() >= tailPos {
				return val, false, false
			}
			if c.head.Load() < tailPos {
				// Producer reserved tail and is finishing its slot write; pause and retry.
				CPUPause()
				inFlight = true
			}
		}
		if i&cancelCheckMask == cancelCheckMask && c.isCancelled(cancel) {
			return val, false, true
		}
	}

	// Phase 2: short cooperative yield so Go GC and other goroutines make progress.
	for range yieldIters {
		runtime.Gosched()
		if val, ok = c.TryReceive(); ok {
			return val, true, false
		}
		if c.isClosedAndDrained() || c.isCancelled(cancel) {
			return val, false, true
		}
	}
	return val, false, false
}

func (c *SpinChan[T]) allowSpin() bool {
	return c.shouldSpin == nil || c.shouldSpin()
}

func (c *SpinChan[T]) isClosedAndDrained() bool {
	tail := c.tail.Load()
	return tail&closedBit != 0 && c.head.Load() >= (tail&^closedBit)
}

func (c *SpinChan[T]) hasInFlightSend() bool {
	tailPos := c.tail.Load() &^ closedBit
	return c.head.Load() < tailPos
}

func (c *SpinChan[T]) isCancelled(cancel <-chan struct{}) bool {
	if c.cancel != nil {
		select {
		case <-c.cancel:
			return true
		default:
		}
	}
	if cancel != nil {
		select {
		case <-cancel:
			return true
		default:
		}
	}
	return false
}

var waitChPool = sync.Pool{
	New: func() any {
		return make(chan struct{}, 1)
	},
}

// parkReceiver registers the caller in recvWaiters (with Dekker ordering against
// wakeReceivers) and blocks until woken or cancelled. Returns true if cancelled.
func (c *SpinChan[T]) parkReceiver(cancel <-chan struct{}) bool {
	c.recvParkMu.Lock()
	// Increment parkedRecv BEFORE re-checking tail/head (Dekker pair with wakeReceivers).
	c.parkedRecv.Add(1)
	tail := c.tail.Load()
	if tail&closedBit != 0 || c.head.Load() < tail {
		c.parkedRecv.Add(-1)
		c.recvParkMu.Unlock()
		return false
	}
	if c.isCancelled(cancel) {
		c.parkedRecv.Add(-1)
		c.recvParkMu.Unlock()
		return true
	}
	waitCh := waitChPool.Get().(chan struct{})
	c.recvWaiters = append(c.recvWaiters, waitCh)
	c.recvParkMu.Unlock()

	if c.cancel == nil && cancel == nil {
		<-waitCh
		waitChPool.Put(waitCh)
		return false
	}
	select {
	case <-waitCh:
		waitChPool.Put(waitCh)
		return false
	case <-c.cancel:
		c.cleanupCancelledReceiver(waitCh)
		return true
	case <-cancel:
		c.cleanupCancelledReceiver(waitCh)
		return true
	}
}

func (c *SpinChan[T]) cleanupCancelledReceiver(waitCh chan struct{}) {
	c.recvParkMu.Lock()
	found := false
	for i, w := range c.recvWaiters {
		if w == waitCh {
			last := len(c.recvWaiters) - 1
			c.recvWaiters[i] = c.recvWaiters[last]
			c.recvWaiters[last] = nil
			c.recvWaiters = c.recvWaiters[:last]
			c.parkedRecv.Add(-1)
			found = true
			break
		}
	}
	// If wakeReceivers already popped waitCh and sent a token while holding recvParkMu,
	// drain the token before returning waitCh to the pool and forward the wakeup to
	// another parked receiver so no buffered item is stranded.
	if !found {
		select {
		case <-waitCh:
		default:
		}
		if len(c.recvWaiters) > 0 {
			last := len(c.recvWaiters) - 1
			w := c.recvWaiters[last]
			c.recvWaiters[last] = nil
			c.recvWaiters = c.recvWaiters[:last]
			c.parkedRecv.Add(-1)
			w <- struct{}{}
		}
	}
	c.recvParkMu.Unlock()
	waitChPool.Put(waitCh)
}

// wakeReceivers wakes up to n parked receivers in LIFO order (warmest CPU caches first).
func (c *SpinChan[T]) wakeReceivers(n int) {
	if c.parkedRecv.Load() == 0 {
		return
	}
	c.recvParkMu.Lock()
	for n > 0 && len(c.recvWaiters) > 0 {
		last := len(c.recvWaiters) - 1
		w := c.recvWaiters[last]
		c.recvWaiters[last] = nil
		c.recvWaiters = c.recvWaiters[:last]
		c.parkedRecv.Add(-1)
		w <- struct{}{}
		n--
	}
	c.recvParkMu.Unlock()
}

func (c *SpinChan[T]) wakeAllReceivers() {
	c.recvParkMu.Lock()
	for i, w := range c.recvWaiters {
		c.recvWaiters[i] = nil
		w <- struct{}{}
	}
	c.parkedRecv.Add(-int32(len(c.recvWaiters)))
	c.recvWaiters = c.recvWaiters[:0]
	c.recvParkMu.Unlock()
}

// parkSender registers the caller in sendWaiters (with Dekker ordering against
// wakeSenders) and blocks until space frees up, Close(), or cancel. Returns true if cancelled.
func (c *SpinChan[T]) parkSender(cancel <-chan struct{}) bool {
	c.sendParkMu.Lock()
	c.parkedSend.Add(1)
	pos := c.tail.Load()
	if pos&closedBit != 0 || int64(c.seqs[pos&c.mask].v.Load())-int64(pos) >= 0 {
		c.parkedSend.Add(-1)
		c.sendParkMu.Unlock()
		return false
	}
	if c.isCancelled(cancel) {
		c.parkedSend.Add(-1)
		c.sendParkMu.Unlock()
		return true
	}
	waitCh := waitChPool.Get().(chan struct{})
	c.sendWaiters = append(c.sendWaiters, waitCh)
	c.sendParkMu.Unlock()

	if c.cancel == nil && cancel == nil {
		<-waitCh
		waitChPool.Put(waitCh)
		return false
	}
	select {
	case <-waitCh:
		waitChPool.Put(waitCh)
		return false
	case <-c.cancel:
		c.cleanupCancelledSender(waitCh)
		return true
	case <-cancel:
		c.cleanupCancelledSender(waitCh)
		return true
	}
}

func (c *SpinChan[T]) cleanupCancelledSender(waitCh chan struct{}) {
	c.sendParkMu.Lock()
	found := false
	for i, w := range c.sendWaiters {
		if w == waitCh {
			last := len(c.sendWaiters) - 1
			c.sendWaiters[i] = c.sendWaiters[last]
			c.sendWaiters[last] = nil
			c.sendWaiters = c.sendWaiters[:last]
			c.parkedSend.Add(-1)
			found = true
			break
		}
	}
	if !found {
		select {
		case <-waitCh:
		default:
		}
		if len(c.sendWaiters) > 0 {
			last := len(c.sendWaiters) - 1
			w := c.sendWaiters[last]
			c.sendWaiters[last] = nil
			c.sendWaiters = c.sendWaiters[:last]
			c.parkedSend.Add(-1)
			w <- struct{}{}
		}
	}
	c.sendParkMu.Unlock()
	waitChPool.Put(waitCh)
}

func (c *SpinChan[T]) wakeSenders(n int) {
	if c.parkedSend.Load() == 0 {
		return
	}
	c.sendParkMu.Lock()
	for n > 0 && len(c.sendWaiters) > 0 {
		last := len(c.sendWaiters) - 1
		w := c.sendWaiters[last]
		c.sendWaiters[last] = nil
		c.sendWaiters = c.sendWaiters[:last]
		c.parkedSend.Add(-1)
		w <- struct{}{}
		n--
	}
	c.sendParkMu.Unlock()
}

func (c *SpinChan[T]) wakeAllSenders() {
	c.sendParkMu.Lock()
	for i, w := range c.sendWaiters {
		c.sendWaiters[i] = nil
		w <- struct{}{}
	}
	c.parkedSend.Add(-int32(len(c.sendWaiters)))
	c.sendWaiters = c.sendWaiters[:0]
	c.sendParkMu.Unlock()
}
