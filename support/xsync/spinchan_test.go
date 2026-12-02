// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package xsync

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSpinChanBasic(t *testing.T) {
	ch := NewSpinChan[int](5).
		WithPauseIters(100).
		WithYieldIters(2)
	if ch.Cap() != 8 {
		t.Fatalf("Cap() = %d, want 8 (next power of 2 >= 5)", ch.Cap())
	}
	if ch.Len() != 0 {
		t.Fatalf("Len() = %d, want 0", ch.Len())
	}

	for i := range 8 {
		if !ch.TrySend(i) {
			t.Fatalf("TrySend(%d) failed unexpectedly", i)
		}
	}
	if ch.TrySend(99) {
		t.Fatalf("TrySend on full channel succeeded unexpectedly")
	}
	if ch.Len() != 8 {
		t.Fatalf("Len() = %d, want 8", ch.Len())
	}

	for i := range 8 {
		v, ok := ch.TryReceive()
		if !ok || v != i {
			t.Fatalf("TryReceive() = (%d, %v), want (%d, true)", v, ok, i)
		}
	}
	if _, ok := ch.TryReceive(); ok {
		t.Fatalf("TryReceive on empty channel succeeded unexpectedly")
	}

	// Test TrySendMany + Close + Drain.
	n := ch.TrySendMany(42, 6)
	if n != 6 {
		t.Fatalf("TrySendMany(42, 6) = %d, want 6", n)
	}
	n2 := ch.TrySendMany(7, 5)
	if n2 != 2 {
		t.Fatalf("TrySendMany(7, 5) on 2 remaining slots = %d, want 2", n2)
	}
	ch.Close()
	ch.Close() // idempotent
	if !ch.IsClosed() {
		t.Fatalf("IsClosed() = false after Close()")
	}
	if ch.TrySend(1) || ch.Send(1) || ch.TrySendMany(1, 2) != 0 {
		t.Fatalf("Send after Close() must fail")
	}

	// Drain all 8 buffered items before observing EOF.
	for i := range 8 {
		v, ok := ch.Receive()
		want := 42
		if i >= 6 {
			want = 7
		}
		if !ok || v != want {
			t.Fatalf("drain[%d] = (%d, %v), want (%d, true)", i, v, ok, want)
		}
	}
	if v, ok := ch.Receive(); ok || v != 0 {
		t.Fatalf("post-drain Receive() = (%d, %v), want (0, false)", v, ok)
	}
}

func TestSpinChanMPMCStress(t *testing.T) {
	const (
		numProducers    = 6
		numConsumers    = 8
		itemsPerProd    = 2000
		totalItems      = numProducers * itemsPerProd
		channelCapacity = 64
	)

	var spinFlag atomic.Bool
	spinFlag.Store(true)
	ch := NewSpinChan[int](channelCapacity).
		WithPauseIters(200).
		WithYieldIters(2).
		WithShouldSpin(spinFlag.Load)

	var sumReceived atomic.Int64
	var countReceived atomic.Int64

	var consWG sync.WaitGroup
	consWG.Add(numConsumers)
	for range numConsumers {
		go func() {
			defer consWG.Done()
			for {
				v, ok := ch.Receive()
				if !ok {
					return
				}
				sumReceived.Add(int64(v))
				countReceived.Add(1)
			}
		}()
	}

	var prodWG sync.WaitGroup
	prodWG.Add(numProducers)
	var expectedSum atomic.Int64
	for p := range numProducers {
		go func(id int) {
			defer prodWG.Done()
			base := id * itemsPerProd
			var localSum int64
			for i := range itemsPerProd {
				val := base + i + 1
				if !ch.Send(val) {
					t.Errorf("producer %d: Send(%d) failed", id, val)
					return
				}
				localSum += int64(val)
				if i == itemsPerProd/2 {
					spinFlag.Store(false) // exercise transition to parked mode mid-flight
				}
			}
			expectedSum.Add(localSum)
		}(p)
	}

	prodWG.Wait()
	ch.Close()
	consWG.Wait()

	if got := countReceived.Load(); got != totalItems {
		t.Fatalf("received %d items, want %d", got, totalItems)
	}
	if got, want := sumReceived.Load(), expectedSum.Load(); got != want {
		t.Fatalf("sum = %d, want %d", got, want)
	}
}

func TestSpinChanConcurrentSendAndClose(t *testing.T) {
	for iter := range 20 {
		ch := NewSpinChan[int](32).WithPauseIters(50).WithYieldIters(1)
		var sent atomic.Int64
		var recv atomic.Int64

		var consWG sync.WaitGroup
		consWG.Add(4)
		for range 4 {
			go func() {
				defer consWG.Done()
				for {
					v, ok := ch.Receive()
					if !ok {
						return
					}
					recv.Add(int64(v))
				}
			}()
		}

		var prodWG sync.WaitGroup
		prodWG.Add(4)
		for range 4 {
			go func() {
				defer prodWG.Done()
				for range 200 {
					if ch.Send(1) {
						sent.Add(1)
					} else {
						return
					}
				}
			}()
		}

		// Close mid-stream while producers are actively sending.
		time.Sleep(time.Microsecond * time.Duration(50+iter*10))
		ch.Close()

		prodWG.Wait()
		consWG.Wait()

		if sent.Load() != recv.Load() {
			t.Fatalf("iter %d: sent=%d != recv=%d", iter, sent.Load(), recv.Load())
		}
	}
}

func TestSpinChanExternalCancel(t *testing.T) {
	t.Run("ChannelWideCancel", func(t *testing.T) {
		cancel := make(chan struct{})
		ch := NewSpinChan[int](4).
			WithPauseIters(200).
			WithYieldIters(2).
			WithCancel(cancel)

		// Receiver blocked on empty channel.
		recvDone := make(chan bool, 1)
		go func() {
			_, ok := ch.Receive()
			recvDone <- ok
		}()

		// Give receiver time to park.
		time.Sleep(time.Millisecond)
		close(cancel)

		select {
		case ok := <-recvDone:
			if ok {
				t.Fatalf("expected Receive to return false on cancel")
			}
		case <-time.After(time.Second):
			t.Fatalf("Receive did not wake on WithCancel")
		}
	})

	t.Run("PerCallCancelAndWakeForwarding", func(t *testing.T) {
		// Verify that if one receiver cancels concurrently with a Send, another parked
		// receiver still gets woken and receives the item (no stranded wakeup).
		ch := NewSpinChan[int](16).WithPauseIters(0).WithYieldIters(0)

		for round := range 50 {
			cancelA := make(chan struct{})
			cancelB := make(chan struct{})
			got := make(chan int, 2)

			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				if v, ok := ch.ReceiveWithCancel(cancelA); ok {
					got <- v
				}
			}()
			go func() {
				defer wg.Done()
				if v, ok := ch.ReceiveWithCancel(cancelB); ok {
					got <- v
				}
			}()

			// Let both park, then race cancelling A with sending 1 item.
			time.Sleep(200 * time.Microsecond)
			go close(cancelA)
			ch.Send(round + 1)

			select {
			case v := <-got:
				if v != round+1 {
					t.Fatalf("round %d: got %d, want %d", round, v, round+1)
				}
			case <-time.After(time.Second):
				t.Fatalf("round %d: item stranded after concurrent receiver cancellation", round)
			}
			close(cancelB)
			wg.Wait()
		}
	})

	t.Run("BlockedSendCancel", func(t *testing.T) {
		cancel := make(chan struct{})
		ch := NewSpinChan[int](2).WithPauseIters(0).WithYieldIters(0)
		ch.TrySend(1)
		ch.TrySend(2)

		sendDone := make(chan bool, 1)
		go func() {
			sendDone <- ch.SendWithCancel(3, cancel)
		}()

		time.Sleep(time.Millisecond)
		close(cancel)

		select {
		case ok := <-sendDone:
			if ok {
				t.Fatalf("expected SendWithCancel to return false on cancel")
			}
		case <-time.After(time.Second):
			t.Fatalf("SendWithCancel did not abort on cancel")
		}
	})
}

func TestSpinChanTrySendManyWaves(t *testing.T) {
	const numWorkers = 8
	ch := NewSpinChan[func()](64).
		WithPauseIters(500).
		WithYieldIters(2)

	var wg sync.WaitGroup
	wg.Add(numWorkers)
	for range numWorkers {
		go func() {
			defer wg.Done()
			for {
				fn, ok := ch.Receive()
				if !ok {
					return
				}
				fn()
			}
		}()
	}

	for wave := range 100 {
		// Alternate full-width and partial-width waves.
		nHelpers := numWorkers
		if wave%3 == 0 {
			nHelpers = 2
		}
		var done atomic.Int32
		var waveWG sync.WaitGroup
		waveWG.Add(nHelpers)
		sent := ch.TrySendMany(func() {
			done.Add(1)
			waveWG.Done()
		}, nHelpers)
		if sent != nHelpers {
			t.Fatalf("wave %d: TrySendMany returned %d, want %d", wave, sent, nHelpers)
		}
		waveWG.Wait()
		if got := done.Load(); got != int32(nHelpers) {
			t.Fatalf("wave %d: ran %d tasks, want %d", wave, got, nHelpers)
		}
	}

	ch.Close()
	wg.Wait()
}
