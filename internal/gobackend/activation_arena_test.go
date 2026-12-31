// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"math"
	"math/bits"
	"sync"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// verifyInvariants checks all structural invariants of activationArena under a.mu.
func (a *activationArena) verifyInvariants(t *testing.T) {
	t.Helper()
	a.mu.Lock()
	defer a.mu.Unlock()

	totalLive := 0
	for ci, c := range a.chunks {
		if ci > 0 && c.size > a.chunks[ci-1].size {
			t.Fatalf("chunks not sorted descending by size: chunks[%d]=%d > chunks[%d]=%d",
				ci, c.size, ci-1, a.chunks[ci-1].size)
		}
		// Walk free list and verify strictly ascending offsets, non-overlapping, and !inUse.
		freeSeen := make(map[*bfcBlock]bool)
		var prevFree *bfcBlock
		for f := c.freeHead; f != nil; f = f.freeNext {
			if f.inUse {
				t.Fatalf("chunk %d: free list contains in-use block at offset %d", ci, f.offset)
			}
			if f.chunk != c {
				t.Fatalf("chunk %d: free block has wrong chunk pointer", ci)
			}
			if f.freePrev != prevFree {
				t.Fatalf("chunk %d: broken freePrev pointer at offset %d", ci, f.offset)
			}
			if prevFree != nil && f.offset <= prevFree.offset {
				t.Fatalf("chunk %d: free list not strictly sorted: %d <= %d", ci, f.offset, prevFree.offset)
			}
			// Adjacent free blocks must have been coalesced!
			if f.prev != nil && !f.prev.inUse {
				t.Fatalf("chunk %d: uncoalesced adjacent free blocks at %d and %d", ci, f.prev.offset, f.offset)
			}
			if f.next != nil && !f.next.inUse {
				t.Fatalf("chunk %d: uncoalesced adjacent free blocks at %d and %d", ci, f.offset, f.next.offset)
			}
			freeSeen[f] = true
			prevFree = f
		}

		// Find offset-0 block by walking left from freeHead if present.
		if c.freeHead != nil {
			head := c.freeHead
			for head.prev != nil {
				head = head.prev
			}
			if head.offset != 0 {
				t.Fatalf("chunk %d: first physical block offset=%d, want 0", ci, head.offset)
			}
			pos := 0
			inUseCount := 0
			usedBytes := 0
			var prev *bfcBlock
			for blk := head; blk != nil; blk = blk.next {
				if blk.prev != prev {
					t.Fatalf("chunk %d: broken physical prev at offset %d", ci, blk.offset)
				}
				if blk.offset != pos {
					t.Fatalf("chunk %d: physical gap/overlap: got offset %d, want %d", ci, blk.offset, pos)
				}
				if blk.size <= 0 || blk.size&(activationArenaAllocAlign-1) != 0 {
					t.Fatalf("chunk %d: invalid block size %d at offset %d", ci, blk.size, blk.offset)
				}
				if blk.inUse {
					inUseCount++
					usedBytes += blk.size
				} else if !freeSeen[blk] {
					t.Fatalf("chunk %d: free block at offset %d missing from free list", ci, blk.offset)
				}
				pos += blk.size
				prev = blk
			}
			if pos != c.size {
				t.Fatalf("chunk %d: physical blocks sum to %d, want chunk size %d", ci, pos, c.size)
			}
			if inUseCount != c.inUseBlocks || usedBytes != c.usedBytes {
				t.Fatalf("chunk %d: stats mismatch: got (%d blocks, %d bytes), want (%d blocks, %d bytes)",
					ci, c.inUseBlocks, c.usedBytes, inUseCount, usedBytes)
			}
		}
		totalLive += c.usedBytes
	}
	if totalLive != a.liveBytes {
		t.Fatalf("arena liveBytes=%d, sum of chunk usedBytes=%d", a.liveBytes, totalLive)
	}
}

func TestActivationArenaCoalescingAndLowestAddress(t *testing.T) {
	beAny, err := New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*Backend)
	defer b.Finalize()

	// Below threshold (< 64 KiB) -> stays on lock-free bufferPool.
	smallShape := shapes.Make(dtypes.Float32, 1000) // 4,000 B
	smallBuf, err := b.GetBuffer(smallShape)
	if err != nil {
		t.Fatalf("GetBuffer(small) failed: %+v", err)
	}
	if smallBuf.isArenaBacked() {
		t.Fatalf("expected small buffer (4000 B) not to use activationArena")
	}
	b.PutBuffer(smallBuf)

	// Allocate 4 blocks A, B, C, D of 256 KiB each inside the first 2 MiB chunk.
	shape256K := shapes.Make(dtypes.Float32, 64*1024) // 256 KiB
	bufA, err := b.GetBuffer(shape256K)
	if err != nil {
		t.Fatalf("GetBuffer(A): %+v", err)
	}
	bufB, err := b.GetBuffer(shape256K)
	if err != nil {
		t.Fatalf("GetBuffer(B): %+v", err)
	}
	bufC, err := b.GetBuffer(shape256K)
	if err != nil {
		t.Fatalf("GetBuffer(C): %+v", err)
	}
	bufD, err := b.GetBuffer(shape256K)
	if err != nil {
		t.Fatalf("GetBuffer(D): %+v", err)
	}
	for name, buf := range map[string]*Buffer{"A": bufA, "B": bufB, "C": bufC, "D": bufD} {
		if !buf.isArenaBacked() {
			t.Fatalf("expected %s to be arena-backed", name)
		}
		addr := uintptr(unsafe.Pointer(unsafe.SliceData(buf.RawBytes)))
		if addr&(activationArenaAllocAlign-1) != 0 {
			t.Fatalf("expected %s to be %d-byte aligned, got 0x%x", name, activationArenaAllocAlign, addr)
		}
	}
	if bufA.arenaBlock.offset != 0 || bufB.arenaBlock.offset != 256*1024 ||
		bufC.arenaBlock.offset != 512*1024 || bufD.arenaBlock.offset != 768*1024 {
		t.Fatalf("unexpected offsets: A=%d B=%d C=%d D=%d",
			bufA.arenaBlock.offset, bufB.arenaBlock.offset, bufC.arenaBlock.offset, bufD.arenaBlock.offset)
	}
	b.activationArena.verifyInvariants(t)

	// Case 1: isolated free (B surrounded by live A and C).
	b.PutBuffer(bufB)
	b.activationArena.verifyInvariants(t)

	// Case 2: right-free coalesce (free A, adjacent to free B on right).
	b.PutBuffer(bufA)
	b.activationArena.verifyInvariants(t)

	// Now [0, 512 KiB) is one coalesced free block -> a 384 KiB request must land at offset 0!
	shape384K := shapes.Make(dtypes.Float32, 96*1024) // 384 KiB
	bufE, err := b.GetBuffer(shape384K)
	if err != nil {
		t.Fatalf("GetBuffer(E): %+v", err)
	}
	if bufE.arenaBlock.offset != 0 {
		t.Fatalf("expected lowest-address fit at offset 0, got %d", bufE.arenaBlock.offset)
	}
	b.activationArena.verifyInvariants(t)

	// Case 3: left-free coalesce (free C -> merges with [384K, 512K) on left) and
	// right-free tail merge (free D -> merges with remaining chunk tail).
	b.PutBuffer(bufD)
	b.activationArena.verifyInvariants(t)
	// Case 4: both-sides 3-way coalesce (C has free [384K, 512K) on left and free [768K, 2M) on right).
	b.PutBuffer(bufC)
	b.activationArena.verifyInvariants(t)

	// Free E -> entire chunk must coalesce back to 1 single root block at offset 0.
	b.PutBuffer(bufE)
	b.activationArena.verifyInvariants(t)

	b.activationArena.mu.Lock()
	if b.activationArena.liveBytes != 0 {
		t.Fatalf("expected liveBytes=0, got %d", b.activationArena.liveBytes)
	}
	if len(b.activationArena.chunks) != 1 || b.activationArena.chunks[0].freeHead == nil ||
		b.activationArena.chunks[0].freeHead.offset != 0 ||
		b.activationArena.chunks[0].freeHead.size != b.activationArena.chunks[0].size ||
		b.activationArena.chunks[0].freeHead.freeNext != nil {
		t.Fatalf("expected single fully coalesced root block")
	}
	b.activationArena.mu.Unlock()
}

func TestActivationArenaViewsAndWarmupChunkPruning(t *testing.T) {
	beAny, err := New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*Backend)
	defer b.Finalize()

	// Test zero-copy view defers arena block release until view is PutBuffer'd.
	shape512K := shapes.Make(dtypes.Float32, 128*1024) // 512 KiB
	root, err := b.GetBuffer(shape512K)
	if err != nil {
		t.Fatalf("GetBuffer failed: %+v", err)
	}
	view := root.NewView(shapes.Make(dtypes.Float32, 1024, 128))
	b.PutBuffer(root) // must defer freeing root.arenaBlock
	b.activationArena.mu.Lock()
	liveWhileViewAlive := b.activationArena.liveBytes
	b.activationArena.mu.Unlock()
	if liveWhileViewAlive != 512*1024 {
		t.Fatalf("expected liveBytes=512KiB while view is live, got %d", liveWhileViewAlive)
	}
	b.PutBuffer(view) // now root.arenaBlock must be freed
	b.activationArena.verifyInvariants(t)
	b.activationArena.mu.Lock()
	liveAfterView := b.activationArena.liveBytes
	b.activationArena.mu.Unlock()
	if liveAfterView != 0 {
		t.Fatalf("expected liveBytes=0 after view release, got %d", liveAfterView)
	}

	// Test warmup chunk pruning: force a second larger chunk (4 MiB > initial 2 MiB),
	// then run one epoch using only the larger chunk and verify the smaller chunk is unmapped.
	shape3M := shapes.Make(dtypes.Float32, 768*1024) // 3 MiB -> triggers new larger chunk
	big, err := b.GetBuffer(shape3M)
	if err != nil {
		t.Fatalf("GetBuffer(3MiB): %+v", err)
	}
	b.PutBuffer(big)
	b.activationArena.onExecutionFinished(0) // ends warmup epoch 1 (both chunks were used)

	// Epoch 2: allocate 512 KiB -> served from chunks[0] (the larger chunk), leaving smaller chunk untouched.
	mid, err := b.GetBuffer(shape512K)
	if err != nil {
		t.Fatalf("GetBuffer(512KiB): %+v", err)
	}
	b.PutBuffer(mid)
	b.activationArena.onExecutionFinished(0) // prunes untouched smaller warmup chunk!
	b.activationArena.verifyInvariants(t)

	b.activationArena.mu.Lock()
	numChunks := len(b.activationArena.chunks)
	b.activationArena.mu.Unlock()
	if numChunks != 1 {
		t.Fatalf("expected unused smaller warmup chunk to be pruned to 1 chunk, got %d", numChunks)
	}
}

func TestActivationArenaOutputDetachmentAndConcurrency(t *testing.T) {
	beAny, err := New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*Backend)

	// Build a branching graph with large (>= 256 KiB) intermediate and output tensors:
	//   out = (x + 1) * (x + 2) + (x * 3)
	const n = 64 * 1024 // 256 KiB float32 -> exercises activationArena for both intermediates & output
	shape := shapes.Make(dtypes.Float32, n)
	builder := b.Builder("branching_arena_test")
	fn := builder.Main()
	x, err := fn.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	c1, err := fn.Constant([]float32{1})
	if err != nil {
		t.Fatalf("Constant 1: %+v", err)
	}
	c2, err := fn.Constant([]float32{2})
	if err != nil {
		t.Fatalf("Constant 2: %+v", err)
	}
	c3, err := fn.Constant([]float32{3})
	if err != nil {
		t.Fatalf("Constant 3: %+v", err)
	}
	b1, err := fn.BroadcastInDim(c1, shape, nil)
	if err != nil {
		t.Fatalf("Broadcast 1: %+v", err)
	}
	b2, err := fn.BroadcastInDim(c2, shape, nil)
	if err != nil {
		t.Fatalf("Broadcast 2: %+v", err)
	}
	b3, err := fn.BroadcastInDim(c3, shape, nil)
	if err != nil {
		t.Fatalf("Broadcast 3: %+v", err)
	}
	p1, err := fn.Add(x, b1)
	if err != nil {
		t.Fatalf("Add 1: %+v", err)
	}
	p2, err := fn.Add(x, b2)
	if err != nil {
		t.Fatalf("Add 2: %+v", err)
	}
	p3, err := fn.Mul(x, b3)
	if err != nil {
		t.Fatalf("Mul 3: %+v", err)
	}
	m12, err := fn.Mul(p1, p2)
	if err != nil {
		t.Fatalf("Mul 12: %+v", err)
	}
	out, err := fn.Add(m12, p3)
	if err != nil {
		t.Fatalf("Add out: %+v", err)
	}
	if err := fn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}

	// Run 8 concurrent goroutines x 5 iterations each under -race.
	var wg sync.WaitGroup
	var retainedData []float32
	var retainOnce sync.Once
	for g := range 8 {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			inData := make([]float32, n)
			val := float32(gid + 1)
			for i := range inData {
				inData[i] = val
			}
			inBuf, err := b.BufferFromFlatData(0, inData, shape)
			if err != nil {
				t.Errorf("goroutine %d BufferFromFlatData: %+v", gid, err)
				return
			}
			defer inBuf.Finalize()

			want := (val+1)*(val+2) + val*3
			for iter := range 5 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
				if err != nil {
					t.Errorf("goroutine %d iter %d Execute: %+v", gid, iter, err)
					return
				}
				outBuf := outs[0].(*Buffer)
				if outBuf.isArenaBacked() {
					t.Errorf("goroutine %d iter %d: returned output buffer must not be arena-backed", gid, iter)
				}
				flatAny, err := outBuf.Data()
				if err != nil {
					t.Errorf("goroutine %d iter %d Data: %+v", gid, iter, err)
					return
				}
				flat := flatAny.([]float32)
				if flat[0] != want || flat[n-1] != want {
					t.Errorf("goroutine %d iter %d: got (%v, %v), want %v", gid, iter, flat[0], flat[n-1], want)
				}
				// Intentionally retain one output slice without calling Finalize to verify
				// it remains safe to read even after Backend.Finalize unmaps the arena.
				if gid == 0 && iter == 0 {
					retainOnce.Do(func() {
						retainedData = flat
					})
				} else {
					_ = outBuf.Finalize()
				}
			}
		}(g)
	}
	wg.Wait()

	b.activationArena.verifyInvariants(t)
	b.activationArena.mu.Lock()
	liveAfterAll := b.activationArena.liveBytes
	b.activationArena.mu.Unlock()
	if liveAfterAll != 0 {
		t.Fatalf("expected activationArena.liveBytes=0 after all Execute calls completed, got %d", liveAfterAll)
	}

	exec.Finalize()
	b.Finalize()

	// Retained output slice from Execute must still be readable after Backend.Finalize()
	// unmapped all activationArena chunks (proving zero use-after-free).
	if len(retainedData) != n || retainedData[0] != 9 || retainedData[n-1] != 9 {
		t.Fatalf("retained output slice corrupted after Backend.Finalize: len=%d first=%v last=%v",
			len(retainedData), retainedData[0], retainedData[n-1])
	}
}

func TestActivationArenaDisableOption(t *testing.T) {
	beAny, err := New("activation_arena=false")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*Backend)
	defer b.Finalize()

	if b.UseActivationArena {
		t.Fatalf("expected UseActivationArena=false")
	}
	buf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 64*1024))
	if err != nil {
		t.Fatalf("GetBuffer failed: %+v", err)
	}
	if buf.isArenaBacked() {
		t.Fatalf("expected non-arena buffer when activation_arena=false")
	}
	b.PutBuffer(buf)
}

func TestMmapConstantArenaChunkInvalidSizes(t *testing.T) {
	invalidSizes := []int{
		0,
		-1,
		-arenaMmapAlign,
		math.MinInt,
		math.MaxInt,
		math.MaxInt - arenaMmapAlign,
		math.MaxInt - 2*arenaMmapAlign + 2,
	}
	for _, size := range invalidSizes {
		mapping, err := mmapConstantArenaChunk(size)
		if err == nil {
			munmapConstantArenaChunk(mapping)
			t.Errorf("mmapConstantArenaChunk(%d) unexpectedly succeeded with len=%d", size, len(mapping.data))
		}
		if mapping.data != nil || mapping.base != nil {
			t.Errorf("mmapConstantArenaChunk(%d) returned non-nil data on error", size)
		}
	}
}

func TestActivationArenaInvalidAndOverflowSizes(t *testing.T) {
	if got := nextPow2AtLeast(1 << (bits.UintSize - 2)); got != 1<<(bits.UintSize-2) {
		t.Fatalf("nextPow2AtLeast(1<<%d) = %d, want %d", bits.UintSize-2, got, 1<<(bits.UintSize-2))
	}
	if got := nextPow2AtLeast((1 << (bits.UintSize - 2)) + 1); got != math.MaxInt {
		t.Fatalf("nextPow2AtLeast((1<<%d)+1) = %d, want math.MaxInt", bits.UintSize-2, got)
	}
	if got := nextPow2AtLeast(math.MaxInt); got != math.MaxInt {
		t.Fatalf("nextPow2AtLeast(math.MaxInt) = %d, want math.MaxInt", got)
	}

	beAny, err := New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*Backend)
	defer b.Finalize()

	dummyShape := shapes.Make(dtypes.Float32, 1)
	invalidSizes := []int{
		0,
		-1,
		math.MinInt,
		math.MaxInt,
		math.MaxInt - 2*activationArenaMinChunkBytes + 2,
	}
	for _, size := range invalidSizes {
		buf, err := b.activationArena.allocBuffer(b, dummyShape, size)
		if err != nil {
			t.Errorf("allocBuffer(%d) returned unexpected error: %+v", size, err)
		}
		if buf != nil {
			b.PutBuffer(buf)
			t.Errorf("allocBuffer(%d) unexpectedly returned non-nil buffer", size)
		}
	}
	b.activationArena.verifyInvariants(t)
}
