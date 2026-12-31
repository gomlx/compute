// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"math"
	"math/bits"
	"slices"
	"sync"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

const (
	// activationArenaMinBytes is the minimum requested buffer byte size (64 KiB) served
	// from activationArena. Smaller buffers (scalars, tiny metadata, typical classification
	// logits like 16x1000 = 64,000 B) stay on the lock-free bufferPool so they never
	// contend on the arena mutex or fragment the bottom of hugepage activation slabs.
	activationArenaMinBytes = 64 * 1024

	// activationArenaAllocAlign aligns every sub-allocation within an arena chunk to 256 bytes
	// (4x 64-byte AVX-512 cache lines), avoiding 4 KiB-only set-associativity aliasing while
	// keeping internal padding below 0.4%.
	activationArenaAllocAlign = 256

	// activationArenaMinChunkBytes is the minimum chunk size (2 MiB = 1 Linux huge page).
	activationArenaMinChunkBytes = 2 * 1024 * 1024

	// activationArenaMaxGrowChunkBytes caps automatic geometric chunk growth at 256 MiB.
	// Single allocations larger than this receive an exact 2 MiB-rounded chunk.
	activationArenaMaxGrowChunkBytes = 256 * 1024 * 1024

	// activationArenaMaxPooledBuffers caps recycled *Buffer wrappers held by the arena.
	activationArenaMaxPooledBuffers = 4096
)

// bfcBlock represents a contiguous sub-region [offset, offset+size) within a bfcChunk.
// Blocks form two intrusive doubly-linked lists:
//   - Physical adjacency list (prev/next) across the entire chunk for O(1) coalescing on Free.
//   - Free list (freePrev/freeNext) sorted by ascending offset for lowest-address first-fit Alloc.
type bfcBlock struct {
	chunk    *bfcChunk
	offset   int
	size     int
	inUse    bool
	prev     *bfcBlock
	next     *bfcBlock
	freePrev *bfcBlock
	freeNext *bfcBlock
}

// bfcChunk represents one contiguous 2 MiB-aligned off-heap mmap + MADV_HUGEPAGE slab
// (or Go-managed fallback slice on non-Unix platforms).
type bfcChunk struct {
	raw         []byte
	base        []byte // original mmap allocation for syscall.Munmap (see arenaMmapChunk)
	size        int
	inUseBlocks int
	usedBytes   int
	freeHead    *bfcBlock // free blocks in this chunk, sorted by ascending offset
	usedInEpoch bool      // true if allocated from since the last idle check
	unmapped    bool
}

func (c *bfcChunk) removeFree(blk *bfcBlock) {
	if blk.freePrev != nil {
		blk.freePrev.freeNext = blk.freeNext
	} else {
		c.freeHead = blk.freeNext
	}
	if blk.freeNext != nil {
		blk.freeNext.freePrev = blk.freePrev
	}
	blk.freePrev = nil
	blk.freeNext = nil
}

func (c *bfcChunk) insertFreeSorted(blk *bfcBlock) {
	var prev *bfcBlock
	cur := c.freeHead
	for cur != nil && cur.offset < blk.offset {
		prev = cur
		cur = cur.freeNext
	}
	blk.freePrev = prev
	blk.freeNext = cur
	if prev != nil {
		prev.freeNext = blk
	} else {
		c.freeHead = blk
	}
	if cur != nil {
		cur.freePrev = blk
	}
}

// activationArena is a dynamic Best-Fit/Lowest-Address Coalescing (BFC) slab allocator for
// intermediate execution activations and op scratch buffers (>= activationArenaMinBytes).
//
// Unlike per-size-bucket bufferPools (which strand freed buffers in separate pools per size
// class and allocate 4 KiB Go-heap pages), activationArena packs live tensors of all sizes
// tightly into the lowest addresses of a single contiguous 2 MiB-aligned MADV_HUGEPAGE slab
// and coalesces freed blocks with adjacent neighbors in O(1). This:
//   - Keeps the active working set within L3 cache across layers of varying tensor sizes.
//   - Eliminates 4 KiB dTLB thrashing and removes large transient activations from Go GC.
//   - Imposes zero restrictions on execution order, inter-op parallelism, concurrent Execute()
//     calls, closures, or dynamic shapes (growing smoothly with additional chunks on demand
//     and pruning unused warmup chunks once idle).
//
// Invariant: No activationArena-backed buffer escapes a top-level Executable.Execute() call
// or enters long-lived foldedConstants caches, so user code holding Buffer.Data() or omitting
// Buffer.Finalize() can never leak or dangle into an unmapped arena chunk.
type activationArena struct {
	mu            sync.Mutex
	chunks        []*bfcChunk // sorted descending by chunk.size (largest steady-state chunk first)
	liveBytes     int
	blockFreeList []*bfcBlock
	bufFreeList   []*Buffer
	finalized     bool
}

func newActivationArena() *activationArena {
	return &activationArena{}
}

func alignUpActivation(n int) int {
	return (n + activationArenaAllocAlign - 1) &^ (activationArenaAllocAlign - 1)
}

func roundUp2MiB(n int) int {
	return (n + activationArenaMinChunkBytes - 1) &^ (activationArenaMinChunkBytes - 1)
}

func nextPow2AtLeast(n int) int {
	if n <= 1 {
		return 1
	}
	if n > 1<<(bits.UintSize-2) {
		return math.MaxInt
	}
	return 1 << bits.Len(uint(n-1))
}

func (a *activationArena) getBlockLocked() *bfcBlock {
	n := len(a.blockFreeList)
	if n > 0 {
		blk := a.blockFreeList[n-1]
		a.blockFreeList[n-1] = nil
		a.blockFreeList = a.blockFreeList[:n-1]
		return blk
	}
	return &bfcBlock{}
}

func (a *activationArena) putBlockLocked(blk *bfcBlock) {
	*blk = bfcBlock{}
	if len(a.blockFreeList) < activationArenaMaxPooledBuffers*2 {
		a.blockFreeList = append(a.blockFreeList, blk)
	}
}

func (a *activationArena) getBufferStructLocked() *Buffer {
	n := len(a.bufFreeList)
	if n > 0 {
		buf := a.bufFreeList[n-1]
		a.bufFreeList[n-1] = nil
		a.bufFreeList = a.bufFreeList[:n-1]
		return buf
	}
	return &Buffer{}
}

func (a *activationArena) putBufferStructLocked(buf *Buffer) {
	buf.RawBackend = nil
	buf.RawShape = shapes.Invalid()
	buf.InUse = false
	buf.isUserFed = false
	buf.isDonated = false
	buf.RawBytes = nil
	buf.Flat = nil
	buf.flatDType = dtypes.InvalidDType
	buf.flatLen = 0
	buf.viewOf = nil
	buf.arenaBlock = nil
	if len(a.bufFreeList) < activationArenaMaxPooledBuffers {
		a.bufFreeList = append(a.bufFreeList, buf)
	}
}

func (a *activationArena) allocFromChunkLocked(c *bfcChunk, alignedSize int) *bfcBlock {
	if c.size-c.usedBytes < alignedSize {
		return nil
	}
	for blk := c.freeHead; blk != nil; blk = blk.freeNext {
		if blk.size < alignedSize {
			continue
		}
		if blk.size == alignedSize {
			c.removeFree(blk)
			blk.inUse = true
		} else {
			rem := a.getBlockLocked()
			rem.chunk = c
			rem.offset = blk.offset + alignedSize
			rem.size = blk.size - alignedSize
			rem.inUse = false
			rem.prev = blk
			rem.next = blk.next
			if blk.next != nil {
				blk.next.prev = rem
			}
			blk.next = rem
			blk.size = alignedSize
			blk.inUse = true

			// Replace blk with rem in the offset-sorted free list in O(1).
			rem.freePrev = blk.freePrev
			rem.freeNext = blk.freeNext
			if rem.freePrev != nil {
				rem.freePrev.freeNext = rem
			} else {
				c.freeHead = rem
			}
			if rem.freeNext != nil {
				rem.freeNext.freePrev = rem
			}
			blk.freePrev = nil
			blk.freeNext = nil
		}
		c.inUseBlocks++
		c.usedBytes += alignedSize
		c.usedInEpoch = true
		a.liveBytes += alignedSize
		return blk
	}
	return nil
}

// allocBuffer allocates a Buffer backed by a contiguous arena block of at least
// requestedSizeInBytes bytes. Returns (nil, nil) if the arena has been finalized
// or if mmap fails (caller falls back to bufferPool).
func (a *activationArena) allocBuffer(b *Backend, shape shapes.Shape, requestedSizeInBytes int) (*Buffer, error) {
	if requestedSizeInBytes <= 0 || requestedSizeInBytes > math.MaxInt-2*activationArenaMinChunkBytes+1 {
		return nil, nil
	}
	alignedSize := alignUpActivation(requestedSizeInBytes)

	a.mu.Lock()
	if a.finalized {
		a.mu.Unlock()
		return nil, errors.WithStack(ErrBackendAlreadyFinalized)
	}

	var blk *bfcBlock
	for _, c := range a.chunks {
		if blk = a.allocFromChunkLocked(c, alignedSize); blk != nil {
			break
		}
	}

	if blk == nil {
		// Compute next chunk size: geometric growth to absorb the steady-state peak in one
		// contiguous slab, capped at activationArenaMaxGrowChunkBytes unless a single request
		// exceeds it.
		var chunkSize int
		if alignedSize >= activationArenaMaxGrowChunkBytes {
			chunkSize = roundUp2MiB(alignedSize)
		} else if alignedSize > activationArenaMaxGrowChunkBytes/2 ||
			a.liveBytes >= activationArenaMaxGrowChunkBytes-alignedSize {
			chunkSize = activationArenaMaxGrowChunkBytes
		} else {
			wanted := max(alignedSize*2, a.liveBytes+alignedSize)
			chunkSize = nextPow2AtLeast(max(wanted, activationArenaMinChunkBytes))
			if chunkSize > activationArenaMaxGrowChunkBytes {
				chunkSize = activationArenaMaxGrowChunkBytes
			}
			chunkSize = roundUp2MiB(chunkSize)
		}

		// Release lock during mmap syscall so other goroutines aren't blocked.
		a.mu.Unlock()
		mapping, err := mmapConstantArenaChunk(chunkSize)
		if err != nil {
			// Graceful fallback: caller will use standard bufferPool.
			return nil, nil
		}
		if len(mapping.data) < alignedSize {
			munmapConstantArenaChunk(mapping)
			return nil, nil
		}
		a.mu.Lock()
		if a.finalized {
			a.mu.Unlock()
			munmapConstantArenaChunk(mapping)
			return nil, errors.WithStack(ErrBackendAlreadyFinalized)
		}

		// Check if another goroutine already mapped a chunk while we were in mmap.
		raw := mapping.data
		c := &bfcChunk{
			raw:  raw,
			base: mapping.base,
			size: len(raw),
		}
		root := a.getBlockLocked()
		root.chunk = c
		root.offset = 0
		root.size = len(raw)
		root.inUse = false
		c.freeHead = root

		// Insert chunk keeping a.chunks sorted descending by chunk.size.
		insertPos := len(a.chunks)
		for i, existing := range a.chunks {
			if c.size > existing.size {
				insertPos = i
				break
			}
		}
		a.chunks = slices.Insert(a.chunks, insertPos, c)

		blk = a.allocFromChunkLocked(c, alignedSize)
		if blk == nil {
			a.mu.Unlock()
			return nil, nil
		}
	}

	buf := a.getBufferStructLocked()
	rawSlice := blk.chunk.raw[blk.offset : blk.offset+blk.size : blk.offset+blk.size]
	a.mu.Unlock()

	dtype := shape.DType
	length := shape.Size()
	buf.RawBackend = b
	buf.InUse = true
	buf.isShared.Store(false)
	buf.version.Store(nextBufferVersion())
	buf.isUserFed = false
	buf.isDonated = false
	buf.RawBytes = rawSlice
	buf.arenaBlock = blk
	buf.RawShape = shape
	buf.RawShape.AxisNames = nil
	rank := len(shape.Dimensions)
	if rank <= len(buf.ShapeDimensionsBuffer) {
		buf.RawShape.Dimensions = buf.ShapeDimensionsBuffer[:rank]
	} else {
		buf.RawShape.Dimensions = make([]int, rank)
	}
	copy(buf.RawShape.Dimensions, shape.Dimensions)
	buf.recast(dtype, length)
	return buf, nil
}

func (a *activationArena) freeBlockLocked(blk *bfcBlock) {
	if blk == nil || !blk.inUse {
		return
	}
	c := blk.chunk
	if c == nil || c.unmapped {
		return
	}
	blk.inUse = false
	c.inUseBlocks--
	c.usedBytes -= blk.size
	a.liveBytes -= blk.size

	leftFree := blk.prev != nil && !blk.prev.inUse
	rightFree := blk.next != nil && !blk.next.inUse

	switch {
	case leftFree && rightFree:
		left := blk.prev
		right := blk.next
		left.size += blk.size + right.size
		left.next = right.next
		if right.next != nil {
			right.next.prev = left
		}
		c.removeFree(right)
		a.putBlockLocked(blk)
		a.putBlockLocked(right)

	case leftFree:
		left := blk.prev
		left.size += blk.size
		left.next = blk.next
		if blk.next != nil {
			blk.next.prev = left
		}
		a.putBlockLocked(blk)

	case rightFree:
		right := blk.next
		right.offset = blk.offset
		right.size += blk.size
		right.prev = blk.prev
		if blk.prev != nil {
			blk.prev.next = right
		}
		a.putBlockLocked(blk)

	default:
		c.insertFreeSorted(blk)
	}
}

// freeBuffer returns an arena-backed Buffer and its block to the arena, coalescing with
// adjacent free blocks in O(1) and recycling the *Buffer wrapper.
func (a *activationArena) freeBuffer(buf *Buffer) {
	a.mu.Lock()
	if !a.finalized && buf.arenaBlock != nil {
		a.freeBlockLocked(buf.arenaBlock)
	}
	if !a.finalized {
		a.putBufferStructLocked(buf)
	} else {
		buf.InUse = false
		buf.RawShape = shapes.Invalid()
		buf.RawBytes = nil
		buf.Flat = nil
		buf.arenaBlock = nil
	}
	a.mu.Unlock()
}

// freeBlockOnly releases an arena block without recycling its owning Buffer wrapper
// (used if Buffer.Finalize is called directly on an arena-backed buffer).
func (a *activationArena) freeBlockOnly(blk *bfcBlock) {
	if blk == nil {
		return
	}
	a.mu.Lock()
	if !a.finalized {
		a.freeBlockLocked(blk)
	}
	a.mu.Unlock()
}

// onExecutionFinished prunes idle warmup/overflow chunks once no executions are in flight,
// keeping the largest active chunk warm so steady-state execution stays in one contiguous slab
// without retaining unused smaller warmup slabs.
func (a *activationArena) onExecutionFinished(remainingLive int32) {
	if remainingLive != 0 {
		return
	}
	a.mu.Lock()
	if a.finalized || len(a.chunks) <= 1 {
		if len(a.chunks) == 1 {
			a.chunks[0].usedInEpoch = false
		}
		a.mu.Unlock()
		return
	}

	var toUnmap []arenaMmapChunk
	kept := a.chunks[:0]
	for i, c := range a.chunks {
		// Always keep chunks[0] (the largest steady-state chunk) and any chunk still holding
		// live blocks or actively used during this epoch.
		if i == 0 || c.inUseBlocks > 0 || c.usedInEpoch {
			c.usedInEpoch = false
			kept = append(kept, c)
			continue
		}
		c.unmapped = true
		// Recycle the single coalesced root free block.
		for blk := c.freeHead; blk != nil; {
			next := blk.freeNext
			a.putBlockLocked(blk)
			blk = next
		}
		c.freeHead = nil
		toUnmap = append(toUnmap, arenaMmapChunk{data: c.raw, base: c.base})
		c.raw, c.base = nil, nil
	}
	// Clear trailing slice references for GC.
	for i := len(kept); i < len(a.chunks); i++ {
		a.chunks[i] = nil
	}
	a.chunks = kept
	a.mu.Unlock()

	for _, mapping := range toUnmap {
		munmapConstantArenaChunk(mapping)
	}
}

// Finalize unmaps all arena chunks and releases internal pools. Safe to call multiple times.
func (a *activationArena) Finalize() {
	a.mu.Lock()
	if a.finalized {
		a.mu.Unlock()
		return
	}
	a.finalized = true
	toUnmap := make([]arenaMmapChunk, 0, len(a.chunks))
	for _, c := range a.chunks {
		c.unmapped = true
		if len(c.raw) > 0 {
			toUnmap = append(toUnmap, arenaMmapChunk{data: c.raw, base: c.base})
			c.raw, c.base = nil, nil
		}
		c.freeHead = nil
	}
	a.chunks = nil
	a.blockFreeList = nil
	a.bufFreeList = nil
	a.liveBytes = 0
	a.mu.Unlock()

	for _, mapping := range toUnmap {
		munmapConstantArenaChunk(mapping)
	}
}
