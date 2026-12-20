// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"bytes"
	"fmt"
	"math/bits"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/pkg/errors"
)

// ErrBackendAlreadyFinalized aliases compute.ErrBackendFinalized.
var ErrBackendAlreadyFinalized = compute.ErrBackendFinalized

// Compile-time check.
var _ compute.DataInterface = (*Backend)(nil)

// Buffer for the Go backend holds a shape and a reference to the flat data.
//
// The flat data may be shared -- for temporary buffers from compiled graphs they are
// taken from larger blobs of bytes allocated in one Go -- or owned by the buffer.
type Buffer struct {
	// RawBackend may be nil, for Buffers owning its own memory and not participating of the buffer pool.
	RawBackend *Backend

	// RawShape holds the concrete runtime shape of the buffer.
	// It is named RawShape because Buffer implements the compute.Buffer method Shape().
	// Internal Go backend kernels read RawShape directly (avoiding the Clone() and error return of Shape()),
	// and in-place operations (e.g., Reshape, Bitcast) update RawShape directly when reusing an owned input buffer.
	// When a buffer is finalized or returned to the pool, RawShape is reset to shapes.Invalid().
	RawShape shapes.Shape

	// ShapeDimensionsBuffer provides inline storage for dimensions up to rank 8,
	// avoiding heap allocation on shape cloning during buffer acquisition.
	ShapeDimensionsBuffer [8]int

	// InUse is set to false when the buffer is finalized and moved back to the pool.
	InUse bool

	// isUserFed is set to true when the buffer was created from user-provided data
	// (e.g., via BufferFromFlatData). These buffers should not be pooled after use
	// to avoid unbounded pool growth when iterating over large datasets.
	isUserFed bool

	// isDonated is set to true when the buffer's backing memory ownership has been donated
	// (e.g., via ConstantFromBuffer(..., donate=true) or Executable.Execute(..., donate=true)),
	// making subsequent Finalize() calls a no-op.
	isDonated bool

	// isShared is true when external code holds a direct slice reference to RawBytes/Flat
	// (e.g., via NewSharedBuffer, NewBufferWithBytes, or Data()) and may mutate the memory
	// directly without notifying the Buffer.
	isShared atomic.Bool

	// version is a monotonically increasing ID assigned when a buffer is created or reused
	// from the pool/arena, and bumped on internal mutations or release.
	version atomic.Uint64

	// RawBytes is the underlying storage for the buffer.
	// Its length is always >= requested size in bytes.
	RawBytes []byte

	// Flat is always a slice of the underlying data type (shape.DType).
	// It is a re-casting of RawBytes.
	Flat      any
	flatDType dtypes.DType
	flatLen   int

	// viewOf points to the root owning Buffer when this Buffer is a zero-copy read-only
	// reshaped view sharing RawBytes/Flat. Nil for owning buffers.
	viewOf *Buffer

	// viewRefCount tracks active zero-copy views borrowing this buffer's backing memory.
	// While > 0, this buffer must never be mutated in-place or returned to the buffer pool.
	viewRefCount atomic.Int32

	// pendingPool records that PutBuffer was called on this owning buffer while viewRefCount > 0,
	// deferring pool return/finalization until the last view is released.
	pendingPool atomic.Bool

	// arenaBlock is non-nil when RawBytes is sub-allocated from Backend.activationArena.
	arenaBlock *bfcBlock
}

// isArenaBacked reports whether this buffer's storage comes from activationArena.
func (b *Buffer) isArenaBacked() bool {
	return b != nil && b.arenaBlock != nil
}

var globalBufferVersion atomic.Uint64

func nextBufferVersion() uint64 {
	return globalBufferVersion.Add(1)
}

// Version returns the buffer's monotonic generation counter.
func (b *Buffer) Version() uint64 {
	if b == nil {
		return 0
	}
	return b.version.Load()
}

// IsShared reports whether external code may hold a direct mutable slice to this buffer's storage.
func (b *Buffer) IsShared() bool {
	if b == nil {
		return false
	}
	return b.isShared.Load()
}

// EqualNodeData implements nodeDataComparable for Buffer.
// For Constants, this compares the shape and the actual data values.
func (b *Buffer) EqualNodeData(other NodeDataComparable) bool {
	if b == other {
		return true
	}
	o, ok := other.(*Buffer)
	if !ok || o == nil {
		return false
	}
	if !b.RawShape.Equal(o.RawShape) || b.InUse != o.InUse {
		return false
	}
	byteSize := int(b.RawShape.ByteSize())
	if byteSize > 0 && len(b.RawBytes) >= byteSize && len(o.RawBytes) >= byteSize {
		return bytes.Equal(b.RawBytes[:byteSize], o.RawBytes[:byteSize])
	}
	// Compare flat data by comparing the underlying slice values
	return compareFlatData(b.Flat, o.Flat)
}

// compareFlatData compares two flat data slices element by element.
func compareFlatData(a, b any) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	switch aVal := a.(type) {
	case []float32:
		if bVal, ok := b.([]float32); ok {
			return slices.Equal(aVal, bVal)
		}
	case []float64:
		if bVal, ok := b.([]float64); ok {
			return slices.Equal(aVal, bVal)
		}
	case []int32:
		if bVal, ok := b.([]int32); ok {
			return slices.Equal(aVal, bVal)
		}
	case []int64:
		if bVal, ok := b.([]int64); ok {
			return slices.Equal(aVal, bVal)
		}
	case []int:
		if bVal, ok := b.([]int); ok {
			return slices.Equal(aVal, bVal)
		}
	case []byte:
		if bVal, ok := b.([]byte); ok {
			return bytes.Equal(aVal, bVal)
		}
	case []bool:
		if bVal, ok := b.([]bool); ok {
			return slices.Equal(aVal, bVal)
		}
	}
	// Use reflection to compare slices element by element
	va := reflect.ValueOf(a)
	vb := reflect.ValueOf(b)
	if va.Kind() != reflect.Slice || vb.Kind() != reflect.Slice {
		return false
	}
	if va.Len() != vb.Len() {
		return false
	}
	for i := range va.Len() {
		if va.Index(i).Interface() != vb.Index(i).Interface() {
			return false
		}
	}
	return true
}

// numBufferPoolBuckets is the total number of distinct TwoBitBucketLen sizes
// across the 64-bit integer range (2 * 64 = 128).
const numBufferPoolBuckets = 128

const (
	poolChunkShift = 6
	poolChunkSize  = 1 << poolChunkShift           // 64 buffer slots per chunk
	poolMaxChunks  = 256                           // Up to 16,384 simultaneously idle pooled buffers per size bucket
	poolMaxSlots   = poolMaxChunks * poolChunkSize // 16,384 total slots per size bucket
)

// bufferSlot is a reusable container in a bufferPool's lock-free LIFO Treiber stacks
// (stacks implemented as linked lists via 1-based slot indices) for a single bucketed byte size.
//
// At any time, each allocated slot is in at most one state:
//   - on fullHead: buf != nil (idle buffer ready for Get)
//   - exclusively owned by a goroutine mid-Get or mid-Put
//   - on emptyHead: buf == nil (empty slot ready for Put to reuse)
type bufferSlot struct {
	buf  atomic.Pointer[Buffer]
	next atomic.Uint32
}

// bufferPool is a lock-free LIFO Treiber stack (a stack implemented as a linked list) of reusable Buffers
// for a single bucketed byte size.
//
// Unlike sync.Pool, it does not strand buffers in per-P private slots when the executor
// goroutine migrates across Ps at parallel barriers, and it is not wiped by runtime.GC
// between inference/training steps (it is released when Backend.Finalize is called).
//
// Checked-out buffers are completely decoupled from the pool: Get() atomically clears slot.buf
// and returns the slot index to emptyHead for reuse by Put(). Consequently, the pool holds no
// references to checked-out or user-returned buffers, and slot indices are never exhausted over
// long-running loops (poolMaxSlots bounds only the peak number of simultaneously idle buffers).
//
// To avoid both mutex contention (when many worker goroutines acquire/release scratch buffers
// simultaneously) and the ABA problem (when a popped slot is re-pushed while another goroutine
// is mid-pop), each stack head is a 64-bit atomic value packing a 32-bit monotonic ABA generation
// tag in the upper 32 bits and a 1-based slot index in the lower 32 bits.
type bufferPool struct {
	// fullHead is the head of the stack of slots holding idle *Buffer instances ready for Get().
	// Packs Tag (upper 32 bits) + Link (lower 32 bits, 1-based slot index).
	fullHead atomic.Uint64

	// emptyHead is the head of the stack of empty slots (buf == nil) ready for Put() to reuse.
	// Packs Tag (upper 32 bits) + Link (lower 32 bits, 1-based slot index).
	emptyHead atomic.Uint64

	// nextSlot allocates a fresh 1-based slot index when emptyHead is empty (capped at poolMaxSlots).
	nextSlot atomic.Uint32

	// chunks is a lazily allocated 2D chunked array of buffer slots (grows in chunks of poolChunkSize=64).
	chunks [poolMaxChunks]atomic.Pointer[[poolChunkSize]bufferSlot]
}

func (p *bufferPool) slot(idx uint32) *bufferSlot {
	z := idx - 1
	chunk := p.chunks[z>>poolChunkShift].Load()
	return &chunk[z&(poolChunkSize-1)]
}

func (p *bufferPool) allocSlot() uint32 {
	if p.nextSlot.Load() >= poolMaxSlots {
		return 0
	}
	idx := p.nextSlot.Add(1)
	if idx > poolMaxSlots {
		return 0
	}
	z := idx - 1
	chunkIdx := z >> poolChunkShift
	if p.chunks[chunkIdx].Load() == nil {
		newChunk := new([poolChunkSize]bufferSlot)
		p.chunks[chunkIdx].CompareAndSwap(nil, newChunk)
	}
	return idx
}

func (p *bufferPool) pop(head *atomic.Uint64) uint32 {
	for {
		oldHead := head.Load()
		oldIdx := uint32(oldHead)
		if oldIdx == 0 {
			return 0
		}
		nextIdx := p.slot(oldIdx).next.Load()
		newTag := uint32(oldHead>>32) + 1
		newHead := (uint64(newTag) << 32) | uint64(nextIdx)
		if head.CompareAndSwap(oldHead, newHead) {
			return oldIdx
		}
	}
}

func (p *bufferPool) push(head *atomic.Uint64, slotIdx uint32) {
	s := p.slot(slotIdx)
	for {
		oldHead := head.Load()
		oldIdx := uint32(oldHead)
		newTag := uint32(oldHead>>32) + 1
		s.next.Store(oldIdx)
		newHead := (uint64(newTag) << 32) | uint64(slotIdx)
		if head.CompareAndSwap(oldHead, newHead) {
			return
		}
	}
}

func (p *bufferPool) Get() *Buffer {
	slotIdx := p.pop(&p.fullHead)
	if slotIdx == 0 {
		return nil
	}
	buf := p.slot(slotIdx).buf.Swap(nil)
	p.push(&p.emptyHead, slotIdx)
	return buf
}

func (p *bufferPool) Put(buf *Buffer) {
	slotIdx := p.pop(&p.emptyHead)
	if slotIdx == 0 {
		slotIdx = p.allocSlot()
		if slotIdx == 0 {
			return
		}
	}
	p.slot(slotIdx).buf.Store(buf)
	p.push(&p.fullHead, slotIdx)
}

// bufferPoolBucketIndex maps a bucketedSize produced by support.TwoBitBucketLen
// to a compact index in [0, numBufferPoolBuckets).
func bufferPoolBucketIndex(bucketedSize int) int {
	if bucketedSize <= 2 {
		return max(bucketedSize, 0)
	}
	msbPos := bits.Len(uint(bucketedSize)) - 1
	secondBit := (bucketedSize >> (msbPos - 1)) & 1
	return (msbPos << 1) | secondBit
}

// getBufferPool for given bucketedSize.
func (b *Backend) getBufferPool(bucketedSize int) *bufferPool {
	idx := bufferPoolBucketIndex(bucketedSize)
	pool := b.bufferPools[idx].Load()
	if pool == nil {
		newPool := &bufferPool{}
		if b.bufferPools[idx].CompareAndSwap(nil, newPool) {
			pool = newPool
		} else {
			pool = b.bufferPools[idx].Load()
		}
	}
	return pool
}

// recast re-sets the Flat field based on RawBytes, DType and length.
func (b *Buffer) recast(dtype dtypes.DType, length int) {
	b.flatDType = dtype
	b.flatLen = length
	if length == 0 {
		b.Flat = dtypes.MakeAnySlice(dtype, 0)
		return
	}
	b.Flat = dtypes.UnsafeAnySliceFromBytes(unsafe.Pointer(unsafe.SliceData(b.RawBytes)), dtype, length)
}

const bufferAlignment = 64

// allocAlignedBytes allocates n bytes, aligning the backing slice to bufferAlignment (64 bytes,
// cache-line / AVX-512 width) when beneficial while avoiding wasted RAM on small-memory targets
// (such as Raspberry Pi / embedded devices):
//
//  1. Buffers smaller than bufferAlignment (< 64 bytes, e.g., scalars or tiny vectors) are
//     allocated with plain make([]byte, n): unconditional +63 padding would inflate a 4-byte scalar
//     from Go's 8B size class into the 80B size class (~10x overhead), and no 64-byte vector
//     kernel can operate on fewer than 64 bytes anyway.
//  2. For n >= bufferAlignment, we probe make([]byte, n) first. In Go's allocator, objects > 32 KiB
//     are page-aligned (8 KiB) spans and are already 64-byte aligned; buffer pools also bucket
//     sizes via TwoBitBucketLen (powers of 2 and 1.5*2^k, exact multiples of 8 KiB at >= 8 KiB).
//     Unconditionally requesting n+63 would cross the 8 KiB span boundary and waste an extra 8 KiB
//     page on every large buffer. Only if the initial allocation happens not to be 64-byte aligned
//     (small/medium size classes) do we fall back to n+bufferAlignment-1 and slice at the aligned
//     offset.
func allocAlignedBytes(n int) []byte {
	if n <= 0 {
		return nil
	}
	if n < bufferAlignment {
		return make([]byte, n)
	}
	raw := make([]byte, n)
	addr := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
	if addr&(bufferAlignment-1) == 0 {
		return raw
	}
	padded := make([]byte, n+bufferAlignment-1)
	addr = uintptr(unsafe.Pointer(unsafe.SliceData(padded)))
	offset := int((bufferAlignment - (addr & (bufferAlignment - 1))) & (bufferAlignment - 1))
	return padded[offset : offset+n : offset+n]
}

// GetBuffer with the corresponding shape from the backend pool of buffers if possible, or it allocates a new one.
//
// It returns ErrBackendAlreadyFinalized if the backend is already finalized.
//
// Important: it's not necessarily initialized with zero, since it can reuse old buffers.
//
// See also Buffer.Zeros to initialize it with zeros, if needed.
func (b *Backend) GetBuffer(shape shapes.Shape) (*Buffer, error) {
	if b.IsFinalized() {
		return nil, errors.WithStack(ErrBackendAlreadyFinalized)
	}
	dtype := shape.DType
	length := shape.Size()
	requestedSizeInBytes := dtype.SizeForDimensions(length)
	if b.UseActivationArena && b.activationArena != nil && requestedSizeInBytes >= activationArenaMinBytes {
		buf, err := b.activationArena.allocBuffer(b, shape, requestedSizeInBytes)
		if err != nil {
			return nil, err
		}
		if buf != nil {
			return buf, nil
		}
	}
	return b.getPoolBuffer(shape, dtype, length, requestedSizeInBytes), nil
}

// getPoolBuffer allocates or reuses a Go-heap buffer from the size-bucketed bufferPools,
// bypassing activationArena.
func (b *Backend) getPoolBuffer(shape shapes.Shape, dtype dtypes.DType, length, requestedSizeInBytes int) *Buffer {
	bucketedSize := support.TwoBitBucketLen(requestedSizeInBytes)
	pool := b.getBufferPool(bucketedSize)
	buf := pool.Get()
	if buf == nil {
		buf = &Buffer{RawBytes: allocAlignedBytes(bucketedSize)}
		// fmt.Printf("> Creating buffer:\t(%s) %s\n", humanize.Bytes(bucketedSize), shape)
	}
	buf.RawBackend = b
	buf.InUse = true
	buf.isUserFed = false
	buf.isDonated = false
	buf.isShared.Store(false)
	buf.version.Store(nextBufferVersion())
	buf.arenaBlock = nil
	buf.RawShape = shape
	buf.RawShape.AxisNames = nil
	rank := len(shape.Dimensions)
	if rank <= len(buf.ShapeDimensionsBuffer) {
		buf.RawShape.Dimensions = buf.ShapeDimensionsBuffer[:rank]
	} else {
		buf.RawShape.Dimensions = make([]int, rank)
	}
	copy(buf.RawShape.Dimensions, shape.Dimensions)
	if buf.Flat == nil || buf.flatDType != dtype || buf.flatLen != length {
		buf.recast(dtype, length)
	}
	// buf.randomize() // Useful to help finding where zero-initialized is needed but missing.
	return buf
}

// // randomize fills the buffer with random bits -- useful for testing.
// func (b *Buffer) randomize() {
// 	bBuf := b.mutableBytes()
// 	_, err := io.ReadFull(rand.Reader, bBuf)
// 	if err != nil {
// 		panic(errors.Wrapf(err, "failed to fill buffer with random bits"))
// 	}
// }

// IsView reports whether this buffer is a zero-copy read-only view over another buffer's storage.
func (buffer *Buffer) IsView() bool {
	return buffer != nil && buffer.viewOf != nil
}

// HasLiveViews reports whether any active zero-copy views currently borrow this buffer's storage.
func (buffer *Buffer) HasLiveViews() bool {
	return buffer != nil && buffer.viewRefCount.Load() > 0
}

// NewView creates a zero-copy read-only reshaped view sharing the underlying storage of buffer.
// The view pins the root owning buffer via viewRefCount until released with PutBuffer.
func (buffer *Buffer) NewView(targetShape shapes.Shape) *Buffer {
	root := buffer
	if root.viewOf != nil {
		root = root.viewOf
	}
	root.viewRefCount.Add(1)
	view := &Buffer{
		RawBackend: root.RawBackend,
		InUse:      true,
		RawBytes:   buffer.RawBytes,
		Flat:       buffer.Flat,
		flatDType:  buffer.flatDType,
		flatLen:    buffer.flatLen,
		viewOf:     root,
	}
	view.isShared.Store(root.isShared.Load())
	view.version.Store(nextBufferVersion())
	view.RawShape.DType = targetShape.DType
	rank := len(targetShape.Dimensions)
	if rank <= len(view.ShapeDimensionsBuffer) {
		view.RawShape.Dimensions = view.ShapeDimensionsBuffer[:rank]
	} else {
		view.RawShape.Dimensions = make([]int, rank)
	}
	copy(view.RawShape.Dimensions, targetShape.Dimensions)
	return view
}

// NewSubView creates a zero-copy read-only view of a contiguous sub-slice of buffer starting at
// element offset elemOffset (same non-packed DType). The view pins the root owning buffer via
// viewRefCount until released with PutBuffer.
func (buffer *Buffer) NewSubView(targetShape shapes.Shape, elemOffset int) *Buffer {
	root := buffer
	if root.viewOf != nil {
		root = root.viewOf
	}
	elemSize := targetShape.DType.Size()
	byteOffset := elemOffset * elemSize
	byteLen := targetShape.Size() * elemSize
	subBytes := buffer.RawBytes[byteOffset : byteOffset+byteLen : byteOffset+byteLen]
	root.viewRefCount.Add(1)
	view := &Buffer{
		RawBackend: root.RawBackend,
		InUse:      true,
		RawBytes:   subBytes,
		viewOf:     root,
	}
	view.isShared.Store(root.isShared.Load())
	view.version.Store(nextBufferVersion())
	view.RawShape.DType = targetShape.DType
	rank := len(targetShape.Dimensions)
	if rank <= len(view.ShapeDimensionsBuffer) {
		view.RawShape.Dimensions = view.ShapeDimensionsBuffer[:rank]
	} else {
		view.RawShape.Dimensions = make([]int, rank)
	}
	copy(view.RawShape.Dimensions, targetShape.Dimensions)
	view.recast(targetShape.DType, targetShape.Size())
	return view
}

// PutBuffer back into the backend pool of buffers.
// After this any references to buffer should be dropped.
func (b *Backend) PutBuffer(buffer *Buffer) {
	// fmt.Printf("> Returning buffer:\t(%s) %s\n", humanize.Bytes(len(buffer.RawBytes)), buffer.RawShape)
	if b.IsFinalized() {
		return
	}
	if buffer == nil || !buffer.RawShape.Ok() {
		return
	}
	if !buffer.InUse {
		panic(errors.New("double-freeing Go backend buffer"))
	}
	if buffer.viewOf != nil {
		parent := buffer.viewOf
		buffer.InUse = false
		buffer.RawShape = shapes.Invalid()
		buffer.viewOf = nil
		if parent.viewRefCount.Add(-1) == 0 && parent.pendingPool.CompareAndSwap(true, false) {
			b.releaseBufferNow(parent)
		}
		return
	}
	if buffer.viewRefCount.Load() > 0 {
		buffer.pendingPool.Store(true)
		if buffer.viewRefCount.Load() == 0 && buffer.pendingPool.CompareAndSwap(true, false) {
			b.releaseBufferNow(buffer)
		}
		return
	}
	b.releaseBufferNow(buffer)
}

func (b *Backend) releaseBufferNow(buffer *Buffer) {
	if buffer.arenaBlock != nil {
		if b.activationArena != nil {
			b.activationArena.freeBuffer(buffer)
			return
		}
		buffer.arenaBlock = nil
	}
	if buffer.isUserFed {
		// User-fed buffers are not returned to the pool to avoid unbounded growth
		// when looping through large datasets.
		_ = buffer.Finalize()
		return
	}

	buffer.InUse = false
	buffer.RawShape = shapes.Invalid()
	buffer.version.Store(nextBufferVersion())
	pool := b.getBufferPool(len(buffer.RawBytes))
	pool.Put(buffer)
}

// shallowClone returns a new Buffer struct pointing to the same data.
func (buffer *Buffer) shallowClone() *Buffer {
	newBuf := Buffer{
		RawBackend: buffer.RawBackend,
		RawShape:   shapes.Shape{DType: buffer.RawShape.DType},
		InUse:      buffer.InUse,
		isUserFed:  buffer.isUserFed,
		isDonated:  buffer.isDonated,
		RawBytes:   buffer.RawBytes,
		Flat:       buffer.Flat,
		flatDType:  buffer.flatDType,
		flatLen:    buffer.flatLen,
		arenaBlock: buffer.arenaBlock,
	}
	rank := len(buffer.RawShape.Dimensions)
	if rank <= len(newBuf.ShapeDimensionsBuffer) {
		newBuf.RawShape.Dimensions = newBuf.ShapeDimensionsBuffer[:rank]
		copy(newBuf.RawShape.Dimensions, buffer.RawShape.Dimensions)
	} else {
		newBuf.RawShape.Dimensions = slices.Clone(buffer.RawShape.Dimensions)
	}
	return &newBuf
}

// CopyFlat assumes both flat slices are of the same underlying type.
// Fast paths for common dtypes avoid reflection overhead.
func CopyFlat(flatDst, flatSrc any) {
	// Fast paths for common types to avoid reflection overhead.
	switch dst := flatDst.(type) {
	case []float32:
		copy(dst, flatSrc.([]float32)) //nolint:errcheck
	case []float64:
		copy(dst, flatSrc.([]float64)) //nolint:errcheck
	case []float16.Float16:
		copy(dst, flatSrc.([]float16.Float16)) //nolint:errcheck
	case []bfloat16.BFloat16:
		copy(dst, flatSrc.([]bfloat16.BFloat16)) //nolint:errcheck
	case []int8:
		copy(dst, flatSrc.([]int8)) //nolint:errcheck
	case []int16:
		copy(dst, flatSrc.([]int16)) //nolint:errcheck
	case []int32:
		copy(dst, flatSrc.([]int32)) //nolint:errcheck
	case []int64:
		copy(dst, flatSrc.([]int64)) //nolint:errcheck
	case []int:
		copy(dst, flatSrc.([]int)) //nolint:errcheck
	case []uint8:
		copy(dst, flatSrc.([]uint8)) //nolint:errcheck
	case []uint16:
		copy(dst, flatSrc.([]uint16)) //nolint:errcheck
	case []uint32:
		copy(dst, flatSrc.([]uint32)) //nolint:errcheck
	case []uint64:
		copy(dst, flatSrc.([]uint64)) //nolint:errcheck
	case []bool:
		copy(dst, flatSrc.([]bool)) //nolint:errcheck
	case []complex64:
		copy(dst, flatSrc.([]complex64)) //nolint:errcheck
	case []complex128:
		copy(dst, flatSrc.([]complex128)) //nolint:errcheck
	default:
		// Fallback to reflection for less common types.
		reflect.Copy(reflect.ValueOf(flatDst), reflect.ValueOf(flatSrc))
	}
}

// MutableBytes returns the slice of the bytes used by the flat given -- it works with any of the supported data types for buffers.
func (b *Buffer) MutableBytes() ([]byte, error) {
	if b == nil || !b.RawShape.Ok() {
		return nil, nil
	}
	b.version.Store(nextBufferVersion())
	byteSize := int(b.RawShape.ByteSize())
	if byteSize == 0 {
		return nil, nil
	}
	if len(b.RawBytes) >= byteSize {
		return b.RawBytes[:byteSize], nil
	}
	switch b.RawShape.DType {
	case dtypes.Complex64:
		if flat, ok := b.Flat.([]complex64); ok && len(flat) > 0 {
			return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(flat))), len(flat)*8), nil
		}
	case dtypes.Complex128:
		if flat, ok := b.Flat.([]complex128); ok && len(flat) > 0 {
			return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(flat))), len(flat)*16), nil
		}
	}
	tmpAny, tmpErr := mutableBytesDTypeMap.Get(b.RawShape.DType)
	if tmpErr != nil {
		return nil, tmpErr
	}
	fn := tmpAny.(func(b *Buffer) ([]byte, error)) //nolint:errcheck
	return fn(b)
}

// gobackend:dtypemap MutableBytesGeneric ints,uints,floats,half,bool,packed
var mutableBytesDTypeMap = NewDTypeMap("MutableBytes")

// MutableBytesGeneric is the generic implementation of mutableBytes.
func MutableBytesGeneric[T SupportedTypesConstraints](b *Buffer) ([]byte, error) {
	flat, ok := b.Flat.([]T)
	if !ok || len(flat) == 0 {
		return nil, nil // Handle nil or incorrect types (or return an error)
	}
	ptr := (*byte)(unsafe.Pointer(unsafe.SliceData(flat)))
	size := len(flat) * int(unsafe.Sizeof(*new(T)))
	return unsafe.Slice(ptr, size), nil
}

// UnsafePointer returns an unsafe.Pointer to the underlying data of this buffer.
func (b *Buffer) UnsafePointer() unsafe.Pointer {
	if b == nil || b.RawBytes == nil || b.Flat == nil {
		return nil
	}
	return unsafe.Pointer(unsafe.SliceData(b.RawBytes))
}

// Fill the buffer with the given value.
// It returns an error if the value type doesn't correspond to the buffer dtype.
//
// As a special case, if value is nil, it will fill the buffer with zeroes for the corresponding DType.
func (b *Buffer) Fill(value any) error {
	b.version.Store(nextBufferVersion())
	dtype := b.RawShape.DType
	if value != nil && dtypes.FromAny(value) != dtype {
		return errors.Errorf("fillBuffer: invalid value type %T for buffer of dtype %s", value, dtype)
	}
	tmpAny, tmpErr := fillBufferDTypeMap.Get(dtype)
	if tmpErr != nil {
		panic(tmpErr)
	}
	fillFn := tmpAny.(func(*Buffer, any)) //nolint:errcheck
	fillFn(b, value)
	return nil
}

//gobackend:dtypemap fillBufferGeneric ints,uints,floats,half,bool
var fillBufferDTypeMap = NewDTypeMap("fillBuffer")

// fillBufferGeneric is the generic implementation of Buffer.Fill.
func fillBufferGeneric[T SupportedTypesConstraints](b *Buffer, valueAny any) {
	var value T
	if valueAny != nil {
		value = valueAny.(T) //nolint:errcheck
	}
	flat := b.Flat.([]T) //nolint:errcheck
	for i := range flat {
		flat[i] = value
	}
}

// Zeros fills the buffer with zeros.
//
// It returns a reference to the buffer to allow cascading calls.
func (b *Buffer) Zeros() *Buffer {
	_ = b.Fill(nil)
	return b
}

// Ones fills the buffer with ones.
//
// It returns a reference to the buffer to allow cascading calls.
func (b *Buffer) Ones() *Buffer {
	dtype := b.RawShape.DType
	_ = b.Fill(shapes.CastAsDType(1, dtype))
	return b
}

// CloneBuffer using the pool to allocate a new one.
func (b *Backend) CloneBuffer(buffer *Buffer) (*Buffer, error) {
	if buffer == nil {
		return nil, errors.Errorf("cloneBuffer(%p): buffer was nil -- buffer was already isFinalized", buffer)
	}
	var issues []string
	if buffer.Flat == nil {
		issues = append(issues, "buffer.flat was nil")
	}
	if !buffer.RawShape.Ok() {
		issues = append(issues, "buffer.shape was invalid")
	}
	if !buffer.InUse {
		issues = append(issues, "buffer was marked as not in use (cloning buffer already freed)")
	}
	if len(issues) > 0 {
		return nil, errors.Errorf("cloneBuffer(%p): %s -- buffer was already isFinalized", buffer,
			strings.Join(issues, ", "))
	}
	newBuffer, err := b.GetBuffer(buffer.RawShape)
	if err != nil {
		return nil, err
	}
	CopyFlat(newBuffer.Flat, buffer.Flat)
	return newBuffer, nil
}

// cloneBufferOffArena clones buffer into a Go-heap-backed Buffer (never activationArena),
// used when a buffer escapes top-level Execute() to callers or enters long-lived caches.
func (b *Backend) cloneBufferOffArena(buffer *Buffer) (*Buffer, error) {
	if buffer == nil || buffer.Flat == nil || !buffer.RawShape.Ok() || !buffer.InUse {
		return b.CloneBuffer(buffer)
	}
	if b.IsFinalized() {
		return nil, errors.WithStack(ErrBackendAlreadyFinalized)
	}
	shape := buffer.RawShape
	dtype := shape.DType
	length := shape.Size()
	newBuffer := b.getPoolBuffer(shape, dtype, length, dtype.SizeForDimensions(length))
	CopyFlat(newBuffer.Flat, buffer.Flat)
	return newBuffer, nil
}

// NewBuffer creates a buffer with an exact-sized newly allocated flat space, not owned by the buffer pool.
func NewBuffer(shape shapes.Shape) *Buffer {
	dtype := shape.DType
	length := shape.Size()
	requestedSizeInBytes := dtype.SizeForDimensions(length)
	buf := &Buffer{
		RawBytes:  allocAlignedBytes(requestedSizeInBytes),
		InUse:     true,
		isUserFed: true,
		RawShape:  shape,
	}
	buf.version.Store(nextBufferVersion())
	buf.recast(dtype, length)
	return buf
}

// NewBufferWithBytes creates a non-pooled Buffer backed directly by rawBytes without copying.
// The caller must ensure len(rawBytes) >= shape.ByteSize().
func NewBufferWithBytes(shape shapes.Shape, rawBytes []byte) *Buffer {
	dtype := shape.DType
	length := shape.Size()
	buf := &Buffer{
		RawBytes:  rawBytes,
		InUse:     true,
		isUserFed: true,
		RawShape:  shape,
	}
	buf.isShared.Store(true)
	buf.version.Store(nextBufferVersion())
	buf.recast(dtype, length)
	return buf
}

// markDonated invalidates this Buffer handle after transferring ownership of its backing memory elsewhere.
// It allows one subsequent Finalize() call to succeed as a no-op.
func (buffer *Buffer) markDonated() {
	buffer.InUse = false
	buffer.isDonated = true
	buffer.version.Store(nextBufferVersion())
	buffer.Flat = nil
	buffer.flatDType = dtypes.InvalidDType
	buffer.flatLen = 0
	buffer.RawBytes = nil
	buffer.RawShape = shapes.Invalid()
	buffer.arenaBlock = nil
}

// Finalize allows the client to inform the backend that the buffer is no longer needed and associated resources
// can be freed immediately.
//
// Finalize is idempotent and safe to call multiple times, after donation, or after the backend is finalized.
func (buffer *Buffer) Finalize() error {
	if buffer == nil {
		return nil
	}
	if buffer.arenaBlock != nil {
		blk := buffer.arenaBlock
		buffer.arenaBlock = nil
		if buffer.RawBackend != nil && buffer.RawBackend.activationArena != nil {
			buffer.RawBackend.activationArena.freeBlockOnly(blk)
		}
	}
	buffer.isDonated = false
	buffer.InUse = false
	buffer.version.Store(nextBufferVersion())
	buffer.Flat = nil
	buffer.flatDType = dtypes.InvalidDType
	buffer.flatLen = 0
	buffer.RawBytes = nil
	buffer.RawShape = shapes.Invalid()
	return nil
}

// Shape returns the shape for the buffer.
func (buffer *Buffer) Shape() (shapes.Shape, error) {
	if buffer == nil || !buffer.InUse || !buffer.RawShape.Ok() {
		return shapes.Invalid(), errors.Errorf("Shape(%p): buffer is nil or finalized", buffer)
	}
	if buffer.RawBackend != nil && buffer.RawBackend.IsFinalized() {
		return shapes.Invalid(), errors.Wrapf(compute.ErrBackendFinalized, "Shape(%p)", buffer)
	}
	return buffer.RawShape.Clone(), nil
}

// DeviceNum returns the deviceNum for the buffer.
func (buffer *Buffer) DeviceNum() (compute.DeviceNum, error) {
	if buffer == nil || !buffer.InUse {
		return 0, errors.Errorf("DeviceNum(%p): buffer is nil or finalized", buffer)
	}
	if buffer.RawBackend != nil && buffer.RawBackend.IsFinalized() {
		return 0, errors.Wrapf(compute.ErrBackendFinalized, "DeviceNum(%p)", buffer)
	}
	return 0, nil
}

// ToFlatData transfers the flat values of the buffer to the Go flat array.
// The slice flat must have the exact number of elements required to store the compute.Buffer shape.
func (buffer *Buffer) ToFlatData(flat any) error {
	if buffer == nil || !buffer.InUse || buffer.Flat == nil {
		return errors.Errorf("ToFlatData(%p): buffer is nil or finalized", buffer)
	}
	if buffer.RawBackend != nil {
		if !buffer.RawBackend.lifecycle.Enter() {
			return errors.Wrapf(compute.ErrBackendFinalized, "ToFlatData(%p)", buffer)
		}
		defer buffer.RawBackend.lifecycle.Leave()
	}
	CopyFlat(flat, buffer.Flat)
	return nil
}

// BufferFromFlatData transfers data from Go given as a flat slice (of the type corresponding to the shape DType)
// to the deviceNum, and returns the corresponding compute.Buffer.
func (b *Backend) BufferFromFlatData(deviceNum compute.DeviceNum, flat any, shape shapes.Shape) (compute.Buffer,
	error) {
	if !b.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: BufferFromFlatData", BackendName)
	}
	defer b.lifecycle.Leave()
	if deviceNum != 0 {
		return nil,
			errors.Errorf("backend (%s) only supports deviceNum 0, cannot create buffer on deviceNum %d (shape=%s)",
				b.Name(), deviceNum, shape)
	}
	// For packed sub-byte types (Int4, Uint4, Int2, Uint2), flat data is []byte (packed bytes).
	// dtypes.FromGoType(byte) returns Uint8, not Int4, so we validate the element
	// type directly rather than round-tripping through FromGoType.
	if shape.DType.IsPacked() {
		if reflect.TypeOf(flat).Elem() != reflect.TypeFor[byte]() {
			return nil, errors.Errorf("sub-byte dtype %s requires []byte packed flat data, got %s",
				shape.DType, reflect.TypeOf(flat).Elem())
		}
	} else if dtypes.FromGoType(reflect.TypeOf(flat).Elem()) != shape.DType {
		return nil, errors.Errorf("flat data type (%s) does not match shape DType (%s)",
			reflect.TypeOf(flat).Elem(), shape.DType)
	}
	buffer := NewBuffer(shape)
	buffer.RawBackend = b

	CopyFlat(buffer.Flat, flat)
	return buffer, nil
}

// HasSharedBuffers returns whether the backend supports "shared buffers": these are buffers
// that can be used directly by the engine and has a local address that can be read or mutated
// directly by the client.
func (b *Backend) HasSharedBuffers() bool {
	return true
}

// NewSharedBuffer returns a "shared buffer" that can be both used as input for execution of
// computations and directly read or mutated by the clients.
//
// It panics if the backend doesn't support shared buffers -- see HasSharedBuffer.
//
// The shared buffer should not be mutated while it is used by an execution.
// Also, the shared buffer cannot be "donated" during execution.
//
// When done, to release the memory, call BufferFinalized on the returned buffer.
//
// It returns a handle to the buffer and a slice of the corresponding data type pointing
// to the shared data.
func (b *Backend) NewSharedBuffer(deviceNum compute.DeviceNum, shape shapes.Shape) (buffer compute.Buffer,
	flat any, err error) {
	if !b.lifecycle.Enter() {
		return nil, nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: NewSharedBuffer", BackendName)
	}
	defer b.lifecycle.Leave()
	if deviceNum != 0 {
		return nil, nil,
			errors.Errorf("backend (%s) only supports deviceNum 0, cannot create buffer on deviceNum %d (shape=%s)",
				b.Name(), deviceNum, shape)
	}
	goBuffer := NewBuffer(shape)
	goBuffer.RawBackend = b
	goBuffer.isShared.Store(true)
	return goBuffer, goBuffer.Flat, nil
}

// Data returns a slice pointing to the buffer storage memory directly.
//
// This only works if HasSharedBuffer is true, that is, if the backend engine runs on CPU, or
// shares CPU memory.
//
// The returned slice becomes invalid after the buffer is destroyed.
func (buffer *Buffer) Data() (flat any, err error) {
	if buffer == nil || !buffer.InUse || buffer.Flat == nil {
		return nil, errors.Errorf("Data(%p): buffer is nil or finalized", buffer)
	}
	if buffer.RawBackend != nil && buffer.RawBackend.IsFinalized() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "Data(%p)", buffer)
	}
	buffer.isShared.Store(true)
	buffer.version.Store(nextBufferVersion())
	return buffer.Flat, nil
}

// CopyToDevice implements the compute.Buffer interface.
func (buffer *Buffer) CopyToDevice(deviceNum compute.DeviceNum) (compute.Buffer, error) {
	if buffer != nil && buffer.RawBackend != nil && buffer.RawBackend.IsFinalized() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "CopyToDevice(%p)", buffer)
	}
	return nil, errors.Errorf("backend %q: multi-device not supported on this backend", BackendName)
}

// Backend returns the backend that owns this buffer.
func (buffer *Buffer) Backend() compute.Backend {
	return buffer.RawBackend
}

// Check does a sanity-check on the buffer.
// Returns a corresponding error if something is wrong.
//
// Used only for debugging.
func (buffer *Buffer) Check() error {
	var issues []string
	if buffer == nil {
		return errors.Errorf("Check(%p): buffer was nil", buffer)
	}
	if buffer.Flat == nil {
		issues = append(issues, "buffer.Flat was nil")
	}
	if !buffer.RawShape.Ok() {
		issues = append(issues, "buffer.RawShape was invalid")
	}
	if !buffer.InUse {
		issues = append(issues, "buffer was marked as not in use")
	}
	if buffer.Flat != nil && buffer.RawShape.Ok() {
		expectedFlatLen := buffer.RawShape.Size()
		if buffer.RawShape.DType.IsPacked() {
			expectedFlatLen = int(buffer.RawShape.ByteSize())
		}
		if expectedFlatLen != reflect.ValueOf(buffer.Flat).Len() {
			issues = append(issues, fmt.Sprintf("expected flat len %d != len(buffer.Flat): %d", expectedFlatLen, reflect.ValueOf(buffer.Flat).Len()))
		}
	}
	if len(issues) > 0 {
		return errors.Errorf("Check(%p, shape=%s): %s",
			buffer, buffer.RawShape, strings.Join(issues, "; "))
	}
	return nil
}
