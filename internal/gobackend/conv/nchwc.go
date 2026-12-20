// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"hash/maphash"
	"math/bits"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/shapes"
)

const (
	nchwcMaxBlock = 16

	// NCHWcTileFlagAccumulate adds onto existing output buffer instead of initializing from zero/bias.
	NCHWcTileFlagAccumulate int64 = 1 << 0
	// NCHWcTileFlagRelu applies max(x, 0) in-register before storing.
	NCHWcTileFlagRelu int64 = 1 << 1
	// NCHWcTileFlagClamp applies min(max(x, clampMin), clampMax) in-register before storing.
	NCHWcTileFlagClamp int64 = 1 << 2
)

// NCHWcTileArgs is the single-pointer ABI shared by Go dispatch and architecture assembly
// microkernels (AVX-512 NCHW16c, AVX2 NCHW8c, future NEON/SME) for direct NCHWc kH×kW and 1×1 convs.
//
// Field offsets are fixed and referenced directly from assembly:
//
//	0:   InPtr          8:   WPtr0          16:  WPtr1
//	24:  OutPtr0        32:  OutPtr1        40:  BiasPtr0
//	48:  BiasPtr1       56:  ResPtr0        64:  ResPtr1
//	72:  ICBlocks       80:  KyCount        88:  KxCount
//	96:  InStepBytes    104: InRowStride    112: InBlockStride
//	120: WKyStride      128: WBlockStride   136: Flags
//	144: ClampMin       148: ClampMax
type NCHWcTileArgs struct {
	InPtr         unsafe.Pointer
	WPtr0         unsafe.Pointer
	WPtr1         unsafe.Pointer
	OutPtr0       unsafe.Pointer
	OutPtr1       unsafe.Pointer
	BiasPtr0      unsafe.Pointer
	BiasPtr1      unsafe.Pointer
	ResPtr0       unsafe.Pointer
	ResPtr1       unsafe.Pointer
	ICBlocks      int64
	KyCount       int64
	KxCount       int64
	InStepBytes   int64
	InRowStride   int64
	InBlockStride int64
	WKyStride     int64
	WBlockStride  int64
	Flags         int64
	ClampMin      float32
	ClampMax      float32
}

// NCHWcDirectRowFn executes a contiguous row segment of nPixels output pixels for either
// 1 OCblock (ocPair == false, cBlk channels) or 2 OCblocks (ocPair == true, 2*cBlk channels).
type NCHWcDirectRowFn func(args *NCHWcTileArgs, nPixels int, ocPair bool)

// NCHWcStemRowFn executes a row of a Stem convolution (NCHW input with IC < cBlk -> NCHWc output).
type NCHWcStemRowFn func(
	inBatch []float32, inC, inH, inW int,
	packedW []float32, ocBlocks, kH, kW, strideH, strideW, padTop, padLeft int,
	outBatch []float32, outH, outW, outY int,
	bias []float32, resBatch []float32,
	flags int64, clampMin, clampMax float32,
)

// NCHWcDepthwisePlaneFn executes rows [yStart, yEnd) of a single (batch, cBlock) plane of an NCHWc 2D depthwise conv.
type NCHWcDepthwisePlaneFn func(
	inPlane, wBlock, outPlane []float32,
	inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
)

// NCHWcReorderBlockFn converts a single (batch, cBlock) block between NCHW and NCHWc.
type NCHWcReorderBlockFn func(src, dst []float32, validC, hw int)

// NCHWcReduceSumBlockFn sums hw cBlk-channel vectors in plane into out[:validC].
type NCHWcReduceSumBlockFn func(plane, out []float32, validC, hw int)

// NCHWcReduceWindowPlaneFn runs 2D spatial pooling on one (batch, cBlock) NCHWc plane.
type NCHWcReduceWindowPlaneFn func(
	inP, outP []float32,
	inH, inW, outH, outW, winH, winW, strideH, strideW, padTop, padLeft int,
	redType compute.ReduceOpType, initVal float32,
)

// NCHWcDirectConvParams holds the flattened parameters for an NCHWc Standard,
// Pointwise 1x1, or Concat-1x1 convolution, allowing architecture backends
// (such as ARM64 SME) to run custom multi-OC tiling and dynamic work-stealing.
type NCHWcDirectConvParams struct {
	BlockSize        int
	Batch            int
	InH, InW         int
	OutC             int
	OutH, OutW       int
	KH, KW           int
	StrideH, StrideW int
	PadTop, PadLeft  int
	Inputs           [][]float32 // len == 1 for Standard/Pointwise1x1, len >= 1 for Concat1x1
	BranchICBlocks   []int       // channel blocks per input branch
	PackedW          []float32   // [ocBlocks, totalICBlocks, kH, kW, cBlk, cBlk]
	OutFlat          []float32
	Bias             []float32
	ResFlat          []float32
	Flags            int64
	ClampMin         float32
	ClampMax         float32
}

// NCHWcKernelSet bundles a channel block size (e.g. 16 for AVX-512 / ARM64 SME,
// 8 for AVX2 / ARM64 NEON) with its matching architecture kernels so the block size
// and every kernel are guaranteed to agree.
type NCHWcKernelSet struct {
	BlockSize      int
	DirectConvExec func(backend *gobackend.Backend, p *NCHWcDirectConvParams) bool
	DirectRow      NCHWcDirectRowFn
	StemRow        NCHWcStemRowFn
	DepthwisePlane NCHWcDepthwisePlaneFn
	ReorderTo      NCHWcReorderBlockFn
	ReorderFrom    NCHWcReorderBlockFn
	ReduceSumBlock NCHWcReduceSumBlockFn
	ReduceWinPlane NCHWcReduceWindowPlaneFn
}

var (
	nchwcMu         sync.Mutex
	nchwcPrio       gobackend.RegisterPriority
	nchwcKernels    *NCHWcKernelSet
	nchwcEnabledEnv = parseNCHWcEnv()
)

func parseNCHWcEnv() bool {
	for _, key := range []string{"GOMLX_GO_CONV_NCHWC", "GOMLX_GO_CONV_NCHW16C"} {
		v := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
		if v == "0" || v == "false" || v == "no" || v == "off" {
			return false
		}
	}
	return true
}

func activeNCHWcKernels() *NCHWcKernelSet {
	nchwcMu.Lock()
	defer nchwcMu.Unlock()
	if !nchwcEnabledEnv {
		return nil
	}
	return nchwcKernels
}

// ActiveNCHWcBlockSize returns the active NCHWc channel block size (e.g. 16 for AVX-512,
// 8 for AVX2), or 0 if NCHWc is unavailable or disabled.
func ActiveNCHWcBlockSize() int {
	ks := activeNCHWcKernels()
	if ks == nil {
		return 0
	}
	return ks.BlockSize
}

// SetNCHWcEnabledForTest temporarily overrides whether NCHWc layout optimization is enabled,
// returning a restore callback. Intended for tests comparing NCHWc vs baseline NCHW outputs.
func SetNCHWcEnabledForTest(enabled bool) func() {
	nchwcMu.Lock()
	prev := nchwcEnabledEnv
	nchwcEnabledEnv = enabled
	nchwcMu.Unlock()
	return func() {
		nchwcMu.Lock()
		nchwcEnabledEnv = prev
		nchwcMu.Unlock()
	}
}

// RegisterNCHWcKernelSet registers an architecture-optimized NCHWc kernel set.
// Higher priority wins (e.g. AVX-512 NCHW16c > AVX2 NCHW8c).
func RegisterNCHWcKernelSet(priority gobackend.RegisterPriority, set NCHWcKernelSet) {
	if set.DirectRow == nil || (set.BlockSize != 4 && set.BlockSize != 8 && set.BlockSize != 16) {
		return
	}
	nchwcMu.Lock()
	defer nchwcMu.Unlock()
	if priority >= nchwcPrio {
		nchwcPrio = priority
		cp := set
		nchwcKernels = &cp
	}
}

func nchwcBlocks(c, cBlk int) int {
	return (c + cBlk - 1) / cBlk
}

// packKernelStandardNCHWc packs an OIHW kernel [outC, inC, kH, kW] into
// [ocBlocks, icBlocks, kH, kW, cBlk_ic, cBlk_oc] with zero-padded tail lanes.
// When kH == 1 && kW == 1 and reorderTo != nil, uses the architecture SIMD transpose
// kernel directly on each [ocValid, inC] block (bit-identical layout).
func packKernelStandardNCHWc(backend *gobackend.Backend, reorderTo func(src, dst []float32, validC, hw int), w, dst []float32, outC, inC, kH, kW, cBlk int) {
	ocBlocks := nchwcBlocks(outC, cBlk)
	icBlocks := nchwcBlocks(inC, cBlk)
	kHW := kH * kW
	cBlkSq := cBlk * cBlk
	ocStride := inC * kHW
	dstOCBlockStride := icBlocks * kHW * cBlkSq

	packOCBlock := func(ocb int) {
		ocStart := ocb * cBlk
		ocValid := min(cBlk, outC-ocStart)
		dstOCBase := ocb * dstOCBlockStride
		if kHW == 1 && reorderTo != nil {
			reorderTo(w[ocStart*inC:(ocStart+ocValid)*inC], dst[dstOCBase:dstOCBase+inC*cBlk], ocValid, inC)
			if inC < icBlocks*cBlk {
				clear(dst[dstOCBase+inC*cBlk : dstOCBase+dstOCBlockStride])
			}
			return
		}
		for icb := range icBlocks {
			icStart := icb * cBlk
			icValid := min(cBlk, inC-icStart)
			dstICBase := dstOCBase + icb*kHW*cBlkSq
			if icValid < cBlk || ocValid < cBlk {
				clear(dst[dstICBase : dstICBase+kHW*cBlkSq])
			}
			// Sequential read over w (oc outer, ic middle, kPos inner); writes stay inside
			// the L1D-hot kHW*cBlkSq tile (~9 KiB for 3x3 at cBlk=16).
			for oc := range ocValid {
				wOCBase := (ocStart+oc)*ocStride + icStart*kHW
				for ic := range icValid {
					wSrc := w[wOCBase+ic*kHW : wOCBase+(ic+1)*kHW]
					dstOff := dstICBase + ic*cBlk + oc
					for kPos, v := range wSrc {
						dst[dstOff+kPos*cBlkSq] = v
					}
				}
			}
		}
	}

	if backend != nil && backend.Scheduler != nil && ocBlocks >= 2 && outC*inC*kHW >= 16384 {
		backend.Scheduler.ParallelizeChunks(ocBlocks, 1, func(start, end int) {
			for ocb := start; ocb < end; ocb++ {
				packOCBlock(ocb)
			}
		})
	} else {
		for ocb := range ocBlocks {
			packOCBlock(ocb)
		}
	}
}

// packKernelConcat1x1NCHWc packs a 1x1 OIHW kernel [outC, sum(branchInCs), 1, 1] into
// per-branch NCHWc blocks [ocBlocks, sum(ceil(brC/cBlk)), cBlk_ic, cBlk_oc], with each
// branch starting on a fresh icBlock boundary and zero-padded in its tail lanes.
// When all branchInCs are multiples of cBlk, this layout is identical to packKernelStandardNCHWc.
func packKernelConcat1x1NCHWc(backend *gobackend.Backend, reorderTo func(src, dst []float32, validC, hw int), w, dst []float32, outC int, branchInCs []int, cBlk int) {
	ocBlocks := nchwcBlocks(outC, cBlk)
	totalInC := 0
	totalICBlocks := 0
	allAlignedPrefix := true
	for i, brC := range branchInCs {
		totalInC += brC
		totalICBlocks += nchwcBlocks(brC, cBlk)
		if i < len(branchInCs)-1 && brC%cBlk != 0 {
			allAlignedPrefix = false
		}
	}
	if allAlignedPrefix && reorderTo != nil {
		packKernelStandardNCHWc(backend, reorderTo, w, dst, outC, totalInC, 1, 1, cBlk)
		return
	}
	cBlkSq := cBlk * cBlk
	dstOCBlockStride := totalICBlocks * cBlkSq

	packOCBlock := func(ocb int) {
		ocStart := ocb * cBlk
		ocValid := min(cBlk, outC-ocStart)
		dstOCBase := ocb * dstOCBlockStride
		inCOff := 0
		icbOff := 0
		for _, brC := range branchInCs {
			brBlocks := nchwcBlocks(brC, cBlk)
			for localICB := range brBlocks {
				icLocalStart := localICB * cBlk
				icValid := min(cBlk, brC-icLocalStart)
				dstBlockBase := dstOCBase + (icbOff+localICB)*cBlkSq
				if icValid < cBlk || ocValid < cBlk {
					clear(dst[dstBlockBase : dstBlockBase+cBlkSq])
				}
				for oc := range ocValid {
					wRow := w[(ocStart+oc)*totalInC+inCOff+icLocalStart:]
					for ic := range icValid {
						dst[dstBlockBase+ic*cBlk+oc] = wRow[ic]
					}
				}
			}
			inCOff += brC
			icbOff += brBlocks
		}
	}

	if backend != nil && backend.Scheduler != nil && ocBlocks >= 2 && outC*totalInC >= 16384 {
		backend.Scheduler.ParallelizeChunks(ocBlocks, 1, func(start, end int) {
			for ocb := start; ocb < end; ocb++ {
				packOCBlock(ocb)
			}
		})
	} else {
		for ocb := range ocBlocks {
			packOCBlock(ocb)
		}
	}
}

// packKernelStemNCHWc packs an OIHW kernel [outC, inC, kH, kW] (for IC < cBlk) into
// [ocBlocks, inC, kH, kW, cBlk_oc] with zero-padded tail lanes.
func packKernelStemNCHWc(w, dst []float32, outC, inC, kH, kW, cBlk int) {
	ocBlocks := nchwcBlocks(outC, cBlk)
	kHW := kH * kW
	ocStride := inC * kHW
	for ocb := range ocBlocks {
		ocStart := ocb * cBlk
		ocValid := min(cBlk, outC-ocStart)
		dstOCBase := ocb * inC * kHW * cBlk
		if ocValid < cBlk {
			clear(dst[dstOCBase : dstOCBase+inC*kHW*cBlk])
		}
		for ic := range inC {
			for kPos := range kHW {
				dstVec := dst[dstOCBase+(ic*kHW+kPos)*cBlk : dstOCBase+(ic*kHW+kPos)*cBlk+cBlk]
				for oc := range ocValid {
					dstVec[oc] = w[(ocStart+oc)*ocStride+ic*kHW+kPos]
				}
			}
		}
	}
}

// packKernelDepthwiseNCHWc packs a depthwise OIHW kernel [C, 1, kH, kW] into
// [cBlocks, kH, kW, cBlk] with zero-padded tail lanes.
func packKernelDepthwiseNCHWc(w, dst []float32, c, kH, kW, cBlk int) {
	cBlocks := nchwcBlocks(c, cBlk)
	kHW := kH * kW
	for cb := range cBlocks {
		cStart := cb * cBlk
		cValid := min(cBlk, c-cStart)
		dstBase := cb * kHW * cBlk
		if cValid < cBlk {
			clear(dst[dstBase : dstBase+kHW*cBlk])
		}
		for kPos := range kHW {
			dstVec := dst[dstBase+kPos*cBlk : dstBase+kPos*cBlk+cBlk]
			for ci := range cValid {
				dstVec[ci] = w[(cStart+ci)*kHW+kPos]
			}
		}
	}
}

func buildPaddedBiasNCHWc(biasFlat []float32, outC int, dst []float32) {
	clear(dst)
	if len(biasFlat) == 1 {
		v := biasFlat[0]
		for c := range outC {
			dst[c] = v
		}
		return
	}
	copy(dst[:outC], biasFlat[:outC])
}

type nchwcConvKind uint8

const (
	nchwcKindStandard nchwcConvKind = iota
	nchwcKindPointwise1x1
	nchwcKindConcat1x1
	nchwcKindStem
	nchwcKindDepthwise
)

func allocAlignedFloat32(n int) []float32 {
	if n <= 0 {
		return nil
	}
	raw := make([]float32, n+16)
	addr := uintptr(unsafe.Pointer(&raw[0]))
	if rem := addr & 63; rem != 0 {
		shift := (64 - rem) / 4
		return raw[shift : shift+uintptr(n)]
	}
	return raw[:n]
}

// nchwcPackedCache caches a packed NCHWc kernel for a parameter/captured weight buffer
// (typically a model.Variable weight in inference). For non-shared buffers, (buf, version)
// is an exact O(1) immutability check; for shared buffers (NewSharedBuffer), the content
// hash is also verified so external in-place mutations always invalidate the cache.
type nchwcPackedCache struct {
	buf     *gobackend.Buffer
	version uint64
	hash    uint64
	packedW []float32
}

var nchwcHashSeed = maphash.MakeSeed()

func hashBufferBytes(backend *gobackend.Backend, buf *gobackend.Buffer) uint64 {
	byteSize := int(buf.RawShape.ByteSize())
	if byteSize <= 0 || len(buf.RawBytes) < byteSize {
		return 1
	}
	raw := buf.RawBytes[:byteSize]
	const chunkBytes = 256 * 1024
	if backend == nil || backend.Scheduler == nil || !backend.Scheduler.IsEnabled() || byteSize < 2*chunkBytes {
		h := maphash.Bytes(nchwcHashSeed, raw)
		if h == 0 {
			h = 1
		}
		return h
	}
	numChunks := (byteSize + chunkBytes - 1) / chunkBytes
	var partials [256]uint64
	var chunkHashes []uint64
	if numChunks <= len(partials) {
		chunkHashes = partials[:numChunks]
	} else {
		chunkHashes = make([]uint64, numChunks)
	}
	backend.Scheduler.ParallelizeChunks(numChunks, 1, func(start, end int) {
		for c := start; c < end; c++ {
			lo := c * chunkBytes
			hi := min(lo+chunkBytes, byteSize)
			chunkHashes[c] = maphash.Bytes(nchwcHashSeed, raw[lo:hi])
		}
	})
	var combined uint64 = 0x9e3779b97f4a7c15
	for _, ch := range chunkHashes {
		combined = bits.RotateLeft64(combined^ch, 17) * 0xbf58476d1ce4e5b9
	}
	if combined == 0 {
		combined = 1
	}
	return combined
}

// nchwcConvData holds compile-time precomputed metadata and optional constant-weight caches
// for an NCHWc-rewritten ConvGeneral node.
type nchwcConvData struct {
	orig        *convNode
	ks          *NCHWcKernelSet
	cBlk        int
	kind        nchwcConvKind
	logicalOut  shapes.Shape // [B, outC, outH, outW] (B may be dynamic)
	inC         int
	inH, inW    int
	outC        int
	outH, outW  int
	kH, kW      int
	strideH     int
	strideW     int
	padTop      int
	padLeft     int
	postOp      convPostOp
	branchInCs  []int     // non-nil for nchwcKindConcat1x1
	cachedW     []float32 // pre-packed constant kernel if kernel node was OpTypeConstant
	cachedBias  []float32 // padded constant bias [ocBlocks*cBlk] if bias node was OpTypeConstant
	cacheParamW bool      // true when kernel input is OpTypeParameter or OpTypeCapturedValue
	paramWCache atomic.Pointer[nchwcPackedCache]
}

func (d *nchwcConvData) postOpPreservesZero(clampMin, clampMax float32, hasClamp bool) bool {
	if hasClamp && (clampMin > 0 || clampMax < 0) {
		return false
	}
	return activationPreservesZero(d.postOp.activation.Type)
}

func activationPreservesZero(t compute.ActivationType) bool {
	switch t {
	case compute.ActivationNone, compute.ActivationRelu, compute.ActivationSilu,
		compute.ActivationHardSwish, compute.ActivationGelu,
		compute.ActivationTanh, compute.ActivationLeakyRelu:
		return true
	default:
		return false
	}
}

func zeroTailLanesNCHWc(backend *gobackend.Backend, out []float32, b, outC, outH, outW, cBlk int) {
	rem := outC % cBlk
	if rem == 0 {
		return
	}
	ocBlocks := nchwcBlocks(outC, cBlk)
	hw := outH * outW
	lastBlock := ocBlocks - 1
	batchStride := ocBlocks * hw * cBlk
	clearBatch := func(bi int) {
		base := bi*batchStride + lastBlock*hw*cBlk
		for p := range hw {
			clear(out[base+p*cBlk+rem : base+(p+1)*cBlk])
		}
	}
	if backend != nil && backend.Scheduler != nil && b > 1 && b*hw >= 4096 {
		backend.Scheduler.ParallelizeChunks(b, 1, func(start, end int) {
			for bi := start; bi < end; bi++ {
				clearBatch(bi)
			}
		})
		return
	}
	for bi := range b {
		clearBatch(bi)
	}
}

func applyGenericActivationNCHWc(backend *gobackend.Backend, out []float32, actCfg compute.ActivationConfig) {
	if actCfg.Type == compute.ActivationNone {
		return
	}
	actFn, _ := activations.GetForConfig[float32](actCfg)
	if actFn == nil {
		return
	}
	n := len(out)
	if backend != nil && backend.Scheduler != nil && n >= 65536 {
		backend.Scheduler.ParallelizeChunks(n, 4096, func(start, end int) {
			actFn(out[start:end])
		})
		return
	}
	actFn(out)
}

func execConvNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcConvData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	outC, outH, outW := d.outC, d.outH, d.outW
	ocBlocks := nchwcBlocks(outC, cBlk)

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, ocBlocks, outH, outW, cBlk))
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	outFlat := outBuf.Flat.([]float32)

	// Prepare bias (padded to ocBlocks*cBlk).
	var biasSlice []float32
	var biasScratchBuf *gobackend.Buffer
	if d.postOp.biasInputIdx >= 0 {
		if d.cachedBias != nil {
			biasSlice = d.cachedBias
		} else {
			biasScratchBuf, biasSlice, err = GetScratchFloat32(backend, ocBlocks*cBlk)
			if err != nil {
				backend.PutBuffer(outBuf)
				return nil, err
			}
			defer backend.PutBuffer(biasScratchBuf)
			biasIn, biasInScratch, err := bufferToFloat32Slice(backend, inputs[d.postOp.biasInputIdx])
			if err != nil {
				backend.PutBuffer(outBuf)
				return nil, err
			}
			if biasInScratch != nil {
				defer backend.PutBuffer(biasInScratch)
			}
			buildPaddedBiasNCHWc(biasIn, outC, biasSlice)
		}
	}

	// Prepare residual (already in NCHWc layout).
	var resFlat []float32
	if d.postOp.residualInputIdx >= 0 {
		resFlat = inputs[d.postOp.residualInputIdx].Flat.([]float32)
	}

	// Prepare activation / clamp flags for in-register epilogue.
	var flags int64
	var clampMin, clampMax float32
	hasClamp := d.postOp.clampMinInputIdx >= 0 && d.postOp.clampMaxInputIdx >= 0
	var genericActFn activations.InPlaceFn[float32]
	if hasClamp {
		clampMin = scalarBufferToFloat32(inputs[d.postOp.clampMinInputIdx])
		clampMax = scalarBufferToFloat32(inputs[d.postOp.clampMaxInputIdx])
		flags |= NCHWcTileFlagClamp
	} else if d.postOp.activation.Type == compute.ActivationRelu {
		flags |= NCHWcTileFlagRelu
	} else if d.postOp.activation.Type != compute.ActivationNone {
		genericActFn, _ = activations.GetForConfig[float32](d.postOp.activation)
	}

	actApplied := false
	switch d.kind {
	case nchwcKindDepthwise:
		if err := d.execDepthwise(backend, inputs, outFlat, biasSlice, resFlat, flags, clampMin, clampMax, genericActFn); err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
		actApplied = genericActFn != nil
	case nchwcKindStem:
		if err := d.execStem(backend, inputs, outFlat, biasSlice, resFlat, flags, clampMin, clampMax, genericActFn); err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
		actApplied = genericActFn != nil
	case nchwcKindPointwise1x1:
		var err error
		actApplied, err = d.execPointwise1x1(backend, inputs, outFlat, biasSlice, resFlat, flags, clampMin, clampMax, genericActFn)
		if err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
	case nchwcKindConcat1x1:
		var err error
		actApplied, err = d.execConcat1x1(backend, inputs, outFlat, biasSlice, resFlat, flags, clampMin, clampMax, genericActFn)
		if err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
	default: // nchwcKindStandard
		var err error
		actApplied, err = d.execStandard(backend, inputs, outFlat, biasSlice, resFlat, flags, clampMin, clampMax, genericActFn)
		if err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
	}

	if d.postOp.activation.Type != compute.ActivationNone && d.postOp.activation.Type != compute.ActivationRelu && !hasClamp && !actApplied {
		applyGenericActivationNCHWc(backend, outFlat, d.postOp.activation)
	}
	if outC%cBlk != 0 && !d.postOpPreservesZero(clampMin, clampMax, hasClamp) {
		zeroTailLanesNCHWc(backend, outFlat, B, outC, outH, outW, cBlk)
	}
	return outBuf, nil
}

func (d *nchwcConvData) getPackedW(
	backend *gobackend.Backend,
	kernelBuf *gobackend.Buffer,
	packedElems int,
	packFn func(kerFlat, packedW []float32),
) ([]float32, *gobackend.Buffer, error) {
	if d.cachedW != nil {
		return d.cachedW, nil, nil
	}
	if d.cacheParamW {
		bufVer := kernelBuf.Version()
		isShared := kernelBuf.IsShared()
		var h uint64
		if entry := d.paramWCache.Load(); entry != nil && entry.buf == kernelBuf && entry.version == bufVer {
			if !isShared {
				return entry.packedW, nil, nil
			}
			h = hashBufferBytes(backend, kernelBuf)
			if h == entry.hash {
				return entry.packedW, nil, nil
			}
		}
		if isShared && h == 0 {
			h = hashBufferBytes(backend, kernelBuf)
		}
		kerFlat, kerScratch, err := bufferToFloat32Slice(backend, kernelBuf)
		if err != nil {
			return nil, nil, err
		}
		if kerScratch != nil {
			defer backend.PutBuffer(kerScratch)
		}
		packedW := allocAlignedFloat32(packedElems)
		packFn(kerFlat, packedW)
		d.paramWCache.Store(&nchwcPackedCache{
			buf:     kernelBuf,
			version: bufVer,
			hash:    h,
			packedW: packedW,
		})
		return packedW, nil, nil
	}
	wBuf, packedW, err := GetScratchFloat32(backend, packedElems)
	if err != nil {
		return nil, nil, err
	}
	kerFlat, kerScratch, err := bufferToFloat32Slice(backend, kernelBuf)
	if err != nil {
		backend.PutBuffer(wBuf)
		return nil, nil, err
	}
	if kerScratch != nil {
		defer backend.PutBuffer(kerScratch)
	}
	packFn(kerFlat, packedW)
	return packedW, wBuf, nil
}

func (d *nchwcConvData) getPackedStandardW(backend *gobackend.Backend, kernelBuf *gobackend.Buffer) ([]float32, *gobackend.Buffer, error) {
	cBlk := d.cBlk
	ocBlocks := nchwcBlocks(d.outC, cBlk)
	icBlocks := nchwcBlocks(d.inC, cBlk)
	return d.getPackedW(backend, kernelBuf, ocBlocks*icBlocks*d.kH*d.kW*cBlk*cBlk, func(kerFlat, packedW []float32) {
		packKernelStandardNCHWc(backend, d.ks.ReorderTo, kerFlat, packedW, d.outC, d.inC, d.kH, d.kW, cBlk)
	})
}

func (d *nchwcConvData) execStandard(
	backend *gobackend.Backend, inputs []*gobackend.Buffer,
	outFlat, biasSlice, resFlat []float32,
	flags int64, clampMin, clampMax float32,
	actFn activations.InPlaceFn[float32],
) (bool, error) {
	packedW, wBuf, err := d.getPackedStandardW(backend, inputs[1])
	if err != nil {
		return false, err
	}
	if wBuf != nil {
		defer backend.PutBuffer(wBuf)
	}

	cBlk := d.cBlk
	inFlat := inputs[0].Flat.([]float32)
	B := inputs[0].RawShape.Dimensions[0]
	icBlocks := nchwcBlocks(d.inC, cBlk)
	if d.ks.DirectConvExec != nil {
		p := NCHWcDirectConvParams{
			BlockSize:      cBlk,
			Batch:          B,
			InH:            d.inH,
			InW:            d.inW,
			OutC:           d.outC,
			OutH:           d.outH,
			OutW:           d.outW,
			KH:             d.kH,
			KW:             d.kW,
			StrideH:        d.strideH,
			StrideW:        d.strideW,
			PadTop:         d.padTop,
			PadLeft:        d.padLeft,
			Inputs:         [][]float32{inFlat},
			BranchICBlocks: []int{icBlocks},
			PackedW:        packedW,
			OutFlat:        outFlat,
			Bias:           biasSlice,
			ResFlat:        resFlat,
			Flags:          flags,
			ClampMin:       clampMin,
			ClampMax:       clampMax,
		}
		if d.ks.DirectConvExec(backend, &p) {
			return false, nil
		}
	}

	cBlkSq := cBlk * cBlk
	inH, inW := d.inH, d.inW
	outH, outW := d.outH, d.outW
	kH, kW := d.kH, d.kW
	strideH, strideW := d.strideH, d.strideW
	padTop, padLeft := d.padTop, d.padLeft
	ocBlocks := nchwcBlocks(d.outC, cBlk)

	inRowStrideElems := inW * cBlk
	inBlockStrideElems := inH * inRowStrideElems
	inBatchStrideElems := icBlocks * inBlockStrideElems
	outRowStrideElems := outW * cBlk
	outBlockStrideElems := outH * outRowStrideElems
	outBatchStrideElems := ocBlocks * outBlockStrideElems

	wKxStrideElems := cBlkSq
	wKyStrideElems := kW * wKxStrideElems
	wBlockStrideElems := kH * wKyStrideElems
	wOCBlockStrideElems := icBlocks * wBlockStrideElems

	inStepBytes := int64(strideW * cBlk * 4)
	inRowStrideBytes := int64(inRowStrideElems * 4)
	inBlockStrideBytes := int64(inBlockStrideElems * 4)
	wKyStrideBytes := int64(wKyStrideElems * 4)
	wBlockStrideBytes := int64(wBlockStrideElems * 4)

	xIntStart, xIntEnd := interiorOutRange(outW, inW, kW, strideW, padLeft, 1)

	inBasePtr := unsafe.Pointer(unsafe.SliceData(inFlat))
	wBasePtr := unsafe.Pointer(unsafe.SliceData(packedW))
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	var biasBasePtr, resBasePtr unsafe.Pointer
	if len(biasSlice) > 0 {
		biasBasePtr = unsafe.Pointer(unsafe.SliceData(biasSlice))
	}
	if len(resFlat) > 0 {
		resBasePtr = unsafe.Pointer(unsafe.SliceData(resFlat))
	}

	rowFn := d.ks.DirectRow
	numOCGroups := (ocBlocks + 1) / 2

	runRowGroup := func(args *NCHWcTileArgs, b, ocg, outY int) {
		ocb0 := ocg * 2
		ocPair := ocb0+1 < ocBlocks

		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		kyCount := kyEnd - kyStart

		inBatchOff := uintptr(b*inBatchStrideElems) * 4
		outRow0Off := uintptr(b*outBatchStrideElems+ocb0*outBlockStrideElems+outY*outRowStrideElems) * 4
		outRow1Off := outRow0Off + uintptr(outBlockStrideElems)*4
		w0BaseOff := uintptr(ocb0*wOCBlockStrideElems) * 4
		w1BaseOff := w0BaseOff + uintptr(wOCBlockStrideElems)*4

		args.ICBlocks = int64(icBlocks)
		args.InStepBytes = inStepBytes
		args.InRowStride = inRowStrideBytes
		args.InBlockStride = inBlockStrideBytes
		args.WKyStride = wKyStrideBytes
		args.WBlockStride = wBlockStrideBytes
		args.Flags = flags
		args.ClampMin = clampMin
		args.ClampMax = clampMax
		if biasBasePtr != nil {
			args.BiasPtr0 = unsafe.Add(biasBasePtr, uintptr(ocb0*cBlk)*4)
			if ocPair {
				args.BiasPtr1 = unsafe.Add(biasBasePtr, uintptr((ocb0+1)*cBlk)*4)
			} else {
				args.BiasPtr1 = nil
			}
		} else {
			args.BiasPtr0 = nil
			args.BiasPtr1 = nil
		}

		if kyCount <= 0 {
			args.ICBlocks = 0
			args.KyCount = 0
			args.KxCount = 0
			args.OutPtr0 = unsafe.Add(outBasePtr, outRow0Off)
			if ocPair {
				args.OutPtr1 = unsafe.Add(outBasePtr, outRow1Off)
			}
			if resBasePtr != nil {
				args.ResPtr0 = unsafe.Add(resBasePtr, outRow0Off)
				if ocPair {
					args.ResPtr1 = unsafe.Add(resBasePtr, outRow1Off)
				}
			} else {
				args.ResPtr0 = nil
				args.ResPtr1 = nil
			}
			rowFn(args, outW, ocPair)
			return
		}

		args.KyCount = int64(kyCount)
		inRowYOff := inBatchOff + uintptr((inY0+kyStart)*inRowStrideElems)*4
		wKyStartOff := uintptr(kyStart*wKyStrideElems) * 4

		// Left border pixels.
		for outX := 0; outX < xIntStart; outX++ {
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			pxOff := uintptr(outX*cBlk) * 4
			args.OutPtr0 = unsafe.Add(outBasePtr, outRow0Off+pxOff)
			if ocPair {
				args.OutPtr1 = unsafe.Add(outBasePtr, outRow1Off+pxOff)
			}
			if resBasePtr != nil {
				args.ResPtr0 = unsafe.Add(resBasePtr, outRow0Off+pxOff)
				if ocPair {
					args.ResPtr1 = unsafe.Add(resBasePtr, outRow1Off+pxOff)
				}
			} else {
				args.ResPtr0 = nil
				args.ResPtr1 = nil
			}
			if kxStart < kxEnd {
				args.ICBlocks = int64(icBlocks)
				args.KxCount = int64(kxEnd - kxStart)
				args.InPtr = unsafe.Add(inBasePtr, inRowYOff+uintptr((inX0+kxStart)*cBlk)*4)
				wOff := wKyStartOff + uintptr(kxStart*wKxStrideElems)*4
				args.WPtr0 = unsafe.Add(wBasePtr, w0BaseOff+wOff)
				if ocPair {
					args.WPtr1 = unsafe.Add(wBasePtr, w1BaseOff+wOff)
				}
			} else {
				args.ICBlocks = 0
				args.KxCount = 0
			}
			rowFn(args, 1, ocPair)
		}

		// Interior pixels.
		if xIntEnd > xIntStart {
			inX0 := xIntStart*strideW - padLeft
			pxOff := uintptr(xIntStart*cBlk) * 4
			args.ICBlocks = int64(icBlocks)
			args.KxCount = int64(kW)
			args.InPtr = unsafe.Add(inBasePtr, inRowYOff+uintptr(inX0*cBlk)*4)
			args.WPtr0 = unsafe.Add(wBasePtr, w0BaseOff+wKyStartOff)
			if ocPair {
				args.WPtr1 = unsafe.Add(wBasePtr, w1BaseOff+wKyStartOff)
			}
			args.OutPtr0 = unsafe.Add(outBasePtr, outRow0Off+pxOff)
			if ocPair {
				args.OutPtr1 = unsafe.Add(outBasePtr, outRow1Off+pxOff)
			}
			if resBasePtr != nil {
				args.ResPtr0 = unsafe.Add(resBasePtr, outRow0Off+pxOff)
				if ocPair {
					args.ResPtr1 = unsafe.Add(resBasePtr, outRow1Off+pxOff)
				}
			} else {
				args.ResPtr0 = nil
				args.ResPtr1 = nil
			}
			rowFn(args, xIntEnd-xIntStart, ocPair)
		}

		// Right border pixels.
		for outX := xIntEnd; outX < outW; outX++ {
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			pxOff := uintptr(outX*cBlk) * 4
			args.OutPtr0 = unsafe.Add(outBasePtr, outRow0Off+pxOff)
			if ocPair {
				args.OutPtr1 = unsafe.Add(outBasePtr, outRow1Off+pxOff)
			}
			if resBasePtr != nil {
				args.ResPtr0 = unsafe.Add(resBasePtr, outRow0Off+pxOff)
				if ocPair {
					args.ResPtr1 = unsafe.Add(resBasePtr, outRow1Off+pxOff)
				}
			} else {
				args.ResPtr0 = nil
				args.ResPtr1 = nil
			}
			if kxStart < kxEnd {
				args.ICBlocks = int64(icBlocks)
				args.KxCount = int64(kxEnd - kxStart)
				args.InPtr = unsafe.Add(inBasePtr, inRowYOff+uintptr((inX0+kxStart)*cBlk)*4)
				wOff := wKyStartOff + uintptr(kxStart*wKxStrideElems)*4
				args.WPtr0 = unsafe.Add(wBasePtr, w0BaseOff+wOff)
				if ocPair {
					args.WPtr1 = unsafe.Add(wBasePtr, w1BaseOff+wOff)
				}
			} else {
				args.ICBlocks = 0
				args.KxCount = 0
			}
			rowFn(args, 1, ocPair)
		}
	}

	stripH := 4
	if outH >= 56 {
		stripH = 8
	}
	numStripsY := (outH + stripH - 1) / stripH
	totalTasks := B * numOCGroups * numStripsY
	if backend.Scheduler != nil && totalTasks > 1 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			var args NCHWcTileArgs
			for task := start; task < end; task++ {
				b := task / (numOCGroups * numStripsY)
				rem := task % (numOCGroups * numStripsY)
				ocg := rem / numStripsY
				sy := rem % numStripsY
				yStart := sy * stripH
				yEnd := min(yStart+stripH, outH)
				for y := yStart; y < yEnd; y++ {
					runRowGroup(&args, b, ocg, y)
				}
				if actFn != nil {
					ocb0 := ocg * 2
					ocPair := ocb0+1 < ocBlocks
					stripElems := (yEnd - yStart) * outRowStrideElems
					off0 := b*outBatchStrideElems + ocb0*outBlockStrideElems + yStart*outRowStrideElems
					actFn(outFlat[off0 : off0+stripElems])
					if ocPair {
						off1 := off0 + outBlockStrideElems
						actFn(outFlat[off1 : off1+stripElems])
					}
				}
			}
		})
	} else {
		var args NCHWcTileArgs
		for b := range B {
			for ocg := range numOCGroups {
				for y := range outH {
					runRowGroup(&args, b, ocg, y)
				}
				if actFn != nil {
					ocb0 := ocg * 2
					ocPair := ocb0+1 < ocBlocks
					off0 := b*outBatchStrideElems + ocb0*outBlockStrideElems
					actFn(outFlat[off0 : off0+outBlockStrideElems])
					if ocPair {
						off1 := off0 + outBlockStrideElems
						actFn(outFlat[off1 : off1+outBlockStrideElems])
					}
				}
			}
		}
	}
	return actFn != nil, nil
}

func (d *nchwcConvData) execPointwise1x1(
	backend *gobackend.Backend, inputs []*gobackend.Buffer,
	outFlat, biasSlice, resFlat []float32,
	flags int64, clampMin, clampMax float32,
	actFn activations.InPlaceFn[float32],
) (bool, error) {
	packedW, wBuf, err := d.getPackedStandardW(backend, inputs[1])
	if err != nil {
		return false, err
	}
	if wBuf != nil {
		defer backend.PutBuffer(wBuf)
	}

	cBlk := d.cBlk
	cBlkSq := cBlk * cBlk
	cBlkBytes := int64(cBlk * 4)
	cBlkSqBytes := int64(cBlkSq * 4)

	inFlat := inputs[0].Flat.([]float32)
	B := inputs[0].RawShape.Dimensions[0]
	hw := d.outH * d.outW
	icBlocks := nchwcBlocks(d.inC, cBlk)
	if d.ks.DirectConvExec != nil {
		p := NCHWcDirectConvParams{
			BlockSize:      cBlk,
			Batch:          B,
			InH:            d.inH,
			InW:            d.inW,
			OutC:           d.outC,
			OutH:           d.outH,
			OutW:           d.outW,
			KH:             1,
			KW:             1,
			StrideH:        1,
			StrideW:        1,
			Inputs:         [][]float32{inFlat},
			BranchICBlocks: []int{icBlocks},
			PackedW:        packedW,
			OutFlat:        outFlat,
			Bias:           biasSlice,
			ResFlat:        resFlat,
			Flags:          flags,
			ClampMin:       clampMin,
			ClampMax:       clampMax,
		}
		if d.ks.DirectConvExec(backend, &p) {
			return false, nil
		}
	}
	ocBlocks := nchwcBlocks(d.outC, cBlk)

	inBlockStrideElems := hw * cBlk
	inBatchStrideElems := icBlocks * inBlockStrideElems
	outBlockStrideElems := hw * cBlk
	outBatchStrideElems := ocBlocks * outBlockStrideElems
	wOCBlockStrideElems := icBlocks * cBlkSq

	inBasePtr := unsafe.Pointer(unsafe.SliceData(inFlat))
	wBasePtr := unsafe.Pointer(unsafe.SliceData(packedW))
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	var biasBasePtr, resBasePtr unsafe.Pointer
	if len(biasSlice) > 0 {
		biasBasePtr = unsafe.Pointer(unsafe.SliceData(biasSlice))
	}
	if len(resFlat) > 0 {
		resBasePtr = unsafe.Pointer(unsafe.SliceData(resFlat))
	}

	rowFn := d.ks.DirectRow
	numOCGroups := (ocBlocks + 1) / 2

	totalMACs := B * d.inC * d.outC * hw
	numPixTiles := 1
	if hw > 768 {
		numPixTiles = (hw + 767) / 768
	}
	if backend.Scheduler != nil && totalMACs >= 100_000 && hw >= 128 {
		targetTasks := 2 * max(1, backend.Scheduler.MaxParallelism())
		if B*numOCGroups*numPixTiles < targetTasks {
			wantTiles := (targetTasks + B*numOCGroups - 1) / (B * numOCGroups)
			maxTiles := hw / 64
			if wantTiles > maxTiles {
				wantTiles = maxTiles
			}
			if wantTiles > numPixTiles {
				numPixTiles = wantTiles
			}
		}
	}
	pixTile := (hw + numPixTiles - 1) / numPixTiles
	if numPixTiles > 1 {
		pixTile = (pixTile + 7) &^ 7
		numPixTiles = (hw + pixTile - 1) / pixTile
	}
	totalTasks := B * numOCGroups * numPixTiles

	runTask := func(args *NCHWcTileArgs, b, ocg, pt int) {
		ocb0 := ocg * 2
		ocPair := ocb0+1 < ocBlocks
		pStart := pt * pixTile
		nPixels := min(pixTile, hw-pStart)

		inOff := uintptr(b*inBatchStrideElems+pStart*cBlk) * 4
		out0Off := uintptr(b*outBatchStrideElems+ocb0*outBlockStrideElems+pStart*cBlk) * 4
		out1Off := out0Off + uintptr(outBlockStrideElems)*4
		w0Off := uintptr(ocb0*wOCBlockStrideElems) * 4
		w1Off := w0Off + uintptr(wOCBlockStrideElems)*4

		args.InPtr = unsafe.Add(inBasePtr, inOff)
		args.WPtr0 = unsafe.Add(wBasePtr, w0Off)
		args.OutPtr0 = unsafe.Add(outBasePtr, out0Off)
		if ocPair {
			args.WPtr1 = unsafe.Add(wBasePtr, w1Off)
			args.OutPtr1 = unsafe.Add(outBasePtr, out1Off)
		}
		if biasBasePtr != nil {
			args.BiasPtr0 = unsafe.Add(biasBasePtr, uintptr(ocb0*cBlk)*4)
			if ocPair {
				args.BiasPtr1 = unsafe.Add(biasBasePtr, uintptr((ocb0+1)*cBlk)*4)
			} else {
				args.BiasPtr1 = nil
			}
		} else {
			args.BiasPtr0 = nil
			args.BiasPtr1 = nil
		}
		if resBasePtr != nil {
			args.ResPtr0 = unsafe.Add(resBasePtr, out0Off)
			if ocPair {
				args.ResPtr1 = unsafe.Add(resBasePtr, out1Off)
			} else {
				args.ResPtr1 = nil
			}
		} else {
			args.ResPtr0 = nil
			args.ResPtr1 = nil
		}
		args.ICBlocks = int64(icBlocks)
		args.KyCount = 1
		args.KxCount = 1
		args.InStepBytes = cBlkBytes
		args.InRowStride = cBlkBytes
		args.InBlockStride = int64(inBlockStrideElems * 4)
		args.WKyStride = cBlkSqBytes
		args.WBlockStride = cBlkSqBytes
		args.Flags = flags
		args.ClampMin = clampMin
		args.ClampMax = clampMax
		rowFn(args, nPixels, ocPair)
		if actFn != nil {
			nElems := nPixels * cBlk
			o0 := b*outBatchStrideElems + ocb0*outBlockStrideElems + pStart*cBlk
			actFn(outFlat[o0 : o0+nElems])
			if ocPair {
				o1 := o0 + outBlockStrideElems
				actFn(outFlat[o1 : o1+nElems])
			}
		}
	}

	if backend.Scheduler != nil && totalTasks > 1 && totalMACs >= 100_000 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			var args NCHWcTileArgs
			for task := start; task < end; task++ {
				b := task / (numOCGroups * numPixTiles)
				rem := task % (numOCGroups * numPixTiles)
				ocg := rem / numPixTiles
				pt := rem % numPixTiles
				runTask(&args, b, ocg, pt)
			}
		})
	} else {
		var args NCHWcTileArgs
		for b := range B {
			for ocg := range numOCGroups {
				for pt := range numPixTiles {
					runTask(&args, b, ocg, pt)
				}
			}
		}
	}
	return actFn != nil, nil
}

func (d *nchwcConvData) getPackedConcat1x1W(backend *gobackend.Backend, kernelBuf *gobackend.Buffer) ([]float32, *gobackend.Buffer, error) {
	cBlk := d.cBlk
	ocBlocks := nchwcBlocks(d.outC, cBlk)
	totalICBlocks := 0
	for _, brC := range d.branchInCs {
		totalICBlocks += nchwcBlocks(brC, cBlk)
	}
	return d.getPackedW(backend, kernelBuf, ocBlocks*totalICBlocks*cBlk*cBlk, func(kerFlat, packedW []float32) {
		packKernelConcat1x1NCHWc(backend, d.ks.ReorderTo, kerFlat, packedW, d.outC, d.branchInCs, cBlk)
	})
}

func (d *nchwcConvData) execConcat1x1(
	backend *gobackend.Backend, inputs []*gobackend.Buffer,
	outFlat, biasSlice, resFlat []float32,
	flags int64, clampMin, clampMax float32,
	actFn activations.InPlaceFn[float32],
) (bool, error) {
	packedW, wBuf, err := d.getPackedConcat1x1W(backend, inputs[1])
	if err != nil {
		return false, err
	}
	if wBuf != nil {
		defer backend.PutBuffer(wBuf)
	}

	cBlk := d.cBlk
	cBlkSq := cBlk * cBlk
	cBlkBytes := int64(cBlk * 4)
	cBlkSqBytes := int64(cBlkSq * 4)

	B := inputs[0].RawShape.Dimensions[0]
	hw := d.outH * d.outW
	ocBlocks := nchwcBlocks(d.outC, cBlk)
	numBranches := len(d.branchInCs)

	branchPtrs := make([]unsafe.Pointer, numBranches)
	branchFlats := make([][]float32, numBranches)
	branchICBlocks := make([]int, numBranches)
	branchWBlockOffs := make([]int, numBranches)
	branchBatchStrides := make([]int, numBranches)

	icBlockCursor := 0
	for brIdx := range numBranches {
		var buf *gobackend.Buffer
		if brIdx == 0 {
			buf = inputs[0]
		} else {
			buf = inputs[d.orig.concatExtraStartIdx+brIdx-1]
		}
		flat := buf.Flat.([]float32)
		branchFlats[brIdx] = flat
		branchPtrs[brIdx] = unsafe.Pointer(unsafe.SliceData(flat))
		brBlocks := nchwcBlocks(d.branchInCs[brIdx], cBlk)
		branchICBlocks[brIdx] = brBlocks
		branchWBlockOffs[brIdx] = icBlockCursor
		branchBatchStrides[brIdx] = brBlocks * hw * cBlk
		icBlockCursor += brBlocks
	}
	totalICBlocks := icBlockCursor
	if d.ks.DirectConvExec != nil {
		p := NCHWcDirectConvParams{
			BlockSize:      cBlk,
			Batch:          B,
			InH:            d.inH,
			InW:            d.inW,
			OutC:           d.outC,
			OutH:           d.outH,
			OutW:           d.outW,
			KH:             1,
			KW:             1,
			StrideH:        1,
			StrideW:        1,
			Inputs:         branchFlats,
			BranchICBlocks: branchICBlocks,
			PackedW:        packedW,
			OutFlat:        outFlat,
			Bias:           biasSlice,
			ResFlat:        resFlat,
			Flags:          flags,
			ClampMin:       clampMin,
			ClampMax:       clampMax,
		}
		if d.ks.DirectConvExec(backend, &p) {
			return false, nil
		}
	}

	outBlockStrideElems := hw * cBlk
	outBatchStrideElems := ocBlocks * outBlockStrideElems
	wOCBlockStrideElems := totalICBlocks * cBlkSq
	inBlockStrideBytes := int64(hw * cBlk * 4)

	wBasePtr := unsafe.Pointer(unsafe.SliceData(packedW))
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	var biasBasePtr, resBasePtr unsafe.Pointer
	if len(biasSlice) > 0 {
		biasBasePtr = unsafe.Pointer(unsafe.SliceData(biasSlice))
	}
	if len(resFlat) > 0 {
		resBasePtr = unsafe.Pointer(unsafe.SliceData(resFlat))
	}

	rowFn := d.ks.DirectRow
	numOCGroups := (ocBlocks + 1) / 2
	pixTile := hw
	if hw > 384 {
		pixTile = 384
	}
	numPixTiles := (hw + pixTile - 1) / pixTile
	totalTasks := B * numOCGroups * numPixTiles

	runTask := func(args *NCHWcTileArgs, b, ocg, pt int) {
		ocb0 := ocg * 2
		ocPair := ocb0+1 < ocBlocks
		pStart := pt * pixTile
		nPixels := min(pixTile, hw-pStart)

		out0Off := uintptr(b*outBatchStrideElems+ocb0*outBlockStrideElems+pStart*cBlk) * 4
		out1Off := out0Off + uintptr(outBlockStrideElems)*4
		w0BaseOff := uintptr(ocb0*wOCBlockStrideElems) * 4
		w1BaseOff := w0BaseOff + uintptr(wOCBlockStrideElems)*4

		args.OutPtr0 = unsafe.Add(outBasePtr, out0Off)
		if ocPair {
			args.OutPtr1 = unsafe.Add(outBasePtr, out1Off)
		}
		args.KyCount = 1
		args.KxCount = 1
		args.InStepBytes = cBlkBytes
		args.InRowStride = cBlkBytes
		args.InBlockStride = inBlockStrideBytes
		args.WKyStride = cBlkSqBytes
		args.WBlockStride = cBlkSqBytes
		args.ClampMin = clampMin
		args.ClampMax = clampMax

		for brIdx := range numBranches {
			isFirst := brIdx == 0
			isLast := brIdx == numBranches-1
			inOff := uintptr(b*branchBatchStrides[brIdx]+pStart*cBlk) * 4
			wOff := uintptr(branchWBlockOffs[brIdx]*cBlkSq) * 4
			args.InPtr = unsafe.Add(branchPtrs[brIdx], inOff)
			args.WPtr0 = unsafe.Add(wBasePtr, w0BaseOff+wOff)
			if ocPair {
				args.WPtr1 = unsafe.Add(wBasePtr, w1BaseOff+wOff)
			}
			args.ICBlocks = int64(branchICBlocks[brIdx])

			if isFirst {
				if biasBasePtr != nil {
					args.BiasPtr0 = unsafe.Add(biasBasePtr, uintptr(ocb0*cBlk)*4)
					if ocPair {
						args.BiasPtr1 = unsafe.Add(biasBasePtr, uintptr((ocb0+1)*cBlk)*4)
					} else {
						args.BiasPtr1 = nil
					}
				} else {
					args.BiasPtr0 = nil
					args.BiasPtr1 = nil
				}
				args.ResPtr0 = nil
				args.ResPtr1 = nil
				args.Flags = 0
			} else {
				args.BiasPtr0 = nil
				args.BiasPtr1 = nil
				args.ResPtr0 = nil
				args.ResPtr1 = nil
				args.Flags = NCHWcTileFlagAccumulate
			}
			if isLast {
				if resBasePtr != nil {
					args.ResPtr0 = unsafe.Add(resBasePtr, out0Off)
					if ocPair {
						args.ResPtr1 = unsafe.Add(resBasePtr, out1Off)
					}
				}
				args.Flags |= flags
			}
			rowFn(args, nPixels, ocPair)
		}
		if actFn != nil {
			nElems := nPixels * cBlk
			o0 := b*outBatchStrideElems + ocb0*outBlockStrideElems + pStart*cBlk
			actFn(outFlat[o0 : o0+nElems])
			if ocPair {
				o1 := o0 + outBlockStrideElems
				actFn(outFlat[o1 : o1+nElems])
			}
		}
	}

	if backend.Scheduler != nil && totalTasks > 1 {
		totalInBytes := B * totalICBlocks * hw * cBlk * 4
		runRange := func(start, end int) {
			var args NCHWcTileArgs
			for task := start; task < end; task++ {
				b := task / (numOCGroups * numPixTiles)
				rem := task % (numOCGroups * numPixTiles)
				ocg := rem / numPixTiles
				pt := rem % numPixTiles
				runTask(&args, b, ocg, pt)
			}
		}
		// When multi-branch concat inputs across all batches exceed typical L3 (> 24 MiB) and
		// multiple OC groups reuse the same input image, sweep batches together with shared-front
		// guided scheduling so workers share the active image's branches in LLC.
		if totalInBytes > 24*1024*1024 && numOCGroups >= 4 {
			backend.Scheduler.ParallelizeChunksGuided(totalTasks, 1, runRange)
		} else {
			backend.Scheduler.ParallelizeChunks(totalTasks, 1, runRange)
		}
	} else {
		var args NCHWcTileArgs
		for b := range B {
			for ocg := range numOCGroups {
				for pt := range numPixTiles {
					runTask(&args, b, ocg, pt)
				}
			}
		}
	}
	return actFn != nil, nil
}

func (d *nchwcConvData) execStem(
	backend *gobackend.Backend, inputs []*gobackend.Buffer,
	outFlat, biasSlice, resFlat []float32,
	flags int64, clampMin, clampMax float32,
	actFn activations.InPlaceFn[float32],
) error {
	cBlk := d.cBlk
	ocBlocks := nchwcBlocks(d.outC, cBlk)
	packedW, wBuf, err := d.getPackedW(backend, inputs[1], ocBlocks*d.inC*d.kH*d.kW*cBlk, func(kerFlat, slice []float32) {
		packKernelStemNCHWc(kerFlat, slice, d.outC, d.inC, d.kH, d.kW, cBlk)
	})
	if err != nil {
		return err
	}
	if wBuf != nil {
		defer backend.PutBuffer(wBuf)
	}

	inFlat, inScratch, err := bufferToFloat32Slice(backend, inputs[0])
	if err != nil {
		return err
	}
	if inScratch != nil {
		defer backend.PutBuffer(inScratch)
	}
	B := inputs[0].RawShape.Dimensions[0]
	inBatchStride := d.inC * d.inH * d.inW
	outBatchStride := ocBlocks * d.outH * d.outW * cBlk

	stemFn := d.ks.StemRow
	totalRows := B * d.outH
	runRow := func(idx int) {
		b := idx / d.outH
		outY := idx % d.outH
		inBatch := inFlat[b*inBatchStride : (b+1)*inBatchStride]
		outBatch := outFlat[b*outBatchStride : (b+1)*outBatchStride]
		var resBatch []float32
		if len(resFlat) > 0 {
			resBatch = resFlat[b*outBatchStride : (b+1)*outBatchStride]
		}
		if stemFn != nil {
			stemFn(inBatch, d.inC, d.inH, d.inW, packedW, ocBlocks, d.kH, d.kW,
				d.strideH, d.strideW, d.padTop, d.padLeft,
				outBatch, d.outH, d.outW, outY, biasSlice, resBatch, flags, clampMin, clampMax)
		} else {
			convNCHWcStemRowScalar(inBatch, d.inC, d.inH, d.inW, packedW, ocBlocks, cBlk, d.kH, d.kW,
				d.strideH, d.strideW, d.padTop, d.padLeft,
				outBatch, d.outH, d.outW, outY, biasSlice, resBatch, flags, clampMin, clampMax)
		}
		if actFn != nil {
			outBlockStride := d.outH * d.outW * cBlk
			rowStride := d.outW * cBlk
			for ocb := range ocBlocks {
				off := ocb*outBlockStride + outY*rowStride
				actFn(outBatch[off : off+rowStride])
			}
		}
	}

	if backend.Scheduler != nil && totalRows > 1 {
		backend.Scheduler.ParallelizeChunks(totalRows, 1, func(start, end int) {
			for idx := start; idx < end; idx++ {
				runRow(idx)
			}
		})
	} else {
		for idx := range totalRows {
			runRow(idx)
		}
	}
	return nil
}

func (d *nchwcConvData) execDepthwise(
	backend *gobackend.Backend, inputs []*gobackend.Buffer,
	outFlat, biasSlice, resFlat []float32,
	flags int64, clampMin, clampMax float32,
	actFn activations.InPlaceFn[float32],
) error {
	cBlk := d.cBlk
	cBlocks := nchwcBlocks(d.outC, cBlk)
	packedW, wBuf, err := d.getPackedW(backend, inputs[1], cBlocks*d.kH*d.kW*cBlk, func(kerFlat, slice []float32) {
		packKernelDepthwiseNCHWc(kerFlat, slice, d.outC, d.kH, d.kW, cBlk)
	})
	if err != nil {
		return err
	}
	if wBuf != nil {
		defer backend.PutBuffer(wBuf)
	}

	inFlat := inputs[0].Flat.([]float32)
	B := inputs[0].RawShape.Dimensions[0]
	inPlaneStride := d.inH * d.inW * cBlk
	outPlaneStride := d.outH * d.outW * cBlk
	wBlockStride := d.kH * d.kW * cBlk

	dwFn := d.ks.DepthwisePlane
	totalPlanes := B * cBlocks
	yStrips := 1
	if totalPlanes < 64 && d.outH >= 28 {
		yStrips = 4
	}
	stripH := (d.outH + yStrips - 1) / yStrips
	totalTasks := totalPlanes * yStrips

	runTask := func(taskIdx int) {
		planeIdx := taskIdx / yStrips
		sy := taskIdx % yStrips
		yStart := sy * stripH
		if yStart >= d.outH {
			return
		}
		yEnd := min(yStart+stripH, d.outH)
		cb := planeIdx % cBlocks
		inPlane := inFlat[planeIdx*inPlaneStride : (planeIdx+1)*inPlaneStride]
		outPlane := outFlat[planeIdx*outPlaneStride : (planeIdx+1)*outPlaneStride]
		wBlock := packedW[cb*wBlockStride : (cb+1)*wBlockStride]
		var biasBlock []float32
		if len(biasSlice) > 0 {
			biasBlock = biasSlice[cb*cBlk : (cb+1)*cBlk]
		}
		var resPlane []float32
		if len(resFlat) > 0 {
			resPlane = resFlat[planeIdx*outPlaneStride : (planeIdx+1)*outPlaneStride]
		}
		if dwFn != nil {
			dwFn(inPlane, wBlock, outPlane, d.inH, d.inW, d.outH, d.outW, yStart, yEnd,
				d.kH, d.kW, d.strideH, d.strideW, d.padTop, d.padLeft,
				biasBlock, resPlane, flags, clampMin, clampMax)
		} else {
			convNCHWcDepthwisePlaneScalar(inPlane, wBlock, outPlane, cBlk, d.inH, d.inW, d.outH, d.outW, yStart, yEnd,
				d.kH, d.kW, d.strideH, d.strideW, d.padTop, d.padLeft,
				biasBlock, resPlane, flags, clampMin, clampMax)
		}
		if actFn != nil {
			rowStride := d.outW * cBlk
			actFn(outPlane[yStart*rowStride : yEnd*rowStride])
		}
	}

	totalMACs := B * d.outC * d.outH * d.outW * d.kH * d.kW
	if backend.Scheduler != nil && totalTasks > 1 && totalMACs >= 100_000 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			for t := start; t < end; t++ {
				runTask(t)
			}
		})
	} else {
		for t := range totalTasks {
			runTask(t)
		}
	}
	return nil
}

func convNCHWcStemRowScalar(
	inBatch []float32, inC, inH, inW int,
	packedW []float32, ocBlocks, cBlk, kH, kW, strideH, strideW, padTop, padLeft int,
	outBatch []float32, outH, outW, outY int,
	bias []float32, resBatch []float32,
	flags int64, clampMin, clampMax float32,
) {
	inY0 := outY*strideH - padTop
	kyStart := max(0, -inY0)
	kyEnd := min(kH, inH-inY0)
	inPlaneStride := inH * inW
	kHW := kH * kW
	outBlockStride := outH * outW * cBlk
	for ocb := range ocBlocks {
		wOCBase := ocb * inC * kHW * cBlk
		outRowBase := ocb*outBlockStride + outY*outW*cBlk
		for outX := range outW {
			var accBuf [nchwcMaxBlock]float32
			acc := accBuf[:cBlk]
			if len(bias) > 0 {
				copy(acc, bias[ocb*cBlk:ocb*cBlk+cBlk])
			}
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ic := range inC {
				icBase := ic * inPlaneStride
				wICBase := wOCBase + ic*kHW*cBlk
				for ky := kyStart; ky < kyEnd; ky++ {
					rowBase := icBase + (inY0+ky)*inW
					wKyBase := wICBase + ky*kW*cBlk
					for kx := kxStart; kx < kxEnd; kx++ {
						v := inBatch[rowBase+inX0+kx]
						wVec := packedW[wKyBase+kx*cBlk : wKyBase+kx*cBlk+cBlk]
						for oc := range cBlk {
							acc[oc] += v * wVec[oc]
						}
					}
				}
			}
			dst := outBatch[outRowBase+outX*cBlk : outRowBase+outX*cBlk+cBlk]
			if len(resBatch) > 0 {
				res := resBatch[outRowBase+outX*cBlk : outRowBase+outX*cBlk+cBlk]
				for oc := range cBlk {
					acc[oc] += res[oc]
				}
			}
			if flags&NCHWcTileFlagRelu != 0 {
				for oc := range cBlk {
					if acc[oc] < 0 {
						acc[oc] = 0
					}
				}
			} else if flags&NCHWcTileFlagClamp != 0 {
				for oc := range cBlk {
					if acc[oc] < clampMin {
						acc[oc] = clampMin
					} else if acc[oc] > clampMax {
						acc[oc] = clampMax
					}
				}
			}
			copy(dst, acc)
		}
	}
}

func convNCHWcDepthwisePlaneScalar(
	inPlane, wBlock, outPlane []float32,
	cBlk, inH, inW, outH, outW, yStart, yEnd, kH, kW, strideH, strideW, padTop, padLeft int,
	biasBlock []float32, resPlane []float32,
	flags int64, clampMin, clampMax float32,
) {
	for outY := yStart; outY < yEnd; outY++ {
		inY0 := outY*strideH - padTop
		kyStart := max(0, -inY0)
		kyEnd := min(kH, inH-inY0)
		for outX := range outW {
			var accBuf [nchwcMaxBlock]float32
			acc := accBuf[:cBlk]
			if len(biasBlock) > 0 {
				copy(acc, biasBlock[:cBlk])
			}
			inX0 := outX*strideW - padLeft
			kxStart := max(0, -inX0)
			kxEnd := min(kW, inW-inX0)
			for ky := kyStart; ky < kyEnd; ky++ {
				inRowOff := (inY0 + ky) * inW * cBlk
				wKyOff := ky * kW * cBlk
				for kx := kxStart; kx < kxEnd; kx++ {
					inVec := inPlane[inRowOff+(inX0+kx)*cBlk : inRowOff+(inX0+kx)*cBlk+cBlk]
					wVec := wBlock[wKyOff+kx*cBlk : wKyOff+kx*cBlk+cBlk]
					for c := range cBlk {
						acc[c] += inVec[c] * wVec[c]
					}
				}
			}
			outOff := (outY*outW + outX) * cBlk
			if len(resPlane) > 0 {
				res := resPlane[outOff : outOff+cBlk]
				for c := range cBlk {
					acc[c] += res[c]
				}
			}
			if flags&NCHWcTileFlagRelu != 0 {
				for c := range cBlk {
					if acc[c] < 0 {
						acc[c] = 0
					}
				}
			} else if flags&NCHWcTileFlagClamp != 0 {
				for c := range cBlk {
					if acc[c] < clampMin {
						acc[c] = clampMin
					} else if acc[c] > clampMax {
						acc[c] = clampMax
					}
				}
			}
			copy(outPlane[outOff:outOff+cBlk], acc)
		}
	}
}
