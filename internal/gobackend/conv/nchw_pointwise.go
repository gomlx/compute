// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

// Conv1x1DirectPostOp holds optional in-register store epilogue parameters for the final
// K-panel of a direct 1x1 pointwise convolution:
//
//	out[r, c] = act(acc[r, c] + bias[r] + residual[r, c])
//
// Field offsets are fixed and read directly by AMD64/ARM64 assembly kernels:
//
//	BiasPtr:      offset 0  (8 bytes)
//	ResidualPtr:  offset 8  (8 bytes)
//	BiasIsScalar: offset 16 (8 bytes)
//	ActKind:      offset 24 (8 bytes): 0=none, 1=ReLU, 2=Clamp
//	ClampMin:     offset 32 (4 bytes)
//	ClampMax:     offset 36 (4 bytes)
type Conv1x1DirectPostOp struct {
	BiasPtr      unsafe.Pointer
	ResidualPtr  unsafe.Pointer
	BiasIsScalar int
	ActKind      int
	ClampMin     float32
	ClampMax     float32
}

const (
	Conv1x1DirectActNone  = 0
	Conv1x1DirectActRelu  = 1
	Conv1x1DirectActClamp = 2
)

// Conv1x1DirectKernel implements a zero-PackRHS direct 1x1 pointwise convolution
// microkernel:
//
//	out[r*outStride + c] (+)= sum_{k=0}^{kLen-1} packedW[k*MR + r] * rhs[k*rhsStride + c]
//
// for r in [0, mRows) and c in [0, nCols). packedW holds a single MR-row strip in [k][r]
// layout (zero-padded for r >= mRows), while rhs and out remain in unpacked NCHW layout with
// spatial row strides rhsStride and outStride.
//
// If SupportsInlinePostOp is true and hasPostOp is true, the kernel applies Bias, Residual, and
// ReLU/Clamp directly in SIMD registers before writing out once.
type Conv1x1DirectKernel struct {
	MR                   int // packed W strip height: 8 (AVX-512 / NEON), 4 (AVX2)
	NR                   int // vector column block width: 32 (AVX-512), 16 (AVX2), 8 (NEON)
	KC                   int // K-panel size: 64 (fits RHS [KC, colTile] in L1D + L1 dTLB)
	SupportsInlinePostOp bool

	Panel func(packedW, rhs, out unsafe.Pointer, mRows, nCols, kLen, rhsStride, outStride int, accumulate bool, hasPostOp bool, postOp Conv1x1DirectPostOp)
}

var (
	conv1x1DirectMu       sync.RWMutex
	conv1x1DirectPriority gobackend.RegisterPriority
	conv1x1DirectKernel   *Conv1x1DirectKernel
)

// SetConv1x1DirectKernel registers an architecture-specific direct 1x1 pointwise
// convolution microkernel if its priority is >= the currently registered kernel.
func SetConv1x1DirectKernel(priority gobackend.RegisterPriority, k Conv1x1DirectKernel) {
	conv1x1DirectMu.Lock()
	defer conv1x1DirectMu.Unlock()
	if conv1x1DirectKernel != nil && priority < conv1x1DirectPriority {
		return
	}
	kCopy := k
	conv1x1DirectPriority = priority
	conv1x1DirectKernel = &kCopy
}

func getConv1x1DirectKernel() *Conv1x1DirectKernel {
	return conv1x1DirectKernel
}

// canUseDirectConv1x1 reports whether the direct unpacked-RHS 1x1 pointwise fast path
// is available and free of L1D power-of-2 set-associativity aliasing for spatial size outHW.
func canUseDirectConv1x1(outHW int) bool {
	if conv1x1DirectKernel == nil || outHW <= 1 {
		return false
	}
	// Strides divisible by 512 float32s (2048 bytes) map consecutive input channels onto only
	// 1-2 L1D cache sets, causing conflict misses across a KC=64 panel; fall back to packed GEMM.
	if outHW%512 == 0 {
		return false
	}
	return true
}

// canInlineConv1x1PostOp reports whether postOp can be fused directly in SIMD registers by dk.
func canInlineConv1x1PostOp(dk *Conv1x1DirectKernel, postOp *convPostOpRuntime) bool {
	if !dk.SupportsInlinePostOp || postOp == nil || !postOp.hasAny {
		return false
	}
	return postOp.hasClamp ||
		postOp.actType == compute.ActivationNone ||
		postOp.actType == compute.ActivationRelu
}

// buildInlineConv1x1PostOp populates a Conv1x1DirectPostOp for strip [m0, m0+mRows) at
// output offset outBase + m0*outHW + col0.
func buildInlineConv1x1PostOp(
	postOp *convPostOpRuntime,
	biasBasePtr, resBasePtr unsafe.Pointer,
	biasLen int,
	groupChannelBase, m0, outBase, col0, outHW int,
) Conv1x1DirectPostOp {
	var dp Conv1x1DirectPostOp
	if biasBasePtr != nil {
		if biasLen == 1 {
			dp.BiasPtr = biasBasePtr
			dp.BiasIsScalar = 1
		} else {
			dp.BiasPtr = unsafe.Add(biasBasePtr, uintptr(groupChannelBase+m0)*4)
		}
	}
	if resBasePtr != nil {
		dp.ResidualPtr = unsafe.Add(resBasePtr, uintptr(outBase+m0*outHW+col0)*4)
	}
	if postOp.hasClamp {
		dp.ActKind = Conv1x1DirectActClamp
		dp.ClampMin = postOp.clampMin
		dp.ClampMax = postOp.clampMax
	} else if postOp.actType == compute.ActivationRelu {
		dp.ActKind = Conv1x1DirectActRelu
	}
	return dp
}

// packPointwiseStripFloat32 packs a single mr-row strip [m0, min(M, m0+mr)) x [kStart, kStart+kLen)
// of row-major weight matrix src (row stride srcStride) into outStrip in [k][r] layout.
func packPointwiseStripFloat32(outStrip, src []float32, M, srcStride, m0, kStart, kLen, mr int) {
	mRows := min(mr, M-m0)
	if mr == 8 {
		if mRows == 8 {
			r0 := src[(m0+0)*srcStride+kStart : (m0+0)*srcStride+kStart+kLen]
			r1 := src[(m0+1)*srcStride+kStart : (m0+1)*srcStride+kStart+kLen]
			r2 := src[(m0+2)*srcStride+kStart : (m0+2)*srcStride+kStart+kLen]
			r3 := src[(m0+3)*srcStride+kStart : (m0+3)*srcStride+kStart+kLen]
			r4 := src[(m0+4)*srcStride+kStart : (m0+4)*srcStride+kStart+kLen]
			r5 := src[(m0+5)*srcStride+kStart : (m0+5)*srcStride+kStart+kLen]
			r6 := src[(m0+6)*srcStride+kStart : (m0+6)*srcStride+kStart+kLen]
			r7 := src[(m0+7)*srcStride+kStart : (m0+7)*srcStride+kStart+kLen]
			for k := range kLen {
				off := k * 8
				outStrip[off+0] = r0[k]
				outStrip[off+1] = r1[k]
				outStrip[off+2] = r2[k]
				outStrip[off+3] = r3[k]
				outStrip[off+4] = r4[k]
				outStrip[off+5] = r5[k]
				outStrip[off+6] = r6[k]
				outStrip[off+7] = r7[k]
			}
			return
		}
		clear(outStrip)
		for r := range mRows {
			row := src[(m0+r)*srcStride+kStart : (m0+r)*srcStride+kStart+kLen]
			for k := range kLen {
				outStrip[k*8+r] = row[k]
			}
		}
		return
	}

	if mr == 4 {
		if mRows == 4 {
			r0 := src[(m0+0)*srcStride+kStart : (m0+0)*srcStride+kStart+kLen]
			r1 := src[(m0+1)*srcStride+kStart : (m0+1)*srcStride+kStart+kLen]
			r2 := src[(m0+2)*srcStride+kStart : (m0+2)*srcStride+kStart+kLen]
			r3 := src[(m0+3)*srcStride+kStart : (m0+3)*srcStride+kStart+kLen]
			for k := range kLen {
				off := k * 4
				outStrip[off+0] = r0[k]
				outStrip[off+1] = r1[k]
				outStrip[off+2] = r2[k]
				outStrip[off+3] = r3[k]
			}
			return
		}
		clear(outStrip)
		for r := range mRows {
			row := src[(m0+r)*srcStride+kStart : (m0+r)*srcStride+kStart+kLen]
			for k := range kLen {
				outStrip[k*4+r] = row[k]
			}
		}
		return
	}

	if mRows < mr {
		clear(outStrip)
	}
	for r := range mRows {
		row := src[(m0+r)*srcStride+kStart : (m0+r)*srcStride+kStart+kLen]
		for k := range kLen {
			outStrip[k*mr+r] = row[k]
		}
	}
}

type packPanelTask struct {
	srcOff   int // offset into kerFlat for this group (0 for concat)
	kStart   int // column offset in src
	kLen     int
	panelOff int // destination offset in packedWFlat
}

// packPointwisePanelTasks packs all listed K-panels across all ceil(M/mr) row strips in a
// single balanced parallel wave across (panel, mStrip), saturating all cores even when
// numKPanels < effPar.
func packPointwisePanelTasks(
	backend *gobackend.Backend,
	packedW, kerFlat []float32,
	panels []packPanelTask,
	M, srcStride, mr, totalWeightElems, effPar int,
) {
	numStrips := (M + mr - 1) / mr
	totalTasks := len(panels) * numStrips
	runTasks := func(tStart, tEnd int) {
		for t := tStart; t < tEnd; t++ {
			pIdx := t / numStrips
			sIdx := t % numStrips
			p := panels[pIdx]
			stripElems := p.kLen * mr
			dstOff := p.panelOff + sIdx*stripElems
			packPointwiseStripFloat32(
				packedW[dstOff:dstOff+stripElems],
				kerFlat[p.srcOff:],
				M, srcStride, sIdx*mr, p.kStart, p.kLen, mr,
			)
		}
	}
	if effPar > 1 && totalTasks > 1 && totalWeightElems >= 32768 {
		elemsPerTask := max(1, totalWeightElems/totalTasks)
		tasksPerWorker := max(1, (8192+elemsPerTask-1)/elemsPerTask)
		if totalTasks > tasksPerWorker {
			backend.Scheduler.ParallelizeChunks(totalTasks, tasksPerWorker, runTasks)
			return
		}
	}
	runTasks(0, totalTasks)
}

func applyPointwisePostOpBlock(
	outFlat []float32,
	outBase, groupChannelBase, m0, mRows, col0, curCols, outHW int,
	postOp *convPostOpRuntime,
) {
	if !postOp.hasAny {
		return
	}
	for r := range mRows {
		oc := m0 + r
		dstOff := outBase + oc*outHW + col0
		row := outFlat[dstOff : dstOff+curCols]
		hasBias, bVal := postOp.channelBiasAt(groupChannelBase + oc)
		var resRow []float32
		if len(postOp.residual) > 0 {
			resRow = postOp.residual[dstOff : dstOff+curCols]
		}
		matmul.ApplyRowPostOpFloat32(row, row, resRow, hasBias, bVal,
			postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
	}
}

// choosePointwiseColTile picks an L1D-friendly spatial column tile width (multiple of 32)
// targeting ~16 KiB for the active [min(K, KC), colTile] RHS strip. Smaller K (e.g. K=16, 32)
// gets wider tiles (256, 128) to amortize Go->asm call overhead while staying in L1D.
func choosePointwiseColTile(outHW, kEff int) int {
	// 4096 float32s = 16 KiB RHS strip in L1D (at least 64 cols, capped at 256 cols).
	colTile := 4096 / max(1, kEff)
	colTile = max(64, min(256, (colTile/32)*32))
	if outHW <= colTile+colTile/2 {
		return outHW
	}
	return colTile
}

// execConvNCHWPointwise1x1Direct executes an unpadded unit-stride 1x1 NCHW/NCW Float32
// convolution using the registered direct unpacked-RHS microkernel, eliminating PackRHS and
// ApplyPackedOutput while fusing Bias/Residual/ReLU/Clamp directly in SIMD registers.
func execConvNCHWPointwise1x1Direct(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, outCPerGroup, inCPerGroup, outHW, groups int,
	inBatchStride, outBatchStride, inGroupStride, outGroupStride, kerGroupStride int,
	postOp *convPostOpRuntime,
) error {
	dk := getConv1x1DirectKernel()
	mr := dk.MR
	kc := dk.KC
	M := outCPerGroup
	K := inCPerGroup
	numStrips := (M + mr - 1) / mr
	paddedM := numStrips * mr

	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	// Pack all groups' weights ONCE in a single balanced parallel wave.
	groupPackedStride := paddedM * K
	packedWBuf, packedWFlat, err := GetScratchFloat32(backend, groups*groupPackedStride)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(packedWBuf)

	numKPanels := (K + kc - 1) / kc
	var panelsBuf [64]packPanelTask
	var panels []packPanelTask
	if groups*numKPanels <= len(panelsBuf) {
		panels = panelsBuf[:0]
	} else {
		panels = make([]packPanelTask, 0, groups*numKPanels)
	}
	for g := range groups {
		wGroupOff := g * groupPackedStride
		kerOff := g * kerGroupStride
		for k0 := 0; k0 < K; k0 += kc {
			panels = append(panels, packPanelTask{
				srcOff:   kerOff,
				kStart:   k0,
				kLen:     min(kc, K-k0),
				panelOff: wGroupOff + k0*paddedM,
			})
		}
	}
	packPointwisePanelTasks(backend, packedWFlat, kerFlat, panels, M, K, mr, groups*M*K, effPar)

	inlinePost := canInlineConv1x1PostOp(dk, postOp)
	var biasBasePtr, resBasePtr unsafe.Pointer
	biasLen := 0
	if inlinePost {
		if len(postOp.bias) > 0 {
			biasBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.bias))
			biasLen = len(postOp.bias)
		}
		if len(postOp.residual) > 0 {
			resBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.residual))
		}
	}

	colTile := choosePointwiseColTile(outHW, min(K, kc))
	numColTiles := (outHW + colTile - 1) / colTile
	const mcBase = 256
	mc := ((mcBase + mr - 1) / mr) * mr

	inBasePtr := unsafe.Pointer(unsafe.SliceData(inFlat))
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	packedWBasePtr := unsafe.Pointer(unsafe.SliceData(packedWFlat))
	var zeroPostOp Conv1x1DirectPostOp

	runColRange := func(b, g, col0, curCols, mStart, mEnd int) {
		inOff := b*inBatchStride + g*inGroupStride
		outOff := b*outBatchStride + g*outGroupStride
		wGroupOff := g * groupPackedStride
		gChanBase := g * M

		if K <= kc {
			rhsPtr := unsafe.Add(inBasePtr, uintptr(inOff+col0)*4)
			for m0 := mStart; m0 < mEnd; m0 += mr {
				mRows := min(mr, mEnd-m0)
				wPtr := unsafe.Add(packedWBasePtr, uintptr(wGroupOff+(m0/mr)*K*mr)*4)
				outPtr := unsafe.Add(outBasePtr, uintptr(outOff+m0*outHW+col0)*4)
				if inlinePost {
					dp := buildInlineConv1x1PostOp(postOp, biasBasePtr, resBasePtr, biasLen, gChanBase, m0, outOff, col0, outHW)
					dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, K, outHW, outHW, false, true, dp)
				} else {
					dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, K, outHW, outHW, false, false, zeroPostOp)
					if postOp.hasAny {
						applyPointwisePostOpBlock(outFlat, outOff, gChanBase, m0, mRows, col0, curCols, outHW, postOp)
					}
				}
			}
			return
		}

		for mc0 := mStart; mc0 < mEnd; mc0 += mc {
			mcEnd := min(mEnd, mc0+mc)
			for k0 := 0; k0 < K; k0 += kc {
				kLen := min(kc, K-k0)
				accum := k0 > 0
				isLastK := k0+kLen >= K
				panelOff := wGroupOff + k0*paddedM
				rhsPtr := unsafe.Add(inBasePtr, uintptr(inOff+k0*outHW+col0)*4)
				for m0 := mc0; m0 < mcEnd; m0 += mr {
					mRows := min(mr, mcEnd-m0)
					wPtr := unsafe.Add(packedWBasePtr, uintptr(panelOff+(m0/mr)*kLen*mr)*4)
					outPtr := unsafe.Add(outBasePtr, uintptr(outOff+m0*outHW+col0)*4)
					if isLastK && inlinePost {
						dp := buildInlineConv1x1PostOp(postOp, biasBasePtr, resBasePtr, biasLen, gChanBase, m0, outOff, col0, outHW)
						dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, outHW, outHW, accum, true, dp)
					} else {
						dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, outHW, outHW, accum, false, zeroPostOp)
					}
				}
			}
			if postOp.hasAny && !inlinePost {
				applyPointwisePostOpBlock(outFlat, outOff, gChanBase, mc0, mcEnd-mc0, col0, curCols, outHW, postOp)
			}
		}
	}

	totalBG := B * groups
	totalFlops := totalBG * M * outHW * K
	if effPar <= 1 || totalFlops < matmul.MinMatMulFlopsPerWorker*2 {
		for bg := range totalBG {
			b := bg / groups
			g := bg % groups
			for ct := range numColTiles {
				col0 := ct * colTile
				curCols := min(colTile, outHW-col0)
				runColRange(b, g, col0, curCols, 0, M)
			}
		}
		return nil
	}

	balancedBG := totalBG >= effPar && (totalBG%effPar == 0 || totalBG >= 2*effPar)
	if balancedBG {
		perBGFlops := max(1, M*outHW*K)
		bgPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perBGFlops-1)/perBGFlops)
		if totalBG > bgPerWorker {
			backend.Scheduler.ParallelizeChunks(totalBG, bgPerWorker, func(bgStart, bgEnd int) {
				for bg := bgStart; bg < bgEnd; bg++ {
					b := bg / groups
					g := bg % groups
					for ct := range numColTiles {
						col0 := ct * colTile
						curCols := min(colTile, outHW-col0)
						runColRange(b, g, col0, curCols, 0, M)
					}
				}
			})
			return nil
		}
	}

	totalColTasks := totalBG * numColTiles
	if totalColTasks >= effPar || (totalColTasks > 1 && numStrips <= totalColTasks) {
		perTaskFlops := max(1, M*colTile*K)
		tasksPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perTaskFlops-1)/perTaskFlops)
		if totalColTasks > tasksPerWorker {
			backend.Scheduler.ParallelizeChunks(totalColTasks, tasksPerWorker, func(tStart, tEnd int) {
				for task := tStart; task < tEnd; task++ {
					bg := task / numColTiles
					ct := task % numColTiles
					b := bg / groups
					g := bg % groups
					col0 := ct * colTile
					curCols := min(colTile, outHW-col0)
					runColRange(b, g, col0, curCols, 0, M)
				}
			})
			return nil
		}
	}

	totalMTasks := totalColTasks * numStrips
	if totalMTasks > 1 {
		perStripFlops := max(1, mr*colTile*K)
		stripsPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perStripFlops-1)/perStripFlops)
		if totalMTasks > stripsPerWorker {
			backend.Scheduler.ParallelizeChunks(totalMTasks, stripsPerWorker, func(tStart, tEnd int) {
				for task := tStart; task < tEnd; task++ {
					bgCol := task / numStrips
					sIdx := task % numStrips
					bg := bgCol / numColTiles
					ct := bgCol % numColTiles
					b := bg / groups
					g := bg % groups
					col0 := ct * colTile
					curCols := min(colTile, outHW-col0)
					m0 := sIdx * mr
					runColRange(b, g, col0, curCols, m0, min(M, m0+mr))
				}
			})
			return nil
		}
	}

	for bg := range totalBG {
		b := bg / groups
		g := bg % groups
		for ct := range numColTiles {
			col0 := ct * colTile
			curCols := min(colTile, outHW-col0)
			runColRange(b, g, col0, curCols, 0, M)
		}
	}
	return nil
}

// execConvNCHWConcat1x1Direct executes a fused Concatenate(axis=1, x_0..x_{k-1}) -> 1x1 NCHW/NCW
// Float32 ConvGeneral directly from the branch buffers with zero concatenation buffer, zero
// spatial tile copy, and zero PackRHS: W is packed once across all branches in a single parallel
// wave, and each worker accumulates all branches before applying fused post-ops in registers.
func execConvNCHWConcat1x1Direct(
	backend *gobackend.Backend,
	kerFlat, outFlat []float32,
	branchFlats [][]float32,
	branchC, branchCOff, branchBatchStrides []int,
	B, inC, outC, outHW, outBatchStride, effPar int,
	postOp *convPostOpRuntime,
) error {
	dk := getConv1x1DirectKernel()
	mr := dk.MR
	kc := dk.KC
	M := outC
	k := len(branchFlats)
	numStrips := (M + mr - 1) / mr
	paddedM := numStrips * mr

	// Pack W [M, inC] ONCE across all k branches in a single balanced parallel wave.
	packedWBuf, packedWFlat, err := GetScratchFloat32(backend, paddedM*inC)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(packedWBuf)

	var branchWOffBuf [16]int
	var branchWOff []int
	if k <= len(branchWOffBuf) {
		branchWOff = branchWOffBuf[:k]
	} else {
		branchWOff = make([]int, k)
	}
	var panelsBuf [64]packPanelTask
	panels := panelsBuf[:0]
	for j := range k {
		branchWOff[j] = branchCOff[j] * paddedM
		cj := branchC[j]
		for k0 := 0; k0 < cj; k0 += kc {
			panels = append(panels, packPanelTask{
				srcOff:   0,
				kStart:   branchCOff[j] + k0,
				kLen:     min(kc, cj-k0),
				panelOff: branchWOff[j] + k0*paddedM,
			})
		}
	}
	packPointwisePanelTasks(backend, packedWFlat, kerFlat, panels, M, inC, mr, M*inC, effPar)

	inlinePost := canInlineConv1x1PostOp(dk, postOp)
	var biasBasePtr, resBasePtr unsafe.Pointer
	biasLen := 0
	if inlinePost {
		if len(postOp.bias) > 0 {
			biasBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.bias))
			biasLen = len(postOp.bias)
		}
		if len(postOp.residual) > 0 {
			resBasePtr = unsafe.Pointer(unsafe.SliceData(postOp.residual))
		}
	}

	var branchPtrsBuf [16]unsafe.Pointer
	var branchPtrs []unsafe.Pointer
	if k <= len(branchPtrsBuf) {
		branchPtrs = branchPtrsBuf[:k]
	} else {
		branchPtrs = make([]unsafe.Pointer, k)
	}
	for j := range k {
		branchPtrs[j] = unsafe.Pointer(unsafe.SliceData(branchFlats[j]))
	}
	outBasePtr := unsafe.Pointer(unsafe.SliceData(outFlat))
	packedWBasePtr := unsafe.Pointer(unsafe.SliceData(packedWFlat))

	colTile := choosePointwiseColTile(outHW, kc)
	numColTiles := (outHW + colTile - 1) / colTile
	const mcBase = 256
	mc := ((mcBase + mr - 1) / mr) * mr
	var zeroPostOp Conv1x1DirectPostOp

	runColRange := func(b, col0, curCols, mStart, mEnd int) {
		outOff := b * outBatchStride
		for mc0 := mStart; mc0 < mEnd; mc0 += mc {
			mcEnd := min(mEnd, mc0+mc)
			accum := false
			for j := range k {
				cj := branchC[j]
				isLastBranch := j == k-1
				brBaseOff := b * branchBatchStrides[j]
				brPtr := branchPtrs[j]
				wBrOff := branchWOff[j]
				for k0 := 0; k0 < cj; k0 += kc {
					kLen := min(kc, cj-k0)
					isLastPanel := isLastBranch && k0+kLen >= cj
					panelOff := wBrOff + k0*paddedM
					rhsPtr := unsafe.Add(brPtr, uintptr(brBaseOff+k0*outHW+col0)*4)
					for m0 := mc0; m0 < mcEnd; m0 += mr {
						mRows := min(mr, mcEnd-m0)
						wPtr := unsafe.Add(packedWBasePtr, uintptr(panelOff+(m0/mr)*kLen*mr)*4)
						outPtr := unsafe.Add(outBasePtr, uintptr(outOff+m0*outHW+col0)*4)
						if isLastPanel && inlinePost {
							dp := buildInlineConv1x1PostOp(postOp, biasBasePtr, resBasePtr, biasLen, 0, m0, outOff, col0, outHW)
							dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, outHW, outHW, accum, true, dp)
						} else {
							dk.Panel(wPtr, rhsPtr, outPtr, mRows, curCols, kLen, outHW, outHW, accum, false, zeroPostOp)
						}
					}
					accum = true
				}
			}
			if postOp.hasAny && !inlinePost {
				applyPointwisePostOpBlock(outFlat, outOff, 0, mc0, mcEnd-mc0, col0, curCols, outHW, postOp)
			}
		}
	}

	totalFlops := B * M * outHW * inC
	if effPar <= 1 || totalFlops < matmul.MinMatMulFlopsPerWorker*2 {
		for b := range B {
			for ct := range numColTiles {
				col0 := ct * colTile
				curCols := min(colTile, outHW-col0)
				runColRange(b, col0, curCols, 0, M)
			}
		}
		return nil
	}

	balancedB := B >= effPar && (B%effPar == 0 || B >= 2*effPar)
	if balancedB {
		perBFlops := max(1, M*outHW*inC)
		bPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perBFlops-1)/perBFlops)
		if B > bPerWorker {
			backend.Scheduler.ParallelizeChunks(B, bPerWorker, func(bStart, bEnd int) {
				for b := bStart; b < bEnd; b++ {
					for ct := range numColTiles {
						col0 := ct * colTile
						curCols := min(colTile, outHW-col0)
						runColRange(b, col0, curCols, 0, M)
					}
				}
			})
			return nil
		}
	}

	totalColTasks := B * numColTiles
	if totalColTasks >= effPar || (totalColTasks > 1 && numStrips <= totalColTasks) {
		perTaskFlops := max(1, M*colTile*inC)
		tasksPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perTaskFlops-1)/perTaskFlops)
		if totalColTasks > tasksPerWorker {
			backend.Scheduler.ParallelizeChunks(totalColTasks, tasksPerWorker, func(tStart, tEnd int) {
				for task := tStart; task < tEnd; task++ {
					b := task / numColTiles
					ct := task % numColTiles
					col0 := ct * colTile
					curCols := min(colTile, outHW-col0)
					runColRange(b, col0, curCols, 0, M)
				}
			})
			return nil
		}
	}

	totalMTasks := totalColTasks * numStrips
	if totalMTasks > 1 {
		perStripFlops := max(1, mr*colTile*inC)
		stripsPerWorker := max(1, (matmul.MinMatMulFlopsPerWorker+perStripFlops-1)/perStripFlops)
		if totalMTasks > stripsPerWorker {
			backend.Scheduler.ParallelizeChunks(totalMTasks, stripsPerWorker, func(tStart, tEnd int) {
				for task := tStart; task < tEnd; task++ {
					bCol := task / numStrips
					sIdx := task % numStrips
					b := bCol / numColTiles
					ct := bCol % numColTiles
					col0 := ct * colTile
					curCols := min(colTile, outHW-col0)
					m0 := sIdx * mr
					runColRange(b, col0, curCols, m0, min(M, m0+mr))
				}
			})
			return nil
		}
	}

	for b := range B {
		for ct := range numColTiles {
			col0 := ct * colTile
			curCols := min(colTile, outHW-col0)
			runColRange(b, col0, curCols, 0, M)
		}
	}
	return nil
}
