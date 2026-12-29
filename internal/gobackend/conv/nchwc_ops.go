// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"math"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

// nchwcReduceSumData holds metadata for spatial ReduceSum(axes=[2,3]) directly from NCHWc to [B, C].
type nchwcReduceSumData struct {
	ks        *NCHWcKernelSet
	cBlk      int
	logicalIn shapes.Shape // [B, C, H, W]
	outShape  shapes.Shape // [B, C]
}

func execReduceSumSpatialNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcReduceSumData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	C := d.logicalIn.Dimensions[1]
	hw := d.logicalIn.Dimensions[2] * d.logicalIn.Dimensions[3]
	cBlocks := nchwcBlocks(C, cBlk)

	outDType := d.outShape.DType
	outBuf, err := backend.GetBuffer(shapes.Make(outDType, B, C))
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	inFlat := inputs[0].Flat.([]float32)
	var outFlat []float32
	var outF32Scratch *gobackend.Buffer
	if outDType == dtypes.Float32 {
		outFlat = outBuf.Flat.([]float32)
	} else {
		outF32Scratch, outFlat, err = GetScratchFloat32(backend, B*C)
		if err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
		defer backend.PutBuffer(outF32Scratch)
	}

	blockStride := hw * cBlk
	batchStride := cBlocks * blockStride
	totalTasks := B * cBlocks

	blockFn := d.ks.ReduceSumBlock
	runBlock := func(task int) {
		b := task / cBlocks
		cb := task % cBlocks
		cStart := cb * cBlk
		validC := min(cBlk, C-cStart)
		plane := inFlat[b*batchStride+cb*blockStride : b*batchStride+(cb+1)*blockStride]
		outDst := outFlat[b*C+cStart : b*C+cStart+validC]
		if blockFn != nil {
			blockFn(plane, outDst, validC, hw)
			return
		}
		var acc [nchwcMaxBlock]float32
		for p := range hw {
			vec := plane[p*cBlk : p*cBlk+cBlk]
			for c := range cBlk {
				acc[c] += vec[c]
			}
		}
		copy(outDst, acc[:validC])
	}

	if backend.Scheduler != nil && totalTasks > 1 && B*cBlocks*hw*cBlk >= 32768 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			for t := start; t < end; t++ {
				runBlock(t)
			}
		})
	} else {
		for t := range totalTasks {
			runBlock(t)
		}
	}
	if outF32Scratch != nil {
		convertFloat32ToHalfBuffer(backend, outFlat, outBuf)
	}
	return outBuf, nil
}

type nchwcBinaryMode uint8

const (
	nchwcBinarySameShape nchwcBinaryMode = iota
	nchwcBinaryLHSBlockedRHSChan
	nchwcBinaryLHSChanRHSBlocked
)

type nchwcBinaryData struct {
	cBlk         int
	op           compute.OpType
	mode         nchwcBinaryMode
	scalarInput  bool
	logicalShape shapes.Shape
}

var (
	nchwcBinarySameShapeFn = nchwcBinarySameShapeScalar
	nchwcBinaryChanBlockFn = nchwcBinaryChanBlockScalar
)

func nchwcBinarySameShapeScalar(a, b, out []float32, op compute.OpType) {
	switch op {
	case compute.OpTypeAdd:
		for i := range out {
			out[i] = a[i] + b[i]
		}
	case compute.OpTypeSub:
		for i := range out {
			out[i] = a[i] - b[i]
		}
	case compute.OpTypeMul:
		for i := range out {
			out[i] = a[i] * b[i]
		}
	case compute.OpTypeDiv:
		for i := range out {
			out[i] = a[i] / b[i]
		}
	}
}

func nchwcBinaryChanBlockScalar(xBlk, oBlk, cVec []float32, hw, cBlk int, op compute.OpType, lhsBlocked bool) {
	switch op {
	case compute.OpTypeAdd:
		for p := range hw {
			xv := xBlk[p*cBlk : p*cBlk+cBlk]
			ov := oBlk[p*cBlk : p*cBlk+cBlk]
			for c := range cBlk {
				ov[c] = xv[c] + cVec[c]
			}
		}
	case compute.OpTypeMul:
		for p := range hw {
			xv := xBlk[p*cBlk : p*cBlk+cBlk]
			ov := oBlk[p*cBlk : p*cBlk+cBlk]
			for c := range cBlk {
				ov[c] = xv[c] * cVec[c]
			}
		}
	case compute.OpTypeSub:
		if lhsBlocked {
			for p := range hw {
				xv := xBlk[p*cBlk : p*cBlk+cBlk]
				ov := oBlk[p*cBlk : p*cBlk+cBlk]
				for c := range cBlk {
					ov[c] = xv[c] - cVec[c]
				}
			}
		} else {
			for p := range hw {
				xv := xBlk[p*cBlk : p*cBlk+cBlk]
				ov := oBlk[p*cBlk : p*cBlk+cBlk]
				for c := range cBlk {
					ov[c] = cVec[c] - xv[c]
				}
			}
		}
	case compute.OpTypeDiv:
		if lhsBlocked {
			for p := range hw {
				xv := xBlk[p*cBlk : p*cBlk+cBlk]
				ov := oBlk[p*cBlk : p*cBlk+cBlk]
				for c := range cBlk {
					ov[c] = xv[c] / cVec[c]
				}
			}
		} else {
			for p := range hw {
				xv := xBlk[p*cBlk : p*cBlk+cBlk]
				ov := oBlk[p*cBlk : p*cBlk+cBlk]
				for c := range cBlk {
					ov[c] = cVec[c] / xv[c]
				}
			}
		}
	}
}

func execBinaryNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcBinaryData)
	cBlk := d.cBlk
	batchSrcIdx := 0
	if d.mode == nchwcBinaryLHSChanRHSBlocked {
		batchSrcIdx = 1
	}
	B := inputs[batchSrcIdx].RawShape.Dimensions[0]
	C := d.logicalShape.Dimensions[1]
	H := d.logicalShape.Dimensions[2]
	W := d.logicalShape.Dimensions[3]
	hw := H * W
	cBlocks := nchwcBlocks(C, cBlk)
	physShape := shapes.Make(dtypes.Float32, B, cBlocks, H, W, cBlk)

	var outBuf *gobackend.Buffer
	switch d.mode {
	case nchwcBinarySameShape:
		if inputsOwned[0] {
			outBuf = inputs[0]
			inputs[0] = nil
		} else if inputsOwned[1] {
			outBuf = inputs[1]
			inputs[1] = nil
		}
	case nchwcBinaryLHSBlockedRHSChan:
		if inputsOwned[0] {
			outBuf = inputs[0]
			inputs[0] = nil
		}
	case nchwcBinaryLHSChanRHSBlocked:
		if inputsOwned[1] {
			outBuf = inputs[1]
			inputs[1] = nil
		}
	}
	allocatedOut := false
	if outBuf == nil {
		var err error
		outBuf, err = backend.GetBuffer(physShape)
		if err != nil {
			return nil, err
		}
		allocatedOut = true
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	outFlat := outBuf.Flat.([]float32)

	if d.mode == nchwcBinarySameShape {
		var aFlat, bFlat []float32
		if inputs[0] != nil {
			aFlat = inputs[0].Flat.([]float32)
		} else {
			aFlat = outFlat
		}
		if inputs[1] != nil {
			bFlat = inputs[1].Flat.([]float32)
		} else {
			bFlat = outFlat
		}
		n := len(outFlat)
		runChunk := func(start, end int) {
			nchwcBinarySameShapeFn(aFlat[start:end], bFlat[start:end], outFlat[start:end], d.op)
		}
		if backend.Scheduler != nil && n >= 32768 {
			backend.Scheduler.ParallelizeChunks(n, 4096, runChunk)
		} else {
			runChunk(0, n)
		}
		if C%cBlk != 0 && d.op == compute.OpTypeDiv {
			zeroTailLanesNCHWc(backend, outFlat, B, C, H, W, cBlk)
		}
		return outBuf, nil
	}

	// Channel-broadcast or scalar binary op.
	var xFlat, cFlat []float32
	lhsBlocked := d.mode == nchwcBinaryLHSBlockedRHSChan
	cBuf := inputs[1]
	if lhsBlocked {
		if inputs[0] != nil {
			xFlat = inputs[0].Flat.([]float32)
		} else {
			xFlat = outFlat
		}
	} else {
		cBuf = inputs[0]
		if inputs[1] != nil {
			xFlat = inputs[1].Flat.([]float32)
		} else {
			xFlat = outFlat
		}
	}
	cFlat, cScratch, err := bufferToFloat32Slice(backend, cBuf)
	if err != nil {
		if allocatedOut {
			backend.PutBuffer(outBuf)
		}
		return nil, err
	}
	if cScratch != nil {
		defer backend.PutBuffer(cScratch)
	}

	isBatchedChan := cBuf.RawShape.Rank() >= 4 && cBuf.RawShape.Dimensions[0] > 1
	cInIsBlocked := cBuf.RawShape.Rank() == 5

	var paddedCStack [1024]float32
	var paddedC []float32
	if !isBatchedChan {
		paddedLen := cBlocks * cBlk
		if paddedLen <= len(paddedCStack) {
			paddedC = paddedCStack[:paddedLen]
		} else {
			paddedC = make([]float32, paddedLen)
		}
		// A blocked [1,1,1,1] buffer has a full block of physical lanes.
		if d.scalarInput {
			cFlat = cFlat[:1]
		}
		buildPaddedBiasNCHWc(cFlat, C, paddedC)
		if d.op == compute.OpTypeDiv && lhsBlocked && C < paddedLen {
			for i := C; i < paddedLen; i++ {
				paddedC[i] = 1
			}
		}
	}
	blockStride := hw * cBlk
	batchStride := cBlocks * blockStride
	totalTasks := B * cBlocks

	runBlock := func(task int) {
		b := task / cBlocks
		cb := task % cBlocks
		off := b*batchStride + cb*blockStride
		xBlk := xFlat[off : off+blockStride]
		oBlk := outFlat[off : off+blockStride]
		var cVecBuf [nchwcMaxBlock]float32
		var cVec []float32
		if !isBatchedChan {
			cVec = paddedC[cb*cBlk : cb*cBlk+cBlk]
		} else if cInIsBlocked {
			base := (b*cBlocks + cb) * cBlk
			cVec = cFlat[base : base+cBlk]
		} else {
			cStart := cb * cBlk
			validC := min(cBlk, C-cStart)
			copy(cVecBuf[:validC], cFlat[b*C+cStart:b*C+cStart+validC])
			if d.op == compute.OpTypeDiv && lhsBlocked && validC < cBlk {
				for i := validC; i < cBlk; i++ {
					cVecBuf[i] = 1
				}
			}
			cVec = cVecBuf[:cBlk]
		}
		nchwcBinaryChanBlockFn(xBlk, oBlk, cVec, hw, cBlk, d.op, lhsBlocked)
	}
	if backend.Scheduler != nil && totalTasks > 1 && B*cBlocks*hw*cBlk >= 32768 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(start, end int) {
			for t := start; t < end; t++ {
				runBlock(t)
			}
		})
	} else {
		for t := range totalTasks {
			runBlock(t)
		}
	}
	if C%cBlk != 0 && d.op != compute.OpTypeMul && !(d.op == compute.OpTypeDiv && lhsBlocked && !cInIsBlocked) {
		zeroTailLanesNCHWc(backend, outFlat, B, C, H, W, cBlk)
	}
	return outBuf, nil
}

type nchwcUnaryData struct {
	cBlk         int
	isClamp      bool
	actCfg       compute.ActivationConfig
	logicalShape shapes.Shape
}

func execUnaryNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcUnaryData)
	cBlk := d.cBlk
	inIdx := 0
	if d.isClamp {
		inIdx = 1
	}
	B := inputs[inIdx].RawShape.Dimensions[0]
	C := d.logicalShape.Dimensions[1]
	H := d.logicalShape.Dimensions[2]
	W := d.logicalShape.Dimensions[3]
	cBlocks := nchwcBlocks(C, cBlk)
	physShape := shapes.Make(dtypes.Float32, B, cBlocks, H, W, cBlk)

	var outBuf *gobackend.Buffer
	var inFlat []float32
	if inputsOwned[inIdx] {
		outBuf = inputs[inIdx]
		inputs[inIdx] = nil
		inFlat = outBuf.Flat.([]float32)
	} else {
		var err error
		outBuf, err = backend.GetBuffer(physShape)
		if err != nil {
			return nil, err
		}
		inFlat = inputs[inIdx].Flat.([]float32)
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	outFlat := outBuf.Flat.([]float32)

	if d.isClamp {
		cMin := scalarBufferToFloat32(inputs[0])
		cMax := scalarBufferToFloat32(inputs[2])
		n := len(outFlat)
		runChunk := func(start, end int) {
			src, dst := inFlat[start:end], outFlat[start:end]
			for i, v := range src {
				if v < cMin {
					v = cMin
				} else if v > cMax {
					v = cMax
				}
				dst[i] = v
			}
		}
		if backend.Scheduler != nil && n >= 65536 {
			backend.Scheduler.ParallelizeChunks(n, 4096, runChunk)
		} else {
			runChunk(0, n)
		}
		if C%cBlk != 0 && (cMin > 0 || cMax < 0) {
			zeroTailLanesNCHWc(backend, outFlat, B, C, H, W, cBlk)
		}
		return outBuf, nil
	}

	if &outFlat[0] != &inFlat[0] {
		copy(outFlat, inFlat)
	}
	applyGenericActivationNCHWc(backend, outFlat, d.actCfg)
	if C%cBlk != 0 && !activationPreservesZero(d.actCfg.Type) {
		zeroTailLanesNCHWc(backend, outFlat, B, C, H, W, cBlk)
	}
	return outBuf, nil
}

type nchwcConcatPiece struct {
	branchIdx int
	srcBlock  int
	srcLane   int
	dstLane   int
	count     int
}

type nchwcConcatBlockPlan struct {
	pieces    []nchwcConcatPiece
	validC    int
	wholeCopy bool
}

func buildConcatBlockPlans(branchCs []int, cBlk int) []nchwcConcatBlockPlan {
	totalC := 0
	for _, c := range branchCs {
		totalC += c
	}
	outCBlocks := nchwcBlocks(totalC, cBlk)
	plans := make([]nchwcConcatBlockPlan, outCBlocks)

	brIdx := 0
	brCh := 0
	for ob := range outCBlocks {
		remInBlock := min(cBlk, totalC-ob*cBlk)
		dstLane := 0
		var pieces []nchwcConcatPiece
		for dstLane < remInBlock {
			for brIdx < len(branchCs) && brCh >= branchCs[brIdx] {
				brIdx++
				brCh = 0
			}
			srcBlock := brCh / cBlk
			srcLane := brCh % cBlk
			availInSrcBlock := min(branchCs[brIdx]-brCh, cBlk-srcLane)
			take := min(remInBlock-dstLane, availInSrcBlock)
			pieces = append(pieces, nchwcConcatPiece{
				branchIdx: brIdx,
				srcBlock:  srcBlock,
				srcLane:   srcLane,
				dstLane:   dstLane,
				count:     take,
			})
			brCh += take
			dstLane += take
		}
		whole := len(pieces) == 1 && pieces[0].count == cBlk && pieces[0].srcLane == 0 && pieces[0].dstLane == 0
		plans[ob] = nchwcConcatBlockPlan{
			pieces:    pieces,
			validC:    remInBlock,
			wholeCopy: whole,
		}
	}
	return plans
}

type nchwcConcatData struct {
	cBlk         int
	logicalShape shapes.Shape
	branchCs     []int
	plans        []nchwcConcatBlockPlan
}

func execConcatNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcConcatData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	C := d.logicalShape.Dimensions[1]
	H := d.logicalShape.Dimensions[2]
	W := d.logicalShape.Dimensions[3]
	hw := H * W
	outCBlocks := nchwcBlocks(C, cBlk)

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, outCBlocks, H, W, cBlk))
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	outFlat := outBuf.Flat.([]float32)
	blockElems := hw * cBlk
	outBatchStride := outCBlocks * blockElems

	numBranches := len(d.branchCs)
	srcFlats := make([][]float32, numBranches)
	srcBatchStrides := make([]int, numBranches)
	for brIdx, brC := range d.branchCs {
		srcFlats[brIdx] = inputs[brIdx].Flat.([]float32)
		srcBatchStrides[brIdx] = nchwcBlocks(brC, cBlk) * blockElems
	}

	pStrips := 1
	if B*outCBlocks < 32 && hw >= 1024 {
		pStrips = 4
	}
	stripLen := (hw + pStrips - 1) / pStrips
	totalTasks := B * outCBlocks * pStrips

	runTask := func(taskIdx int) {
		bo := taskIdx / pStrips
		ps := taskIdx % pStrips
		pStart := ps * stripLen
		if pStart >= hw {
			return
		}
		pEnd := min(pStart+stripLen, hw)
		b := bo / outCBlocks
		ob := bo % outCBlocks
		plan := &d.plans[ob]
		dstBase := b*outBatchStride + ob*blockElems

		if plan.wholeCopy {
			pc := plan.pieces[0]
			srcBase := b*srcBatchStrides[pc.branchIdx] + pc.srcBlock*blockElems
			copy(outFlat[dstBase+pStart*cBlk:dstBase+pEnd*cBlk], srcFlats[pc.branchIdx][srcBase+pStart*cBlk:srcBase+pEnd*cBlk])
			return
		}

		nPix := pEnd - pStart
		if nPix == 0 {
			return
		}

		// Fast path for 2-piece half-block splice (e.g. Concat(24, 24) at cBlk=16 -> 8+8,
		// or Concat(12, 12) at cBlk=8 -> 4+4).
		if len(plan.pieces) == 2 && plan.validC == cBlk {
			p0, p1 := plan.pieces[0], plan.pieces[1]
			src0 := srcFlats[p0.branchIdx]
			src1 := srcFlats[p1.branchIdx]
			s0Base := b*srcBatchStrides[p0.branchIdx] + p0.srcBlock*blockElems + pStart*cBlk + p0.srcLane
			s1Base := b*srcBatchStrides[p1.branchIdx] + p1.srcBlock*blockElems + pStart*cBlk + p1.srcLane
			dBase := dstBase + pStart*cBlk
			if cBlk == 16 && p0.count == 8 && p1.count == 8 {
				s0Ptr := unsafe.Pointer(&src0[s0Base])
				s1Ptr := unsafe.Pointer(&src1[s1Base])
				dPtr := unsafe.Pointer(&outFlat[dBase])
				var off uintptr
				for range nPix {
					*(*[8]float32)(unsafe.Add(dPtr, off)) = *(*[8]float32)(unsafe.Add(s0Ptr, off))
					*(*[8]float32)(unsafe.Add(dPtr, off+32)) = *(*[8]float32)(unsafe.Add(s1Ptr, off))
					off += 64
				}
				return
			}
			if cBlk == 8 && p0.count == 4 && p1.count == 4 {
				s0Ptr := unsafe.Pointer(&src0[s0Base])
				s1Ptr := unsafe.Pointer(&src1[s1Base])
				dPtr := unsafe.Pointer(&outFlat[dBase])
				var off uintptr
				for range nPix {
					*(*[4]float32)(unsafe.Add(dPtr, off)) = *(*[4]float32)(unsafe.Add(s0Ptr, off))
					*(*[4]float32)(unsafe.Add(dPtr, off+16)) = *(*[4]float32)(unsafe.Add(s1Ptr, off))
					off += 32
				}
				return
			}
			c0, c1 := p0.count, p1.count
			for i := range nPix {
				px := i * cBlk
				copy(outFlat[dBase+px:dBase+px+c0], src0[s0Base+px:s0Base+px+c0])
				copy(outFlat[dBase+px+c0:dBase+px+c0+c1], src1[s1Base+px:s1Base+px+c1])
			}
			return
		}

		// General k-piece splice + inline tail-lane zeroing.
		for p := pStart; p < pEnd; p++ {
			dstPx := dstBase + p*cBlk
			for _, pc := range plan.pieces {
				srcPx := b*srcBatchStrides[pc.branchIdx] + pc.srcBlock*blockElems + p*cBlk + pc.srcLane
				copy(outFlat[dstPx+pc.dstLane:dstPx+pc.dstLane+pc.count], srcFlats[pc.branchIdx][srcPx:srcPx+pc.count])
			}
			if plan.validC < cBlk {
				clear(outFlat[dstPx+plan.validC : dstPx+cBlk])
			}
		}
	}

	if backend.Scheduler != nil && totalTasks > 1 {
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
	return outBuf, nil
}

type nchwcReduceWindowData struct {
	ks            *NCHWcKernelSet
	cBlk          int
	reductionType compute.ReduceOpType
	logicalIn     shapes.Shape
	logicalOut    shapes.Shape
	winH, winW    int
	strideH       int
	strideW       int
	padTop        int
	padLeft       int
}

func execReduceWindowNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcReduceWindowData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	C := d.logicalOut.Dimensions[1]
	outH, outW := d.logicalOut.Dimensions[2], d.logicalOut.Dimensions[3]
	inH, inW := d.logicalIn.Dimensions[2], d.logicalIn.Dimensions[3]
	cBlocks := nchwcBlocks(C, cBlk)

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, cBlocks, outH, outW, cBlk))
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	inFlat := inputs[0].Flat.([]float32)
	outFlat := outBuf.Flat.([]float32)
	inPlaneStride := inH * inW * cBlk
	outPlaneStride := outH * outW * cBlk
	totalPlanes := B * cBlocks

	var initVal float32
	switch d.reductionType {
	case compute.ReduceOpMax:
		initVal = -math.MaxFloat32
	case compute.ReduceOpMin:
		initVal = math.MaxFloat32
	default:
		initVal = 0
	}

	rwPlaneFn := d.ks.ReduceWinPlane
	sumBlockFn := d.ks.ReduceSumBlock
	isGlobalSum := outH == 1 && outW == 1 && d.winH == inH && d.winW == inW &&
		d.padTop == 0 && d.padLeft == 0 && d.reductionType == compute.ReduceOpSum && sumBlockFn != nil
	runPlane := func(planeIdx int) {
		inP := inFlat[planeIdx*inPlaneStride : (planeIdx+1)*inPlaneStride]
		outP := outFlat[planeIdx*outPlaneStride : (planeIdx+1)*outPlaneStride]
		if isGlobalSum {
			sumBlockFn(inP, outP, cBlk, inH*inW)
			return
		}
		if rwPlaneFn != nil {
			rwPlaneFn(inP, outP, inH, inW, outH, outW, d.winH, d.winW, d.strideH, d.strideW, d.padTop, d.padLeft, d.reductionType, initVal)
			return
		}
		for outY := range outH {
			inY0 := outY*d.strideH - d.padTop
			wyStart := max(0, -inY0)
			wyEnd := min(d.winH, inH-inY0)
			for outX := range outW {
				inX0 := outX*d.strideW - d.padLeft
				wxStart := max(0, -inX0)
				wxEnd := min(d.winW, inW-inX0)
				var acc [nchwcMaxBlock]float32
				for c := range cBlk {
					acc[c] = initVal
				}
				switch d.reductionType {
				case compute.ReduceOpMax:
					for wy := wyStart; wy < wyEnd; wy++ {
						rowOff := (inY0 + wy) * inW * cBlk
						for wx := wxStart; wx < wxEnd; wx++ {
							v := inP[rowOff+(inX0+wx)*cBlk : rowOff+(inX0+wx)*cBlk+cBlk]
							for c := range cBlk {
								if v[c] > acc[c] || v[c] != v[c] {
									acc[c] = v[c]
								}
							}
						}
					}
				case compute.ReduceOpMin:
					for wy := wyStart; wy < wyEnd; wy++ {
						rowOff := (inY0 + wy) * inW * cBlk
						for wx := wxStart; wx < wxEnd; wx++ {
							v := inP[rowOff+(inX0+wx)*cBlk : rowOff+(inX0+wx)*cBlk+cBlk]
							for c := range cBlk {
								if v[c] < acc[c] || v[c] != v[c] {
									acc[c] = v[c]
								}
							}
						}
					}
				default: // Sum
					for wy := wyStart; wy < wyEnd; wy++ {
						rowOff := (inY0 + wy) * inW * cBlk
						for wx := wxStart; wx < wxEnd; wx++ {
							v := inP[rowOff+(inX0+wx)*cBlk : rowOff+(inX0+wx)*cBlk+cBlk]
							for c := range cBlk {
								acc[c] += v[c]
							}
						}
					}
				}
				outOff := (outY*outW + outX) * cBlk
				copy(outP[outOff:outOff+cBlk], acc[:cBlk])
			}
		}
	}

	totalWork := B * cBlocks * outH * outW * d.winH * d.winW * cBlk
	if backend.Scheduler != nil && totalPlanes > 1 && totalWork >= 16384 {
		backend.Scheduler.ParallelizeChunks(totalPlanes, 1, func(start, end int) {
			for p := start; p < end; p++ {
				runPlane(p)
			}
		})
	} else {
		for p := range totalPlanes {
			runPlane(p)
		}
	}
	mayHaveEmptyWindow := d.padTop >= d.winH || d.padLeft >= d.winW ||
		(outH-1)*d.strideH-d.padTop >= inH || (outW-1)*d.strideW-d.padLeft >= inW
	if C%cBlk != 0 && d.reductionType != compute.ReduceOpSum && mayHaveEmptyWindow {
		zeroTailLanesNCHWc(backend, outFlat, B, C, outH, outW, cBlk)
	}
	return outBuf, nil
}
