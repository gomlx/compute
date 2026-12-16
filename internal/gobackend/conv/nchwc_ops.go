// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"math"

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

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, C))
	if err != nil {
		return nil, err
	}
	inFlat := inputs[0].Flat.([]float32)
	outFlat := outBuf.Flat.([]float32)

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

	if backend.Scheduler != nil && totalTasks > 1 && B*cBlocks*hw >= 8192 {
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
	logicalShape shapes.Shape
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
	if outBuf == nil {
		var err error
		outBuf, err = backend.GetBuffer(physShape)
		if err != nil {
			return nil, err
		}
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
			a, b, o := aFlat[start:end], bFlat[start:end], outFlat[start:end]
			switch d.op {
			case compute.OpTypeAdd:
				for i := range o {
					o[i] = a[i] + b[i]
				}
			case compute.OpTypeSub:
				for i := range o {
					o[i] = a[i] - b[i]
				}
			case compute.OpTypeMul:
				for i := range o {
					o[i] = a[i] * b[i]
				}
			}
		}
		if backend.Scheduler != nil && n >= 65536 {
			backend.Scheduler.ParallelizeChunks(n, 4096, runChunk)
		} else {
			runChunk(0, n)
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
		cFlat = inputs[1].Flat.([]float32)
	} else {
		cBuf = inputs[0]
		cFlat = inputs[0].Flat.([]float32)
		if inputs[1] != nil {
			xFlat = inputs[1].Flat.([]float32)
		} else {
			xFlat = outFlat
		}
	}

	isBatchedChan := cBuf.RawShape.Rank() >= 4 && cBuf.RawShape.Dimensions[0] > 1
	cInIsBlocked := cBuf.RawShape.Rank() == 5

	var paddedC []float32
	if !isBatchedChan {
		paddedC = make([]float32, cBlocks*cBlk)
		buildPaddedBiasNCHWc(cFlat, C, paddedC)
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
			cVec = cVecBuf[:cBlk]
		}
		for p := range hw {
			xv := xBlk[p*cBlk : p*cBlk+cBlk]
			ov := oBlk[p*cBlk : p*cBlk+cBlk]
			switch d.op {
			case compute.OpTypeAdd:
				for c := range cBlk {
					ov[c] = xv[c] + cVec[c]
				}
			case compute.OpTypeMul:
				for c := range cBlk {
					ov[c] = xv[c] * cVec[c]
				}
			case compute.OpTypeSub:
				if lhsBlocked {
					for c := range cBlk {
						ov[c] = xv[c] - cVec[c]
					}
				} else {
					for c := range cBlk {
						ov[c] = cVec[c] - xv[c]
					}
				}
			}
		}
	}
	if backend.Scheduler != nil && totalTasks > 1 && B*cBlocks*hw >= 8192 {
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
	if C%cBlk != 0 && d.op != compute.OpTypeMul {
		zeroTailLanesNCHWc(outFlat, B, C, H, W, cBlk)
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
	outFlat := outBuf.Flat.([]float32)

	if d.isClamp {
		cMin := inputs[0].Flat.([]float32)[0]
		cMax := inputs[2].Flat.([]float32)[0]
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
			zeroTailLanesNCHWc(outFlat, B, C, H, W, cBlk)
		}
		return outBuf, nil
	}

	if &outFlat[0] != &inFlat[0] {
		copy(outFlat, inFlat)
	}
	applyGenericActivationNCHWc(backend, outFlat, d.actCfg)
	if C%cBlk != 0 && !activationPreservesZero(d.actCfg.Type) {
		zeroTailLanesNCHWc(outFlat, B, C, H, W, cBlk)
	}
	return outBuf, nil
}

type nchwcConcatData struct {
	cBlk         int
	logicalShape shapes.Shape
	branchCs     []int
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
	outFlat := outBuf.Flat.([]float32)
	outBatchStride := outCBlocks * hw * cBlk

	type copyTask struct {
		b          int
		branchIdx  int
		dstBlockOf int
	}
	tasks := make([]copyTask, 0, B*len(d.branchCs))
	for b := range B {
		cbOff := 0
		for brIdx, brC := range d.branchCs {
			tasks = append(tasks, copyTask{b: b, branchIdx: brIdx, dstBlockOf: cbOff})
			cbOff += brC / cBlk
		}
	}

	runTask := func(t copyTask) {
		brBlocks := d.branchCs[t.branchIdx] / cBlk
		brElems := brBlocks * hw * cBlk
		srcFlat := inputs[t.branchIdx].Flat.([]float32)
		srcOff := t.b * brElems
		dstOff := t.b*outBatchStride + t.dstBlockOf*hw*cBlk
		copy(outFlat[dstOff:dstOff+brElems], srcFlat[srcOff:srcOff+brElems])
	}

	if backend.Scheduler != nil && len(tasks) > 1 {
		backend.Scheduler.ParallelizeChunks(len(tasks), 1, func(start, end int) {
			for i := start; i < end; i++ {
				runTask(tasks[i])
			}
		})
	} else {
		for _, t := range tasks {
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
	runPlane := func(planeIdx int) {
		inP := inFlat[planeIdx*inPlaneStride : (planeIdx+1)*inPlaneStride]
		outP := outFlat[planeIdx*outPlaneStride : (planeIdx+1)*outPlaneStride]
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

	if backend.Scheduler != nil && totalPlanes > 1 {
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
	if C%cBlk != 0 && d.reductionType != compute.ReduceOpSum {
		zeroTailLanesNCHWc(outFlat, B, C, outH, outW, cBlk)
	}
	return outBuf, nil
}
