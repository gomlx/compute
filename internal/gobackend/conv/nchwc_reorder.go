// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

// nchwcReorderData stores the logical [B, C, H, W] shape and active kernel set for NCHW <-> NCHWc reorder nodes.
type nchwcReorderData struct {
	ks           *NCHWcKernelSet
	cBlk         int
	logicalShape shapes.Shape
}

func execReorderToNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcReorderData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	C := d.logicalShape.Dimensions[1]
	H := d.logicalShape.Dimensions[2]
	W := d.logicalShape.Dimensions[3]
	hw := H * W
	cBlocks := nchwcBlocks(C, cBlk)

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, cBlocks, H, W, cBlk))
	if err != nil {
		return nil, err
	}
	src := inputs[0].Flat.([]float32)
	dst := outBuf.Flat.([]float32)

	blockFn := d.ks.ReorderTo
	inBatchStride := C * hw
	outBlockStride := hw * cBlk
	outBatchStride := cBlocks * outBlockStride
	totalTasks := B * cBlocks

	runBlock := func(task int) {
		b := task / cBlocks
		cb := task % cBlocks
		cStart := cb * cBlk
		validC := min(cBlk, C-cStart)
		srcBlock := src[b*inBatchStride+cStart*hw : b*inBatchStride+(cStart+validC)*hw]
		dstBlock := dst[b*outBatchStride+cb*outBlockStride : b*outBatchStride+(cb+1)*outBlockStride]
		if blockFn != nil {
			blockFn(srcBlock, dstBlock, validC, hw)
			return
		}
		reorderBlockToNCHWcScalar(srcBlock, dstBlock, validC, hw, cBlk)
	}

	if backend.Scheduler != nil && totalTasks > 1 && B*C*hw >= 16384 {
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

func execReorderFromNCHWc(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	d := node.Data.(*nchwcReorderData)
	cBlk := d.cBlk
	B := inputs[0].RawShape.Dimensions[0]
	C := d.logicalShape.Dimensions[1]
	H := d.logicalShape.Dimensions[2]
	W := d.logicalShape.Dimensions[3]
	hw := H * W
	cBlocks := nchwcBlocks(C, cBlk)

	outBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, B, C, H, W))
	if err != nil {
		return nil, err
	}
	src := inputs[0].Flat.([]float32)
	dst := outBuf.Flat.([]float32)

	blockFn := d.ks.ReorderFrom
	inBlockStride := hw * cBlk
	inBatchStride := cBlocks * inBlockStride
	outBatchStride := C * hw
	totalTasks := B * cBlocks

	runBlock := func(task int) {
		b := task / cBlocks
		cb := task % cBlocks
		cStart := cb * cBlk
		validC := min(cBlk, C-cStart)
		srcBlock := src[b*inBatchStride+cb*inBlockStride : b*inBatchStride+(cb+1)*inBlockStride]
		dstBlock := dst[b*outBatchStride+cStart*hw : b*outBatchStride+(cStart+validC)*hw]
		if blockFn != nil {
			blockFn(srcBlock, dstBlock, validC, hw)
			return
		}
		reorderBlockFromNCHWcScalar(srcBlock, dstBlock, validC, hw, cBlk)
	}

	if backend.Scheduler != nil && totalTasks > 1 && B*C*hw >= 16384 {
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

func reorderBlockToNCHWcScalar(src, dst []float32, validC, hw, cBlk int) {
	if validC < cBlk {
		clear(dst)
	}
	for c := range validC {
		srcRow := src[c*hw : (c+1)*hw]
		for p := range hw {
			dst[p*cBlk+c] = srcRow[p]
		}
	}
}

func reorderBlockFromNCHWcScalar(src, dst []float32, validC, hw, cBlk int) {
	for c := range validC {
		dstRow := dst[c*hw : (c+1)*hw]
		for p := range hw {
			dstRow[p] = src[p*cBlk+c]
		}
	}
}
