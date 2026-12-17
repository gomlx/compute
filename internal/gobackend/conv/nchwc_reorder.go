// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

const nchwcHalfReorderTilePixels = 256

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
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	dst := outBuf.Flat.([]float32)

	blockFn := d.ks.ReorderTo
	inBatchStride := C * hw
	outBlockStride := hw * cBlk
	outBatchStride := cBlocks * outBlockStride
	totalTasks := B * cBlocks

	inDType := inputs[0].RawShape.DType
	if inDType == dtypes.Float32 {
		src := inputs[0].Flat.([]float32)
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

	// Half-precision (Float16/BFloat16) NCHW -> Float32 NCHWc in L1-resident tiles.
	conv := gobackend.ActiveHalfSliceConverters()
	var srcF16 []float16.Float16
	var srcBF16 []bfloat16.BFloat16
	if inDType == dtypes.Float16 {
		srcF16 = inputs[0].Flat.([]float16.Float16)
	} else {
		srcBF16 = inputs[0].Flat.([]bfloat16.BFloat16)
	}

	runRange := func(start, end int) {
		var tileBuf [nchwcMaxBlock * nchwcHalfReorderTilePixels]float32
		for task := start; task < end; task++ {
			b := task / cBlocks
			cb := task % cBlocks
			cStart := cb * cBlk
			validC := min(cBlk, C-cStart)
			dstBlock := dst[b*outBatchStride+cb*outBlockStride : b*outBatchStride+(cb+1)*outBlockStride]
			for p := 0; p < hw; p += nchwcHalfReorderTilePixels {
				pLen := min(nchwcHalfReorderTilePixels, hw-p)
				for c := range validC {
					rowOff := b*inBatchStride + (cStart+c)*hw + p
					if inDType == dtypes.Float16 {
						conv.Float16ToFloat32(tileBuf[c*pLen:(c+1)*pLen], srcF16[rowOff:rowOff+pLen])
					} else {
						conv.BFloat16ToFloat32(tileBuf[c*pLen:(c+1)*pLen], srcBF16[rowOff:rowOff+pLen])
					}
				}
				dstTile := dstBlock[p*cBlk : (p+pLen)*cBlk]
				if blockFn != nil {
					blockFn(tileBuf[:validC*pLen], dstTile, validC, pLen)
				} else {
					reorderBlockToNCHWcScalar(tileBuf[:validC*pLen], dstTile, validC, pLen, cBlk)
				}
			}
		}
	}

	if backend.Scheduler != nil && totalTasks > 1 && B*C*hw >= 16384 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runRange)
	} else {
		runRange(0, totalTasks)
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

	outDType := d.logicalShape.DType
	outBuf, err := backend.GetBuffer(shapes.Make(outDType, B, C, H, W))
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outBuf.RawShape.IsZeroSize() {
		return outBuf, nil
	}
	src := inputs[0].Flat.([]float32)

	blockFn := d.ks.ReorderFrom
	inBlockStride := hw * cBlk
	inBatchStride := cBlocks * inBlockStride
	outBatchStride := C * hw
	totalTasks := B * cBlocks

	if outDType == dtypes.Float32 {
		dst := outBuf.Flat.([]float32)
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

	// Float32 NCHWc -> Half-precision (Float16/BFloat16) NCHW in L1-resident tiles.
	conv := gobackend.ActiveHalfSliceConverters()
	var dstF16 []float16.Float16
	var dstBF16 []bfloat16.BFloat16
	if outDType == dtypes.Float16 {
		dstF16 = outBuf.Flat.([]float16.Float16)
	} else {
		dstBF16 = outBuf.Flat.([]bfloat16.BFloat16)
	}

	runRange := func(start, end int) {
		var tileBuf [nchwcMaxBlock * nchwcHalfReorderTilePixels]float32
		for task := start; task < end; task++ {
			b := task / cBlocks
			cb := task % cBlocks
			cStart := cb * cBlk
			validC := min(cBlk, C-cStart)
			srcBlock := src[b*inBatchStride+cb*inBlockStride : b*inBatchStride+(cb+1)*inBlockStride]
			for p := 0; p < hw; p += nchwcHalfReorderTilePixels {
				pLen := min(nchwcHalfReorderTilePixels, hw-p)
				srcTile := srcBlock[p*cBlk : (p+pLen)*cBlk]
				if blockFn != nil {
					blockFn(srcTile, tileBuf[:validC*pLen], validC, pLen)
				} else {
					reorderBlockFromNCHWcScalar(srcTile, tileBuf[:validC*pLen], validC, pLen, cBlk)
				}
				for c := range validC {
					rowOff := b*outBatchStride + (cStart+c)*hw + p
					if outDType == dtypes.Float16 {
						conv.Float32ToFloat16(dstF16[rowOff:rowOff+pLen], tileBuf[c*pLen:(c+1)*pLen])
					} else {
						conv.Float32ToBFloat16(dstBF16[rowOff:rowOff+pLen], tileBuf[c*pLen:(c+1)*pLen])
					}
				}
			}
		}
	}

	if backend.Scheduler != nil && totalTasks > 1 && B*C*hw >= 16384 {
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, runRange)
	} else {
		runRange(0, totalTasks)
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
