// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

// execConvNCHWInputDilated executes 1D (NCW) and 2D (NCHW) Float32 convolutions with
// inputDilations > 1 (transposed convolution / ConvTranspose), unit strides, and unit
// kernel dilations using dense GEMM on non-zero input pixels followed by col2im scatter-add.
//
// Because input dilation inserts (inDil - 1) zeros between input elements, multiplying only
// the non-zero [inCPerGroup, inH*inW] pixels by the reshaped kernel [outCPerGroup*kH*kW, inCPerGroup]
// avoids (inDilH * inDilW)x wasted FLOPs compared to dilated im2col.
func execConvNCHWInputDilated(
	backend *gobackend.Backend,
	inFlat, kerFlat, outFlat []float32,
	B, inC, inH, inW, outC, outH, outW, kH, kW int,
	padTop, padLeft, inDilH, inDilW, groups int,
	postOp *convPostOpRuntime,
) error {
	inCPerGroup := inC / groups
	outCPerGroup := outC / groups
	inHW := inH * inW
	outHW := outH * outW
	kHW := kH * kW
	colRows := outCPerGroup * kHW

	inBatchStride := inC * inHW
	outBatchStride := outC * outHW
	inGroupStride := inCPerGroup * inHW
	outGroupStride := outCPerGroup * outHW
	kerGroupStride := outCPerGroup * inCPerGroup * kHW

	// Repack kernel from [groups, outCPerGroup, inCPerGroup, kH, kW]
	// into [groups, outCPerGroup*kH*kW, inCPerGroup] so each (oc, ky, kx) row dots with inCPerGroup.
	kerColBuf, kerColFlat, err := GetScratchFloat32(backend, groups*colRows*inCPerGroup)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(kerColBuf)
	for g := range groups {
		srcKer := kerFlat[g*kerGroupStride : (g+1)*kerGroupStride]
		dstKer := kerColFlat[g*colRows*inCPerGroup : (g+1)*colRows*inCPerGroup]
		for oc := range outCPerGroup {
			for ic := range inCPerGroup {
				srcBase := (oc*inCPerGroup + ic) * kHW
				for k := range kHW {
					dstKer[(oc*kHW+k)*inCPerGroup+ic] = srcKer[srcBase+k]
				}
			}
		}
	}

	// Precompute valid (iyStart, iyEnd) per ky and (ixStart, ixEnd) per kx.
	ceilDiv := func(num, den int) int {
		if num <= 0 {
			return 0
		}
		return (num + den - 1) / den
	}
	iyStarts := make([]int, kH)
	iyEnds := make([]int, kH)
	for ky := range kH {
		s := ceilDiv(ky-padTop, inDilH)
		e := 0
		if maxNum := outH - 1 + ky - padTop; maxNum >= 0 {
			e = min(inH, maxNum/inDilH+1)
		}
		if s > e {
			s = e
		}
		iyStarts[ky], iyEnds[ky] = s, e
	}
	ixStarts := make([]int, kW)
	ixEnds := make([]int, kW)
	for kx := range kW {
		s := ceilDiv(kx-padLeft, inDilW)
		e := 0
		if maxNum := outW - 1 + kx - padLeft; maxNum >= 0 {
			e = min(inW, maxNum/inDilW+1)
		}
		if s > e {
			s = e
		}
		ixStarts[kx], ixEnds[kx] = s, e
	}

	// Tile inH rows when colOut = colRows * inHW would exceed ~512 KiB so scratch stays L2-resident.
	const targetColElems = 131072
	tileInH := min(inH, max(1, targetColElems/max(1, colRows*inW)))

	col2imTile := func(colTile, outSlice []float32, iyTileStart, iyTileEnd int) {
		tileHW := (iyTileEnd - iyTileStart) * inW
		for oc := range outCPerGroup {
			outPlane := outSlice[oc*outHW : (oc+1)*outHW]
			for ky := range kH {
				yLo := max(iyTileStart, iyStarts[ky])
				yHi := min(iyTileEnd, iyEnds[ky])
				if yLo >= yHi {
					continue
				}
				for kx := range kW {
					xLo, xHi := ixStarts[kx], ixEnds[kx]
					if xLo >= xHi {
						continue
					}
					srcPlane := colTile[(oc*kHW+ky*kW+kx)*tileHW : (oc*kHW+ky*kW+kx+1)*tileHW]
					ox0 := xLo*inDilW + padLeft - kx
					for iy := yLo; iy < yHi; iy++ {
						oy := iy*inDilH + padTop - ky
						outRow := outPlane[oy*outW:]
						srcRow := srcPlane[(iy-iyTileStart)*inW:]
						ox := ox0
						for ix := xLo; ix < xHi; ix++ {
							outRow[ox] += srcRow[ix]
							ox += inDilW
						}
					}
				}
			}
		}
	}

	processBG := func(b, g int, colTileFlat, inTileFlat []float32, serialNodeData *dot.NodeData) error {
		inBase := b*inBatchStride + g*inGroupStride
		outBase := b*outBatchStride + g*outGroupStride
		inSlice := inFlat[inBase : inBase+inGroupStride]
		kerSlice := kerColFlat[g*colRows*inCPerGroup : (g+1)*colRows*inCPerGroup]
		outSlice := outFlat[outBase : outBase+outGroupStride]
		clear(outSlice)

		if tileInH == inH {
			if err := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				kerSlice, inSlice,
				1, colRows, inHW, inCPerGroup,
				colTileFlat[:colRows*inHW], matmul.Epilogue[float32]{},
				serialNodeData,
			); err != nil {
				return err
			}
			col2imTile(colTileFlat[:colRows*inHW], outSlice, 0, inH)
			if postOp != nil && postOp.hasAny {
				epBackend := backend
				if serialNodeData != nil && serialNodeData.SingleThreaded {
					epBackend = nil
				}
				matmul.ApplyEpilogue(epBackend, outSlice, 1, outCPerGroup, outHW,
					postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride))
			}
			return nil
		}

		for iy0 := 0; iy0 < inH; iy0 += tileInH {
			iy1 := min(inH, iy0+tileInH)
			curTileHW := (iy1 - iy0) * inW
			inOff := iy0 * inW
			for ic := range inCPerGroup {
				copy(inTileFlat[ic*curTileHW:(ic+1)*curTileHW], inSlice[ic*inHW+inOff:ic*inHW+inOff+curTileHW])
			}
			curCol := colTileFlat[:colRows*curTileHW]
			if err := matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				kerSlice, inTileFlat[:inCPerGroup*curTileHW],
				1, colRows, curTileHW, inCPerGroup,
				curCol, matmul.Epilogue[float32]{},
				serialNodeData,
			); err != nil {
				return err
			}
			col2imTile(curCol, outSlice, iy0, iy1)
		}
		if postOp != nil && postOp.hasAny {
			epBackend := backend
			if serialNodeData != nil && serialNodeData.SingleThreaded {
				epBackend = nil
			}
			matmul.ApplyEpilogue(epBackend, outSlice, 1, outCPerGroup, outHW,
				postOp.matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride))
		}
		return nil
	}

	totalBG := B * groups
	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	if totalBG > 1 && effPar > 1 {
		serialNodeData := &dot.NodeData{SingleThreaded: true}
		var errMu sync.Mutex
		var firstErr error
		backend.Scheduler.ParallelizeChunks(totalBG, 1, func(bgStart, bgEnd int) {
			colTileBuf, colTileFlat, bufErr := GetScratchFloat32(backend, colRows*tileInH*inW)
			if bufErr != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = bufErr
				}
				errMu.Unlock()
				return
			}
			defer backend.PutBuffer(colTileBuf)

			var inTileBuf *gobackend.Buffer
			var inTileFlat []float32
			if tileInH < inH {
				inTileBuf, inTileFlat, bufErr = GetScratchFloat32(backend, inCPerGroup*tileInH*inW)
				if bufErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = bufErr
					}
					errMu.Unlock()
					return
				}
				defer backend.PutBuffer(inTileBuf)
			}

			for bg := bgStart; bg < bgEnd; bg++ {
				if callErr := processBG(bg/groups, bg%groups, colTileFlat, inTileFlat, serialNodeData); callErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = callErr
					}
					errMu.Unlock()
					return
				}
			}
		})
		return firstErr
	}

	// Single (batch, group) or single-threaded execution: allow matmul internal parallelism when effPar > 1.
	colTileBuf, colTileFlat, err := GetScratchFloat32(backend, colRows*tileInH*inW)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(colTileBuf)
	var inTileBuf *gobackend.Buffer
	var inTileFlat []float32
	if tileInH < inH {
		inTileBuf, inTileFlat, err = GetScratchFloat32(backend, inCPerGroup*tileInH*inW)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(inTileBuf)
	}
	for bg := range totalBG {
		if err := processBG(bg/groups, bg%groups, colTileFlat, inTileFlat, nil); err != nil {
			return err
		}
	}
	return nil
}
