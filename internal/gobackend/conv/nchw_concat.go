// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"slices"
	"sync"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// concat1x1L2WeightLimit is the weight-element threshold (262144 float32s = 1 MiB) below which
// L2-tiled spatial streaming keeps W + inTile + outTile resident in private L2 cache.
//
// concat1x1MultiRHSWeightLimit is the weight-element threshold (2097152 float32s = 8 MiB) above
// which multi-batch execution shares a single packed W across all B images via Multi-RHS matmul
// rather than packing W once per batch worker.
const (
	concat1x1L2WeightLimit       = 262144
	concat1x1MultiRHSWeightLimit = 2097152
)

func (c *convNode) hasConcatInputs() bool {
	return c.concatExtraCount > 0 && c.concatExtraStartIdx >= 2
}

// CanFuseConvConcatInput implements gobackend.ConvConcatInputFusionTarget.
// Accepts unpadded unit-stride 1x1 NCW (rank 3) and NCHW (rank 4) Float32 convolutions
// with channelGroupCount == 1, batchGroupCount == 1, and no dilations.
// Batch and spatial dimensions may be dynamic; channel and kernel spatial dimensions must be static.
func (c *convNode) CanFuseConvConcatInput(concatShape, kernelShape, outShape shapes.Shape) bool {
	if c.hasConcatInputs() || c.batchGroupCount != 1 || c.channelGroupCount != 1 ||
		c.hasInputDilations || c.hasKernelDilations {
		return false
	}
	if !isFloatOrHalfDType(concatShape.DType) || kernelShape.DType != concatShape.DType || outShape.DType != concatShape.DType {
		return false
	}
	rank := concatShape.Rank()
	if (rank != 3 && rank != 4) || kernelShape.Rank() != rank || outShape.Rank() != rank {
		return false
	}
	axes := c.axes
	spatialRank := rank - 2
	if len(axes.InputSpatial) != spatialRank || len(axes.OutputSpatial) != spatialRank || len(axes.KernelSpatial) != spatialRank {
		return false
	}
	if axes.InputBatch != 0 || axes.InputChannels != 1 ||
		axes.OutputBatch != 0 || axes.OutputChannels != 1 ||
		axes.KernelOutputChannels != 0 || axes.KernelInputChannels != 1 {
		return false
	}
	if spatialRank == 1 {
		if axes.InputSpatial[0] != 2 || axes.OutputSpatial[0] != 2 || axes.KernelSpatial[0] != 2 {
			return false
		}
	} else {
		if axes.InputSpatial[0] != 2 || axes.InputSpatial[1] != 3 ||
			axes.OutputSpatial[0] != 2 || axes.OutputSpatial[1] != 3 ||
			axes.KernelSpatial[0] != 2 || axes.KernelSpatial[1] != 3 {
			return false
		}
	}
	outC := kernelShape.Dimensions[0]
	inC := kernelShape.Dimensions[1]
	if outC <= 0 || inC <= 0 || concatShape.Dimensions[1] != inC || outShape.Dimensions[1] != outC {
		return false
	}
	for d := 2; d < rank; d++ {
		if kernelShape.Dimensions[d] != 1 {
			return false
		}
	}
	for _, s := range c.strides {
		if s > 1 {
			return false
		}
	}
	for _, p := range c.paddings {
		if p[0] != 0 || p[1] != 0 {
			return false
		}
	}
	return true
}

// WithFusedConvConcatInput implements gobackend.ConvConcatInputFusionTarget, returning a cloned
// *convNode carrying the fused channel-concatenation branch range metadata.
func (c *convNode) WithFusedConvConcatInput(extraStartIdx, extraCount int) any {
	return &convNode{
		axes:                    c.axes.Clone(),
		strides:                 slices.Clone(c.strides),
		paddings:                slices.Clone(c.paddings),
		inputDilations:          slices.Clone(c.inputDilations),
		kernelDilations:         slices.Clone(c.kernelDilations),
		channelGroupCount:       c.channelGroupCount,
		batchGroupCount:         c.batchGroupCount,
		hasInputDilations:       c.hasInputDilations,
		hasKernelDilations:      c.hasKernelDilations,
		inputStrides:            slices.Clone(c.inputStrides),
		inputSpatialStrides:     slices.Clone(c.inputSpatialStrides),
		kernelStrides:           slices.Clone(c.kernelStrides),
		dilatedInputSpatialDims: slices.Clone(c.dilatedInputSpatialDims),
		conv2D:                  c.conv2D,
		postOp:                  c.postOp,
		concatExtraStartIdx:     extraStartIdx,
		concatExtraCount:        extraCount,
	}
}

// execConvNCHWConcat1x1 executes a fused Concatenate(axis=1, x_0..x_{k-1}) -> 1x1 NCHW/NCW Float32
// ConvGeneral (with optional fused Bias/Residual/Activation/Clamp post-ops) without materializing
// the full concatenated activation tensor in DRAM.
func execConvNCHWConcat1x1(
	backend *gobackend.Backend,
	node *gobackend.Node,
	params *convNode,
	inputs []*gobackend.Buffer,
) (*gobackend.Buffer, error) {
	kernel := inputs[1]
	outShape := node.Shape
	if outShape.IsDynamic() {
		return nil, errors.Errorf("ConvGeneral (fused Concatenate) requires resolved concrete output shape, got %s", outShape)
	}
	if isHalfDType(outShape.DType) {
		return execConvHalfViaFloat32(backend, node, inputs, func(b *gobackend.Backend, n *gobackend.Node, ins []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
			return execConvNCHWConcat1x1(b, n, params, ins)
		})
	}
	rank := outShape.Rank()
	B := outShape.Dimensions[0]
	outC := outShape.Dimensions[1]
	outHW := 1
	for d := 2; d < rank; d++ {
		outHW *= outShape.Dimensions[d]
	}

	k := 1 + params.concatExtraCount
	var (
		branchFlatsBuf        [16][]float32
		branchCBuf            [16]int
		branchCOffBuf         [16]int
		branchBatchStridesBuf [16]int
	)
	var branchFlats [][]float32
	var branchC, branchCOff, branchBatchStrides []int
	if k <= len(branchFlatsBuf) {
		branchFlats = branchFlatsBuf[:k]
		branchC = branchCBuf[:k]
		branchCOff = branchCOffBuf[:k]
		branchBatchStrides = branchBatchStridesBuf[:k]
	} else {
		branchFlats = make([][]float32, k)
		branchC = make([]int, k)
		branchCOff = make([]int, k)
		branchBatchStrides = make([]int, k)
	}

	inC := 0
	for j := range k {
		var br *gobackend.Buffer
		if j == 0 {
			br = inputs[0]
		} else {
			br = inputs[params.concatExtraStartIdx+j-1]
		}
		if br.RawShape.Rank() != rank || br.RawShape.DType != dtypes.Float32 {
			return nil, errors.Errorf("ConvGeneral (fused Concatenate) branch #%d unexpected shape %s (expected Float32 rank %d)", j, br.RawShape, rank)
		}
		if br.RawShape.Dimensions[0] != B {
			return nil, errors.Errorf("ConvGeneral (fused Concatenate) batch mismatch on branch #%d: expected %d, got %d", j, B, br.RawShape.Dimensions[0])
		}
		for d := 2; d < rank; d++ {
			if br.RawShape.Dimensions[d] != outShape.Dimensions[d] {
				return nil, errors.Errorf("ConvGeneral (fused Concatenate) spatial mismatch at axis %d on branch #%d: expected %d, got %d",
					d, j, outShape.Dimensions[d], br.RawShape.Dimensions[d])
			}
		}
		cj := br.RawShape.Dimensions[1]
		branchFlats[j] = br.Flat.([]float32)
		branchC[j] = cj
		branchCOff[j] = inC
		branchBatchStrides[j] = cj * outHW
		inC += cj
	}
	if kernel.RawShape.Dimensions[0] != outC || kernel.RawShape.Dimensions[1] != inC {
		return nil, errors.Errorf("ConvGeneral (fused Concatenate) kernel shape %s does not match outC=%d, inC=%d",
			kernel.RawShape, outC, inC)
	}

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return output, nil
	}

	postOp, err := resolveConvPostOpFloat32(backend, params, inputs)
	if err != nil {
		backend.PutBuffer(output)
		return nil, err
	}
	defer postOp.release(backend)

	kerFlat := kernel.Flat.([]float32)
	outFlat := output.Flat.([]float32)
	outBatchStride := outC * outHW

	// Path 1: 1x1 spatial pointwise conv (outHW == 1): gather tiny [B, inC] and run a single
	// LayoutTransposed GEMM [B, inC] @ [outC, inC]^T -> [B, outC].
	if outHW == 1 {
		inBuf, inFlat, bufErr := GetScratchFloat32(backend, B*inC)
		if bufErr != nil {
			backend.PutBuffer(output)
			return nil, bufErr
		}
		defer backend.PutBuffer(inBuf)
		for b := range B {
			dstBase := b * inC
			for j := range k {
				cj := branchC[j]
				srcBase := b * cj
				copy(inFlat[dstBase+branchCOff[j]:dstBase+branchCOff[j]+cj], branchFlats[j][srcBase:srcBase+cj])
			}
		}
		if callErr := matmul.ExecuteWithEpilogue(
			backend, dot.LayoutTransposed,
			inFlat, kerFlat,
			1, B, outC, inC,
			outFlat, postOp.matmulEpilogueForSpatial1x1(outC),
		); callErr != nil {
			backend.PutBuffer(output)
			return nil, callErr
		}
		return output, nil
	}

	effPar := 1
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}

	// Path 2: Direct unpacked-RHS tiled 1x1 pointwise fast path (zero Concat buffer, zero
	// spatial tile copy, zero PackRHS, W packed once across all branches).
	if canUseDirectConv1x1(outHW) {
		if err := execConvNCHWConcat1x1Direct(
			backend, kerFlat, outFlat,
			branchFlats, branchC, branchCOff, branchBatchStrides,
			B, inC, outC, outHW, outBatchStride, effPar, &postOp,
		); err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		return output, nil
	}

	// Path 2: Very large weights (> 8 MiB) with B > 1: gather into a transient pooled scratch
	// buffer in parallel across batch items and run a single Multi-RHS matmul so packed W panels
	// are shared across all B images instead of packed B times.
	if B > 1 && outC*inC > concat1x1MultiRHSWeightLimit {
		if err := execConvNCHWConcat1x1MultiRHS(
			backend, kerFlat, outFlat,
			branchFlats, branchCOff, branchBatchStrides,
			B, inC, outC, outHW, outBatchStride, effPar, &postOp,
		); err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		return output, nil
	}

	// Path 3: L2-tiled (when W <= 1 MiB) or per-image (when 1 MiB < W <= 8 MiB) streaming concat.
	if err := execConvNCHWConcat1x1L2Tiled(
		backend, kerFlat, outFlat,
		branchFlats, branchC, branchCOff, branchBatchStrides,
		B, inC, outC, outHW, outBatchStride, effPar, &postOp,
	); err != nil {
		backend.PutBuffer(output)
		return nil, err
	}
	return output, nil
}

func execConvNCHWConcat1x1L2Tiled(
	backend *gobackend.Backend,
	kerFlat, outFlat []float32,
	branchFlats [][]float32,
	branchC, branchCOff, branchBatchStrides []int,
	B, inC, outC, outHW, outBatchStride, effPar int,
	postOp *convPostOpRuntime,
) error {
	k := len(branchFlats)

	// Target combined inTile + outTile <= 512 KiB (131072 float32s) so the strip fits comfortably
	// in private L2 alongside W, keeping tileHW a multiple of 32 (zero AVX-512/AVX2/NEON tails).
	const targetTileElems = 131072
	tileHW := outHW
	if outC*inC <= concat1x1L2WeightLimit && (inC+outC)*outHW > targetTileElems {
		t := targetTileElems / max(1, inC+outC)
		t = max(32, (t/32)*32)
		if t < outHW && outHW-t > t/4 {
			tileHW = t
		}
	}
	numTiles := (outHW + tileHW - 1) / tileHW
	useDirectOut := numTiles == 1

	gatherTile := func(b, p0, curTileHW int, dst []float32) {
		if p0 == 0 && curTileHW == outHW {
			for j := range k {
				stride := branchBatchStrides[j]
				srcOff := b * stride
				dstOff := branchCOff[j] * outHW
				copy(dst[dstOff:dstOff+stride], branchFlats[j][srcOff:srcOff+stride])
			}
			return
		}
		for j := range k {
			br := branchFlats[j]
			cj := branchC[j]
			bBase := b*branchBatchStrides[j] + p0
			dstC := branchCOff[j]
			for c := range cj {
				srcOff := bBase + c*outHW
				dstOff := (dstC + c) * curTileHW
				copy(dst[dstOff:dstOff+curTileHW], br[srcOff:srcOff+curTileHW])
			}
		}
	}

	scatterTile := func(b, p0, curTileHW int, src []float32) {
		outBase := b * outBatchStride
		if postOp.hasAny {
			for oc := range outC {
				dstOff := outBase + oc*outHW + p0
				dst := outFlat[dstOff : dstOff+curTileHW]
				srcRow := src[oc*curTileHW : (oc+1)*curTileHW]
				hasBias, bVal := postOp.channelBiasAt(oc)
				var resRow []float32
				if len(postOp.residual) > 0 {
					resRow = postOp.residual[dstOff : dstOff+curTileHW]
				}
				matmul.ApplyRowPostOpFloat32(dst, srcRow, resRow, hasBias, bVal,
					postOp.rowPostOpFn, postOp.hasClamp, postOp.clampMin, postOp.clampMax)
			}
			return
		}
		for oc := range outC {
			dstOff := outBase + oc*outHW + p0
			copy(outFlat[dstOff:dstOff+curTileHW], src[oc*curTileHW:(oc+1)*curTileHW])
		}
	}

	// Single-batch, single-tile fast path: gather once and let matmul parallelize internally.
	if B == 1 && useDirectOut {
		inBuf, inFlat, err := GetScratchFloat32(backend, inC*outHW)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(inBuf)
		gatherTile(0, 0, outHW, inFlat)
		return matmul.ExecuteWithEpilogue(
			backend, dot.LayoutNonTransposed,
			kerFlat, inFlat,
			1, outC, outHW, inC,
			outFlat, postOp.matmulEpilogueForBG(0, outC, 0, outBatchStride),
		)
	}

	serialNodeData := &dot.NodeData{SingleThreaded: true}
	runOneTile := func(b, t int, inTileFlat, outTileFlat []float32) error {
		if useDirectOut {
			gatherTile(b, 0, outHW, inTileFlat)
			outBase := b * outBatchStride
			return matmul.ExecuteWithEpilogue(
				backend, dot.LayoutNonTransposed,
				kerFlat, inTileFlat,
				1, outC, outHW, inC,
				outFlat[outBase:outBase+outBatchStride],
				postOp.matmulEpilogueForBG(0, outC, outBase, outBatchStride),
				serialNodeData,
			)
		}
		p0 := t * tileHW
		curTileHW := min(tileHW, outHW-p0)
		curIn := inTileFlat[:inC*curTileHW]
		curOut := outTileFlat[:outC*curTileHW]
		gatherTile(b, p0, curTileHW, curIn)
		if err := matmul.ExecuteWithEpilogue(
			backend, dot.LayoutNonTransposed,
			kerFlat, curIn,
			1, outC, curTileHW, inC,
			curOut, matmul.Epilogue[float32]{},
			serialNodeData,
		); err != nil {
			return err
		}
		scatterTile(b, p0, curTileHW, curOut)
		return nil
	}

	// Balanced multi-batch: parallelize across batch items so each worker keeps W warm across
	// all spatial tiles of its image(s).
	balancedBatch := effPar > 1 && B >= effPar && (B%effPar == 0 || B >= 2*effPar)
	if balancedBatch {
		var errMu sync.Mutex
		var firstErr error
		backend.Scheduler.ParallelizeChunks(B, 1, func(bStart, bEnd int) {
			inTileBuf, inTileFlat, bufErr := GetScratchFloat32(backend, inC*tileHW)
			if bufErr != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = bufErr
				}
				errMu.Unlock()
				return
			}
			defer backend.PutBuffer(inTileBuf)

			var outTileBuf *gobackend.Buffer
			var outTileFlat []float32
			if !useDirectOut {
				outTileBuf, outTileFlat, bufErr = GetScratchFloat32(backend, outC*tileHW)
				if bufErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = bufErr
					}
					errMu.Unlock()
					return
				}
				defer backend.PutBuffer(outTileBuf)
			}

			for b := bStart; b < bEnd; b++ {
				for t := range numTiles {
					if callErr := runOneTile(b, t, inTileFlat, outTileFlat); callErr != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = callErr
						}
						errMu.Unlock()
						return
					}
				}
			}
		})
		return firstErr
	}

	totalTasks := B * numTiles
	if effPar > 1 && totalTasks > 1 {
		var errMu sync.Mutex
		var firstErr error
		backend.Scheduler.ParallelizeChunks(totalTasks, 1, func(taskStart, taskEnd int) {
			inTileBuf, inTileFlat, bufErr := GetScratchFloat32(backend, inC*tileHW)
			if bufErr != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = bufErr
				}
				errMu.Unlock()
				return
			}
			defer backend.PutBuffer(inTileBuf)

			var outTileBuf *gobackend.Buffer
			var outTileFlat []float32
			if !useDirectOut {
				outTileBuf, outTileFlat, bufErr = GetScratchFloat32(backend, outC*tileHW)
				if bufErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = bufErr
					}
					errMu.Unlock()
					return
				}
				defer backend.PutBuffer(outTileBuf)
			}

			for task := taskStart; task < taskEnd; task++ {
				b := task / numTiles
				t := task % numTiles
				if callErr := runOneTile(b, t, inTileFlat, outTileFlat); callErr != nil {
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

	// Single-threaded fallback.
	inTileBuf, inTileFlat, err := GetScratchFloat32(backend, inC*tileHW)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(inTileBuf)
	var outTileBuf *gobackend.Buffer
	var outTileFlat []float32
	if !useDirectOut {
		outTileBuf, outTileFlat, err = GetScratchFloat32(backend, outC*tileHW)
		if err != nil {
			return err
		}
		defer backend.PutBuffer(outTileBuf)
	}
	for b := range B {
		for t := range numTiles {
			if err := runOneTile(b, t, inTileFlat, outTileFlat); err != nil {
				return err
			}
		}
	}
	return nil
}

func execConvNCHWConcat1x1MultiRHS(
	backend *gobackend.Backend,
	kerFlat, outFlat []float32,
	branchFlats [][]float32,
	branchCOff, branchBatchStrides []int,
	B, inC, outC, outHW, outBatchStride, effPar int,
	postOp *convPostOpRuntime,
) error {
	k := len(branchFlats)
	inBatchStride := inC * outHW
	inBuf, inFlat, err := GetScratchFloat32(backend, B*inBatchStride)
	if err != nil {
		return err
	}
	defer backend.PutBuffer(inBuf)

	gatherBatch := func(bStart, bEnd int) {
		for b := bStart; b < bEnd; b++ {
			dstBatchBase := b * inBatchStride
			for j := range k {
				stride := branchBatchStrides[j]
				srcOff := b * stride
				dstOff := dstBatchBase + branchCOff[j]*outHW
				copy(inFlat[dstOff:dstOff+stride], branchFlats[j][srcOff:srcOff+stride])
			}
		}
	}
	if effPar > 1 && B > 1 {
		backend.Scheduler.ParallelizeChunks(B, 1, gatherBatch)
	} else {
		gatherBatch(0, B)
	}

	var targetsBuf [32]matmul.MultiRHSTarget[float32, float32]
	var targets []matmul.MultiRHSTarget[float32, float32]
	if B <= len(targetsBuf) {
		targets = targetsBuf[:B]
	} else {
		targets = make([]matmul.MultiRHSTarget[float32, float32], B)
	}
	for b := range B {
		inBase := b * inBatchStride
		outBase := b * outBatchStride
		targets[b] = matmul.MultiRHSTarget[float32, float32]{
			RHS:          inFlat[inBase : inBase+inBatchStride],
			RHSCrossSize: outHW,
			Output:       outFlat[outBase : outBase+outBatchStride],
			Epilogue:     postOp.matmulEpilogueForBG(0, outC, outBase, outBatchStride),
		}
	}
	return matmul.ExecuteMultiRHSWithEpilogue(
		backend, dot.LayoutNonTransposed,
		kerFlat, 1, outC, inC,
		targets,
	)
}
