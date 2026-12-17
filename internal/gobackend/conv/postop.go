// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// convPostOp holds optional fused post-convolution operations attached to a convNode
// by gobackend's compile-time fusion pass (fuseConvPostOps).
type convPostOp struct {
	biasInputIdx     int // >= 2 if fused per-channel/scalar Add bias, else -1
	residualInputIdx int // >= 2 if fused same-shape residual Add, else -1
	activation       compute.ActivationConfig
	clampMinInputIdx int // >= 2 if fused scalar Clamp min, else -1
	clampMaxInputIdx int // >= 2 if fused scalar Clamp max, else -1
}

func defaultConvPostOp() convPostOp {
	return convPostOp{
		biasInputIdx:     -1,
		residualInputIdx: -1,
		clampMinInputIdx: -1,
		clampMaxInputIdx: -1,
	}
}

func (p convPostOp) hasAny() bool {
	return p.biasInputIdx >= 0 || p.residualInputIdx >= 0 ||
		p.activation.Type != compute.ActivationNone ||
		(p.clampMinInputIdx >= 0 && p.clampMaxInputIdx >= 0)
}

func (p convPostOp) equal(o convPostOp) bool {
	return p.biasInputIdx == o.biasInputIdx &&
		p.residualInputIdx == o.residualInputIdx &&
		p.activation == o.activation &&
		p.clampMinInputIdx == o.clampMinInputIdx &&
		p.clampMaxInputIdx == o.clampMaxInputIdx
}

// CanFuseConvPostOp implements gobackend.ConvPostOpFusionTarget.
// Opts in 1D (NCW) and 2D (NCHW) Float32/Float16/BFloat16 convolutions with batchGroupCount == 1
// that do not already carry fused post-ops.
func (c *convNode) CanFuseConvPostOp(outShape shapes.Shape) bool {
	if c.postOp.hasAny() || c.batchGroupCount != 1 || !isFloatOrHalfDType(outShape.DType) {
		return false
	}
	rank := outShape.Rank()
	if rank != 3 && rank != 4 {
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
		return axes.InputSpatial[0] == 2 && axes.OutputSpatial[0] == 2 && axes.KernelSpatial[0] == 2
	}
	return axes.InputSpatial[0] == 2 && axes.InputSpatial[1] == 3 &&
		axes.OutputSpatial[0] == 2 && axes.OutputSpatial[1] == 3 &&
		axes.KernelSpatial[0] == 2 && axes.KernelSpatial[1] == 3
}

// WithFusedConvPostOp implements gobackend.ConvPostOpFusionTarget, returning a cloned *convNode
// carrying the fused post-op metadata.
func (c *convNode) WithFusedConvPostOp(biasIdx, residualIdx int, actCfg compute.ActivationConfig, clampMinIdx, clampMaxIdx int) any {
	clone := &convNode{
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
		postOp: convPostOp{
			biasInputIdx:     biasIdx,
			residualInputIdx: residualIdx,
			activation:       actCfg,
			clampMinInputIdx: clampMinIdx,
			clampMaxInputIdx: clampMaxIdx,
		},
		concatExtraStartIdx: c.concatExtraStartIdx,
		concatExtraCount:    c.concatExtraCount,
	}
	return clone
}

// convPostOpRuntime holds resolved runtime slices and shared activation kernel for a fused ConvGeneral.
type convPostOpRuntime struct {
	hasAny          bool
	bias            []float32 // nil, len 1 (scalar), or len outC (per-channel)
	residual        []float32 // nil or len B*outC*outHW
	biasScratch     *gobackend.Buffer
	residualScratch *gobackend.Buffer
	actType         compute.ActivationType
	actFn           activations.InPlaceFn[float32]
	rowPostOpFn     activations.RowPostOpFn[float32]
	biasTileFn      activations.BiasTileFn[float32]
	actMinChunk     int
	hasClamp        bool
	clampMin        float32
	clampMax        float32
}

func (rt *convPostOpRuntime) release(backend *gobackend.Backend) {
	if rt.biasScratch != nil {
		backend.PutBuffer(rt.biasScratch)
		rt.biasScratch = nil
	}
	if rt.residualScratch != nil {
		backend.PutBuffer(rt.residualScratch)
		rt.residualScratch = nil
	}
}

func resolveConvPostOpFloat32(backend *gobackend.Backend, params *convNode, inputs []*gobackend.Buffer) (convPostOpRuntime, error) {
	p := params.postOp
	if !p.hasAny() {
		return convPostOpRuntime{}, nil
	}
	rt := convPostOpRuntime{
		hasAny: true,
	}
	if p.biasInputIdx >= 0 {
		var err error
		rt.bias, rt.biasScratch, err = bufferToFloat32Slice(backend, inputs[p.biasInputIdx])
		if err != nil {
			return convPostOpRuntime{}, err
		}
	}
	if p.residualInputIdx >= 0 {
		var err error
		rt.residual, rt.residualScratch, err = bufferToFloat32Slice(backend, inputs[p.residualInputIdx])
		if err != nil {
			rt.release(backend)
			return convPostOpRuntime{}, err
		}
	}
	if p.clampMinInputIdx >= 0 && p.clampMaxInputIdx >= 0 {
		rt.hasClamp = true
		rt.clampMin = scalarBufferToFloat32(inputs[p.clampMinInputIdx])
		rt.clampMax = scalarBufferToFloat32(inputs[p.clampMaxInputIdx])
	}
	if p.activation.Type != compute.ActivationNone {
		rt.actType = p.activation.Type
		actFn, meta := activations.GetForConfig[float32](p.activation)
		if actFn == nil {
			rt.release(backend)
			return convPostOpRuntime{}, errors.Wrapf(compute.ErrNotImplemented,
				"ConvGeneral fused activation %s not implemented for Float32", p.activation.Type)
		}
		rt.actFn = actFn
		rt.rowPostOpFn = activations.GetRowPostOpForConfig[float32](p.activation)
		rt.biasTileFn = activations.GetBiasTileForConfig[float32](p.activation)
		if meta != nil {
			rt.actMinChunk = meta.EffectiveMinParallelChunk()
		}
	}
	return rt, nil
}

// channelBiasAt returns (hasBias, biasVal) for output channel oc.
func (rt *convPostOpRuntime) channelBiasAt(oc int) (bool, float32) {
	if len(rt.bias) == 0 {
		return false, 0
	}
	if len(rt.bias) == 1 {
		return true, rt.bias[0]
	}
	return true, rt.bias[oc]
}

// rowBiasSliceForGroup returns the RowBias slice for group g (channels [g*outCPerGroup, (g+1)*outCPerGroup)).
func (rt *convPostOpRuntime) rowBiasSliceForGroup(g, outCPerGroup int) []float32 {
	if len(rt.bias) == 0 {
		return nil
	}
	if len(rt.bias) == 1 {
		return rt.bias
	}
	return rt.bias[g*outCPerGroup : (g+1)*outCPerGroup]
}

// matmulEpilogueForBG builds a shared matmul.Epilogue[float32] for a single NCHW (batch, group)
// output matrix of shape [outCPerGroup, outHW].
func (rt *convPostOpRuntime) matmulEpilogueForBG(g, outCPerGroup, outBase, outGroupStride int) matmul.Epilogue[float32] {
	if !rt.hasAny {
		return matmul.Epilogue[float32]{}
	}
	var resSlice []float32
	if len(rt.residual) > 0 {
		resSlice = rt.residual[outBase : outBase+outGroupStride]
	}
	return matmul.Epilogue[float32]{
		RowBias:                    rt.rowBiasSliceForGroup(g, outCPerGroup),
		Residual:                   resSlice,
		Activation:                 rt.actFn,
		RowPostOp:                  rt.rowPostOpFn,
		HasClamp:                   rt.hasClamp,
		ClampMin:                   rt.clampMin,
		ClampMax:                   rt.clampMax,
		ActivationMinParallelChunk: rt.actMinChunk,
	}
}

// matmulEpilogueForSpatial1x1 builds a shared matmul.Epilogue[float32] for outHW == 1 spatial 1x1 conv
// where output has shape [B, outC] (so channel bias is per-column Epilogue.Bias).
func (rt *convPostOpRuntime) matmulEpilogueForSpatial1x1(outC int) matmul.Epilogue[float32] {
	if !rt.hasAny {
		return matmul.Epilogue[float32]{}
	}
	ep := matmul.Epilogue[float32]{
		Residual:                   rt.residual,
		Activation:                 rt.actFn,
		RowPostOp:                  rt.rowPostOpFn,
		BiasTileActivation:         rt.biasTileFn,
		HasClamp:                   rt.hasClamp,
		ClampMin:                   rt.clampMin,
		ClampMax:                   rt.clampMax,
		ActivationMinParallelChunk: rt.actMinChunk,
	}
	if len(rt.bias) == outC {
		ep.Bias = rt.bias
	} else if len(rt.bias) == 1 {
		ep.RowBias = rt.bias
	}
	return ep
}

// applyConvPostOpNCHWFloat32 applies the fused post-op across a full NCHW/NCW output tensor
// [B, outC, outHW] using the shared matmul.ApplyEpilogue helper.
func applyConvPostOpNCHWFloat32(
	backend *gobackend.Backend,
	outFlat []float32,
	B, outC, outHW int,
	rt *convPostOpRuntime,
) {
	if !rt.hasAny || B == 0 || outC == 0 || outHW == 0 {
		return
	}
	ep := matmul.Epilogue[float32]{
		RowBias:                    rt.bias,
		Residual:                   rt.residual,
		Activation:                 rt.actFn,
		RowPostOp:                  rt.rowPostOpFn,
		HasClamp:                   rt.hasClamp,
		ClampMin:                   rt.clampMin,
		ClampMax:                   rt.clampMax,
		ActivationMinParallelChunk: rt.actMinChunk,
	}
	matmul.ApplyEpilogue(backend, outFlat, B, outC, outHW, ep)
}
