// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func init() {
	gobackend.RegisterFusedLinearAttention.Register(FusedLinearAttention, gobackend.PriorityGeneric)
	gobackend.MultiOutputsNodeExecutors[compute.OpTypeFusedLinearAttention] = execFusedLinearAttention
}

const (
	// linearAttnSeqBlock bounds per-worker scratch memory for long sequences while running
	// typical prefill/embedding sequences (<= 256 tokens) in a single block with zero state spills.
	linearAttnSeqBlock = 256

	// linearAttnLazyScaleMin and linearAttnLazyScaleMax keep the lazy cumulative state scale
	// well within normal float32 range ([1e-6, 1e6]) to avoid any subnormal or overflow risk.
	linearAttnLazyScaleMin = float32(1e-6)
	linearAttnLazyScaleMax = float32(1e6)
)

// Vector preprocessing hooks, upgraded to portable SIMD in linear_attention_simd.go.
var (
	l2NormScaleFloat32Fn        = l2NormScaleFloat32Scalar
	scaleFloat32Fn              = scaleFloat32Scalar
	l2NormScaleFloat64Fn        = l2NormScaleFloat64Scalar
	scaleFloat64Fn              = scaleFloat64Scalar
	linearAttnF64TileFn         = linearAttnScalarTileFloat64Generic
	linearAttnF64ChanFn         = linearAttnChannelTileFloat64Generic
	linearAttnDecode1DirectF32Fn = linearAttnDecode1DirectF32Scalar
)

type nodeFusedLinearAttention struct {
	axesLayout       compute.AttentionAxesLayout
	logDecayIdx      int // -1 if nil
	betaIdx          int // -1 if nil
	initStateIdx     int // -1 if nil
	channelDecay     bool
	useQKL2Norm      bool
	queryScale       float64
	tiledKVHeads     bool
	returnFinalState bool
	quantizedMatmuls bool
}

func (d *nodeFusedLinearAttention) EqualNodeData(other gobackend.NodeDataComparable) bool {
	o := other.(*nodeFusedLinearAttention)
	return d.axesLayout == o.axesLayout &&
		d.logDecayIdx == o.logDecayIdx &&
		d.betaIdx == o.betaIdx &&
		d.initStateIdx == o.initStateIdx &&
		d.channelDecay == o.channelDecay &&
		d.useQKL2Norm == o.useQKL2Norm &&
		d.queryScale == o.queryScale &&
		d.tiledKVHeads == o.tiledKVHeads &&
		d.returnFinalState == o.returnFinalState &&
		d.quantizedMatmuls == o.quantizedMatmuls
}

// FusedLinearAttention builds a fused linear-attention / gated delta-rule node in gobackend.
func FusedLinearAttention(
	f *gobackend.Function,
	query, key, value compute.Value,
	axesLayout compute.AttentionAxesLayout,
	options *compute.FusedLinearAttentionConfig,
) (output, finalState compute.Value, err error) {
	var cfg compute.FusedLinearAttentionConfig
	if options != nil {
		cfg = *options
	}

	values := []compute.Value{query, key, value}
	data := &nodeFusedLinearAttention{
		axesLayout:       axesLayout,
		logDecayIdx:      -1,
		betaIdx:          -1,
		initStateIdx:     -1,
		useQKL2Norm:      cfg.UseQKL2Norm,
		queryScale:       cfg.QueryScale,
		tiledKVHeads:     cfg.TiledKVHeads,
		returnFinalState: cfg.ReturnFinalState,
		quantizedMatmuls: cfg.QuantizedMatmuls,
	}
	if cfg.LogDecay != nil {
		data.logDecayIdx = len(values)
		values = append(values, cfg.LogDecay)
	}
	if cfg.Beta != nil {
		data.betaIdx = len(values)
		values = append(values, cfg.Beta)
	}
	if cfg.InitialState != nil {
		data.initStateIdx = len(values)
		values = append(values, cfg.InitialState)
	}

	inputs, err := f.VerifyAndCastValues("FusedLinearAttention", values...)
	if err != nil {
		return nil, nil, err
	}

	var logDecayShape, betaShape, initStateShape shapes.Shape
	if data.logDecayIdx >= 0 {
		logDecayShape = inputs[data.logDecayIdx].Shape
		data.channelDecay = logDecayShape.Rank() == 4
	}
	if data.betaIdx >= 0 {
		betaShape = inputs[data.betaIdx].Shape
	}
	if data.initStateIdx >= 0 {
		initStateShape = inputs[data.initStateIdx].Shape
	}

	outShape, finalStateShape, err := shapeinference.FusedLinearAttention(
		inputs[0].Shape, inputs[1].Shape, inputs[2].Shape,
		axesLayout, logDecayShape, betaShape, initStateShape, cfg.ReturnFinalState,
	)
	if err != nil {
		return nil, nil, err
	}

	outShapes := []shapes.Shape{outShape}
	if cfg.ReturnFinalState {
		outShapes = append(outShapes, finalStateShape)
	}
	node := f.NewMultiOutputsNode(compute.OpTypeFusedLinearAttention, outShapes, inputs...)
	node.Data = data
	output = node.MultiOutputsNodes[0]
	if cfg.ReturnFinalState {
		finalState = node.MultiOutputsNodes[1]
	}
	return output, finalState, nil
}

// ============================================================================
// Per-worker pooled scratch buffers
// ============================================================================

type linearAttnF32Scratch struct {
	qBlock    []float32 // [blockLen * headKDim]
	kBlock    []float32 // [blockLen * headKDim]
	decBlock  []float32 // [blockLen * headKDim] (channel decay only)
	kdBlock   []float32 // [blockLen * headKDim] (channel decay + beta only)
	vTile     []float32 // [blockLen * maxTileV]
	outTile   []float32 // [blockLen * maxTileV]
	stateTile []float32 // [headKDim * maxTileV]
	fullState []float32 // [headKDim * headVDim] (only when seqLen > linearAttnSeqBlock)
	alpha     []float32 // [blockLen]
	scale     []float32 // [blockLen]
	rescale   []float32 // [blockLen]
	beta      []float32 // [blockLen] (channel decay + beta)
	action    []uint8   // [blockLen]
}

var linearAttnF32ScratchPool = sync.Pool{
	New: func() any { return &linearAttnF32Scratch{} },
}

func growF32(s []float32, n int) []float32 {
	if cap(s) < n {
		return make([]float32, n)
	}
	return s[:n]
}

func growU8(s []uint8, n int) []uint8 {
	if cap(s) < n {
		return make([]uint8, n)
	}
	return s[:n]
}

type linearAttnF64Scratch struct {
	qBlock    []float64
	kBlock    []float64
	decBlock  []float64
	kdBlock   []float64
	vTile     []float64
	outTile   []float64
	stateTile []float64
	fullState []float64
	alpha     []float64
	scale     []float64
	rescale   []float64
	beta      []float64
	action    []uint8
}

var linearAttnF64ScratchPool = sync.Pool{
	New: func() any { return &linearAttnF64Scratch{} },
}

func growF64(s []float64, n int) []float64 {
	if cap(s) < n {
		return make([]float64, n)
	}
	return s[:n]
}

// ============================================================================
// Typed buffer read/write helpers (eliminating inner-loop dtype switches)
// ============================================================================

func readFloatAt(buf *gobackend.Buffer, idx int) float64 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return float64(buf.Flat.([]float32)[idx])
	case dtypes.Float64:
		return buf.Flat.([]float64)[idx]
	case dtypes.Float16:
		return float64(buf.Flat.([]float16.Float16)[idx].Float32())
	case dtypes.BFloat16:
		return float64(buf.Flat.([]bfloat16.BFloat16)[idx].Float32())
	default:
		return 0
	}
}

func readFloat32At(buf *gobackend.Buffer, idx int) float32 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return buf.Flat.([]float32)[idx]
	case dtypes.Float64:
		return float32(buf.Flat.([]float64)[idx])
	case dtypes.Float16:
		return buf.Flat.([]float16.Float16)[idx].Float32()
	case dtypes.BFloat16:
		return buf.Flat.([]bfloat16.BFloat16)[idx].Float32()
	default:
		return 0
	}
}

func copyBufSliceToF32(dst []float32, buf *gobackend.Buffer, off, n int, conv gobackend.HalfSliceConverters) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		copy(dst[:n], buf.Flat.([]float32)[off:off+n])
	case dtypes.BFloat16:
		conv.BFloat16ToFloat32(dst[:n], buf.Flat.([]bfloat16.BFloat16)[off:off+n])
	case dtypes.Float16:
		conv.Float16ToFloat32(dst[:n], buf.Flat.([]float16.Float16)[off:off+n])
	case dtypes.Float64:
		src := buf.Flat.([]float64)[off : off+n]
		for i := range n {
			dst[i] = float32(src[i])
		}
	}
}

func copyF32ToBufSlice(buf *gobackend.Buffer, off int, src []float32, n int, conv gobackend.HalfSliceConverters) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		copy(buf.Flat.([]float32)[off:off+n], src[:n])
	case dtypes.BFloat16:
		conv.Float32ToBFloat16(buf.Flat.([]bfloat16.BFloat16)[off:off+n], src[:n])
	case dtypes.Float16:
		conv.Float32ToFloat16(buf.Flat.([]float16.Float16)[off:off+n], src[:n])
	}
}

func copyBufSliceToF64(dst []float64, buf *gobackend.Buffer, off, n int) {
	switch buf.RawShape.DType {
	case dtypes.Float64:
		copy(dst[:n], buf.Flat.([]float64)[off:off+n])
	case dtypes.Float32:
		src := buf.Flat.([]float32)[off : off+n]
		for i := range n {
			dst[i] = float64(src[i])
		}
	case dtypes.BFloat16:
		src := buf.Flat.([]bfloat16.BFloat16)[off : off+n]
		for i := range n {
			dst[i] = float64(src[i].Float32())
		}
	case dtypes.Float16:
		src := buf.Flat.([]float16.Float16)[off : off+n]
		for i := range n {
			dst[i] = float64(src[i].Float32())
		}
	}
}

// ============================================================================
// Scalar preprocessing helpers (overridden by SIMD in linear_attention_simd.go)
// ============================================================================

func l2NormScaleFloat32Scalar(x []float32, scale float32) {
	var sq float32
	for _, v := range x {
		sq += v * v
	}
	inv := scale / float32(math.Sqrt(float64(sq)+1e-6))
	for i := range x {
		x[i] *= inv
	}
}

func scaleFloat32Scalar(x []float32, scale float32) {
	for i := range x {
		x[i] *= scale
	}
}

func l2NormScaleFloat64Scalar(x []float64, scale float64) {
	var sq float64
	for _, v := range x {
		sq += v * v
	}
	inv := scale / math.Sqrt(sq+1e-6)
	for i := range x {
		x[i] *= inv
	}
}

func scaleFloat64Scalar(x []float64, scale float64) {
	for i := range x {
		x[i] *= scale
	}
}

// ============================================================================
// Generic column-tiled recurrence kernels (used when no arch/SIMD kernel runs)
// ============================================================================

// LinearAttnScalarTileFloat32NoSIMD is the reference scalar column-tiled recurrence kernel
// for scalar/no decay using lazy scaling. Exported for architecture unit tests.
func LinearAttnScalarTileFloat32NoSIMD(
	state, q, k, v, out []float32,
	alpha, scale, rescale []float32,
	action []uint8,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	var kvStack [64]float32
	var oStack [64]float32
	var kvMem, oVec []float32
	if tileV <= len(kvStack) {
		kvMem = kvStack[:tileV]
		oVec = oStack[:tileV]
	} else {
		kvMem = make([]float32, tileV)
		oVec = make([]float32, tileV)
	}

	for t := range seqLen {
		switch action[t] {
		case 1:
			rf := rescale[t]
			for idx := range headKDim * tileV {
				state[idx] *= rf
			}
		case 2:
			clear(state[:headKDim*tileV])
		}

		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]
		a := alpha[t]
		sc := scale[t]

		if hasBeta {
			clear(kvMem)
			for i := range headKDim {
				ki := kRow[i]
				sRow := state[i*tileV : (i+1)*tileV]
				for j := range tileV {
					kvMem[j] += ki * sRow[j]
				}
			}
			for j := range tileV {
				kvMem[j] = (vRow[j] - a*kvMem[j]) * sc
			}
		} else {
			for j := range tileV {
				kvMem[j] = vRow[j] * sc
			}
		}

		clear(oVec)
		for i := range headKDim {
			ki := kRow[i]
			qi := qRow[i]
			sRow := state[i*tileV : (i+1)*tileV]
			for j := range tileV {
				s := sRow[j] + ki*kvMem[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		for j := range tileV {
			oRow[j] = a * oVec[j]
		}
	}
}

// LinearAttnChannelTileFloat32NoSIMD is the reference scalar column-tiled recurrence kernel
// for channel-wise decay (GLA/KDA). Exported for architecture unit tests.
func LinearAttnChannelTileFloat32NoSIMD(
	state, q, k, dec, kd, v, out, beta []float32,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	var kvStack [64]float32
	var oStack [64]float32
	var kvMem, oVec []float32
	if tileV <= len(kvStack) {
		kvMem = kvStack[:tileV]
		oVec = oStack[:tileV]
	} else {
		kvMem = make([]float32, tileV)
		oVec = make([]float32, tileV)
	}

	for t := range seqLen {
		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		decRow := dec[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]

		var upd []float32
		if hasBeta {
			kdRow := kd[t*headKDim : (t+1)*headKDim]
			bVal := beta[t]
			clear(kvMem)
			for i := range headKDim {
				kdi := kdRow[i]
				sRow := state[i*tileV : (i+1)*tileV]
				for j := range tileV {
					kvMem[j] += kdi * sRow[j]
				}
			}
			for j := range tileV {
				kvMem[j] = (vRow[j] - kvMem[j]) * bVal
			}
			upd = kvMem
		} else {
			upd = vRow
		}

		clear(oVec)
		for i := range headKDim {
			di := decRow[i]
			ki := kRow[i]
			qi := qRow[i]
			sRow := state[i*tileV : (i+1)*tileV]
			for j := range tileV {
				s := sRow[j]*di + ki*upd[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		copy(oRow, oVec)
	}
}

func linearAttnScalarTileFloat64Generic(
	state, q, k, v, out []float64,
	alpha, scale, rescale []float64,
	action []uint8,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	var kvStack [32]float64
	var oStack [32]float64
	var kvMem, oVec []float64
	if tileV <= len(kvStack) {
		kvMem = kvStack[:tileV]
		oVec = oStack[:tileV]
	} else {
		kvMem = make([]float64, tileV)
		oVec = make([]float64, tileV)
	}

	for t := range seqLen {
		switch action[t] {
		case 1:
			rf := rescale[t]
			for idx := range headKDim * tileV {
				state[idx] *= rf
			}
		case 2:
			clear(state[:headKDim*tileV])
		}

		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]
		a := alpha[t]
		sc := scale[t]

		if hasBeta {
			clear(kvMem)
			for i := range headKDim {
				ki := kRow[i]
				sRow := state[i*tileV : (i+1)*tileV]
				for j := range tileV {
					kvMem[j] += ki * sRow[j]
				}
			}
			for j := range tileV {
				kvMem[j] = (vRow[j] - a*kvMem[j]) * sc
			}
		} else {
			for j := range tileV {
				kvMem[j] = vRow[j] * sc
			}
		}

		clear(oVec)
		for i := range headKDim {
			ki := kRow[i]
			qi := qRow[i]
			sRow := state[i*tileV : (i+1)*tileV]
			for j := range tileV {
				s := sRow[j] + ki*kvMem[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		for j := range tileV {
			oRow[j] = a * oVec[j]
		}
	}
}

func linearAttnChannelTileFloat64Generic(
	state, q, k, dec, kd, v, out, beta []float64,
	seqLen, headKDim, tileV int,
	hasBeta bool,
) {
	var kvStack [32]float64
	var oStack [32]float64
	var kvMem, oVec []float64
	if tileV <= len(kvStack) {
		kvMem = kvStack[:tileV]
		oVec = oStack[:tileV]
	} else {
		kvMem = make([]float64, tileV)
		oVec = make([]float64, tileV)
	}

	for t := range seqLen {
		qRow := q[t*headKDim : (t+1)*headKDim]
		kRow := k[t*headKDim : (t+1)*headKDim]
		decRow := dec[t*headKDim : (t+1)*headKDim]
		vRow := v[t*tileV : (t+1)*tileV]
		oRow := out[t*tileV : (t+1)*tileV]

		var upd []float64
		if hasBeta {
			kdRow := kd[t*headKDim : (t+1)*headKDim]
			bVal := beta[t]
			clear(kvMem)
			for i := range headKDim {
				kdi := kdRow[i]
				sRow := state[i*tileV : (i+1)*tileV]
				for j := range tileV {
					kvMem[j] += kdi * sRow[j]
				}
			}
			for j := range tileV {
				kvMem[j] = (vRow[j] - kvMem[j]) * bVal
			}
			upd = kvMem
		} else {
			upd = vRow
		}

		clear(oVec)
		for i := range headKDim {
			di := decRow[i]
			ki := kRow[i]
			qi := qRow[i]
			sRow := state[i*tileV : (i+1)*tileV]
			for j := range tileV {
				s := sRow[j]*di + ki*upd[j]
				sRow[j] = s
				oVec[j] += qi * s
			}
		}
		copy(oRow, oVec)
	}
}

// ============================================================================
// Schedule & Input Block Preparation Helpers
// ============================================================================

// prepareQKBlockF32 loads, converts to float32, L2-normalizes (optional), and scales Q/K
// for sequence range [tStart, tStart+blockLen) of key head (b, hk).
func prepareQKBlockF32(
	qDst, kDst []float32,
	qBuf, kBuf *gobackend.Buffer,
	b, hk, seqLen, tStart, blockLen, numKHeads, headKDim int,
	isBSHD, useQKL2Norm bool,
	scaleF32 float32,
	conv gobackend.HalfSliceConverters,
) {
	if isBSHD {
		stride := numKHeads * headKDim
		base := ((b*seqLen+tStart)*numKHeads + hk) * headKDim
		for t := range blockLen {
			off := base + t*stride
			dstOff := t * headKDim
			copyBufSliceToF32(qDst[dstOff:], qBuf, off, headKDim, conv)
			copyBufSliceToF32(kDst[dstOff:], kBuf, off, headKDim, conv)
		}
	} else {
		base := ((b*numKHeads+hk)*seqLen + tStart) * headKDim
		n := blockLen * headKDim
		copyBufSliceToF32(qDst, qBuf, base, n, conv)
		copyBufSliceToF32(kDst, kBuf, base, n, conv)
	}

	if useQKL2Norm {
		for t := range blockLen {
			off := t * headKDim
			l2NormScaleFloat32Fn(qDst[off:off+headKDim], scaleF32)
			l2NormScaleFloat32Fn(kDst[off:off+headKDim], 1.0)
		}
	} else if scaleF32 != 1.0 {
		scaleFloat32Fn(qDst[:blockLen*headKDim], scaleF32)
	}
}

// buildScalarScheduleF32 precomputes the lazy-scale schedule (alpha, scale, rescale, action)
// for steps [tStart, tStart+blockLen) of value head (b, h), returning the ending alpha.
func buildScalarScheduleF32(
	alphaOut, scaleOut, rescaleOut []float32,
	actionOut []uint8,
	gBuf, betaBuf *gobackend.Buffer,
	b, h, seqLen, tStart, blockLen, numVHeads int,
	isBSHD bool,
	alphaIn float32,
	stateIsZero bool,
) float32 {
	alpha := alphaIn
	var gbBase, gbStride int
	if isBSHD {
		gbBase = (b*seqLen+tStart)*numVHeads + h
		gbStride = numVHeads
	} else {
		gbBase = (b*numVHeads+h)*seqLen + tStart
		gbStride = 1
	}

	hasG := gBuf != nil
	hasBeta := betaBuf != nil
	zeroState := stateIsZero

	for t := range blockLen {
		gbOff := gbBase + t*gbStride
		var act uint8
		var rf float32 = 1.0

		if hasG {
			dec := float32(math.Exp(float64(readFloat32At(gBuf, gbOff))))
			if zeroState {
				// State is still identically zero: skip multiplying by dec and keep alpha=1.
				alpha = 1.0
			} else {
				alphaNext := alpha * dec
				if alphaNext >= linearAttnLazyScaleMin && alphaNext <= linearAttnLazyScaleMax {
					alpha = alphaNext
				} else if dec == 0 || (alphaNext == 0 && !math.IsNaN(float64(dec))) {
					act = 2
					rf = 0
					alpha = 1.0
				} else {
					act = 1
					rf = alphaNext
					alpha = 1.0
				}
			}
		}

		actionOut[t] = act
		rescaleOut[t] = rf
		alphaOut[t] = alpha
		if hasBeta {
			scaleOut[t] = readFloat32At(betaBuf, gbOff) / alpha
		} else {
			scaleOut[t] = 1.0 / alpha
		}
		zeroState = false
	}
	return alpha
}

func buildChannelBlockF32(
	decDst, kdDst, betaDst []float32,
	kBlock []float32,
	gBuf, betaBuf *gobackend.Buffer,
	b, h, seqLen, tStart, blockLen, numVHeads, headKDim int,
	isBSHD bool,
	conv gobackend.HalfSliceConverters,
) {
	var gbBase, gbStride int
	if isBSHD {
		gbBase = (b*seqLen+tStart)*numVHeads + h
		gbStride = numVHeads
	} else {
		gbBase = (b*numVHeads+h)*seqLen + tStart
		gbStride = 1
	}

	hasBeta := betaBuf != nil
	if isBSHD {
		for t := range blockLen {
			gbOff := gbBase + t*gbStride
			dstOff := t * headKDim
			copyBufSliceToF32(decDst[dstOff:], gBuf, gbOff*headKDim, headKDim, conv)
			if hasBeta {
				betaDst[t] = readFloat32At(betaBuf, gbOff)
			}
		}
	} else {
		copyBufSliceToF32(decDst, gBuf, gbBase*headKDim, blockLen*headKDim, conv)
		if hasBeta {
			copyBufSliceToF32(betaDst, betaBuf, gbBase, blockLen, conv)
		}
	}

	n := blockLen * headKDim
	if hasBeta {
		for idx := range n {
			d := float32(math.Exp(float64(decDst[idx])))
			decDst[idx] = d
			kdDst[idx] = kBlock[idx] * d
		}
	} else {
		for idx := range n {
			decDst[idx] = float32(math.Exp(float64(decDst[idx])))
		}
	}
}

func unpackVTileF32(
	vTile []float32,
	vBuf *gobackend.Buffer,
	b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV int,
	isBSHD bool,
	conv gobackend.HalfSliceConverters,
) {
	var base, stride int
	if isBSHD {
		base = ((b*seqLen+tStart)*numVHeads+h)*headVDim + j0
		stride = numVHeads * headVDim
	} else {
		base = ((b*numVHeads+h)*seqLen+tStart)*headVDim + j0
		stride = headVDim
	}

	pad := tileV - validV
	if vBuf.RawShape.DType == dtypes.Float32 {
		vFlat := vBuf.Flat.([]float32)
		for t := range blockLen {
			dst := vTile[t*tileV : (t+1)*tileV]
			srcOff := base + t*stride
			copy(dst[:validV], vFlat[srcOff:srcOff+validV])
			if pad > 0 {
				clear(dst[validV:])
			}
		}
		return
	}
	for t := range blockLen {
		dst := vTile[t*tileV : (t+1)*tileV]
		copyBufSliceToF32(dst, vBuf, base+t*stride, validV, conv)
		if pad > 0 {
			clear(dst[validV:])
		}
	}
}

func packOutTileF32(
	outBuf *gobackend.Buffer,
	outTile []float32,
	b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV int,
	isBSHD bool,
	conv gobackend.HalfSliceConverters,
) {
	var base, stride int
	if isBSHD {
		base = ((b*seqLen+tStart)*numVHeads+h)*headVDim + j0
		stride = numVHeads * headVDim
	} else {
		base = ((b*numVHeads+h)*seqLen+tStart)*headVDim + j0
		stride = headVDim
	}

	if outBuf.RawShape.DType == dtypes.Float32 {
		outFlat := outBuf.Flat.([]float32)
		for t := range blockLen {
			src := outTile[t*tileV : t*tileV+validV]
			dstOff := base + t*stride
			copy(outFlat[dstOff:dstOff+validV], src)
		}
		return
	}
	for t := range blockLen {
		src := outTile[t*tileV : t*tileV+validV]
		copyF32ToBufSlice(outBuf, base+t*stride, src, validV, conv)
	}
}

func loadStateTileF32(
	stateTile []float32,
	srcBuf *gobackend.Buffer,
	srcSlice []float32,
	b, h, numVHeads, headKDim, headVDim, j0, validV, tileV int,
	conv gobackend.HalfSliceConverters,
) {
	pad := tileV - validV
	if srcSlice != nil {
		for i := range headKDim {
			dst := stateTile[i*tileV : (i+1)*tileV]
			off := i*headVDim + j0
			copy(dst[:validV], srcSlice[off:off+validV])
			if pad > 0 {
				clear(dst[validV:])
			}
		}
		return
	}
	if srcBuf != nil {
		base := (b*numVHeads+h)*headKDim*headVDim + j0
		for i := range headKDim {
			dst := stateTile[i*tileV : (i+1)*tileV]
			copyBufSliceToF32(dst, srcBuf, base+i*headVDim, validV, conv)
			if pad > 0 {
				clear(dst[validV:])
			}
		}
		return
	}
	clear(stateTile[:headKDim*tileV])
}

func storeStateTileF32(
	dstSlice []float32,
	stateTile []float32,
	headKDim, headVDim, j0, validV, tileV int,
	finalAlpha float32,
) {
	if finalAlpha == 1.0 {
		for i := range headKDim {
			src := stateTile[i*tileV : i*tileV+validV]
			off := i*headVDim + j0
			copy(dstSlice[off:off+validV], src)
		}
		return
	}
	for i := range headKDim {
		src := stateTile[i*tileV : i*tileV+validV]
		off := i*headVDim + j0
		dst := dstSlice[off : off+validV]
		for j := range validV {
			dst[j] = src[j] * finalAlpha
		}
	}
}

// ============================================================================
// Float64 helpers
// ============================================================================

func prepareQKBlockF64(
	qDst, kDst []float64,
	qBuf, kBuf *gobackend.Buffer,
	b, hk, seqLen, tStart, blockLen, numKHeads, headKDim int,
	isBSHD, useQKL2Norm bool,
	scale float64,
) {
	if isBSHD {
		stride := numKHeads * headKDim
		base := ((b*seqLen+tStart)*numKHeads + hk) * headKDim
		for t := range blockLen {
			off := base + t*stride
			dstOff := t * headKDim
			copyBufSliceToF64(qDst[dstOff:], qBuf, off, headKDim)
			copyBufSliceToF64(kDst[dstOff:], kBuf, off, headKDim)
		}
	} else {
		base := ((b*numKHeads+hk)*seqLen + tStart) * headKDim
		n := blockLen * headKDim
		copyBufSliceToF64(qDst, qBuf, base, n)
		copyBufSliceToF64(kDst, kBuf, base, n)
	}

	if useQKL2Norm {
		for t := range blockLen {
			off := t * headKDim
			l2NormScaleFloat64Fn(qDst[off:off+headKDim], scale)
			l2NormScaleFloat64Fn(kDst[off:off+headKDim], 1.0)
		}
	} else if scale != 1.0 {
		scaleFloat64Fn(qDst[:blockLen*headKDim], scale)
	}
}

func buildScalarScheduleF64(
	alphaOut, scaleOut, rescaleOut []float64,
	actionOut []uint8,
	gBuf, betaBuf *gobackend.Buffer,
	b, h, seqLen, tStart, blockLen, numVHeads int,
	isBSHD bool,
	alphaIn float64,
	stateIsZero bool,
) float64 {
	alpha := alphaIn
	var gbBase, gbStride int
	if isBSHD {
		gbBase = (b*seqLen+tStart)*numVHeads + h
		gbStride = numVHeads
	} else {
		gbBase = (b*numVHeads+h)*seqLen + tStart
		gbStride = 1
	}

	hasG := gBuf != nil
	hasBeta := betaBuf != nil
	zeroState := stateIsZero

	for t := range blockLen {
		gbOff := gbBase + t*gbStride
		var act uint8
		var rf float64 = 1.0

		if hasG {
			dec := math.Exp(readFloatAt(gBuf, gbOff))
			if zeroState {
				alpha = 1.0
			} else {
				alphaNext := alpha * dec
				if alphaNext >= 1e-100 && alphaNext <= 1e100 {
					alpha = alphaNext
				} else if dec == 0 || (alphaNext == 0 && !math.IsNaN(dec)) {
					act = 2
					rf = 0
					alpha = 1.0
				} else {
					act = 1
					rf = alphaNext
					alpha = 1.0
				}
			}
		}

		actionOut[t] = act
		rescaleOut[t] = rf
		alphaOut[t] = alpha
		if hasBeta {
			scaleOut[t] = readFloatAt(betaBuf, gbOff) / alpha
		} else {
			scaleOut[t] = 1.0 / alpha
		}
		zeroState = false
	}
	return alpha
}

func buildChannelBlockF64(
	decDst, kdDst, betaDst []float64,
	kBlock []float64,
	gBuf, betaBuf *gobackend.Buffer,
	b, h, seqLen, tStart, blockLen, numVHeads, headKDim int,
	isBSHD bool,
) {
	var gbBase, gbStride int
	if isBSHD {
		gbBase = (b*seqLen+tStart)*numVHeads + h
		gbStride = numVHeads
	} else {
		gbBase = (b*numVHeads+h)*seqLen + tStart
		gbStride = 1
	}

	hasBeta := betaBuf != nil
	if isBSHD {
		for t := range blockLen {
			gbOff := gbBase + t*gbStride
			dstOff := t * headKDim
			copyBufSliceToF64(decDst[dstOff:], gBuf, gbOff*headKDim, headKDim)
			if hasBeta {
				betaDst[t] = readFloatAt(betaBuf, gbOff)
			}
		}
	} else {
		copyBufSliceToF64(decDst, gBuf, gbBase*headKDim, blockLen*headKDim)
		if hasBeta {
			copyBufSliceToF64(betaDst, betaBuf, gbBase, blockLen)
		}
	}

	n := blockLen * headKDim
	if hasBeta {
		for idx := range n {
			d := math.Exp(decDst[idx])
			decDst[idx] = d
			kdDst[idx] = kBlock[idx] * d
		}
	} else {
		for idx := range n {
			decDst[idx] = math.Exp(decDst[idx])
		}
	}
}

// ============================================================================
// Main Executor
// ============================================================================

func execFusedLinearAttention(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) ([]*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedLinearAttention)
	qBuf, kBuf, vBuf := inputs[0], inputs[1], inputs[2]
	dt := qBuf.RawShape.DType
	if dt != dtypes.Float32 && dt != dtypes.Float64 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedLinearAttention: unsupported dtype %s", dt)
	}

	seqAxis := data.axesLayout.SeqAxis()
	headsAxis := data.axesLayout.HeadsAxis()

	batchSize := qBuf.RawShape.Dimensions[0]
	seqLen := qBuf.RawShape.Dimensions[seqAxis]
	numKHeads := qBuf.RawShape.Dimensions[headsAxis]
	headKDim := qBuf.RawShape.Dimensions[3]
	numVHeads := vBuf.RawShape.Dimensions[headsAxis]
	headVDim := vBuf.RawShape.Dimensions[3]

	outShape := vBuf.RawShape.Clone()
	outBuf, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}

	var gBuf, betaBuf, initStateBuf *gobackend.Buffer
	if data.logDecayIdx >= 0 {
		gBuf = inputs[data.logDecayIdx]
	}
	if data.betaIdx >= 0 {
		betaBuf = inputs[data.betaIdx]
	}
	if data.initStateIdx >= 0 {
		initStateBuf = inputs[data.initStateIdx]
	}

	var stateBuf *gobackend.Buffer
	if data.returnFinalState {
		stateDType := dtypes.Float32
		if dt == dtypes.Float64 {
			stateDType = dtypes.Float64
		}
		// Reuse donated/owned initial state buffer in-place when dtype matches, eliminating
		// a 2 MiB+ allocation per layer on autoregressive decode steps.
		if initStateBuf != nil && inputsOwned[data.initStateIdx] && initStateBuf.RawShape.DType == stateDType {
			stateBuf = initStateBuf
			inputs[data.initStateIdx] = nil
		} else {
			stateBuf, err = backend.GetBuffer(shapes.Make(stateDType, batchSize, numVHeads, headKDim, headVDim))
			if err != nil {
				backend.PutBuffer(outBuf)
				return nil, err
			}
		}
	}

	// Zero-size early exit (e.g. dynamic seqLen == 0 or batchSize == 0).
	if batchSize == 0 || seqLen == 0 || numVHeads == 0 || headKDim == 0 || headVDim == 0 {
		if stateBuf != nil {
			n := stateBuf.RawShape.Size()
			if initStateBuf != nil && initStateBuf != stateBuf && n > 0 {
				if dt == dtypes.Float64 {
					copyBufSliceToF64(stateBuf.Flat.([]float64), initStateBuf, 0, n)
				} else {
					copyBufSliceToF32(stateBuf.Flat.([]float32), initStateBuf, 0, n, gobackend.ActiveHalfSliceConverters())
				}
			} else if initStateBuf == nil && n > 0 {
				if dt == dtypes.Float64 {
					clear(stateBuf.Flat.([]float64))
				} else {
					clear(stateBuf.Flat.([]float32))
				}
			}
			return []*gobackend.Buffer{outBuf, stateBuf}, nil
		}
		return []*gobackend.Buffer{outBuf}, nil
	}

	scale := data.queryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	} else if scale < 0 {
		scale = 1.0
	}

	isBSHD := data.axesLayout == compute.AttentionAxesLayoutBSHD
	headRepeat := numVHeads / numKHeads
	totalKGroups := batchSize * numKHeads
	totalHeads := batchSize * numVHeads
	hasBeta := betaBuf != nil

	effPar := 1
	if backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		effPar = backend.Scheduler.EffectiveParallelism()
	}
	// Group by (b, hk) whenever K-head groups already saturate available parallelism (or headRepeat == 1),
	// so Q/K conversion and L2 normalization are shared across all headRepeat V-heads.
	groupByKHead := headRepeat > 1 && (effPar <= 1 || totalKGroups >= effPar)

	if dt == dtypes.Float64 {
		execFusedLinearAttentionF64(
			backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf,
			batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat,
			totalKGroups, totalHeads, effPar, isBSHD, hasBeta, groupByKHead, scale,
		)
	} else if seqLen == 1 && !data.channelDecay && (initStateBuf == nil || initStateBuf.RawShape.DType == dtypes.Float32) {
		execFusedLinearAttentionDecode1F32(
			backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf,
			numKHeads, numVHeads, headKDim, headVDim, headRepeat,
			totalKGroups, totalHeads, hasBeta, groupByKHead, float32(scale),
		)
	} else if data.channelDecay || seqLen < linearAttnChunkMinSeqLen ||
		!execFusedLinearAttentionChunkedF32(
			backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf,
			batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat,
			totalKGroups, totalHeads, effPar, isBSHD, hasBeta, groupByKHead, float32(scale),
		) {
		execFusedLinearAttentionF32(
			backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf,
			batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat,
			totalKGroups, totalHeads, effPar, isBSHD, hasBeta, groupByKHead, float32(scale),
		)
	}

	if stateBuf != nil {
		return []*gobackend.Buffer{outBuf, stateBuf}, nil
	}
	return []*gobackend.Buffer{outBuf}, nil
}

// linearAttnDecode1DirectF32Scalar is the portable scalar reference for single-step (seqLen == 1)
// scalar-decay linear attention operating directly on srcState -> dstState with zero tile copies.
func linearAttnDecode1DirectF32Scalar(
	srcState, dstState, q, k, v, out []float32,
	headKDim, headVDim int,
	dec, beta float32,
	hasBeta bool,
) {
	if dec == 0 {
		srcState = nil
	}
	if srcState == nil {
		var qk float32
		for i := range headKDim {
			qk += q[i] * k[i]
		}
		for j := range headVDim {
			d := v[j]
			if hasBeta {
				d *= beta
			}
			out[j] = qk * d
			if dstState != nil {
				for i := range headKDim {
					dstState[i*headVDim+j] = k[i] * d
				}
			}
		}
		return
	}
	for j := range headVDim {
		d := v[j]
		if hasBeta {
			var kv float32
			for i := range headKDim {
				kv += k[i] * srcState[i*headVDim+j]
			}
			d = (d - dec*kv) * beta
		}
		var o float32
		for i := range headKDim {
			sNew := dec*srcState[i*headVDim+j] + k[i]*d
			if dstState != nil {
				dstState[i*headVDim+j] = sNew
			}
			o += q[i] * sNew
		}
		out[j] = o
	}
}

// execFusedLinearAttentionDecode1F32 executes single-step (seqLen == 1) scalar-decay linear
// attention directly on the Float32 state buffers without copying into/out of a scratch tile.
func execFusedLinearAttentionDecode1F32(
	backend *gobackend.Backend,
	data *nodeFusedLinearAttention,
	qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf *gobackend.Buffer,
	numKHeads, numVHeads, headKDim, headVDim, headRepeat int,
	totalKGroups, totalHeads int,
	hasBeta, groupByKHead bool,
	scaleF32 float32,
) {
	conv := gobackend.ActiveHalfSliceConverters()
	headStateSize := headKDim * headVDim

	var srcStateAll, dstStateAll []float32
	if initStateBuf != nil {
		srcStateAll = initStateBuf.Flat.([]float32)
	}
	if stateBuf != nil {
		dstStateAll = stateBuf.Flat.([]float32)
	}
	vF32All, vIsF32 := vBuf.Flat.([]float32)
	outF32All, outIsF32 := outBuf.Flat.([]float32)

	prepQK := func(b, hk int, qVec, kVec []float32) {
		off := (b*numKHeads + hk) * headKDim
		copyBufSliceToF32(qVec, qBuf, off, headKDim, conv)
		copyBufSliceToF32(kVec, kBuf, off, headKDim, conv)
		if data.useQKL2Norm {
			l2NormScaleFloat32Fn(qVec, scaleF32)
			l2NormScaleFloat32Fn(kVec, 1.0)
		} else if scaleF32 != 1.0 {
			scaleFloat32Fn(qVec, scaleF32)
		}
	}

	runHead := func(b, h int, qVec, kVec, vTmp, oTmp []float32) {
		bh := b*numVHeads + h
		vOff := bh * headVDim
		var vVec, oVec []float32
		if vIsF32 {
			vVec = vF32All[vOff : vOff+headVDim]
		} else {
			copyBufSliceToF32(vTmp, vBuf, vOff, headVDim, conv)
			vVec = vTmp
		}
		if outIsF32 {
			oVec = outF32All[vOff : vOff+headVDim]
		} else {
			oVec = oTmp
		}

		dec := float32(1.0)
		if gBuf != nil {
			dec = float32(math.Exp(readFloatAt(gBuf, bh)))
		}
		beta := float32(1.0)
		if hasBeta {
			beta = float32(readFloatAt(betaBuf, bh))
		}

		var srcS, dstS []float32
		sOff := bh * headStateSize
		if srcStateAll != nil {
			srcS = srcStateAll[sOff : sOff+headStateSize]
		}
		if dstStateAll != nil {
			dstS = dstStateAll[sOff : sOff+headStateSize]
		}

		linearAttnDecode1DirectF32Fn(srcS, dstS, qVec, kVec, vVec, oVec, headKDim, headVDim, dec, beta, hasBeta)

		if !outIsF32 {
			copyF32ToBufSlice(outBuf, vOff, oVec, headVDim, conv)
		}
	}

	allocVec := func(stack []float32, n int) []float32 {
		if n <= len(stack) {
			return stack[:n]
		}
		return make([]float32, n)
	}

	if groupByKHead {
		work := func(start, end int) {
			var qStack, kStack [256]float32
			var vStack, oStack [256]float32
			qVec := allocVec(qStack[:], headKDim)
			kVec := allocVec(kStack[:], headKDim)
			var vTmp, oTmp []float32
			if !vIsF32 {
				vTmp = allocVec(vStack[:], headVDim)
			}
			if !outIsF32 {
				oTmp = allocVec(oStack[:], headVDim)
			}
			for kg := start; kg < end; kg++ {
				b := kg / numKHeads
				hk := kg % numKHeads
				prepQK(b, hk, qVec, kVec)
				for r := range headRepeat {
					var h int
					if data.tiledKVHeads {
						h = r*numKHeads + hk
					} else {
						h = hk*headRepeat + r
					}
					runHead(b, h, qVec, kVec, vTmp, oTmp)
				}
			}
		}
		if backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalKGroups > 1 && totalHeads*headStateSize >= 8192 {
			// seqLen == 1 linear attention is DRAM-bound on the recurrent state read+write.
			maxWorkers := backend.DRAMWorkers(totalHeads * headStateSize * 8)
			backend.Scheduler.ParallelizeChunksUpTo(totalKGroups, 1, maxWorkers, work)
		} else {
			work(0, totalKGroups)
		}
		return
	}

	work := func(start, end int) {
		var qStack, kStack [256]float32
		var vStack, oStack [256]float32
		qVec := allocVec(qStack[:], headKDim)
		kVec := allocVec(kStack[:], headKDim)
		var vTmp, oTmp []float32
		if !vIsF32 {
			vTmp = allocVec(vStack[:], headVDim)
		}
		if !outIsF32 {
			oTmp = allocVec(oStack[:], headVDim)
		}
		prevB, prevHK := -1, -1
		for idx := start; idx < end; idx++ {
			b := idx / numVHeads
			h := idx % numVHeads
			var hk int
			if data.tiledKVHeads {
				hk = h % numKHeads
			} else {
				hk = h / headRepeat
			}
			if b != prevB || hk != prevHK {
				prepQK(b, hk, qVec, kVec)
				prevB, prevHK = b, hk
			}
			runHead(b, h, qVec, kVec, vTmp, oTmp)
		}
	}
	if backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalHeads > 1 && totalHeads*headStateSize >= 8192 {
		maxWorkers := backend.DRAMWorkers(totalHeads * headStateSize * 8)
		backend.Scheduler.ParallelizeChunksUpTo(totalHeads, 1, maxWorkers, work)
	} else {
		work(0, totalHeads)
	}
}

func execFusedLinearAttentionF32(
	backend *gobackend.Backend,
	data *nodeFusedLinearAttention,
	qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf *gobackend.Buffer,
	batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat int,
	totalKGroups, totalHeads, effPar int,
	isBSHD, hasBeta, groupByKHead bool,
	scaleF32 float32,
) {
	conv := gobackend.ActiveHalfSliceConverters()
	arch := gobackend.GetLinearAttentionArchKernels()

	prefTileV := arch.PreferredTileV
	smallTileV := arch.SmallTileV
	if prefTileV <= 0 {
		prefTileV = 16
	}
	maxTileV := prefTileV
	if headVDim < maxTileV {
		if smallTileV > 0 && headVDim <= smallTileV {
			maxTileV = smallTileV
		} else if arch.ScalarTile == nil && arch.ChannelTile == nil {
			maxTileV = headVDim
		}
	}

	multiBlock := seqLen > linearAttnSeqBlock
	maxBlockLen := min(seqLen, linearAttnSeqBlock)

	var stateOutFlat []float32
	if stateBuf != nil {
		stateOutFlat = stateBuf.Flat.([]float32)
	}

	// chooseTileV picks the column tile width for remaining columns remV.
	chooseTileV := func(remV int) (validV, tileV int) {
		if remV >= prefTileV {
			return prefTileV, prefTileV
		}
		if smallTileV > 0 && remV <= smallTileV {
			if arch.ScalarTile != nil || arch.ChannelTile != nil {
				return remV, smallTileV
			}
			return remV, remV
		}
		if arch.ScalarTile != nil || arch.ChannelTile != nil {
			return remV, prefTileV
		}
		return remV, remV
	}

	// runVHead processes a single V-head (b, h) using pre-prepared Q/K blocks when qkPrepared == true
	// (single-block fast path with groupByKHead), or preparing Q/K blocks per sequence block.
	runVHead := func(sc *linearAttnF32Scratch, b, h, hk int, qkPreloadedSingleBlock bool) {
		var fullState []float32
		if multiBlock {
			sc.fullState = growF32(sc.fullState, headKDim*headVDim)
			fullState = sc.fullState
		}

		alpha := float32(1.0)
		for tStart := 0; tStart < seqLen; tStart += linearAttnSeqBlock {
			blockLen := min(linearAttnSeqBlock, seqLen-tStart)
			isFirstBlock := tStart == 0
			isLastBlock := tStart+blockLen == seqLen

			if !qkPreloadedSingleBlock {
				sc.qBlock = growF32(sc.qBlock, blockLen*headKDim)
				sc.kBlock = growF32(sc.kBlock, blockLen*headKDim)
				prepareQKBlockF32(
					sc.qBlock, sc.kBlock, qBuf, kBuf,
					b, hk, seqLen, tStart, blockLen, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scaleF32, conv,
				)
			}

			if data.channelDecay {
				sc.decBlock = growF32(sc.decBlock, blockLen*headKDim)
				if hasBeta {
					sc.kdBlock = growF32(sc.kdBlock, blockLen*headKDim)
					sc.beta = growF32(sc.beta, blockLen)
				}
				buildChannelBlockF32(
					sc.decBlock, sc.kdBlock, sc.beta, sc.kBlock, gBuf, betaBuf,
					b, h, seqLen, tStart, blockLen, numVHeads, headKDim, isBSHD, conv,
				)
			} else {
				sc.alpha = growF32(sc.alpha, blockLen)
				sc.scale = growF32(sc.scale, blockLen)
				sc.rescale = growF32(sc.rescale, blockLen)
				sc.action = growU8(sc.action, blockLen)
				alpha = buildScalarScheduleF32(
					sc.alpha, sc.scale, sc.rescale, sc.action, gBuf, betaBuf,
					b, h, seqLen, tStart, blockLen, numVHeads, isBSHD,
					alpha, isFirstBlock && initStateBuf == nil,
				)
			}

			for j0 := 0; j0 < headVDim; {
				validV, tileV := chooseTileV(headVDim - j0)
				sc.stateTile = growF32(sc.stateTile, headKDim*tileV)
				sc.vTile = growF32(sc.vTile, blockLen*tileV)
				sc.outTile = growF32(sc.outTile, blockLen*tileV)

				if isFirstBlock {
					loadStateTileF32(sc.stateTile, initStateBuf, nil, b, h, numVHeads, headKDim, headVDim, j0, validV, tileV, conv)
				} else {
					loadStateTileF32(sc.stateTile, nil, fullState, b, h, numVHeads, headKDim, headVDim, j0, validV, tileV, conv)
				}

				unpackVTileF32(sc.vTile, vBuf, b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV, isBSHD, conv)

				if data.channelDecay {
					var betaSlice []float32
					if hasBeta {
						betaSlice = sc.beta[:blockLen]
					}
					if arch.ChannelTile == nil || !arch.ChannelTile(
						sc.stateTile, sc.qBlock, sc.kBlock, sc.decBlock, sc.kdBlock,
						sc.vTile, sc.outTile, betaSlice,
						blockLen, headKDim, tileV, hasBeta,
					) {
						LinearAttnChannelTileFloat32NoSIMD(
							sc.stateTile, sc.qBlock, sc.kBlock, sc.decBlock, sc.kdBlock,
							sc.vTile, sc.outTile, betaSlice,
							blockLen, headKDim, tileV, hasBeta,
						)
					}
				} else {
					if arch.ScalarTile == nil || !arch.ScalarTile(
						sc.stateTile, sc.qBlock, sc.kBlock, sc.vTile, sc.outTile,
						sc.alpha, sc.scale, sc.rescale, sc.action,
						blockLen, headKDim, tileV, hasBeta,
					) {
						LinearAttnScalarTileFloat32NoSIMD(
							sc.stateTile, sc.qBlock, sc.kBlock, sc.vTile, sc.outTile,
							sc.alpha, sc.scale, sc.rescale, sc.action,
							blockLen, headKDim, tileV, hasBeta,
						)
					}
				}

				packOutTileF32(outBuf, sc.outTile, b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV, isBSHD, conv)

				if !isLastBlock {
					storeStateTileF32(fullState, sc.stateTile, headKDim, headVDim, j0, validV, tileV, 1.0)
				} else if stateOutFlat != nil {
					finalAlpha := alpha
					if data.channelDecay {
						finalAlpha = 1.0
					}
					base := (b*numVHeads + h) * headKDim * headVDim
					storeStateTileF32(stateOutFlat[base:base+headKDim*headVDim], sc.stateTile, headKDim, headVDim, j0, validV, tileV, finalAlpha)
				}

				j0 += validV
			}
		}
	}

	runKGroupRange := func(start, end int) {
		sc := linearAttnF32ScratchPool.Get().(*linearAttnF32Scratch)
		defer linearAttnF32ScratchPool.Put(sc)
		// Pre-size hot buffers once per worker chunk.
		sc.qBlock = growF32(sc.qBlock, maxBlockLen*headKDim)
		sc.kBlock = growF32(sc.kBlock, maxBlockLen*headKDim)
		sc.stateTile = growF32(sc.stateTile, headKDim*maxTileV)
		sc.vTile = growF32(sc.vTile, maxBlockLen*maxTileV)
		sc.outTile = growF32(sc.outTile, maxBlockLen*maxTileV)

		for gIdx := start; gIdx < end; gIdx++ {
			b := gIdx / numKHeads
			hk := gIdx % numKHeads
			if !multiBlock {
				prepareQKBlockF32(
					sc.qBlock, sc.kBlock, qBuf, kBuf,
					b, hk, seqLen, 0, seqLen, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scaleF32, conv,
				)
			}
			for r := range headRepeat {
				var h int
				if data.tiledKVHeads {
					h = r*numKHeads + hk
				} else {
					h = hk*headRepeat + r
				}
				runVHead(sc, b, h, hk, !multiBlock)
			}
		}
	}

	runHeadRange := func(start, end int) {
		sc := linearAttnF32ScratchPool.Get().(*linearAttnF32Scratch)
		defer linearAttnF32ScratchPool.Put(sc)
		sc.qBlock = growF32(sc.qBlock, maxBlockLen*headKDim)
		sc.kBlock = growF32(sc.kBlock, maxBlockLen*headKDim)
		sc.stateTile = growF32(sc.stateTile, headKDim*maxTileV)
		sc.vTile = growF32(sc.vTile, maxBlockLen*maxTileV)
		sc.outTile = growF32(sc.outTile, maxBlockLen*maxTileV)

		for bh := start; bh < end; bh++ {
			b := bh / numVHeads
			h := bh % numVHeads
			hk := h / headRepeat
			if data.tiledKVHeads {
				hk = h % numKHeads
			}
			runVHead(sc, b, h, hk, false)
		}
	}

	if groupByKHead {
		if totalKGroups > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalKGroups, 1, runKGroupRange)
		} else {
			runKGroupRange(0, totalKGroups)
		}
	} else {
		if totalHeads > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalHeads, 1, runHeadRange)
		} else {
			runHeadRange(0, totalHeads)
		}
	}
}

func execFusedLinearAttentionF64(
	backend *gobackend.Backend,
	data *nodeFusedLinearAttention,
	qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf *gobackend.Buffer,
	batchSize, seqLen, numKHeads, numVHeads, headKDim, headVDim, headRepeat int,
	totalKGroups, totalHeads, effPar int,
	isBSHD, hasBeta, groupByKHead bool,
	scale float64,
) {
	const tileVConst = 16
	multiBlock := seqLen > linearAttnSeqBlock
	vFlat := vBuf.Flat.([]float64)
	outFlat := outBuf.Flat.([]float64)
	var stateOutFlat []float64
	if stateBuf != nil {
		stateOutFlat = stateBuf.Flat.([]float64)
	}

	runVHead := func(sc *linearAttnF64Scratch, b, h, hk int, qkPreloadedSingleBlock bool) {
		var fullState []float64
		if multiBlock {
			sc.fullState = growF64(sc.fullState, headKDim*headVDim)
			fullState = sc.fullState
		}

		alpha := 1.0
		for tStart := 0; tStart < seqLen; tStart += linearAttnSeqBlock {
			blockLen := min(linearAttnSeqBlock, seqLen-tStart)
			isFirstBlock := tStart == 0
			isLastBlock := tStart+blockLen == seqLen

			if !qkPreloadedSingleBlock {
				sc.qBlock = growF64(sc.qBlock, blockLen*headKDim)
				sc.kBlock = growF64(sc.kBlock, blockLen*headKDim)
				prepareQKBlockF64(
					sc.qBlock, sc.kBlock, qBuf, kBuf,
					b, hk, seqLen, tStart, blockLen, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scale,
				)
			}

			if data.channelDecay {
				sc.decBlock = growF64(sc.decBlock, blockLen*headKDim)
				if hasBeta {
					sc.kdBlock = growF64(sc.kdBlock, blockLen*headKDim)
					sc.beta = growF64(sc.beta, blockLen)
				}
				buildChannelBlockF64(
					sc.decBlock, sc.kdBlock, sc.beta, sc.kBlock, gBuf, betaBuf,
					b, h, seqLen, tStart, blockLen, numVHeads, headKDim, isBSHD,
				)
			} else {
				sc.alpha = growF64(sc.alpha, blockLen)
				sc.scale = growF64(sc.scale, blockLen)
				sc.rescale = growF64(sc.rescale, blockLen)
				sc.action = growU8(sc.action, blockLen)
				alpha = buildScalarScheduleF64(
					sc.alpha, sc.scale, sc.rescale, sc.action, gBuf, betaBuf,
					b, h, seqLen, tStart, blockLen, numVHeads, isBSHD,
					alpha, isFirstBlock && initStateBuf == nil,
				)
			}

			var vBase, vStride int
			if isBSHD {
				vBase = ((b*seqLen + tStart) * numVHeads + h) * headVDim
				vStride = numVHeads * headVDim
			} else {
				vBase = ((b*numVHeads + h) * seqLen + tStart) * headVDim
				vStride = headVDim
			}

			for j0 := 0; j0 < headVDim; j0 += tileVConst {
				tileV := min(tileVConst, headVDim-j0)
				sc.stateTile = growF64(sc.stateTile, headKDim*tileV)
				sc.vTile = growF64(sc.vTile, blockLen*tileV)
				sc.outTile = growF64(sc.outTile, blockLen*tileV)

				if isFirstBlock {
					if initStateBuf != nil {
						base := (b*numVHeads+h)*headKDim*headVDim + j0
						for i := range headKDim {
							copyBufSliceToF64(sc.stateTile[i*tileV:], initStateBuf, base+i*headVDim, tileV)
						}
					} else {
						clear(sc.stateTile[:headKDim*tileV])
					}
				} else {
					for i := range headKDim {
						copy(sc.stateTile[i*tileV:(i+1)*tileV], fullState[i*headVDim+j0:i*headVDim+j0+tileV])
					}
				}

				for t := range blockLen {
					off := vBase + t*vStride + j0
					copy(sc.vTile[t*tileV:(t+1)*tileV], vFlat[off:off+tileV])
				}

				if data.channelDecay {
					var betaSlice []float64
					if hasBeta {
						betaSlice = sc.beta[:blockLen]
					}
					linearAttnF64ChanFn(
						sc.stateTile, sc.qBlock, sc.kBlock, sc.decBlock, sc.kdBlock,
						sc.vTile, sc.outTile, betaSlice,
						blockLen, headKDim, tileV, hasBeta,
					)
				} else {
					linearAttnF64TileFn(
						sc.stateTile, sc.qBlock, sc.kBlock, sc.vTile, sc.outTile,
						sc.alpha, sc.scale, sc.rescale, sc.action,
						blockLen, headKDim, tileV, hasBeta,
					)
				}

				for t := range blockLen {
					off := vBase + t*vStride + j0
					copy(outFlat[off:off+tileV], sc.outTile[t*tileV:(t+1)*tileV])
				}

				if !isLastBlock {
					for i := range headKDim {
						copy(fullState[i*headVDim+j0:i*headVDim+j0+tileV], sc.stateTile[i*tileV:(i+1)*tileV])
					}
				} else if stateOutFlat != nil {
					finalAlpha := alpha
					if data.channelDecay {
						finalAlpha = 1.0
					}
					base := (b*numVHeads+h)*headKDim*headVDim + j0
					if finalAlpha == 1.0 {
						for i := range headKDim {
							copy(stateOutFlat[base+i*headVDim:base+i*headVDim+tileV], sc.stateTile[i*tileV:(i+1)*tileV])
						}
					} else {
						for i := range headKDim {
							src := sc.stateTile[i*tileV : (i+1)*tileV]
							dst := stateOutFlat[base+i*headVDim : base+i*headVDim+tileV]
							for j := range tileV {
								dst[j] = src[j] * finalAlpha
							}
						}
					}
				}
			}
		}
	}

	runKGroupRange := func(start, end int) {
		sc := linearAttnF64ScratchPool.Get().(*linearAttnF64Scratch)
		defer linearAttnF64ScratchPool.Put(sc)
		for gIdx := start; gIdx < end; gIdx++ {
			b := gIdx / numKHeads
			hk := gIdx % numKHeads
			if !multiBlock {
				sc.qBlock = growF64(sc.qBlock, seqLen*headKDim)
				sc.kBlock = growF64(sc.kBlock, seqLen*headKDim)
				prepareQKBlockF64(
					sc.qBlock, sc.kBlock, qBuf, kBuf,
					b, hk, seqLen, 0, seqLen, numKHeads, headKDim,
					isBSHD, data.useQKL2Norm, scale,
				)
			}
			for r := range headRepeat {
				var h int
				if data.tiledKVHeads {
					h = r*numKHeads + hk
				} else {
					h = hk*headRepeat + r
				}
				runVHead(sc, b, h, hk, !multiBlock)
			}
		}
	}

	runHeadRange := func(start, end int) {
		sc := linearAttnF64ScratchPool.Get().(*linearAttnF64Scratch)
		defer linearAttnF64ScratchPool.Put(sc)
		for bh := start; bh < end; bh++ {
			b := bh / numVHeads
			h := bh % numVHeads
			hk := h / headRepeat
			if data.tiledKVHeads {
				hk = h % numKHeads
			}
			runVHead(sc, b, h, hk, false)
		}
	}

	if groupByKHead {
		if totalKGroups > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalKGroups, 1, runKGroupRange)
		} else {
			runKGroupRange(0, totalKGroups)
		}
	} else {
		if totalHeads > 1 && effPar > 1 {
			backend.Scheduler.ParallelizeChunks(totalHeads, 1, runHeadRange)
		} else {
			runHeadRange(0, totalHeads)
		}
	}
}

// execFusedLinearAttentionSingleHeadRecurrentF32 runs the column-tiled lazy-scale recurrence
// for a single value head (b, h). Used as a numerical fallback from the chunkwise path when
// extreme positive log-decay values could overflow exp(cumsum(g)).
func execFusedLinearAttentionSingleHeadRecurrentF32(
	data *nodeFusedLinearAttention,
	qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outBuf, stateBuf *gobackend.Buffer,
	seqLen, numKHeads, numVHeads, headKDim, headVDim, b, h, hk int,
	isBSHD, hasBeta bool,
	scaleF32 float32,
	conv gobackend.HalfSliceConverters,
) {
	arch := gobackend.GetLinearAttentionArchKernels()
	prefTileV := arch.PreferredTileV
	smallTileV := arch.SmallTileV
	if prefTileV <= 0 {
		prefTileV = 16
	}

	sc := linearAttnF32ScratchPool.Get().(*linearAttnF32Scratch)
	defer linearAttnF32ScratchPool.Put(sc)

	multiBlock := seqLen > linearAttnSeqBlock
	var fullState []float32
	if multiBlock {
		sc.fullState = growF32(sc.fullState, headKDim*headVDim)
		fullState = sc.fullState
	}
	var stateOutFlat []float32
	if stateBuf != nil {
		stateOutFlat = stateBuf.Flat.([]float32)
	}

	alpha := float32(1.0)
	for tStart := 0; tStart < seqLen; tStart += linearAttnSeqBlock {
		blockLen := min(linearAttnSeqBlock, seqLen-tStart)
		isFirstBlock := tStart == 0
		isLastBlock := tStart+blockLen == seqLen

		sc.qBlock = growF32(sc.qBlock, blockLen*headKDim)
		sc.kBlock = growF32(sc.kBlock, blockLen*headKDim)
		prepareQKBlockF32(
			sc.qBlock, sc.kBlock, qBuf, kBuf,
			b, hk, seqLen, tStart, blockLen, numKHeads, headKDim,
			isBSHD, data.useQKL2Norm, scaleF32, conv,
		)

		sc.alpha = growF32(sc.alpha, blockLen)
		sc.scale = growF32(sc.scale, blockLen)
		sc.rescale = growF32(sc.rescale, blockLen)
		sc.action = growU8(sc.action, blockLen)
		alpha = buildScalarScheduleF32(
			sc.alpha, sc.scale, sc.rescale, sc.action, gBuf, betaBuf,
			b, h, seqLen, tStart, blockLen, numVHeads, isBSHD,
			alpha, isFirstBlock && initStateBuf == nil,
		)

		for j0 := 0; j0 < headVDim; {
			remV := headVDim - j0
			var validV, tileV int
			if remV >= prefTileV {
				validV, tileV = prefTileV, prefTileV
			} else if smallTileV > 0 && remV <= smallTileV && arch.ScalarTile != nil {
				validV, tileV = remV, smallTileV
			} else if arch.ScalarTile != nil {
				validV, tileV = remV, prefTileV
			} else {
				validV, tileV = remV, remV
			}

			sc.stateTile = growF32(sc.stateTile, headKDim*tileV)
			sc.vTile = growF32(sc.vTile, blockLen*tileV)
			sc.outTile = growF32(sc.outTile, blockLen*tileV)

			if isFirstBlock {
				loadStateTileF32(sc.stateTile, initStateBuf, nil, b, h, numVHeads, headKDim, headVDim, j0, validV, tileV, conv)
			} else {
				loadStateTileF32(sc.stateTile, nil, fullState, b, h, numVHeads, headKDim, headVDim, j0, validV, tileV, conv)
			}
			unpackVTileF32(sc.vTile, vBuf, b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV, isBSHD, conv)

			if arch.ScalarTile == nil || !arch.ScalarTile(
				sc.stateTile, sc.qBlock, sc.kBlock, sc.vTile, sc.outTile,
				sc.alpha, sc.scale, sc.rescale, sc.action,
				blockLen, headKDim, tileV, hasBeta,
			) {
				LinearAttnScalarTileFloat32NoSIMD(
					sc.stateTile, sc.qBlock, sc.kBlock, sc.vTile, sc.outTile,
					sc.alpha, sc.scale, sc.rescale, sc.action,
					blockLen, headKDim, tileV, hasBeta,
				)
			}
			packOutTileF32(outBuf, sc.outTile, b, h, seqLen, tStart, blockLen, numVHeads, headVDim, j0, validV, tileV, isBSHD, conv)

			if !isLastBlock {
				storeStateTileF32(fullState, sc.stateTile, headKDim, headVDim, j0, validV, tileV, 1.0)
			} else if stateOutFlat != nil {
				base := (b*numVHeads + h) * headKDim * headVDim
				storeStateTileF32(stateOutFlat[base:base+headKDim*headVDim], sc.stateTile, headKDim, headVDim, j0, validV, tileV, alpha)
			}
			j0 += validV
		}
	}
}
