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
)

// RewriteNodeAsFusedRMSNorm rewrites tailNode in-place into an OpTypeFusedLayerNorm node
// configured for RMSNorm execution (`isRMSNorm: true`), which dispatches to execFusedRMSNorm.
//
// Pattern matching and rewriting of decomposed RMSNorm subgraphs is performed during
// Builder.Optimize() by passes.RMSNormFusion (internal/gobackend/passes/rmsnorm.go, priority 90).
// Direct FusedLayerNorm(..., RMSNorm: true) ops also share execFusedRMSNorm.
func RewriteNodeAsFusedRMSNorm(
	tailNode, xOrig, scaleInput *gobackend.Node,
	axis int,
	epsilon, scaleOffset float64,
) {
	newInputs := []*gobackend.Node{xOrig}
	if scaleInput != nil {
		newInputs = append(newInputs, scaleInput)
	}
	tailNode.OpType = compute.OpTypeFusedLayerNorm
	tailNode.Inputs = newInputs
	tailNode.Data = &nodeFusedLayerNorm{
		axes:         []int{axis},
		epsilon:      epsilon,
		hasGamma:     scaleInput != nil,
		isRMSNorm:    true,
		scaleOffset:  scaleOffset,
		scaleIsConst: scaleInput != nil && scaleInput.OpType == compute.OpTypeConstant,
	}
}

const (
	rmsNormStackCap       = 4096
	rmsNormMinParallelLen = 16384
)

// Hooks overridden by rmsnorm_simd.go when compiled with GOEXPERIMENT=simd.
var (
	rmsNormRowFloat32Fn = rmsNormRowFloat32Scalar
	rmsNormRowFloat64Fn = rmsNormRowFloat64Scalar
)

func rmsNormRowFloat32Scalar(in, out, scale []float32, epsilon float64) {
	n := len(in)
	var sumSq float32
	for i := range n {
		v := in[i]
		sumSq += v * v
	}
	invRMS := float32(1.0 / math.Sqrt(float64(sumSq)/float64(n)+epsilon))
	if scale != nil {
		for i := range n {
			out[i] = in[i] * invRMS * scale[i]
		}
	} else {
		for i := range n {
			out[i] = in[i] * invRMS
		}
	}
}

func rmsNormRowFloat64Scalar(in, out, scale []float64, epsilon float64) {
	n := len(in)
	var sumSq float64
	for i := range n {
		v := in[i]
		sumSq += v * v
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(n)+epsilon)
	if scale != nil {
		for i := range n {
			out[i] = in[i] * invRMS * scale[i]
		}
	} else {
		for i := range n {
			out[i] = in[i] * invRMS
		}
	}
}

func bf16ToF32Slice(conv gobackend.HalfSliceConverters, dst []float32, src []bfloat16.BFloat16) {
	if conv.BFloat16ToFloat32 != nil {
		conv.BFloat16ToFloat32(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = v.Float32()
	}
}

func f32ToBF16Slice(conv gobackend.HalfSliceConverters, dst []bfloat16.BFloat16, src []float32) {
	if conv.Float32ToBFloat16 != nil {
		conv.Float32ToBFloat16(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = bfloat16.FromFloat32(v)
	}
}

func f16ToF32Slice(conv gobackend.HalfSliceConverters, dst []float32, src []float16.Float16) {
	if conv.Float16ToFloat32 != nil {
		conv.Float16ToFloat32(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = v.Float32()
	}
}

func f32ToF16Slice(conv gobackend.HalfSliceConverters, dst []float16.Float16, src []float32) {
	if conv.Float32ToFloat16 != nil {
		conv.Float32ToFloat16(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = float16.FromFloat32(v)
	}
}

func extractScaleFloat32WithOffset(buf *gobackend.Buffer, offset float64, scratch []float32, conv gobackend.HalfSliceConverters) []float32 {
	if buf == nil {
		return nil
	}
	n := buf.RawShape.Size()
	var dst []float32
	if n <= len(scratch) {
		dst = scratch[:n]
	} else {
		dst = make([]float32, n)
	}
	switch s := buf.Flat.(type) {
	case []float32:
		if offset == 0 {
			return s[:n]
		}
		off := float32(offset)
		for i := range n {
			dst[i] = s[i] + off
		}
	case []bfloat16.BFloat16:
		bf16ToF32Slice(conv, dst, s[:n])
		if offset != 0 {
			off := float32(offset)
			for i := range n {
				dst[i] += off
			}
		}
	case []float16.Float16:
		f16ToF32Slice(conv, dst, s[:n])
		if offset != 0 {
			off := float32(offset)
			for i := range n {
				dst[i] += off
			}
		}
	case []float64:
		for i := range n {
			dst[i] = float32(s[i] + offset)
		}
	}
	return dst
}

func extractScaleFloat64WithOffset(buf *gobackend.Buffer, offset float64, scratch []float64) []float64 {
	if buf == nil {
		return nil
	}
	n := buf.RawShape.Size()
	var dst []float64
	if n <= len(scratch) {
		dst = scratch[:n]
	} else {
		dst = make([]float64, n)
	}
	switch s := buf.Flat.(type) {
	case []float64:
		if offset == 0 {
			return s[:n]
		}
		for i := range n {
			dst[i] = s[i] + offset
		}
	case []float32:
		for i := range n {
			dst[i] = float64(s[i]) + offset
		}
	case []bfloat16.BFloat16:
		for i := range n {
			dst[i] = float64(s[i].Float32()) + offset
		}
	case []float16.Float16:
		for i := range n {
			dst[i] = float64(s[i].Float32()) + offset
		}
	}
	return dst
}

var rmsNormRowPool = sync.Pool{
	New: func() any {
		buf := make([]float32, 0, rmsNormStackCap)
		return &buf
	},
}

func getRMSNormRowF32(n int) (*[]float32, []float32) {
	p := rmsNormRowPool.Get().(*[]float32)
	if cap(*p) < n {
		*p = make([]float32, n)
	}
	return p, (*p)[:n]
}

// execFusedRMSNorm executes trailing-axis RMSNorm (`OpTypeFusedLayerNorm` with `isRMSNorm: true`),
// invoked either directly from FusedLayerNorm(..., RMSNorm: true) or from decomposed RMSNorm
// subgraphs matched and rewritten during Builder.Optimize() by passes.RMSNormFusion
// (internal/gobackend/passes/rmsnorm.go, priority 90).
func execFusedRMSNorm(backend *gobackend.Backend, node *gobackend.Node, data *nodeFusedLayerNorm, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input := inputs[0]
	outShape := node.Shape
	if outShape.IsDynamic() {
		outShape = input.RawShape.Clone()
		outShape.DType = node.Shape.DType
	}

	var output *gobackend.Buffer
	var err error
	if len(inputsOwned) > 0 && inputsOwned[0] && input.RawShape.Equal(outShape) {
		output = input
		inputs[0] = nil
	} else {
		output, err = backend.GetBuffer(outShape)
		if err != nil {
			return nil, err
		}
	}
	totalElems := input.RawShape.Size()
	if backend.NoOps || totalElems == 0 {
		return output, nil
	}

	normSize := 1
	if len(data.axes) > 0 {
		for _, a := range data.axes {
			normSize *= input.RawShape.Dimensions[a]
		}
	} else {
		normSize = input.RawShape.Dimensions[len(input.RawShape.Dimensions)-1]
	}
	outerSize := totalElems / normSize
	inDType := input.RawShape.DType
	outDType := output.RawShape.DType

	var scaleBuf *gobackend.Buffer
	if data.hasGamma && len(inputs) > 1 {
		scaleBuf = inputs[1]
	}

	canParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		!backend.Scheduler.IsBusy() && backend.Scheduler.EffectiveParallelism() > 1 &&
		outerSize > 1 && totalElems >= rmsNormMinParallelLen

	// Float64 path
	if inDType == dtypes.Float64 {
		var scale []float64
		if scaleBuf != nil {
			if data.scaleIsConst {
				data.scaleCacheOnce.Do(func() {
					data.cachedScaleF64 = extractScaleFloat64WithOffset(scaleBuf, data.scaleOffset, make([]float64, scaleBuf.RawShape.Size()))
				})
				scale = data.cachedScaleF64
			} else {
				scale = extractScaleFloat64WithOffset(scaleBuf, data.scaleOffset, nil)
			}
		}
		inData := input.Flat.([]float64)
		outData := output.Flat.([]float64)
		runRows := func(rStart, rEnd int) {
			for r := rStart; r < rEnd; r++ {
				off := r * normSize
				rmsNormRowFloat64Fn(inData[off:off+normSize], outData[off:off+normSize], scale, data.epsilon)
			}
		}
		if canParallel {
			minRows := max(1, (rmsNormMinParallelLen/2)/max(1, normSize))
			backend.Scheduler.ParallelizeChunks(outerSize, minRows, runRows)
		} else {
			runRows(0, outerSize)
		}
		return output, nil
	}

	// Float32 / BFloat16 / Float16 path (all compute RMS in Float32).
	conv := gobackend.ActiveHalfSliceConverters()
	var scale []float32
	if scaleBuf != nil {
		if data.scaleIsConst {
			data.scaleCacheOnce.Do(func() {
				data.cachedScaleF32 = extractScaleFloat32WithOffset(scaleBuf, data.scaleOffset, make([]float32, scaleBuf.RawShape.Size()), conv)
			})
			scale = data.cachedScaleF32
		} else {
			pScale, scaleBufSlice := getRMSNormRowF32(scaleBuf.RawShape.Size())
			defer rmsNormRowPool.Put(pScale)
			scale = extractScaleFloat32WithOffset(scaleBuf, data.scaleOffset, scaleBufSlice, conv)
		}
	}

	if inDType == dtypes.Float32 && outDType == dtypes.Float32 {
		inData := input.Flat.([]float32)
		outData := output.Flat.([]float32)
		runRows := func(rStart, rEnd int) {
			for r := rStart; r < rEnd; r++ {
				off := r * normSize
				rmsNormRowFloat32Fn(inData[off:off+normSize], outData[off:off+normSize], scale, data.epsilon)
			}
		}
		if canParallel {
			minRows := max(1, (rmsNormMinParallelLen/2)/max(1, normSize))
			backend.Scheduler.ParallelizeChunks(outerSize, minRows, runRows)
		} else {
			runRows(0, outerSize)
		}
		return output, nil
	}

	// Fused native BFloat16->BFloat16 hardware fast path (zero intermediate Float32 row buffers).
	if inDType == dtypes.BFloat16 && outDType == dtypes.BFloat16 && normSize >= 32 && normSize%32 == 0 {
		if archBF16Fn := gobackend.GetRMSNormBFloat16RowsArchDispatcher(); archBF16Fn != nil {
			inBF := input.Flat.([]bfloat16.BFloat16)
			outBF := output.Flat.([]bfloat16.BFloat16)
			runBF16Rows := func(rStart, rEnd int) {
				off := rStart * normSize
				endOff := rEnd * normSize
				archBF16Fn(inBF[off:endOff], outBF[off:endOff], scale, rEnd-rStart, normSize, data.epsilon)
			}
			if canParallel {
				minRows := max(1, (rmsNormMinParallelLen/2)/max(1, normSize))
				backend.Scheduler.ParallelizeChunks(outerSize, minRows, runBF16Rows)
			} else {
				runBF16Rows(0, outerSize)
			}
			return output, nil
		}
	}

	// Half-precision input (BFloat16 or Float16), output either same half-precision or Float32.
	runHalfRows := func(rStart, rEnd int) {
		var pRow *[]float32
		var rowF32 []float32
		if outDType != dtypes.Float32 {
			pRow, rowF32 = getRMSNormRowF32(normSize)
			defer rmsNormRowPool.Put(pRow)
		}

		switch inDType {
		case dtypes.BFloat16:
			inBF := input.Flat.([]bfloat16.BFloat16)
			if outDType == dtypes.BFloat16 {
				outBF := output.Flat.([]bfloat16.BFloat16)
				for r := rStart; r < rEnd; r++ {
					off := r * normSize
					bf16ToF32Slice(conv, rowF32, inBF[off:off+normSize])
					rmsNormRowFloat32Fn(rowF32, rowF32, scale, data.epsilon)
					f32ToBF16Slice(conv, outBF[off:off+normSize], rowF32)
				}
			} else {
				outF32 := output.Flat.([]float32)
				for r := rStart; r < rEnd; r++ {
					off := r * normSize
					dst := outF32[off : off+normSize]
					bf16ToF32Slice(conv, dst, inBF[off:off+normSize])
					rmsNormRowFloat32Fn(dst, dst, scale, data.epsilon)
				}
			}
		case dtypes.Float16:
			inF16 := input.Flat.([]float16.Float16)
			if outDType == dtypes.Float16 {
				outF16 := output.Flat.([]float16.Float16)
				for r := rStart; r < rEnd; r++ {
					off := r * normSize
					f16ToF32Slice(conv, rowF32, inF16[off:off+normSize])
					rmsNormRowFloat32Fn(rowF32, rowF32, scale, data.epsilon)
					f32ToF16Slice(conv, outF16[off:off+normSize], rowF32)
				}
			} else {
				outF32 := output.Flat.([]float32)
				for r := rStart; r < rEnd; r++ {
					off := r * normSize
					dst := outF32[off : off+normSize]
					f16ToF32Slice(conv, dst, inF16[off:off+normSize])
					rmsNormRowFloat32Fn(dst, dst, scale, data.epsilon)
				}
			}
		}
	}

	if canParallel {
		minRows := max(1, (rmsNormMinParallelLen/2)/max(1, normSize))
		backend.Scheduler.ParallelizeChunks(outerSize, minRows, runHalfRows)
	} else {
		runHalfRows(0, outerSize)
	}
	return output, nil
}
