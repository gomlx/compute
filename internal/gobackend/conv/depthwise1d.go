// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/shapes"
)

func init() {
	gobackend.SetNodeExecutor(compute.OpTypeConvGeneral, gobackend.PriorityTyped, execConv1DDepthwise)
}

// SIMD hooks overridden by depthwise1d_simd.go when built with Go SIMD.
var (
	conv1DDepthwiseK4Float32Fn      func(inFlat, kerFlat, outRow []float32, inBase, C int)
	conv1DDepthwiseGeneralFloat32Fn func(inFlat, kerFlat, outRow []float32, inBatchBase, inS, tStart, K, C int)
	conv1DDepthwiseHalfVecLen       int
	conv1DDepthwiseK4BF16Fn         func(inFlat []bfloat16.BFloat16, kerPack []float32, outRow []bfloat16.BFloat16, inBase, C int, fuseSilu bool)
	conv1DDepthwiseK4F16Fn          func(inFlat []float16.Float16, kerPack []float32, outRow []float16.Float16, inBase, C int, fuseSilu bool)
)

var conv1DRowScratchPool = sync.Pool{
	New: func() any {
		s := make([]float32, 0)
		return &s
	},
}

// is1DDepthwiseChannelsLast reports whether params + shapes describe a 1D channels-last
// depthwise convolution: input [B, inS, C], kernel [K, 1, C], output [B, outS, C],
// channelGroupCount == C, batchGroupCount == 1, unit dilations, non-negative paddings.
func is1DDepthwiseChannelsLast(params *convNode, inShape, kerShape, outShape shapes.Shape) bool {
	if params == nil || params.batchGroupCount != 1 || params.hasInputDilations || params.hasKernelDilations {
		return false
	}
	if inShape.Rank() != 3 || kerShape.Rank() != 3 || outShape.Rank() != 3 {
		return false
	}
	axes := params.axes
	if axes.InputBatch != 0 || len(axes.InputSpatial) != 1 || axes.InputSpatial[0] != 1 || axes.InputChannels != 2 ||
		axes.OutputBatch != 0 || len(axes.OutputSpatial) != 1 || axes.OutputSpatial[0] != 1 || axes.OutputChannels != 2 ||
		len(axes.KernelSpatial) != 1 || axes.KernelSpatial[0] != 0 || axes.KernelInputChannels != 1 || axes.KernelOutputChannels != 2 {
		return false
	}
	C := inShape.Dimensions[2]
	K := kerShape.Dimensions[0]
	if C <= 0 || K <= 0 || params.channelGroupCount != C || kerShape.Dimensions[1] != 1 || kerShape.Dimensions[2] != C {
		return false
	}
	if len(params.paddings) == 1 && (params.paddings[0][0] < 0 || params.paddings[0][1] < 0) {
		return false
	}
	return true
}

// CanFuseConv1DDepthwise implements gobackend.Conv1DDepthwiseFusionTarget.
func (c *convNode) CanFuseConv1DDepthwise(inShape, kerShape, outShape shapes.Shape) bool {
	if c.postOp.hasAny() || !isFloatOrHalfDType(inShape.DType) || kerShape.DType != inShape.DType {
		return false
	}
	return is1DDepthwiseChannelsLast(c, inShape, kerShape, outShape)
}

var _ gobackend.Conv1DDepthwiseFusionTarget = (*convNode)(nil)

// packKernelEvenOdd rearranges each K row of kerF32 [K, C] so every full vecLen block
// stores [even lanes (0, 2, ..., vecLen-2), odd lanes (1, 3, ..., vecLen-1)], matching
// bfloat16.ToFloat32SIMD / float16.ToFloat32SIMD lane order. Tail elements (< vecLen) stay in order.
func packKernelEvenOdd(dst, src []float32, K, C, vecLen int) {
	half := vecLen / 2
	for k := range K {
		sRow := src[k*C : (k+1)*C]
		dRow := dst[k*C : (k+1)*C]
		c := 0
		for ; c+vecLen <= C; c += vecLen {
			for j := range half {
				dRow[c+j] = sRow[c+2*j]
				dRow[c+half+j] = sRow[c+2*j+1]
			}
		}
		for ; c < C; c++ {
			dRow[c] = sRow[c]
		}
	}
}

// execConv1DDepthwise executes 1D channels-last depthwise convolutions:
//   - input:  [B, inS, C] (Float32, BFloat16, or Float16)
//   - kernel: [K, 1, C]   (Float32 or matching input dtype)
//   - output: [B, outS, C] (matching input dtype)
//   - channelGroupCount == C, batchGroupCount == 1, unit dilations
//   - optional fused post-op activation (e.g. SiLU)
//
// It avoids generic grouped-conv overhead and computes all K taps (plus optional activation
// and half-precision conversion) in a single pass per output row, keeping overlapping input
// rows hot in L1/L2 cache with zero full-tensor Float32 temporaries for half-precision inputs.
func execConv1DDepthwise(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	input, kernel := inputs[0], inputs[1]
	inDType := input.RawShape.DType
	kerDType := kernel.RawShape.DType
	if !isFloatOrHalfDType(inDType) {
		return nil, gobackend.ErrFallback
	}
	if kerDType != inDType && !(isHalfDType(inDType) && kerDType == dtypes.Float32) {
		return nil, gobackend.ErrFallback
	}
	params, ok := node.Data.(*convNode)
	if !ok {
		return nil, gobackend.ErrFallback
	}
	if params.postOp.biasInputIdx >= 0 || params.postOp.residualInputIdx >= 0 ||
		params.postOp.clampMinInputIdx >= 0 || params.postOp.clampMaxInputIdx >= 0 {
		return nil, gobackend.ErrFallback
	}
	outShape := node.Shape
	if outShape.IsDynamic() || outShape.DType != inDType {
		return nil, gobackend.ErrFallback
	}
	if !is1DDepthwiseChannelsLast(params, input.RawShape, kernel.RawShape, outShape) {
		return nil, gobackend.ErrFallback
	}

	B := input.RawShape.Dimensions[0]
	inS := input.RawShape.Dimensions[1]
	C := input.RawShape.Dimensions[2]
	K := kernel.RawShape.Dimensions[0]
	outS := outShape.Dimensions[1]

	stride := 1
	if len(params.strides) == 1 && params.strides[0] > 0 {
		stride = params.strides[0]
	}
	padLeft, padRight := 0, 0
	if len(params.paddings) == 1 {
		padLeft = params.paddings[0][0]
		padRight = params.paddings[0][1]
	}

	actCfg := params.postOp.activation
	var actFn activations.InPlaceFn[float32]
	if actCfg.Type != compute.ActivationNone {
		actFn, _ = activations.GetForConfig[float32](actCfg)
		if actFn == nil {
			return nil, gobackend.ErrFallback
		}
	}

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return output, nil
	}

	inBatchStride := inS * C
	outBatchStride := outS * C
	totalRows := B * outS
	unpadded := padLeft == 0 && padRight == 0

	const (
		minParallelMACs = 163840
		minChunkMACs    = 49152
	)
	dispatchRows := func(runRows func(rStart, rEnd int)) {
		rowMACs := C * K
		totalMACs := totalRows * rowMACs
		if totalRows > 1 && totalMACs >= minParallelMACs &&
			backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			minRows := max(1, minChunkMACs/max(1, rowMACs))
			backend.Scheduler.ParallelizeChunks(totalRows, minRows, runRows)
		} else {
			runRows(0, totalRows)
		}
	}

	if inDType == dtypes.Float32 {
		inFlat := input.Flat.([]float32)
		kerFlat := kernel.Flat.([]float32)
		outFlat := output.Flat.([]float32)

		k4Fn := conv1DDepthwiseK4Float32Fn
		if k4Fn == nil {
			k4Fn = conv1DDepthwiseK4Float32Scalar
		}
		genFn := conv1DDepthwiseGeneralFloat32Fn
		if genFn == nil {
			genFn = conv1DDepthwiseGeneralFloat32Scalar
		}

		dispatchRows(func(rStart, rEnd int) {
			for r := rStart; r < rEnd; r++ {
				b := r / outS
				t := r % outS
				inBatchBase := b * inBatchStride
				outBase := b*outBatchStride + t*C
				outRow := outFlat[outBase : outBase+C]
				tStart := t*stride - padLeft
				if (unpadded || (tStart >= 0 && tStart+K <= inS)) && K == 4 {
					k4Fn(inFlat, kerFlat, outRow, inBatchBase+tStart*C, C)
				} else {
					genFn(inFlat, kerFlat, outRow, inBatchBase, inS, tStart, K, C)
				}
				if actFn != nil {
					actFn(outRow)
				}
			}
		})
		return output, nil
	}

	// Native half-precision (BFloat16 / Float16) path with Float32 accumulation.
	conv := gobackend.ActiveHalfSliceConverters()
	var kerF32 []float32
	if kerDType == dtypes.Float32 {
		kerF32 = kernel.Flat.([]float32)
	} else {
		kerBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, K*C))
		if err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		defer backend.PutBuffer(kerBuf)
		kerF32 = kerBuf.Flat.([]float32)
		if kerDType == dtypes.BFloat16 {
			conv.BFloat16ToFloat32(kerF32, kernel.Flat.([]bfloat16.BFloat16))
		} else {
			conv.Float16ToFloat32(kerF32, kernel.Flat.([]float16.Float16))
		}
	}

	fuseSilu := actCfg.Type == compute.ActivationSilu
	canDirectK4 := K == 4 && conv1DDepthwiseHalfVecLen > 0 &&
		(actCfg.Type == compute.ActivationNone || fuseSilu)

	var kerPack []float32
	if canDirectK4 {
		packBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, K*C))
		if err != nil {
			backend.PutBuffer(output)
			return nil, err
		}
		defer backend.PutBuffer(packBuf)
		kerPack = packBuf.Flat.([]float32)
		packKernelEvenOdd(kerPack, kerF32, K, C, conv1DDepthwiseHalfVecLen)
	}

	if inDType == dtypes.BFloat16 {
		inFlat := input.Flat.([]bfloat16.BFloat16)
		outFlat := output.Flat.([]bfloat16.BFloat16)
		k4BF16 := conv1DDepthwiseK4BF16Fn

		dispatchRows(func(rStart, rEnd int) {
			var rowBufPtr *[]float32
			var rowF32 []float32
			var tapF32 []float32
			ensureScratch := func() {
				if rowBufPtr == nil {
					rowBufPtr = conv1DRowScratchPool.Get().(*[]float32)
					if cap(*rowBufPtr) < 2*C {
						*rowBufPtr = make([]float32, 2*C)
					} else {
						*rowBufPtr = (*rowBufPtr)[:2*C]
					}
					rowF32 = (*rowBufPtr)[:C]
					tapF32 = (*rowBufPtr)[C : 2*C]
				}
			}
			defer func() {
				if rowBufPtr != nil {
					conv1DRowScratchPool.Put(rowBufPtr)
				}
			}()

			for r := rStart; r < rEnd; r++ {
				b := r / outS
				t := r % outS
				inBatchBase := b * inBatchStride
				outBase := b*outBatchStride + t*C
				outRow := outFlat[outBase : outBase+C]
				tStart := t*stride - padLeft
				if canDirectK4 && k4BF16 != nil && (unpadded || (tStart >= 0 && tStart+4 <= inS)) {
					k4BF16(inFlat, kerPack, outRow, inBatchBase+tStart*C, C, fuseSilu)
					continue
				}
				ensureScratch()
				kStart := max(0, -tStart)
				kEnd := min(K, inS-tStart)
				if kStart >= kEnd {
					clear(rowF32)
				} else {
					inOff := inBatchBase + (tStart+kStart)*C
					wRow := kerF32[kStart*C : (kStart+1)*C]
					conv.BFloat16ToFloat32(tapF32, inFlat[inOff:inOff+C])
					for c := range C {
						rowF32[c] = tapF32[c] * wRow[c]
					}
					for k := kStart + 1; k < kEnd; k++ {
						inOff += C
						wRow = kerF32[k*C : (k+1)*C]
						conv.BFloat16ToFloat32(tapF32, inFlat[inOff:inOff+C])
						for c := range C {
							rowF32[c] += tapF32[c] * wRow[c]
						}
					}
				}
				if actFn != nil {
					actFn(rowF32)
				}
				conv.Float32ToBFloat16(outRow, rowF32)
			}
		})
		return output, nil
	}

	// Float16 path.
	inFlat := input.Flat.([]float16.Float16)
	outFlat := output.Flat.([]float16.Float16)
	k4F16 := conv1DDepthwiseK4F16Fn

	dispatchRows(func(rStart, rEnd int) {
		var rowBufPtr *[]float32
		var rowF32 []float32
		var tapF32 []float32
		ensureScratch := func() {
			if rowBufPtr == nil {
				rowBufPtr = conv1DRowScratchPool.Get().(*[]float32)
				if cap(*rowBufPtr) < 2*C {
					*rowBufPtr = make([]float32, 2*C)
				} else {
					*rowBufPtr = (*rowBufPtr)[:2*C]
				}
				rowF32 = (*rowBufPtr)[:C]
				tapF32 = (*rowBufPtr)[C : 2*C]
			}
		}
		defer func() {
			if rowBufPtr != nil {
				conv1DRowScratchPool.Put(rowBufPtr)
			}
		}()

		for r := rStart; r < rEnd; r++ {
			b := r / outS
			t := r % outS
			inBatchBase := b * inBatchStride
			outBase := b*outBatchStride + t*C
			outRow := outFlat[outBase : outBase+C]
			tStart := t*stride - padLeft
			if canDirectK4 && k4F16 != nil && (unpadded || (tStart >= 0 && tStart+4 <= inS)) {
				k4F16(inFlat, kerPack, outRow, inBatchBase+tStart*C, C, fuseSilu)
				continue
			}
			ensureScratch()
			kStart := max(0, -tStart)
			kEnd := min(K, inS-tStart)
			if kStart >= kEnd {
				clear(rowF32)
			} else {
				inOff := inBatchBase + (tStart+kStart)*C
				wRow := kerF32[kStart*C : (kStart+1)*C]
				conv.Float16ToFloat32(tapF32, inFlat[inOff:inOff+C])
				for c := range C {
					rowF32[c] = tapF32[c] * wRow[c]
				}
				for k := kStart + 1; k < kEnd; k++ {
					inOff += C
					wRow = kerF32[k*C : (k+1)*C]
					conv.Float16ToFloat32(tapF32, inFlat[inOff:inOff+C])
					for c := range C {
						rowF32[c] += tapF32[c] * wRow[c]
					}
				}
			}
			if actFn != nil {
				actFn(rowF32)
			}
			conv.Float32ToFloat16(outRow, rowF32)
		}
	})
	return output, nil
}

func conv1DDepthwiseK4Float32Scalar(inFlat, kerFlat, outRow []float32, inBase, C int) {
	in0 := inFlat[inBase : inBase+C]
	in1 := inFlat[inBase+C : inBase+2*C]
	in2 := inFlat[inBase+2*C : inBase+3*C]
	in3 := inFlat[inBase+3*C : inBase+4*C]
	w0 := kerFlat[0:C]
	w1 := kerFlat[C : 2*C]
	w2 := kerFlat[2*C : 3*C]
	w3 := kerFlat[3*C : 4*C]
	for c := range C {
		outRow[c] = in0[c]*w0[c] + in1[c]*w1[c] + in2[c]*w2[c] + in3[c]*w3[c]
	}
}

func conv1DDepthwiseGeneralFloat32Scalar(inFlat, kerFlat, outRow []float32, inBatchBase, inS, tStart, K, C int) {
	kStart := max(0, -tStart)
	kEnd := min(K, inS-tStart)
	if kStart >= kEnd {
		clear(outRow)
		return
	}
	firstIn := inFlat[inBatchBase+(tStart+kStart)*C : inBatchBase+(tStart+kStart+1)*C]
	firstW := kerFlat[kStart*C : (kStart+1)*C]
	for c := range C {
		outRow[c] = firstIn[c] * firstW[c]
	}
	for k := kStart + 1; k < kEnd; k++ {
		inRow := inFlat[inBatchBase+(tStart+k)*C : inBatchBase+(tStart+k+1)*C]
		wRow := kerFlat[k*C : (k+1)*C]
		for c := range C {
			outRow[c] += inRow[c] * wRow[c]
		}
	}
}
