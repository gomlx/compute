// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

// Fused quantization/dequantization CustomExecutors.
//
// Pattern matching and subgraph rewriting for these executors happens during
// Builder.Optimize() in passes.QuantizeFusion (internal/gobackend/passes/fuse_quantize.go,
// priority 80), which attaches them via BindFusedQuantizeLinear, BindFusedConvertSubInt32,
// and BindFusedDequantizeInt32Affine.

// Arch-specific / SIMD kernel hooks populated in fuse_quantize_{simd,amd64,arm64}.go.
var (
	quantizeLinearF32ToU8Kernel func(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool)
	quantizeLinearF32ToI8Kernel func(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool)

	convertSubU8ToI32Kernel func(src []uint8, dst []int32, zp int32)
	convertSubI8ToI32Kernel func(src []int8, dst []int32, zp int32)

	dequantI32AffineScalarKernel func(src []int32, dst []float32, scale, bias float32, hasBias bool)
	dequantI32AffineInner1Kernel func(src []int32, dst []float32, scale, bias []float32, outer, C int, scaleScalar, biasScalar, hasBias bool)
)

const (
	quantizeFusionMinParallelElems = 65536
	quantizeFusionParallelBlock    = 64
)

type fusedQuantizeLinearData struct {
	dstDType dtypes.DType
	hasZP    bool
	isMul    bool
}

type fusedConvertSubInt32Data struct {
	srcDType dtypes.DType
}

type fusedDequantizeAffineData struct {
	hasBias   bool
	scaleAxis int // -1 for scalar, >= 0 for per-channel axis
	biasAxis  int // -1 for scalar, >= 0 for per-channel axis (only valid when hasBias)
}

// BindFusedQuantizeLinear configures node to execute the fused QuantizeLinear
// CustomExecutor (`Float32 -> Uint8|Int8`). Called by passes.QuantizeFusion
// (internal/gobackend/passes/fuse_quantize.go, priority 80) during Builder.Optimize().
func BindFusedQuantizeLinear(
	node, xNode, scaleNode, zpNode, loNode, hiNode *gobackend.Node,
	dstDType dtypes.DType,
	isMul bool,
) {
	if zpNode != nil {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, zpNode, loNode, hiNode}
	} else {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, loNode, hiNode}
	}
	node.Data = &fusedQuantizeLinearData{
		dstDType: dstDType,
		hasZP:    zpNode != nil,
		isMul:    isMul,
	}
	node.CustomExecutor = execFusedQuantizeLinear
}

// BindFusedConvertSubInt32 configures node to execute the fused ConvertDType+Sub
// CustomExecutor (`Uint8|Int8 -> Int32 - zp`). Called by passes.QuantizeFusion
// (internal/gobackend/passes/fuse_quantize.go, priority 80) during Builder.Optimize().
func BindFusedConvertSubInt32(node, xNode, zpNode *gobackend.Node, srcDType dtypes.DType) {
	node.Inputs = []*gobackend.Node{xNode, zpNode}
	node.Data = &fusedConvertSubInt32Data{srcDType: srcDType}
	node.CustomExecutor = execFusedConvertSubInt32
}

// BindFusedDequantizeInt32Affine configures node to execute the fused DequantizeInt32Affine
// CustomExecutor (`Int32 -> Float32 * scale [+ bias]`). Called by passes.QuantizeFusion
// (internal/gobackend/passes/fuse_quantize.go, priority 80) during Builder.Optimize().
func BindFusedDequantizeInt32Affine(node, xNode, scaleNode, biasNode *gobackend.Node, scaleAxis, biasAxis int) {
	if biasNode != nil {
		node.Inputs = []*gobackend.Node{xNode, scaleNode, biasNode}
	} else {
		node.Inputs = []*gobackend.Node{xNode, scaleNode}
	}
	node.Data = &fusedDequantizeAffineData{
		hasBias:   biasNode != nil,
		scaleAxis: scaleAxis,
		biasAxis:  biasAxis,
	}
	node.CustomExecutor = execFusedDequantizeInt32Affine
}

// --- Executors ---

// execFusedQuantizeLinear executes a fused QuantizeLinear subgraph matched and bound
// by passes.QuantizeFusion (internal/gobackend/passes/fuse_quantize.go).
func execFusedQuantizeLinear(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedQuantizeLinearData)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = cfg.dstDType

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	src := xBuf.Flat.([]float32)
	scale := inputs[1].Flat.([]float32)[0]
	var zp, lo, hi float32
	if cfg.hasZP {
		zp = inputs[2].Flat.([]float32)[0]
		lo = inputs[3].Flat.([]float32)[0]
		hi = inputs[4].Flat.([]float32)[0]
	} else {
		lo = inputs[2].Flat.([]float32)[0]
		hi = inputs[3].Flat.([]float32)[0]
	}

	n := len(src)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	if cfg.dstDType == dtypes.Uint8 {
		dst := output.Flat.([]uint8)
		runChunk := func(start, end int) {
			if quantizeLinearF32ToU8Kernel != nil {
				quantizeLinearF32ToU8Kernel(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
				return
			}
			quantizeLinearF32ToU8Scalar(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				loIdx := bStart * quantizeFusionParallelBlock
				hiIdx := min(bEnd*quantizeFusionParallelBlock, n)
				runChunk(loIdx, hiIdx)
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	dst := output.Flat.([]int8)
	runChunk := func(start, end int) {
		if quantizeLinearF32ToI8Kernel != nil {
			quantizeLinearF32ToI8Kernel(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
			return
		}
		quantizeLinearF32ToI8Scalar(src[start:end], dst[start:end], scale, zp, lo, hi, cfg.isMul)
	}
	if useParallel {
		numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
		minBlocks := max(1, 32768/quantizeFusionParallelBlock)
		backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
			loIdx := bStart * quantizeFusionParallelBlock
			hiIdx := min(bEnd*quantizeFusionParallelBlock, n)
			runChunk(loIdx, hiIdx)
		})
	} else {
		runChunk(0, n)
	}
	return output, nil
}

func quantizeLinearF32ToU8Scalar(src []float32, dst []uint8, scale, zp, lo, hi float32, isMul bool) {
	for i, x := range src {
		var v float32
		if isMul {
			v = x * scale
		} else {
			v = x / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = uint8(v)
	}
}

func quantizeLinearF32ToI8Scalar(src []float32, dst []int8, scale, zp, lo, hi float32, isMul bool) {
	for i, x := range src {
		var v float32
		if isMul {
			v = x * scale
		} else {
			v = x / scale
		}
		v = float32(math.RoundToEven(float64(v))) + zp
		v = min(max(v, lo), hi)
		dst[i] = int8(v)
	}
}

// execFusedConvertSubInt32 executes a fused Sub(ConvertDType(x, Int32), zp) subgraph
// matched and bound by passes.QuantizeFusion (internal/gobackend/passes/fuse_quantize.go).
func execFusedConvertSubInt32(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedConvertSubInt32Data)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = dtypes.Int32

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	zp := inputs[1].Flat.([]int32)[0]
	dst := output.Flat.([]int32)
	n := len(dst)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	if cfg.srcDType == dtypes.Uint8 {
		src := xBuf.Flat.([]uint8)
		runChunk := func(start, end int) {
			if convertSubU8ToI32Kernel != nil {
				convertSubU8ToI32Kernel(src[start:end], dst[start:end], zp)
				return
			}
			for i := start; i < end; i++ {
				dst[i] = int32(src[i]) - zp
			}
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	src := xBuf.Flat.([]int8)
	runChunk := func(start, end int) {
		if convertSubI8ToI32Kernel != nil {
			convertSubI8ToI32Kernel(src[start:end], dst[start:end], zp)
			return
		}
		for i := start; i < end; i++ {
			dst[i] = int32(src[i]) - zp
		}
	}
	if useParallel {
		numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
		minBlocks := max(1, 32768/quantizeFusionParallelBlock)
		backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
			runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
		})
	} else {
		runChunk(0, n)
	}
	return output, nil
}

// execFusedDequantizeInt32Affine executes a fused [Add(]Mul(ConvertDType(x, Float32), scale)[, bias)]
// subgraph matched and bound by passes.QuantizeFusion (internal/gobackend/passes/fuse_quantize.go).
func execFusedDequantizeInt32Affine(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) (*gobackend.Buffer, error) {
	cfg := node.Data.(*fusedDequantizeAffineData)
	xBuf := inputs[0]
	outShape := xBuf.RawShape.Clone()
	outShape.DType = dtypes.Float32

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	src := xBuf.Flat.([]int32)
	dst := output.Flat.([]float32)
	scaleFlat := inputs[1].Flat.([]float32)
	var biasFlat []float32
	if cfg.hasBias {
		biasFlat = inputs[2].Flat.([]float32)
	}

	chAxis := cfg.scaleAxis
	if chAxis < 0 && cfg.hasBias {
		chAxis = cfg.biasAxis
	}

	n := len(src)
	useParallel := backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() &&
		n >= quantizeFusionMinParallelElems && !backend.Scheduler.IsBusy()

	// Case 1: Both scale and (optional) bias are scalars.
	if chAxis < 0 {
		s := scaleFlat[0]
		var b float32
		if cfg.hasBias {
			b = biasFlat[0]
		}
		runChunk := func(start, end int) {
			if dequantI32AffineScalarKernel != nil {
				dequantI32AffineScalarKernel(src[start:end], dst[start:end], s, b, cfg.hasBias)
				return
			}
			dequantI32AffineScalarFallback(src[start:end], dst[start:end], s, b, cfg.hasBias)
		}
		if useParallel {
			numBlocks := (n + quantizeFusionParallelBlock - 1) / quantizeFusionParallelBlock
			minBlocks := max(1, 32768/quantizeFusionParallelBlock)
			backend.Scheduler.ParallelizeChunks(numBlocks, minBlocks, func(bStart, bEnd int) {
				runChunk(bStart*quantizeFusionParallelBlock, min(bEnd*quantizeFusionParallelBlock, n))
			})
		} else {
			runChunk(0, n)
		}
		return output, nil
	}

	// Case 2: Per-channel along chAxis (outer, C, inner).
	dims := xBuf.RawShape.Dimensions
	outer := 1
	for i := range chAxis {
		outer *= dims[i]
	}
	C := dims[chAxis]
	inner := 1
	for i := chAxis + 1; i < len(dims); i++ {
		inner *= dims[i]
	}

	scaleScalar := cfg.scaleAxis < 0
	biasScalar := !cfg.hasBias || cfg.biasAxis < 0

	if inner == 1 {
		runRows := func(rStart, rEnd int) {
			off := rStart * C
			rows := rEnd - rStart
			if dequantI32AffineInner1Kernel != nil {
				dequantI32AffineInner1Kernel(src[off:off+rows*C], dst[off:off+rows*C], scaleFlat, biasFlat, rows, C, scaleScalar, biasScalar, cfg.hasBias)
				return
			}
			dequantI32AffineInner1Fallback(src[off:off+rows*C], dst[off:off+rows*C], scaleFlat, biasFlat, rows, C, scaleScalar, biasScalar, cfg.hasBias)
		}
		if useParallel && outer > 1 {
			backend.Scheduler.ParallelizeChunks(outer, 1, runRows)
		} else {
			runRows(0, outer)
		}
		return output, nil
	}

	// NCHW-style planes: (outer * C) contiguous planes of length inner.
	totalPlanes := outer * C
	runPlanes := func(pStart, pEnd int) {
		for p := pStart; p < pEnd; p++ {
			c := p % C
			s := scaleFlat[0]
			if !scaleScalar {
				s = scaleFlat[c]
			}
			var b float32
			if cfg.hasBias {
				if biasScalar {
					b = biasFlat[0]
				} else {
					b = biasFlat[c]
				}
			}
			off := p * inner
			if dequantI32AffineScalarKernel != nil {
				dequantI32AffineScalarKernel(src[off:off+inner], dst[off:off+inner], s, b, cfg.hasBias)
			} else {
				dequantI32AffineScalarFallback(src[off:off+inner], dst[off:off+inner], s, b, cfg.hasBias)
			}
		}
	}
	if useParallel && totalPlanes > 1 {
		minPlanes := max(1, 32768/max(1, inner))
		backend.Scheduler.ParallelizeChunks(totalPlanes, minPlanes, runPlanes)
	} else {
		runPlanes(0, totalPlanes)
	}
	return output, nil
}

func dequantI32AffineScalarFallback(src []int32, dst []float32, scale, bias float32, hasBias bool) {
	if hasBias {
		for i, v := range src {
			dst[i] = float32(float32(v)*scale) + bias
		}
		return
	}
	for i, v := range src {
		dst[i] = float32(v) * scale
	}
}

func dequantI32AffineInner1Fallback(src []int32, dst []float32, scale, bias []float32, outer, C int, scaleScalar, biasScalar, hasBias bool) {
	for o := range outer {
		base := o * C
		for c := range C {
			s := scale[0]
			if !scaleScalar {
				s = scale[c]
			}
			v := float32(float32(src[base+c]) * s)
			if hasBias {
				if biasScalar {
					v += bias[0]
				} else {
					v += bias[c]
				}
			}
			dst[base+c] = v
		}
	}
}
