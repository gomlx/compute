// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/pkg/errors"
)

func init() {
	gobackend.RegisterFusedRoPE.Register(FusedRoPE, gobackend.PriorityGeneric)
	gobackend.SetNodeExecutor(compute.OpTypeFusedRoPE, gobackend.PriorityTyped, execFusedRoPE)
}

type nodeFusedRoPE struct {
	seqAxis     int
	interleaved bool
	dimStart    int
	inverse     bool
}

func (d *nodeFusedRoPE) EqualNodeData(other gobackend.NodeDataComparable) bool {
	o := other.(*nodeFusedRoPE)
	return d.seqAxis == o.seqAxis && d.interleaved == o.interleaved &&
		d.dimStart == o.dimStart && d.inverse == o.inverse
}

// FusedRoPE builds a fused Rotary Position Embedding node in gobackend.
func FusedRoPE(f *gobackend.Function, x, cos, sin compute.Value, config compute.FusedRoPEConfig) (compute.Value, error) {
	inputs, err := f.VerifyAndCastValues("FusedRoPE", x, cos, sin)
	if err != nil {
		return nil, err
	}
	xNode, cosNode, sinNode := inputs[0], inputs[1], inputs[2]
	outShape, err := shapeinference.FusedRoPE(xNode.Shape, cosNode.Shape, sinNode.Shape, config)
	if err != nil {
		return nil, err
	}
	seqAxis := config.SeqAxis
	if seqAxis < 0 {
		seqAxis += xNode.Shape.Rank()
	}
	data := &nodeFusedRoPE{
		seqAxis:     seqAxis,
		interleaved: config.Interleaved,
		dimStart:    config.DimStart,
		inverse:     config.Inverse,
	}
	node, _ := f.GetOrCreateNode(compute.OpTypeFusedRoPE, outShape, inputs, data)
	return node, nil
}

// computeRoPECosRowStrides maps each axis d in [0, rank-1) of x to the row-stride
// (in units of rotaryHalfDim rows) inside the flat cos/sin table.
func computeRoPECosRowStrides(xDims, cosDims []int, seqAxis int) ([]int, error) {
	rank := len(xDims)
	cosRank := len(cosDims)
	numOuterAxes := rank - 1

	// Row strides in cos (excluding its last rotaryHalfDim axis).
	cosRowDims := cosDims[:cosRank-1]
	cosStrides := make([]int, len(cosRowDims))
	stride := 1
	for d := len(cosRowDims) - 1; d >= 0; d-- {
		cosStrides[d] = stride
		stride *= cosRowDims[d]
	}

	xToCos := make([]int, numOuterAxes)
	switch {
	case cosRank == 2:
		if cosDims[0] != 1 && cosDims[0] != xDims[seqAxis] {
			return nil, errors.Errorf("FusedRoPE: runtime cos seq dim %d != x seq dim %d", cosDims[0], xDims[seqAxis])
		}
		if cosDims[0] > 1 {
			xToCos[seqAxis] = cosStrides[0]
		}
	case cosRank == seqAxis+2:
		for d := range seqAxis + 1 {
			if cosDims[d] != 1 && cosDims[d] != xDims[d] {
				return nil, errors.Errorf("FusedRoPE: runtime cos dim[%d]=%d != x dim[%d]=%d", d, cosDims[d], d, xDims[d])
			}
			if cosDims[d] > 1 {
				xToCos[d] = cosStrides[d]
			}
		}
	case cosRank == rank:
		for d := range numOuterAxes {
			if cosDims[d] != 1 && cosDims[d] != xDims[d] {
				return nil, errors.Errorf("FusedRoPE: runtime cos dim[%d]=%d != x dim[%d]=%d", d, cosDims[d], d, xDims[d])
			}
			if cosDims[d] > 1 {
				xToCos[d] = cosStrides[d]
			}
		}
	default:
		return nil, errors.Errorf("FusedRoPE: unsupported cos rank %d for x rank %d", cosRank, rank)
	}
	return xToCos, nil
}

// ropeSplitHalfFloat32Fn and ropeInterleavedFloat32Fn are overridden by rope_simd*.go when built with Go SIMD.
var (
	ropeSplitHalfFloat32Fn   func(x, cos, sin, out []float32, halfDim int, inverse bool)
	ropeInterleavedFloat32Fn func(x, cos, sin, out []float32, halfDim int, inverse bool)
)

const ropeStackHalfDim = 512

type ropeHalfScratch struct {
	xBuf   [2 * ropeStackHalfDim]float32
	cosBuf [ropeStackHalfDim]float32
	sinBuf [ropeStackHalfDim]float32
}

// ropeHalfScratchPool pools per-chunk float32 scratch buffers used by half-precision
// RoPE row workers so indirect calls into ActiveHalfSliceConverters and SIMD rotation
// kernels do not heap-allocate 4–8 KB per chunk.
var ropeHalfScratchPool = sync.Pool{
	New: func() any {
		return new(ropeHalfScratch)
	},
}

func ropeFloat32Fn(interleaved bool) func(x, cos, sin, out []float32, halfDim int, inverse bool) {
	if interleaved {
		if ropeInterleavedFloat32Fn != nil {
			return ropeInterleavedFloat32Fn
		}
		return ropeInterleavedFloat32Scalar
	}
	if ropeSplitHalfFloat32Fn != nil {
		return ropeSplitHalfFloat32Fn
	}
	return ropeSplitHalfFloat32Scalar
}

// ropeCosIndexer maps a flat row index of x to the flat row index into cos/sin,
// with fast paths for constant (decode S=1) and single-active-axis (standard BSHD/BHSD) layouts.
type ropeCosIndexer struct {
	mode          int // 0=constant(0), 1=single-axis-no-mod, 2=single-axis-mod, 3=general
	inner         int
	dim           int
	stride        int
	outerDims     []int
	xToCosStrides []int
}

func newRoPECosIndexer(outerDims, xToCosStrides []int) ropeCosIndexer {
	activeAxis := -1
	activeCount := 0
	for d, s := range xToCosStrides {
		if s != 0 {
			activeAxis = d
			activeCount++
		}
	}
	if activeCount == 0 {
		return ropeCosIndexer{mode: 0}
	}
	if activeCount == 1 {
		inner := 1
		for d := activeAxis + 1; d < len(outerDims); d++ {
			inner *= outerDims[d]
		}
		outer := 1
		for d := 0; d < activeAxis; d++ {
			outer *= outerDims[d]
		}
		mode := 2
		if outer == 1 {
			mode = 1
		}
		return ropeCosIndexer{
			mode:   mode,
			inner:  inner,
			dim:    outerDims[activeAxis],
			stride: xToCosStrides[activeAxis],
		}
	}
	return ropeCosIndexer{
		mode:          3,
		outerDims:     outerDims,
		xToCosStrides: xToCosStrides,
	}
}

func (idx *ropeCosIndexer) cosRow(row int) int {
	switch idx.mode {
	case 0:
		return 0
	case 1:
		return (row / idx.inner) * idx.stride
	case 2:
		return ((row / idx.inner) % idx.dim) * idx.stride
	default:
		rem := row
		cosRow := 0
		for d := len(idx.outerDims) - 1; d >= 0; d-- {
			dim := idx.outerDims[d]
			coord := rem % dim
			rem /= dim
			cosRow += coord * idx.xToCosStrides[d]
		}
		return cosRow
	}
}

func ropeSplitHalfFloat32Scalar(x, cos, sin, out []float32, halfDim int, inverse bool) {
	x1 := x[:halfDim]
	x2 := x[halfDim : 2*halfDim]
	o1 := out[:halfDim]
	o2 := out[halfDim : 2*halfDim]
	if !inverse {
		for i := range halfDim {
			a, b := x1[i], x2[i]
			c, s := cos[i], sin[i]
			o1[i] = a*c - b*s
			o2[i] = a*s + b*c
		}
		return
	}
	for i := range halfDim {
		a, b := x1[i], x2[i]
		c, s := cos[i], sin[i]
		o1[i] = a*c + b*s
		o2[i] = b*c - a*s
	}
}

func ropeInterleavedFloat32Scalar(x, cos, sin, out []float32, halfDim int, inverse bool) {
	if !inverse {
		for i := range halfDim {
			a, b := x[2*i], x[2*i+1]
			c, s := cos[i], sin[i]
			out[2*i] = a*c - b*s
			out[2*i+1] = a*s + b*c
		}
		return
	}
	for i := range halfDim {
		a, b := x[2*i], x[2*i+1]
		c, s := cos[i], sin[i]
		out[2*i] = a*c + b*s
		out[2*i+1] = b*c - a*s
	}
}

func execFusedRoPE(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedRoPE)
	xBuf, cosBuf, sinBuf := inputs[0], inputs[1], inputs[2]
	xShape := xBuf.RawShape
	cosShape := cosBuf.RawShape

	acquireOutBuf := func() (*gobackend.Buffer, bool, error) {
		if len(inputsOwned) > 0 && inputsOwned[0] {
			inputs[0] = nil
			return xBuf, false, nil
		}
		buf, err := backend.GetBuffer(xShape)
		if err != nil {
			return nil, false, err
		}
		return buf, true, nil
	}

	if backend.NoOps || xShape.IsZeroSize() {
		outBuf, _, err := acquireOutBuf()
		return outBuf, err
	}

	switch xShape.DType {
	case dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16:
	default:
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedRoPE: unsupported dtype %s", xShape.DType)
	}

	rank := xShape.Rank()
	headDim := xShape.Dimensions[rank-1]
	rotaryHalfDim := cosShape.Dimensions[cosShape.Rank()-1]
	rotaryDim := 2 * rotaryHalfDim
	if data.dimStart+rotaryDim > headDim {
		return nil, errors.Errorf("FusedRoPE: DimStart(%d) + 2*rotaryHalfDim(%d) exceeds runtime headDim %d",
			data.dimStart, rotaryHalfDim, headDim)
	}

	outerDims := xShape.Dimensions[:rank-1]
	xToCosStrides, err := computeRoPECosRowStrides(xShape.Dimensions, cosShape.Dimensions, data.seqAxis)
	if err != nil {
		return nil, err
	}

	outBuf, allocatedOut, err := acquireOutBuf()
	if err != nil {
		return nil, err
	}

	cosIdx := newRoPECosIndexer(outerDims, xToCosStrides)
	totalRows := xShape.Size() / headDim

	totalElems := xShape.Size()
	runRows := func(fn func(rStart, rEnd int)) {
		if totalRows >= 64 && totalElems >= 65536 {
			minChunk := max(1, 4096/max(1, headDim))
			backend.Scheduler.ParallelizeChunks(totalRows, minChunk, fn)
		} else {
			fn(0, totalRows)
		}
	}

	switch xShape.DType {
	case dtypes.Float32:
		xFlat := xBuf.Flat.([]float32)
		outFlat := outBuf.Flat.([]float32)
		cosFlat := cosBuf.Flat.([]float32)
		sinFlat := sinBuf.Flat.([]float32)
		runRows(func(rStart, rEnd int) {
			ropeRowsFloat32(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
				headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
		})
	case dtypes.Float64:
		xFlat := xBuf.Flat.([]float64)
		outFlat := outBuf.Flat.([]float64)
		cosFlat := cosBuf.Flat.([]float64)
		sinFlat := sinBuf.Flat.([]float64)
		runRows(func(rStart, rEnd int) {
			ropeRowsFloat64(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
				headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
		})
	case dtypes.Float16:
		xFlat := xBuf.Flat.([]float16.Float16)
		outFlat := outBuf.Flat.([]float16.Float16)
		if cosShape.DType == dtypes.Float32 {
			cosFlat := cosBuf.Flat.([]float32)
			sinFlat := sinBuf.Flat.([]float32)
			runRows(func(rStart, rEnd int) {
				ropeRowsF16F32Tables(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
					headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
			})
		} else {
			cosFlat := cosBuf.Flat.([]float16.Float16)
			sinFlat := sinBuf.Flat.([]float16.Float16)
			runRows(func(rStart, rEnd int) {
				ropeRowsF16(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
					headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
			})
		}
	case dtypes.BFloat16:
		xFlat := xBuf.Flat.([]bfloat16.BFloat16)
		outFlat := outBuf.Flat.([]bfloat16.BFloat16)
		if cosShape.DType == dtypes.Float32 {
			cosFlat := cosBuf.Flat.([]float32)
			sinFlat := sinBuf.Flat.([]float32)
			runRows(func(rStart, rEnd int) {
				ropeRowsBF16F32Tables(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
					headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
			})
		} else {
			cosFlat := cosBuf.Flat.([]bfloat16.BFloat16)
			sinFlat := sinBuf.Flat.([]bfloat16.BFloat16)
			runRows(func(rStart, rEnd int) {
				ropeRowsBF16(xFlat, cosFlat, sinFlat, outFlat, rStart, rEnd, &cosIdx,
					headDim, data.dimStart, rotaryHalfDim, data.interleaved, data.inverse)
			})
		}
	default:
		if allocatedOut {
			backend.PutBuffer(outBuf)
		}
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedRoPE: unsupported dtype %s", xShape.DType)
	}
	return outBuf, nil
}

func ropeRowsFloat32(
	x, cos, sin, out []float32,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotDim := 2 * halfDim
	rotEnd := dimStart + rotDim
	rotFn := ropeFloat32Fn(interleaved)
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		rotStart := xBase + dimStart
		rotFn(x[rotStart:rotStart+rotDim], cos[cBase:cBase+halfDim], sin[cBase:cBase+halfDim], out[rotStart:rotStart+rotDim], halfDim, inverse)
	}
}

func ropeRowsFloat64(
	x, cos, sin, out []float64,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotEnd := dimStart + 2*halfDim
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		if interleaved {
			for i := range halfDim {
				idx1 := xBase + dimStart + 2*i
				idx2 := idx1 + 1
				x1, x2 := x[idx1], x[idx2]
				c, s := cos[cBase+i], sin[cBase+i]
				if inverse {
					s = -s
				}
				out[idx1] = x1*c - x2*s
				out[idx2] = x1*s + x2*c
			}
		} else {
			for i := range halfDim {
				idx1 := xBase + dimStart + i
				idx2 := idx1 + halfDim
				x1, x2 := x[idx1], x[idx2]
				c, s := cos[cBase+i], sin[cBase+i]
				if inverse {
					s = -s
				}
				out[idx1] = x1*c - x2*s
				out[idx2] = x1*s + x2*c
			}
		}
	}
}

func ropeRowsF16(
	x, cos, sin, out []float16.Float16,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotDim := 2 * halfDim
	rotEnd := dimStart + rotDim
	if halfDim <= ropeStackHalfDim {
		conv := gobackend.ActiveHalfSliceConverters()
		rotFn := ropeFloat32Fn(interleaved)
		scratch := ropeHalfScratchPool.Get().(*ropeHalfScratch)
		defer ropeHalfScratchPool.Put(scratch)
		xBuf := scratch.xBuf[:rotDim]
		cosBuf := scratch.cosBuf[:halfDim]
		sinBuf := scratch.sinBuf[:halfDim]
		lastCBase := -1
		for r := rStart; r < rEnd; r++ {
			xBase := r * headDim
			cBase := cosIdx.cosRow(r) * halfDim
			if !inPlace {
				if dimStart > 0 {
					copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
				}
				if rotEnd < headDim {
					copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
				}
			}
			if cBase != lastCBase {
				conv.Float16ToFloat32(cosBuf, cos[cBase:cBase+halfDim])
				conv.Float16ToFloat32(sinBuf, sin[cBase:cBase+halfDim])
				lastCBase = cBase
			}
			rotStart := xBase + dimStart
			conv.Float16ToFloat32(xBuf, x[rotStart:rotStart+rotDim])
			rotFn(xBuf, cosBuf, sinBuf, xBuf, halfDim, inverse)
			conv.Float32ToFloat16(out[rotStart:rotStart+rotDim], xBuf)
		}
		return
	}
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		for i := range halfDim {
			var idx1, idx2 int
			if interleaved {
				idx1 = xBase + dimStart + 2*i
				idx2 = idx1 + 1
			} else {
				idx1 = xBase + dimStart + i
				idx2 = idx1 + halfDim
			}
			x1, x2 := x[idx1].Float32(), x[idx2].Float32()
			c, s := cos[cBase+i].Float32(), sin[cBase+i].Float32()
			if inverse {
				s = -s
			}
			out[idx1] = float16.FromFloat32(x1*c - x2*s)
			out[idx2] = float16.FromFloat32(x1*s + x2*c)
		}
	}
}

func ropeRowsF16F32Tables(
	x []float16.Float16, cos, sin []float32, out []float16.Float16,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotDim := 2 * halfDim
	rotEnd := dimStart + rotDim
	if halfDim <= ropeStackHalfDim {
		conv := gobackend.ActiveHalfSliceConverters()
		rotFn := ropeFloat32Fn(interleaved)
		scratch := ropeHalfScratchPool.Get().(*ropeHalfScratch)
		defer ropeHalfScratchPool.Put(scratch)
		xBuf := scratch.xBuf[:rotDim]
		for r := rStart; r < rEnd; r++ {
			xBase := r * headDim
			cBase := cosIdx.cosRow(r) * halfDim
			if !inPlace {
				if dimStart > 0 {
					copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
				}
				if rotEnd < headDim {
					copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
				}
			}
			rotStart := xBase + dimStart
			conv.Float16ToFloat32(xBuf, x[rotStart:rotStart+rotDim])
			rotFn(xBuf, cos[cBase:cBase+halfDim], sin[cBase:cBase+halfDim], xBuf, halfDim, inverse)
			conv.Float32ToFloat16(out[rotStart:rotStart+rotDim], xBuf)
		}
		return
	}
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		for i := range halfDim {
			var idx1, idx2 int
			if interleaved {
				idx1 = xBase + dimStart + 2*i
				idx2 = idx1 + 1
			} else {
				idx1 = xBase + dimStart + i
				idx2 = idx1 + halfDim
			}
			x1, x2 := x[idx1].Float32(), x[idx2].Float32()
			c, s := cos[cBase+i], sin[cBase+i]
			if inverse {
				s = -s
			}
			out[idx1] = float16.FromFloat32(x1*c - x2*s)
			out[idx2] = float16.FromFloat32(x1*s + x2*c)
		}
	}
}

func ropeRowsBF16(
	x, cos, sin, out []bfloat16.BFloat16,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotDim := 2 * halfDim
	rotEnd := dimStart + rotDim
	if halfDim <= ropeStackHalfDim {
		conv := gobackend.ActiveHalfSliceConverters()
		rotFn := ropeFloat32Fn(interleaved)
		scratch := ropeHalfScratchPool.Get().(*ropeHalfScratch)
		defer ropeHalfScratchPool.Put(scratch)
		xBuf := scratch.xBuf[:rotDim]
		cosBuf := scratch.cosBuf[:halfDim]
		sinBuf := scratch.sinBuf[:halfDim]
		lastCBase := -1
		for r := rStart; r < rEnd; r++ {
			xBase := r * headDim
			cBase := cosIdx.cosRow(r) * halfDim
			if !inPlace {
				if dimStart > 0 {
					copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
				}
				if rotEnd < headDim {
					copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
				}
			}
			if cBase != lastCBase {
				conv.BFloat16ToFloat32(cosBuf, cos[cBase:cBase+halfDim])
				conv.BFloat16ToFloat32(sinBuf, sin[cBase:cBase+halfDim])
				lastCBase = cBase
			}
			rotStart := xBase + dimStart
			conv.BFloat16ToFloat32(xBuf, x[rotStart:rotStart+rotDim])
			rotFn(xBuf, cosBuf, sinBuf, xBuf, halfDim, inverse)
			conv.Float32ToBFloat16(out[rotStart:rotStart+rotDim], xBuf)
		}
		return
	}
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		for i := range halfDim {
			var idx1, idx2 int
			if interleaved {
				idx1 = xBase + dimStart + 2*i
				idx2 = idx1 + 1
			} else {
				idx1 = xBase + dimStart + i
				idx2 = idx1 + halfDim
			}
			x1, x2 := x[idx1].Float32(), x[idx2].Float32()
			c, s := cos[cBase+i].Float32(), sin[cBase+i].Float32()
			if inverse {
				s = -s
			}
			out[idx1] = bfloat16.FromFloat32(x1*c - x2*s)
			out[idx2] = bfloat16.FromFloat32(x1*s + x2*c)
		}
	}
}

func ropeRowsBF16F32Tables(
	x []bfloat16.BFloat16, cos, sin []float32, out []bfloat16.BFloat16,
	rStart, rEnd int,
	cosIdx *ropeCosIndexer,
	headDim, dimStart, halfDim int,
	interleaved, inverse bool,
) {
	inPlace := &x[0] == &out[0]
	rotDim := 2 * halfDim
	rotEnd := dimStart + rotDim
	if halfDim <= ropeStackHalfDim {
		conv := gobackend.ActiveHalfSliceConverters()
		rotFn := ropeFloat32Fn(interleaved)
		scratch := ropeHalfScratchPool.Get().(*ropeHalfScratch)
		defer ropeHalfScratchPool.Put(scratch)
		xBuf := scratch.xBuf[:rotDim]
		for r := rStart; r < rEnd; r++ {
			xBase := r * headDim
			cBase := cosIdx.cosRow(r) * halfDim
			if !inPlace {
				if dimStart > 0 {
					copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
				}
				if rotEnd < headDim {
					copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
				}
			}
			rotStart := xBase + dimStart
			conv.BFloat16ToFloat32(xBuf, x[rotStart:rotStart+rotDim])
			rotFn(xBuf, cos[cBase:cBase+halfDim], sin[cBase:cBase+halfDim], xBuf, halfDim, inverse)
			conv.Float32ToBFloat16(out[rotStart:rotStart+rotDim], xBuf)
		}
		return
	}
	for r := rStart; r < rEnd; r++ {
		xBase := r * headDim
		cBase := cosIdx.cosRow(r) * halfDim
		if !inPlace {
			if dimStart > 0 {
				copy(out[xBase:xBase+dimStart], x[xBase:xBase+dimStart])
			}
			if rotEnd < headDim {
				copy(out[xBase+rotEnd:xBase+headDim], x[xBase+rotEnd:xBase+headDim])
			}
		}
		for i := range halfDim {
			var idx1, idx2 int
			if interleaved {
				idx1 = xBase + dimStart + 2*i
				idx2 = idx1 + 1
			} else {
				idx1 = xBase + dimStart + i
				idx2 = idx1 + halfDim
			}
			x1, x2 := x[idx1].Float32(), x[idx2].Float32()
			c, s := cos[cBase+i], sin[cBase+i]
			if inverse {
				s = -s
			}
			out[idx1] = bfloat16.FromFloat32(x1*c - x2*s)
			out[idx2] = bfloat16.FromFloat32(x1*s + x2*c)
		}
	}
}
