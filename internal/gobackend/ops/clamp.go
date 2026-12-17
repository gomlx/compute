// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops

import (
	"cmp"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/pkg/errors"
)

// clampSIMDFn is set by clamp_simd.go when built with Go SIMD.
// Returns true if handled.
var clampSIMDFn func(backend *gobackend.Backend, minBuf, xBuf, maxBuf, outBuf *gobackend.Buffer) bool

const clampMinParallelSize = 32768

func init() {
	gobackend.RegisterClamp.Register(Clamp, gobackend.PriorityGeneric)
	gobackend.SetNodeExecutor(compute.OpTypeClamp, gobackend.PriorityGeneric, execClamp)
}

// Clamp returns the element-wise clamping operation: min(max(x, minV), maxV).
//
// The values max and min can either be a scalar or have the same shape as x.
func Clamp(f *gobackend.Function, minV, x, maxV compute.Value) (compute.Value, error) {
	inputs, err := f.VerifyAndCastValues("Clamp", minV, x, maxV)
	if err != nil {
		return nil, errors.WithMessagef(err, "gobackend.Backend %q: failed Clamp", gobackend.BackendName)
	}
	minNode, xNode, maxNode := inputs[0], inputs[1], inputs[2]
	dt := xNode.Shape.DType
	if minNode.Shape.DType == dt && maxNode.Shape.DType == dt &&
		!dt.IsComplex() && dt != dtypes.Bool &&
		(minNode.Shape.IsScalar() || minNode.Shape.Equal(xNode.Shape)) &&
		(maxNode.Shape.IsScalar() || maxNode.Shape.Equal(xNode.Shape)) {
		node, _ := f.GetOrCreateNode(compute.OpTypeClamp, xNode.Shape, []*gobackend.Node{minNode, xNode, maxNode}, nil)
		return node, nil
	}

	clamped, err := f.Max(minV, x)
	if err != nil {
		return nil, errors.WithMessagef(err, "gobackend.Backend %q: failed Clamp", gobackend.BackendName)
	}
	clamped, err = f.Min(clamped, maxV)
	if err != nil {
		return nil, errors.WithMessagef(err, "gobackend.Backend %q: failed Clamp", gobackend.BackendName)
	}
	return clamped, nil
}

func execClamp(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	minBuf, xBuf, maxBuf := inputs[0], inputs[1], inputs[2]
	outShape := xBuf.RawShape

	var output *gobackend.Buffer
	if inputsOwned[1] {
		output = xBuf
		inputs[1] = nil
	} else if inputsOwned[0] && minBuf.RawShape.Equal(outShape) {
		output = minBuf
		inputs[0] = nil
	} else if inputsOwned[2] && maxBuf.RawShape.Equal(outShape) {
		output = maxBuf
		inputs[2] = nil
	} else {
		var err error
		output, err = backend.GetBuffer(outShape)
		if err != nil {
			return nil, err
		}
	}

	if backend.NoOps || outShape.Size() == 0 {
		return output, nil
	}

	if clampSIMDFn != nil && clampSIMDFn(backend, minBuf, xBuf, maxBuf, output) {
		return output, nil
	}

	switch outShape.DType {
	case dtypes.Float32:
		execClampOrdered(backend, minBuf.Flat.([]float32), xBuf.Flat.([]float32), maxBuf.Flat.([]float32), output.Flat.([]float32), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Float64:
		execClampOrdered(backend, minBuf.Flat.([]float64), xBuf.Flat.([]float64), maxBuf.Flat.([]float64), output.Flat.([]float64), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Int8:
		execClampOrdered(backend, minBuf.Flat.([]int8), xBuf.Flat.([]int8), maxBuf.Flat.([]int8), output.Flat.([]int8), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Int16:
		execClampOrdered(backend, minBuf.Flat.([]int16), xBuf.Flat.([]int16), maxBuf.Flat.([]int16), output.Flat.([]int16), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Int32:
		execClampOrdered(backend, minBuf.Flat.([]int32), xBuf.Flat.([]int32), maxBuf.Flat.([]int32), output.Flat.([]int32), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Int64:
		execClampOrdered(backend, minBuf.Flat.([]int64), xBuf.Flat.([]int64), maxBuf.Flat.([]int64), output.Flat.([]int64), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Uint8:
		execClampOrdered(backend, minBuf.Flat.([]uint8), xBuf.Flat.([]uint8), maxBuf.Flat.([]uint8), output.Flat.([]uint8), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Uint16:
		execClampOrdered(backend, minBuf.Flat.([]uint16), xBuf.Flat.([]uint16), maxBuf.Flat.([]uint16), output.Flat.([]uint16), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Uint32:
		execClampOrdered(backend, minBuf.Flat.([]uint32), xBuf.Flat.([]uint32), maxBuf.Flat.([]uint32), output.Flat.([]uint32), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Uint64:
		execClampOrdered(backend, minBuf.Flat.([]uint64), xBuf.Flat.([]uint64), maxBuf.Flat.([]uint64), output.Flat.([]uint64), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.Float16:
		execClampFloat16(backend, minBuf.Flat.([]float16.Float16), xBuf.Flat.([]float16.Float16), maxBuf.Flat.([]float16.Float16), output.Flat.([]float16.Float16), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	case dtypes.BFloat16:
		execClampBFloat16(backend, minBuf.Flat.([]bfloat16.BFloat16), xBuf.Flat.([]bfloat16.BFloat16), maxBuf.Flat.([]bfloat16.BFloat16), output.Flat.([]bfloat16.BFloat16), minBuf.RawShape.IsScalar(), maxBuf.RawShape.IsScalar())
	default:
		return nil, errors.Errorf("Clamp: unsupported dtype %s", outShape.DType)
	}
	return output, nil
}

func execClampOrdered[T cmp.Ordered](backend *gobackend.Backend, minS, xS, maxS, outS []T, minScalar, maxScalar bool) {
	n := len(xS)
	runChunk := func(start, end int) {
		switch {
		case minScalar && maxScalar:
			lo, hi := minS[0], maxS[0]
			for i := start; i < end; i++ {
				v := xS[i]
				if v < lo {
					v = lo
				}
				if v > hi {
					v = hi
				}
				outS[i] = v
			}
		case minScalar:
			lo := minS[0]
			for i := start; i < end; i++ {
				v := xS[i]
				if v < lo {
					v = lo
				}
				if hi := maxS[i]; v > hi {
					v = hi
				}
				outS[i] = v
			}
		case maxScalar:
			hi := maxS[0]
			for i := start; i < end; i++ {
				v := xS[i]
				if lo := minS[i]; v < lo {
					v = lo
				}
				if v > hi {
					v = hi
				}
				outS[i] = v
			}
		default:
			for i := start; i < end; i++ {
				v := xS[i]
				if lo := minS[i]; v < lo {
					v = lo
				}
				if hi := maxS[i]; v > hi {
					v = hi
				}
				outS[i] = v
			}
		}
	}
	if n >= clampMinParallelSize && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		backend.Scheduler.ParallelizeChunks(n, clampMinParallelSize/2, runChunk)
	} else {
		runChunk(0, n)
	}
}

const clampHalfFallbackTile = 1024

func execClampHalf[T any](
	backend *gobackend.Backend,
	minS, xS, maxS, outS []T,
	minScalar, maxScalar bool,
	toF32 func(dst []float32, src []T),
	fromF32 func(dst []T, src []float32),
) {
	n := len(xS)
	var scalarLo, scalarHi float32
	if minScalar {
		var tmp [1]float32
		toF32(tmp[:], minS[:1])
		scalarLo = tmp[0]
	}
	if maxScalar {
		var tmp [1]float32
		toF32(tmp[:], maxS[:1])
		scalarHi = tmp[0]
	}
	runChunk := func(start, end int) {
		var xBuf [clampHalfFallbackTile]float32
		var loBuf [clampHalfFallbackTile]float32
		var hiBuf [clampHalfFallbackTile]float32
		for p := start; p < end; p += clampHalfFallbackTile {
			tile := min(clampHalfFallbackTile, end-p)
			xt := xBuf[:tile]
			toF32(xt, xS[p:p+tile])
			switch {
			case minScalar && maxScalar:
				for i, v := range xt {
					if v < scalarLo {
						v = scalarLo
					}
					if v > scalarHi {
						v = scalarHi
					}
					xt[i] = v
				}
			case minScalar:
				ht := hiBuf[:tile]
				toF32(ht, maxS[p:p+tile])
				for i, v := range xt {
					if v < scalarLo {
						v = scalarLo
					}
					if v > ht[i] {
						v = ht[i]
					}
					xt[i] = v
				}
			case maxScalar:
				lt := loBuf[:tile]
				toF32(lt, minS[p:p+tile])
				for i, v := range xt {
					if v < lt[i] {
						v = lt[i]
					}
					if v > scalarHi {
						v = scalarHi
					}
					xt[i] = v
				}
			default:
				lt := loBuf[:tile]
				ht := hiBuf[:tile]
				toF32(lt, minS[p:p+tile])
				toF32(ht, maxS[p:p+tile])
				for i, v := range xt {
					if v < lt[i] {
						v = lt[i]
					}
					if v > ht[i] {
						v = ht[i]
					}
					xt[i] = v
				}
			}
			fromF32(outS[p:p+tile], xt)
		}
	}
	if n >= clampMinParallelSize && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		backend.Scheduler.ParallelizeChunks(n, clampMinParallelSize/2, runChunk)
	} else {
		runChunk(0, n)
	}
}

func execClampFloat16(backend *gobackend.Backend, minS, xS, maxS, outS []float16.Float16, minScalar, maxScalar bool) {
	conv := gobackend.ActiveHalfSliceConverters()
	execClampHalf(backend, minS, xS, maxS, outS, minScalar, maxScalar, conv.Float16ToFloat32, conv.Float32ToFloat16)
}

func execClampBFloat16(backend *gobackend.Backend, minS, xS, maxS, outS []bfloat16.BFloat16, minScalar, maxScalar bool) {
	conv := gobackend.ActiveHalfSliceConverters()
	execClampHalf(backend, minS, xS, maxS, outS, minScalar, maxScalar, conv.BFloat16ToFloat32, conv.Float32ToBFloat16)
}
