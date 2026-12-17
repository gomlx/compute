// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package ops

import (
	"simd"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/support/simdmath"
)

func init() {
	clampSIMDFn = execClampSIMD
}

func execClampSIMD(backend *gobackend.Backend, minBuf, xBuf, maxBuf, outBuf *gobackend.Buffer) bool {
	minScalar := minBuf.RawShape.IsScalar()
	maxScalar := maxBuf.RawShape.IsScalar()
	switch xBuf.RawShape.DType {
	case dtypes.Float32:
		minS := minBuf.Flat.([]float32)
		xS := xBuf.Flat.([]float32)
		maxS := maxBuf.Flat.([]float32)
		outS := outBuf.Flat.([]float32)
		n := len(xS)
		runChunk := func(start, end int) {
			switch {
			case minScalar && maxScalar:
				simdClampSSFloat32(minS[0], xS[start:end], maxS[0], outS[start:end])
			case minScalar:
				simdClampSVFloat32(minS[0], xS[start:end], maxS[start:end], outS[start:end])
			case maxScalar:
				simdClampVSFloat32(minS[start:end], xS[start:end], maxS[0], outS[start:end])
			default:
				simdClampVVFloat32(minS[start:end], xS[start:end], maxS[start:end], outS[start:end])
			}
		}
		if n >= clampMinParallelSize && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			backend.Scheduler.ParallelizeChunks(n, clampMinParallelSize/2, runChunk)
		} else {
			runChunk(0, n)
		}
		return true

	case dtypes.Float64:
		minS := minBuf.Flat.([]float64)
		xS := xBuf.Flat.([]float64)
		maxS := maxBuf.Flat.([]float64)
		outS := outBuf.Flat.([]float64)
		n := len(xS)
		runChunk := func(start, end int) {
			switch {
			case minScalar && maxScalar:
				simdClampSSFloat64(minS[0], xS[start:end], maxS[0], outS[start:end])
			case minScalar:
				simdClampSVFloat64(minS[0], xS[start:end], maxS[start:end], outS[start:end])
			case maxScalar:
				simdClampVSFloat64(minS[start:end], xS[start:end], maxS[0], outS[start:end])
			default:
				simdClampVVFloat64(minS[start:end], xS[start:end], maxS[start:end], outS[start:end])
			}
		}
		if n >= clampMinParallelSize && backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			backend.Scheduler.ParallelizeChunks(n, clampMinParallelSize/2, runChunk)
		} else {
			runChunk(0, n)
		}
		return true
	case dtypes.Float16:
		conv := gobackend.ActiveHalfSliceConverters()
		execClampHalfSIMD(
			backend,
			minBuf.Flat.([]float16.Float16),
			xBuf.Flat.([]float16.Float16),
			maxBuf.Flat.([]float16.Float16),
			outBuf.Flat.([]float16.Float16),
			minScalar, maxScalar,
			conv.Float16ToFloat32, conv.Float32ToFloat16,
		)
		return true

	case dtypes.BFloat16:
		conv := gobackend.ActiveHalfSliceConverters()
		execClampHalfSIMD(
			backend,
			minBuf.Flat.([]bfloat16.BFloat16),
			xBuf.Flat.([]bfloat16.BFloat16),
			maxBuf.Flat.([]bfloat16.BFloat16),
			outBuf.Flat.([]bfloat16.BFloat16),
			minScalar, maxScalar,
			conv.BFloat16ToFloat32, conv.Float32ToBFloat16,
		)
		return true
	}
	return false
}

const clampHalfTileSize = 1024

func execClampHalfSIMD[T any](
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
		var xBuf [clampHalfTileSize]float32
		var loBuf [clampHalfTileSize]float32
		var hiBuf [clampHalfTileSize]float32
		for p := start; p < end; p += clampHalfTileSize {
			tile := min(clampHalfTileSize, end-p)
			xt := xBuf[:tile]
			toF32(xt, xS[p:p+tile])
			switch {
			case minScalar && maxScalar:
				simdClampSSFloat32(scalarLo, xt, scalarHi, xt)
			case minScalar:
				ht := hiBuf[:tile]
				toF32(ht, maxS[p:p+tile])
				simdClampSVFloat32(scalarLo, xt, ht, xt)
			case maxScalar:
				lt := loBuf[:tile]
				toF32(lt, minS[p:p+tile])
				simdClampVSFloat32(lt, xt, scalarHi, xt)
			default:
				lt := loBuf[:tile]
				ht := hiBuf[:tile]
				toF32(lt, minS[p:p+tile])
				toF32(ht, maxS[p:p+tile])
				simdClampVVFloat32(lt, xt, ht, xt)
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

func simdClampSSFloat32(lo float32, x []float32, hi float32, out []float32) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = x[n-1]
	vLo := simd.BroadcastFloat32s(lo)
	vHi := simd.BroadcastFloat32s(hi)
	vLen := vLo.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(x[i:]).Max(vLo).Min(vHi)
		v1 := simd.LoadFloat32s(x[i+vLen:]).Max(vLo).Min(vHi)
		v2 := simd.LoadFloat32s(x[i+vLen2:]).Max(vLo).Min(vHi)
		v3 := simd.LoadFloat32s(x[i+vLen3:]).Max(vLo).Min(vHi)
		v0.Store(out[i:])
		v1.Store(out[i+vLen:])
		v2.Store(out[i+vLen2:])
		v3.Store(out[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(x[i:]).Max(vLo).Min(vHi).Store(out[i:])
	}
	if i < n {
		vX, _ := simdmath.LoadFloat32sPart(x[i:])
		vX.Max(vLo).Min(vHi).StorePart(out[i:])
	}
}

func simdClampSVFloat32(lo float32, x, hi, out []float32) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = x[n-1]
	_ = hi[n-1]
	vLo := simd.BroadcastFloat32s(lo)
	vLen := vLo.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(x[i:]).Max(vLo).Min(simd.LoadFloat32s(hi[i:]))
		v1 := simd.LoadFloat32s(x[i+vLen:]).Max(vLo).Min(simd.LoadFloat32s(hi[i+vLen:]))
		v2 := simd.LoadFloat32s(x[i+vLen2:]).Max(vLo).Min(simd.LoadFloat32s(hi[i+vLen2:]))
		v3 := simd.LoadFloat32s(x[i+vLen3:]).Max(vLo).Min(simd.LoadFloat32s(hi[i+vLen3:]))
		v0.Store(out[i:])
		v1.Store(out[i+vLen:])
		v2.Store(out[i+vLen2:])
		v3.Store(out[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(x[i:]).Max(vLo).Min(simd.LoadFloat32s(hi[i:])).Store(out[i:])
	}
	if i < n {
		vX, _ := simdmath.LoadFloat32sPart(x[i:])
		vH, _ := simdmath.LoadFloat32sPart(hi[i:])
		vX.Max(vLo).Min(vH).StorePart(out[i:])
	}
}

func simdClampVSFloat32(lo, x []float32, hi float32, out []float32) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = lo[n-1]
	_ = x[n-1]
	vHi := simd.BroadcastFloat32s(hi)
	vLen := vHi.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(x[i:]).Max(simd.LoadFloat32s(lo[i:])).Min(vHi)
		v1 := simd.LoadFloat32s(x[i+vLen:]).Max(simd.LoadFloat32s(lo[i+vLen:])).Min(vHi)
		v2 := simd.LoadFloat32s(x[i+vLen2:]).Max(simd.LoadFloat32s(lo[i+vLen2:])).Min(vHi)
		v3 := simd.LoadFloat32s(x[i+vLen3:]).Max(simd.LoadFloat32s(lo[i+vLen3:])).Min(vHi)
		v0.Store(out[i:])
		v1.Store(out[i+vLen:])
		v2.Store(out[i+vLen2:])
		v3.Store(out[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(x[i:]).Max(simd.LoadFloat32s(lo[i:])).Min(vHi).Store(out[i:])
	}
	if i < n {
		vL, _ := simdmath.LoadFloat32sPart(lo[i:])
		vX, _ := simdmath.LoadFloat32sPart(x[i:])
		vX.Max(vL).Min(vHi).StorePart(out[i:])
	}
}

func simdClampVVFloat32(lo, x, hi, out []float32) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = lo[n-1]
	_ = x[n-1]
	_ = hi[n-1]
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat32s(x[i:]).Max(simd.LoadFloat32s(lo[i:])).Min(simd.LoadFloat32s(hi[i:]))
		v1 := simd.LoadFloat32s(x[i+vLen:]).Max(simd.LoadFloat32s(lo[i+vLen:])).Min(simd.LoadFloat32s(hi[i+vLen:]))
		v2 := simd.LoadFloat32s(x[i+vLen2:]).Max(simd.LoadFloat32s(lo[i+vLen2:])).Min(simd.LoadFloat32s(hi[i+vLen2:]))
		v3 := simd.LoadFloat32s(x[i+vLen3:]).Max(simd.LoadFloat32s(lo[i+vLen3:])).Min(simd.LoadFloat32s(hi[i+vLen3:]))
		v0.Store(out[i:])
		v1.Store(out[i+vLen:])
		v2.Store(out[i+vLen2:])
		v3.Store(out[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(x[i:]).Max(simd.LoadFloat32s(lo[i:])).Min(simd.LoadFloat32s(hi[i:])).Store(out[i:])
	}
	if i < n {
		vL, _ := simdmath.LoadFloat32sPart(lo[i:])
		vX, _ := simdmath.LoadFloat32sPart(x[i:])
		vH, _ := simdmath.LoadFloat32sPart(hi[i:])
		vX.Max(vL).Min(vH).StorePart(out[i:])
	}
}

func simdClampSSFloat64(lo float64, x []float64, hi float64, out []float64) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = x[n-1]
	vLo := simd.BroadcastFloat64s(lo)
	vHi := simd.BroadcastFloat64s(hi)
	vLen := vLo.Len()
	vLen2 := 2 * vLen
	vLen3 := 3 * vLen
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		v0 := simd.LoadFloat64s(x[i:]).Max(vLo).Min(vHi)
		v1 := simd.LoadFloat64s(x[i+vLen:]).Max(vLo).Min(vHi)
		v2 := simd.LoadFloat64s(x[i+vLen2:]).Max(vLo).Min(vHi)
		v3 := simd.LoadFloat64s(x[i+vLen3:]).Max(vLo).Min(vHi)
		v0.Store(out[i:])
		v1.Store(out[i+vLen:])
		v2.Store(out[i+vLen2:])
		v3.Store(out[i+vLen3:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Max(vLo).Min(vHi).Store(out[i:])
	}
	if i < n {
		vX, _ := simdmath.LoadFloat64sPart(x[i:])
		vX.Max(vLo).Min(vHi).StorePart(out[i:])
	}
}

func simdClampSVFloat64(lo float64, x, hi, out []float64) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = x[n-1]
	_ = hi[n-1]
	vLo := simd.BroadcastFloat64s(lo)
	vLen := vLo.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Max(vLo).Min(simd.LoadFloat64s(hi[i:])).Store(out[i:])
	}
	if i < n {
		vX, _ := simdmath.LoadFloat64sPart(x[i:])
		vH, _ := simdmath.LoadFloat64sPart(hi[i:])
		vX.Max(vLo).Min(vH).StorePart(out[i:])
	}
}

func simdClampVSFloat64(lo, x []float64, hi float64, out []float64) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = lo[n-1]
	_ = x[n-1]
	vHi := simd.BroadcastFloat64s(hi)
	vLen := vHi.Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Max(simd.LoadFloat64s(lo[i:])).Min(vHi).Store(out[i:])
	}
	if i < n {
		vL, _ := simdmath.LoadFloat64sPart(lo[i:])
		vX, _ := simdmath.LoadFloat64sPart(x[i:])
		vX.Max(vL).Min(vHi).StorePart(out[i:])
	}
}

func simdClampVVFloat64(lo, x, hi, out []float64) {
	n := len(out)
	if n == 0 {
		return
	}
	_ = lo[n-1]
	_ = x[n-1]
	_ = hi[n-1]
	vLen := simd.BroadcastFloat64s(0).Len()
	i := 0
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat64s(x[i:]).Max(simd.LoadFloat64s(lo[i:])).Min(simd.LoadFloat64s(hi[i:])).Store(out[i:])
	}
	if i < n {
		vL, _ := simdmath.LoadFloat64sPart(lo[i:])
		vX, _ := simdmath.LoadFloat64sPart(x[i:])
		vH, _ := simdmath.LoadFloat64sPart(hi[i:])
		vX.Max(vL).Min(vH).StorePart(out[i:])
	}
}
