// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package ops

import (
	"math"
	"simd/archsimd"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsNEONAllowed {
		gobackend.SetNodeExecutor(compute.OpTypeRound, gobackend.PriorityNEON, execRoundNEON)
		gobackend.SetNodeExecutor(compute.OpTypeFloor, gobackend.PriorityNEON, execFloorNEON)
		gobackend.SetNodeExecutor(compute.OpTypeCeil, gobackend.PriorityNEON, execCeilNEON)
	}
}

func runHalfTiledUnaryF32NEON(
	backend *gobackend.Backend,
	input, output *gobackend.Buffer,
	fnF32 func(in, out []float32),
	fnF64 func(in, out []float64),
) (*gobackend.Buffer, error) {
	if backend.NoOps {
		return output, nil
	}
	n := input.RawShape.Size()
	parallelizeSimpleSIMDUnary(backend, n, func(start, end int) {
		switch input.RawShape.DType {
		case dtypes.Float32:
			fnF32(input.Flat.([]float32)[start:end], output.Flat.([]float32)[start:end])
		case dtypes.Float64:
			fnF64(input.Flat.([]float64)[start:end], output.Flat.([]float64)[start:end])
		case dtypes.Float16:
			inS := input.Flat.([]float16.Float16)[start:end]
			outS := output.Flat.([]float16.Float16)[start:end]
			conv := gobackend.ActiveHalfSliceConverters()
			var buf [1024]float32
			for off := 0; off < len(inS); off += len(buf) {
				cnt := min(len(buf), len(inS)-off)
				tile := buf[:cnt]
				conv.Float16ToFloat32(tile, inS[off:off+cnt])
				fnF32(tile, tile)
				conv.Float32ToFloat16(outS[off:off+cnt], tile)
			}
		case dtypes.BFloat16:
			inS := input.Flat.([]bfloat16.BFloat16)[start:end]
			outS := output.Flat.([]bfloat16.BFloat16)[start:end]
			conv := gobackend.ActiveHalfSliceConverters()
			var buf [1024]float32
			for off := 0; off < len(inS); off += len(buf) {
				cnt := min(len(buf), len(inS)-off)
				tile := buf[:cnt]
				conv.BFloat16ToFloat32(tile, inS[off:off+cnt])
				fnF32(tile, tile)
				conv.Float32ToBFloat16(outS[off:off+cnt], tile)
			}
		}
	})
	return output, nil
}

func prepareFloatUnaryNEON(backend *gobackend.Backend, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, *gobackend.Buffer, error) {
	switch inputs[0].RawShape.DType {
	case dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16:
	default:
		return nil, nil, gobackend.ErrFallback
	}
	return unaryOperandAndOutput(backend, inputs, inputsOwned)
}

func execRoundNEON(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryNEON(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32NEON(backend, input, output, roundF32NEON, roundF64NEON)
}

func execFloorNEON(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryNEON(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32NEON(backend, input, output, floorF32NEON, floorF64NEON)
}

func execCeilNEON(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryNEON(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32NEON(backend, input, output, ceilF32NEON, ceilF64NEON)
}

func roundF32NEON(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x4(in[i:]).Round().Store(out[i:])
		archsimd.LoadFloat32x4(in[i+4:]).Round().Store(out[i+4:])
		archsimd.LoadFloat32x4(in[i+8:]).Round().Store(out[i+8:])
		archsimd.LoadFloat32x4(in[i+12:]).Round().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat32x4(in[i:]).Round().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.RoundToEven(float64(in[i])))
	}
}

func floorF32NEON(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x4(in[i:]).Floor().Store(out[i:])
		archsimd.LoadFloat32x4(in[i+4:]).Floor().Store(out[i+4:])
		archsimd.LoadFloat32x4(in[i+8:]).Floor().Store(out[i+8:])
		archsimd.LoadFloat32x4(in[i+12:]).Floor().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat32x4(in[i:]).Floor().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Floor(float64(in[i])))
	}
}

func ceilF32NEON(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x4(in[i:]).Ceil().Store(out[i:])
		archsimd.LoadFloat32x4(in[i+4:]).Ceil().Store(out[i+4:])
		archsimd.LoadFloat32x4(in[i+8:]).Ceil().Store(out[i+8:])
		archsimd.LoadFloat32x4(in[i+12:]).Ceil().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat32x4(in[i:]).Ceil().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Ceil(float64(in[i])))
	}
}

func roundF64NEON(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x2(in[i:]).Round().Store(out[i:])
		archsimd.LoadFloat64x2(in[i+2:]).Round().Store(out[i+2:])
		archsimd.LoadFloat64x2(in[i+4:]).Round().Store(out[i+4:])
		archsimd.LoadFloat64x2(in[i+6:]).Round().Store(out[i+6:])
	}
	for ; i+2 <= n; i += 2 {
		archsimd.LoadFloat64x2(in[i:]).Round().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.RoundToEven(in[i])
	}
}

func floorF64NEON(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x2(in[i:]).Floor().Store(out[i:])
		archsimd.LoadFloat64x2(in[i+2:]).Floor().Store(out[i+2:])
		archsimd.LoadFloat64x2(in[i+4:]).Floor().Store(out[i+4:])
		archsimd.LoadFloat64x2(in[i+6:]).Floor().Store(out[i+6:])
	}
	for ; i+2 <= n; i += 2 {
		archsimd.LoadFloat64x2(in[i:]).Floor().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Floor(in[i])
	}
}

func ceilF64NEON(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x2(in[i:]).Ceil().Store(out[i:])
		archsimd.LoadFloat64x2(in[i+2:]).Ceil().Store(out[i+2:])
		archsimd.LoadFloat64x2(in[i+4:]).Ceil().Store(out[i+4:])
		archsimd.LoadFloat64x2(in[i+6:]).Ceil().Store(out[i+6:])
	}
	for ; i+2 <= n; i += 2 {
		archsimd.LoadFloat64x2(in[i:]).Ceil().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Ceil(in[i])
	}
}
