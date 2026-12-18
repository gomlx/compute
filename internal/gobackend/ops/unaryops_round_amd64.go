// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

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
	if gobackend.IsAVX512Allowed {
		gobackend.SetNodeExecutor(compute.OpTypeRound, gobackend.PriorityAVX512, execRoundAVX512)
		gobackend.SetNodeExecutor(compute.OpTypeFloor, gobackend.PriorityAVX512, execFloorAVX512)
		gobackend.SetNodeExecutor(compute.OpTypeCeil, gobackend.PriorityAVX512, execCeilAVX512)
	} else if gobackend.IsAVX2Allowed {
		gobackend.SetNodeExecutor(compute.OpTypeRound, gobackend.PriorityAVX2, execRoundAVX2)
		gobackend.SetNodeExecutor(compute.OpTypeFloor, gobackend.PriorityAVX2, execFloorAVX2)
		gobackend.SetNodeExecutor(compute.OpTypeCeil, gobackend.PriorityAVX2, execCeilAVX2)
	}
}

func runHalfTiledUnaryF32(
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

func prepareFloatUnaryArch(backend *gobackend.Backend, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, *gobackend.Buffer, error) {
	switch inputs[0].RawShape.DType {
	case dtypes.Float32, dtypes.Float64, dtypes.Float16, dtypes.BFloat16:
	default:
		return nil, nil, gobackend.ErrFallback
	}
	return unaryOperandAndOutput(backend, inputs, inputsOwned)
}

// --- AVX-512 ---

func execRoundAVX512(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, roundF32AVX512, roundF64AVX512)
}

func execFloorAVX512(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, floorF32AVX512, floorF64AVX512)
}

func execCeilAVX512(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, ceilF32AVX512, ceilF64AVX512)
}

func roundF32AVX512(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadFloat32x16(in[i:]).RoundScaled(0).Store(out[i:])
		archsimd.LoadFloat32x16(in[i+16:]).RoundScaled(0).Store(out[i+16:])
		archsimd.LoadFloat32x16(in[i+32:]).RoundScaled(0).Store(out[i+32:])
		archsimd.LoadFloat32x16(in[i+48:]).RoundScaled(0).Store(out[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x16(in[i:]).RoundScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.RoundToEven(float64(in[i])))
	}
}

func floorF32AVX512(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadFloat32x16(in[i:]).FloorScaled(0).Store(out[i:])
		archsimd.LoadFloat32x16(in[i+16:]).FloorScaled(0).Store(out[i+16:])
		archsimd.LoadFloat32x16(in[i+32:]).FloorScaled(0).Store(out[i+32:])
		archsimd.LoadFloat32x16(in[i+48:]).FloorScaled(0).Store(out[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x16(in[i:]).FloorScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Floor(float64(in[i])))
	}
}

func ceilF32AVX512(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+64 <= n; i += 64 {
		archsimd.LoadFloat32x16(in[i:]).CeilScaled(0).Store(out[i:])
		archsimd.LoadFloat32x16(in[i+16:]).CeilScaled(0).Store(out[i+16:])
		archsimd.LoadFloat32x16(in[i+32:]).CeilScaled(0).Store(out[i+32:])
		archsimd.LoadFloat32x16(in[i+48:]).CeilScaled(0).Store(out[i+48:])
	}
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat32x16(in[i:]).CeilScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Ceil(float64(in[i])))
	}
}

func roundF64AVX512(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat64x8(in[i:]).RoundScaled(0).Store(out[i:])
		archsimd.LoadFloat64x8(in[i+8:]).RoundScaled(0).Store(out[i+8:])
		archsimd.LoadFloat64x8(in[i+16:]).RoundScaled(0).Store(out[i+16:])
		archsimd.LoadFloat64x8(in[i+24:]).RoundScaled(0).Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x8(in[i:]).RoundScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.RoundToEven(in[i])
	}
}

func floorF64AVX512(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat64x8(in[i:]).FloorScaled(0).Store(out[i:])
		archsimd.LoadFloat64x8(in[i+8:]).FloorScaled(0).Store(out[i+8:])
		archsimd.LoadFloat64x8(in[i+16:]).FloorScaled(0).Store(out[i+16:])
		archsimd.LoadFloat64x8(in[i+24:]).FloorScaled(0).Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x8(in[i:]).FloorScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Floor(in[i])
	}
}

func ceilF64AVX512(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat64x8(in[i:]).CeilScaled(0).Store(out[i:])
		archsimd.LoadFloat64x8(in[i+8:]).CeilScaled(0).Store(out[i+8:])
		archsimd.LoadFloat64x8(in[i+16:]).CeilScaled(0).Store(out[i+16:])
		archsimd.LoadFloat64x8(in[i+24:]).CeilScaled(0).Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat64x8(in[i:]).CeilScaled(0).Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Ceil(in[i])
	}
}

// --- AVX2 ---

func execRoundAVX2(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, roundF32AVX2, roundF64AVX2)
}

func execFloorAVX2(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, floorF32AVX2, floorF64AVX2)
}

func execCeilAVX2(backend *gobackend.Backend, _ *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error) {
	input, output, err := prepareFloatUnaryArch(backend, inputs, inputsOwned)
	if err != nil {
		return nil, err
	}
	return runHalfTiledUnaryF32(backend, input, output, ceilF32AVX2, ceilF64AVX2)
}

func roundF32AVX2(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat32x8(in[i:]).Round().Store(out[i:])
		archsimd.LoadFloat32x8(in[i+8:]).Round().Store(out[i+8:])
		archsimd.LoadFloat32x8(in[i+16:]).Round().Store(out[i+16:])
		archsimd.LoadFloat32x8(in[i+24:]).Round().Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat32x8(in[i:]).Round().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.RoundToEven(float64(in[i])))
	}
}

func floorF32AVX2(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat32x8(in[i:]).Floor().Store(out[i:])
		archsimd.LoadFloat32x8(in[i+8:]).Floor().Store(out[i+8:])
		archsimd.LoadFloat32x8(in[i+16:]).Floor().Store(out[i+16:])
		archsimd.LoadFloat32x8(in[i+24:]).Floor().Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat32x8(in[i:]).Floor().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Floor(float64(in[i])))
	}
}

func ceilF32AVX2(in, out []float32) {
	n := len(in)
	i := 0
	for ; i+32 <= n; i += 32 {
		archsimd.LoadFloat32x8(in[i:]).Ceil().Store(out[i:])
		archsimd.LoadFloat32x8(in[i+8:]).Ceil().Store(out[i+8:])
		archsimd.LoadFloat32x8(in[i+16:]).Ceil().Store(out[i+16:])
		archsimd.LoadFloat32x8(in[i+24:]).Ceil().Store(out[i+24:])
	}
	for ; i+8 <= n; i += 8 {
		archsimd.LoadFloat32x8(in[i:]).Ceil().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = float32(math.Ceil(float64(in[i])))
	}
}

func roundF64AVX2(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat64x4(in[i:]).Round().Store(out[i:])
		archsimd.LoadFloat64x4(in[i+4:]).Round().Store(out[i+4:])
		archsimd.LoadFloat64x4(in[i+8:]).Round().Store(out[i+8:])
		archsimd.LoadFloat64x4(in[i+12:]).Round().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat64x4(in[i:]).Round().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.RoundToEven(in[i])
	}
}

func floorF64AVX2(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat64x4(in[i:]).Floor().Store(out[i:])
		archsimd.LoadFloat64x4(in[i+4:]).Floor().Store(out[i+4:])
		archsimd.LoadFloat64x4(in[i+8:]).Floor().Store(out[i+8:])
		archsimd.LoadFloat64x4(in[i+12:]).Floor().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat64x4(in[i:]).Floor().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Floor(in[i])
	}
}

func ceilF64AVX2(in, out []float64) {
	n := len(in)
	i := 0
	for ; i+16 <= n; i += 16 {
		archsimd.LoadFloat64x4(in[i:]).Ceil().Store(out[i:])
		archsimd.LoadFloat64x4(in[i+4:]).Ceil().Store(out[i+4:])
		archsimd.LoadFloat64x4(in[i+8:]).Ceil().Store(out[i+8:])
		archsimd.LoadFloat64x4(in[i+12:]).Ceil().Store(out[i+12:])
	}
	for ; i+4 <= n; i += 4 {
		archsimd.LoadFloat64x4(in[i:]).Ceil().Store(out[i:])
	}
	for ; i < n; i++ {
		out[i] = math.Ceil(in[i])
	}
}
