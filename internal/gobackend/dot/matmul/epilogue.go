// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package matmul

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
)

// SIMD hook set by epilogue_simd.go when built with Go SIMD.
var applyRowPostOpFloat32SIMDFn func(
	dst, src, res []float32,
	hasBias bool, bias float32,
	actType compute.ActivationType,
	hasClamp bool, clampMin, clampMax float32,
) bool

// Epilogue specifies post-processing operations (optional per-column bias, per-row bias,
// elementwise residual addition, and optional activation/clamp) executed while output data
// is fresh in CPU cache.
type Epilogue[T any] struct {
	// Bias is an optional 1D slice of size equal to the output features (rhsCrossSize).
	// If non-nil and non-empty, Bias is added to each output row: out[r, c] += Bias[c].
	Bias []T

	// RowBias is an optional 1D slice of size equal to the output rows (lhsCrossSize, or length 1 for scalar).
	// If non-nil and non-empty, RowBias[r] (or RowBias[0] if len == 1) is added to every element of row r:
	//   out[r, c] += RowBias[r]
	// Used by NCHW convolutions where output rows correspond to output channels.
	RowBias []T

	// Residual is an optional same-layout tensor added elementwise to the output tile before Activation:
	//   out[r, c] += Residual[r*ResidualRowStride + c]
	// When ResidualRowStride <= 0, rhsCrossSize is used as the row stride.
	Residual          []T
	ResidualRowStride int

	// Activation is an optional in-place activation function applied to a row or slice.
	// Matmul remains completely agnostic to the specific activation implementation.
	Activation func(data []T)

	// ActivationType optionally identifies a simple activation (e.g. ActivationRelu) so
	// ApplyEpilogueTile can fuse RowBias/Residual + Activation in a single SIMD register pass.
	ActivationType compute.ActivationType

	// HasClamp fuses Clamp(ClampMin, x, ClampMax) after Bias/RowBias/Residual (e.g. ReLU6).
	HasClamp bool
	ClampMin T
	ClampMax T

	// BiasTileActivation is an optional fused bias + activation 2D tile kernel:
	//   out[r*rowStride + c] = act(out[r*rowStride + c] + bias[c])
	// When non-nil and Bias is non-empty, ApplyEpilogue* uses this to fuse bias addition
	// and activation in a single register pass over a 2D tile (amortizing constant loads).
	BiasTileActivation func(out []T, rowStride, numRows, width int, bias []T)

	// ActivationMinParallelChunk is the minimum element chunk size from the activation's KernelMetadata.
	// When <= 0, defaults to 16384.
	ActivationMinParallelChunk int

	// TilePostStore is an optional hook invoked immediately after Bias and Activation have been
	// applied to a finished output tile [rowStart:rowEnd, colStart:colEnd] while it is still hot
	// in L1/L2 cache (e.g. to convert Float32 tiles directly into a BFloat16/Float16 output buffer
	// without a trailing full-tensor ParallelConvertSlice pass).
	TilePostStore func(outputMatrix []T, rhsCrossSize, rowStart, rowEnd, colStart, colEnd int)
}

// HasWork returns true if the epilogue contains any bias, residual, activation, clamp, or post-store hook.
func (e Epilogue[T]) HasWork() bool {
	return len(e.Bias) > 0 || len(e.RowBias) > 0 || len(e.Residual) > 0 ||
		e.Activation != nil || e.HasClamp || e.BiasTileActivation != nil || e.TilePostStore != nil
}

// ApplyEpilogue applies the epilogue across output.
// - output has shape [batchSize, lhsCrossSize, rhsCrossSize].
// - bias has shape [rhsCrossSize].
func ApplyEpilogue[T any](
	backend *gobackend.Backend,
	output []T,
	batchSize, lhsCrossSize, rhsCrossSize int,
	epilogue Epilogue[T],
) {
	if !epilogue.HasWork() || len(output) == 0 {
		return
	}

	numRows := batchSize * lhsCrossSize
	rowSize := rhsCrossSize
	bias := epilogue.Bias
	hasBias := len(bias) > 0
	act := epilogue.Activation
	biasTileAct := epilogue.BiasTileActivation
	postStore := epilogue.TilePostStore

	minChunkElements := 16384
	if (act != nil || biasTileAct != nil) && epilogue.ActivationMinParallelChunk > 0 {
		minChunkElements = epilogue.ActivationMinParallelChunk
	}
	minElementsThreshold := minChunkElements * 2

	// Fast path: No bias, rowBias, residual, clamp, or postStore, only activation.
	if !hasBias && len(epilogue.RowBias) == 0 && len(epilogue.Residual) == 0 && !epilogue.HasClamp && postStore == nil && act != nil {
		if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && len(output) > minElementsThreshold {
			backend.Scheduler.ParallelizeChunks(len(output), minChunkElements, func(start, end int) {
				act(output[start:end])
			})
		} else {
			act(output)
		}
		return
	}

	// Single-row fast path with postStore (e.g. M=1 fallback small/nosimd): parallelize across columns if large.
	if numRows == 1 && postStore != nil && rowSize > minElementsThreshold &&
		backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		backend.Scheduler.ParallelizeChunks(rowSize, minChunkElements, func(cStart, cEnd int) {
			ApplyEpilogueTile(output, rowSize, 0, 1, cStart, cEnd, epilogue)
		})
		return
	}

	// Path with bias, rowBias, residual, activation, clamp, and/or postStore:
	// Process per batch when batchSize > 1 and RowBias/Residual are present so row indices wrap per batch.
	if batchSize > 1 && (len(epilogue.RowBias) > 1 || len(epilogue.Residual) > 0) {
		batchStride := lhsCrossSize * rowSize
		for b := range batchSize {
			subEp := epilogue
			if len(epilogue.Residual) >= (b+1)*batchStride {
				subEp.Residual = epilogue.Residual[b*batchStride : (b+1)*batchStride]
			}
			ApplyEpilogue(backend, output[b*batchStride:(b+1)*batchStride], 1, lhsCrossSize, rowSize, subEp)
		}
		return
	}

	// Process row chunks so each chunk is modified, activated, and converted while resident in L1/L2 cache.
	applyRows := func(rStart, rEnd int) {
		if rEnd <= rStart {
			return
		}
		ApplyEpilogueTile(output, rowSize, rStart, rEnd, 0, rowSize, epilogue)
	}

	totalElements := numRows * rowSize
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && numRows > 1 && totalElements > minElementsThreshold {
		minRows := max(1, minChunkElements/max(1, rowSize))
		backend.Scheduler.ParallelizeChunks(numRows, minRows, applyRows)
	} else {
		applyRows(0, numRows)
	}
}

// ApplyEpilogueRows applies the epilogue inline on a contiguous slice of output rows
// (numRows * rowSize elements) that are already resident in the current worker's L1/L2 cache.
func ApplyEpilogueRows[T any](
	outRows []T,
	numRows, rowSize int,
	epilogue Epilogue[T],
) {
	ApplyEpilogueTile(outRows, rowSize, 0, numRows, 0, rowSize, epilogue)
}

// ApplyEpilogueTile applies the epilogue inline on a 2D sub-tile [rowStart:rowEnd, colStart:colEnd]
// of outputMatrix (with row stride rhsCrossSize) while the tile is hot in L1/L2 cache.
func ApplyEpilogueTile[T any](
	outputMatrix []T,
	rhsCrossSize int,
	rowStart, rowEnd, colStart, colEnd int,
	epilogue Epilogue[T],
) {
	numRows := rowEnd - rowStart
	width := colEnd - colStart
	if !epilogue.HasWork() || len(outputMatrix) == 0 || numRows <= 0 || width <= 0 {
		return
	}
	bias := epilogue.Bias
	hasBias := len(bias) > 0
	rowBias := epilogue.RowBias
	hasRowBias := len(rowBias) > 0
	residual := epilogue.Residual
	hasResidual := len(residual) > 0
	resStride := epilogue.ResidualRowStride
	if resStride <= 0 {
		resStride = rhsCrossSize
	}
	act := epilogue.Activation
	biasTileAct := epilogue.BiasTileActivation
	postStore := epilogue.TilePostStore

	// Fast path when RowBias / Residual / Clamp are used on Float32 without column Bias
	// (the NCHW ConvGeneral + Bias + Residual + Activation/Clamp epilogue).
	if !hasBias && (hasRowBias || hasResidual || epilogue.HasClamp) {
		if outF32, ok := any(outputMatrix).([]float32); ok {
			var rbF32, resF32 []float32
			if hasRowBias {
				rbF32 = any(rowBias).([]float32)
			}
			if hasResidual {
				resF32 = any(residual).([]float32)
			}
			var actF32 func([]float32)
			if act != nil {
				actF32 = any(act).(func([]float32))
			}
			clampLo := any(epilogue.ClampMin).(float32)
			clampHi := any(epilogue.ClampMax).(float32)
			for r := rowStart; r < rowEnd; r++ {
				rowOff := r*rhsCrossSize + colStart
				row := outF32[rowOff : rowOff+width]
				var bVal float32
				if hasRowBias {
					if len(rbF32) == 1 {
						bVal = rbF32[0]
					} else {
						bVal = rbF32[r]
					}
				}
				var resRow []float32
				if hasResidual {
					resOff := r*resStride + colStart
					resRow = resF32[resOff : resOff+width]
				}
				ApplyRowPostOpFloat32(row, row, resRow, hasRowBias, bVal, epilogue.ActivationType, actF32, epilogue.HasClamp, clampLo, clampHi)
			}
			if postStore != nil {
				postStore(outputMatrix, rhsCrossSize, rowStart, rowEnd, colStart, colEnd)
			}
			return
		}
	}

	if !hasBias && !hasRowBias && !hasResidual && !epilogue.HasClamp {
		if act != nil {
			if colStart == 0 && width == rhsCrossSize {
				act(outputMatrix[rowStart*rhsCrossSize : rowEnd*rhsCrossSize])
			} else {
				for r := rowStart; r < rowEnd; r++ {
					rowOff := r*rhsCrossSize + colStart
					act(outputMatrix[rowOff : rowOff+width])
				}
			}
		}
		if postStore != nil {
			postStore(outputMatrix, rhsCrossSize, rowStart, rowEnd, colStart, colEnd)
		}
		return
	}

	if hasBias && !hasRowBias && !hasResidual && !epilogue.HasClamp && biasTileAct != nil {
		biasSlice := bias[colStart:colEnd]
		outOff := rowStart*rhsCrossSize + colStart
		biasTileAct(outputMatrix[outOff:outOff+(numRows-1)*rhsCrossSize+width], rhsCrossSize, numRows, width, biasSlice)
		if postStore != nil {
			postStore(outputMatrix, rhsCrossSize, rowStart, rowEnd, colStart, colEnd)
		}
		return
	}

	var biasSlice []T
	if hasBias {
		biasSlice = bias[colStart:colEnd]
	}
	for r := rowStart; r < rowEnd; r++ {
		rowOff := r*rhsCrossSize + colStart
		row := outputMatrix[rowOff : rowOff+width]
		if hasBias {
			addBias(row, biasSlice)
		}
		if hasRowBias {
			var bVal T
			if len(rowBias) == 1 {
				bVal = rowBias[0]
			} else {
				bVal = rowBias[r]
			}
			addScalar(row, bVal)
		}
		if hasResidual {
			resOff := r*resStride + colStart
			addBias(row, residual[resOff:resOff+width])
		}
		if epilogue.HasClamp {
			clampSlice(row, epilogue.ClampMin, epilogue.ClampMax)
		} else if act != nil {
			act(row)
		}
	}
	if postStore != nil {
		postStore(outputMatrix, rhsCrossSize, rowStart, rowEnd, colStart, colEnd)
	}
}

// ApplyRowPostOpFloat32 copies src to dst (which may alias src for in-place execution) while
// applying optional scalar row bias, optional elementwise residual, and optional activation or
// scalar Clamp bounds in a single SIMD pass when possible.
func ApplyRowPostOpFloat32(
	dst, src, res []float32,
	hasBias bool, bias float32,
	actType compute.ActivationType,
	actFn func([]float32),
	hasClamp bool, clampMin, clampMax float32,
) {
	n := len(dst)
	if n == 0 {
		return
	}
	if fn := applyRowPostOpFloat32SIMDFn; fn != nil {
		if fn(dst, src, res, hasBias, bias, actType, hasClamp, clampMin, clampMax) {
			return
		}
		// General activation (e.g. HardSwish, Swish, Gelu): apply copy+bias+residual in one SIMD pass,
		// then invoke the shared registered activation kernel in-place.
		fn(dst, src, res, hasBias, bias, compute.ActivationNone, false, 0, 0)
		if actFn != nil {
			actFn(dst)
		}
		return
	}

	hasRes := len(res) >= n
	doRelu := !hasClamp && actType == compute.ActivationRelu
	for i := range n {
		v := src[i]
		if hasBias {
			v += bias
		}
		if hasRes {
			v += res[i]
		}
		if hasClamp {
			if v < clampMin {
				v = clampMin
			}
			if v > clampMax {
				v = clampMax
			}
		} else if doRelu {
			if v < 0 {
				v = 0
			}
		}
		dst[i] = v
	}
	if !hasClamp && !doRelu && actFn != nil {
		actFn(dst)
	}
}

func addScalar[T any](row []T, val T) {
	switch r := any(row).(type) {
	case []float32:
		b := any(val).(float32)
		for i := range r {
			r[i] += b
		}
	case []float64:
		b := any(val).(float64)
		for i := range r {
			r[i] += b
		}
	case []bfloat16.BFloat16:
		b := any(val).(bfloat16.BFloat16).Float32()
		for i := range r {
			r[i] = bfloat16.FromFloat32(r[i].Float32() + b)
		}
	case []float16.Float16:
		b := any(val).(float16.Float16).Float32()
		for i := range r {
			r[i] = float16.FromFloat32(r[i].Float32() + b)
		}
	}
}

func clampSlice[T any](row []T, lo, hi T) {
	switch r := any(row).(type) {
	case []float32:
		loV, hiV := any(lo).(float32), any(hi).(float32)
		for i, v := range r {
			if v < loV {
				v = loV
			}
			if v > hiV {
				v = hiV
			}
			r[i] = v
		}
	case []float64:
		loV, hiV := any(lo).(float64), any(hi).(float64)
		for i, v := range r {
			if v < loV {
				v = loV
			}
			if v > hiV {
				v = hiV
			}
			r[i] = v
		}
	}
}

func addBias[T any](row, bias []T) {
	switch r := any(row).(type) {
	case []float32:
		b := any(bias).([]float32)
		if addBiasFloat32Arch(r, b) {
			return
		}
		for i, val := range b {
			r[i] += val
		}
	case []float64:
		b := any(bias).([]float64)
		for i, val := range b {
			r[i] += val
		}
	case []bfloat16.BFloat16:
		b := any(bias).([]bfloat16.BFloat16)
		for i, val := range b {
			r[i] = bfloat16.FromFloat32(r[i].Float32() + val.Float32())
		}
	case []float16.Float16:
		b := any(bias).([]float16.Float16)
		for i, val := range b {
			r[i] = float16.FromFloat32(r[i].Float32() + val.Float32())
		}
	}
}

// AddBias adds bias to row in-place using SIMD/assembly where available.
func AddBias[T any](row, bias []T) {
	addBias(row, bias)
}

// CopyAndAddBiasFloat32 copies src to dst while adding bias in a single pass.
// If bias is nil, it performs a standard copy. Uses AVX-512 or AVX2 assembly where available.
func CopyAndAddBiasFloat32(dst, src, bias []float32) {
	if bias == nil {
		copy(dst, src)
		return
	}
	if copyAndAddBiasFloat32Arch(dst, src, bias) {
		return
	}
	for i, val := range bias {
		dst[i] = src[i] + val
	}
}

// CopyAndAddBiasFloat64 copies src to dst while adding bias in a single pass.
// If bias is nil, it performs a standard copy.
func CopyAndAddBiasFloat64(dst, src, bias []float64) {
	if bias == nil {
		copy(dst, src)
		return
	}
	for i, val := range bias {
		dst[i] = src[i] + val
	}
}
