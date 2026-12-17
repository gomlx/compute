// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// IsHalfDType reports whether dt is Float16 or BFloat16.
func IsHalfDType(dt dtypes.DType) bool {
	return dt == dtypes.Float16 || dt == dtypes.BFloat16
}

func isHalfDType(dt dtypes.DType) bool {
	return IsHalfDType(dt)
}

func isFloatOrHalfDType(dt dtypes.DType) bool {
	return dt == dtypes.Float32 || dt == dtypes.Float16 || dt == dtypes.BFloat16
}

// bufferToFloat32Slice returns a []float32 view of buf.
// For Float32 buffers, it returns buf.Flat directly with scratch == nil (zero-copy).
// For Float16/BFloat16 buffers, it allocates a pooled Float32 scratch buffer from backend
// and converts via ActiveHalfSliceConverters (parallelized for large buffers).
// Callers must return non-nil scratch via backend.PutBuffer(scratch).
func bufferToFloat32Slice(backend *gobackend.Backend, buf *gobackend.Buffer) ([]float32, *gobackend.Buffer, error) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return buf.Flat.([]float32), nil, nil
	case dtypes.Float16:
		src := buf.Flat.([]float16.Float16)
		scratch, dst, err := GetScratchFloat32(backend, len(src))
		if err != nil {
			return nil, nil, err
		}
		gobackend.ParallelConvertSlice(backend, dst, src, gobackend.ActiveHalfSliceConverters().Float16ToFloat32)
		return dst, scratch, nil
	case dtypes.BFloat16:
		src := buf.Flat.([]bfloat16.BFloat16)
		scratch, dst, err := GetScratchFloat32(backend, len(src))
		if err != nil {
			return nil, nil, err
		}
		gobackend.ParallelConvertSlice(backend, dst, src, gobackend.ActiveHalfSliceConverters().BFloat16ToFloat32)
		return dst, scratch, nil
	default:
		return nil, nil, errors.Errorf("conv: unsupported dtype %s for Float32 conversion", buf.RawShape.DType)
	}
}

// bufferToFloat32Copy converts a Float32/Float16/BFloat16 buffer to []float32 without
// requiring a Backend (intended for compile-time constant packing).
// For Float32, it returns buf.Flat directly (zero-copy).
func bufferToFloat32Copy(buf *gobackend.Buffer) []float32 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return buf.Flat.([]float32)
	case dtypes.Float16:
		src := buf.Flat.([]float16.Float16)
		dst := make([]float32, len(src))
		gobackend.ActiveHalfSliceConverters().Float16ToFloat32(dst, src)
		return dst
	case dtypes.BFloat16:
		src := buf.Flat.([]bfloat16.BFloat16)
		dst := make([]float32, len(src))
		gobackend.ActiveHalfSliceConverters().BFloat16ToFloat32(dst, src)
		return dst
	default:
		return nil
	}
}

// scalarBufferToFloat32 reads the first element of a Float32/Float16/BFloat16 scalar buffer as float32.
func scalarBufferToFloat32(buf *gobackend.Buffer) float32 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return buf.Flat.([]float32)[0]
	case dtypes.Float16:
		return buf.Flat.([]float16.Float16)[0].Float32()
	case dtypes.BFloat16:
		return buf.Flat.([]bfloat16.BFloat16)[0].Float32()
	default:
		return 0
	}
}

// convertFloat32ToHalfBuffer converts src ([]float32) into a Float16 or BFloat16 destination buffer.
func convertFloat32ToHalfBuffer(backend *gobackend.Backend, src []float32, dstBuf *gobackend.Buffer) {
	switch dstBuf.RawShape.DType {
	case dtypes.Float16:
		gobackend.ParallelConvertSlice(backend, dstBuf.Flat.([]float16.Float16), src, gobackend.ActiveHalfSliceConverters().Float32ToFloat16)
	case dtypes.BFloat16:
		gobackend.ParallelConvertSlice(backend, dstBuf.Flat.([]bfloat16.BFloat16), src, gobackend.ActiveHalfSliceConverters().Float32ToBFloat16)
	}
}

// ExecHalfViaFloat32 bridges Float16/BFloat16 1D/2D convolutions into a Float32 executor
// (used by architecture-specific ChannelsLast AVX-512, AVX2, NEON, and SME executors).
func ExecHalfViaFloat32(
	backend *gobackend.Backend,
	input, kernel *gobackend.Buffer,
	outputShape shapes.Shape,
	execFloat32 func(inF32, kerF32 *gobackend.Buffer, outShapeF32 shapes.Shape) (*gobackend.Buffer, error),
) (*gobackend.Buffer, error) {
	dt := input.RawShape.DType
	if !isHalfDType(dt) || kernel.RawShape.DType != dt || outputShape.DType != dt {
		return nil, gobackend.ErrFallback
	}
	if backend.NoOps || outputShape.IsZeroSize() {
		return backend.GetBuffer(outputShape)
	}

	inShapeF32 := input.RawShape.Clone()
	inShapeF32.DType = dtypes.Float32
	inF32Buf, err := backend.GetBuffer(inShapeF32)
	if err != nil {
		return nil, err
	}
	defer backend.PutBuffer(inF32Buf)
	convertHalfBufferToFloat32(backend, input, inF32Buf.Flat.([]float32))

	kerShapeF32 := kernel.RawShape.Clone()
	kerShapeF32.DType = dtypes.Float32
	kerF32Buf, err := backend.GetBuffer(kerShapeF32)
	if err != nil {
		return nil, err
	}
	defer backend.PutBuffer(kerF32Buf)
	convertHalfBufferToFloat32(backend, kernel, kerF32Buf.Flat.([]float32))

	outShapeF32 := outputShape.Clone()
	outShapeF32.DType = dtypes.Float32
	outF32Buf, err := execFloat32(inF32Buf, kerF32Buf, outShapeF32)
	if err != nil {
		return nil, err
	}
	defer backend.PutBuffer(outF32Buf)

	output, err := backend.GetBuffer(outputShape)
	if err != nil {
		return nil, err
	}
	convertFloat32ToHalfBuffer(backend, outF32Buf.Flat.([]float32), output)
	return output, nil
}

// execConvHalfViaFloat32 converts all Float16/BFloat16 inputs of a ConvGeneral node
// (input, kernel, and any fused concat/post-op inputs) into pooled Float32 buffers,
// runs fn on a shallow Float32 node copy, and converts the Float32 output back to Half.
func execConvHalfViaFloat32(
	backend *gobackend.Backend,
	node *gobackend.Node,
	inputs []*gobackend.Buffer,
	fn func(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool) (*gobackend.Buffer, error),
) (*gobackend.Buffer, error) {
	outShape := node.Shape
	if outShape.IsDynamic() || !isHalfDType(outShape.DType) {
		return nil, gobackend.ErrFallback
	}
	if backend.NoOps || outShape.IsZeroSize() {
		return backend.GetBuffer(outShape)
	}

	var f32InputsBuf [8]*gobackend.Buffer
	var scratchBufs [8]*gobackend.Buffer
	var f32Inputs, scratches []*gobackend.Buffer
	if len(inputs) <= len(f32InputsBuf) {
		f32Inputs = f32InputsBuf[:len(inputs)]
		scratches = scratchBufs[:0]
	} else {
		f32Inputs = make([]*gobackend.Buffer, len(inputs))
	}
	defer func() {
		for _, s := range scratches {
			backend.PutBuffer(s)
		}
	}()

	for i, in := range inputs {
		if in == nil || in.RawShape.DType == dtypes.Float32 {
			f32Inputs[i] = in
			continue
		}
		if !isHalfDType(in.RawShape.DType) {
			return nil, gobackend.ErrFallback
		}
		s := in.RawShape.Clone()
		s.DType = dtypes.Float32
		buf, err := backend.GetBuffer(s)
		if err != nil {
			return nil, err
		}
		scratches = append(scratches, buf)
		convertHalfBufferToFloat32(backend, in, buf.Flat.([]float32))
		f32Inputs[i] = buf
	}

	f32Node := *node
	f32Node.Shape = outShape.Clone()
	f32Node.Shape.DType = dtypes.Float32
	outF32, err := fn(backend, &f32Node, f32Inputs, nil)
	if err != nil {
		return nil, err
	}
	defer backend.PutBuffer(outF32)

	output, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}
	convertFloat32ToHalfBuffer(backend, outF32.Flat.([]float32), output)
	return output, nil
}

func convertHalfBufferToFloat32(backend *gobackend.Backend, srcBuf *gobackend.Buffer, dst []float32) {
	switch srcBuf.RawShape.DType {
	case dtypes.Float16:
		gobackend.ParallelConvertSlice(backend, dst, srcBuf.Flat.([]float16.Float16), gobackend.ActiveHalfSliceConverters().Float16ToFloat32)
	case dtypes.BFloat16:
		gobackend.ParallelConvertSlice(backend, dst, srcBuf.Flat.([]bfloat16.BFloat16), gobackend.ActiveHalfSliceConverters().BFloat16ToFloat32)
	}
}
