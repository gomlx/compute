// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/shapes"
)

func TestConvertPackedInt4ToInt8(t *testing.T) {
	// Packed Int4 → Int8: unpacks nibbles with sign extension.
	// Byte 0xF0 = low nibble 0x0 (0), high nibble 0xF (-1).
	// Byte 0x87 = low nibble 0x7 (7), high nibble 0x8 (-8).
	srcData := []byte{0xF0, 0x87}
	srcShape := shapes.Make(dtypes.Int4, 4) // 4 Int4 elements packed in 2 bytes
	srcBuf := makeBuffer(t, srcShape, srcData)

	dstShape := shapes.Make(dtypes.Int8, 4)
	dstBuf, err := backend.GetBuffer(dstShape)
	if err != nil {
		t.Fatalf("Failed to get buffer: %+v", err)
	}

	tmpAny, tmpErr := ops.ConvertDTypePairMap.Get(dtypes.Int4, dtypes.Int8)
	if tmpErr != nil {
		t.Fatalf("Failed to get convertFn: %+v", tmpErr)
	}
	convertFn := tmpAny.(ops.ConvertFnType)
	convertFn(srcBuf, dstBuf)

	result := dstBuf.Flat.([]int8)
	if result[0] != int8(0) {
		t.Errorf("Expected result[0] to be 0, got %d", result[0])
	}
	if result[1] != int8(-1) {
		t.Errorf("Expected result[1] to be -1, got %d", result[1])
	}
	if result[2] != int8(7) {
		t.Errorf("Expected result[2] to be 7, got %d", result[2])
	}
	if result[3] != int8(-8) {
		t.Errorf("Expected result[3] to be -8, got %d", result[3])
	}
}

func TestConvertPackedUint4ToUint8(t *testing.T) {
	// Packed Uint4 → Uint8: unpacks nibbles (no sign extension).
	// Byte 0xF0 = low nibble 0, high nibble 15.
	// Byte 0x87 = low nibble 7, high nibble 8.
	srcData := []byte{0xF0, 0x87}
	srcShape := shapes.Make(dtypes.Uint4, 4) // 4 Uint4 elements packed in 2 bytes
	srcBuf := makeBuffer(t, srcShape, srcData)

	dstShape := shapes.Make(dtypes.Uint8, 4)
	dstBuf := makeBuffer(t, dstShape, make([]uint8, 4))

	tmpAny, tmpErr := ops.ConvertDTypePairMap.Get(dtypes.Uint4, dtypes.Uint8)
	if tmpErr != nil {
		t.Fatalf("Failed to get convertFn: %+v", tmpErr)
	}
	convertFn := tmpAny.(ops.ConvertFnType)
	convertFn(srcBuf, dstBuf)

	result := dstBuf.Flat.([]uint8)
	if result[0] != uint8(0) {
		t.Errorf("Expected result[0] to be 0, got %d", result[0])
	}
	if result[1] != uint8(15) {
		t.Errorf("Expected result[1] to be 15, got %d", result[1])
	}
	if result[2] != uint8(7) {
		t.Errorf("Expected result[2] to be 7, got %d", result[2])
	}
	if result[3] != uint8(8) {
		t.Errorf("Expected result[3] to be 8, got %d", result[3])
	}
}

func TestConvertPackedInt4ToFloat32(t *testing.T) {
	// Packed Int4 → Float32: unpacks and converts.
	srcData := []byte{0xF0, 0x87}
	srcShape := shapes.Make(dtypes.Int4, 4)
	srcBuf := makeBuffer(t, srcShape, srcData)

	dstShape := shapes.Make(dtypes.Float32, 4)
	dstBuf := makeBuffer(t, dstShape, make([]float32, 4))

	tmpAny, tmpErr := ops.ConvertDTypePairMap.Get(dtypes.Int4, dtypes.Float32)
	if tmpErr != nil {
		t.Fatalf("Failed to get convertFn: %+v", tmpErr)
	}
	convertFn := tmpAny.(ops.ConvertFnType)
	convertFn(srcBuf, dstBuf)

	result := dstBuf.Flat.([]float32)
	if result[0] != float32(0) {
		t.Errorf("Expected result[0] to be 0, got %f", result[0])
	}
	if result[1] != float32(-1) {
		t.Errorf("Expected result[1] to be -1, got %f", result[1])
	}
	if result[2] != float32(7) {
		t.Errorf("Expected result[2] to be 7, got %f", result[2])
	}
	if result[3] != float32(-8) {
		t.Errorf("Expected result[3] to be -8, got %f", result[3])
	}
}

func TestConvertPackedInt2ToInt8(t *testing.T) {
	// Packed Int2 → Int8: unpacks 2-bit values with sign extension.
	// Byte 0b11_10_01_00 = 0xE4: values 0, 1, -2, -1.
	srcData := []byte{0xE4}
	srcShape := shapes.Make(dtypes.Int2, 4) // 4 Int2 elements packed in 1 byte
	srcBuf := makeBuffer(t, srcShape, srcData)

	dstShape := shapes.Make(dtypes.Int8, 4)
	dstBuf := makeBuffer(t, dstShape, make([]int8, 4))

	tmpAny, tmpErr := ops.ConvertDTypePairMap.Get(dtypes.Int2, dtypes.Int8)
	if tmpErr != nil {
		t.Fatalf("Failed to get convertFn: %+v", tmpErr)
	}
	convertFn := tmpAny.(ops.ConvertFnType)
	convertFn(srcBuf, dstBuf)

	result := dstBuf.Flat.([]int8)
	if result[0] != int8(0) {
		t.Errorf("Expected result[0] to be 0, got %d", result[0])
	}
	if result[1] != int8(1) {
		t.Errorf("Expected result[1] to be 1, got %d", result[1])
	}
	if result[2] != int8(-2) {
		t.Errorf("Expected result[2] to be -2, got %d", result[2])
	}
	if result[3] != int8(-1) {
		t.Errorf("Expected result[3] to be -1, got %d", result[3])
	}
}

func TestConvertPackedUint2ToUint8(t *testing.T) {
	// Packed Uint2 → Uint8: unpacks 2-bit values (no sign extension).
	// Byte 0b11_10_01_00 = 0xE4: values 0, 1, 2, 3.
	srcData := []byte{0xE4}
	srcShape := shapes.Make(dtypes.Uint2, 4) // 4 Uint2 elements packed in 1 byte
	srcBuf := makeBuffer(t, srcShape, srcData)

	dstShape := shapes.Make(dtypes.Uint8, 4)
	dstBuf := makeBuffer(t, dstShape, make([]uint8, 4))

	tmpAny, tmpErr := ops.ConvertDTypePairMap.Get(dtypes.Uint2, dtypes.Uint8)
	if tmpErr != nil {
		t.Fatalf("Failed to get convertFn: %+v", tmpErr)
	}
	convertFn := tmpAny.(ops.ConvertFnType)
	convertFn(srcBuf, dstBuf)

	result := dstBuf.Flat.([]uint8)
	if result[0] != uint8(0) {
		t.Errorf("Expected result[0] to be 0, got %d", result[0])
	}
	if result[1] != uint8(1) {
		t.Errorf("Expected result[1] to be 1, got %d", result[1])
	}
	if result[2] != uint8(2) {
		t.Errorf("Expected result[2] to be 2, got %d", result[2])
	}
	if result[3] != uint8(3) {
		t.Errorf("Expected result[3] to be 3, got %d", result[3])
	}
}

func runConvertDTypeExec(t *testing.T, name string, srcShape shapes.Shape, srcData any, dstDType dtypes.DType) any {
	t.Helper()
	builder := backend.Builder(name).(*gobackend.Builder)
	main := builder.Main().(*gobackend.Function)
	inNode, err := main.Parameter("x", srcShape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	outNode, err := ops.ConvertDType(main, inNode, dstDType)
	if err != nil {
		t.Fatalf("ConvertDType failed: %+v", err)
	}
	if err := main.Return([]compute.Value{outNode}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	inBuf, err := backend.BufferFromFlatData(0, srcData, srcShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer inBuf.Finalize()

	outputs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer outputs[0].Finalize()

	switch s := outputs[0].(*gobackend.Buffer).Flat.(type) {
	case []float32:
		return append([]float32(nil), s...)
	case []int32:
		return append([]int32(nil), s...)
	case []uint8:
		return append([]uint8(nil), s...)
	case []int8:
		return append([]int8(nil), s...)
	default:
		t.Fatalf("unexpected output slice type %T", outputs[0].(*gobackend.Buffer).Flat)
		return nil
	}
}

func TestConvertDTypeQuantizedPairs(t *testing.T) {
	lengths := []int{0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 130, 100000}

	for _, n := range lengths {
		t.Run(fmt.Sprintf("N%d", n), func(t *testing.T) {
			u8 := make([]uint8, n)
			i8 := make([]int8, n)
			i32 := make([]int32, n)
			f32ForInt32 := make([]float32, n)
			f32ForUint8 := make([]float32, n)
			f32ForInt8 := make([]float32, n)
			for i := range n {
				u8[i] = uint8((i*37 + 13) & 0xFF)
				i8[i] = int8(int((i*41+7)&0xFF) - 128)
				i32[i] = int32((i%1023)-511) * 17
				f32ForInt32[i] = float32((i%1023)-511)*1.25 - 0.1
				f32ForUint8[i] = float32(i%256) + 0.4
				f32ForInt8[i] = float32((i%256)-128) + 0.3
			}

			// Uint8 -> Int32
			gotI32 := runConvertDTypeExec(t, "u8_i32", shapes.Make(dtypes.Uint8, n), u8, dtypes.Int32).([]int32)
			for i := range n {
				if gotI32[i] != int32(u8[i]) {
					t.Fatalf("Uint8->Int32 idx %d: got %d, want %d", i, gotI32[i], int32(u8[i]))
				}
			}

			// Int8 -> Int32
			gotI32 = runConvertDTypeExec(t, "i8_i32", shapes.Make(dtypes.Int8, n), i8, dtypes.Int32).([]int32)
			for i := range n {
				if gotI32[i] != int32(i8[i]) {
					t.Fatalf("Int8->Int32 idx %d: got %d, want %d", i, gotI32[i], int32(i8[i]))
				}
			}

			// Uint8 -> Float32
			gotF32 := runConvertDTypeExec(t, "u8_f32", shapes.Make(dtypes.Uint8, n), u8, dtypes.Float32).([]float32)
			for i := range n {
				if gotF32[i] != float32(u8[i]) {
					t.Fatalf("Uint8->Float32 idx %d: got %v, want %v", i, gotF32[i], float32(u8[i]))
				}
			}

			// Int8 -> Float32
			gotF32 = runConvertDTypeExec(t, "i8_f32", shapes.Make(dtypes.Int8, n), i8, dtypes.Float32).([]float32)
			for i := range n {
				if gotF32[i] != float32(i8[i]) {
					t.Fatalf("Int8->Float32 idx %d: got %v, want %v", i, gotF32[i], float32(i8[i]))
				}
			}

			// Int32 -> Float32
			gotF32 = runConvertDTypeExec(t, "i32_f32", shapes.Make(dtypes.Int32, n), i32, dtypes.Float32).([]float32)
			for i := range n {
				if gotF32[i] != float32(i32[i]) {
					t.Fatalf("Int32->Float32 idx %d: got %v, want %v", i, gotF32[i], float32(i32[i]))
				}
			}

			// Float32 -> Int32
			gotI32 = runConvertDTypeExec(t, "f32_i32", shapes.Make(dtypes.Float32, n), f32ForInt32, dtypes.Int32).([]int32)
			for i := range n {
				if gotI32[i] != int32(f32ForInt32[i]) {
					t.Fatalf("Float32->Int32 idx %d: got %d, want %d", i, gotI32[i], int32(f32ForInt32[i]))
				}
			}

			// Int32 -> Uint8 (including out-of-range modular truncation)
			gotU8 := runConvertDTypeExec(t, "i32_u8", shapes.Make(dtypes.Int32, n), i32, dtypes.Uint8).([]uint8)
			for i := range n {
				if gotU8[i] != uint8(i32[i]) {
					t.Fatalf("Int32->Uint8 idx %d (in=%d): got %d, want %d", i, i32[i], gotU8[i], uint8(i32[i]))
				}
			}

			// Int32 -> Int8 (including out-of-range modular truncation)
			gotI8 := runConvertDTypeExec(t, "i32_i8", shapes.Make(dtypes.Int32, n), i32, dtypes.Int8).([]int8)
			for i := range n {
				if gotI8[i] != int8(i32[i]) {
					t.Fatalf("Int32->Int8 idx %d (in=%d): got %d, want %d", i, i32[i], gotI8[i], int8(i32[i]))
				}
			}

			// Float32 -> Uint8
			gotU8 = runConvertDTypeExec(t, "f32_u8", shapes.Make(dtypes.Float32, n), f32ForUint8, dtypes.Uint8).([]uint8)
			for i := range n {
				if gotU8[i] != uint8(f32ForUint8[i]) {
					t.Fatalf("Float32->Uint8 idx %d (in=%v): got %d, want %d", i, f32ForUint8[i], gotU8[i], uint8(f32ForUint8[i]))
				}
			}

			// Float32 -> Int8
			gotI8 = runConvertDTypeExec(t, "f32_i8", shapes.Make(dtypes.Float32, n), f32ForInt8, dtypes.Int8).([]int8)
			for i := range n {
				want := int8(math.Trunc(float64(f32ForInt8[i])))
				if gotI8[i] != want {
					t.Fatalf("Float32->Int8 idx %d (in=%v): got %d, want %d", i, f32ForInt8[i], gotI8[i], want)
				}
			}
		})
	}
}
