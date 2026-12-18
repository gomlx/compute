// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func runReduceTest[T comparable](t *testing.T, opName string,
	reduceFn func(f *gobackend.Function, operand compute.Value, axis ...int) (compute.Value, error),
	inShape shapes.Shape, inData any,
	axes []int,
	expected []T) {
	t.Helper()
	builder := backend.Builder(opName).(*gobackend.Builder)
	main := builder.Main().(*gobackend.Function)

	inNode, err := main.Parameter("input", inShape, nil)
	if err != nil {
		t.Fatalf("Failed creating input parameter: %+v", err)
	}

	outNode, err := reduceFn(main, inNode, axes...)
	if err != nil {
		t.Fatalf("Failed adding op %s: %+v", opName, err)
	}

	err = main.Return([]compute.Value{outNode}, nil)
	if err != nil {
		t.Fatalf("Return failed: %+v", err)
	}

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}

	inBuf, err := backend.BufferFromFlatData(0, inData, inShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}

	outputs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}

	result := outputs[0].(*gobackend.Buffer).Flat.([]T)
	if ok, diff := testutil.IsEqual(expected, result); !ok {
		t.Errorf("Mismatch in %s:\n%s", opName, diff)
	}
}

func TestReduceFastPaths(t *testing.T) {
	// Shape [2, 3]:
	// row 0: 1, 2, 3
	// row 1: 4, 5, 6
	s2x3 := shapes.Make(dtypes.Float32, 2, 3)
	data2x3 := []float32{1, 2, 3, 4, 5, 6}

	t.Run("ReduceAll_Sum", func(t *testing.T) {
		// [2, 3] -> sum of all is 21
		runReduceTest(t, "ReduceAll_Sum", ops.ReduceSum, s2x3, data2x3, []int{0, 1}, []float32{21})
	})

	t.Run("ReduceTrailing_Sum", func(t *testing.T) {
		// [2, 3] reduce axis 1 -> [2]: row 0 = 6, row 1 = 15
		runReduceTest(t, "ReduceTrailing_Sum", ops.ReduceSum, s2x3, data2x3, []int{1}, []float32{6, 15})
	})

	t.Run("ReduceLeading_Sum", func(t *testing.T) {
		// [2, 3] reduce axis 0 -> [3]: col 0 = 5, col 1 = 7, col 2 = 9
		runReduceTest(t, "ReduceLeading_Sum", ops.ReduceSum, s2x3, data2x3, []int{0}, []float32{5, 7, 9})
	})

	// Shape [2, 3, 4]:
	// a in [0, 2), b in [0, 3), c in [0, 4)
	s2x3x4 := shapes.Make(dtypes.Float32, 2, 3, 4)
	data2x3x4 := make([]float32, 24)
	for i := range data2x3x4 {
		data2x3x4[i] = float32(i + 1)
	}

	t.Run("ReduceMiddle_Sum", func(t *testing.T) {
		// [2, 3, 4] reduce axis 1 -> [2, 4]
		// a=0:
		//   b=0: 1,  2,  3,  4
		//   b=1: 5,  6,  7,  8
		//   b=2: 9, 10, 11, 12
		//   sum: 15, 18, 21, 24
		// a=1:
		//   b=0: 13, 14, 15, 16
		//   b=1: 17, 18, 19, 20
		//   b=2: 21, 22, 23, 24
		//   sum: 51, 54, 57, 60
		expected := []float32{15, 18, 21, 24, 51, 54, 57, 60}
		runReduceTest(t, "ReduceMiddle_Sum", ops.ReduceSum, s2x3x4, data2x3x4, []int{1}, expected)
	})

	t.Run("ReduceMiddle_Large_Sum_Max_Min_Product", func(t *testing.T) {
		// [4, 16, 35] reduce axis 1 -> [4, 35] (exercises SIMD vector loop + tail)
		A, B, C := 4, 16, 35
		s := shapes.Make(dtypes.Float32, A, B, C)
		data := make([]float32, A*B*C)
		expectedSum := make([]float32, A*C)
		expectedMax := make([]float32, A*C)
		expectedMin := make([]float32, A*C)
		for a := range A {
			for c := range C {
				var sum, maxVal, minVal float32
				for b := range B {
					val := float32((a*B*C+b*C+c)%17 - 8)
					data[(a*B+b)*C+c] = val
					sum += val
					if b == 0 || val > maxVal {
						maxVal = val
					}
					if b == 0 || val < minVal {
						minVal = val
					}
				}
				expectedSum[a*C+c] = sum
				expectedMax[a*C+c] = maxVal
				expectedMin[a*C+c] = minVal
			}
		}
		runReduceTest(t, "ReduceMiddle_Large_Sum", ops.ReduceSum, s, data, []int{1}, expectedSum)
		runReduceTest(t, "ReduceMiddle_Large_Max", ops.ReduceMax, s, data, []int{1}, expectedMax)
		runReduceTest(t, "ReduceMiddle_Large_Min", ops.ReduceMin, s, data, []int{1}, expectedMin)
	})

	t.Run("ReduceTrailing_Max", func(t *testing.T) {
		// [2, 3] reduce axis 1 -> [2]: row 0 = 3, row 1 = 6
		runReduceTest(t, "ReduceTrailing_Max", ops.ReduceMax, s2x3, data2x3, []int{1}, []float32{3, 6})
	})

	t.Run("ReduceLeading_Min", func(t *testing.T) {
		// [2, 3] reduce axis 0 -> [3]: col 0 = 1, col 1 = 2, col 2 = 3
		runReduceTest(t, "ReduceLeading_Min", ops.ReduceMin, s2x3, data2x3, []int{0}, []float32{1, 2, 3})
	})

	t.Run("ReduceGeneral_Sum", func(t *testing.T) {
		// [2, 3, 4] reduce axes 0 and 2 -> [3]
		// For each b in [0, 3): sum over a in [0, 2) and c in [0, 4)
		// b=0: (1+2+3+4) + (13+14+15+16) = 10 + 58 = 68
		// b=1: (5+6+7+8) + (17+18+19+20) = 26 + 74 = 100
		// b=2: (9+10+11+12) + (21+22+23+24) = 42 + 90 = 132
		expected := []float32{68, 100, 132}
		runReduceTest(t, "ReduceGeneral_Sum", ops.ReduceSum, s2x3x4, data2x3x4, []int{0, 2}, expected)
	})

	t.Run("ReduceTrailing_BFloat16_Sum", func(t *testing.T) {
		s2x3_bf16 := shapes.Make(dtypes.BFloat16, 2, 3)
		data_bf16 := make([]bfloat16.BFloat16, 6)
		for i, v := range data2x3 {
			data_bf16[i] = bfloat16.FromFloat32(v)
		}
		expected := []bfloat16.BFloat16{bfloat16.FromFloat32(6), bfloat16.FromFloat32(15)}
		runReduceTest(t, "ReduceTrailing_BFloat16_Sum", ops.ReduceSum, s2x3_bf16, data_bf16, []int{1}, expected)
	})

	t.Run("ReduceTrailing_Float16_Sum", func(t *testing.T) {
		s2x3_f16 := shapes.Make(dtypes.Float16, 2, 3)
		data_f16 := make([]float16.Float16, 6)
		for i, v := range data2x3 {
			data_f16[i] = float16.FromFloat32(v)
		}
		expected := []float16.Float16{float16.FromFloat32(6), float16.FromFloat32(15)}
		runReduceTest(t, "ReduceTrailing_Float16_Sum", ops.ReduceSum, s2x3_f16, data_f16, []int{1}, expected)
	})

	t.Run("ReduceTrailing_BFloat16_Max", func(t *testing.T) {
		s2x3_bf16 := shapes.Make(dtypes.BFloat16, 2, 3)
		data_bf16 := make([]bfloat16.BFloat16, 6)
		for i, v := range data2x3 {
			data_bf16[i] = bfloat16.FromFloat32(v)
		}
		expected := []bfloat16.BFloat16{bfloat16.FromFloat32(3), bfloat16.FromFloat32(6)}
		runReduceTest(t, "ReduceTrailing_BFloat16_Max", ops.ReduceMax, s2x3_bf16, data_bf16, []int{1}, expected)
	})

	t.Run("ReduceTrailing_Float16_Max", func(t *testing.T) {
		s2x3_f16 := shapes.Make(dtypes.Float16, 2, 3)
		data_f16 := make([]float16.Float16, 6)
		for i, v := range data2x3 {
			data_f16[i] = float16.FromFloat32(v)
		}
		expected := []float16.Float16{float16.FromFloat32(3), float16.FromFloat32(6)}
		runReduceTest(t, "ReduceTrailing_Float16_Max", ops.ReduceMax, s2x3_f16, data_f16, []int{1}, expected)
	})

	t.Run("ReduceLeading_BFloat16_Min", func(t *testing.T) {
		s2x3_bf16 := shapes.Make(dtypes.BFloat16, 2, 3)
		data_bf16 := make([]bfloat16.BFloat16, 6)
		for i, v := range data2x3 {
			data_bf16[i] = bfloat16.FromFloat32(v)
		}
		expected := []bfloat16.BFloat16{bfloat16.FromFloat32(1), bfloat16.FromFloat32(2), bfloat16.FromFloat32(3)}
		runReduceTest(t, "ReduceLeading_BFloat16_Min", ops.ReduceMin, s2x3_bf16, data_bf16, []int{0}, expected)
	})

	t.Run("ReduceLeading_Float16_Min", func(t *testing.T) {
		s2x3_f16 := shapes.Make(dtypes.Float16, 2, 3)
		data_f16 := make([]float16.Float16, 6)
		for i, v := range data2x3 {
			data_f16[i] = float16.FromFloat32(v)
		}
		expected := []float16.Float16{float16.FromFloat32(1), float16.FromFloat32(2), float16.FromFloat32(3)}
		runReduceTest(t, "ReduceLeading_Float16_Min", ops.ReduceMin, s2x3_f16, data_f16, []int{0}, expected)
	})

	t.Run("ReduceTrailing_Int64_Sum", func(t *testing.T) {
		s2x3_i64 := shapes.Make(dtypes.Int64, 2, 3)
		data_i64 := []int64{1, 2, 3, 4, 5, 6}
		expected := []int64{6, 15}
		runReduceTest(t, "ReduceTrailing_Int64_Sum", ops.ReduceSum, s2x3_i64, data_i64, []int{1}, expected)
	})

	t.Run("ReduceTrailing_Uint64_Sum", func(t *testing.T) {
		s2x3_u64 := shapes.Make(dtypes.Uint64, 2, 3)
		data_u64 := []uint64{1, 2, 3, 4, 5, 6}
		expected := []uint64{6, 15}
		runReduceTest(t, "ReduceTrailing_Uint64_Sum", ops.ReduceSum, s2x3_u64, data_u64, []int{1}, expected)
	})

	t.Run("ReduceDimension1_Trailing", func(t *testing.T) {
		s3x1 := shapes.Make(dtypes.Float32, 3, 1)
		data3x1 := []float32{10, 20, 30}
		expected := []float32{10, 20, 30}
		runReduceTest(t, "ReduceDimension1_Trailing", ops.ReduceSum, s3x1, data3x1, []int{1}, expected)
	})

	t.Run("ReduceDimension1_Leading", func(t *testing.T) {
		s1x4 := shapes.Make(dtypes.Float32, 1, 4)
		data1x4 := []float32{10, 20, 30, 40}
		expected := []float32{10, 20, 30, 40}
		runReduceTest(t, "ReduceDimension1_Leading", ops.ReduceSum, s1x4, data1x4, []int{0}, expected)
	})

	t.Run("ReduceDimension1_All", func(t *testing.T) {
		s1 := shapes.Make(dtypes.Float32, 1)
		data1 := []float32{42}
		expected := []float32{42}
		runReduceTest(t, "ReduceDimension1_All", ops.ReduceSum, s1, data1, []int{0}, expected)
	})

	t.Run("ReduceAll_Float16_Sum", func(t *testing.T) {
		n := 100
		s100 := shapes.Make(dtypes.Float16, n)
		data := make([]float16.Float16, n)
		var expectedSum float32
		for i := range n {
			val := float32(i%7 - 3)
			data[i] = float16.FromFloat32(val)
			expectedSum += val
		}
		expected := []float16.Float16{float16.FromFloat32(expectedSum)}
		runReduceTest(t, "ReduceAll_Float16_Sum", ops.ReduceSum, s100, data, []int{0}, expected)
	})

	t.Run("ReduceAll_BFloat16_Sum", func(t *testing.T) {
		n := 100
		s100 := shapes.Make(dtypes.BFloat16, n)
		data := make([]bfloat16.BFloat16, n)
		var expectedSum float32
		for i := range n {
			val := float32(i%7 - 3)
			data[i] = bfloat16.FromFloat32(val)
			expectedSum += val
		}
		expected := []bfloat16.BFloat16{bfloat16.FromFloat32(expectedSum)}
		runReduceTest(t, "ReduceAll_BFloat16_Sum", ops.ReduceSum, s100, data, []int{0}, expected)
	})

	t.Run("ReduceAll_Int8_Sum", func(t *testing.T) {
		n := 100
		s100 := shapes.Make(dtypes.Int8, n)
		data := make([]int8, n)
		var expectedSum int8
		for i := range n {
			val := int8(i%5 - 2)
			data[i] = val
			expectedSum += val
		}
		expected := []int8{expectedSum}
		runReduceTest(t, "ReduceAll_Int8_Sum", ops.ReduceSum, s100, data, []int{0}, expected)
	})

	t.Run("ReduceAll_Int32_Sum", func(t *testing.T) {
		n := 100
		s100 := shapes.Make(dtypes.Int32, n)
		data := make([]int32, n)
		var expectedSum int32
		for i := range n {
			val := int32(i + 1)
			data[i] = val
			expectedSum += val
		}
		expected := []int32{expectedSum}
		runReduceTest(t, "ReduceAll_Int32_Sum", ops.ReduceSum, s100, data, []int{0}, expected)
	})

	t.Run("ReduceLeading_Float16_Sum", func(t *testing.T) {
		a, b := 5, 20
		sAxB := shapes.Make(dtypes.Float16, a, b)
		data := make([]float16.Float16, a*b)
		expected := make([]float16.Float16, b)
		for col := range b {
			var sum float32
			for row := range a {
				val := float32((row*b + col)%11 - 5)
				data[row*b+col] = float16.FromFloat32(val)
				sum += val
			}
			expected[col] = float16.FromFloat32(sum)
		}
		runReduceTest(t, "ReduceLeading_Float16_Sum", ops.ReduceSum, sAxB, data, []int{0}, expected)
	})

	t.Run("ReduceLeading_BFloat16_Sum", func(t *testing.T) {
		a, b := 5, 20
		sAxB := shapes.Make(dtypes.BFloat16, a, b)
		data := make([]bfloat16.BFloat16, a*b)
		expected := make([]bfloat16.BFloat16, b)
		for col := range b {
			var sum float32
			for row := range a {
				val := float32((row*b + col)%11 - 5)
				data[row*b+col] = bfloat16.FromFloat32(val)
				sum += val
			}
			expected[col] = bfloat16.FromFloat32(sum)
		}
		runReduceTest(t, "ReduceLeading_BFloat16_Sum", ops.ReduceSum, sAxB, data, []int{0}, expected)
	})

	t.Run("ReduceLeading_Int8_Sum", func(t *testing.T) {
		a, b := 5, 20
		sAxB := shapes.Make(dtypes.Int8, a, b)
		data := make([]int8, a*b)
		expected := make([]int8, b)
		for col := range b {
			var sum int8
			for row := range a {
				val := int8((row*b + col)%7 - 3)
				data[row*b+col] = val
				sum += val
			}
			expected[col] = sum
		}
		runReduceTest(t, "ReduceLeading_Int8_Sum", ops.ReduceSum, sAxB, data, []int{0}, expected)
	})
}

func TestReduceThresholdFallback(t *testing.T) {
	// 1. Below threshold: shape [10, 4] for Float32 ReduceTrailing (threshold is 32)
	// Must fall back to scalar and succeed.
	s10x4 := shapes.Make(dtypes.Float32, 10, 4)
	data10x4 := make([]float32, 40)
	expected10 := make([]float32, 10)
	for r := range 10 {
		var sum float32
		for c := range 4 {
			val := float32(r*4 + c + 1)
			data10x4[r*4+c] = val
			sum += val
		}
		expected10[r] = sum
	}
	runReduceTest(t, "ReduceTrailing_BelowThreshold", ops.ReduceSum, s10x4, data10x4, []int{1}, expected10)

	// 2. Above threshold: shape [10, 64] for Float32 ReduceTrailing (threshold is 32)
	// Runs SIMD.
	s10x64 := shapes.Make(dtypes.Float32, 10, 64)
	data10x64 := make([]float32, 640)
	expected10_64 := make([]float32, 10)
	for r := range 10 {
		var sum float32
		for c := range 64 {
			val := float32(r*64 + c + 1)
			data10x64[r*64+c] = val
			sum += val
		}
		expected10_64[r] = sum
	}
	runReduceTest(t, "ReduceTrailing_AboveThreshold", ops.ReduceSum, s10x64, data10x64, []int{1}, expected10_64)
}

func TestReduceAllParallelAndDynamic(t *testing.T) {
	// Exercise parallel ReduceAll (>= 65536 elements) with non-multiple-of-SIMD length.
	const n = 100003
	data := make([]float32, n)
	var wantSum float64
	wantMax := float32(math.Inf(-1))
	wantMin := float32(math.Inf(1))
	for i := range data {
		v := float32((i%997)-498) * 0.25
		if i == 77777 {
			v = 999.5
		}
		if i == 33333 {
			v = -888.25
		}
		data[i] = v
		wantSum += float64(v)
		if v > wantMax {
			wantMax = v
		}
		if v < wantMin {
			wantMin = v
		}
	}
	s := shapes.Make(dtypes.Float32, n)

	t.Run("Parallel_Max", func(t *testing.T) {
		runReduceTest(t, "ReduceAll_Parallel_Max", ops.ReduceMax, s, data, []int{0}, []float32{wantMax})
	})
	t.Run("Parallel_Min", func(t *testing.T) {
		runReduceTest(t, "ReduceAll_Parallel_Min", ops.ReduceMin, s, data, []int{0}, []float32{wantMin})
	})
	t.Run("Parallel_Sum", func(t *testing.T) {
		builder := backend.Builder("ReduceAll_Parallel_Sum").(*gobackend.Builder)
		main := builder.Main().(*gobackend.Function)
		inNode, err := main.Parameter("x", s, nil)
		if err != nil {
			t.Fatalf("Parameter failed: %+v", err)
		}
		outNode, err := ops.ReduceSum(main, inNode, 0)
		if err != nil {
			t.Fatalf("ReduceSum failed: %+v", err)
		}
		if err := main.Return([]compute.Value{outNode}, nil); err != nil {
			t.Fatalf("Return failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()
		inBuf, err := backend.BufferFromFlatData(0, data, s)
		if err != nil {
			t.Fatalf("BufferFromFlatData failed: %+v", err)
		}
		defer inBuf.Finalize()
		outputs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute failed: %+v", err)
		}
		defer outputs[0].Finalize()
		got := outputs[0].(*gobackend.Buffer).Flat.([]float32)[0]
		if math.Abs(float64(got)-wantSum) > 1e-1 {
			t.Fatalf("ReduceAll parallel sum: got %v, want ~%v", got, wantSum)
		}
	})
	t.Run("Parallel_Product", func(t *testing.T) {
		prodData := make([]float32, n)
		for i := range prodData {
			prodData[i] = 1.0
		}
		prodData[17] = 2.0
		prodData[50001] = -3.5
		prodData[n-1] = 4.0
		runReduceTest(t, "ReduceAll_Parallel_Product", ops.ReduceProduct, s, prodData, []int{0}, []float32{-28.0})
	})
	t.Run("DynamicShape_ReduceAll_Max_Min", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32,
			[]int{shapes.DynamicDim, 16, 28, 28},
			[]string{"batch", "", "", ""})
		builder := backend.Builder("Dynamic_ReduceAll_MaxMin").(*gobackend.Builder)
		main := builder.Main().(*gobackend.Function)
		inNode, err := main.Parameter("x", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter failed: %+v", err)
		}
		maxNode, err := ops.ReduceMax(main, inNode, 0, 1, 2, 3)
		if err != nil {
			t.Fatalf("ReduceMax failed: %+v", err)
		}
		minNode, err := ops.ReduceMin(main, inNode, 0, 1, 2, 3)
		if err != nil {
			t.Fatalf("ReduceMin failed: %+v", err)
		}
		if err := main.Return([]compute.Value{maxNode, minNode}, nil); err != nil {
			t.Fatalf("Return failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		for _, batch := range []int{1, 8} {
			concShape := shapes.Make(dtypes.Float32, batch, 16, 28, 28)
			vals := make([]float32, concShape.Size())
			for i := range vals {
				vals[i] = float32((i%251)-125) * 0.5
			}
			vals[len(vals)-7] = 1234.5
			vals[5] = -567.25
			inBuf, err := backend.BufferFromFlatData(0, vals, concShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData failed: %+v", err)
			}
			outputs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
			inBuf.Finalize()
			if err != nil {
				t.Fatalf("Execute batch=%d failed: %+v", batch, err)
			}
			gotMax := outputs[0].(*gobackend.Buffer).Flat.([]float32)[0]
			gotMin := outputs[1].(*gobackend.Buffer).Flat.([]float32)[0]
			outputs[0].Finalize()
			outputs[1].Finalize()
			if gotMax != 1234.5 || gotMin != -567.25 {
				t.Fatalf("batch=%d: got max=%v min=%v, want max=1234.5 min=-567.25", batch, gotMax, gotMin)
			}
		}
	})
}
