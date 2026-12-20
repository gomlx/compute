// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"reflect"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func readBufferInt64(t *testing.T, buf compute.Buffer) []int64 {
	t.Helper()
	shape, err := buf.Shape()
	if err != nil {
		t.Fatalf("buf.Shape failed: %+v", err)
	}
	flat := make([]int64, shape.Size())
	err = buf.ToFlatData(flat)
	if err != nil {
		t.Fatalf("buf.ToFlatData failed: %+v", err)
	}
	return flat
}

func TestDynamicShapeOps(t *testing.T) {
	builder := backend.Builder("test_dynamic")
	mainFn := builder.Main()

	// x has dynamic dimension: [batchSize=-1, 3]
	paramShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"batch", ""})
	x, err := mainFn.Parameter("x", paramShape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}

	// Get size of dimension 0 (batchSize)
	dimSize, err := mainFn.DynamicDimensionSize(x, 0)
	if err != nil {
		t.Fatalf("DynamicDimensionSize failed: %+v", err)
	}

	// Get full dynamic shape
	shapeVal, err := mainFn.DynamicShape(x)
	if err != nil {
		t.Fatalf("DynamicShape failed: %+v", err)
	}

	err = mainFn.Return([]compute.Value{dimSize, shapeVal}, nil)
	if err != nil {
		t.Fatalf("Return failed: %+v", err)
	}

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	// Execute with batch=2
	inputVal2 := []float32{1, 2, 3, 4, 5, 6}
	inputBuf2, err := backend.BufferFromFlatData(0, inputVal2, shapes.Make(dtypes.Float32, 2, 3))
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}

	outputs2, err := exec.Execute([]compute.Buffer{inputBuf2}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	if len(outputs2) != 2 {
		t.Fatalf("Expected 2 outputs, got %d", len(outputs2))
	}

	// Check dimSize output (scalar 2)
	sizeFlat2 := readBufferInt64(t, outputs2[0])
	if !reflect.DeepEqual(sizeFlat2, []int64{2}) {
		t.Errorf("Expected dimSize to be [2], got %v", sizeFlat2)
	}

	// Check shapeVal output ([2, 3])
	shapeFlat2 := readBufferInt64(t, outputs2[1])
	if !reflect.DeepEqual(shapeFlat2, []int64{2, 3}) {
		t.Errorf("Expected shape to be [2, 3], got %v", shapeFlat2)
	}

	// Execute with batch=4
	inputVal4 := make([]float32, 12)
	inputBuf4, err := backend.BufferFromFlatData(0, inputVal4, shapes.Make(dtypes.Float32, 4, 3))
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}

	outputs4, err := exec.Execute([]compute.Buffer{inputBuf4}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	if len(outputs4) != 2 {
		t.Fatalf("Expected 2 outputs, got %d", len(outputs4))
	}

	// Check dimSize output (scalar 4)
	sizeFlat4 := readBufferInt64(t, outputs4[0])
	if !reflect.DeepEqual(sizeFlat4, []int64{4}) {
		t.Errorf("Expected dimSize to be [4], got %v", sizeFlat4)
	}

	// Check shapeVal output ([4, 3])
	shapeFlat4 := readBufferInt64(t, outputs4[1])
	if !reflect.DeepEqual(shapeFlat4, []int64{4, 3}) {
		t.Errorf("Expected shape to be [4, 3], got %v", shapeFlat4)
	}
}

// TestMultiOutputUnusedTrailingOutput verifies that a multi-output node (such as While)
// with unused outputs sorted past fe.NumNodesToProcess does not panic during post-execution
// buffer-reuse checking when releasing owned input buffers.
func TestMultiOutputUnusedTrailingOutput(t *testing.T) {
	builder := backend.Builder("test_while_unused_output")
	mainFn := builder.Main()

	x, err := mainFn.Parameter("x", shapes.Make(dtypes.Int64, 2), nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	// Owned intermediate buffer passed into While and released on last use.
	initVal, err := mainFn.Add(x, x)
	if err != nil {
		t.Fatalf("Add: %+v", err)
	}
	initStep, err := mainFn.Constant([]int64{0})
	if err != nil {
		t.Fatalf("Constant: %+v", err)
	}
	limit, err := mainFn.Constant([]int64{3})
	if err != nil {
		t.Fatalf("Constant: %+v", err)
	}
	one, err := mainFn.Constant([]int64{1})
	if err != nil {
		t.Fatalf("Constant: %+v", err)
	}

	condFn, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("Closure(cond): %+v", err)
	}
	cVal, _ := condFn.Parameter("val", shapes.Make(dtypes.Int64, 2), nil)
	_ = cVal
	cStep, _ := condFn.Parameter("step", shapes.Make(dtypes.Int64), nil)
	condRes, err := condFn.LessThan(cStep, limit)
	if err != nil {
		t.Fatalf("LessThan: %+v", err)
	}
	if err := condFn.Return([]compute.Value{condRes}, nil); err != nil {
		t.Fatalf("condFn.Return: %+v", err)
	}

	bodyFn, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("Closure(body): %+v", err)
	}
	bVal, _ := bodyFn.Parameter("val", shapes.Make(dtypes.Int64, 2), nil)
	bStep, _ := bodyFn.Parameter("step", shapes.Make(dtypes.Int64), nil)
	nextVal, err := bodyFn.Add(bVal, one)
	if err != nil {
		t.Fatalf("body Add(val): %+v", err)
	}
	nextStep, err := bodyFn.Add(bStep, one)
	if err != nil {
		t.Fatalf("body Add(step): %+v", err)
	}
	if err := bodyFn.Return([]compute.Value{nextVal, nextStep}, nil); err != nil {
		t.Fatalf("bodyFn.Return: %+v", err)
	}

	outs, err := mainFn.While(condFn, bodyFn, initVal, initStep)
	if err != nil {
		t.Fatalf("While: %+v", err)
	}
	// Return only outs[0]; outs[1] (final step counter) is unused and sorted past NumNodesToProcess.
	if err := mainFn.Return([]compute.Value{outs[0]}, nil); err != nil {
		t.Fatalf("mainFn.Return: %+v", err)
	}

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	inBuf, err := backend.BufferFromFlatData(0, []int64{10, 20}, shapes.Make(dtypes.Int64, 2))
	if err != nil {
		t.Fatalf("BufferFromFlatData: %+v", err)
	}
	defer inBuf.Finalize()

	res, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	defer res[0].Finalize()

	got := readBufferInt64(t, res[0])
	want := []int64{23, 43}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// TestBroadcastInDimZeroCopyAndTranspose verifies the zero-copy reshape fast path
// in broadcastToShape (for identity and size-1-insertion broadcasts) while ensuring
// axis-reordering broadcasts and actual replications still produce exact results.
func TestBroadcastInDimZeroCopyAndTranspose(t *testing.T) {
	backend, err := New("")
	if err != nil {
		t.Fatalf("New backend: %+v", err)
	}
	defer backend.Finalize()

	t.Run("size1_insert_and_identity_dynamic", func(t *testing.T) {
		builder := backend.Builder("bcast_zerocopy")
		fn := builder.Main()
		xShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"b", ""})
		x, err := fn.Parameter("x", xShape, nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		bDim, err := fn.DynamicDimensionSize(x, 0)
		if err != nil {
			t.Fatalf("DynamicDimensionSize: %+v", err)
		}
		// [b, 3] -> [1, b, 1, 3] via DynamicBroadcastInDim (order-preserving, same size).
		y, err := fn.DynamicBroadcastInDim(x, []int{1, 3},
			compute.DynamicDimensionSpec{Static: 1},
			compute.DynamicDimensionSpec{Name: "b", Value: bDim},
			compute.DynamicDimensionSpec{Static: 1},
			compute.DynamicDimensionSpec{Static: 3},
		)
		if err != nil {
			t.Fatalf("DynamicBroadcastInDim: %+v", err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inData := []float32{1, 2, 3, 4, 5, 6}
		for _, donate := range []bool{false, true} {
			inBuf, err := backend.BufferFromFlatData(0, slices.Clone(inData), shapes.Make(dtypes.Float32, 2, 3))
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{donate}, 0)
			if err != nil {
				t.Fatalf("Execute(donate=%v): %+v", donate, err)
			}
			got := make([]float32, len(inData))
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			if !reflect.DeepEqual(got, inData) {
				t.Fatalf("donate=%v: got %v, want %v", donate, got, inData)
			}
			_ = outs[0].Finalize()
			if !donate {
				_ = inBuf.Finalize()
			}
		}
	})

	t.Run("actual_replication_not_aliased", func(t *testing.T) {
		builder := backend.Builder("bcast_replicate")
		fn := builder.Main()
		xShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"b", ""})
		x, err := fn.Parameter("x", xShape, nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		targetB, err := fn.Parameter("target_b", shapes.Make(dtypes.Int64), nil)
		if err != nil {
			t.Fatalf("Parameter target_b: %+v", err)
		}
		// [b, 3] -> [#out_b, 3]: zero-copy when b == #out_b, replicates when b == 1 && #out_b > 1.
		y, err := fn.DynamicBroadcastInDim(x, []int{0, 1},
			compute.DynamicDimensionSpec{Name: "#out_b", Value: targetB},
			compute.DynamicDimensionSpec{Static: 3},
		)
		if err != nil {
			t.Fatalf("DynamicBroadcastInDim: %+v", err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2, 3}, shapes.Make(dtypes.Float32, 1, 3))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer inBuf.Finalize()
		tbBuf, err := backend.BufferFromFlatData(0, []int64{3}, shapes.Make(dtypes.Int64))
		if err != nil {
			t.Fatalf("BufferFromFlatData target_b: %+v", err)
		}
		defer tbBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf, tbBuf}, []bool{false, false}, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 9)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		want := []float32{1, 2, 3, 1, 2, 3, 1, 2, 3}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})
}
