// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend_test

import (
	"strings"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/must"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

// TestFunctionCapabilities verifies that the Go backend reports Functions capability.
func TestFunctionCapabilities(t *testing.T) {
	caps := backend.Capabilities()
	if !caps.Functions {
		t.Errorf("Go backend should support Functions capability")
	}
}

// TestClosureCreation tests that closures can be created from the main function.
func TestClosureCreation(t *testing.T) {
	builder := backend.Builder("test_closure_creation")
	mainFn := builder.Main()
	if mainFn == nil {
		t.Fatalf("mainFn is nil")
	}

	// Create a closure from the main function
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if closure == nil {
		t.Fatalf("closure is nil")
	}

	// Verify closure properties
	if closure.Name() != "" {
		t.Errorf("Expected empty closure name, got %q", closure.Name())
	}
	if closure.Parent() != mainFn {
		t.Errorf("Closure parent mismatch")
	}
}

// TestNestedClosures tests creating closures within closures.
func TestNestedClosures(t *testing.T) {
	builder := backend.Builder("test_nested_closures")
	mainFn := builder.Main()

	// Create first level closure
	closure1, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if closure1 == nil {
		t.Fatalf("closure1 is nil")
	}
	if closure1.Parent() != mainFn {
		t.Errorf("closure1 parent mismatch")
	}

	// Create second level closure
	closure2, err := closure1.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if closure2 == nil {
		t.Fatalf("closure2 is nil")
	}
	if closure2.Parent() != closure1 {
		t.Errorf("closure2 parent mismatch")
	}

	// Verify the chain
	if closure1.Name() != "" {
		t.Errorf("Expected empty closure1 name, got %q", closure1.Name())
	}
	if closure2.Name() != "" {
		t.Errorf("Expected empty closure2 name, got %q", closure2.Name())
	}
}

// TestNamedFunctionCreation tests that named functions can be created.
func TestNamedFunctionCreation(t *testing.T) {
	builder := backend.Builder("test_named_function")

	// Create a named function
	fn, err := builder.NewFunction("my_function")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if fn == nil {
		t.Fatalf("fn is nil")
	}

	// Verify function properties
	if fn.Name() != "my_function" {
		t.Errorf("Expected function name %q, got %q", "my_function", fn.Name())
	}
	if fn.Parent() != nil {
		t.Errorf("Top-level function should have nil parent")
	}
}

// TestEmptyFunctionNameError tests that empty function names are rejected.
func TestEmptyFunctionNameError(t *testing.T) {
	builder := backend.Builder("test_empty_name")

	_, err := builder.NewFunction("")
	if err == nil {
		t.Errorf("Empty function name should be rejected")
	}
}

// TestClosureParameter tests that parameters can be created in closures.
func TestClosureParameter(t *testing.T) {
	builder := backend.Builder("test_closure_parameter")
	mainFn := builder.Main()

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the closure
	param, err := closure.Parameter("input", shapes.Make(dtypes.Float32, 2, 3), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if param == nil {
		t.Fatalf("param is nil")
	}
}

// TestClosureConstant tests that constants can be created in closures.
func TestClosureConstant(t *testing.T) {
	builder := backend.Builder("test_closure_constant")
	mainFn := builder.Main()

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a constant in the closure
	constant, err := closure.Constant([]float32{1.0, 2.0, 3.0}, 3)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if constant == nil {
		t.Fatalf("constant is nil")
	}
}

// TestClosureOperations tests that operations can be performed in closures.
func TestClosureOperations(t *testing.T) {
	builder := backend.Builder("test_closure_operations")
	mainFn := builder.Main()

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create constants and perform operations in the closure
	a, err := closure.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	b, err := closure.Constant([]float32{3.0, 4.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Add operation in closure
	sum, err := closure.Add(a, b)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if sum == nil {
		t.Fatalf("sum is nil")
	}

	// Return from closure
	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
}

// TestClosureReturn tests that Return() works correctly in closures.
func TestClosureReturn(t *testing.T) {
	builder := backend.Builder("test_closure_return")
	mainFn := builder.Main()

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a constant in the closure
	constant, err := closure.Constant([]float32{1.0, 2.0, 3.0}, 3)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Return from closure
	err = closure.Return([]compute.Value{constant}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
}

// TestMultipleClosures tests creating multiple independent closures.
func TestMultipleClosures(t *testing.T) {
	builder := backend.Builder("test_multiple_closures")
	mainFn := builder.Main()

	// Create first closure
	closure1, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create second closure
	closure2, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Both should have the same parent
	if closure1.Parent() != mainFn {
		t.Errorf("closure1 parent mismatch")
	}
	if closure2.Parent() != mainFn {
		t.Errorf("closure2 parent mismatch")
	}

	// But they should be different closure instances
	if closure1 == closure2 {
		t.Errorf("Multiple closures should be distinct instances")
	}
}

// TestClosureFromNamedFunction tests creating closures from named functions.
func TestClosureFromNamedFunction(t *testing.T) {
	builder := backend.Builder("test_closure_from_named")

	// Create a named function
	namedFn, err := builder.NewFunction("helper")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a closure from the named function
	closure, err := namedFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if closure == nil {
		t.Fatalf("closure is nil")
	}

	// Verify closure parent is the named function
	if closure.Parent() != namedFn {
		t.Errorf("closure parent mismatch")
	}
}

// TestControlFlowOpsValidationErrors tests that control flow ops properly validate their inputs.
func TestControlFlowOpsValidationErrors(t *testing.T) {
	builder := backend.Builder("test_control_flow")
	mainFn := builder.Main()

	// Create a closure without calling Return() - this should be rejected
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Sort requires at least one input tensor (validated before closure)
	_, err = mainFn.Sort(closure, 0, true)
	if err == nil {
		t.Errorf("Expected error for sort with no inputs")
	} else if !strings.Contains(err.Error(), "requires at least one input tensor") {
		t.Errorf("Error mismatch: expected 'requires at least one input tensor', got %q", err.Error())
	}

	// Sort with input should error: closure has no Return() called
	input, _ := mainFn.Constant([]float32{1.0, 2.0}, 2)
	_, err = mainFn.Sort(closure, 0, true, input)
	if err == nil {
		t.Errorf("Expected error for sort with unreturned closure")
	} else if !strings.Contains(err.Error(), "must have Return() called") {
		t.Errorf("Error mismatch: expected 'must have Return() called', got %q", err.Error())
	}

	// While requires at least one initial state value (validated before closure)
	_, err = mainFn.While(closure, closure)
	if err == nil {
		t.Errorf("Expected error for while with no state")
	} else if !strings.Contains(err.Error(), "requires at least one initial state value") {
		t.Errorf("Error mismatch: expected 'requires at least one initial state value', got %q", err.Error())
	}

	// While with state should error: closure has no Return() called
	state, _ := mainFn.Constant([]int32{0})
	_, err = mainFn.While(closure, closure, state)
	if err == nil {
		t.Errorf("Expected error for while with unreturned closure")
	} else if !strings.Contains(err.Error(), "must have Return() called") {
		t.Errorf("Error mismatch: expected 'must have Return() called', got %q", err.Error())
	}

	// If should error: closure has no Return() called
	pred, _ := mainFn.Constant([]bool{true})
	_, err = mainFn.If(pred, closure, closure)
	if err == nil {
		t.Errorf("Expected error for if with unreturned closure")
	} else if !strings.Contains(err.Error(), "must have Return() called") {
		t.Errorf("Error mismatch: expected 'must have Return() called', got %q", err.Error())
	}
}

// TestCallNotImplemented tests that Call returns not implemented error.
func TestCallNotImplemented(t *testing.T) {
	builder := backend.Builder("test_call")
	mainFn := builder.Main()

	// Create a named function
	namedFn, err := builder.NewFunction("helper")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Call should return not implemented
	_, err = mainFn.Call(namedFn)
	if err == nil {
		t.Errorf("Expected error for Call (not implemented)")
	}
}

// TestClosurePreCompilation tests that closures are pre-compiled during Return().
func TestClosurePreCompilation(t *testing.T) {
	builder := backend.Builder("test_closure_precompilation")
	mainFn := builder.Main()

	// Create a closure with operations
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Add a parameter
	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Add a constant
	c, err := closure.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Add operation
	sum, err := closure.Add(x, c)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Before Return, compiled should be nil
	closureFn := closure.(*gobackend.Function)
	if closureFn.Compiled != nil {
		t.Errorf("Closure should not be compiled before Return()")
	}

	// Return from closure
	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// After Return, compiled should be set
	if closureFn.Compiled == nil {
		t.Errorf("Closure should be compiled after Return()")
	}

	// Verify compiled closure properties
	cc := closureFn.Compiled
	if cc.NumNodesToProcess <= 0 {
		t.Errorf("Should have nodes to process")
	}
	if len(cc.OutputNodes) != 1 {
		t.Errorf("Expected 1 output, got %d", len(cc.OutputNodes))
	}
	if cc.NumUses == nil {
		t.Errorf("Should have NumUses")
	}
}

// TestCompiledClosureExecute tests CompiledClosure.Execute() with a simple add operation.
func TestCompiledClosureExecute(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_execute")
	mainFn := builder.Main()

	// Create a closure: f(x, y) = x + y
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 3), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(x, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Get the compiled closure
	closureFn := closure.(*gobackend.Function)
	cc := closureFn.Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// Create input buffers
	xBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 3), []float32{1.0, 2.0, 3.0})
	yBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 3), []float32{10.0, 20.0, 30.0})

	// Execute the closure
	b := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(b, []*gobackend.Buffer{xBuf, yBuf}, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}

	// Verify the result
	result := outputs[0]
	if result == nil {
		t.Fatalf("result is nil")
	}
	if !result.RawShape.Equal(shapes.Make(dtypes.Float32, 3)) {
		t.Errorf("result shape mismatch")
	}

	resultFlat := result.Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{11.0, 22.0, 33.0}, resultFlat); !ok {
		t.Errorf("result mismatch:\n%s", diff)
	}
}

// TestCompiledClosureMultipleExecutions tests executing a closure multiple times with different inputs.
func TestCompiledClosureMultipleExecutions(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_multiple")
	mainFn := builder.Main()

	// Create a closure: f(x) = x * 2
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	two, err := closure.Constant([]float32{2.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	product, err := closure.Mul(x, two)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{product}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	cc := closure.(*gobackend.Function).Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	b := backend.(*gobackend.Backend)

	// Execute multiple times with different inputs
	testCases := []struct {
		input    []float32
		expected []float32
	}{
		{[]float32{1.0, 2.0}, []float32{2.0, 4.0}},
		{[]float32{5.0, 10.0}, []float32{10.0, 20.0}},
		{[]float32{-1.0, 0.0}, []float32{-2.0, 0.0}},
	}

	for i, tc := range testCases {
		inputBuf_compute, err := backend.BufferFromFlatData(0, tc.input, shapes.Make(dtypes.Float32, 2))
		if err != nil {
			t.Fatalf("BufferFromFlatData failed: %+v", err)
		}
		inputBuf := inputBuf_compute.(*gobackend.Buffer)

		outputs, err := cc.Execute(b, []*gobackend.Buffer{inputBuf}, nil, nil, nil, nil)
		if err != nil {
			t.Fatalf("Execution %d failed: %+v", i, err)
		}
		if len(outputs) != 1 {
			t.Fatalf("Execution %d expected 1 output, got %d", i, len(outputs))
		}

		resultFlat := outputs[0].Flat.([]float32)
		if ok, diff := testutil.IsEqual(tc.expected, resultFlat); !ok {
			t.Errorf("Execution %d result mismatch:\n%s", i, diff)
		}
	}
}

// TestCompiledClosureWithConstants tests a closure that uses only constants.
func TestCompiledClosureWithConstants(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_constants")
	mainFn := builder.Main()

	// Create a closure that returns a constant sum: f() = 1 + 2
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	a, err := closure.Constant([]float32{1.0}, 1)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	b, err := closure.Constant([]float32{2.0}, 1)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(a, b)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	cc := closure.(*gobackend.Function).Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// Execute with no inputs
	goBackend := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(goBackend, []*gobackend.Buffer{}, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}

	resultFlat := outputs[0].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{3.0}, resultFlat); !ok {
		t.Errorf("result mismatch:\n%s", diff)
	}
}

// TestCompiledClosureMultipleOutputs tests a closure with multiple outputs.
func TestCompiledClosureMultipleOutputs(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_multi_outputs")
	mainFn := builder.Main()

	// Create a closure: f(x) = (x+1, x*2)
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	one, err := closure.Constant([]float32{1.0, 1.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	two, err := closure.Constant([]float32{2.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(x, one)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	product, err := closure.Mul(x, two)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum, product}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	cc := closure.(*gobackend.Function).Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	inputBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{5.0, 10.0})

	b := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(b, []*gobackend.Buffer{inputBuf}, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 2 {
		t.Fatalf("Expected 2 outputs, got %d", len(outputs))
	}

	// First output: x + 1 = [6, 11]
	result0 := outputs[0].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{6.0, 11.0}, result0); !ok {
		t.Errorf("output 0 mismatch:\n%s", diff)
	}

	// Second output: x * 2 = [10, 20]
	result1 := outputs[1].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{10.0, 20.0}, result1); !ok {
		t.Errorf("output 1 mismatch:\n%s", diff)
	}
}

// TestCompiledClosureChainedOperations tests a closure with chained operations.
func TestCompiledClosureChainedOperations(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_chained")
	mainFn := builder.Main()

	// Create a closure: f(x) = (x + 1) * 2 - 3
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	one, err := closure.Constant([]float32{1.0, 1.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	two, err := closure.Constant([]float32{2.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	three, err := closure.Constant([]float32{3.0, 3.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(x, one)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	product, err := closure.Mul(sum, two)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	diff, err := closure.Sub(product, three)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{diff}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	cc := closure.(*gobackend.Function).Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// x = [1, 2]
	// (x + 1) = [2, 3]
	// (x + 1) * 2 = [4, 6]
	// (x + 1) * 2 - 3 = [1, 3]
	inputBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{1.0, 2.0})

	goBackend := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(goBackend, []*gobackend.Buffer{inputBuf}, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}

	resultFlat := outputs[0].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{1.0, 3.0}, resultFlat); !ok {
		t.Errorf("result mismatch:\n%s", diff)
	}
}

// TestCompiledClosureInputValidation tests that Execute validates input count.
func TestCompiledClosureInputValidation(t *testing.T) {
	builder := backend.Builder("test_compiled_closure_validation")
	mainFn := builder.Main()

	// Create a closure with 2 parameters
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(x, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	cc := closure.(*gobackend.Function).Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// Try to execute with wrong number of inputs
	xBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{1.0, 2.0})

	goBackend := backend.(*gobackend.Backend)

	// Too few inputs
	_, err = cc.Execute(goBackend, []*gobackend.Buffer{xBuf}, nil, nil, nil, nil)
	if err == nil {
		t.Errorf("Expected error for too few inputs")
	} else if !strings.Contains(err.Error(), "expects 2 inputs, got 1") {
		t.Errorf("Error mismatch: expected 'expects 2 inputs, got 1', got %q", err.Error())
	}

	// Too many inputs
	_, err = cc.Execute(goBackend, []*gobackend.Buffer{xBuf, xBuf, xBuf}, nil, nil, nil, nil)
	if err == nil {
		t.Errorf("Expected error for too many inputs")
	} else if !strings.Contains(err.Error(), "expects 2 inputs, got 3") {
		t.Errorf("Error mismatch: expected 'expects 2 inputs, got 3', got %q", err.Error())
	}
}

// TestMainFunctionNotCompiled tests that main functions are not pre-compiled.
func TestMainFunctionNotCompiled(t *testing.T) {
	builder := backend.Builder("test_main_not_compiled")
	mainFn := builder.Main()

	// Create a constant and return it
	c, err := mainFn.Constant([]float32{1.0}, 1)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = mainFn.Return([]compute.Value{c}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Main function should not have a compiled closure
	mainFnImpl := mainFn.(*gobackend.Function)
	if mainFnImpl.Compiled != nil {
		t.Errorf("Main function should not be pre-compiled")
	}
}

// TestClosureCapturingParentNode tests that using a node from a parent function
// (closure capturing) works correctly by creating capture nodes.
func TestClosureCapturingParentNode(t *testing.T) {
	builder := backend.Builder("test_closure_capture")
	mainFn := builder.Main()

	// Create a constant in the main function
	parentNode, err := mainFn.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the closure
	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the parent node in the closure - this should create a capture node
	sum, err := closure.Add(parentNode, y)
	if err != nil {
		t.Errorf("Using a parent function's node in a closure should work, got error: %+v", err)
	}
	if sum == nil {
		t.Fatalf("sum is nil")
	}

	// Return the sum
	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Verify the closure has captured the parent node
	closureFn := closure.(*gobackend.Function)
	if len(closureFn.CapturedParentNodes) != 1 {
		t.Errorf("Expected 1 captured parent node, got %d", len(closureFn.CapturedParentNodes))
	}
	if len(closureFn.CapturedLocalNodes) != 1 {
		t.Errorf("Expected 1 captured local node, got %d", len(closureFn.CapturedLocalNodes))
	}
}

// TestClosureExecuteWithCapturedValues tests that executing a closure with captured values
// works correctly. This verifies that the function-local nodes architecture handles
// captured value buffers correctly during execution.
func TestClosureExecuteWithCapturedValues(t *testing.T) {
	builder := backend.Builder("test_closure_execute_capture")
	mainFn := builder.Main()

	// Create a constant in the main function that will be captured
	parentConst, err := mainFn.Constant([]float32{10.0, 20.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a closure that captures the parent constant
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the closure
	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the captured parent constant in the closure: result = parentConst + y
	sum, err := closure.Add(parentConst, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Return the sum
	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Get the compiled closure
	closureFn := closure.(*gobackend.Function)
	if len(closureFn.CapturedParentNodes) != 1 {
		t.Errorf("Expected 1 captured parent node, got %d", len(closureFn.CapturedParentNodes))
	}

	cc := closureFn.Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// Prepare the captured value buffer (simulating what an If/While executor would do)
	capturedBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{10.0, 20.0})

	// Prepare the input parameter buffer: y = [1, 2]
	inputBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{1.0, 2.0})

	// Execute the closure with captured values
	// Expected: [10, 20] + [1, 2] = [11, 22]
	goBackend := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(goBackend, []*gobackend.Buffer{inputBuf}, nil, []*gobackend.Buffer{capturedBuf}, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}

	resultFlat := outputs[0].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{11.0, 22.0}, resultFlat); !ok {
		t.Errorf("result mismatch:\n%s", diff)
	}
}

// TestClosureExecuteWithNestedCapturedValues tests that nested closures with captured values
// from grandparent scope work correctly during execution.
func TestClosureExecuteWithNestedCapturedValues(t *testing.T) {
	builder := backend.Builder("test_nested_closure_execute_capture")
	mainFn := builder.Main()

	// Create a constant in the main function (grandparent)
	grandparentConst, err := mainFn.Constant([]float32{100.0, 200.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create first closure (parent) - this will also capture the grandparent value
	closure1, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create nested closure (child) that captures the grandparent value
	closure2, err := closure1.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the nested closure
	y, err := closure2.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the captured grandparent constant: result = grandparentConst * y
	product, err := closure2.Mul(grandparentConst, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Return the product
	err = closure2.Return([]compute.Value{product}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Verify capture chain: grandparent -> parent capture -> child capture
	closure1Fn := closure1.(*gobackend.Function)
	closure2Fn := closure2.(*gobackend.Function)

	// Parent closure should capture the grandparent value
	if len(closure1Fn.CapturedParentNodes) != 1 {
		t.Errorf("Parent closure should capture grandparent")
	}

	// Child closure should capture from parent (the parent's capture node)
	if len(closure2Fn.CapturedParentNodes) != 1 {
		t.Errorf("Child closure should capture from parent")
	}
	if closure1Fn.CapturedLocalNodes[0] != closure2Fn.CapturedParentNodes[0] {
		t.Errorf("Child should capture parent's capture node, not grandparent directly")
	}

	// Get the compiled closure
	cc := closure2Fn.Compiled
	if cc == nil {
		t.Fatalf("compiled closure is nil")
	}

	// Prepare the captured value buffer (the grandparent constant value)
	capturedBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{100.0, 200.0})

	// Prepare the input parameter buffer: y = [2, 3]
	inputBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2), []float32{2.0, 3.0})

	// Execute the nested closure with captured values
	// Expected: [100, 200] * [2, 3] = [200, 600]
	goBackend := backend.(*gobackend.Backend)
	outputs, err := cc.Execute(goBackend, []*gobackend.Buffer{inputBuf}, nil, []*gobackend.Buffer{capturedBuf}, nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}

	resultFlat := outputs[0].Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{200.0, 600.0}, resultFlat); !ok {
		t.Errorf("result mismatch:\n%s", diff)
	}
}

// TestClosureCapturingGrandparentNode tests that using a node from a grandparent function
// (nested closure capturing) works correctly by creating capture nodes.
func TestClosureCapturingGrandparentNode(t *testing.T) {
	builder := backend.Builder("test_nested_closure_capture")
	mainFn := builder.Main()

	// Create a constant in the main function
	parentNode, err := mainFn.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create first closure
	closure1, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create second (nested) closure
	closure2, err := closure1.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the nested closure
	y, err := closure2.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the grandparent node in the nested closure - this should create a capture node
	sum, err := closure2.Add(parentNode, y)
	if err != nil {
		t.Errorf("Using a grandparent function's node in a nested closure should work, got error: %+v", err)
	}
	if sum == nil {
		t.Fatalf("sum is nil")
	}

	// Return from closure2
	err = closure2.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Verify the nested closure has captured the grandparent node
	closure2Fn := closure2.(*gobackend.Function)
	if len(closure2Fn.CapturedParentNodes) != 1 {
		t.Errorf("Expected 1 captured parent node, got %d", len(closure2Fn.CapturedParentNodes))
	}
	if len(closure2Fn.CapturedLocalNodes) != 1 {
		t.Errorf("Expected 1 captured local node, got %d", len(closure2Fn.CapturedLocalNodes))
	}
}

// TestClosureSameFunctionNodesAllowed tests that using nodes from the same function is allowed.
func TestClosureSameFunctionNodesAllowed(t *testing.T) {
	builder := backend.Builder("test_same_function_nodes")
	mainFn := builder.Main()

	// Create a closure
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create nodes in the closure
	x, err := closure.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	c, err := closure.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Using nodes from the same function should work fine
	sum, err := closure.Add(x, c)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if sum == nil {
		t.Fatalf("sum is nil")
	}

	// Return should also work
	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
}

// TestCapturedParentNodesPropagation tests that captured values are properly tracked
// for DAG dependency and lifetime management.
func TestCapturedParentNodesPropagation(t *testing.T) {
	builder := backend.Builder("test_captured_values_propagation")
	mainFn := builder.Main()

	// Create a constant in the main function
	parentValue, err := mainFn.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a closure that captures the parent value
	closure, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the closure
	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the parent value in the closure
	sum, err := closure.Add(parentValue, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Verify the closure's captured values
	closureFn := closure.(*gobackend.Function)
	if len(closureFn.CapturedParentNodes) != 1 {
		t.Errorf("Expected 1 captured parent node")
	}
	if closureFn.CapturedParentNodes[0] != parentValue.(*gobackend.Node) {
		t.Errorf("captured parent node mismatch")
	}

	// Verify that CapturedParentNodes() returns the list
	captured := closureFn.CapturedParentNodes
	if len(captured) != 1 {
		t.Errorf("Expected 1 captured parent node from CapturedParentNodes()")
	}
	if captured[0] != parentValue.(*gobackend.Node) {
		t.Errorf("CapturedParentNodes mismatch")
	}
}

// TestAddNodeCapturedInputs tests that AddNodeCapturedInputs properly sets up
// captured inputs on a node for DAG tracking.
func TestAddNodeCapturedInputs(t *testing.T) {
	builder := backend.Builder("test_add_node_captured_inputs")
	mainFnImpl := builder.Main().(*gobackend.Function)

	// Create a value in the main function
	parentValue, err := mainFnImpl.Constant([]float32{1.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a closure that captures the parent value
	closure, err := mainFnImpl.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	y, err := closure.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	sum, err := closure.Add(parentValue, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	closureFn := closure.(*gobackend.Function)

	// Create a dummy node (simulating an If/While op that uses the closure)
	dummyNode := &gobackend.Node{
		Index:    999,
		OpType:   compute.OpTypeIdentity,
		Function: mainFnImpl,
	}

	// Add captured inputs to the node
	dummyNode.AddNodeCapturedInputs(closureFn)

	// Verify the node has captured inputs (one closure with one captured value)
	if len(dummyNode.CapturedInputs) != 1 {
		t.Errorf("Expected 1 captured input, got %d", len(dummyNode.CapturedInputs))
	}
	if len(dummyNode.CapturedInputs[0]) != 1 {
		t.Errorf("Expected 1 captured input in closure 0, got %d", len(dummyNode.CapturedInputs[0]))
	}
	if dummyNode.CapturedInputs[0][0] != parentValue.(*gobackend.Node) {
		t.Errorf("Captured input mismatch")
	}
}

// TestNestedClosureCaptureChain tests that nested closures properly propagate
// captures through intermediate closures.
func TestNestedClosureCaptureChain(t *testing.T) {
	builder := backend.Builder("test_nested_closure_chain")
	mainFn := builder.Main()

	// Create a value in the main function (grandparent)
	grandparentValue, err := mainFn.Constant([]float32{10.0, 20.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create first closure (parent)
	closure1, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create second closure (child) - nested
	closure2, err := closure1.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a parameter in the nested closure
	y, err := closure2.Parameter("y", shapes.Make(dtypes.Float32, 2), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Use the grandparent value in the nested closure
	// This should trigger capture propagation: grandparent -> parent -> child
	sum, err := closure2.Add(grandparentValue, y)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	err = closure2.Return([]compute.Value{sum}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Verify the chain:
	// 1. Parent closure (closure1) should capture the grandparent value
	closure1Fn := closure1.(*gobackend.Function)
	if len(closure1Fn.CapturedParentNodes) != 1 {
		t.Errorf("Expected parent to capture grandparent")
	}
	if closure1Fn.CapturedParentNodes[0] != grandparentValue.(*gobackend.Node) {
		t.Errorf("captured parent node mismatch")
	}

	// 2. Child closure (closure2) should capture the parent's capture node
	closure2Fn := closure2.(*gobackend.Function)
	if len(closure2Fn.CapturedParentNodes) != 1 {
		t.Errorf("Expected child to capture from parent")
	}
	// The captured value should be the parent's capture node, not the original
	if closure2Fn.CapturedParentNodes[0] != closure1Fn.CapturedLocalNodes[0] {
		t.Errorf("Child should capture parent's capture node, not grandparent directly")
	}
}

// TestIfOperation tests the If control flow operation.
func TestIfOperation(t *testing.T) {
	builder := backend.Builder("test_if")
	mainFn := builder.Main()

	// Create true branch: returns constant 10
	trueBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	trueConst, err := trueBranch.Constant([]int32{10})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = trueBranch.Return([]compute.Value{trueConst}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create false branch: returns constant 20
	falseBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	falseConst, err := falseBranch.Constant([]int32{20})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = falseBranch.Return([]compute.Value{falseConst}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create predicate parameter
	pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create If operation
	results, err := mainFn.If(pred, trueBranch, falseBranch)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(results) != 1 {
		t.Fatalf("Expected 1 result, got %d", len(results))
	}

	// Return the result
	err = mainFn.Return(results, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Compile and execute with true
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	trueInput := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{true})
	outputs, err := exec.Execute([]compute.Buffer{trueInput}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	if ok, diff := testutil.IsEqual([]int32{10}, outputs[0].(*gobackend.Buffer).Flat); !ok {
		t.Errorf("true branch output mismatch:\n%s", diff)
	}

	// Execute with false
	falseInput := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{false})
	outputs, err = exec.Execute([]compute.Buffer{falseInput}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	if ok, diff := testutil.IsEqual([]int32{20}, outputs[0].(*gobackend.Buffer).Flat); !ok {
		t.Errorf("false branch output mismatch:\n%s", diff)
	}
}

// TestWhileOperation tests the While control flow operation.
func TestWhileOperation(t *testing.T) {
	builder := backend.Builder("test_while")
	mainFn := builder.Main()

	// Create condition closure: counter < 5
	cond, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	condCounter, err := cond.Parameter("counter", shapes.Make(dtypes.Int32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	condLimit, err := cond.Constant([]int32{5})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	condResult, err := cond.LessThan(condCounter, condLimit)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = cond.Return([]compute.Value{condResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create body closure: counter + 1
	body, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	bodyCounter, err := body.Parameter("counter", shapes.Make(dtypes.Int32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	bodyOne, err := body.Constant([]int32{1})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	bodyResult, err := body.Add(bodyCounter, bodyOne)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = body.Return([]compute.Value{bodyResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create initial state
	initCounter, err := mainFn.Constant([]int32{0})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create While operation
	results, err := mainFn.While(cond, body, initCounter)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(results) != 1 {
		t.Fatalf("Expected 1 result, got %d", len(results))
	}

	// Return the result
	err = mainFn.Return(results, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Compile and execute
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	outputs, err := exec.Execute(nil, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	if ok, diff := testutil.IsEqual([]int32{5}, outputs[0].(*gobackend.Buffer).Flat); !ok {
		t.Errorf("while result mismatch:\n%s", diff)
	}
}

// TestSortOperation tests the Sort control flow operation.
func TestSortOperation(t *testing.T) {
	builder := backend.Builder("test_sort")
	mainFn := builder.Main()

	// Create comparator closure: lhs < rhs (ascending sort)
	comp, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	lhs, err := comp.Parameter("lhs", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	rhs, err := comp.Parameter("rhs", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	compResult, err := comp.LessThan(lhs, rhs)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = comp.Return([]compute.Value{compResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create input parameter
	input, err := mainFn.Parameter("input", shapes.Make(dtypes.Float32, 5), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create Sort operation
	results, err := mainFn.Sort(comp, 0, false, input)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(results) != 1 {
		t.Fatalf("Expected 1 result, got %d", len(results))
	}

	// Return the result
	err = mainFn.Return(results, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Compile and execute
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	inputBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 5), []float32{5.0, 2.0, 8.0, 1.0, 3.0})
	outputs, err := exec.Execute([]compute.Buffer{inputBuf}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	if ok, diff := testutil.IsEqual([]float32{1.0, 2.0, 3.0, 5.0, 8.0}, outputs[0].(*gobackend.Buffer).Flat); !ok {
		t.Errorf("sort result mismatch:\n%s", diff)
	}
}

// TestClosureCaptureExecutionWithIf tests that captured values work correctly with If operations.
func TestClosureCaptureExecutionWithIf(t *testing.T) {
	builder := backend.Builder("test_closure_capture_if")
	mainFn := builder.Main()

	// Create a constant in the main function that will be captured
	capturedConst, err := mainFn.Constant([]float32{10.0, 20.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create parameter for the predicate
	pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create true branch that uses the captured constant
	trueBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// In true branch: return capturedConst * 2
	two, err := trueBranch.Constant([]float32{2.0, 2.0}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	trueResult, err := trueBranch.Mul(capturedConst, two)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = trueBranch.Return([]compute.Value{trueResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create false branch that uses the captured constant
	falseBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// In false branch: return capturedConst / 2
	half, err := falseBranch.Constant([]float32{0.5, 0.5}, 2)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	falseResult, err := falseBranch.Mul(capturedConst, half)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = falseBranch.Return([]compute.Value{falseResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create If operation
	ifOutputs, err := mainFn.If(pred, trueBranch, falseBranch)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Return the If result
	err = mainFn.Return(ifOutputs, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Compile and execute
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Test with pred = true
	trueInput := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{true})
	outputs, err := exec.Execute([]compute.Buffer{trueInput}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	resultFlat := outputs[0].(*gobackend.Buffer).Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{20.0, 40.0}, resultFlat); !ok {
		t.Errorf("True branch output mismatch:\n%s", diff)
	}

	// Test with pred = false
	falseInput := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{false})
	outputs, err = exec.Execute([]compute.Buffer{falseInput}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	resultFlat = outputs[0].(*gobackend.Buffer).Flat.([]float32)
	if ok, diff := testutil.IsEqual([]float32{5.0, 10.0}, resultFlat); !ok {
		t.Errorf("False branch output mismatch:\n%s", diff)
	}
}

// TestParallelIfsSharingCapturedValue checks that sibling If ops capturing the same buffer don't race
// releasing it when executed in parallel. The race is only detected with -race.
func TestParallelIfsSharingCapturedValue(t *testing.T) {
	parallelBackend := must.M1(gobackend.New("ops_parallel"))
	defer parallelBackend.Finalize()
	builder := parallelBackend.Builder(t.Name())
	mainFn := builder.Main()
	x := must.M1(mainFn.Parameter("x", shapes.Make(dtypes.Float32), nil))
	negX := must.M1(mainFn.Neg(x))
	pred := must.M1(mainFn.Constant([]bool{true}))
	newIf := func() compute.Value {
		branch := must.M1(mainFn.Closure())
		must.M(branch.Return([]compute.Value{negX}, nil))
		return must.M1(mainFn.If(pred, branch, branch))[0]
	}
	must.M(mainFn.Return([]compute.Value{must.M1(mainFn.Add(newIf(), newIf()))}, nil))
	exec := must.M1(builder.Compile())
	defer exec.Finalize()

	xBuf := must.M1(parallelBackend.BufferFromFlatData(0, []float32{1}, shapes.Make(dtypes.Float32)))
	for range 100 {
		outputs := must.M1(exec.Execute([]compute.Buffer{xBuf}, nil, 0))
		if got := outputs[0].(*gobackend.Buffer).Flat.([]float32)[0]; got != -2 {
			t.Fatalf("got %v, want -2", got)
		}
	}
}

// TestIfDonatedCapturedValue checks that a captured buffer donated to the executed If branch isn't
// released again after the If, while it's still in use as the If output.
func TestIfDonatedCapturedValue(t *testing.T) {
	builder := backend.Builder(t.Name())
	mainFn := builder.Main()
	x := must.M1(mainFn.Parameter("x", shapes.Make(dtypes.Float32), nil))
	negX := must.M1(mainFn.Neg(x)) // Only used by trueBranch, so it is donated to it.
	trueBranch := must.M1(mainFn.Closure())
	must.M(trueBranch.Return([]compute.Value{negX}, nil))
	falseBranch := must.M1(mainFn.Closure())
	must.M(falseBranch.Return([]compute.Value{x}, nil))
	pred := must.M1(mainFn.Constant([]bool{true}))
	ifOut := must.M1(mainFn.If(pred, trueBranch, falseBranch))[0]
	must.M(mainFn.Return([]compute.Value{must.M1(mainFn.Neg(ifOut))}, nil))
	exec := must.M1(builder.Compile())
	defer exec.Finalize()

	outputs, err := exec.Execute([]compute.Buffer{makeBuffer(t, shapes.Make(dtypes.Float32), []float32{1})}, nil, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	if got := outputs[0].(*gobackend.Buffer).Flat.([]float32)[0]; got != 1 {
		t.Fatalf("got %v, want 1", got)
	}
}

// TestClosureCaptureExecutionWithWhile tests that captured values work correctly with While operations.
func TestClosureCaptureExecutionWithWhile(t *testing.T) {
	builder := backend.Builder("test_closure_capture_while")
	mainFn := builder.Main()

	// Create a constant in the main function that will be captured by the body (scalar)
	addAmount, err := mainFn.Constant([]float32{1.0})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create a threshold constant for the condition (scalar)
	threshold, err := mainFn.Constant([]float32{5.0})
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create parameter for initial counter value (scalar)
	counter, err := mainFn.Parameter("counter", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create condition: counter < threshold (returns scalar boolean)
	cond, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	condCounter, err := cond.Parameter("counter", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	condResult, err := cond.LessThan(condCounter, threshold) // Uses captured threshold
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = cond.Return([]compute.Value{condResult}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create body: counter + addAmount (uses captured addAmount)
	body, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	bodyCounter, err := body.Parameter("counter", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	newCounter, err := body.Add(bodyCounter, addAmount) // Uses captured addAmount
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	err = body.Return([]compute.Value{newCounter}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Create While operation
	whileOutputs, err := mainFn.While(cond, body, counter)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Return the While result
	err = mainFn.Return(whileOutputs, nil)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Compile and execute
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	// Test with initial counter = 0 (scalar)
	counterInput := makeBuffer(t, shapes.Make(dtypes.Float32), []float32{0.0})
	outputs, err := exec.Execute([]compute.Buffer{counterInput}, nil, 0)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("Expected 1 output, got %d", len(outputs))
	}
	resultFlat := outputs[0].(*gobackend.Buffer).Flat.([]float32)
	// Should loop until counter >= 5.0, so 0+1+1+1+1+1 = 5
	if ok, diff := testutil.IsEqual([]float32{5.0}, resultFlat); !ok {
		t.Errorf("While result mismatch:\n%s", diff)
	}
}

func TestEstimatedTemporaryMemory(t *testing.T) {
	// 1. Static function: should return a non-negative estimated byte count.
	{
		builder := backend.Builder("test_estimated_memory_static")
		mainFn := builder.Main()
		p, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 10, 20), nil)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		addRes, err := mainFn.Add(p, p)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		err = mainFn.Return([]compute.Value{addRes}, nil)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		estMem := exec.(*gobackend.Executable).EstimatedTemporaryMemory()
		if estMem <= 0 {
			t.Errorf("expected positive estimated temporary memory for static graph, got %d", estMem)
		}
	}

	// 2. Dynamic function: should return int64(shapes.DynamicDim) (-1).
	{
		builder := backend.Builder("test_estimated_memory_dynamic")
		mainFn := builder.Main()
		p, err := mainFn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 20}, []string{"batch", ""}), nil)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		addRes, err := mainFn.Add(p, p)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		err = mainFn.Return([]compute.Value{addRes}, nil)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		estMem := exec.(*gobackend.Executable).EstimatedTemporaryMemory()
		if estMem != int64(shapes.DynamicDim) {
			t.Errorf("expected EstimatedTemporaryMemory() == DynamicDim (%d) for dynamic graph, got %d", shapes.DynamicDim, estMem)
		}
	}
}

func TestConstantFromBuffer_ZeroCopyAndReuse(t *testing.T) {
	be := backend.(*gobackend.Backend)
	buf, err := be.BufferFromFlatData(0, []float32{1.5, 2.5, 3.5, 4.5}, shapes.Make(dtypes.Float32, 2, 2))
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	goBuf := buf.(*gobackend.Buffer)
	origPtr := unsafe.SliceData(goBuf.RawBytes)

	b1 := be.Builder("const_buf_b1")
	fn1 := b1.Main()
	val1, err := fn1.ConstantFromBuffer(buf, true)
	if err != nil {
		t.Fatalf("ConstantFromBuffer failed: %+v", err)
	}
	if err := buf.Finalize(); err != nil {
		t.Fatalf("Finalize after donate failed: %+v", err)
	}
	node1 := val1.(*gobackend.Node)
	cd1 := node1.Data.(*gobackend.ConstantData)
	adoptedPtr := unsafe.SliceData(cd1.Buffer().RawBytes)
	if adoptedPtr != origPtr {
		t.Fatalf("Expected zero-copy adoption: origPtr=%p, adoptedPtr=%p", origPtr, adoptedPtr)
	}
	if err := fn1.Return([]compute.Value{val1}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	exec1, err := b1.Compile()
	if err != nil {
		t.Fatalf("Compile b1 failed: %+v", err)
	}
	// Simulate CompileStandalone finalizing the first builder before a second builder reuses val1.
	b1.(*gobackend.Builder).Finalize()

	b2 := be.Builder("const_buf_b2")
	fn2 := b2.Main()
	p, _ := fn2.Parameter("x", shapes.Make(dtypes.Float32, 2, 2), nil)
	sum, err := fn2.Add(val1, p)
	if err != nil {
		t.Fatalf("Add reusing finalized-builder shared constant failed: %+v", err)
	}
	if err := fn2.Return([]compute.Value{sum}, nil); err != nil {
		t.Fatalf("Return b2 failed: %+v", err)
	}
	exec2, err := b2.Compile()
	if err != nil {
		t.Fatalf("Compile b2 failed: %+v", err)
	}
	defer exec2.Finalize()
	defer exec1.Finalize()

	inBuf, _ := be.BufferFromFlatData(0, []float32{1, 1, 1, 1}, shapes.Make(dtypes.Float32, 2, 2))
	defer inBuf.Finalize()
	outs, err := exec2.Execute([]compute.Buffer{inBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute b2 failed: %+v", err)
	}
	defer outs[0].Finalize()
	got := make([]float32, 4)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatalf("ToFlatData failed: %+v", err)
	}
	want := []float32{2.5, 3.5, 4.5, 5.5}
	if ok, diff := testutil.IsEqual(want, got); !ok {
		t.Errorf("Unexpected result:\n%s", diff)
	}
}

// TestParallelPlanLeafPreResolution verifies executeParallel when graphs consist solely of
// constants or parameters (parallelExpected == 0), or combine many leaf constants with
// multi-step compute chains.
func TestParallelPlanLeafPreResolution(t *testing.T) {
	be, err := gobackend.New("ops_parallel")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer be.Finalize()

	t.Run("ConstantOnly", func(t *testing.T) {
		b := be.Builder("const_only")
		fn := b.Main()
		c, err := fn.Constant([]float32{3, 4, 5}, 3)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{c}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		outs, err := exec.Execute(nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 3)
		_ = outs[0].ToFlatData(got)
		if ok, diff := testutil.IsEqual([]float32{3, 4, 5}, got); !ok {
			t.Fatalf("mismatch:\n%s", diff)
		}
	})

	t.Run("ParameterPassthrough", func(t *testing.T) {
		b := be.Builder("param_only")
		fn := b.Main()
		p, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{p}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		for _, donate := range []bool{false, true} {
			inBuf, _ := be.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shapes.Make(dtypes.Float32, 4))
			outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{donate}, 0)
			if err != nil {
				t.Fatalf("donate=%v: %+v", donate, err)
			}
			got := make([]float32, 4)
			_ = outs[0].ToFlatData(got)
			outs[0].Finalize()
			if !donate {
				inBuf.Finalize()
			}
			if ok, diff := testutil.IsEqual([]float32{1, 2, 3, 4}, got); !ok {
				t.Fatalf("donate=%v mismatch:\n%s", donate, diff)
			}
		}
	})

	t.Run("ManyConstantsChain", func(t *testing.T) {
		b := be.Builder("many_consts")
		fn := b.Main()
		x, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
		cur := x
		for i := range 32 {
			c, err := fn.Constant([]float32{float32(i), float32(i), float32(i), float32(i)}, 4)
			if err != nil {
				t.Fatal(err)
			}
			cur, err = fn.Add(cur, c)
			if err != nil {
				t.Fatal(err)
			}
		}
		_ = fn.Return([]compute.Value{cur}, nil)
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		inBuf, _ := be.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shapes.Make(dtypes.Float32, 4))
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 4)
		_ = outs[0].ToFlatData(got)
		// sum(0..31) = 496
		want := []float32{497, 498, 499, 500}
		if ok, diff := testutil.IsEqual(want, got); !ok {
			t.Fatalf("mismatch:\n%s", diff)
		}
	})
}

// TestFunctionRecompileAfterOptimize verifies that non-main functions containing dead nodes
// and BroadcastInDim patterns rewritten by Builder.Optimize() (which triggers DAGSort and
// renumbers Node.Index) are recompiled with fresh indices in Builder.Compile().
func TestFunctionRecompileAfterOptimize(t *testing.T) {
	builder := backend.Builder("test_recompile_after_optimize")

	subFn, err := builder.NewFunction("sub_opt")
	if err != nil {
		t.Fatalf("NewFunction: %+v", err)
	}
	px, err := subFn.Parameter("x", shapes.Make(dtypes.Float32, 3, 2), nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	c3, err := subFn.Constant([]float32{3.0})
	if err != nil {
		t.Fatalf("Constant: %+v", err)
	}
	// Dead node using c3 before the live BroadcastInDim + Mul pair rewritten by implicitbroadcast pass.
	if _, err := subFn.Mul(px, c3); err != nil {
		t.Fatalf("dead Mul: %+v", err)
	}
	b3, err := subFn.BroadcastInDim(c3, shapes.Make(dtypes.Float32, 3, 2), nil)
	if err != nil {
		t.Fatalf("BroadcastInDim: %+v", err)
	}
	liveMul, err := subFn.Mul(px, b3)
	if err != nil {
		t.Fatalf("live Mul: %+v", err)
	}
	if err := subFn.Return([]compute.Value{liveMul}, nil); err != nil {
		t.Fatalf("subFn.Return: %+v", err)
	}

	mainFn := builder.Main()
	in, err := mainFn.Parameter("in", shapes.Make(dtypes.Float32, 3, 2), nil)
	if err != nil {
		t.Fatalf("main Parameter: %+v", err)
	}
	outs, err := mainFn.Call(subFn, in)
	if err != nil {
		t.Fatalf("Call: %+v", err)
	}
	if err := mainFn.Return(outs, nil); err != nil {
		t.Fatalf("main Return: %+v", err)
	}

	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	inBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 3, 2), []float32{1, 2, 3, 4, 5, 6})
	results, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute: %+v", err)
	}
	got := results[0].(*gobackend.Buffer).Flat.([]float32)
	want := []float32{3, 6, 9, 12, 15, 18}
	if ok, diff := testutil.IsEqual(want, got); !ok {
		t.Fatalf("mismatch:\n%s", diff)
	}
}

// TestClosureDynamicCapturedBindings verifies that closures (If, While, Sort, and nested
// closures) bind dynamic dimensions from CapturedLocalNodes as well as Parameters (and
// inherit parent specialization bindings for unbound dynamic axes).
func TestClosureDynamicCapturedBindings(t *testing.T) {
	t.Run("If_CapturedDynamicTensorWithIota", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		builder := backend.Builder("test_if_captured_dynamic_iota")
		mainFn := builder.Main()

		pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
		if err != nil {
			t.Fatalf("Parameter(pred): %+v", err)
		}
		x, err := mainFn.Parameter("x", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter(x): %+v", err)
		}

		// trueBranch captures x and uses Iota with dynamic axis "batch" (no direct dynamic input on Iota).
		trueBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(true): %+v", err)
		}
		tIota, err := trueBranch.Iota(dynShape, 0)
		if err != nil {
			t.Fatalf("trueBranch.Iota: %+v", err)
		}
		tOut, err := trueBranch.Add(x, tIota)
		if err != nil {
			t.Fatalf("trueBranch.Add: %+v", err)
		}
		if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
			t.Fatalf("trueBranch.Return: %+v", err)
		}

		// falseBranch does NOT capture x, testing parent-binding inheritance for unbound "batch".
		falseBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(false): %+v", err)
		}
		fIota, err := falseBranch.Iota(dynShape, 0)
		if err != nil {
			t.Fatalf("falseBranch.Iota: %+v", err)
		}
		ten, err := falseBranch.Constant([]float32{10})
		if err != nil {
			t.Fatalf("falseBranch.Constant: %+v", err)
		}
		fOut, err := falseBranch.Mul(fIota, ten)
		if err != nil {
			t.Fatalf("falseBranch.Mul: %+v", err)
		}
		if err := falseBranch.Return([]compute.Value{fOut}, nil); err != nil {
			t.Fatalf("falseBranch.Return: %+v", err)
		}

		ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
		if err != nil {
			t.Fatalf("If: %+v", err)
		}
		if err := mainFn.Return(ifOuts, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		cases := []struct {
			pred  bool
			batch int
			xData []float32
			want  []float32
		}{
			{pred: true, batch: 2, xData: []float32{1, 2, 3, 4}, want: []float32{1, 2, 4, 5}},
			{pred: false, batch: 2, xData: []float32{1, 2, 3, 4}, want: []float32{0, 0, 10, 10}},
			{pred: true, batch: 3, xData: []float32{10, 20, 30, 40, 50, 60}, want: []float32{10, 20, 31, 41, 52, 62}},
			{pred: false, batch: 3, xData: []float32{10, 20, 30, 40, 50, 60}, want: []float32{0, 0, 10, 10, 20, 20}},
			{pred: true, batch: 0, xData: []float32{}, want: []float32{}},
			{pred: false, batch: 0, xData: []float32{}, want: []float32{}},
		}
		for _, tc := range cases {
			pBuf := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{tc.pred})
			xBuf := makeBuffer(t, shapes.Make(dtypes.Float32, tc.batch, 2), tc.xData)
			outs, err := exec.Execute([]compute.Buffer{pBuf, xBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute(pred=%v, batch=%d): %+v", tc.pred, tc.batch, err)
			}
			gotBuf := outs[0].(*gobackend.Buffer)
			wantShape := shapes.Make(dtypes.Float32, tc.batch, 2)
			if !gotBuf.RawShape.EqualDimensions(wantShape) {
				t.Fatalf("pred=%v batch=%d shape: got %s, want %s", tc.pred, tc.batch, gotBuf.RawShape, wantShape)
			}
			if ok, diff := testutil.IsEqual(tc.want, gotBuf.Flat.([]float32)); !ok {
				t.Errorf("pred=%v batch=%d mismatch:\n%s", tc.pred, tc.batch, diff)
			}
			_ = outs[0].Finalize()
			_ = pBuf.Finalize()
			_ = xBuf.Finalize()
		}
	})

	t.Run("If_CapturedDataDependentNonZero", func(t *testing.T) {
		builder := backend.Builder("test_if_captured_nonzero")
		mainFn := builder.Main()

		pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
		if err != nil {
			t.Fatalf("Parameter(pred): %+v", err)
		}
		mask, err := mainFn.Parameter("mask", shapes.Make(dtypes.Float32, 5), nil)
		if err != nil {
			t.Fatalf("Parameter(mask): %+v", err)
		}
		nz, err := mainFn.NonZero(mask, compute.NonZeroConfig{})
		if err != nil {
			t.Fatalf("NonZero: %+v", err)
		}
		nzShape, err := mainFn.Shape(nz)
		if err != nil {
			t.Fatalf("Shape(nz): %+v", err)
		}

		// mainFn has NO dynamic parameters (spec == nil in mainFn), so trueBranch must bind
		// NonZero's generated axis solely from CapturedLocalNodes.
		trueBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(true): %+v", err)
		}
		tIota, err := trueBranch.Iota(nzShape, 0)
		if err != nil {
			t.Fatalf("trueBranch.Iota: %+v", err)
		}
		tOut, err := trueBranch.Add(nz, tIota)
		if err != nil {
			t.Fatalf("trueBranch.Add: %+v", err)
		}
		if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
			t.Fatalf("trueBranch.Return: %+v", err)
		}

		falseBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(false): %+v", err)
		}
		two, err := falseBranch.Constant([]int64{2})
		if err != nil {
			t.Fatalf("falseBranch.Constant: %+v", err)
		}
		fOut, err := falseBranch.Mul(nz, two)
		if err != nil {
			t.Fatalf("falseBranch.Mul: %+v", err)
		}
		if err := falseBranch.Return([]compute.Value{fOut}, nil); err != nil {
			t.Fatalf("falseBranch.Return: %+v", err)
		}

		ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
		if err != nil {
			t.Fatalf("If: %+v", err)
		}
		if err := mainFn.Return(ifOuts, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		cases := []struct {
			pred bool
			mask []float32
			want []int64
		}{
			{pred: true, mask: []float32{0, 1, 0, 5, 0}, want: []int64{1 + 0, 3 + 1}},
			{pred: false, mask: []float32{0, 1, 0, 5, 0}, want: []int64{2, 6}},
			{pred: true, mask: []float32{1, 2, 0, 4, 5}, want: []int64{0 + 0, 1 + 1, 3 + 2, 4 + 3}},
			{pred: true, mask: []float32{0, 0, 0, 0, 0}, want: []int64{}},
		}
		for _, tc := range cases {
			pBuf := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{tc.pred})
			mBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 5), tc.mask)
			outs, err := exec.Execute([]compute.Buffer{pBuf, mBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute(pred=%v, mask=%v): %+v", tc.pred, tc.mask, err)
			}
			gotBuf := outs[0].(*gobackend.Buffer)
			if ok, diff := testutil.IsEqual(tc.want, gotBuf.Flat.([]int64)); !ok {
				t.Errorf("pred=%v mask=%v mismatch:\n%s", tc.pred, tc.mask, diff)
			}
			_ = outs[0].Finalize()
			_ = pBuf.Finalize()
			_ = mBuf.Finalize()
		}
	})

	t.Run("While_StaticStateWithCapturedDynamicTensor", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		builder := backend.Builder("test_while_static_state_dynamic_capture")
		mainFn := builder.Main()

		x, err := mainFn.Parameter("x", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter(x): %+v", err)
		}
		initIter, err := mainFn.Constant([]int64{0})
		if err != nil {
			t.Fatalf("Constant(0): %+v", err)
		}
		initAcc, err := mainFn.Constant([]float32{0})
		if err != nil {
			t.Fatalf("Constant(0.0): %+v", err)
		}

		// cond: loop while iter < batch (state params are purely static scalars; x is captured).
		cond, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(cond): %+v", err)
		}
		cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int64), nil)
		if err != nil {
			t.Fatalf("cond.Parameter(iter): %+v", err)
		}
		if _, err := cond.Parameter("acc", shapes.Make(dtypes.Float32), nil); err != nil {
			t.Fatalf("cond.Parameter(acc): %+v", err)
		}
		batchSize, err := cond.DynamicDimensionSize(x, 0)
		if err != nil {
			t.Fatalf("cond.DynamicDimensionSize: %+v", err)
		}
		cRes, err := cond.LessThan(cIter, batchSize)
		if err != nil {
			t.Fatalf("cond.LessThan: %+v", err)
		}
		if err := cond.Return([]compute.Value{cRes}, nil); err != nil {
			t.Fatalf("cond.Return: %+v", err)
		}

		// body: state params are purely static scalars; uses Iota(dynShape, 0) + captured x.
		body, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(body): %+v", err)
		}
		bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int64), nil)
		if err != nil {
			t.Fatalf("body.Parameter(iter): %+v", err)
		}
		bAcc, err := body.Parameter("acc", shapes.Make(dtypes.Float32), nil)
		if err != nil {
			t.Fatalf("body.Parameter(acc): %+v", err)
		}
		bIota, err := body.Iota(dynShape, 0)
		if err != nil {
			t.Fatalf("body.Iota: %+v", err)
		}
		summed, err := body.Add(x, bIota)
		if err != nil {
			t.Fatalf("body.Add(x, iota): %+v", err)
		}
		total, err := body.ReduceSum(summed, 0, 1)
		if err != nil {
			t.Fatalf("body.ReduceSum: %+v", err)
		}
		newAcc, err := body.Add(bAcc, total)
		if err != nil {
			t.Fatalf("body.Add(acc, total): %+v", err)
		}
		one, err := body.Constant([]int64{1})
		if err != nil {
			t.Fatalf("body.Constant(1): %+v", err)
		}
		newIter, err := body.Add(bIter, one)
		if err != nil {
			t.Fatalf("body.Add(iter, 1): %+v", err)
		}
		if err := body.Return([]compute.Value{newIter, newAcc}, nil); err != nil {
			t.Fatalf("body.Return: %+v", err)
		}

		whileOuts, err := mainFn.While(cond, body, initIter, initAcc)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		if err := mainFn.Return(whileOuts, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		// For batch=2, x=[[1,2],[3,4]], iota=[[0,0],[1,1]] -> sum(x+iota)=12, 2 iterations -> acc=24.
		// For batch=3, x=[[1,1],[1,1],[1,1]], iota=[[0,0],[1,1],[2,2]] -> sum(x+iota)=12, 3 iterations -> acc=36.
		// For batch=0 -> 0 iterations -> acc=0.
		cases := []struct {
			batch    int
			xData    []float32
			wantIter int64
			wantAcc  float32
		}{
			{batch: 2, xData: []float32{1, 2, 3, 4}, wantIter: 2, wantAcc: 24},
			{batch: 3, xData: []float32{1, 1, 1, 1, 1, 1}, wantIter: 3, wantAcc: 36},
			{batch: 0, xData: []float32{}, wantIter: 0, wantAcc: 0},
		}
		for _, tc := range cases {
			xBuf := makeBuffer(t, shapes.Make(dtypes.Float32, tc.batch, 2), tc.xData)
			outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute(batch=%d): %+v", tc.batch, err)
			}
			gotIter := outs[0].(*gobackend.Buffer).Flat.([]int64)[0]
			gotAcc := outs[1].(*gobackend.Buffer).Flat.([]float32)[0]
			if gotIter != tc.wantIter || gotAcc != tc.wantAcc {
				t.Errorf("batch=%d: got (iter=%d, acc=%v), want (iter=%d, acc=%v)",
					tc.batch, gotIter, gotAcc, tc.wantIter, tc.wantAcc)
			}
			_ = outs[0].Finalize()
			_ = outs[1].Finalize()
			_ = xBuf.Finalize()
		}
	})

	t.Run("While_DynamicStateAndDifferentCapturedDynamicAxis", func(t *testing.T) {
		batchShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		kShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"k", ""})

		builder := backend.Builder("test_while_two_dynamic_axes")
		mainFn := builder.Main()

		initState, err := mainFn.Parameter("state", batchShape, nil)
		if err != nil {
			t.Fatalf("Parameter(state): %+v", err)
		}
		extra, err := mainFn.Parameter("extra", kShape, nil)
		if err != nil {
			t.Fatalf("Parameter(extra): %+v", err)
		}
		initIter, err := mainFn.Constant([]int32{0})
		if err != nil {
			t.Fatalf("Constant(0): %+v", err)
		}

		cond, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(cond): %+v", err)
		}
		cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("cond.Parameter(iter): %+v", err)
		}
		if _, err := cond.Parameter("state", batchShape, nil); err != nil {
			t.Fatalf("cond.Parameter(state): %+v", err)
		}
		two, err := cond.Constant([]int32{2})
		if err != nil {
			t.Fatalf("cond.Constant(2): %+v", err)
		}
		cRes, err := cond.LessThan(cIter, two)
		if err != nil {
			t.Fatalf("cond.LessThan: %+v", err)
		}
		if err := cond.Return([]compute.Value{cRes}, nil); err != nil {
			t.Fatalf("cond.Return: %+v", err)
		}

		body, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(body): %+v", err)
		}
		bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("body.Parameter(iter): %+v", err)
		}
		bState, err := body.Parameter("state", batchShape, nil)
		if err != nil {
			t.Fatalf("body.Parameter(state): %+v", err)
		}
		// Requires "k" bound from CapturedLocalNodes and "batch" bound from Parameters.
		iotaK, err := body.Iota(kShape, 0)
		if err != nil {
			t.Fatalf("body.Iota(kShape): %+v", err)
		}
		extraPlusIota, err := body.Add(extra, iotaK)
		if err != nil {
			t.Fatalf("body.Add(extra, iotaK): %+v", err)
		}
		extraTotal, err := body.ReduceSum(extraPlusIota, 0, 1)
		if err != nil {
			t.Fatalf("body.ReduceSum: %+v", err)
		}
		newState, err := body.Add(bState, extraTotal)
		if err != nil {
			t.Fatalf("body.Add(state, extraTotal): %+v", err)
		}
		one, err := body.Constant([]int32{1})
		if err != nil {
			t.Fatalf("body.Constant(1): %+v", err)
		}
		newIter, err := body.Add(bIter, one)
		if err != nil {
			t.Fatalf("body.Add(iter, 1): %+v", err)
		}
		if err := body.Return([]compute.Value{newIter, newState}, nil); err != nil {
			t.Fatalf("body.Return: %+v", err)
		}

		whileOuts, err := mainFn.While(cond, body, initIter, initState)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		if err := mainFn.Return([]compute.Value{whileOuts[1]}, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		// extra=[[1,1],[2,2]], iotaK=[[0,0],[1,1]] -> sum=8 -> 2 iterations adds 16 to every element of state.
		sBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 3, 2), []float32{0, 1, 2, 3, 4, 5})
		eBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2, 2), []float32{1, 1, 2, 2})
		outs, err := exec.Execute([]compute.Buffer{sBuf, eBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got := outs[0].(*gobackend.Buffer).Flat.([]float32)
		want := []float32{16, 17, 18, 19, 20, 21}
		if ok, diff := testutil.IsEqual(want, got); !ok {
			t.Errorf("mismatch:\n%s", diff)
		}
		_ = outs[0].Finalize()
		_ = sBuf.Finalize()
		_ = eBuf.Finalize()
	})

	t.Run("Sort_ComparatorCapturingDynamicTensor", func(t *testing.T) {
		nShape := shapes.MakeDynamic(dtypes.Int32, []int{shapes.DynamicDim}, []string{"n"})
		mShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim}, []string{"m"})

		builder := backend.Builder("test_sort_captured_dynamic")
		mainFn := builder.Main()

		keys, err := mainFn.Parameter("keys", nShape, nil)
		if err != nil {
			t.Fatalf("Parameter(keys): %+v", err)
		}
		scores, err := mainFn.Parameter("scores", mShape, nil)
		if err != nil {
			t.Fatalf("Parameter(scores): %+v", err)
		}

		// Comparator has scalar parameters only, and captures dynamic scores.
		comp, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(comp): %+v", err)
		}
		lhs, err := comp.Parameter("lhs", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("comp.Parameter(lhs): %+v", err)
		}
		rhs, err := comp.Parameter("rhs", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("comp.Parameter(rhs): %+v", err)
		}
		// Use Iota(mShape, 0) + scores to require CapturedLocalNodes binding of "m".
		mIota, err := comp.Iota(mShape, 0)
		if err != nil {
			t.Fatalf("comp.Iota: %+v", err)
		}
		adjScores, err := comp.Add(scores, mIota)
		if err != nil {
			t.Fatalf("comp.Add: %+v", err)
		}
		lhsIdx, err := comp.Reshape(lhs, 1)
		if err != nil {
			t.Fatalf("comp.Reshape(lhs): %+v", err)
		}
		rhsIdx, err := comp.Reshape(rhs, 1)
		if err != nil {
			t.Fatalf("comp.Reshape(rhs): %+v", err)
		}
		lhsVal, err := comp.Gather(adjScores, lhsIdx, 0, nil, []int{0}, []int{0}, []int{1}, false)
		if err != nil {
			t.Fatalf("comp.Gather(lhs): %+v", err)
		}
		rhsVal, err := comp.Gather(adjScores, rhsIdx, 0, nil, []int{0}, []int{0}, []int{1}, false)
		if err != nil {
			t.Fatalf("comp.Gather(rhs): %+v", err)
		}
		cmp, err := comp.LessThan(lhsVal, rhsVal)
		if err != nil {
			t.Fatalf("comp.LessThan: %+v", err)
		}
		if err := comp.Return([]compute.Value{cmp}, nil); err != nil {
			t.Fatalf("comp.Return: %+v", err)
		}

		sorted, err := mainFn.Sort(comp, 0, true, keys)
		if err != nil {
			t.Fatalf("Sort: %+v", err)
		}
		if err := mainFn.Return(sorted, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		// scores=[10, 5, 1, 2], mIota=[0, 1, 2, 3] -> adjScores=[10, 6, 3, 5] -> sorted keys: [2, 3, 1, 0].
		kBuf := makeBuffer(t, shapes.Make(dtypes.Int32, 4), []int32{0, 1, 2, 3})
		scBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 4), []float32{10, 5, 1, 2})
		outs, err := exec.Execute([]compute.Buffer{kBuf, scBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got := outs[0].(*gobackend.Buffer).Flat.([]int32)
		want := []int32{2, 3, 1, 0}
		if ok, diff := testutil.IsEqual(want, got); !ok {
			t.Errorf("Sort mismatch:\n%s", diff)
		}
		_ = outs[0].Finalize()
		_ = kBuf.Finalize()
		_ = scBuf.Finalize()
	})

	t.Run("NestedClosures_WhileInsideIfWithDynamicCapture", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		builder := backend.Builder("test_nested_dynamic_capture")
		mainFn := builder.Main()

		pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
		if err != nil {
			t.Fatalf("Parameter(pred): %+v", err)
		}
		x, err := mainFn.Parameter("x", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter(x): %+v", err)
		}

		// trueBranch runs a While loop whose body captures grandparent x and uses Iota(dynShape, 0).
		trueBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(true): %+v", err)
		}
		initIter, err := trueBranch.Constant([]int32{0})
		if err != nil {
			t.Fatalf("Constant(0): %+v", err)
		}
		initAcc, err := trueBranch.Constant([]float32{0})
		if err != nil {
			t.Fatalf("Constant(0.0): %+v", err)
		}
		cond, err := trueBranch.Closure()
		if err != nil {
			t.Fatalf("Closure(cond): %+v", err)
		}
		cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("cond.Parameter(iter): %+v", err)
		}
		if _, err := cond.Parameter("acc", shapes.Make(dtypes.Float32), nil); err != nil {
			t.Fatalf("cond.Parameter(acc): %+v", err)
		}
		two, err := cond.Constant([]int32{2})
		if err != nil {
			t.Fatalf("cond.Constant(2): %+v", err)
		}
		cRes, err := cond.LessThan(cIter, two)
		if err != nil {
			t.Fatalf("cond.LessThan: %+v", err)
		}
		if err := cond.Return([]compute.Value{cRes}, nil); err != nil {
			t.Fatalf("cond.Return: %+v", err)
		}

		body, err := trueBranch.Closure()
		if err != nil {
			t.Fatalf("Closure(body): %+v", err)
		}
		bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int32), nil)
		if err != nil {
			t.Fatalf("body.Parameter(iter): %+v", err)
		}
		bAcc, err := body.Parameter("acc", shapes.Make(dtypes.Float32), nil)
		if err != nil {
			t.Fatalf("body.Parameter(acc): %+v", err)
		}
		bIota, err := body.Iota(dynShape, 0)
		if err != nil {
			t.Fatalf("body.Iota: %+v", err)
		}
		summed, err := body.Add(x, bIota)
		if err != nil {
			t.Fatalf("body.Add: %+v", err)
		}
		s, err := body.ReduceSum(summed, 0, 1)
		if err != nil {
			t.Fatalf("body.ReduceSum: %+v", err)
		}
		newAcc, err := body.Add(bAcc, s)
		if err != nil {
			t.Fatalf("body.Add(acc): %+v", err)
		}
		one, err := body.Constant([]int32{1})
		if err != nil {
			t.Fatalf("body.Constant(1): %+v", err)
		}
		newIter, err := body.Add(bIter, one)
		if err != nil {
			t.Fatalf("body.Add(iter): %+v", err)
		}
		if err := body.Return([]compute.Value{newIter, newAcc}, nil); err != nil {
			t.Fatalf("body.Return: %+v", err)
		}

		wOuts, err := trueBranch.While(cond, body, initIter, initAcc)
		if err != nil {
			t.Fatalf("trueBranch.While: %+v", err)
		}
		if err := trueBranch.Return([]compute.Value{wOuts[1]}, nil); err != nil {
			t.Fatalf("trueBranch.Return: %+v", err)
		}

		falseBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(false): %+v", err)
		}
		fSum, err := falseBranch.ReduceSum(x, 0, 1)
		if err != nil {
			t.Fatalf("falseBranch.ReduceSum: %+v", err)
		}
		if err := falseBranch.Return([]compute.Value{fSum}, nil); err != nil {
			t.Fatalf("falseBranch.Return: %+v", err)
		}

		ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
		if err != nil {
			t.Fatalf("If: %+v", err)
		}
		if err := mainFn.Return(ifOuts, nil); err != nil {
			t.Fatalf("mainFn.Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		for _, tc := range []struct {
			pred bool
			want float32
		}{
			{pred: true, want: 24},
			{pred: false, want: 10},
		} {
			pBuf := makeBuffer(t, shapes.Make(dtypes.Bool), []bool{tc.pred})
			xBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2, 2), []float32{1, 2, 3, 4})
			outs, err := exec.Execute([]compute.Buffer{pBuf, xBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute(pred=%v): %+v", tc.pred, err)
			}
			got := outs[0].(*gobackend.Buffer).Flat.([]float32)[0]
			if got != tc.want {
				t.Errorf("pred=%v: got %v, want %v", tc.pred, got, tc.want)
			}
			_ = outs[0].Finalize()
			_ = pBuf.Finalize()
			_ = xBuf.Finalize()
		}
	})

	t.Run("ConflictingParamAndCapturedBindingError", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		builder := backend.Builder("test_conflicting_captured_binding")
		mainFn := builder.Main()

		capturedParent, err := mainFn.Parameter("captured", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter(captured): %+v", err)
		}
		closure, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure: %+v", err)
		}
		param, err := closure.Parameter("p", dynShape, nil)
		if err != nil {
			t.Fatalf("closure.Parameter: %+v", err)
		}
		sum, err := closure.Add(param, capturedParent)
		if err != nil {
			t.Fatalf("closure.Add: %+v", err)
		}
		if err := closure.Return([]compute.Value{sum}, nil); err != nil {
			t.Fatalf("closure.Return: %+v", err)
		}

		goBackend := backend.(*gobackend.Backend)
		compiled := closure.(*gobackend.Function).Compiled
		pBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 2, 2), []float32{1, 2, 3, 4})
		cBuf := makeBuffer(t, shapes.Make(dtypes.Float32, 3, 2), []float32{1, 2, 3, 4, 5, 6})
		_, err = compiled.Execute(goBackend, []*gobackend.Buffer{pBuf}, []bool{true}, []*gobackend.Buffer{cBuf}, []bool{true}, nil)
		if err == nil {
			t.Fatalf("expected axis binding conflict error, got nil")
		}
		if !strings.Contains(err.Error(), "captured value 0") || !strings.Contains(err.Error(), "conflicting values") {
			t.Errorf("unexpected error message: %v", err)
		}
	})
}
