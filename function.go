// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package compute

import "github.com/gomlx/compute/shapes"

// Function represents a computation function within a Builder.
//
// A Function contains operations (via StandardOps and CollectiveOps), constants,
// and parameters. Multiple functions can be composed within a Builder, with
// Main() being the entry point that gets compiled.
//
// Other top-level functions created via Builder.NewFunction() can be used for modular
// computation, while-loop bodies, conditional branches, reduce operations, etc.
//
// The typical lifecycle is:
//  1. Create parameters via Parameter()
//  2. Build computation using StandardOps/CollectiveOps methods
//  3. Mark outputs via Return()
//
// After all functions of a Builder are finished (and Return() has been called),
// one compiles the Builder with Builder.Compile().
type Function interface {
	// Name of the function. It will return "" for closures.
	Name() string

	// Builder returns the builder of which this function is part of.
	Builder() Builder

	// Parent returns the parent function of the current function.
	// This is only set for "closures" within another functions.
	// For top-level functions, like "main", or for backends that don't support fun this returns nil.
	Parent() Function

	// Closure returns a new local function, that can be used by certain operations like While, If, Sort.
	// Closure functions can access values from its parent function.
	Closure() (Function, error)

	// StandardOps includes all standard math/ML operations.
	StandardOps

	// DynamicOps includes operations that expect or operate on dynamic shapes.
	DynamicOps

	// FusedOps includes optional fused operations for better performance.
	FusedOps

	// CollectiveOps includes all collective (distributed cross-device) operations.
	CollectiveOps

	// Parameter creates an input parameter for this function.
	//
	// For the Main function, these become the computation's input parameters
	// that must be provided when executing the compiled computation.
	//
	// For sub-functions, these define the function's input signature.
	//
	// The sharding defines how the parameter will be sharded for distributed
	// operations. Set it to nil if not using distribution.
	Parameter(name string, shape shapes.Shape, sharding *ShardingSpec) (Value, error)

	// Constant creates a constant in the function with the given flat values
	// and the shape defined by the dimensions.
	//
	// The flat value must be a slice of a basic type supported (that can be
	// converted to a DType).
	//
	// The value is copied into the graph.
	//
	// Very large constants (like the weights of a model, or large constants) they are usually passed as
	// parameters instead -- except if the backend sets Capabilities.PreferConstantsForVariables.
	Constant(flat any, dims ...int) (Value, error)

	// ConstantFromBuffer creates a constant in the function backed by the given backend buffer,
	// avoiding the host slice copy of Constant when supported by the backend.
	//
	// The buffer must belong to the same backend as the function.
	//
	// If donate is true, ownership of buf is transferred to the function (the caller must not use buf
	// afterwards, and the backend may reuse or free the buffer).
	// If donate is false, the caller retains ownership of buf and must ensure it remains valid and unmodified
	// for the lifetime of any executable built from this function (or copy/pin it as needed by the backend).
	//
	// Backends that do not support adopting a Buffer as a constant return ErrNotImplemented.
	ConstantFromBuffer(buf Buffer, donate bool) (Value, error)

	// Shape returns the shape of the given Value.
	//
	// Notice, this doesn't create an op on the graph, it's purely for reporting/introspection.
	// See DynamicShape and DynamicDimensionSize for the dynamic value of a shape when using dynamic shapes.
	Shape(v Value) (shapes.Shape, error)

	// Return marks the outputs of this function.
	// Once called, the function can no longer be futher modified.
	//
	// For the Main function, this defines what values will be returned when
	// the compiled computation is executed.
	//
	// For sub-functions, this defines what values are returned when the
	// function is called.
	//
	// The shardings parameter optionally specifies output sharding for
	// distributed computation with AutoSharding. Set to nil otherwise.
	//
	// Return must be called exactly once before Builder.Compile().
	Return(outputs []Value, shardings []*ShardingSpec) error

	// Call a function with the given inputs.
	//
	// The function f must be from the same builder.
	Call(f Function, inputs ...Value) ([]Value, error)

	// Sort sorts one or more tensors along the specified axis using a comparator closure.
	//
	// The comparator is a closure that takes 2*N scalar inputs (where N is the number of tensors)
	// and returns a single boolean. For each pair of positions being compared, it receives
	// (lhs_0, lhs_1, ..., lhs_N-1, rhs_0, rhs_1, ..., rhs_N-1) where lhs_i and rhs_i are scalars
	// from tensor i at the two positions being compared.
	//
	// The comparator should return true if lhs should come before rhs in the sorted order.
	// For a standard ascending sort on a single tensor, the comparator returns lhs < rhs.
	//
	// All input tensors must have the same shape. The axis must be valid for the input shape.
	// If isStable is true, the sort maintains the relative order of equal elements.
	//
	// Returns the sorted tensors in the same order as inputs.
	Sort(comparator Function, axis int, isStable bool, inputs ...Value) ([]Value, error)

	// While executes a loop while a condition is true.
	//
	// The condition closure (cond) takes N values (the current state) and returns a single
	// boolean scalar indicating whether to continue looping.
	//
	// The body closure takes N values (the current state) and returns N values (the new state).
	//
	// At graph-building time:
	//   - On static-shape backends, initialState[i], cond.Parameter[i], body.Parameter[i], and
	//     body.Output[i] must all have the exact same compile-time shape (shapes.Shape.Equal).
	//   - On backends with DynamicShapesNative, cond.Parameter[i] and body.Parameter[i] must
	//     still have the exact same compile-time symbolic shape (same dtype, rank, static dims,
	//     and dynamic axis names), and any dynamic axis declared on those parameters may change
	//     its concrete runtime dimension from one iteration to the next (e.g. growing
	//     autoregressive KV caches or scan accumulators). Accordingly, initialState[i] and
	//     body.Output[i] only need to match the parameter's dtype, rank, and static axes: on
	//     any axis where the parameter is dynamic, initialState[i] and body.Output[i] may have
	//     either a concrete static dimension (>= 0) or a dynamic axis with a different name.
	//     Dynamic axes that remain unchanged across initialState[i], body.Parameter[i], and
	//     body.Output[i] keep their axis name on While's output shape; varying dynamic axes
	//     receive fresh unique dynamic axis names on the output.
	//
	// The initialState values are passed to both cond and body on the first iteration.
	// On subsequent iterations, the outputs of body become the new state.
	//
	// Returns the final state values when cond returns false.
	While(cond, body Function, initialState ...Value) ([]Value, error)

	// If executes one of two branches based on a boolean predicate.
	//
	// The pred must be a scalar boolean value.
	//
	// The trueBranch and falseBranch are closures that take no parameters (they can capture
	// values from the parent scope) and return N values each. Both branches must return
	// the same number of outputs with matching shapes.
	//
	// Returns the outputs of the executed branch.
	If(pred Value, trueBranch, falseBranch Function) ([]Value, error)
}
