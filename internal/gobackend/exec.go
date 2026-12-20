// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"slices"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/xsync"
	"github.com/pkg/errors"
)

var _ compute.Executable = (*Executable)(nil)

// Executable holds a frozen Builder. It assumes the graph in Builder is valid and has been properly
// checked that all the shapes and data types are valid.
//
// If any inconsistencies are found, please fix in the Builder, so Executable can be written without the need
// of any duplicate checks.
type Executable struct {
	backend *Backend

	// builder must have Builder.compiled set to true, so it is no longer active.
	builder *Builder

	// mainFn is the compiled main function.
	mainFn *FunctionExecutable

	// lifecycle synchronizes in-flight executions against Executable.Finalize.
	lifecycle xsync.Lifecycle
}

// Compile time check.
var _ compute.Executable = (*Executable)(nil)

// Finalize immediately frees resources associated with the executable,
// waiting for any in-flight executions of this executable to finish first.
func (e *Executable) Finalize() {
	if e == nil {
		return
	}
	e.lifecycle.Finalize(func() {
		if e.mainFn != nil {
			e.mainFn.Finalize()
			e.mainFn = nil
		}
		if e.builder != nil {
			e.builder.Finalize()
			e.builder = nil
		}
	})
}

// MainFuncExec returns the compiled main FunctionExecutable (for internal inspection and tests).
func (e *Executable) MainFuncExec() *FunctionExecutable {
	return e.mainFn
}

// Inputs returns the list of parameters names and shapes, in order created by the Builder.Parameter calls.
func (e *Executable) Inputs() (names []string, inputShapes []shapes.Shape) {
	if e == nil || !e.lifecycle.Enter() {
		return
	}
	defer e.lifecycle.Leave()
	if e.builder == nil || e.builder.MainFn == nil {
		return
	}
	params := e.builder.MainFn.Parameters
	numInputs := len(params)
	if numInputs == 0 {
		return
	}
	names = make([]string, numInputs)
	inputShapes = make([]shapes.Shape, numInputs)
	for ii, node := range params {
		names[ii] = node.Data.(*NodeParameter).Name
		inputShapes[ii] = node.Shape
	}
	return
}

// Outputs returns the output shapes of the computation, in order given to the Builder.Compile call.
func (e *Executable) Outputs() (outputShapes []shapes.Shape) {
	if e == nil || !e.lifecycle.Enter() {
		return
	}
	defer e.lifecycle.Leave()
	if e.builder == nil || e.builder.MainFn == nil {
		return
	}
	outputs := e.builder.MainFn.Outputs
	numOutputs := len(outputs)
	if numOutputs == 0 {
		return
	}
	outputShapes = make([]shapes.Shape, numOutputs)
	for ii, node := range outputs {
		outputShapes[ii] = node.Shape
	}
	return outputShapes
}

// EstimatedTemporaryMemory estimates the memory used for the executable if executed sequentially.
// Returns int64(shapes.DynamicDim) (-1) if the computation has dynamic shapes.
func (e *Executable) EstimatedTemporaryMemory() int64 {
	if e == nil || e.mainFn == nil {
		return 0
	}
	return e.mainFn.EstimatedTemporaryMemory()
}

// newExecutable creates an Executable ready to run the graph built with builder.
// The main function must have been compiled (via Return() and then any
// duplicate output handling in Builder.Compile()).
func newExecutable(builder *Builder, mainFn *FunctionExecutable) *Executable {
	if builder != nil && builder.Backend != nil {
		builder.Backend.compiledExecCount.Add(1)
		if builder.hasAnyAnnotations() {
			builder.Backend.annotatedExecCount.Add(1)
		}
	}
	return &Executable{
		backend: builder.Backend,
		builder: builder,
		mainFn:  mainFn,
	}
}

// NodeExecutor defines the signature of a node execution function.
//
// node is the node being executed.
// inputs are the input buffers to the node. If the node owns the input buffer (inputsOwned[i] is true),
// the executor may donate/reuse the buffer for the output, and MUST set inputs[i] to nil to signal ownership
// transfer.
//
// If the executor does not implement the operation for the given input combination (e.g. unsupported DType or
// broadcast pattern), it should return ErrNotImplemented without modifying inputs or inputsOwned, allowing
// the backend to fall back to the next registered executor.
type NodeExecutor func(backend *Backend, node *Node, inputs []*Buffer, inputsOwned []bool) (*Buffer, error)

// nodeMultiOutputExecutor is an executor for operations that produce multiple outputs (e.g. RNGBitGenerator).
type nodeMultiOutputExecutor func(backend *Backend, node *Node, inputs []*Buffer, inputsOwned []bool) ([]*Buffer, error)

// ClosureInputs holds the captured inputs and their ownership for a single closure.
// This is used to pass captured values to closure-calling operations (If, While, Sort).
type ClosureInputs struct {
	// Buffers are the captured input buffers for the closure.
	Buffers []*Buffer
	// Owned indicates which captured inputs can be donated to the closure.
	// If Owned[i] is true, the closure takes ownership of Buffers[i].
	Owned []bool
	// ParentBindings holds resolved axis bindings from the enclosing function's
	// specialization (if any), allowing closures that reference parent dynamic
	// axes without directly capturing a tensor carrying them to specialize.
	ParentBindings shapes.AxisBindings
}

// nodeClosureExecutor is an executor for operations that call closures (If, While, Sort).
// It receives captured inputs separately from regular inputs with explicit ownership tracking.
// This allows proper buffer donation for captured values.
// closureInputs is a slice with one entry per closure the operation uses.
type nodeClosureExecutor func(backend *Backend, node *Node, inputs []*Buffer, inputsOwned []bool, closureInputs []ClosureInputs) ([]*Buffer, error)

type executorEntry struct {
	priority RegisterPriority
	executor NodeExecutor
}

// ErrFallback is returned by a NodeExecutor when it does not support (or is too slow for) the given input combination
// (e.g. data type or broadcast pattern), signaling the execution engine to fall back to the next registered executor.
var ErrFallback = errors.New("node executor not implemented for input combination")

const (
	// ThresholdNone indicates that SIMD is always as fast or faster (or ties), so no fallback threshold is needed.
	ThresholdNone = 0

	// ThresholdAlwaysFallBack indicates that scalar is always faster (or SIMD unsupported), so always fall back to scalar.
	ThresholdAlwaysFallBack = -1
)

var (
	// nodeExecutors maps OpType to registered executors sorted in descending order of priority.
	nodeExecutors [compute.OpTypeLast][]executorEntry

	// MultiOutputsNodeExecutors should be populated during initialization for the multi-output ops
	// implemented. E.g.: RNGBitGenerator.
	MultiOutputsNodeExecutors [compute.OpTypeLast]nodeMultiOutputExecutor

	// NodeClosureExecutors should be populated during initialization for ops that call closures.
	// E.g.: If, While, Sort.
	// These executors receive captured inputs separately with explicit ownership tracking.
	NodeClosureExecutors [compute.OpTypeLast]nodeClosureExecutor
)

// RegisterPriority defines the priority of a node executor. Highest priority takes precedence.
// Anything with priority < 0 is ignored.
type RegisterPriority int

const (
	PriorityGeneric RegisterPriority = 0
	PriorityTyped   RegisterPriority = 1                // Specialized typed implementation.
	PrioritySIMD    RegisterPriority = 6                // Portable Go simd/archsimd package implementation.
	PriorityArch    RegisterPriority = 10               // Specialized baseline architecture implementation.
	PriorityNEON    RegisterPriority = PriorityArch     // ARM64 AdvSIMD / NEON (128-bit, 32 registers).
	PriorityAVX2    RegisterPriority = PriorityArch     // AMD64 AVX2 (256-bit, 16 registers).
	PriorityAVX512  RegisterPriority = PriorityArch + 1 // AMD64 AVX-512 (512-bit, 32 registers).
	PrioritySVE     RegisterPriority = PriorityArch + 1 // ARM64 SVE / SVE2.
	PrioritySME     RegisterPriority = PriorityArch + 2 // ARM64 SME / SME2.
	PriorityUser    RegisterPriority = 100              // Custom user overrides.
)

// SetNodeExecutor sets the node executor for the given operation type with the specified priority.
// Executors are stored in descending order of priority so higher-priority implementations are tried first.
func SetNodeExecutor(opType compute.OpType, priority RegisterPriority, executor NodeExecutor) {
	if priority < 0 || executor == nil {
		return
	}
	entries := nodeExecutors[opType]
	newEntry := executorEntry{priority: priority, executor: executor}
	idx := 0
	for idx < len(entries) && entries[idx].priority >= priority {
		idx++
	}
	nodeExecutors[opType] = slices.Insert(entries, idx, newEntry)
}

type OpsExecutionType int

const (
	OpsExecutionDynamic OpsExecutionType = iota
	OpsExecutionParallel
	OpsExecutionSequential
)

// finalizeDonatedInputs finalizes all non-nil input buffers marked as donated.
// It is used on early error returns so donated buffers never leak even when validation fails.
func finalizeDonatedInputs(inputs []compute.Buffer, donate []bool) {
	n := min(len(inputs), len(donate))
	for i := range n {
		if donate[i] && inputs[i] != nil {
			_ = inputs[i].Finalize()
		}
	}
}

// Execute the executable on the default device (0).
// The number and shapes of the inputs must match those returned by Inputs.
//
// The inputs marked in `donate` will become invalid after use (even if Execute returns an error).
// This is useful if the input buffer is no longer needed or if updating a variable
// so its Buffer space can be reused as an output Buffer.
//
// Donated buffers are no longer valid after the call.
// If donate is nil, it is assumed to be false for all buffers, and no buffer is donated.
func (e *Executable) Execute(inputs []compute.Buffer, donate []bool, _ compute.DeviceNum) ([]compute.Buffer, error) {
	donatedHandled := false
	defer func() {
		if !donatedHandled {
			finalizeDonatedInputs(inputs, donate)
		}
	}()

	if e == nil || e.backend == nil {
		return nil, errors.New("Execute: executable is nil")
	}
	if !e.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Execute", BackendName)
	}
	defer e.backend.lifecycle.Leave()
	if !e.lifecycle.Enter() {
		return nil, errors.Errorf("backend %q: Execute called on finalized executable", BackendName)
	}
	defer e.lifecycle.Leave()

	// Keep the live executions count.
	e.backend.NumLiveExecutions.Add(1)
	defer func() {
		remaining := e.backend.NumLiveExecutions.Add(-1)
		if e.backend.constantArena != nil {
			e.backend.constantArena.onExecutionFinished(remaining)
		}
		if e.backend.activationArena != nil {
			e.backend.activationArena.onExecutionFinished(remaining)
		}
	}()
	if e.backend.Scheduler != nil {
		exitExec := e.backend.Scheduler.EnterExecution()
		defer exitExec()
	}

	// Check inputs length
	params := e.builder.MainFn.Parameters
	if len(inputs) != len(params) {
		return nil, errors.Errorf("Execute: expected %d inputs, got %d", len(params), len(inputs))
	}

	// donate defaults to false for all buffers.
	if len(donate) == 0 {
		donate = make([]bool, len(inputs))
	} else if len(donate) != len(inputs) {
		return nil, errors.Errorf("Execute: donate length (%d) does not match inputs length (%d)", len(donate), len(inputs))
	}

	// Check input shapes and convert to *Buffer
	bufInputs := make([]*Buffer, len(inputs))
	for ii, input := range inputs {
		if input == nil {
			return nil, errors.Errorf("Execute: input buffer #%d is nil!?", ii)
		}
		inputBuffer, ok := input.(*Buffer)
		if !ok {
			return nil, errors.Errorf("Execute: input buffer #%d is not from Go backend", ii)
		}
		if !inputBuffer.InUse {
			return nil, errors.Errorf(
				"Execute: input buffer (%p) #%d is not valid, likely it is being used after being released",
				inputBuffer, ii)
		}
		if inputBuffer.Flat == nil {
			return nil, errors.Errorf("Execute: input buffer #%d flat data is set to nil (!?)", ii)
		}
		nodeInput := params[ii]
		if !nodeInput.Shape.IsDynamic() {
			if !inputBuffer.RawShape.EqualDimensions(nodeInput.Shape) {
				return nil, errors.Errorf("Execute: parameter %q (input #%d) for %q: expected shape %s, got %s",
					nodeInput.Data.(*NodeParameter).Name, ii, e.builder.name, nodeInput.Shape, inputBuffer.RawShape)
			}
			if inputBuffer.RawShape.DType != nodeInput.Shape.DType {
				return nil, errors.Errorf("Execute: parameter %q (input #%d) for %q: expected DType %s, got %s",
					nodeInput.Data.(*NodeParameter).Name, ii, e.builder.name, nodeInput.Shape.DType, inputBuffer.RawShape.DType)
			}
		} else {
			// In the case of dynamic shapes, we only check the DType and Rank.
			// The dimensions are used to extract bindings below.
			if inputBuffer.RawShape.DType != nodeInput.Shape.DType {
				return nil, errors.Errorf("Execute: parameter %q (input #%d) for %q: expected DType %s, got %s",
					nodeInput.Data.(*NodeParameter).Name, ii, e.builder.name, nodeInput.Shape.DType, inputBuffer.RawShape.DType)
			}
			if inputBuffer.RawShape.Rank() != nodeInput.Shape.Rank() {
				return nil, errors.Errorf("Execute: parameter %q (input #%d) for %q: expected rank %d, got %d",
					nodeInput.Data.(*NodeParameter).Name, ii, e.builder.name, nodeInput.Shape.Rank(), inputBuffer.RawShape.Rank())
			}
		}
		bufInputs[ii] = inputBuffer
	}

	// Handle dynamic shapes: extract bindings and get specialization.
	var spec *ShapeSpecialization
	if hasDynamicParameters(params) {
		bindings, err := extractBindingsFromInputs(params, bufInputs, nil, nil)
		if err != nil {
			return nil, errors.WithMessage(err, "Execute")
		}
		if len(bindings) > 0 {
			spec, err = e.mainFn.getOrCreateSpecialization(e.backend, bindings)
			if err != nil {
				return nil, errors.WithMessage(err, "Execute")
			}
		}
	}

	// Detach donated inputs from the caller's handles immediately before execution:
	// shallow-clone each donated buffer for internal ownership and invalidate the caller's
	// handle via markDonated() so subsequent Finalize() calls are safe no-ops and the caller
	// cannot alias or corrupt any output reusing the backing storage.
	hasDonated := false
	for ii, isDonated := range donate {
		if !isDonated {
			continue
		}
		hasDonated = true
		orig := bufInputs[ii]
		if !orig.InUse {
			for jj := range ii {
				if donate[jj] {
					_ = bufInputs[jj].Finalize()
				}
			}
			return nil, errors.Errorf("Execute: input buffer (%p) #%d was donated more than once", orig, ii)
		}
		cloned := orig.shallowClone()
		orig.markDonated()
		bufInputs[ii] = cloned
	}
	if hasDonated {
		for ii, isDonated := range donate {
			if !isDonated && !bufInputs[ii].InUse {
				for jj, d := range donate {
					if d {
						_ = bufInputs[jj].Finalize()
					}
				}
				return nil, errors.Errorf("Execute: input buffer (%p) #%d cannot be both donated and non-donated",
					bufInputs[ii], ii)
			}
		}
	}
	donatedHandled = true

	// Delegate to FunctionExecutable.
	// Single atomic load checks whether profiling is attached (0 allocs when inactive).
	var (
		profSess      = e.backend.ActiveProfileSession()
		profTok       profile.ExecToken
		profRecording bool
		execStartWall time.Time
		execStartCPU  time.Duration
	)
	if profSess != nil {
		// Pre-register executable metadata before BeginExecution starts the execution timer
		// (and during warm-up while paused) so one-time metadata cloning/registration does not
		// appear as an uninstrumented gap at the start of the profiled execution span.
		_ = e.mainFn.getOrRegisterProfileHandle(profSess)
		profTok, profRecording = profSess.BeginExecution(e.builder.name)
		if profRecording {
			e.backend.activeProfileExecs.Add(1)
			execStartWall = time.Now()
			if profSess.Config().WithOSCPUTime {
				execStartCPU = support.CPUTime()
			}
		}
	}

	// Main function doesn't have captured values, so pass nil for both
	var outputs []*Buffer
	var err error
	if profRecording {
		outputs, err = e.mainFn.executeWithProfile(e.backend, bufInputs, donate, nil, nil, spec, nil, profSess, false)
		execDurNs := time.Since(execStartWall).Nanoseconds()
		var execCPUNs int64
		if profSess.Config().WithOSCPUTime {
			execCPUNs = (support.CPUTime() - execStartCPU).Nanoseconds()
		}
		e.backend.activeProfileExecs.Add(-1)
		profSess.EndExecution(profTok, execDurNs, execCPUNs)
	} else {
		outputs, err = e.mainFn.Execute(e.backend, bufInputs, donate, nil, nil, spec)
	}
	if err != nil {
		return nil, err
	}

	// Convert outputs to compute.Buffer
	result := make([]compute.Buffer, len(outputs))
	for i, out := range outputs {
		result[i] = out
	}
	return result, nil
}
