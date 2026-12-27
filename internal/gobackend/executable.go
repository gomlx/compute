// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"context"
	"runtime/pprof"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend/scheduler"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	"github.com/gomlx/compute/support/humanize"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// FunctionExecutable contains pre-compiled execution information for any function.
// This is used for both the main function and closures, unifying their execution model.
type FunctionExecutable struct {
	Backend *Backend
	Builder *Builder

	// Function is the source Function this was compiled from.
	Function *Function

	// NumNodesToProcess is the max(outputs.idx)+1.
	// Arrays are sized to this to allow direct idx indexing.
	NumNodesToProcess int

	// Schedule represents the order in which nodes should be executed.
	// This should be optimized to minimize the latency/temporary memory.
	Schedule []int

	// NumUses tracks how many times each node's result is used (indexed by idx).
	NumUses []int

	// Dependents maps each node (by idx) to the list of dependent node idxs.
	Dependents [][]int

	// OutputNodes are the nodes that produce the function's outputs.
	OutputNodes []*Node

	// MaxInputs is the maximum number of inputs any node has.
	MaxInputs int

	// skipIfCachedConstant optionally maps intermediate constant-subgraph node indices to a
	// *ConstantData. Once its CachedForm() is populated, executing the intermediate node can be skipped.
	skipIfCachedConstant []*ConstantData

	// General constant-subgraph folding cache (for top-level FunctionExecutables):
	// isFoldedFrontier marks frontier constant nodes whose computed result is cached in foldedConstants
	// on first execution and reused across subsequent executions until Finalize().
	// skipIfFoldedFrontier maps interior constant-subgraph node indices to their sole frontier index
	// (>= 0), foldedSkipAllReady (-2) when all dependents flow to multiple frontiers, or -1 if unskippable.
	isFoldedFrontier      []bool
	skipIfFoldedFrontier  []int32
	foldedConstants       []atomic.Pointer[Buffer]
	foldedFrontiersTotal  int32
	foldedFrontiersFilled atomic.Int32

	// Precomputed parallel execution plan (populated by initParallelPlan after InitSchedule).
	// Constants, parameters, and captured values are pre-resolved before parallel dispatch so
	// they never traverse readyQueue, touch remainingDeps atomics, or wake branch executors.
	parallelConstantNodes   []int
	parallelActiveNodes     []int
	parallelActiveDepCounts []int32
	parallelInitialReady    []int
	parallelExpected        int32
	worthParallelExecution  bool

	// ExecutionBuffersPool allows reuse of execution buffers.
	ExecutionBuffersPool sync.Pool

	// profileRuns counts top-level executions of this FunctionExecutable when GOMLX_OP_PROFILE is enabled.
	profileRuns atomic.Int64

	// profCache caches the profile.ExecHandle for the active profile.Session.
	profCache   atomic.Pointer[feProfileCache]
	profCacheMu sync.Mutex

	// hasLargeStreamingOp is true if any live node in this function streams >= DefaultDRAMProbeMinOpBytes
	// of weights (FusedQuantizedDense / FusedDense), so top-level Execute warms the cached DRAM probe
	// once in a quiet state before launching parallel graph/worker execution.
	hasLargeStreamingOp bool

	// specializations caches resolved-shape versions of this function for dynamic shapes.
	// map[string]*ShapeSpecialization where key is bindings.Key()
	specializations sync.Map

	// hasDynamicInputs is true if any parameter or captured input node has dynamic dimensions.
	hasDynamicInputs bool

	// unboundDynamicAxes lists dynamic axis variable names referenced by live nodes in this
	// function that are not directly defined by its parameters or captured nodes.
	unboundDynamicAxes []string
}

// newFunctionExecutable creates a FunctionExecutable for the given function.
// The function must have Return() called (f.returned == true).
func newFunctionExecutable(f *Function) (*FunctionExecutable, error) {
	if !f.IsReturned {
		return nil, errors.Errorf("function must have Return() called before compilation")
	}

	// Calculate numNodesToProcess from outputs.
	// This has the benefit of immediately discarding nodes with idx > max(outputs.idx),
	// meaning nodes that outputs don't depend on.
	var numNodesToProcess int
	for _, output := range f.Outputs {
		numNodesToProcess = max(numNodesToProcess, output.Index+1)
	}

	fe := &FunctionExecutable{
		Backend:           f.RawBuilder.Backend,
		Builder:           f.RawBuilder,
		Function:          f,
		OutputNodes:       f.Outputs,
		NumNodesToProcess: numNodesToProcess,
		NumUses:           make([]int, numNodesToProcess),
		Dependents:        make([][]int, numNodesToProcess),
	}

	// Fold static zero-size ops into OpTypeConstant and rewire dynamic zero-size ops
	// directly to their dynamic-axis defining nodes before counting uses/dependents (DCE).
	foldZeroSizeNodes(f, numNodesToProcess)

	// Find max inputs (the maximum number of inputs any single node has),
	// including for captured inputs, and count uses/dependents
	for nodeIdx := range numNodesToProcess {
		node := f.Nodes[nodeIdx]
		// Total inputs = regular inputs + all captured inputs across closures
		totalCaptured := 0
		for _, closureCaptures := range node.CapturedInputs {
			totalCaptured += len(closureCaptures)
		}
		totalInputs := len(node.Inputs) + totalCaptured
		fe.MaxInputs = max(fe.MaxInputs, totalInputs)
	}

	// Recursively count uses for each node starting from outputs.
	for _, output := range f.Outputs {
		fe.countNodeUsesAndDependents(output)
	}

	for nodeIdx := range numNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		node := f.Nodes[nodeIdx]
		if (node.OpType == compute.OpTypeFusedQuantizedDense || node.OpType == compute.OpTypeFusedDense) &&
			len(node.Inputs) >= 2 && !node.Inputs[1].Shape.IsDynamic() &&
			node.Inputs[1].Shape.ByteSize() >= DefaultDRAMProbeMinOpBytes {
			fe.hasLargeStreamingOp = true
			break
		}
	}

	// Fuse single-consumer FusedDense(ActivationNone) + FusedActivation(cfg) pairs
	// and decomposed SiLU patterns Mul(x, Logistic(x)) into a single FusedDense(cfg).
	if fe.fuseSingleConsumerDenseActivations() {
		clear(fe.NumUses)
		for i := range fe.Dependents {
			fe.Dependents[i] = fe.Dependents[i][:0]
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Fuse single-consumer Add(x, residual) + FusedLayerNorm pairs into FusedLayerNorm
	// with an extra residual input, eliminating the intermediate Add node and buffer.
	if fe.fuseSingleConsumerResidualAddIntoLayerNorm() {
		clear(fe.NumUses)
		for i := range fe.Dependents {
			fe.Dependents[i] = fe.Dependents[i][:0]
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Fuse single-consumer NCHW/NCW Float32/Float16/BFloat16 ConvGeneral ->
	// [constant channel-affine / BatchNorm chain] -> [Add(bias)] -> [Add(residual)] ->
	// [FusedActivation | Clamp(scalarMin, ·, scalarMax)] chains into the ConvGeneral node so
	// BatchNorm folds into constant weights/bias at compile time and bias, residual, and
	// activation execute inline while tiles are hot in L1/L2 cache.
	if fe.fuseConvPostOps() {
		if len(f.Nodes) > fe.NumNodesToProcess {
			if err := f.DAGSort(); err != nil {
				return nil, errors.WithMessage(err, "DAG sorting after Conv post-op fusion failed")
			}
			numNodesToProcess = 0
			for _, output := range f.Outputs {
				numNodesToProcess = max(numNodesToProcess, output.Index+1)
			}
			fe.NumNodesToProcess = numNodesToProcess
			fe.NumUses = make([]int, numNodesToProcess)
			fe.Dependents = make([][]int, numNodesToProcess)
			fe.MaxInputs = 0
			for nodeIdx := range numNodesToProcess {
				node := f.Nodes[nodeIdx]
				totalCaptured := 0
				for _, closureCaptures := range node.CapturedInputs {
					totalCaptured += len(closureCaptures)
				}
				fe.MaxInputs = max(fe.MaxInputs, len(node.Inputs)+totalCaptured)
			}
		} else {
			clear(fe.NumUses)
			for i := range fe.Dependents {
				fe.Dependents[i] = fe.Dependents[i][:0]
			}
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Fuse single-consumer Concatenate(axis=C) -> 1x1 NCHW/NCW Float32 ConvGeneral pairs into
	// the ConvGeneral node (preserving any post-ops fused above) so the concatenated activation
	// tensor is never materialized in DRAM.
	if fe.fuseConvConcatInputs() {
		clear(fe.NumUses)
		for i := range fe.Dependents {
			fe.Dependents[i] = fe.Dependents[i][:0]
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Run optional internal layout optimization pass (e.g., NCHW16c blocked-channel layout
	// propagation for Float32 2D vision convolution subgraphs).
	if layoutOptimizationPass != nil && layoutOptimizationPass(fe) {
		if err := f.DAGSort(); err != nil {
			return nil, errors.WithMessage(err, "DAG sorting after layout optimization pass failed")
		}
		numNodesToProcess = 0
		for _, output := range f.Outputs {
			numNodesToProcess = max(numNodesToProcess, output.Index+1)
		}
		fe.NumNodesToProcess = numNodesToProcess
		fe.NumUses = make([]int, numNodesToProcess)
		fe.Dependents = make([][]int, numNodesToProcess)
		fe.MaxInputs = 0
		for nodeIdx := range numNodesToProcess {
			node := f.Nodes[nodeIdx]
			totalCaptured := 0
			for _, closureCaptures := range node.CapturedInputs {
				totalCaptured += len(closureCaptures)
			}
			fe.MaxInputs = max(fe.MaxInputs, len(node.Inputs)+totalCaptured)
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Fuse sibling FusedDense / FusedQuantizedDense projections sharing the same activation
	// input x (e.g., gate_proj + up_proj, or q_proj + k_proj + v_proj) into a single
	// multi-output node so LHS is read/packed/quantized once and M<=6 decode runs all
	// siblings in a single parallel wave with one barrier instead of N.
	fusedDense := fe.fuseSiblingFusedDenseNodes()
	fusedQDense := fe.fuseSiblingFusedQuantizedDenseNodes()
	if fusedDense || fusedQDense {
		if err := f.DAGSort(); err != nil {
			return nil, errors.WithMessage(err, "DAG sorting after sibling FusedDense fusion failed")
		}
		numNodesToProcess = 0
		for _, output := range f.Outputs {
			numNodesToProcess = max(numNodesToProcess, output.Index+1)
		}
		fe.NumNodesToProcess = numNodesToProcess
		fe.NumUses = make([]int, numNodesToProcess)
		fe.Dependents = make([][]int, numNodesToProcess)
		fe.MaxInputs = 0
		for nodeIdx := range numNodesToProcess {
			node := f.Nodes[nodeIdx]
			totalCaptured := 0
			for _, closureCaptures := range node.CapturedInputs {
				totalCaptured += len(closureCaptures)
			}
			fe.MaxInputs = max(fe.MaxInputs, len(node.Inputs)+totalCaptured)
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	// Fuse gated-FFN patterns Mul(sib0, sib1) (e.g. SwiGLU/GeGLU: Mul(act(gate_proj), up_proj))
	// where both operands are the sole-use outputs of a 2-sibling FusedMultiDense or
	// FusedMultiQuantizedDense node.
	if (fusedDense || fusedQDense) && fe.fuseGatedMultiDenseMul() {
		if err := f.DAGSort(); err != nil {
			return nil, errors.WithMessage(err, "DAG sorting after gated FusedMultiDense Mul fusion failed")
		}
		numNodesToProcess = 0
		for _, output := range f.Outputs {
			numNodesToProcess = max(numNodesToProcess, output.Index+1)
		}
		fe.NumNodesToProcess = numNodesToProcess
		fe.NumUses = make([]int, numNodesToProcess)
		fe.Dependents = make([][]int, numNodesToProcess)
		fe.MaxInputs = 0
		for nodeIdx := range numNodesToProcess {
			node := f.Nodes[nodeIdx]
			totalCaptured := 0
			for _, closureCaptures := range node.CapturedInputs {
				totalCaptured += len(closureCaptures)
			}
			fe.MaxInputs = max(fe.MaxInputs, len(node.Inputs)+totalCaptured)
		}
		for _, output := range f.Outputs {
			fe.countNodeUsesAndDependents(output)
		}
	}

	if err := fe.setupConstantSubgraphCaching(); err != nil {
		return nil, err
	}

	// Group sibling FusedQuantizedDense projections (e.g., attention Q/K/V or SwiGLU gate/up)
	// sharing the same x input node and identical activation quantization parameters so x is
	// quantized once per step instead of once per sibling projection.
	fe.bindSharedQuantizedDenseActivations()

	// Initialize execution buffers pool
	fe.ExecutionBuffersPool = sync.Pool{
		New: func() any {
			return &funcExecBuffers{
				results:        make([]*Buffer, numNodesToProcess),
				numUsed:        make([]atomic.Int32, numNodesToProcess),
				owned:          make([]bool, numNodesToProcess),
				remainingDeps:  make([]atomic.Int32, numNodesToProcess),
				opInputBuffers: make([]*Buffer, fe.MaxInputs),
				opInputsOwned:  make([]bool, fe.MaxInputs),
			}
		},
	}

	fe.InitSchedule()
	fe.initParallelPlan()
	fe.initDynamicShapeInfo()
	if fe.Function.RawParent == nil {
		fe.setupFoldedConstants()
	}

	if klog.V(1).Enabled() {
		estMem := fe.EstimatedTemporaryMemory()
		var memStr string
		if estMem == int64(shapes.DynamicDim) {
			memStr = "dynamic (unknown at compile time)"
		} else {
			memStr = humanize.Bytes(estMem)
		}
		klog.Infof("* Compiling function %q: estimated max temporary memory: %s\n",
			fe.Function.Name(), memStr)
	}
	return fe, nil
}

// countNodeUsesAndDependents recursively counts how many times a node is used.
// It tracks both regular inputs and captured inputs (for closure-calling ops).
func (fe *FunctionExecutable) countNodeUsesAndDependents(node *Node) {
	nodeIdx := node.Index
	fe.NumUses[nodeIdx]++
	if fe.NumUses[nodeIdx] == 1 {
		// On the first visit, recursively traverse inputs of the node.
		for _, input := range node.Inputs {
			fe.Dependents[input.Index] = append(fe.Dependents[input.Index], nodeIdx)
			fe.countNodeUsesAndDependents(input)
		}
		// Also track captured inputs for closure-calling ops (If, While, Sort, etc.).
		// This ensures captured values are properly tracked in the dependency graph
		// so they can be freed when no longer needed.
		for _, closureCaptures := range node.CapturedInputs {
			for _, capturedInput := range closureCaptures {
				fe.Dependents[capturedInput.Index] = append(fe.Dependents[capturedInput.Index], nodeIdx)
				fe.countNodeUsesAndDependents(capturedInput)
			}
		}
	}
}

// FusedDenseActivationTarget is implemented by nodeFusedDense so compile-time graph
// optimization can fuse a single-consumer FusedDense(ActivationNone) + FusedActivation(cfg)
// pair when no VJP or other node references the intermediate pre-activation output.
type FusedDenseActivationTarget interface {
	TryFuseActivation(cfg compute.ActivationConfig) bool
}

// FusedActivationSource is implemented by nodeFusedActivation so compile-time graph
// optimization can inspect its ActivationConfig and mark it as fused (no-op pass-through)
// once absorbed into its input FusedDense node.
type FusedActivationSource interface {
	ActivationConfig() compute.ActivationConfig
	MarkFusedIntoInput()
}

// fuseSingleConsumerDenseActivations fuses:
//  1. FusedDense/FusedQuantizedDense(ActivationNone) -> [Reshape*] -> FusedActivation(cfg)
//     when the dense node and intervening views have a single consumer and are not function outputs.
//  2. Decomposed SiLU patterns FusedDense/FusedQuantizedDense(ActivationNone) -> [Reshape*] -> x -> Mul(x, Logistic(x))
//     (or Mul(x, FusedActivation(Sigmoid, x))), absorbing ActivationSilu into the dense op and dead-eliminating
//     both the sigmoid and multiply nodes.
//
// Returns true if any graph edges were rewired (requiring NumUses/Dependents recount).
func (fe *FunctionExecutable) fuseSingleConsumerDenseActivations() bool {
	rewired := false
	f := fe.Function
	for nodeIdx := range fe.NumNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		node := f.Nodes[nodeIdx]

		// Pattern 1: FusedDense/FusedQuantizedDense -> [Reshape*] -> FusedActivation(cfg) | Logistic | Tanh
		if (node.OpType == compute.OpTypeFusedActivation ||
			node.OpType == compute.OpTypeLogistic ||
			node.OpType == compute.OpTypeTanh) && len(node.Inputs) == 1 {
			var (
				actSource FusedActivationSource
				cfg       compute.ActivationConfig
			)
			switch node.OpType {
			case compute.OpTypeFusedActivation:
				var ok1 bool
				actSource, ok1 = node.Data.(FusedActivationSource)
				if !ok1 {
					continue
				}
				cfg = actSource.ActivationConfig()
			case compute.OpTypeLogistic:
				cfg = compute.ActivationConfig{Type: compute.ActivationSigmoid}
			case compute.OpTypeTanh:
				cfg = compute.ActivationConfig{Type: compute.ActivationTanh}
			}

			outCount := 0
			for _, out := range f.Outputs {
				if out == node {
					outCount++
				}
			}
			canRewireNode := fe.NumUses[nodeIdx] == len(fe.Dependents[nodeIdx])+outCount &&
				cfg.Type != compute.ActivationSwiGLU &&
				node.Shape.EqualDimensions(node.Inputs[0].Shape)
			// For standalone Logistic/Tanh we must rewire consumers directly to node.Inputs[0],
			// so skip if node is captured by a closure.
			if actSource == nil && !canRewireNode {
				continue
			}

			consumerIdx := nodeIdx
			denseNode := node.Inputs[0]
			// Elementwise activations commute with shape-only views (Reshape / DynamicReshape).
			for cfg.Type != compute.ActivationSwiGLU &&
				(denseNode.OpType == compute.OpTypeReshape || denseNode.OpType == compute.OpTypeDynamicReshape) &&
				len(denseNode.Inputs) >= 1 &&
				fe.NumUses[denseNode.Index] == 1 &&
				len(fe.Dependents[denseNode.Index]) == 1 &&
				fe.Dependents[denseNode.Index][0] == consumerIdx {
				consumerIdx = denseNode.Index
				denseNode = denseNode.Inputs[0]
			}
			if denseNode.OpType != compute.OpTypeFusedDense && denseNode.OpType != compute.OpTypeFusedQuantizedDense {
				continue
			}
			if denseNode.Shape.DType != node.Shape.DType {
				continue
			}
			// Ensure consumerIdx is the sole consumer of denseNode (and denseNode is not in fe.OutputNodes).
			if fe.NumUses[denseNode.Index] != 1 || len(fe.Dependents[denseNode.Index]) != 1 || fe.Dependents[denseNode.Index][0] != consumerIdx {
				continue
			}
			denseTarget, ok2 := denseNode.Data.(FusedDenseActivationTarget)
			if !ok2 {
				continue
			}
			if denseTarget.TryFuseActivation(cfg) {
				if canRewireNode {
					src := node.Inputs[0]
					for _, depIdx := range fe.Dependents[nodeIdx] {
						depNode := f.Nodes[depIdx]
						if depNode == nil {
							continue
						}
						for k, in := range depNode.Inputs {
							if in == node {
								depNode.Inputs[k] = src
							}
						}
					}
					for i, out := range f.Outputs {
						if out == node {
							f.Outputs[i] = src
						}
					}
					rewired = true
				} else if actSource != nil {
					actSource.MarkFusedIntoInput()
				}
				denseNode.MergeAnnotationsFrom(node, node.OpType)
			}
			continue
		}

		// Pattern 2: decomposed SiLU: Mul(x, Logistic(x)) or Mul(Logistic(x), x)
		// (also accepts FusedActivation(Sigmoid, x) in place of Logistic(x)).
		if node.OpType != compute.OpTypeMul || len(node.Inputs) != 2 {
			continue
		}
		isSigmoidOf := func(sig, x *Node) bool {
			if sig == nil || len(sig.Inputs) != 1 || sig.Inputs[0] != x {
				return false
			}
			if sig.OpType == compute.OpTypeLogistic {
				return true
			}
			if sig.OpType == compute.OpTypeFusedActivation {
				if src, ok := sig.Data.(FusedActivationSource); ok && src.ActivationConfig().Type == compute.ActivationSigmoid {
					return true
				}
			}
			return false
		}
		var xNode, sigNode *Node
		if isSigmoidOf(node.Inputs[1], node.Inputs[0]) {
			xNode, sigNode = node.Inputs[0], node.Inputs[1]
		} else if isSigmoidOf(node.Inputs[0], node.Inputs[1]) {
			xNode, sigNode = node.Inputs[1], node.Inputs[0]
		} else {
			continue
		}
		if xNode.Shape.DType != node.Shape.DType || !xNode.Shape.EqualDimensions(node.Shape) {
			continue
		}
		// sigNode must be exclusively consumed by this Mul.
		if fe.NumUses[sigNode.Index] != 1 || len(fe.Dependents[sigNode.Index]) != 1 || fe.Dependents[sigNode.Index][0] != nodeIdx {
			continue
		}
		// xNode must be exclusively consumed by sigNode and this Mul (not a function output or closure capture).
		if fe.NumUses[xNode.Index] != 2 || len(fe.Dependents[xNode.Index]) != 2 {
			continue
		}
		d0, d1 := fe.Dependents[xNode.Index][0], fe.Dependents[xNode.Index][1]
		if !((d0 == sigNode.Index && d1 == nodeIdx) || (d0 == nodeIdx && d1 == sigNode.Index)) {
			continue
		}
		// Ensure mulNode is not captured by a closure.
		outCount := 0
		for _, out := range f.Outputs {
			if out == node {
				outCount++
			}
		}
		if fe.NumUses[nodeIdx] != len(fe.Dependents[nodeIdx])+outCount {
			continue
		}

		// Walk through any single-consumer Reshape/DynamicReshape views above xNode.
		denseNode := xNode
		if denseNode.OpType == compute.OpTypeReshape || denseNode.OpType == compute.OpTypeDynamicReshape {
			consumerIdx := denseNode.Index
			denseNode = denseNode.Inputs[0]
			for (denseNode.OpType == compute.OpTypeReshape || denseNode.OpType == compute.OpTypeDynamicReshape) &&
				len(denseNode.Inputs) >= 1 &&
				fe.NumUses[denseNode.Index] == 1 &&
				len(fe.Dependents[denseNode.Index]) == 1 &&
				fe.Dependents[denseNode.Index][0] == consumerIdx {
				consumerIdx = denseNode.Index
				denseNode = denseNode.Inputs[0]
			}
			if fe.NumUses[denseNode.Index] != 1 || len(fe.Dependents[denseNode.Index]) != 1 || fe.Dependents[denseNode.Index][0] != consumerIdx {
				continue
			}
		}
		if denseNode.OpType != compute.OpTypeFusedDense && denseNode.OpType != compute.OpTypeFusedQuantizedDense {
			continue
		}
		denseTarget, ok := denseNode.Data.(FusedDenseActivationTarget)
		if !ok {
			continue
		}
		if !denseTarget.TryFuseActivation(compute.ActivationConfig{Type: compute.ActivationSilu}) {
			continue
		}
		denseNode.MergeAnnotationsFrom(sigNode, sigNode.OpType)
		denseNode.MergeAnnotationsFrom(node, compute.OpTypeMul)

		// Rewire all consumers and function outputs of mulNode directly to xNode.
		for _, depIdx := range fe.Dependents[nodeIdx] {
			depNode := f.Nodes[depIdx]
			if depNode == nil {
				continue
			}
			for k, in := range depNode.Inputs {
				if in == node {
					depNode.Inputs[k] = xNode
				}
			}
		}
		for i, out := range f.Outputs {
			if out == node {
				f.Outputs[i] = xNode
			}
		}
		rewired = true
	}
	return rewired
}

// FusedDenseMultiSibling is implemented by nodeFusedDense so compile-time graph
// optimization can identify sibling FusedDense projections sharing the same activation
// input x (e.g., gate_proj + up_proj or q_proj + k_proj + v_proj) and merge them into
// a single multi-output OpTypeFusedDense node.
type FusedDenseMultiSibling interface {
	MultiDenseShareKey() (key string, ok bool)
}

// BuildFusedMultiDenseDataFn constructs the multi-output Node.Data for a fused group
// of sibling FusedDense nodes sharing node.Inputs[0] (x). Registered by fusedops/dense.
var BuildFusedMultiDenseDataFn func(siblings []*Node, weightInputSlots, biasInputSlots []int) any

// fuseSiblingFusedDenseNodes merges groups of >= 2 live single-output FusedDense nodes
// that share the same non-constant activation input xNode and compatible MatMul key
// (layout, dtype, contracting size) into a single multi-output OpTypeFusedDense node.
// Each original sibling node is converted in-place into a select-output node so all
// downstream consumers and function outputs remain valid without rewiring.
func (fe *FunctionExecutable) fuseSiblingFusedDenseNodes() bool {
	if BuildFusedMultiDenseDataFn == nil {
		return false
	}
	f := fe.Function
	fusedAny := false

	// Snapshot original node count because fusing appends new leader nodes to f.Nodes.
	origCount := fe.NumNodesToProcess
	for srcIdx := range origCount {
		deps := fe.Dependents[srcIdx]
		if len(deps) < 2 {
			continue
		}
		srcNode := f.Nodes[srcIdx]
		if srcNode == nil || srcNode.IsConstant() {
			continue
		}

		var groups map[string][]*Node
		var groupOrder []string
		var seenBuf [8]int
		seen := seenBuf[:0]
		for _, depIdx := range deps {
			if depIdx < 0 || depIdx >= origCount || fe.NumUses[depIdx] == 0 {
				continue
			}
			if slices.Contains(seen, depIdx) {
				continue
			}
			seen = append(seen, depIdx)

			depNode := f.Nodes[depIdx]
			if depNode == nil ||
				depNode.OpType != compute.OpTypeFusedDense ||
				depNode.IsMultiOutputs() ||
				depNode.IsNodeSelectOutput ||
				depNode.Function != f ||
				len(depNode.CapturedInputs) > 0 ||
				len(depNode.Inputs) < 2 ||
				depNode.Inputs[0] != srcNode {
				continue
			}
			// Avoid degenerate self-inputs where weight or bias is the same node as x.
			selfInput := false
			for _, in := range depNode.Inputs[1:] {
				if in == srcNode {
					selfInput = true
					break
				}
			}
			if selfInput {
				continue
			}

			sib, ok := depNode.Data.(FusedDenseMultiSibling)
			if !ok {
				continue
			}
			key, ok := sib.MultiDenseShareKey()
			if !ok {
				continue
			}
			if groups == nil {
				groups = make(map[string][]*Node, 2)
			}
			if _, exists := groups[key]; !exists {
				groupOrder = append(groupOrder, key)
			}
			groups[key] = append(groups[key], depNode)
		}

		for _, key := range groupOrder {
			group := groups[key]
			if len(group) < 2 {
				continue
			}
			slices.SortFunc(group, func(a, b *Node) int {
				return a.Index - b.Index
			})

			// Filter out any sibling whose non-x inputs transitively depend on another
			// sibling in the group, guaranteeing the merged multi-output node is cycle-free.
			group = filterCycleFreeSiblingGroup(f, group)
			if len(group) < 2 {
				continue
			}

			leaderInputs := make([]*Node, 0, 1+2*len(group))
			leaderInputs = append(leaderInputs, srcNode)
			weightSlots := make([]int, len(group))
			biasSlots := make([]int, len(group))
			multiShapes := make([]shapes.Shape, len(group))
			for i, sib := range group {
				weightSlots[i] = len(leaderInputs)
				leaderInputs = append(leaderInputs, sib.Inputs[1])
				if len(sib.Inputs) > 2 {
					biasSlots[i] = len(leaderInputs)
					leaderInputs = append(leaderInputs, sib.Inputs[2])
				} else {
					biasSlots[i] = -1
				}
				multiShapes[i] = sib.Shape
			}

			multiData := BuildFusedMultiDenseDataFn(group, weightSlots, biasSlots)
			if multiData == nil {
				continue
			}

			leaderNode := &Node{
				Builder:            f.RawBuilder,
				OpType:             compute.OpTypeFusedDense,
				Index:              len(f.Nodes),
				Shape:              shapes.Invalid(),
				Inputs:             leaderInputs,
				Function:           f,
				Data:               multiData,
				MultiOutputsShapes: multiShapes,
				MultiOutputsNodes:  slices.Clone(group),
			}
			for _, sib := range group {
				leaderNode.MergeAnnotationsFrom(sib, compute.OpTypeInvalid)
			}
			f.Nodes = append(f.Nodes, leaderNode)

			for i, sib := range group {
				sib.Inputs = []*Node{leaderNode}
				sib.IsNodeSelectOutput = true
				sib.SelectOutputIdx = i
				sib.Data = nil
			}
			fusedAny = true
		}
	}
	return fusedAny
}

// FusedQuantizedDenseMultiSibling is implemented by nodeFusedQuantizedDense so
// compile-time graph optimization can merge sibling FusedQuantizedDense projections
// (GGML or QuantLinear) sharing the same activation input x (e.g., gate+up, q+k+v,
// or qkv+z+a+b) into a single multi-output OpTypeFusedQuantizedDense node.
type FusedQuantizedDenseMultiSibling interface {
	MultiQuantizedDenseShareKey() (key string, ok bool)
}

// FusedMultiQuantizedDenseGatedMulTarget is implemented by nodeFusedMultiQuantizedDense
// and nodeFusedMultiDense so compile-time graph optimization can fuse gated-FFN patterns
// Mul(sib0, sib1) (such as SwiGLU/GeGLU: Mul(act(gate_proj), up_proj)) directly into the
// 2-sibling leader node, eliminating intermediate full-tensor buffers and DRAM round-trips.
type FusedMultiQuantizedDenseGatedMulTarget interface {
	TryFuseGatedMul() bool
}

// fuseGatedMultiDenseMul matches Mul(s0, s1) where s0 and s1 are the two sole-use select
// outputs of the same 2-sibling FusedDense or FusedQuantizedDense leader node with identical
// shapes, folding the elementwise multiply into the leader node and reducing it to a single output.
func (fe *FunctionExecutable) fuseGatedMultiDenseMul() bool {
	f := fe.Function
	rewired := false
	for nodeIdx := range fe.NumNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		mulNode := f.Nodes[nodeIdx]
		if mulNode == nil || mulNode.OpType != compute.OpTypeMul || len(mulNode.Inputs) != 2 {
			continue
		}
		in0, in1 := mulNode.Inputs[0], mulNode.Inputs[1]
		if in0 == nil || in1 == nil || in0 == in1 || !in0.IsNodeSelectOutput || !in1.IsNodeSelectOutput {
			continue
		}
		if len(in0.Inputs) != 1 || len(in1.Inputs) != 1 {
			continue
		}
		leader := in0.Inputs[0]
		if leader == nil || in1.Inputs[0] != leader ||
			(leader.OpType != compute.OpTypeFusedQuantizedDense && leader.OpType != compute.OpTypeFusedDense) ||
			len(leader.MultiOutputsNodes) != 2 {
			continue
		}
		if in0.SelectOutputIdx == in1.SelectOutputIdx {
			continue
		}
		// Both siblings must be exclusively consumed by this Mul (not function outputs or closures).
		if fe.NumUses[in0.Index] != 1 || fe.NumUses[in1.Index] != 1 {
			continue
		}
		if len(fe.Dependents[in0.Index]) != 1 || fe.Dependents[in0.Index][0] != nodeIdx ||
			len(fe.Dependents[in1.Index]) != 1 || fe.Dependents[in1.Index][0] != nodeIdx {
			continue
		}
		if !in0.Shape.Equal(in1.Shape) || !in0.Shape.Equal(mulNode.Shape) {
			continue
		}
		// Ensure mulNode is not captured by a closure.
		outCount := 0
		for _, out := range f.Outputs {
			if out == mulNode {
				outCount++
			}
		}
		if fe.NumUses[nodeIdx] != len(fe.Dependents[nodeIdx])+outCount {
			continue
		}
		target, ok := leader.Data.(FusedMultiQuantizedDenseGatedMulTarget)
		if !ok || !target.TryFuseGatedMul() {
			continue
		}

		keep := leader.MultiOutputsNodes[0]
		leader.MultiOutputsNodes = []*Node{keep}
		leader.MultiOutputsShapes = []shapes.Shape{keep.Shape}
		leader.MergeAnnotationsFrom(mulNode, compute.OpTypeMul)

		for _, depIdx := range fe.Dependents[nodeIdx] {
			depNode := f.Nodes[depIdx]
			if depNode == nil {
				continue
			}
			for k, in := range depNode.Inputs {
				if in == mulNode {
					depNode.Inputs[k] = keep
				}
			}
		}
		for i, out := range f.Outputs {
			if out == mulNode {
				f.Outputs[i] = keep
			}
		}
		rewired = true
	}
	return rewired
}

// BuildFusedMultiQuantizedDenseDataFn constructs the multi-output Node.Data for a fused
// group of sibling FusedQuantizedDense nodes sharing node.Inputs[0] (x). For each sibling i,
// sib.Inputs[origSlot] (for origSlot >= 1) is placed at leaderNode.Inputs[sibInputBases[i]+origSlot-1].
// Registered by fusedops.
var BuildFusedMultiQuantizedDenseDataFn func(siblings []*Node, sibInputBases []int) any

// fuseSiblingFusedQuantizedDenseNodes merges groups of >= 2 live single-output
// FusedQuantizedDense nodes sharing the same non-constant activation input xNode and
// compatible activation quantization key into a single multi-output node.
func (fe *FunctionExecutable) fuseSiblingFusedQuantizedDenseNodes() bool {
	if BuildFusedMultiQuantizedDenseDataFn == nil {
		return false
	}
	f := fe.Function
	fusedAny := false

	origCount := fe.NumNodesToProcess
	for srcIdx := range origCount {
		deps := fe.Dependents[srcIdx]
		if len(deps) < 2 {
			continue
		}
		srcNode := f.Nodes[srcIdx]
		if srcNode == nil || srcNode.IsConstant() {
			continue
		}

		var groups map[string][]*Node
		var groupOrder []string
		var seenBuf [8]int
		seen := seenBuf[:0]
		for _, depIdx := range deps {
			if depIdx < 0 || depIdx >= origCount || fe.NumUses[depIdx] == 0 {
				continue
			}
			if slices.Contains(seen, depIdx) {
				continue
			}
			seen = append(seen, depIdx)

			depNode := f.Nodes[depIdx]
			if depNode == nil ||
				depNode.OpType != compute.OpTypeFusedQuantizedDense ||
				depNode.IsMultiOutputs() ||
				depNode.IsNodeSelectOutput ||
				depNode.Function != f ||
				len(depNode.CapturedInputs) > 0 ||
				len(depNode.Inputs) < 2 ||
				depNode.Inputs[0] != srcNode {
				continue
			}
			selfInput := false
			for _, in := range depNode.Inputs[1:] {
				if in == srcNode {
					selfInput = true
					break
				}
			}
			if selfInput {
				continue
			}

			sib, ok := depNode.Data.(FusedQuantizedDenseMultiSibling)
			if !ok {
				continue
			}
			key, ok := sib.MultiQuantizedDenseShareKey()
			if !ok {
				continue
			}
			if groups == nil {
				groups = make(map[string][]*Node, 2)
			}
			if _, exists := groups[key]; !exists {
				groupOrder = append(groupOrder, key)
			}
			groups[key] = append(groups[key], depNode)
		}

		for _, key := range groupOrder {
			group := groups[key]
			if len(group) < 2 {
				continue
			}
			slices.SortFunc(group, func(a, b *Node) int {
				return a.Index - b.Index
			})

			group = filterCycleFreeSiblingGroup(f, group)
			if len(group) < 2 {
				continue
			}

			totalNonX := 0
			for _, sib := range group {
				totalNonX += len(sib.Inputs) - 1
			}
			leaderInputs := make([]*Node, 0, 1+totalNonX)
			leaderInputs = append(leaderInputs, srcNode)
			sibInputBases := make([]int, len(group))
			multiShapes := make([]shapes.Shape, len(group))
			for i, sib := range group {
				sibInputBases[i] = len(leaderInputs)
				leaderInputs = append(leaderInputs, sib.Inputs[1:]...)
				multiShapes[i] = sib.Shape
			}

			multiData := BuildFusedMultiQuantizedDenseDataFn(group, sibInputBases)
			if multiData == nil {
				continue
			}

			leaderNode := &Node{
				Builder:            f.RawBuilder,
				OpType:             compute.OpTypeFusedQuantizedDense,
				Index:              len(f.Nodes),
				Shape:              shapes.Invalid(),
				Inputs:             leaderInputs,
				Function:           f,
				Data:               multiData,
				MultiOutputsShapes: multiShapes,
				MultiOutputsNodes:  slices.Clone(group),
			}
			for _, sib := range group {
				leaderNode.MergeAnnotationsFrom(sib, compute.OpTypeInvalid)
			}
			f.Nodes = append(f.Nodes, leaderNode)

			for i, sib := range group {
				sib.Inputs = []*Node{leaderNode}
				sib.IsNodeSelectOutput = true
				sib.SelectOutputIdx = i
				sib.Data = nil
			}
			fusedAny = true
		}
	}
	return fusedAny
}

// filterCycleFreeSiblingGroup returns the maximal subset of group (sorted by Index)
// for which no member's non-x inputs transitively reach any member of the returned subset.
func filterCycleFreeSiblingGroup(f *Function, group []*Node) []*Node {
	minIdx := group[0].Index
	inGroup := make(map[int]bool, len(group))
	for _, sib := range group {
		inGroup[sib.Index] = true
	}

	valid := make([]*Node, 0, len(group))
	for _, sib := range group {
		dependsOnGroup := false
		var stack []*Node
		for _, in := range sib.Inputs[1:] {
			if in.Function == f && in.Index >= minIdx {
				stack = append(stack, in)
			}
		}
		if len(stack) > 0 {
			visited := make(map[int]bool, 8)
			for len(stack) > 0 {
				curr := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if inGroup[curr.Index] {
					dependsOnGroup = true
					break
				}
				if visited[curr.Index] {
					continue
				}
				visited[curr.Index] = true
				for _, in := range curr.Inputs {
					if in.Function == f && in.Index >= minIdx && !visited[in.Index] {
						stack = append(stack, in)
					}
				}
				for _, captures := range curr.CapturedInputs {
					for _, in := range captures {
						if in.Function == f && in.Index >= minIdx && !visited[in.Index] {
							stack = append(stack, in)
						}
					}
				}
			}
		}
		if dependsOnGroup {
			delete(inGroup, sib.Index)
			continue
		}
		valid = append(valid, sib)
	}
	return valid
}

// FusedLayerNormResidualTarget is implemented by nodeFusedLayerNorm so compile-time graph
// optimization can fuse a single-consumer Add(x, residual) + FusedLayerNorm pair when both
// Add operands have identical shapes and no other node references the intermediate sum.
type FusedLayerNormResidualTarget interface {
	TryFuseResidualInput() bool
}

// FusedQuantizedDenseActShareTarget is implemented by nodeFusedQuantizedDense so compile-time
// graph optimization can group sibling quantized projections (e.g., attention Q/K/V or SwiGLU
// gate/up) consuming the same input x node with identical activation quantization parameters.
type FusedQuantizedDenseActShareTarget interface {
	QuantActShareKey() (key string, ok bool)
	BindSharedQuantActSiblings(siblings []FusedQuantizedDenseActShareTarget)
}

func (fe *FunctionExecutable) bindSharedQuantizedDenseActivations() {
	for srcIdx := range fe.NumNodesToProcess {
		deps := fe.Dependents[srcIdx]
		if len(deps) < 2 {
			continue
		}
		srcNode := fe.Function.Nodes[srcIdx]
		if srcNode == nil {
			continue
		}
		var groups map[string][]FusedQuantizedDenseActShareTarget
		var seenBuf [8]int
		seen := seenBuf[:0]
		for _, depIdx := range deps {
			if depIdx < 0 || depIdx >= fe.NumNodesToProcess || fe.NumUses[depIdx] == 0 {
				continue
			}
			alreadySeen := false
			for _, s := range seen {
				if s == depIdx {
					alreadySeen = true
					break
				}
			}
			if alreadySeen {
				continue
			}
			seen = append(seen, depIdx)

			depNode := fe.Function.Nodes[depIdx]
			if depNode == nil || depNode.OpType != compute.OpTypeFusedQuantizedDense ||
				len(depNode.Inputs) == 0 || depNode.Inputs[0].Index != srcIdx {
				continue
			}
			target, ok := depNode.Data.(FusedQuantizedDenseActShareTarget)
			if !ok {
				continue
			}
			key, ok := target.QuantActShareKey()
			if !ok {
				continue
			}
			if groups == nil {
				groups = make(map[string][]FusedQuantizedDenseActShareTarget, 2)
			}
			groups[key] = append(groups[key], target)
		}
		for _, siblings := range groups {
			if len(siblings) >= 2 {
				siblings[0].BindSharedQuantActSiblings(siblings)
			}
		}
	}
}

// fuseSingleConsumerResidualAddIntoLayerNorm fuses:
//  1. Single-consumer ConvertDType(Half -> Float32) feeding FusedLayerNorm(Float32),
//  2. Single-consumer Add(a, b) feeding FusedLayerNorm (rewiring inputs to [a, gamma?, beta?, b]), and
//  3. Single-consumer ConvertDType(Float32 -> Half) consuming FusedLayerNorm(Float32) when the
//     LayerNorm input is already Half.
//
// It returns true if any node was rewired (so NumUses and Dependents can be recomputed,
// eliminating the absorbed ConvertDType and Add nodes).
func (fe *FunctionExecutable) fuseSingleConsumerResidualAddIntoLayerNorm() bool {
	rewired := false
	for nodeIdx := range fe.NumNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		lnNode := fe.Function.Nodes[nodeIdx]
		if lnNode.OpType != compute.OpTypeFusedLayerNorm || len(lnNode.Inputs) < 1 {
			continue
		}

		// 1. If lnNode is Float32 and its input x is a single-consumer ConvertDType from Float16/BFloat16,
		// bypass the ConvertDType node so FusedLayerNorm reads the half-precision input directly.
		bypassedConvIdx := -1
		if lnNode.Shape.DType == dtypes.Float32 {
			convIn := lnNode.Inputs[0]
			if convIn.OpType == compute.OpTypeConvertDType && len(convIn.Inputs) == 1 &&
				fe.NumUses[convIn.Index] == 1 && len(fe.Dependents[convIn.Index]) == 1 && fe.Dependents[convIn.Index][0] == nodeIdx {
				srcNode := convIn.Inputs[0]
				if srcNode.Shape.DType == dtypes.Float16 || srcNode.Shape.DType == dtypes.BFloat16 {
					lnNode.MergeAnnotationsFrom(convIn, compute.OpTypeConvertDType)
					lnNode.Inputs[0] = srcNode
					bypassedConvIdx = convIn.Index
					rewired = true
				}
			}
		}

		// 2. If lnNode's input x is a single-consumer equal-shaped Add(a, b), fuse the residual Add
		// into FusedLayerNorm as an extra trailing input [a, gamma?, beta?, b].
		addNode := lnNode.Inputs[0]
		if addNode.OpType == compute.OpTypeAdd && len(addNode.Inputs) == 2 &&
			fe.NumUses[addNode.Index] == 1 && len(fe.Dependents[addNode.Index]) == 1 &&
			(fe.Dependents[addNode.Index][0] == nodeIdx || fe.Dependents[addNode.Index][0] == bypassedConvIdx) {
			in0, in1 := addNode.Inputs[0], addNode.Inputs[1]
			if in0 != in1 && in0.Shape.DType == in1.Shape.DType && in0.Shape.EqualDimensions(in1.Shape) {
				if lnTarget, ok := lnNode.Data.(FusedLayerNormResidualTarget); ok && lnTarget.TryFuseResidualInput() {
					lnNode.MergeAnnotationsFrom(addNode, compute.OpTypeAdd)
					newInputs := make([]*Node, len(lnNode.Inputs)+1)
					newInputs[0] = in0
					copy(newInputs[1:len(lnNode.Inputs)], lnNode.Inputs[1:])
					newInputs[len(lnNode.Inputs)] = in1
					lnNode.Inputs = newInputs

					totalCaptured := 0
					for _, closureCaptures := range lnNode.CapturedInputs {
						totalCaptured += len(closureCaptures)
					}
					fe.MaxInputs = max(fe.MaxInputs, len(lnNode.Inputs)+totalCaptured)
					rewired = true
				}
			}
		}

		// 3. If lnNode (Float32) now reads a Float16/BFloat16 input and its sole consumer is a
		// ConvertDType back to the same half-precision dtype, fold lnNode into that ConvertDType
		// node so FusedLayerNorm writes the half-precision output directly (and can reuse an owned
		// half-precision input buffer in-place).
		inDType := lnNode.Inputs[0].Shape.DType
		if lnNode.Shape.DType == dtypes.Float32 &&
			(inDType == dtypes.Float16 || inDType == dtypes.BFloat16) &&
			fe.NumUses[nodeIdx] == 1 && len(fe.Dependents[nodeIdx]) == 1 {
			depIdx := fe.Dependents[nodeIdx][0]
			if depIdx >= 0 && depIdx < fe.NumNodesToProcess && fe.NumUses[depIdx] > 0 {
				depNode := fe.Function.Nodes[depIdx]
				if depNode.OpType == compute.OpTypeConvertDType && len(depNode.Inputs) == 1 &&
					depNode.Inputs[0] == lnNode && depNode.Shape.DType == inDType {
					origDepAnns := depNode.Annotations
					depNode.OpType = compute.OpTypeFusedLayerNorm
					depNode.Inputs = lnNode.Inputs
					depNode.Data = lnNode.Data
					depNode.Annotations = slices.Clone(lnNode.Annotations)
					depNode.Annotations = profile.MergeAnnotations(depNode.Annotations, origDepAnns, compute.OpTypeConvertDType)
					totalCaptured := 0
					for _, closureCaptures := range depNode.CapturedInputs {
						totalCaptured += len(closureCaptures)
					}
					fe.MaxInputs = max(fe.MaxInputs, len(depNode.Inputs)+totalCaptured)
					rewired = true
				}
			}
		}
	}
	return rewired
}

// ConvPostOpFusionTarget is implemented by convNode so compile-time graph optimization can
// fuse single-consumer ConvGeneral -> [Add(bias)] -> [Add(residual)] -> [FusedActivation | Clamp]
// chains into a single ConvGeneral node with inline L1/L2 epilogue execution.
type ConvPostOpFusionTarget interface {
	CanFuseConvPostOp(outShape shapes.Shape) bool
	WithFusedConvPostOp(biasIdx, residualIdx int, actCfg compute.ActivationConfig, clampMinIdx, clampMaxIdx int) any
}

// Conv1DDepthwiseFusionTarget is implemented by convNode so compile-time graph optimization can
// fuse channels-last 1D depthwise ConvGeneral chains (including half->F32->Conv->F32->half sandwiches
// and trailing element-wise FusedActivation such as SiLU) into a single ConvGeneral node.
type Conv1DDepthwiseFusionTarget interface {
	CanFuseConv1DDepthwise(inShape, kernelShape, outShape shapes.Shape) bool
	WithFusedConvPostOp(biasIdx, residualIdx int, actCfg compute.ActivationConfig, clampMinIdx, clampMaxIdx int) any
}

// ConvConcatInputFusionTarget is implemented by convNode so compile-time graph optimization can
// fuse single-consumer Concatenate(axis=C) -> 1x1 NCHW/NCW Float32 ConvGeneral pairs without
// materializing the concatenated activation tensor.
type ConvConcatInputFusionTarget interface {
	CanFuseConvConcatInput(concatShape, kernelShape, outShape shapes.Shape) bool
	WithFusedConvConcatInput(extraStartIdx, extraCount int) any
}

var layoutOptimizationPass func(fe *FunctionExecutable) bool

// RegisterLayoutOptimizationPass registers an optional compile-time graph pass (such as
// NCHW16c blocked-channel layout propagation) that runs after Conv post-op and concat fusions.
func RegisterLayoutOptimizationPass(fn func(fe *FunctionExecutable) bool) {
	layoutOptimizationPass = fn
}

func isNCHWChannelBiasShape(biasShape, convOutShape shapes.Shape) bool {
	if biasShape.DType != convOutShape.DType || biasShape.IsDynamic() {
		return false
	}
	if biasShape.DType != dtypes.Float32 && biasShape.DType != dtypes.Float16 && biasShape.DType != dtypes.BFloat16 {
		return false
	}
	if biasShape.IsScalar() {
		return true
	}
	if biasShape.Rank() != convOutShape.Rank() {
		return false
	}
	if biasShape.Dimensions[0] != 1 {
		return false
	}
	outC := convOutShape.Dimensions[1]
	if biasShape.Dimensions[1] != 1 && (outC <= 0 || biasShape.Dimensions[1] != outC) {
		return false
	}
	for d := 2; d < biasShape.Rank(); d++ {
		if biasShape.Dimensions[d] != 1 {
			return false
		}
	}
	return true
}

// fuseConvPostOps forward-folds single-consumer post-convolution chains:
//
//	ConvGeneral(x, W) -> [Add(bias)] -> [Add(residual)] -> [FusedActivation | Clamp(scalarMin, ·, scalarMax)]
//
// into the final node in the chain, preserving topological order even when bias/residual nodes
// were created after the original ConvGeneral node.
func (fe *FunctionExecutable) fuseConvPostOps() bool {
	f := fe.Function
	isOutput := make([]bool, fe.NumNodesToProcess)
	for _, out := range f.Outputs {
		if out != nil && out.Index >= 0 && out.Index < fe.NumNodesToProcess {
			isOutput[out.Index] = true
		}
	}

	soleConsumer := func(n *Node) *Node {
		idx := n.Index
		if idx < 0 || idx >= fe.NumNodesToProcess || isOutput[idx] {
			return nil
		}
		if fe.NumUses[idx] != 1 || len(fe.Dependents[idx]) != 1 {
			return nil
		}
		depIdx := fe.Dependents[idx][0]
		if depIdx < 0 || depIdx >= fe.NumNodesToProcess || fe.NumUses[depIdx] == 0 {
			return nil
		}
		return f.Nodes[depIdx]
	}

	rewired := false
	for nodeIdx := range fe.NumNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		convNode := f.Nodes[nodeIdx]
		if convNode.OpType != compute.OpTypeConvGeneral || len(convNode.Inputs) != 2 {
			continue
		}
		convTarget, ok := convNode.Data.(ConvPostOpFusionTarget)
		if !ok || !convTarget.CanFuseConvPostOp(convNode.Shape) {
			// Check channels-last 1D depthwise ConvGeneral fusion:
			//   [ConvertDType(half->F32)] -> ConvGeneral(1D depthwise) -> [Reshape/DynamicReshape] -> [ConvertDType(F32->half)] -> [FusedActivation]
			dwTarget, okDW := convNode.Data.(Conv1DDepthwiseFusionTarget)
			if !okDW || !dwTarget.CanFuseConv1DDepthwise(convNode.Inputs[0].Shape, convNode.Inputs[1].Shape, convNode.Shape) {
				continue
			}

			cur := convNode
			xNode := convNode.Inputs[0]
			kernelNode := convNode.Inputs[1]
			var actCfg compute.ActivationConfig
			var absorbed []*Node

			// Optional half-precision sandwich: ConvertDType(half->F32) -> Conv1D(F32) -> [Reshape/DynamicReshape] -> ConvertDType(F32->half).
			if xNode.OpType == compute.OpTypeConvertDType && len(xNode.Inputs) == 1 &&
				convNode.Shape.DType == dtypes.Float32 && xNode.Inputs[0].Shape.DType.IsHalfPrecision() &&
				!isOutput[xNode.Index] && fe.NumUses[xNode.Index] == 1 &&
				len(fe.Dependents[xNode.Index]) == 1 && fe.Dependents[xNode.Index][0] == convNode.Index {
				halfDType := xNode.Inputs[0].Shape.DType
				probe := cur
				var probeAbsorbed []*Node
				if next := soleConsumer(probe); next != nil &&
					(next.OpType == compute.OpTypeReshape || next.OpType == compute.OpTypeDynamicReshape) &&
					len(next.Inputs) >= 1 && next.Inputs[0] == probe &&
					next.Shape.Rank() == 3 && next.Shape.DType == dtypes.Float32 &&
					next.Shape.Dimensions[0] == convNode.Shape.Dimensions[0] &&
					next.Shape.Dimensions[2] == convNode.Shape.Dimensions[2] {
					probe = next
					probeAbsorbed = append(probeAbsorbed, next)
				}
				if cvtOut := soleConsumer(probe); cvtOut != nil &&
					cvtOut.OpType == compute.OpTypeConvertDType && len(cvtOut.Inputs) == 1 &&
					cvtOut.Inputs[0] == probe && cvtOut.Shape.DType == halfDType &&
					cvtOut.Shape.Rank() == 3 &&
					cvtOut.Shape.Dimensions[0] == convNode.Shape.Dimensions[0] &&
					cvtOut.Shape.Dimensions[2] == convNode.Shape.Dimensions[2] {
					absorbed = append(absorbed, xNode)
					absorbed = append(absorbed, probeAbsorbed...)
					absorbed = append(absorbed, cvtOut)
					xNode = xNode.Inputs[0]
					cur = cvtOut
				}
			}

			// Optional trailing shape-preserving Reshape/DynamicReshape (when not already stepped over) + FusedActivation.
			probeAct := cur
			var actAbsorbed []*Node
			if cur == convNode {
				if next := soleConsumer(probeAct); next != nil &&
					(next.OpType == compute.OpTypeReshape || next.OpType == compute.OpTypeDynamicReshape) &&
					len(next.Inputs) >= 1 && next.Inputs[0] == probeAct &&
					next.Shape.Rank() == 3 && next.Shape.DType == cur.Shape.DType &&
					next.Shape.Dimensions[0] == convNode.Shape.Dimensions[0] &&
					next.Shape.Dimensions[2] == convNode.Shape.Dimensions[2] {
					probeAct = next
					actAbsorbed = append(actAbsorbed, next)
				}
			}
			if next := soleConsumer(probeAct); next != nil &&
				next.OpType == compute.OpTypeFusedActivation && len(next.Inputs) == 1 && next.Inputs[0] == probeAct {
				if actSource, ok := next.Data.(FusedActivationSource); ok {
					cfg := actSource.ActivationConfig()
					if cfg.Type != compute.ActivationNone && cfg.Type != compute.ActivationSwiGLU && next.Shape.Equal(probeAct.Shape) {
						actCfg = cfg
						absorbed = append(absorbed, actAbsorbed...)
						absorbed = append(absorbed, next)
						cur = next
					}
				}
			}

			if cur == convNode {
				continue
			}

			mergedAnns := slices.Clone(convNode.Annotations)
			for _, ab := range absorbed {
				mergedAnns = profile.MergeAnnotations(mergedAnns, ab.Annotations, ab.OpType)
			}
			cur.OpType = compute.OpTypeConvGeneral
			cur.Inputs = []*Node{xNode, kernelNode}
			cur.Data = dwTarget.WithFusedConvPostOp(-1, -1, actCfg, -1, -1)
			cur.Annotations = mergedAnns
			rewired = true
			continue
		}

		cur := convNode
		kernelNode := convNode.Inputs[1]
		var (
			biasNode     *Node
			residualNode *Node
			actCfg       compute.ActivationConfig
			clampMinNode *Node
			clampMaxNode *Node
			absorbed     []*Node
			foldedAffine bool
		)

		// Stage 0: optional constant channel-affine chain (e.g. decomposed BatchNormalization:
		// Sub(mean) -> Div(std) -> Mul(scale) -> Add(bias), or Add(bias) -> Mul(scale) -> Add(offset))
		// folded directly into the constant convolution kernel W and bias b at compile time.
		if kernelNode.OpType == compute.OpTypeConstant && convNode.Shape.Dimensions[1] > 0 {
			outC := convNode.Shape.Dimensions[1]
			var (
				affA, affB         []float64
				affCur             = cur
				affAbsorbed        []*Node
				hasNonTrivialScale bool
			)
			for {
				next := soleConsumer(affCur)
				if next == nil || len(next.Inputs) != 2 || !next.Shape.Equal(convNode.Shape) {
					break
				}
				var other *Node
				lhsIsCur := false
				if next.Inputs[0] == affCur {
					other = next.Inputs[1]
					lhsIsCur = true
				} else if next.Inputs[1] == affCur {
					other = next.Inputs[0]
				} else {
					break
				}
				if other == affCur || !isNCHWChannelBiasShape(other.Shape, convNode.Shape) || !other.IsConstant() {
					break
				}
				if next.OpType == compute.OpTypeDiv && !lhsIsCur {
					break
				}
				if next.OpType != compute.OpTypeAdd && next.OpType != compute.OpTypeSub &&
					next.OpType != compute.OpTypeMul && next.OpType != compute.OpTypeDiv {
					break
				}
				cVals, ok := evalConstantChannelFloat64(other, outC)
				if !ok {
					break
				}
				if next.OpType == compute.OpTypeDiv {
					hasZero := false
					for _, cv := range cVals {
						if cv == 0 {
							hasZero = true
							break
						}
					}
					if hasZero {
						break
					}
				}
				if affA == nil {
					affA = make([]float64, outC)
					affB = make([]float64, outC)
					for ch := range outC {
						affA[ch] = 1
					}
				}
				for ch := range outC {
					cv := cVals[0]
					if len(cVals) > 1 {
						cv = cVals[ch]
					}
					switch next.OpType {
					case compute.OpTypeAdd:
						affB[ch] += cv
					case compute.OpTypeSub:
						if lhsIsCur {
							affB[ch] -= cv
						} else {
							affA[ch] = -affA[ch]
							affB[ch] = cv - affB[ch]
						}
					case compute.OpTypeMul:
						affA[ch] *= cv
						affB[ch] *= cv
					case compute.OpTypeDiv:
						affA[ch] /= cv
						affB[ch] /= cv
					}
				}
				if next.OpType == compute.OpTypeMul || next.OpType == compute.OpTypeDiv ||
					(next.OpType == compute.OpTypeSub && !lhsIsCur) {
					hasNonTrivialScale = true
				}
				affCur = next
				affAbsorbed = append(affAbsorbed, next)
			}
			// Only fold into new constant kernel/bias if we actually absorbed scaling,
			// subtraction, or multiple affine ops; a single Add(bias) is handled by Stage 1
			// without allocating a copy of W.
			if len(affAbsorbed) > 0 && (hasNonTrivialScale || len(affAbsorbed) > 1 || affAbsorbed[0].OpType == compute.OpTypeSub) {
				if fw, fb, ok := foldConstantConvAffine(f, kernelNode, convNode.Shape, affA, affB); ok {
					kernelNode = fw
					biasNode = fb
					cur = affCur
					absorbed = append(absorbed, affAbsorbed...)
					foldedAffine = true
				}
			}
		}

		// Stage 1: optional channel/scalar bias Add (when not already folded by Stage 0).
		if !foldedAffine {
			if next := soleConsumer(cur); next != nil && next.OpType == compute.OpTypeAdd && len(next.Inputs) == 2 {
				var other *Node
				if next.Inputs[0] == cur {
					other = next.Inputs[1]
				} else if next.Inputs[1] == cur {
					other = next.Inputs[0]
				}
				if other != nil && other != cur && next.Shape.Equal(convNode.Shape) && isNCHWChannelBiasShape(other.Shape, convNode.Shape) {
					biasNode = other
					cur = next
					absorbed = append(absorbed, next)
				}
			}
		}

		// Stage 2: optional same-shape residual Add.
		if next := soleConsumer(cur); next != nil && next.OpType == compute.OpTypeAdd && len(next.Inputs) == 2 {
			var other *Node
			if next.Inputs[0] == cur {
				other = next.Inputs[1]
			} else if next.Inputs[1] == cur {
				other = next.Inputs[0]
			}
			if other != nil && other != cur && next.Shape.Equal(convNode.Shape) &&
				other.Shape.DType == convNode.Shape.DType && other.Shape.Equal(convNode.Shape) {
				residualNode = other
				cur = next
				absorbed = append(absorbed, next)
			}
		}

		// Stage 3: optional shape-preserving FusedActivation or scalar-bounded Clamp (e.g. ReLU6).
		if next := soleConsumer(cur); next != nil {
			if next.OpType == compute.OpTypeFusedActivation && len(next.Inputs) == 1 && next.Inputs[0] == cur {
				if actSource, ok := next.Data.(FusedActivationSource); ok {
					cfg := actSource.ActivationConfig()
					if cfg.Type != compute.ActivationNone && cfg.Type != compute.ActivationSwiGLU && next.Shape.Equal(convNode.Shape) {
						actCfg = cfg
						cur = next
						absorbed = append(absorbed, next)
					}
				}
			} else if next.OpType == compute.OpTypeClamp && len(next.Inputs) == 3 && next.Inputs[1] == cur {
				minN, maxN := next.Inputs[0], next.Inputs[2]
				if minN != cur && maxN != cur &&
					minN.Shape.DType == convNode.Shape.DType && minN.Shape.IsScalar() &&
					maxN.Shape.DType == convNode.Shape.DType && maxN.Shape.IsScalar() &&
					next.Shape.Equal(convNode.Shape) {
					clampMinNode = minN
					clampMaxNode = maxN
					cur = next
					absorbed = append(absorbed, next)
				}
			}
		}

		if cur == convNode {
			continue
		}

		// Forward-fold the entire chain into cur (preserving topological DAG order).
		newInputs := make([]*Node, 2, 6)
		newInputs[0] = convNode.Inputs[0]
		newInputs[1] = kernelNode
		biasIdx, residualIdx, clampMinIdx, clampMaxIdx := -1, -1, -1, -1
		if biasNode != nil {
			biasIdx = len(newInputs)
			newInputs = append(newInputs, biasNode)
		}
		if residualNode != nil {
			residualIdx = len(newInputs)
			newInputs = append(newInputs, residualNode)
		}
		if clampMinNode != nil && clampMaxNode != nil {
			clampMinIdx = len(newInputs)
			newInputs = append(newInputs, clampMinNode)
			clampMaxIdx = len(newInputs)
			newInputs = append(newInputs, clampMaxNode)
		}

		mergedAnns := slices.Clone(convNode.Annotations)
		for _, ab := range absorbed {
			mergedAnns = profile.MergeAnnotations(mergedAnns, ab.Annotations, ab.OpType)
		}

		cur.OpType = compute.OpTypeConvGeneral
		cur.Inputs = newInputs
		cur.Data = convTarget.WithFusedConvPostOp(biasIdx, residualIdx, actCfg, clampMinIdx, clampMaxIdx)
		cur.Annotations = mergedAnns

		totalCaptured := 0
		for _, closureCaptures := range cur.CapturedInputs {
			totalCaptured += len(closureCaptures)
		}
		fe.MaxInputs = max(fe.MaxInputs, len(cur.Inputs)+totalCaptured)
		rewired = true
	}
	return rewired
}

// fuseConvConcatInputs folds single-consumer Concatenate(axis=1, x_0, x_1, ..., x_{k-1}) into a
// consuming 1x1 NCHW/NCW Float32 ConvGeneral node (which may already carry fused post-ops).
//
// Inputs[0] is replaced with x_0, Inputs[1] (kernel) and any existing post-op inputs remain at
// their exact indices, and x_1..x_{k-1} are appended at [extraStartIdx : extraStartIdx+extraCount].
// Because every x_j precedes the Concatenate node, topological DAG order is strictly preserved.
func (fe *FunctionExecutable) fuseConvConcatInputs() bool {
	f := fe.Function
	isOutput := make([]bool, fe.NumNodesToProcess)
	for _, out := range f.Outputs {
		if out != nil && out.Index >= 0 && out.Index < fe.NumNodesToProcess {
			isOutput[out.Index] = true
		}
	}

	rewired := false
	for nodeIdx := range fe.NumNodesToProcess {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		convNode := f.Nodes[nodeIdx]
		if convNode.OpType != compute.OpTypeConvGeneral || len(convNode.Inputs) < 2 {
			continue
		}
		convTarget, ok := convNode.Data.(ConvConcatInputFusionTarget)
		if !ok {
			continue
		}
		concatNode := convNode.Inputs[0]
		if concatNode == nil || concatNode.OpType != compute.OpTypeConcatenate || len(concatNode.Inputs) < 2 {
			continue
		}
		concatIdx := concatNode.Index
		if concatIdx < 0 || concatIdx >= fe.NumNodesToProcess || isOutput[concatIdx] {
			continue
		}
		if fe.NumUses[concatIdx] != 1 || len(fe.Dependents[concatIdx]) != 1 || fe.Dependents[concatIdx][0] != nodeIdx {
			continue
		}
		axis, ok := concatNode.Data.(int)
		if !ok || axis != 1 {
			continue
		}
		if !convTarget.CanFuseConvConcatInput(concatNode.Shape, convNode.Inputs[1].Shape, convNode.Shape) {
			continue
		}
		expectedRank := concatNode.Shape.Rank()
		totalC := 0
		validBranches := true
		for _, br := range concatNode.Inputs {
			if br == nil || br.Shape.DType != concatNode.Shape.DType || br.Shape.Rank() != expectedRank || br.Shape.Dimensions[1] <= 0 {
				validBranches = false
				break
			}
			totalC += br.Shape.Dimensions[1]
		}
		if !validBranches || totalC != concatNode.Shape.Dimensions[1] {
			continue
		}

		origLen := len(convNode.Inputs)
		extraCount := len(concatNode.Inputs) - 1
		newInputs := make([]*Node, origLen+extraCount)
		copy(newInputs, convNode.Inputs)
		newInputs[0] = concatNode.Inputs[0]
		copy(newInputs[origLen:], concatNode.Inputs[1:])

		convNode.Inputs = newInputs
		convNode.Data = convTarget.WithFusedConvConcatInput(origLen, extraCount)
		convNode.Annotations = profile.MergeAnnotations(convNode.Annotations, concatNode.Annotations, concatNode.OpType)

		totalCaptured := 0
		for _, closureCaptures := range convNode.CapturedInputs {
			totalCaptured += len(closureCaptures)
		}
		fe.MaxInputs = max(fe.MaxInputs, len(convNode.Inputs)+totalCaptured)
		rewired = true
	}
	return rewired
}

// funcExecBuffers holds intermediate results during function execution.
type funcExecBuffers struct {
	// results hold the calculated computations at each step (indexed by idx).
	results []*Buffer

	// numUsed tracks how many times each node has been used already.
	// Uses atomic.Int32 to allow safe concurrent reads in ownership checks.
	numUsed []atomic.Int32

	// owned indicates whether the corresponding buffer is owned by the executor.
	//
	// Notice different rows are written by different threads in parallel mode, but since
	// each row is 1 byte, and Go's thread sanitizer has an 8-bytes resolution, it may trigger
	// false race conditions. See discussion in github.com/gomlx/gomlx/issues/387
	//
	// Future: use a []int (int is 64 bits/8 bytes) instead of bool to avoid the issue?
	owned []bool

	// remainingDeps is the number of remaining dependencies for each node.
	// Uses atomic.Int32 to allow lock-free concurrent decrements in parallel execution.
	remainingDeps []atomic.Int32

	// opsExecutionType can be sequential or parallel.
	opsExecutionType OpsExecutionType

	// Sequential execution-only: reused for each op.
	opInputBuffers []*Buffer
	opInputsOwned  []bool

	// Parallel execution only.
	//
	// readyQueue delivers node indices whose remainingDeps have reached zero
	// to executor goroutines. It is closed by stopExecutionFn to signal
	// termination (either normal completion or error).
	//
	// Invariants:
	//   - Exactly-once dispatch: each node index is sent at most once, because
	//     atomic.Int32.Add(-1) on remainingDeps returns 0 for exactly one
	//     goroutine.
	//   - Sends are guarded by readyMu: stopExecutionFn takes the write lock
	//     before closing this channel, so a worker can never send after close.
	//   - Capacity: sized to NumNodesToProcess+10, which exceeds the maximum
	//     number of concurrently ready nodes, so sends never block.
	readyQueue  chan int
	readyMu     sync.RWMutex
	readyClosed bool

	// Runtime profiling state for this execution (nil when profiling is disabled/paused).
	profSession   *profile.Session
	profHandle    *profile.ExecHandle
	profIsNested  bool
	profLiveBytes atomic.Int64
	profTrackGen  atomic.Int32
}

// Execute runs the compiled function with the given inputs.
// The inputs must match the function's parameters in count and shape.
// capturedInputs are the values captured from parent scopes (for closures).
// donateCaptures indicates which captured inputs can be donated to the closure.
// If donateCaptures is nil, no captured inputs will be donated.
// spec is the shape specialization for the current execution, or nil for static graphs.
func (fe *FunctionExecutable) Execute(backend *Backend, inputs []*Buffer, donate []bool, capturedInputs []*Buffer,
	donateCaptures []bool, spec *ShapeSpecialization) ([]*Buffer, error) {
	return fe.executeWithAutoProfile(backend, inputs, donate, capturedInputs, donateCaptures, spec, nil)
}

// ExecuteClosure runs a compiled closure with the given inputs, captured values, and optional
// resolved axis bindings inherited from the enclosing function's specialization.
func (fe *FunctionExecutable) ExecuteClosure(backend *Backend, inputs []*Buffer, donate []bool, capturedInputs []*Buffer,
	donateCaptures []bool, parentBindings shapes.AxisBindings) ([]*Buffer, error) {
	return fe.executeWithAutoProfile(backend, inputs, donate, capturedInputs, donateCaptures, nil, parentBindings)
}

func (fe *FunctionExecutable) executeWithAutoProfile(backend *Backend, inputs []*Buffer, donate []bool, capturedInputs []*Buffer,
	donateCaptures []bool, spec *ShapeSpecialization, parentBindings shapes.AxisBindings) ([]*Buffer, error) {
	// If called as a nested closure/sub-function while a top-level profiled execution is active,
	// inherit the backend's active profile session.
	var profSess *profile.Session
	isNested := false
	if backend != nil && backend.activeProfileExecs.Load() > 0 {
		if s := backend.ActiveProfileSession(); s != nil {
			profSess = s
			isNested = true
		}
	}
	return fe.executeWithProfile(backend, inputs, donate, capturedInputs, donateCaptures, spec, parentBindings, profSess, isNested)
}

func (fe *FunctionExecutable) executeWithProfile(backend *Backend, inputs []*Buffer, donate []bool, capturedInputs []*Buffer,
	donateCaptures []bool, spec *ShapeSpecialization, parentBindings shapes.AxisBindings, profSess *profile.Session, profIsNested bool) ([]*Buffer, error) {
	var profSetupStartNs int64
	profTimeline := profSess != nil && profSess.Config().TimelineLevel >= profile.TimelineOps
	if profTimeline {
		profSetupStartNs = profSess.NowNs()
	}

	releaseEarlyDonated := func() {
		for i, d := range donate {
			if d && i < len(inputs) && inputs[i] != nil {
				backend.PutBuffer(inputs[i])
			}
		}
		for i, d := range donateCaptures {
			if d && i < len(capturedInputs) && capturedInputs[i] != nil {
				backend.PutBuffer(capturedInputs[i])
			}
		}
	}

	// Use function's parameters (not builder.inputs) for proper function/closure support
	funcParams := fe.Function.Parameters
	if len(inputs) != len(funcParams) {
		releaseEarlyDonated()
		return nil, errors.Errorf("function expects %d inputs, got %d",
			len(funcParams), len(inputs))
	}

	// Validate captured inputs count
	capturedNodes := fe.Function.CapturedLocalNodes
	if len(capturedInputs) != len(capturedNodes) {
		releaseEarlyDonated()
		return nil, errors.Errorf("function expects %d captured values, got %d",
			len(capturedNodes), len(capturedInputs))
	}

	// Named functions and closures may receive dynamic dimensions via parameters,
	// captured values from enclosing scopes, or parent-scope axis bindings.
	// Bind them before executing ops.
	if spec == nil && (fe.hasDynamicInputs || (len(parentBindings) > 0 && len(fe.unboundDynamicAxes) > 0)) {
		bindings, err := extractBindingsFromInputs(funcParams, inputs, capturedNodes, capturedInputs)
		if err != nil {
			releaseEarlyDonated()
			return nil, err
		}
		if len(parentBindings) > 0 && len(fe.unboundDynamicAxes) > 0 {
			for _, axisName := range fe.unboundDynamicAxes {
				if val, ok := parentBindings[axisName]; ok {
					if bindings == nil {
						bindings = make(shapes.AxisBindings)
					}
					if _, exists := bindings[axisName]; !exists {
						bindings[axisName] = val
					}
				}
			}
		}
		if len(bindings) > 0 {
			spec, err = fe.getOrCreateSpecialization(backend, bindings)
			if err != nil {
				releaseEarlyDonated()
				return nil, err
			}
		}
	}

	// Get execution buffers from pool and reset
	execBuf := fe.ExecutionBuffersPool.Get().(*funcExecBuffers)
	execBuf.readyClosed = false
	execBuf.profSession = profSess
	execBuf.profIsNested = profIsNested
	execBuf.profLiveBytes.Store(0)
	execBuf.profTrackGen.Store(1)
	if profSess != nil {
		execBuf.profHandle = fe.getOrRegisterProfileHandle(profSess)
	} else {
		execBuf.profHandle = nil
	}
	clear(execBuf.owned)
	clear(execBuf.results)
	for i := range fe.NumNodesToProcess {
		execBuf.numUsed[i].Store(0)
	}

	// Set up parameters from inputs using idx directly.
	// Nil/empty donate defaults to false without allocating a slice.
	for i, inputNode := range funcParams {
		donated := i < len(donate) && donate[i]
		inputIdx := inputNode.Index
		if inputIdx >= fe.NumNodesToProcess || fe.NumUses[inputIdx] == 0 {
			if donated {
				backend.PutBuffer(inputs[i])
			}
			continue
		}
		execBuf.results[inputIdx] = inputs[i]
		execBuf.owned[inputIdx] = donated
	}

	// Set up captured values from parent scope.
	// If donateCaptures[i] is true, the closure takes ownership of the buffer.
	for i, captureNode := range capturedNodes {
		donated := i < len(donateCaptures) && donateCaptures[i]
		captureIdx := captureNode.Index
		if captureIdx >= fe.NumNodesToProcess || fe.NumUses[captureIdx] == 0 {
			if donated {
				backend.PutBuffer(capturedInputs[i])
			}
			continue
		}
		execBuf.results[captureIdx] = capturedInputs[i]
		execBuf.owned[captureIdx] = donated
	}

	// Decide execution mode
	if fe.hasLargeStreamingOp && len(capturedInputs) == 0 {
		backend.WarmDRAMProbe()
	}
	executionMode := backend.OpsExecutionType
	if executionMode == OpsExecutionDynamic {
		if fe.worthParallelExecution && backend.NumLiveExecutions.Load() <= 1 {
			executionMode = OpsExecutionParallel
		} else {
			executionMode = OpsExecutionSequential
		}
	}
	execBuf.opsExecutionType = executionMode

	releaseRemainingOwned := func() {
		for idx, buf := range execBuf.results {
			if buf != nil {
				if execBuf.owned[idx] && buf.InUse {
					backend.PutBuffer(buf)
				}
				execBuf.results[idx] = nil
			}
		}
	}

	// Execute
	var err error
	if executionMode == OpsExecutionSequential {
		if profTimeline {
			profSess.RecordHostSpan(1, "gobackend.Setup", "runtime", profSetupStartNs, profSess.NowNs()-profSetupStartNs)
		}
		err = fe.executeSequentially(backend, execBuf, spec)
	} else {
		err = fe.executeParallel(backend, execBuf, spec, profSetupStartNs)
	}
	if err != nil {
		releaseRemainingOwned()
		execBuf.profSession = nil
		execBuf.profHandle = nil
		fe.ExecutionBuffersPool.Put(execBuf)
		return nil, err
	}
	if isOpProfileEnabled {
		fe.recordOpProfileRun(executionMode)
	}

	var profCollectStartNs int64
	if profTimeline {
		profCollectStartNs = profSess.NowNs()
	}

	// Collect outputs
	isTopLevel := fe.Function.RawParent == nil
	outputs := make([]*Buffer, len(fe.OutputNodes))
	for i, outNode := range fe.OutputNodes {
		outIdx := outNode.Index
		outputs[i] = execBuf.results[outIdx]
		if outputs[i] == nil {
			for j := range i {
				backend.PutBuffer(outputs[j])
			}
			releaseRemainingOwned()
			fe.ExecutionBuffersPool.Put(execBuf)
			return nil, errors.Errorf("output %d not computed", i)
		}
		mustDetachArena := isTopLevel && execBuf.results[outIdx].isArenaBacked()
		if !execBuf.owned[outIdx] || execBuf.results[outIdx].IsView() || mustDetachArena {
			// Clone the buffer since we don't own it, it is a zero-copy view over another buffer,
			// or it is backed by activationArena (which must not escape top-level Execute).
			if isTopLevel {
				outputs[i], err = backend.cloneBufferOffArena(execBuf.results[outIdx])
			} else {
				outputs[i], err = backend.CloneBuffer(execBuf.results[outIdx])
			}
			if err != nil {
				for j := range i {
					backend.PutBuffer(outputs[j])
				}
				releaseRemainingOwned()
				fe.ExecutionBuffersPool.Put(execBuf)
				return nil, err
			}
			if execBuf.owned[outIdx] && (execBuf.results[outIdx].IsView() || mustDetachArena) {
				backend.PutBuffer(execBuf.results[outIdx])
			}
		} else {
			// We own this buffer exclusively: donated user inputs were already detached via
			// shallowClone()+markDonated() at Executable.Execute entry, and bufferPool.Get()
			// clears its slot reference on checkout. Return it directly without cloning.
			outputs[i] = execBuf.results[outIdx]
		}
		execBuf.results[outIdx] = nil // Set to nil so it's not put back into the pool in the cleanup loop below.
	}

	// Free any remaining owned buffers that weren't outputs
	releaseRemainingOwned()
	execBuf.profSession = nil
	execBuf.profHandle = nil

	fe.ExecutionBuffersPool.Put(execBuf)
	if profTimeline {
		profSess.RecordHostSpan(1, "gobackend.CollectOutputs", "runtime", profCollectStartNs, profSess.NowNs()-profCollectStartNs)
	}
	return outputs, nil
}

// executeSequentially executes nodes one after another in topological order.
func (fe *FunctionExecutable) executeSequentially(backend *Backend, execBuf *funcExecBuffers, spec *ShapeSpecialization) error {
	opInputBuffers := execBuf.opInputBuffers
	opInputsOwned := execBuf.opInputsOwned

	for _, nodeIdx := range fe.Schedule {
		if execBuf.results[nodeIdx] != nil {
			// Already computed (parameter)
			continue
		}
		if fe.NumUses[nodeIdx] == 0 {
			// Not used by any output: this effectively performs a dead code elimination (DCE).
			continue
		}

		node := fe.Function.Nodes[nodeIdx]
		if spec != nil {
			node = spec.resolvedNodes[nodeIdx]
		}
		if err := fe.executeNode(backend, node, execBuf, spec, opInputBuffers, opInputsOwned, 1); err != nil {
			return err
		}
	}
	return nil
}

func isPreResolvedLeafNode(node *Node) bool {
	return node.OpType == compute.OpTypeConstant ||
		node.OpType == compute.OpTypeParameter ||
		node.OpType == compute.OpTypeCapturedValue
}

// initParallelPlan precomputes the static dependency counts and root sets for executeParallel
// once at compile time, excluding leaf data nodes (constants, parameters, captured values) that
// can be populated directly without traversing readyQueue or waking branch executors.
func (fe *FunctionExecutable) initParallelPlan() {
	for _, nodeIdx := range fe.Schedule {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		node := fe.Function.Nodes[nodeIdx]
		if node.OpType == compute.OpTypeConstant {
			fe.parallelConstantNodes = append(fe.parallelConstantNodes, nodeIdx)
			continue
		}
		if node.OpType == compute.OpTypeParameter || node.OpType == compute.OpTypeCapturedValue {
			continue
		}
		fe.parallelExpected++
		var depCount int32
		for _, in := range node.Inputs {
			if !isPreResolvedLeafNode(in) {
				depCount++
			}
		}
		for _, closureCaptures := range node.CapturedInputs {
			for _, in := range closureCaptures {
				if !isPreResolvedLeafNode(in) {
					depCount++
				}
			}
		}
		fe.parallelActiveNodes = append(fe.parallelActiveNodes, nodeIdx)
		fe.parallelActiveDepCounts = append(fe.parallelActiveDepCounts, depCount)
		if depCount == 0 {
			fe.parallelInitialReady = append(fe.parallelInitialReady, nodeIdx)
		}
	}
	fe.worthParallelExecution = fe.computeWorthParallelExecution()
}

// tinyParallelOpMaxElements is the maximum static element count (for both output and inputs)
// below which a simple non-heavy op is considered too cheap to justify waking an inter-op
// parallel branch executor goroutine (e.g., a loop counter increment `i += 1`).
const tinyParallelOpMaxElements = 64

func isTinyInterOpNode(node *Node) bool {
	if node == nil || node.IsMultiOutputs() || node.CustomExecutor != nil {
		return false
	}
	if NodeClosureExecutors[node.OpType] != nil {
		return false
	}
	switch node.OpType {
	case compute.OpTypeCall,
		compute.OpTypeDotGeneral,
		compute.OpTypeConvGeneral,
		compute.OpTypeFFT,
		compute.OpTypeFusedDense,
		compute.OpTypeFusedDenseVJP,
		compute.OpTypeFusedQuantizedDense,
		compute.OpTypeFusedQuantizedDenseVJP,
		compute.OpTypeFusedAttentionQKVProjection,
		compute.OpTypeFusedScaledDotProductAttention,
		compute.OpTypeFusedScaledDotProductAttentionVJP,
		compute.OpTypeFusedLinearAttention,
		compute.OpTypeFusedLayerNorm,
		compute.OpTypeFusedLayerNormVJP,
		compute.OpTypeFusedSoftmax,
		compute.OpTypeFusedTopK,
		compute.OpTypeFusedRoPE:
		return false
	}
	if !node.Shape.Ok() || node.Shape.IsDynamic() || node.Shape.Size() > tinyParallelOpMaxElements {
		return false
	}
	for _, in := range node.Inputs {
		if in == nil || !in.Shape.Ok() || in.Shape.IsDynamic() || in.Shape.Size() > tinyParallelOpMaxElements {
			return false
		}
	}
	return true
}

// computeWorthParallelExecution reports whether this function has at least two potentially
// concurrent branches containing non-trivial work (worth paying executeParallel's channel
// and worker-dispatch overhead). Linear chains, single-op closures (like `i < limit`), and
// loops where the only extra branch is a tiny scalar op (like `i += 1`) return false and run
// on the zero-overhead sequential path when OpsExecutionDynamic is active.
func (fe *FunctionExecutable) computeWorthParallelExecution() bool {
	if len(fe.parallelActiveNodes) <= 1 {
		return false
	}

	// Bottom-up pass in reverse schedule order: mark nodes that are non-trivial or can reach
	// a non-trivial dependent node.
	hasNontrivial := make([]bool, fe.NumNodesToProcess)
	for i := len(fe.Schedule) - 1; i >= 0; i-- {
		nodeIdx := fe.Schedule[i]
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		node := fe.Function.Nodes[nodeIdx]
		if node == nil || isPreResolvedLeafNode(node) {
			continue
		}
		if !node.IsNodeSelectOutput && !isTinyInterOpNode(node) {
			hasNontrivial[nodeIdx] = true
			continue
		}
		if node.IsMultiOutputs() {
			for _, outNode := range node.MultiOutputsNodes {
				if outNode.Index < fe.NumNodesToProcess && hasNontrivial[outNode.Index] {
					hasNontrivial[nodeIdx] = true
					break
				}
			}
			if hasNontrivial[nodeIdx] {
				continue
			}
		}
		for _, depIdx := range fe.Dependents[nodeIdx] {
			if hasNontrivial[depIdx] {
				hasNontrivial[nodeIdx] = true
				break
			}
		}
	}

	// Parallel if >= 2 independent initial ready roots lead to non-trivial work.
	nontrivialRoots := 0
	for _, rootIdx := range fe.parallelInitialReady {
		if hasNontrivial[rootIdx] {
			nontrivialRoots++
			if nontrivialRoots >= 2 {
				return true
			}
		}
	}

	// Or if any active node (or multi-output sub-node) fans out to >= 2 non-trivial dependents.
	for _, nodeIdx := range fe.parallelActiveNodes {
		node := fe.Function.Nodes[nodeIdx]
		if node.IsMultiOutputs() {
			nontrivialDeps := 0
			for _, outNode := range node.MultiOutputsNodes {
				if outNode.Index >= fe.NumNodesToProcess || fe.NumUses[outNode.Index] == 0 {
					continue
				}
				for _, depIdx := range fe.Dependents[outNode.Index] {
					if hasNontrivial[depIdx] {
						nontrivialDeps++
						if nontrivialDeps >= 2 {
							return true
						}
					}
				}
			}
		} else {
			nontrivialDeps := 0
			for _, depIdx := range fe.Dependents[nodeIdx] {
				if hasNontrivial[depIdx] {
					nontrivialDeps++
					if nontrivialDeps >= 2 {
						return true
					}
				}
			}
		}
	}

	return false
}

// nodeCompleted records completion of nodeIdx and its sub-outputs (for multi-output ops),
// updates dependencies of dependent nodes, enqueues newly ready nodes, and checks if execution is done.
// If a dependent node becomes ready and localContinuation is not nil and currently -1,
// it sets *localContinuation to the first ready dependent so the caller executor can immediately
// continue executing it locally without routing through the channel. Any additional ready
// dependents (when a graph branches) are enqueued to readyQueue and spawned as on-demand
// inter-op tasks via spawnBranchExecutorFn.
//
// Dependency tracking and local continuations are lock-free; readyQueue sends
// use readyMu so they cannot race with stopExecutionFn closing the channel. The
// function operates in three phases:
//  1. Atomic dependency decrements — uses atomic.Int32.Add(-1) on remainingDeps to determine
//     which dependent nodes have all their inputs satisfied (newReady).
//  2. Dispatch ready nodes — sets localContinuation for the first ready node and sends any
//     additional ready nodes to readyQueue (spawning an on-demand branch executor).
//     This MUST happen before phase 3, which may close the channel.
//  3. Atomic completion count — increments the completed counter atomically. If the total
//     reaches expected, calls stopExecutionFn to close readyQueue and signal termination.
//
// Memory ordering: the atomic Add on remainingDeps provides happens-before edges that guarantee
// result writes from producer goroutines are visible to consumer goroutines (per Go's memory model).
func (fe *FunctionExecutable) nodeCompleted(execBuf *funcExecBuffers, nodeIdx int,
	completed *atomic.Int32, expected int32, stopExecutionFn func(), spawnBranchExecutorFn func(),
	localContinuation *int, spec *ShapeSpecialization) {
	node := fe.Function.Nodes[nodeIdx]
	if spec != nil {
		node = spec.resolvedNodes[nodeIdx]
	}

	// Phase 1: Lock-free dependency tracking using atomic decrements.
	// Collect dependent nodes whose remaining dependency count has reached zero.
	var newReadyBuf [8]int
	newReady := newReadyBuf[:0]
	if node.IsMultiOutputs() {
		// Handle multi-output nodes: update dependents of each output.
		for _, outputNode := range node.MultiOutputsNodes {
			outputIdx := outputNode.Index
			if outputIdx >= fe.NumNodesToProcess || fe.NumUses[outputIdx] == 0 {
				continue
			}
			for _, depIdx := range fe.Dependents[outputIdx] {
				if execBuf.remainingDeps[depIdx].Add(-1) == 0 {
					newReady = append(newReady, depIdx)
				}
			}
		}
	} else {
		// Single output node.
		for _, depIdx := range fe.Dependents[nodeIdx] {
			if execBuf.remainingDeps[depIdx].Add(-1) == 0 {
				newReady = append(newReady, depIdx)
			}
		}
	}

	// Phase 2: Dispatch ready nodes. Local continuations do not use readyQueue,
	// so only additional ready nodes need the channel lock.
	var queuedBuf [8]int
	queued := queuedBuf[:0]
	for _, depIdx := range newReady {
		if localContinuation != nil && *localContinuation == -1 {
			*localContinuation = depIdx
		} else {
			queued = append(queued, depIdx)
		}
	}
	if len(queued) > 0 {
		execBuf.readyMu.RLock()
		if execBuf.readyClosed {
			execBuf.readyMu.RUnlock()
			return
		}
		for _, depIdx := range queued {
			execBuf.readyQueue <- depIdx
			if spawnBranchExecutorFn != nil {
				spawnBranchExecutorFn()
			}
		}
		execBuf.readyMu.RUnlock()
	}

	// Phase 3: Atomic completion tracking.
	// Compute total increment: 1 for the executed node itself, plus 1 for each
	// active multi-output sub-node (which are "completed" by their parent).
	increment := int32(1)
	if node.IsMultiOutputs() {
		for _, outputNode := range node.MultiOutputsNodes {
			if outputNode.Index < fe.NumNodesToProcess && fe.NumUses[outputNode.Index] > 0 {
				increment++
			}
		}
	}
	if completed.Add(increment) >= expected {
		stopExecutionFn()
	}
}

// runExecutor loops executing nodes until the readyQueue is closed (for the main caller)
// or empty (for on-demand branch executors), or an error occurs.
// When executing a node unlocks another node, it preferentially continues executing it
// locally without routing through the channel.
func (fe *FunctionExecutable) runExecutor(backend *Backend, execBuf *funcExecBuffers, spec *ShapeSpecialization,
	completed *atomic.Int32, expected int32, stopExecutionFn func(), spawnBranchExecutorFn func(),
	appendErrorFn func(error), isBranchWorker bool) {
	var (
		opInputBuffers []*Buffer
		opInputsOwned  []bool
	)
	if !isBranchWorker {
		opInputBuffers = execBuf.opInputBuffers
		opInputsOwned = execBuf.opInputsOwned
	} else if fe.MaxInputs > 0 {
		opInputBuffers = make([]*Buffer, fe.MaxInputs)
		opInputsOwned = make([]bool, fe.MaxInputs)
	}
	currNode := -1
	var trackID int32 = 1
	if isBranchWorker && execBuf.profSession != nil {
		trackID = execBuf.profTrackGen.Add(1)
	}

	for {
		if currNode == -1 {
			var ok bool
			if isBranchWorker {
				// On-demand branch workers never block passively on an empty readyQueue:
				// once their branch finishes or merges and no ready nodes remain in the queue,
				// they return immediately to the scheduler pool.
				select {
				case currNode, ok = <-execBuf.readyQueue:
				default:
					return
				}
			} else {
				currNode, ok = <-execBuf.readyQueue
			}
			if !ok {
				// readyQueue closed: computation completed or errored out.
				return
			}
		}

		nodeIdx := currNode
		currNode = -1

		node := fe.Function.Nodes[nodeIdx]
		if spec != nil {
			node = spec.resolvedNodes[nodeIdx]
		}

		var execErr error
		if execBuf.results[nodeIdx] == nil && fe.NumUses[nodeIdx] > 0 {
			execErr = fe.executeNode(backend, node, execBuf, spec, opInputBuffers, opInputsOwned, trackID)
		}

		if execErr != nil {
			appendErrorFn(execErr)
			return
		}

		// Update dependents. If currNode is still -1, nodeCompleted will set it if a dependent is ready.
		fe.nodeCompleted(execBuf, nodeIdx, completed, expected, stopExecutionFn, spawnBranchExecutorFn, &currNode, spec)
	}
}

// executeParallel executes nodes concurrently across on-demand inter-op worker executors.
// When an executor finishes a node and only one dependent becomes ready, it continues executing it
// directly on the same goroutine (preserving CPU cache locality), only pushing to the ready channel
// and submitting an on-demand inter-op task when branching causes multiple nodes to become ready simultaneously.
func (fe *FunctionExecutable) executeParallel(backend *Backend, execBuf *funcExecBuffers, spec *ShapeSpecialization, profSetupStartNs int64) error {
	// Pre-populate all live constant nodes inline (parameters and captured values are already
	// populated in Execute) so leaf data nodes never traverse readyQueue or wake branch workers.
	for _, constIdx := range fe.parallelConstantNodes {
		execBuf.owned[constIdx] = false
		execBuf.results[constIdx] = fe.Function.Nodes[constIdx].Data.(*ConstantData).Buffer()
	}

	expected := fe.parallelExpected
	if expected == 0 {
		return nil
	}

	var (
		collectErrors   []error
		errMu           sync.Mutex
		wg              sync.WaitGroup
		completed       atomic.Int32
		activeExecutors atomic.Int32
		stopExecutionFn func()
	)

	execBuf.readyQueue = make(chan int, int(expected)+10)

	stopExecutionFn = sync.OnceFunc(func() {
		execBuf.readyMu.Lock()
		execBuf.readyClosed = true
		close(execBuf.readyQueue)
		execBuf.readyMu.Unlock()
	})

	appendErrorFn := func(err error) {
		errMu.Lock()
		collectErrors = append(collectErrors, err)
		errMu.Unlock()
		stopExecutionFn()
	}

	// Initialize remaining dependency counts from the precomputed compile-time plan.
	for i, nodeIdx := range fe.parallelActiveNodes {
		execBuf.remainingDeps[nodeIdx].Store(fe.parallelActiveDepCounts[i])
	}

	// Determine maximum number of concurrent inter-op executor goroutines:
	// Use backend.NumExecutors, but cap it at EffectiveParallelism and at least 1.
	maxExecutors := backend.NumExecutors
	if maxExecutors <= 0 {
		maxExecutors = DefaultNumExecutors
	}
	if backend.Scheduler != nil {
		maxExecutors = min(maxExecutors, backend.Scheduler.EffectiveParallelism())
	}
	maxExecutors = max(maxExecutors, 1)

	// The caller goroutine counts as 1 active executor.
	activeExecutors.Store(1)

	var spawnBranchExecutorFn func()
	spawnBranchExecutorFn = func() {
		if backend.Scheduler == nil || !backend.Scheduler.IsEnabled() {
			return
		}
		for {
			curr := activeExecutors.Load()
			if int(curr) >= maxExecutors {
				return
			}
			if activeExecutors.CompareAndSwap(curr, curr+1) {
				break
			}
		}
		wg.Add(1)
		submitted := backend.Scheduler.SubmitInterOp(func() {
			defer func() {
				activeExecutors.Add(-1)
				wg.Done()
			}()
			fe.runExecutor(backend, execBuf, spec, &completed, expected, stopExecutionFn, spawnBranchExecutorFn, appendErrorFn, true)
		})
		if !submitted {
			activeExecutors.Add(-1)
			wg.Done()
		}
	}

	// Enqueue initial ready compute roots and spawn branch executors only if multiple real roots exist.
	for i, nodeIdx := range fe.parallelInitialReady {
		execBuf.readyQueue <- nodeIdx
		if i > 0 {
			spawnBranchExecutorFn()
		}
	}

	if execBuf.profSession != nil && execBuf.profSession.Config().TimelineLevel >= profile.TimelineOps {
		execBuf.profSession.RecordHostSpan(1, "gobackend.Setup", "runtime", profSetupStartNs, execBuf.profSession.NowNs()-profSetupStartNs)
	}

	// Run the current caller goroutine as the primary executor.
	fe.runExecutor(backend, execBuf, spec, &completed, expected, stopExecutionFn, spawnBranchExecutorFn, appendErrorFn, false)

	// Wait for all background branch executors to finish.
	wg.Wait()
	execBuf.readyQueue = nil

	if len(collectErrors) > 0 {
		return collectErrors[0]
	}
	return nil
}

// executeNode executes a single node and stores its result.
func (fe *FunctionExecutable) executeNode(backend *Backend, node *Node, execBuf *funcExecBuffers, spec *ShapeSpecialization,
	opInputBuffers []*Buffer, opInputsOwned []bool, trackID int32) error {
	nodeIdx := node.Index

	// Handle constants specially
	if node.OpType == compute.OpTypeConstant {
		execBuf.owned[nodeIdx] = false
		execBuf.results[nodeIdx] = node.Data.(*ConstantData).Buffer()
		return nil
	}

	// Skip intermediate nodes in a constant transformation sub-graph once their downstream
	// cached constant form has been populated.
	if fe.skipIfCachedConstant != nil {
		if cd := fe.skipIfCachedConstant[nodeIdx]; cd != nil && cd.CachedForm() != nil {
			execBuf.owned[nodeIdx] = false
			execBuf.results[nodeIdx] = nil
			return nil
		}
	}

	// General folded-constant cache: either skip an interior node whose downstream frontier(s) are
	// already cached, or return the cached result directly on a frontier cache hit.
	if fe.foldedConstants != nil {
		if frontierIdx := fe.skipIfFoldedFrontier[nodeIdx]; frontierIdx != -1 {
			if (frontierIdx >= 0 && fe.foldedConstants[frontierIdx].Load() != nil) ||
				(frontierIdx == foldedSkipAllReady && fe.foldedFrontiersFilled.Load() == fe.foldedFrontiersTotal) {
				fe.releaseSkippedNodeInputs(backend, node, execBuf)
				execBuf.owned[nodeIdx] = false
				execBuf.results[nodeIdx] = nil
				return nil
			}
		}
		if fe.isFoldedFrontier[nodeIdx] {
			if cached := fe.foldedConstants[nodeIdx].Load(); cached != nil {
				fe.releaseSkippedNodeInputs(backend, node, execBuf)
				execBuf.owned[nodeIdx] = false
				execBuf.results[nodeIdx] = cached
				return nil
			}
		}
	}

	// Note: OpTypeParameter and OpTypeCapturedValue nodes have their results
	// set up in Execute() and should never reach executeNode.
	// We don't check for them here for performance (this is the inner execution loop).

	var profTimer opProfileTimer
	if isOpProfileEnabled {
		profTimer = startOpProfile(execBuf.opsExecutionType)
	}

	// Optional compute/profile instrumentation (single nil check on hot path when inactive).
	profSess := execBuf.profSession
	var (
		profHandle          *profile.ExecHandle
		profStartWall       time.Time
		profStartNs         int64
		profStartOSCPU      time.Duration
		profHelperCPUNs     atomic.Int64
		profPrevWaveHook    *scheduler.WaveProfileHook
		profWaveHookActive  bool
		profLabelsActive    bool
		profClosureWallBase int64
		profClosureCPUBase  int64
		profHasClosure      bool
	)
	if profSess != nil {
		profHandle = execBuf.profHandle
		profCfg := profSess.Config()
		profStartWall = time.Now()
		if profCfg.TimelineLevel >= profile.TimelineOps {
			profStartNs = profSess.NowNs()
		}
		if profCfg.WithOSCPUTime && execBuf.opsExecutionType == OpsExecutionSequential {
			profStartOSCPU = support.CPUTime()
		}
		var labelCtx context.Context
		if profCfg.CollectGoCPU && profHandle != nil {
			labelCtx = profHandle.LabelContext(nodeIdx)
			if labelCtx != nil {
				pprof.SetGoroutineLabels(labelCtx)
				profLabelsActive = true
				defer pprof.SetGoroutineLabels(context.Background())
			}
		}
		if backend.Scheduler != nil && (profCfg.CollectOps || profCfg.CollectGoCPU || profCfg.TimelineLevel >= profile.TimelineIntraOp) {
			hook := &scheduler.WaveProfileHook{
				LabelCtx:    labelCtx,
				WorkerCPUNs: &profHelperCPUNs,
			}
			if profCfg.TimelineLevel >= profile.TimelineOps {
				hook.NowNs = profSess.NowNs
				hook.OnConcurrency = profSess.RecordConcurrencyCounter
			}
			if profCfg.TimelineLevel >= profile.TimelineIntraOp && profHandle != nil {
				localIdx := nodeIdx
				hook.OnHelperSpan = func(workerID int32, startNs, durNs int64) {
					profHandle.RecordTimelineIntraOp(localIdx, workerID, startNs, durNs)
				}
			}
			profPrevWaveHook = backend.Scheduler.SetWaveProfileHook(hook)
			profWaveHookActive = true
			defer func() {
				if profWaveHookActive {
					backend.Scheduler.SetWaveProfileHook(profPrevWaveHook)
				}
			}()
		}
		if NodeClosureExecutors[node.OpType] != nil {
			profHasClosure = true
			profClosureWallBase = backend.closureWallAccum.Load()
			profClosureCPUBase = backend.closureCPUAccum.Load()
		}
	}

	// Prepare inputs
	numInputs := len(node.Inputs)
	var (
		inputBuffers []*Buffer
		inputsOwned  []bool
	)
	if len(opInputBuffers) >= numInputs {
		inputBuffers = opInputBuffers[:numInputs]
		inputsOwned = opInputsOwned[:numInputs]
	} else {
		inputBuffers = make([]*Buffer, numInputs)
		inputsOwned = make([]bool, numInputs)
	}

	// Gather inputs. In parallel mode, we do NOT hold a lock here - the dependency
	// tracking ensures inputs are ready. The lock is only used in cleanup.
	for i, input := range node.Inputs {
		inputIdx := input.Index
		inputBuffers[i] = execBuf.results[inputIdx]
		if inputBuffers[i] == nil {
			if cacher, ok := node.Data.(ConstantCacheNodeData); ok && cacher.IsInputCached(i) {
				inputsOwned[i] = false
				continue
			}
			return errors.Errorf("input %d for node %s not computed yet", i, node.OpType)
		}
		if !inputBuffers[i].InUse {
			return errors.Errorf("input %d for node %s has been released already!?", i, node.OpType)
		}
		// Only "own" the input if this is the last use of it.
		// The atomic Load is safe for concurrent access - if we miss ownership,
		// the buffer just won't be reused in-place. The important thing
		// is we don't free the buffer until all users have finished (handled in cleanup).
		inputsOwned[i] = execBuf.owned[inputIdx] &&
			!inputBuffers[i].IsView() &&
			!inputBuffers[i].HasLiveViews() &&
			fe.NumUses[inputIdx]-int(execBuf.numUsed[inputIdx].Load()) == 1
	}

	specializedNode, specErr := specializeNode(backend, node, inputBuffers, spec)
	if specErr != nil {
		return errors.Wrapf(specErr, "specializing node shape for %s", node.OpType)
	}

	node = specializedNode
	// Check for zero-size shape-dependency nodes and closure executors first.
	closureExecutor := NodeClosureExecutors[node.OpType]
	switch {
	case node.IsZeroSizeShapeOnly:
		result, err := backend.GetBuffer(node.Shape)
		if err != nil {
			return err
		}
		execBuf.results[nodeIdx] = result
		execBuf.owned[nodeIdx] = true

	case node.CustomExecutor != nil:
		result, err := node.CustomExecutor(backend, node, inputBuffers, inputsOwned)
		if err != nil {
			return errors.WithMessagef(err, "executing %s", node.OpType)
		}
		if klog.V(1).Enabled() {
			if err := result.Check(); err != nil {
				klog.Errorf("executing %s: output buffer %p: %v", node.OpType, result, err)
			}
		}
		execBuf.results[nodeIdx] = result
		execBuf.owned[nodeIdx] = true

	case closureExecutor != nil:
		var parentBindings shapes.AxisBindings
		if spec != nil {
			parentBindings = spec.bindings
		}
		// Build []ClosureInputs from node.capturedInputs (already grouped per closure).
		closureInputs := make([]ClosureInputs, len(node.CapturedInputs))
		for closureIdx, closureCaptures := range node.CapturedInputs {
			closureInputs[closureIdx] = ClosureInputs{
				Buffers:        make([]*Buffer, len(closureCaptures)),
				Owned:          make([]bool, len(closureCaptures)),
				ParentBindings: parentBindings,
			}
			for i, capturedNode := range closureCaptures {
				capturedIdx := capturedNode.Index
				closureInputs[closureIdx].Buffers[i] = execBuf.results[capturedIdx]
				if closureInputs[closureIdx].Buffers[i] == nil {
					return errors.Errorf("captured input %d for closure %d of node %s not computed yet",
						i, closureIdx, node.OpType)
				}
				// Only "own" the captured input if this is the last use of it.
				closureInputs[closureIdx].Owned[i] = execBuf.owned[capturedIdx] &&
					!closureInputs[closureIdx].Buffers[i].IsView() &&
					!closureInputs[closureIdx].Buffers[i].HasLiveViews() &&
					fe.NumUses[capturedIdx]-int(execBuf.numUsed[capturedIdx].Load()) == 1
			}
		}

		outputBuffers, err := closureExecutor(backend, node, inputBuffers, inputsOwned, closureInputs)
		if err != nil {
			return errors.WithMessagef(err, "executing closure op %s", node.OpType)
		}
		if klog.V(1).Enabled() {
			for _, outputBuf := range outputBuffers {
				if err := outputBuf.Check(); err != nil {
					klog.Errorf("executing closure op %s: output buffer %p: %v", node.OpType, outputBuf, err)
				}
			}
		}

		// Check if any captured inputs were consumed (set to nil by the executor).
		// If so, mark execBuf.results as nil to indicate they're no longer available.
		for closureIdx, closureCaptures := range node.CapturedInputs {
			for i, capturedNode := range closureCaptures {
				if closureInputs[closureIdx].Buffers[i] == nil {
					execBuf.results[capturedNode.Index] = nil
				}
			}
		}

		// Write outputs to execBuf (closure ops are always multi-output style), or free those no longer
		// needed.
		for outputIdx, outputBuf := range outputBuffers {
			outputNode := node.MultiOutputsNodes[outputIdx]
			outputNodeIdx := outputNode.Index
			if outputNodeIdx >= fe.NumNodesToProcess || fe.NumUses[outputNodeIdx] == 0 {
				backend.PutBuffer(outputBuf)
				continue
			}
			execBuf.results[outputNodeIdx] = outputBuf
			execBuf.owned[outputNodeIdx] = true
		}

	case node.IsMultiOutputs():
		// Execute the node
		multiExecutor := MultiOutputsNodeExecutors[node.OpType]
		if multiExecutor == nil {
			return errors.Errorf("no multi-output executor for op %s", node.OpType)
		}

		outputBuffers, err := multiExecutor(backend, node, inputBuffers, inputsOwned)
		if err != nil {
			return errors.WithMessagef(err, "executing multi-output %s", node.OpType)
		}
		if klog.V(1).Enabled() {
			for _, outputBuf := range outputBuffers {
				if err := outputBuf.Check(); err != nil {
					klog.Errorf("executing multi-output %s: output buffer %p: %v", node.OpType, outputBuf, err)
				}
			}
		}

		// Write outputs to execBuf (multi-output ops are always multi-output style), or free those no longer
		// needed.
		for outputIdx, outputBuf := range outputBuffers {
			outputNode := node.MultiOutputsNodes[outputIdx]
			outputNodeIdx := outputNode.Index
			if outputNodeIdx >= fe.NumNodesToProcess || fe.NumUses[outputNodeIdx] == 0 {
				// Output of node is not used by any other node, we can immediately release it.
				backend.PutBuffer(outputBuf)
				continue
			}
			execBuf.results[outputNodeIdx] = outputBuf
			execBuf.owned[outputNodeIdx] = true
		}

	default:
		// Single output node:
		executors := nodeExecutors[node.OpType]
		if len(executors) == 0 {
			return errors.Errorf("no executor for op %s", node.OpType)
		}

		var result *Buffer
		var err error

		// Fast path: cached winning executor index (1-based: idx+1).
		cachedIdx := int(node.cachedExecutorIdx.Load())
		if cachedIdx > 0 {
			result, err = executors[cachedIdx-1].executor(backend, node, inputBuffers, inputsOwned)
			if err == ErrFallback {
				node.cachedExecutorIdx.Store(0)
				cachedIdx = 0
			}
		}
		if cachedIdx == 0 {
			for i, entry := range executors {
				result, err = entry.executor(backend, node, inputBuffers, inputsOwned)
				if err == ErrFallback {
					continue
				}
				if err == nil {
					// Cache executor in case of success.
					node.cachedExecutorIdx.Store(int32(i + 1))
				}
				break
			}
		}
		if err != nil {
			return errors.WithMessagef(err, "executing %s", node.OpType)
		}
		if klog.V(1).Enabled() {
			if err := result.Check(); err != nil {
				klog.Errorf("executing single output %s: output buffer %p: %v", node.OpType, result, err)
			}
		}

		// Write result to execBuf (single output node), or cache if this is a folded constant frontier.
		execBuf.results[nodeIdx] = result
		execBuf.owned[nodeIdx] = true
		if fe.foldedConstants != nil && fe.isFoldedFrontier[nodeIdx] && !backend.NoOps {
			cacheBuf := result
			cloned := false
			if result.IsView() || result.HasLiveViews() || result.isArenaBacked() {
				var cloneErr error
				cacheBuf, cloneErr = backend.cloneBufferOffArena(result)
				if cloneErr == nil {
					cloned = true
				} else {
					cacheBuf = nil
				}
			}
			if cacheBuf != nil {
				if fe.foldedConstants[nodeIdx].CompareAndSwap(nil, cacheBuf) {
					fe.foldedFrontiersFilled.Add(1)
					if cloned {
						backend.PutBuffer(result)
						execBuf.results[nodeIdx] = cacheBuf
					}
					execBuf.owned[nodeIdx] = false
				} else {
					winner := fe.foldedConstants[nodeIdx].Load()
					if cloned {
						backend.PutBuffer(cacheBuf)
					}
					backend.PutBuffer(result)
					execBuf.results[nodeIdx] = winner
					execBuf.owned[nodeIdx] = false
				}
			}
		}
	}

	// Update usage counts and free unused buffers.
	// In parallel mode, this is safe without locks:
	//   - numUsed is atomic; only the goroutine whose Add() returns NumUses will free the buffer.
	//   - results[inputIdx] is set to nil only by the last consumer, after all readers have
	//     already copied the pointer into their local inputBuffers.
	for i, input := range node.Inputs {
		inputIdx := input.Index
		if inputBuffers[i] == nil {
			// Input buffer is nil, means it has been consumed by the operation.
			// Mark this input as used and indicate the result is no longer available.
			execBuf.numUsed[inputIdx].Add(1)
			execBuf.results[inputIdx] = nil
			continue
		}
		if !inputBuffers[i].InUse {
			// Sanity check: must be done BEFORE numUsed.Add below. After the Add,
			// another goroutine could become the last consumer and PutBuffer (setting
			// InUse=false), causing a data race on this field.
			return errors.Errorf("input #%d for node %s has been released, but not marked as consumed!?",
				i, node.OpType)
		}
		newCount := execBuf.numUsed[inputIdx].Add(1) // Mark this input as used.
		if int(newCount) == fe.NumUses[inputIdx] {
			if execBuf.owned[inputIdx] {
				// Check if it is reused as one of the outputs -- common for in-place operations, like in exec_binary.go.
				// The contract is that if the input is reused, the operator must set the input buffer to nil in the input slice.
				// If we find the input buffer reused as an output but it is not nil here, it is a bug in the operator implementation.
				if node.IsMultiOutputs() {
					for outIdx, outputNode := range node.MultiOutputsNodes {
						if outputNode.Index < fe.NumNodesToProcess && execBuf.results[outputNode.Index] == inputBuffers[i] {
							return errors.Errorf("op %s (output %d) reused input %d as output but didn't set input to nil in buffer slice", node.OpType, outIdx, i)
						}
					}
				} else if execBuf.results[nodeIdx] == inputBuffers[i] {
					return errors.Errorf("op %s reused input %d as output but didn't set input to nil in buffer slice",
						node.OpType, i)
				}

				// Release the input buffer - all users have finished.
				if profSess != nil && profSess.Config().TimelineLevel >= profile.TimelineOps {
					execBuf.profLiveBytes.Add(-inputBuffers[i].RawShape.ByteSize())
				}
				backend.PutBuffer(inputBuffers[i])
			}
			execBuf.results[inputIdx] = nil
		}
	}
	// Also update usage counts for captured inputs.
	// These are treated as additional inputs for lifetime tracking.
	for _, closureCaptures := range node.CapturedInputs {
		for _, capturedInput := range closureCaptures {
			capturedIdx := capturedInput.Index
			newCount := execBuf.numUsed[capturedIdx].Add(1)
			if int(newCount) != fe.NumUses[capturedIdx] {
				// Not the last use: the last user may be concurrently releasing execBuf.results[capturedIdx].
				continue
			}
			capturedBuf := execBuf.results[capturedIdx]
			if capturedBuf == nil {
				continue
			}
			if execBuf.owned[capturedIdx] {
				// Release the captured buffer - all uses have finished.
				backend.PutBuffer(capturedBuf)
				execBuf.results[capturedIdx] = nil
			}
		}
	}
	clear(inputBuffers)
	if execBuf.opsExecutionType == OpsExecutionSequential {
		// For sequential execution, we store the input buffers and ownership slices
		// to save an allocation for these slices the next time it is executed.
		execBuf.opInputBuffers = inputBuffers
		execBuf.opInputsOwned = inputsOwned
	}
	if backend.ConstantArenaGCThresholdBytes > 0 && backend.constantArena != nil &&
		backend.constantArena.releasedDonatedBytes.Load() >= backend.ConstantArenaGCThresholdBytes {
		backend.constantArena.reclaimReleasedDonatedBytes(
			backend.ConstantArenaGCThresholdBytes,
			backend.NumLiveExecutions.Load(),
		)
	}
	if isOpProfileEnabled {
		fe.recordOpProfileNode(node, execBuf.opsExecutionType, profTimer)
	}
	if profSess != nil && profHandle != nil {
		if profWaveHookActive {
			backend.Scheduler.SetWaveProfileHook(profPrevWaveHook)
			profWaveHookActive = false
		}
		_ = profLabelsActive
		wallNs := time.Since(profStartWall).Nanoseconds()
		workerCPUNs := wallNs + profHelperCPUNs.Load()
		var osCPUNs int64
		if profSess.Config().WithOSCPUTime && execBuf.opsExecutionType == OpsExecutionSequential {
			osCPUNs = (support.CPUTime() - profStartOSCPU).Nanoseconds()
		}

		// Compute output bytes from produced result buffer(s).
		var outBytes int64
		if node.IsMultiOutputs() {
			for _, outNode := range node.MultiOutputsNodes {
				if outNode.Index < fe.NumNodesToProcess {
					if outBuf := execBuf.results[outNode.Index]; outBuf != nil {
						outBytes += outBuf.RawShape.ByteSize()
					}
				}
			}
		} else if outBuf := execBuf.results[nodeIdx]; outBuf != nil {
			outBytes = outBuf.RawShape.ByteSize()
		}

		if profHasClosure {
			childWall := backend.closureWallAccum.Load() - profClosureWallBase
			childCPU := backend.closureCPUAccum.Load() - profClosureCPUBase
			if childWall > 0 || childCPU > 0 {
				profHandle.RecordClosureChildTime(nodeIdx, childWall, childCPU)
			}
			// Add this closure-calling node's own self-time if we ourselves are nested.
			if execBuf.profIsNested {
				selfW := max(wallNs-childWall, 0)
				selfC := max(workerCPUNs-childCPU, 0)
				backend.closureWallAccum.Add(selfW)
				backend.closureCPUAccum.Add(selfC)
			}
		} else if execBuf.profIsNested {
			backend.closureWallAccum.Add(wallNs)
			backend.closureCPUAccum.Add(workerCPUNs)
		}

		profHandle.RecordOp(nodeIdx, wallNs, workerCPUNs, osCPUNs, outBytes)
		if profSess.Config().TimelineLevel >= profile.TimelineOps {
			profHandle.RecordTimelineOp(nodeIdx, trackID, profStartNs, wallNs, outBytes)
			if outBytes > 0 {
				live := execBuf.profLiveBytes.Add(outBytes)
				if live < 0 {
					live = 0
				}
				profSess.RecordMemoryCounter(profSess.NowNs(), live)
			}
		}
	}
	return nil
}

// EstimatedTemporaryMemory estimates the memory used for the function if executed sequentially.
// Returns int64(shapes.DynamicDim) (-1) if any parameter or node in the function has dynamic dimensions,
// since dynamic models cannot have their memory statically estimated at compile time.
//
// It assumes temporary memory is used for every node output (using Shape.ByteSize()),
// and released everytime one node output is no longer needed (its output has been used
// fe.NumUses[nodeIdx] times). It does not actually execute the nodes, just simulates the
// execution to report back the maximum temporary memory live at any time.
func (fe *FunctionExecutable) EstimatedTemporaryMemory() int64 {
	for _, p := range fe.Function.Parameters {
		if p.Shape.IsDynamic() {
			return int64(shapes.DynamicDim)
		}
	}

	var currentMemory int64
	var maxMemory int64
	numUsed := make([]int, fe.NumNodesToProcess)
	computed := make([]bool, fe.NumNodesToProcess)

	// Pre-mark parameters and captured values as computed.
	for _, node := range fe.Function.Parameters {
		if node.Index < fe.NumNodesToProcess {
			computed[node.Index] = true
		}
	}
	for _, node := range fe.Function.CapturedLocalNodes {
		if node.Index < fe.NumNodesToProcess {
			computed[node.Index] = true
		}
	}

	for _, nodeIdx := range fe.Schedule {
		if computed[nodeIdx] {
			continue
		}
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}

		node := fe.Function.Nodes[nodeIdx]

		if node.OpType == compute.OpTypeParameter ||
			node.OpType == compute.OpTypeConstant ||
			node.OpType == compute.OpTypeCapturedValue {
			computed[nodeIdx] = true
			continue
		}

		// Allocate memory for this node's output(s)
		if node.IsMultiOutputs() {
			for _, outputNode := range node.MultiOutputsNodes {
				if outputNode.Index >= fe.NumNodesToProcess || fe.NumUses[outputNode.Index] == 0 {
					continue
				}
				computed[outputNode.Index] = true
				if outputNode.Shape.IsDynamic() {
					return int64(shapes.DynamicDim)
				}
				currentMemory += outputNode.Shape.ByteSize()
			}
		} else {
			computed[nodeIdx] = true
			if node.Shape.IsDynamic() {
				return int64(shapes.DynamicDim)
			}
			currentMemory += node.Shape.ByteSize()
		}

		if currentMemory > maxMemory {
			maxMemory = currentMemory
		}

		// Simulate the release of inputs
		for _, input := range node.Inputs {
			inputIdx := input.Index
			numUsed[inputIdx]++
			if numUsed[inputIdx] == fe.NumUses[inputIdx] {
				inputNode := fe.Function.Nodes[inputIdx]
				if inputNode.OpType != compute.OpTypeParameter &&
					inputNode.OpType != compute.OpTypeConstant &&
					inputNode.OpType != compute.OpTypeCapturedValue &&
					!inputNode.IsMultiOutputs() {
					currentMemory -= inputNode.Shape.ByteSize()
				}
			}
		}

		// Simulate the release of captured inputs
		for _, closureCaptures := range node.CapturedInputs {
			for _, capturedInput := range closureCaptures {
				capturedIdx := capturedInput.Index
				numUsed[capturedIdx]++
				if numUsed[capturedIdx] == fe.NumUses[capturedIdx] {
					capturedNode := fe.Function.Nodes[capturedIdx]
					if capturedNode.OpType != compute.OpTypeParameter &&
						capturedNode.OpType != compute.OpTypeConstant &&
						capturedNode.OpType != compute.OpTypeCapturedValue &&
						!capturedNode.IsMultiOutputs() {
						currentMemory -= capturedNode.Shape.ByteSize()
					}
				}
			}
		}
	}

	return maxMemory
}
