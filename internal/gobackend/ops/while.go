package ops

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func init() {
	gobackend.NodeClosureExecutors[compute.OpTypeWhile] = execWhile
	gobackend.RegisterWhile.Register(While, gobackend.PriorityGeneric)
}

// While executes a loop while a condition is true.
//
// The condition closure takes the current state values and returns a scalar boolean.
// The body closure takes the current state values and returns new state values.
// Both must have the same number of parameters matching the initialState count.
func While(f *gobackend.Function, cond, body compute.Function, initialState ...compute.Value) ([]compute.Value, error) {
	if err := f.CheckValid(); err != nil {
		return nil, err
	}

	if len(initialState) == 0 {
		return nil, errors.Errorf("While: requires at least one initial state value")
	}

	// Validate initial state
	stateNodes, err := f.VerifyAndCastValues("While", initialState...)
	if err != nil {
		return nil, err
	}

	// Validate closures and their parameters
	condFn, err := f.ValidateClosure("While", "cond", cond)
	if err != nil {
		return nil, err
	}
	if err = gobackend.CheckClosureParams("While", "cond", condFn, stateNodes); err != nil {
		return nil, err
	}

	bodyFn, err := f.ValidateClosure("While", "body", body)
	if err != nil {
		return nil, err
	}
	if err := gobackend.CheckClosureParams("While", "body", bodyFn, stateNodes); err != nil {
		return nil, err
	}

	// Verify cond returns a scalar boolean
	if len(condFn.Outputs) != 1 {
		return nil, errors.Errorf("While: cond must return exactly one value, got %d", len(condFn.Outputs))
	}
	if condFn.Outputs[0].Shape.Rank() != 0 || condFn.Outputs[0].Shape.DType != dtypes.Bool {
		return nil, errors.Errorf("While: cond must return a scalar boolean, got %s", condFn.Outputs[0].Shape)
	}

	// Verify body returns same shapes as initialState
	if len(bodyFn.Outputs) != len(stateNodes) {
		return nil, errors.Errorf("While: body must return %d values matching initialState, got %d",
			len(stateNodes), len(bodyFn.Outputs))
	}
	for i, out := range bodyFn.Outputs {
		if !out.Shape.Equal(stateNodes[i].Shape) {
			return nil, errors.Errorf("While: body output %d shape %s must match initialState shape %s",
				i, out.Shape, stateNodes[i].Shape)
		}
	}

	// Create output shapes (same as initial state)
	outputShapes := make([]shapes.Shape, len(stateNodes))
	for i, node := range stateNodes {
		outputShapes[i] = node.Shape.Clone()
	}

	data := &WhileNode{
		Cond:       condFn,
		Body:       bodyFn,
		StateCount: len(stateNodes),
	}

	// Create multi-output node for While with only state values as regular inputs.
	// Captured values are tracked separately via AddNodeCapturedInputs.
	node := f.NewMultiOutputsNode(compute.OpTypeWhile, outputShapes, stateNodes...)
	node.Data = data

	// Add captured values from both closures to node.capturedInputs.
	// Each closure's captures are stored as a separate slice.
	node.AddNodeCapturedInputs(condFn)
	node.AddNodeCapturedInputs(bodyFn)

	return node.MultiOutputValues(), nil
}

// WhileNode holds the compiled data for a While operation.
type WhileNode struct {
	Cond       *gobackend.Function
	Body       *gobackend.Function
	StateCount int // Number of state values

	// FastCond is optionally populated at compile time by the WhileCondOptimization pass
	// for counted-loop condition patterns (`state[c] <cmp> limit` or `LogicalAnd` thereof).
	FastCond *FastWhileCond
}

// WhileLimitKind identifies where a counted-loop bound value comes from.
type WhileLimitKind int

const (
	WhileLimitConstant WhileLimitKind = iota
	WhileLimitCaptured
	WhileLimitCapturedDimSize
)

// FastWhileCond describes a scalar bound comparison `state[StateIdx] <CmpOp> limit`
// extracted from a While loop's condition closure at compile time.
//
// If IsPure is true, the condition closure consists solely of this comparison and
// execWhile evaluates it directly without invoking Cond. Otherwise, Cond is a
// LogicalAnd conjunction containing this comparison, so a false bound check
// short-circuits loop exit without executing the remaining condition ops.
type FastWhileCond struct {
	StateIdx  int
	DType     dtypes.DType
	CmpOp     compute.OpType // Normalized so state[StateIdx] is on the LHS.
	LimitKind WhileLimitKind
	ConstBuf  *gobackend.Buffer
	CapIdx    int
	DimAxis   int
	IsPure    bool
}

type whileScalarVal struct {
	i64 int64
	u64 uint64
	f64 float64
}

// IsSupportedFastWhileDType reports whether dtype is supported by FastWhileCond evaluation.
func IsSupportedFastWhileDType(dtype dtypes.DType) bool {
	switch dtype {
	case dtypes.Int8, dtypes.Int16, dtypes.Int32, dtypes.Int64,
		dtypes.Uint8, dtypes.Uint16, dtypes.Uint32, dtypes.Uint64,
		dtypes.Float32, dtypes.Float64:
		return true
	default:
		return false
	}
}

func readWhileScalar(buf *gobackend.Buffer, dtype dtypes.DType) (whileScalarVal, bool) {
	if buf == nil || buf.Flat == nil {
		return whileScalarVal{}, false
	}
	switch dtype {
	case dtypes.Int8:
		v, ok := buf.Flat.([]int8)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{i64: int64(v[0])}, true
	case dtypes.Int16:
		v, ok := buf.Flat.([]int16)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{i64: int64(v[0])}, true
	case dtypes.Int32:
		v, ok := buf.Flat.([]int32)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{i64: int64(v[0])}, true
	case dtypes.Int64:
		v, ok := buf.Flat.([]int64)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{i64: v[0]}, true
	case dtypes.Uint8:
		v, ok := buf.Flat.([]uint8)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{u64: uint64(v[0])}, true
	case dtypes.Uint16:
		v, ok := buf.Flat.([]uint16)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{u64: uint64(v[0])}, true
	case dtypes.Uint32:
		v, ok := buf.Flat.([]uint32)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{u64: uint64(v[0])}, true
	case dtypes.Uint64:
		v, ok := buf.Flat.([]uint64)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{u64: v[0]}, true
	case dtypes.Float32:
		v, ok := buf.Flat.([]float32)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{f64: float64(v[0])}, true
	case dtypes.Float64:
		v, ok := buf.Flat.([]float64)
		if !ok || len(v) != 1 {
			return whileScalarVal{}, false
		}
		return whileScalarVal{f64: v[0]}, true
	default:
		return whileScalarVal{}, false
	}
}

func resolveFastWhileLimit(fc *FastWhileCond, condCaptured []*gobackend.Buffer) (whileScalarVal, bool) {
	switch fc.LimitKind {
	case WhileLimitConstant:
		return readWhileScalar(fc.ConstBuf, fc.DType)
	case WhileLimitCaptured:
		if fc.CapIdx < 0 || fc.CapIdx >= len(condCaptured) {
			return whileScalarVal{}, false
		}
		return readWhileScalar(condCaptured[fc.CapIdx], fc.DType)
	case WhileLimitCapturedDimSize:
		if fc.CapIdx < 0 || fc.CapIdx >= len(condCaptured) {
			return whileScalarVal{}, false
		}
		capBuf := condCaptured[fc.CapIdx]
		if capBuf == nil || fc.DimAxis >= capBuf.RawShape.Rank() {
			return whileScalarVal{}, false
		}
		dim := capBuf.RawShape.Dimensions[fc.DimAxis]
		switch fc.DType {
		case dtypes.Int8:
			return whileScalarVal{i64: int64(int8(dim))}, true
		case dtypes.Int16:
			return whileScalarVal{i64: int64(int16(dim))}, true
		case dtypes.Int32:
			return whileScalarVal{i64: int64(int32(dim))}, true
		case dtypes.Int64:
			return whileScalarVal{i64: int64(dim)}, true
		case dtypes.Uint8:
			return whileScalarVal{u64: uint64(uint8(dim))}, true
		case dtypes.Uint16:
			return whileScalarVal{u64: uint64(uint16(dim))}, true
		case dtypes.Uint32:
			return whileScalarVal{u64: uint64(uint32(dim))}, true
		case dtypes.Uint64:
			return whileScalarVal{u64: uint64(dim)}, true
		case dtypes.Float32:
			return whileScalarVal{f64: float64(float32(dim))}, true
		case dtypes.Float64:
			return whileScalarVal{f64: float64(dim)}, true
		}
	}
	return whileScalarVal{}, false
}

func evalFastWhileCond(fc *FastWhileCond, stateBuf *gobackend.Buffer, limit whileScalarVal) (bool, bool) {
	val, ok := readWhileScalar(stateBuf, fc.DType)
	if !ok {
		return false, false
	}
	switch fc.DType {
	case dtypes.Int8, dtypes.Int16, dtypes.Int32, dtypes.Int64:
		switch fc.CmpOp {
		case compute.OpTypeLessThan:
			return val.i64 < limit.i64, true
		case compute.OpTypeLessOrEqual:
			return val.i64 <= limit.i64, true
		case compute.OpTypeGreaterThan:
			return val.i64 > limit.i64, true
		case compute.OpTypeGreaterOrEqual:
			return val.i64 >= limit.i64, true
		case compute.OpTypeEqual:
			return val.i64 == limit.i64, true
		case compute.OpTypeNotEqual:
			return val.i64 != limit.i64, true
		}
	case dtypes.Uint8, dtypes.Uint16, dtypes.Uint32, dtypes.Uint64:
		switch fc.CmpOp {
		case compute.OpTypeLessThan:
			return val.u64 < limit.u64, true
		case compute.OpTypeLessOrEqual:
			return val.u64 <= limit.u64, true
		case compute.OpTypeGreaterThan:
			return val.u64 > limit.u64, true
		case compute.OpTypeGreaterOrEqual:
			return val.u64 >= limit.u64, true
		case compute.OpTypeEqual:
			return val.u64 == limit.u64, true
		case compute.OpTypeNotEqual:
			return val.u64 != limit.u64, true
		}
	case dtypes.Float32, dtypes.Float64:
		switch fc.CmpOp {
		case compute.OpTypeLessThan:
			return val.f64 < limit.f64, true
		case compute.OpTypeLessOrEqual:
			return val.f64 <= limit.f64, true
		case compute.OpTypeGreaterThan:
			return val.f64 > limit.f64, true
		case compute.OpTypeGreaterOrEqual:
			return val.f64 >= limit.f64, true
		case compute.OpTypeEqual:
			return val.f64 == limit.f64, true
		case compute.OpTypeNotEqual:
			return val.f64 != limit.f64, true
		}
	}
	return false, false
}

// execWhile executes the While operation by looping until condition returns false.
// Regular inputs: [state values...]
// closureInputs[0] = cond captured values, closureInputs[1] = body captured values.
//
// Note on captured input donation: Captured values are reused across all iterations,
// so we never donate them to the closure calls. The executor handles freeing them.
func execWhile(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, inputsOwned []bool,
	closureInputs []gobackend.ClosureInputs) ([]*gobackend.Buffer, error) {
	data := node.Data.(*WhileNode) //nolint:errcheck
	condFn := data.Cond
	bodyFn := data.Body

	// State values come from regular inputs
	stateCount := data.StateCount
	stateInputs := inputs[:stateCount]
	stateOwned := inputsOwned[:stateCount]

	// Get captured inputs for cond and body
	condCaptured := closureInputs[0].Buffers
	bodyCaptured := closureInputs[1].Buffers

	// Set up state buffers and ownership tracking
	state := make([]*gobackend.Buffer, stateCount)
	copy(state, stateInputs)
	donateState := make([]bool, stateCount)
	donateAll := make([]bool, stateCount)
	for i := range donateAll {
		donateAll[i] = true
	}

	for i := range stateCount {
		if stateOwned[i] {
			stateInputs[i] = nil  // Take ownership of buffer
			donateState[i] = true // Ownership will be transferred to bodyFn
		}
	}

	// Fast path for counted-loop conditions (`state[c] <cmp> limit` or `state[c] <cmp> limit && ...`),
	// populated at compile time by passes.WhileCondOptimization. Skips condFn execution (or
	// short-circuits on loop exit) when profiling/NoOps are inactive.
	var fastCond *FastWhileCond
	var fastLimit whileScalarVal
	if fc := data.FastCond; fc != nil && !backend.NoOps && backend.ActiveProfileSession() == nil {
		if limit, ok := resolveFastWhileLimit(fc, condCaptured); ok {
			fastCond = fc
			fastLimit = limit
		}
	}

	// Loop while condition is true
	for iter := 0; ; iter++ {
		var condResult bool
		evalCondFn := true
		if fastCond != nil {
			if guardOK, ok := evalFastWhileCond(fastCond, state[fastCond.StateIdx], fastLimit); ok {
				if !guardOK {
					condResult = false
					evalCondFn = false
				} else if fastCond.IsPure {
					condResult = true
					evalCondFn = false
				}
			} else {
				fastCond = nil
			}
		}
		if evalCondFn {
			// Evaluate condition - DON'T donate state or captured buffers since we may need them
			condOutputs, err := condFn.Compiled.ExecuteClosure(backend, state, nil, condCaptured, nil, closureInputs[0].ParentBindings)
			if err != nil {
				return nil, errors.WithMessagef(err, "While: evaluating condition at iteration %d", iter)
			}

			// Check condition result
			condResult = condOutputs[0].Flat.([]bool)[0] //nolint:errcheck
			backend.PutBuffer(condOutputs[0])
		}

		if !condResult {
			// Condition is false, exit loop.
			// Return state buffers. Clone any we don't own.
			for i, owned := range donateState {
				if !owned {
					var err error
					state[i], err = backend.CloneBuffer(state[i])
					if err != nil {
						return nil, err
					}
				}
			}
			return state, nil
		}

		// Execute body to get new state
		// DON'T donate captured buffers - they're reused across iterations
		newState, err := bodyFn.Compiled.ExecuteClosure(backend, state, donateState, bodyCaptured, nil, closureInputs[1].ParentBindings)
		// After bodyFn, all donated state is consumed.
		donateState = donateAll // After first iteration, we always own everything

		if err != nil {
			return nil, errors.WithMessagef(err, "While: executing body at iteration %d", iter)
		}

		state = newState
	}
}
