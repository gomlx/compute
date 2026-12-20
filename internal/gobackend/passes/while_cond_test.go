// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func findWhileNode(t *testing.T, fn *gobackend.Function) *ops.WhileNode {
	t.Helper()
	for _, n := range fn.Nodes {
		if n != nil && n.OpType == compute.OpTypeWhile && !n.IsNodeSelectOutput {
			data, ok := n.Data.(*ops.WhileNode)
			if !ok {
				t.Fatalf("While node Data has unexpected type %T", n.Data)
			}
			return data
		}
	}
	t.Fatalf("no OpTypeWhile node found in function %q", fn.Name())
	return nil
}

func TestWhileCondOptimization(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	t.Run("PureConstantBoundsAndFlippedOperands", func(t *testing.T) {
		cases := []struct {
			name        string
			start       int64
			step        int64
			limit       int64
			cmp         func(f compute.Function, param, limit compute.Value) (compute.Value, error)
			wantNormCmp compute.OpType
			wantEnd     int64
		}{
			{
				name:  "i_lt_limit_step1",
				start: 0, step: 1, limit: 5,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.LessThan(p, l) },
				wantNormCmp: compute.OpTypeLessThan,
				wantEnd:     5,
			},
			{
				name:  "i_lt_limit_step3",
				start: 0, step: 3, limit: 10,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.LessThan(p, l) },
				wantNormCmp: compute.OpTypeLessThan,
				wantEnd:     12,
			},
			{
				name:  "i_le_limit",
				start: 0, step: 2, limit: 6,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.LessOrEqual(p, l) },
				wantNormCmp: compute.OpTypeLessOrEqual,
				wantEnd:     8,
			},
			{
				name:  "flipped_limit_gt_i",
				start: 0, step: 1, limit: 4,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.GreaterThan(l, p) },
				wantNormCmp: compute.OpTypeLessThan,
				wantEnd:     4,
			},
			{
				name:  "flipped_limit_ge_i",
				start: 1, step: 2, limit: 5,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.GreaterOrEqual(l, p) },
				wantNormCmp: compute.OpTypeLessOrEqual,
				wantEnd:     7,
			},
			{
				name:  "countdown_i_gt_0",
				start: 5, step: -1, limit: 0,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.GreaterThan(p, l) },
				wantNormCmp: compute.OpTypeGreaterThan,
				wantEnd:     0,
			},
			{
				name:  "i_ne_limit",
				start: 0, step: 2, limit: 8,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.NotEqual(p, l) },
				wantNormCmp: compute.OpTypeNotEqual,
				wantEnd:     8,
			},
			{
				name:  "zero_iterations",
				start: 5, step: 1, limit: 5,
				cmp:         func(f compute.Function, p, l compute.Value) (compute.Value, error) { return f.LessThan(p, l) },
				wantNormCmp: compute.OpTypeLessThan,
				wantEnd:     5,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				builder := b.Builder("while_fast_" + tc.name)
				mainFn := builder.Main()

				initI, err := mainFn.Parameter("start", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("Parameter: %+v", err)
				}
				limitC, err := mainFn.Constant([]int64{tc.limit})
				if err != nil {
					t.Fatalf("Constant(limit): %+v", err)
				}
				stepC, err := mainFn.Constant([]int64{tc.step})
				if err != nil {
					t.Fatalf("Constant(step): %+v", err)
				}

				cond, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure(cond): %+v", err)
				}
				ci, err := cond.Parameter("i", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("cond.Parameter: %+v", err)
				}
				cOut, err := tc.cmp(cond, ci, limitC)
				if err != nil {
					t.Fatalf("cond.cmp: %+v", err)
				}
				if err := cond.Return([]compute.Value{cOut}, nil); err != nil {
					t.Fatalf("cond.Return: %+v", err)
				}

				body, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure(body): %+v", err)
				}
				bi, err := body.Parameter("i", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("body.Parameter: %+v", err)
				}
				nextI, err := body.Add(bi, stepC)
				if err != nil {
					t.Fatalf("body.Add: %+v", err)
				}
				if err := body.Return([]compute.Value{nextI}, nil); err != nil {
					t.Fatalf("body.Return: %+v", err)
				}

				outs, err := mainFn.While(cond, body, initI)
				if err != nil {
					t.Fatalf("While: %+v", err)
				}
				if err := mainFn.Return(outs, nil); err != nil {
					t.Fatalf("mainFn.Return: %+v", err)
				}

				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				wData := findWhileNode(t, mainFn.(*gobackend.Function))
				if wData.FastCond == nil {
					t.Fatalf("expected WhileCondOptimization to populate FastCond")
				}
				if !wData.FastCond.IsPure || wData.FastCond.CmpOp != tc.wantNormCmp || wData.FastCond.LimitKind != ops.WhileLimitCaptured {
					t.Fatalf("unexpected FastCond: %+v (want IsPure=true, CmpOp=%s, LimitKind=WhileLimitCaptured)",
						wData.FastCond, tc.wantNormCmp)
				}

				inBuf, err := testutil.ToBuffer(b, tc.start)
				if err != nil {
					t.Fatalf("ToBuffer: %+v", err)
				}
				defer inBuf.Finalize()

				res, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				got, err := testutil.FromBuffer(b, res[0])
				_ = res[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer: %+v", err)
				}
				if got != tc.wantEnd {
					t.Errorf("got %v, want %v", got, tc.wantEnd)
				}
			})
		}
	})

	t.Run("LocalConstantLimitInCond", func(t *testing.T) {
		builder := b.Builder("while_fast_local_const")
		mainFn := builder.Main()

		initI, _ := mainFn.Constant([]int64{0})
		one, _ := mainFn.Constant([]int64{1})

		cond, _ := mainFn.Closure()
		ci, _ := cond.Parameter("i", shapes.Make(dtypes.Int64), nil)
		limitLocal, _ := cond.Constant([]int64{6})
		lt, _ := cond.LessThan(ci, limitLocal)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		bi, _ := body.Parameter("i", shapes.Make(dtypes.Int64), nil)
		ni, _ := body.Add(bi, one)
		_ = body.Return([]compute.Value{ni}, nil)

		outs, _ := mainFn.While(cond, body, initI)
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := findWhileNode(t, mainFn.(*gobackend.Function))
		if wData.FastCond == nil || !wData.FastCond.IsPure || wData.FastCond.LimitKind != ops.WhileLimitConstant {
			t.Fatalf("expected FastCond with IsPure=true and WhileLimitConstant, got %+v", wData.FastCond)
		}

		res, err := exec.Execute(nil, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		got, _ := testutil.FromBuffer(b, res[0])
		_ = res[0].Finalize()
		if got != int64(6) {
			t.Errorf("got %v, want 6", got)
		}
	})

	t.Run("CapturedScalarLimitAndUnsigned", func(t *testing.T) {
		builder := b.Builder("while_fast_captured_uint32")
		mainFn := builder.Main()

		initI, _ := mainFn.Constant([]uint32{0})
		limit, _ := mainFn.Parameter("limit", shapes.Make(dtypes.Uint32), nil)
		one, _ := mainFn.Constant([]uint32{1})

		cond, _ := mainFn.Closure()
		ci, _ := cond.Parameter("i", shapes.Make(dtypes.Uint32), nil)
		lt, _ := cond.LessThan(ci, limit)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		bi, _ := body.Parameter("i", shapes.Make(dtypes.Uint32), nil)
		ni, _ := body.Add(bi, one)
		_ = body.Return([]compute.Value{ni}, nil)

		outs, err := mainFn.While(cond, body, initI)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := findWhileNode(t, mainFn.(*gobackend.Function))
		if wData.FastCond == nil || !wData.FastCond.IsPure || wData.FastCond.LimitKind != ops.WhileLimitCaptured {
			t.Fatalf("expected FastCond with IsPure=true and WhileLimitCaptured, got %+v", wData.FastCond)
		}

		for _, lim := range []uint32{0, 1, 7} {
			lBuf, _ := testutil.ToBuffer(b, lim)
			res, err := exec.Execute([]compute.Buffer{lBuf}, nil, 0)
			_ = lBuf.Finalize()
			if err != nil {
				t.Fatalf("Execute(limit=%d): %+v", lim, err)
			}
			got, _ := testutil.FromBuffer(b, res[0])
			_ = res[0].Finalize()
			if got != lim {
				t.Errorf("limit=%d: got %v, want %v", lim, got, lim)
			}
		}
	})

	t.Run("CapturedDynamicDimSizeConvertedToInt32", func(t *testing.T) {
		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
		builder := b.Builder("while_fast_dyn_dim_int32")
		mainFn := builder.Main()

		x, _ := mainFn.Parameter("x", dynShape, nil)
		initI, _ := mainFn.Constant([]int32{0})
		one, _ := mainFn.Constant([]int32{1})

		cond, _ := mainFn.Closure()
		ci, _ := cond.Parameter("i", shapes.Make(dtypes.Int32), nil)
		batchI64, _ := cond.DynamicDimensionSize(x, 0)
		batchI32, _ := cond.ConvertDType(batchI64, dtypes.Int32)
		lt, _ := cond.LessThan(ci, batchI32)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		bi, _ := body.Parameter("i", shapes.Make(dtypes.Int32), nil)
		ni, _ := body.Add(bi, one)
		_ = body.Return([]compute.Value{ni}, nil)

		outs, err := mainFn.While(cond, body, initI)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := findWhileNode(t, mainFn.(*gobackend.Function))
		if wData.FastCond == nil || !wData.FastCond.IsPure || wData.FastCond.LimitKind != ops.WhileLimitCapturedDimSize {
			t.Fatalf("expected FastCond with IsPure=true and WhileLimitCapturedDimSize, got %+v", wData.FastCond)
		}

		for _, batch := range []int{0, 1, 4} {
			xBuf, err := b.BufferFromFlatData(0, make([]float32, batch*2), shapes.Make(dtypes.Float32, batch, 2))
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			res, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
			_ = xBuf.Finalize()
			if err != nil {
				t.Fatalf("Execute(batch=%d): %+v", batch, err)
			}
			got, _ := testutil.FromBuffer(b, res[0])
			_ = res[0].Finalize()
			if got != int32(batch) {
				t.Errorf("batch=%d: got %v, want %d", batch, got, batch)
			}
		}
	})

	t.Run("LogicalAndShortCircuitAndEarlyBreak", func(t *testing.T) {
		// for i := 0; i < maxLoops && acc < target; i++ { acc += step }
		builder := b.Builder("while_fast_logical_and")
		mainFn := builder.Main()

		maxLoops, _ := mainFn.Parameter("maxLoops", shapes.Make(dtypes.Int64), nil)
		target, _ := mainFn.Parameter("target", shapes.Make(dtypes.Float32), nil)
		step, _ := mainFn.Parameter("step", shapes.Make(dtypes.Float32), nil)
		initI, _ := mainFn.Constant([]int64{0})
		initAcc, _ := mainFn.Constant([]float32{0})
		one, _ := mainFn.Constant([]int64{1})

		cond, _ := mainFn.Closure()
		ci, _ := cond.Parameter("i", shapes.Make(dtypes.Int64), nil)
		cAcc, _ := cond.Parameter("acc", shapes.Make(dtypes.Float32), nil)
		accCond, _ := cond.LessThan(cAcc, target)
		loopCond, _ := cond.LessThan(ci, maxLoops)
		both, _ := cond.LogicalAnd(accCond, loopCond)
		_ = cond.Return([]compute.Value{both}, nil)

		body, _ := mainFn.Closure()
		bi, _ := body.Parameter("i", shapes.Make(dtypes.Int64), nil)
		bAcc, _ := body.Parameter("acc", shapes.Make(dtypes.Float32), nil)
		ni, _ := body.Add(bi, one)
		nAcc, _ := body.Add(bAcc, step)
		_ = body.Return([]compute.Value{ni, nAcc}, nil)

		outs, err := mainFn.While(cond, body, initI, initAcc)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := findWhileNode(t, mainFn.(*gobackend.Function))
		if wData.FastCond == nil || wData.FastCond.IsPure {
			t.Fatalf("expected FastCond with IsPure=false for LogicalAnd, got %+v", wData.FastCond)
		}

		for _, tc := range []struct {
			maxLoops int64
			target   float32
			step     float32
			wantI    int64
			wantAcc  float32
		}{
			{maxLoops: 4, target: 100, step: 2, wantI: 4, wantAcc: 8},
			{maxLoops: 10, target: 5, step: 2, wantI: 3, wantAcc: 6},
			{maxLoops: 0, target: 100, step: 2, wantI: 0, wantAcc: 0},
			{maxLoops: 10, target: 0, step: 2, wantI: 0, wantAcc: 0},
		} {
			bMax, _ := testutil.ToBuffer(b, tc.maxLoops)
			bTgt, _ := testutil.ToBuffer(b, tc.target)
			bStep, _ := testutil.ToBuffer(b, tc.step)
			res, err := exec.Execute([]compute.Buffer{bMax, bTgt, bStep}, nil, 0)
			_ = bMax.Finalize()
			_ = bTgt.Finalize()
			_ = bStep.Finalize()
			if err != nil {
				t.Fatalf("Execute(%+v): %+v", tc, err)
			}
			gotI, _ := testutil.FromBuffer(b, res[0])
			gotAcc, _ := testutil.FromBuffer(b, res[1])
			_ = res[0].Finalize()
			_ = res[1].Finalize()
			if gotI != tc.wantI || gotAcc != tc.wantAcc {
				t.Errorf("%+v: got (i=%v, acc=%v), want (i=%v, acc=%v)", tc, gotI, gotAcc, tc.wantI, tc.wantAcc)
			}
		}
	})

	t.Run("NonMatchingCondLeavesFastCondNil", func(t *testing.T) {
		builder := b.Builder("while_non_matching")
		mainFn := builder.Main()

		initA, _ := mainFn.Constant([]int64{0})
		initB, _ := mainFn.Constant([]int64{4})
		one, _ := mainFn.Constant([]int64{1})

		// Both sides are loop state parameters (not loop-invariant), so FastCond must stay nil.
		cond, _ := mainFn.Closure()
		ca, _ := cond.Parameter("a", shapes.Make(dtypes.Int64), nil)
		cb, _ := cond.Parameter("b", shapes.Make(dtypes.Int64), nil)
		lt, _ := cond.LessThan(ca, cb)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		ba, _ := body.Parameter("a", shapes.Make(dtypes.Int64), nil)
		bb, _ := body.Parameter("b", shapes.Make(dtypes.Int64), nil)
		na, _ := body.Add(ba, one)
		nb, _ := body.Sub(bb, one)
		_ = body.Return([]compute.Value{na, nb}, nil)

		outs, _ := mainFn.While(cond, body, initA, initB)
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := findWhileNode(t, mainFn.(*gobackend.Function))
		if wData.FastCond != nil {
			t.Fatalf("expected FastCond == nil for non-invariant comparison, got %+v", wData.FastCond)
		}

		res, err := exec.Execute(nil, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		gotA, _ := testutil.FromBuffer(b, res[0])
		gotB, _ := testutil.FromBuffer(b, res[1])
		_ = res[0].Finalize()
		_ = res[1].Finalize()
		if gotA != int64(2) || gotB != int64(2) {
			t.Errorf("got (%v, %v), want (2, 2)", gotA, gotB)
		}
	})

	t.Run("FloatNaNTerminatesImmediately", func(t *testing.T) {
		builder := b.Builder("while_fast_float_nan")
		mainFn := builder.Main()

		initX, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32), nil)
		limit, _ := mainFn.Constant([]float32{5})
		one, _ := mainFn.Constant([]float32{1})

		cond, _ := mainFn.Closure()
		cx, _ := cond.Parameter("x", shapes.Make(dtypes.Float32), nil)
		lt, _ := cond.LessThan(cx, limit)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		bx, _ := body.Parameter("x", shapes.Make(dtypes.Float32), nil)
		nx, _ := body.Add(bx, one)
		_ = body.Return([]compute.Value{nx}, nil)

		outs, _ := mainFn.While(cond, body, initX)
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		nanBuf, _ := testutil.ToBuffer(b, float32(math.NaN()))
		res, err := exec.Execute([]compute.Buffer{nanBuf}, nil, 0)
		_ = nanBuf.Finalize()
		if err != nil {
			t.Fatalf("Execute(NaN): %+v", err)
		}
		got, _ := testutil.FromBuffer(b, res[0])
		_ = res[0].Finalize()
		if !math.IsNaN(float64(got.(float32))) {
			t.Errorf("expected NaN, got %v", got)
		}
	})

	t.Run("WithActiveProfilerFallsBackCleanly", func(t *testing.T) {
		builder := b.Builder("while_fast_with_profile")
		mainFn := builder.Main()

		initI, _ := mainFn.Constant([]int64{0})
		limit, _ := mainFn.Constant([]int64{4})
		one, _ := mainFn.Constant([]int64{1})

		cond, _ := mainFn.Closure()
		ci, _ := cond.Parameter("i", shapes.Make(dtypes.Int64), nil)
		lt, _ := cond.LessThan(ci, limit)
		_ = cond.Return([]compute.Value{lt}, nil)

		body, _ := mainFn.Closure()
		bi, _ := body.Parameter("i", shapes.Make(dtypes.Int64), nil)
		ni, _ := body.Add(bi, one)
		_ = body.Return([]compute.Value{ni}, nil)

		outs, _ := mainFn.While(cond, body, initI)
		_ = mainFn.Return(outs, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		prof := profile.New(b).CollectOps(true).RequireAnnotations(false)
		if err := prof.Start(); err != nil {
			t.Fatalf("prof.Start: %+v", err)
		}
		defer func() { _, _ = prof.Stop() }()

		res, err := exec.Execute(nil, nil, 0)
		if err != nil {
			t.Fatalf("Execute(profiled): %+v", err)
		}
		got, _ := testutil.FromBuffer(b, res[0])
		_ = res[0].Finalize()
		if got != int64(4) {
			t.Errorf("got %v, want 4", got)
		}
	})
}
