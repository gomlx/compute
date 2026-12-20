// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package passes_test

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestWhileLoopInvariantMotion(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	t.Run("PassThroughAndHoistExecutesOnce", func(t *testing.T) {
		// Pass weight W [4, 3] and bias b [3] as pass-through loop state (like paddle2onnx).
		// Inside body, Transpose(W) -> [3, 4] and DotGeneral(x, Transpose(W)) are loop-invariant
		// and must be hoisted to execute ONCE instead of 10 times.
		const numIters = 10
		builder := b.Builder("while-licm-hoist")
		fn := builder.Main()

		xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3), nil)
		if err != nil {
			t.Fatalf("Parameter x: %+v", err)
		}
		wParam, err := fn.Parameter("w", shapes.Make(dtypes.Float32, 4, 3), nil)
		if err != nil {
			t.Fatalf("Parameter w: %+v", err)
		}

		i0, err := fn.Constant([]int64{0})
		if err != nil {
			t.Fatalf("Constant i0: %+v", err)
		}
		acc0, err := fn.Constant(make([]float32, 2*4), 2, 4)
		if err != nil {
			t.Fatalf("Constant acc0: %+v", err)
		}
		limit, err := fn.Constant([]int64{numIters})
		if err != nil {
			t.Fatalf("Constant limit: %+v", err)
		}

		// State: [i, acc, x(pass-through), w(pass-through)]
		condFn, err := fn.Closure()
		if err != nil {
			t.Fatalf("Closure cond: %+v", err)
		}
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		_, _ = condFn.Parameter("acc", shapes.Make(dtypes.Float32, 2, 4), nil)
		_, _ = condFn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3), nil)
		_, _ = condFn.Parameter("w", shapes.Make(dtypes.Float32, 4, 3), nil)
		condOut, err := condFn.LessThan(ci, limit)
		if err != nil {
			t.Fatalf("cond LessThan: %+v", err)
		}
		if err := condFn.Return([]compute.Value{condOut}, nil); err != nil {
			t.Fatalf("cond Return: %+v", err)
		}

		bodyFn, err := fn.Closure()
		if err != nil {
			t.Fatalf("Closure body: %+v", err)
		}
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		bAcc, _ := bodyFn.Parameter("acc", shapes.Make(dtypes.Float32, 2, 4), nil)
		bX, _ := bodyFn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3), nil)
		bW, _ := bodyFn.Parameter("w", shapes.Make(dtypes.Float32, 4, 3), nil)

		// Loop-invariant Transpose + DotGeneral + body-local constant scale:
		wT, err := bodyFn.Transpose(bW, 1, 0) // [3, 4]
		if err != nil {
			t.Fatalf("Transpose: %+v", err)
		}
		prod, err := bodyFn.DotGeneral(bX, []int{1}, nil, wT, []int{0}, nil, compute.DotGeneralConfig{}) // [2, 4]
		if err != nil {
			t.Fatalf("DotGeneral: %+v", err)
		}
		scale, err := bodyFn.Constant([]float32{2.0})
		if err != nil {
			t.Fatalf("Constant scale: %+v", err)
		}
		scaleBcast, err := bodyFn.BroadcastInDim(scale, shapes.Make(dtypes.Float32, 2, 4), nil)
		if err != nil {
			t.Fatalf("BroadcastInDim: %+v", err)
		}
		scaled, err := bodyFn.Mul(prod, scaleBcast)
		if err != nil {
			t.Fatalf("Mul: %+v", err)
		}
		nextAcc, err := bodyFn.Add(bAcc, scaled)
		if err != nil {
			t.Fatalf("Add acc: %+v", err)
		}
		one, err := bodyFn.Constant([]int64{1})
		if err != nil {
			t.Fatalf("Constant one: %+v", err)
		}
		nextI, err := bodyFn.Add(bi, one)
		if err != nil {
			t.Fatalf("Add i: %+v", err)
		}
		if err := bodyFn.Return([]compute.Value{nextI, nextAcc, bX, bW}, nil); err != nil {
			t.Fatalf("body Return: %+v", err)
		}

		outs, err := fn.While(condFn, bodyFn, i0, acc0, xParam, wParam)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		// Return both the accumulated result and a pass-through output (outs[3] = wParam).
		if err := fn.Return([]compute.Value{outs[1], outs[3]}, nil); err != nil {
			t.Fatalf("main Return: %+v", err)
		}

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		xData := []float32{1, 2, 3, 4, 5, 6}
		wData := []float32{
			1, 0, 0,
			0, 1, 0,
			0, 0, 1,
			1, 1, 1,
		}
		xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 2, 3))
		wBuf, _ := b.BufferFromFlatData(0, wData, shapes.Make(dtypes.Float32, 4, 3))
		defer xBuf.Finalize()
		defer wBuf.Finalize()

		// Profile one execution to confirm Transpose and DotGeneral ran ONCE, not 10 times.
		prof := profile.New(b).RequireAnnotations(false).CollectOps(true)
		if err := prof.Start(); err != nil {
			t.Fatalf("prof.Start: %+v", err)
		}
		res, err := exec.Execute([]compute.Buffer{xBuf, wBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		rep, err := prof.Stop()
		if err != nil {
			t.Fatalf("prof.Stop: %+v", err)
		}
		defer res[0].Finalize()
		defer res[1].Finalize()

		// Expected: 10 * 2 * (x @ w^T)
		// row 0: [1,2,3] @ w^T = [1, 2, 3, 6] -> *20 = [20, 40, 60, 120]
		// row 1: [4,5,6] @ w^T = [4, 5, 6, 15] -> *20 = [80, 100, 120, 300]
		wantAcc := []float32{20, 40, 60, 120, 80, 100, 120, 300}
		gotAcc := make([]float32, len(wantAcc))
		if err := res[0].ToFlatData(gotAcc); err != nil {
			t.Fatalf("ToFlatData acc: %+v", err)
		}
		if ok, diff := testutil.IsEqual(wantAcc, gotAcc); !ok {
			t.Errorf("acc mismatch:\n%s", diff)
		}

		gotW := make([]float32, len(wData))
		if err := res[1].ToFlatData(gotW); err != nil {
			t.Fatalf("ToFlatData w: %+v", err)
		}
		if ok, diff := testutil.IsEqual(wData, gotW); !ok {
			t.Errorf("pass-through w mismatch:\n%s", diff)
		}

		// Verify hoisted ops executed exactly once!
		var transposeCalls, dotCalls, addCalls int64
		for _, rec := range rep.NodeRecords() {
			if rec.Meta == nil {
				continue
			}
			switch rec.Meta.OpType {
			case compute.OpTypeTranspose:
				transposeCalls += rec.Calls
			case compute.OpTypeDotGeneral:
				dotCalls += rec.Calls
			case compute.OpTypeAdd:
				addCalls += rec.Calls
			}
		}
		if transposeCalls != 1 {
			t.Errorf("Transpose executed %d times, want 1 (hoisted out of While)", transposeCalls)
		}
		if dotCalls != 1 {
			t.Errorf("DotGeneral executed %d times, want 1 (hoisted out of While)", dotCalls)
		}
		// Inside the loop: 2 Adds per iter (nextI + nextAcc) * 10 iters = 20.
		if addCalls != 2*numIters {
			t.Errorf("Add executed %d times, want %d", addCalls, 2*numIters)
		}
	})

	t.Run("ZeroIterationsAndPassThroughInCond", func(t *testing.T) {
		// Limit is passed as a pass-through state variable and read in cond.
		// Verify zero-iteration loop returns initial state untouched.
		builder := b.Builder("while-licm-zero-iters")
		fn := builder.Main()

		limitParam, _ := fn.Parameter("limit", shapes.Make(dtypes.Int64), nil)
		valParam, _ := fn.Parameter("val", shapes.Make(dtypes.Float32, 3), nil)
		i0, _ := fn.Constant([]int64{0})
		acc0, _ := fn.Constant([]float32{7, 8, 9}, 3)

		condFn, _ := fn.Closure()
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		_, _ = condFn.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil)
		cLim, _ := condFn.Parameter("lim", shapes.Make(dtypes.Int64), nil)
		_, _ = condFn.Parameter("val", shapes.Make(dtypes.Float32, 3), nil)
		cOut, _ := condFn.LessThan(ci, cLim)
		_ = condFn.Return([]compute.Value{cOut}, nil)

		bodyFn, _ := fn.Closure()
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		bAcc, _ := bodyFn.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil)
		bLim, _ := bodyFn.Parameter("lim", shapes.Make(dtypes.Int64), nil)
		bVal, _ := bodyFn.Parameter("val", shapes.Make(dtypes.Float32, 3), nil)
		negVal, _ := bodyFn.Neg(bVal) // loop-invariant
		nextAcc, _ := bodyFn.Add(bAcc, negVal)
		one, _ := bodyFn.Constant([]int64{1})
		nextI, _ := bodyFn.Add(bi, one)
		_ = bodyFn.Return([]compute.Value{nextI, nextAcc, bLim, bVal}, nil)

		outs, err := fn.While(condFn, bodyFn, i0, acc0, limitParam, valParam)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = fn.Return([]compute.Value{outs[1]}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		limBuf, _ := b.BufferFromFlatData(0, []int64{0}, shapes.Make(dtypes.Int64))
		valBuf, _ := b.BufferFromFlatData(0, []float32{1, 2, 3}, shapes.Make(dtypes.Float32, 3))
		defer limBuf.Finalize()
		defer valBuf.Finalize()

		res, err := exec.Execute([]compute.Buffer{limBuf, valBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute(0 iters): %+v", err)
		}
		defer res[0].Finalize()
		got := make([]float32, 3)
		_ = res[0].ToFlatData(got)
		if ok, diff := testutil.IsEqual([]float32{7, 8, 9}, got); !ok {
			t.Errorf("zero-iter mismatch:\n%s", diff)
		}

		// Also run with 4 iterations on the same compiled executable.
		limBuf4, _ := b.BufferFromFlatData(0, []int64{4}, shapes.Make(dtypes.Int64))
		defer limBuf4.Finalize()
		res4, err := exec.Execute([]compute.Buffer{limBuf4, valBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute(4 iters): %+v", err)
		}
		defer res4[0].Finalize()
		got4 := make([]float32, 3)
		_ = res4[0].ToFlatData(got4)
		// [7,8,9] + 4 * [-1,-2,-3] = [3, 0, -3]
		if ok, diff := testutil.IsEqual([]float32{3, 0, -3}, got4); !ok {
			t.Errorf("4-iter mismatch:\n%s", diff)
		}
	})

	t.Run("NestedIfCapturingHoistedValue", func(t *testing.T) {
		// Verify that when an If branch inside While captures a loop-invariant value
		// (or pass-through state), rewiring propagates cleanly to the child closure.
		builder := b.Builder("while-licm-nested-if")
		fn := builder.Main()

		xParam, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
		i0, _ := fn.Constant([]int64{0})
		acc0, _ := fn.Constant([]float32{0, 0, 0}, 3)
		limit, _ := fn.Constant([]int64{5})

		condFn, _ := fn.Closure()
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		_, _ = condFn.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil)
		_, _ = condFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
		cOut, _ := condFn.LessThan(ci, limit)
		_ = condFn.Return([]compute.Value{cOut}, nil)

		bodyFn, _ := fn.Closure()
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		bAcc, _ := bodyFn.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil)
		bX, _ := bodyFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)

		invScaled, _ := bodyFn.Add(bX, bX) // loop-invariant: 2*x
		two, _ := bodyFn.Constant([]int64{2})
		pred, _ := bodyFn.LessThan(bi, two)

		thenFn, _ := bodyFn.Closure()
		tOut, _ := thenFn.Add(bAcc, invScaled) // captures hoisted invScaled
		_ = thenFn.Return([]compute.Value{tOut}, nil)

		elseFn, _ := bodyFn.Closure()
		eOut, _ := elseFn.Add(bAcc, bX) // captures pass-through bX
		_ = elseFn.Return([]compute.Value{eOut}, nil)

		ifOuts, err := bodyFn.If(pred, thenFn, elseFn)
		if err != nil {
			t.Fatalf("If: %+v", err)
		}
		one, _ := bodyFn.Constant([]int64{1})
		nextI, _ := bodyFn.Add(bi, one)
		_ = bodyFn.Return([]compute.Value{nextI, ifOuts[0], bX}, nil)

		outs, err := fn.While(condFn, bodyFn, i0, acc0, xParam)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = fn.Return([]compute.Value{outs[1]}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		xBuf, _ := b.BufferFromFlatData(0, []float32{1, 2, 3}, shapes.Make(dtypes.Float32, 3))
		defer xBuf.Finalize()

		res, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer res[0].Finalize()
		got := make([]float32, 3)
		_ = res[0].ToFlatData(got)
		// iters 0,1: +2*x (4*x); iters 2,3,4: +x (3*x) -> total 7*x = [7, 14, 21]
		if ok, diff := testutil.IsEqual([]float32{7, 14, 21}, got); !ok {
			t.Errorf("nested If mismatch:\n%s", diff)
		}
	})

	t.Run("DynamicBatchHoist", func(t *testing.T) {
		builder := b.Builder("while-licm-dynamic")
		fn := builder.Main()

		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"batch", ""})
		xParam, err := fn.Parameter("x", dynShape, nil)
		if err != nil {
			t.Fatalf("Parameter x: %+v", err)
		}
		wParam, err := fn.Parameter("w", shapes.Make(dtypes.Float32, 3, 2), nil)
		if err != nil {
			t.Fatalf("Parameter w: %+v", err)
		}
		i0, _ := fn.Constant([]int64{0})
		limit, _ := fn.Constant([]int64{4})
		zeroScalar, _ := fn.Constant([]float32{0})
		batchDim, err := fn.DynamicDimensionSize(xParam, 0)
		if err != nil {
			t.Fatalf("DynamicDimensionSize: %+v", err)
		}
		acc0, err := fn.DynamicBroadcastInDim(zeroScalar, nil,
			compute.DynamicDimensionSpec{Name: "batch", Value: batchDim},
			compute.DynamicDimensionSpec{Static: 2})
		if err != nil {
			t.Fatalf("DynamicBroadcastInDim: %+v", err)
		}
		accShape, err := fn.Shape(acc0)
		if err != nil {
			t.Fatalf("Shape(acc0): %+v", err)
		}

		condFn, _ := fn.Closure()
		ci, _ := condFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		_, _ = condFn.Parameter("acc", accShape, nil)
		_, _ = condFn.Parameter("x", dynShape, nil)
		_, _ = condFn.Parameter("w", shapes.Make(dtypes.Float32, 3, 2), nil)
		cOut, _ := condFn.LessThan(ci, limit)
		_ = condFn.Return([]compute.Value{cOut}, nil)

		bodyFn, _ := fn.Closure()
		bi, _ := bodyFn.Parameter("i", shapes.Make(dtypes.Int64), nil)
		bAcc, _ := bodyFn.Parameter("acc", accShape, nil)
		bX, _ := bodyFn.Parameter("x", dynShape, nil)
		bW, _ := bodyFn.Parameter("w", shapes.Make(dtypes.Float32, 3, 2), nil)
		prod, err := bodyFn.DotGeneral(bX, []int{1}, nil, bW, []int{0}, nil, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatalf("DotGeneral: %+v", err)
		}
		nextAcc, _ := bodyFn.Add(bAcc, prod)
		one, _ := bodyFn.Constant([]int64{1})
		nextI, _ := bodyFn.Add(bi, one)
		_ = bodyFn.Return([]compute.Value{nextI, nextAcc, bX, bW}, nil)

		outs, err := fn.While(condFn, bodyFn, i0, acc0, xParam, wParam)
		if err != nil {
			t.Fatalf("While: %+v", err)
		}
		_ = fn.Return([]compute.Value{outs[1]}, nil)

		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		wData := []float32{1, 0, 0, 1, 1, 1}
		wBuf, _ := b.BufferFromFlatData(0, wData, shapes.Make(dtypes.Float32, 3, 2))
		defer wBuf.Finalize()

		for _, batch := range []int{1, 3} {
			xData := make([]float32, batch*3)
			for i := range xData {
				xData[i] = float32(i + 1)
			}
			xBuf, _ := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, batch, 3))
			res, err := exec.Execute([]compute.Buffer{xBuf, wBuf}, nil, 0)
			xBuf.Finalize()
			if err != nil {
				t.Fatalf("Execute(batch=%d): %+v", batch, err)
			}
			got := make([]float32, batch*2)
			_ = res[0].ToFlatData(got)
			res[0].Finalize()

			want := make([]float32, batch*2)
			for r := range batch {
				a, bv, c := xData[r*3], xData[r*3+1], xData[r*3+2]
				want[r*2] = 4 * (a + c)
				want[r*2+1] = 4 * (bv + c)
			}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("batch=%d mismatch:\n%s", batch, diff)
			}
		}
	})
}
