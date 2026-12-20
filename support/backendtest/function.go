// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestFunctions(t *testing.T, b compute.Backend) {
	testutil.SkipIfMissingFunctions(t, b)
	t.Run("Capabilities", func(t *testing.T) {
		caps := b.Capabilities()
		if !caps.Functions {
			t.Errorf("Backend should support Functions capability")
		}
	})

	t.Run("ClosureCreation", func(t *testing.T) {
		builder := b.Builder("test_closure_creation")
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
		if closure.Parent() != mainFn {
			t.Errorf("Closure parent mismatch")
		}
	})

	t.Run("NestedClosures", func(t *testing.T) {
		builder := b.Builder("test_nested_closures")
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
	})

	t.Run("NamedFunctionCreation", func(t *testing.T) {
		builder := b.Builder("test_named_function")

		// Create a named function
		fn, err := builder.NewFunction("my_function")
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		if fn == nil {
			t.Fatalf("fn is nil")
		}

		if fn.Name() != "my_function" {
			t.Errorf("Expected function name %q, got %q", "my_function", fn.Name())
		}
	})

	t.Run("Call", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeCall)

		t.Run("SingleCall", func(t *testing.T) {
			builder := b.Builder("test_call_single")
			subFn, err := builder.NewFunction("scale_and_shift")
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("NewFunction not implemented: %v", err)
				}
				t.Fatalf("NewFunction failed: %+v", err)
			}
			sx, err := subFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("subFn.Parameter failed: %+v", err)
			}
			scale, _ := subFn.Constant([]float32{2, 2, 2}, 3)
			shift, _ := subFn.Constant([]float32{1, 2, 3}, 3)
			prod, _ := subFn.Mul(sx, scale)
			out, _ := subFn.Add(prod, shift)
			if err := subFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("subFn.Return failed: %+v", err)
			}

			mainFn := builder.Main()
			p0, _ := mainFn.Parameter("p0", shapes.Make(dtypes.Float32, 3), nil)
			res0, err := mainFn.Call(subFn, p0)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Call not implemented: %v", err)
				}
				t.Fatalf("mainFn.Call failed: %+v", err)
			}
			_ = mainFn.Return(res0, nil)

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with Call not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			b0, _ := testutil.ToBuffer(b, []float32{1, 2, 3}) // 2*[1,2,3]+[1,2,3] = [3,6,9]
			defer b0.Finalize()

			outputs, err := exec.Execute([]compute.Buffer{b0}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer outputs[0].Finalize()
			got, _ := testutil.FromBuffer(b, outputs[0])
			if ok, diff := testutil.IsEqual([]float32{3, 6, 9}, got); !ok {
				t.Errorf("SingleCall mismatch:\n%s", diff)
			}
		})

		t.Run("MultipleCalls", func(t *testing.T) {
			builder := b.Builder("test_call_multi")
			subFn, err := builder.NewFunction("scale_and_shift")
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("NewFunction not implemented: %v", err)
				}
				t.Fatalf("NewFunction failed: %+v", err)
			}
			sx, err := subFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("subFn.Parameter failed: %+v", err)
			}
			scale, _ := subFn.Constant([]float32{2, 2, 2}, 3)
			shift, _ := subFn.Constant([]float32{1, 2, 3}, 3)
			prod, _ := subFn.Mul(sx, scale)
			out, _ := subFn.Add(prod, shift)
			if err := subFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("subFn.Return failed: %+v", err)
			}

			mainFn := builder.Main()
			p0, _ := mainFn.Parameter("p0", shapes.Make(dtypes.Float32, 3), nil)
			p1, _ := mainFn.Parameter("p1", shapes.Make(dtypes.Float32, 3), nil)
			res0, err := mainFn.Call(subFn, p0)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Call not implemented: %v", err)
				}
				t.Fatalf("mainFn.Call #1 failed: %+v", err)
			}
			res1, err := mainFn.Call(subFn, p1)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Multiple Call not implemented: %v", err)
				}
				t.Fatalf("mainFn.Call #2 failed: %+v", err)
			}
			sum, err := mainFn.Add(res0[0], res1[0])
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Post-Call op not implemented: %v", err)
				}
				t.Fatalf("mainFn.Add after Call failed: %+v", err)
			}
			_ = mainFn.Return([]compute.Value{sum}, nil)

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with Call not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			b0, _ := testutil.ToBuffer(b, []float32{1, 2, 3})    // 2*[1,2,3]+[1,2,3] = [3,6,9]
			b1, _ := testutil.ToBuffer(b, []float32{10, 20, 30}) // 2*[10,20,30]+[1,2,3] = [21,42,63]
			defer b0.Finalize()
			defer b1.Finalize()

			outputs, err := exec.Execute([]compute.Buffer{b0, b1}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer outputs[0].Finalize()
			got, _ := testutil.FromBuffer(b, outputs[0])
			if ok, diff := testutil.IsEqual([]float32{24, 48, 72}, got); !ok {
				t.Errorf("MultipleCalls mismatch:\n%s", diff)
			}
		})

		t.Run("MultiOutput", func(t *testing.T) {
			builder := b.Builder("test_call_multi_out")
			subFn, err := builder.NewFunction("add_and_sub")
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("NewFunction not implemented: %v", err)
				}
				t.Fatalf("NewFunction failed: %+v", err)
			}
			sa, _ := subFn.Parameter("a", shapes.Make(dtypes.Float32, 2), nil)
			sb, _ := subFn.Parameter("b", shapes.Make(dtypes.Float32, 2), nil)
			sAdd, _ := subFn.Add(sa, sb)
			sSub, _ := subFn.Sub(sa, sb)
			_ = subFn.Return([]compute.Value{sAdd, sSub}, nil)

			mainFn := builder.Main()
			pa, _ := mainFn.Parameter("a", shapes.Make(dtypes.Float32, 2), nil)
			pb, _ := mainFn.Parameter("b", shapes.Make(dtypes.Float32, 2), nil)
			outs, err := mainFn.Call(subFn, pa, pb)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Call not implemented: %v", err)
				}
				t.Fatalf("Call failed: %+v", err)
			}
			_ = mainFn.Return(outs, nil)

			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			ba, _ := testutil.ToBuffer(b, []float32{10, 20})
			bb, _ := testutil.ToBuffer(b, []float32{3, 5})
			defer ba.Finalize()
			defer bb.Finalize()

			res, err := exec.Execute([]compute.Buffer{ba, bb}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer res[0].Finalize()
			defer res[1].Finalize()

			got0, _ := testutil.FromBuffer(b, res[0])
			got1, _ := testutil.FromBuffer(b, res[1])
			if ok, diff := testutil.IsEqual([]float32{13, 25}, got0); !ok {
				t.Errorf("Call output 0 mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([]float32{7, 15}, got1); !ok {
				t.Errorf("Call output 1 mismatch:\n%s", diff)
			}
		})
	})

	t.Run("Sort", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeSort)

		t.Run("1D_Ascending", func(t *testing.T) {
			y, err := testutil.Exec1(b, []any{[]float32{5, 2, 8, 1, 3}},
				func(f compute.Function, p []compute.Value) (compute.Value, error) {
					comp, err := f.Closure()
					if err != nil {
						return nil, err
					}
					lhs, _ := comp.Parameter("lhs", shapes.Make(dtypes.Float32), nil)
					rhs, _ := comp.Parameter("rhs", shapes.Make(dtypes.Float32), nil)
					lt, _ := comp.LessThan(lhs, rhs)
					_ = comp.Return([]compute.Value{lt}, nil)
					outs, err := f.Sort(comp, 0, false, p[0])
					if err != nil {
						return nil, err
					}
					return outs[0], nil
				})
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Sort not implemented: %v", err)
				}
				t.Fatalf("Sort(1D_Ascending) failed: %+v", err)
			}
			if ok, diff := testutil.IsEqual([]float32{1, 2, 3, 5, 8}, y); !ok {
				t.Errorf("Sort(1D_Ascending) mismatch:\n%s", diff)
			}
		})

		t.Run("1D_Descending", func(t *testing.T) {
			y, err := testutil.Exec1(b, []any{[]float32{5, 2, 8, 1, 3}},
				func(f compute.Function, p []compute.Value) (compute.Value, error) {
					comp, err := f.Closure()
					if err != nil {
						return nil, err
					}
					lhs, _ := comp.Parameter("lhs", shapes.Make(dtypes.Float32), nil)
					rhs, _ := comp.Parameter("rhs", shapes.Make(dtypes.Float32), nil)
					gt, _ := comp.GreaterThan(lhs, rhs)
					_ = comp.Return([]compute.Value{gt}, nil)
					outs, err := f.Sort(comp, 0, false, p[0])
					if err != nil {
						return nil, err
					}
					return outs[0], nil
				})
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Sort(1D_Descending) not implemented: %v", err)
				}
				t.Fatalf("Sort(1D_Descending) failed: %+v", err)
			}
			if ok, diff := testutil.IsEqual([]float32{8, 5, 3, 2, 1}, y); !ok {
				t.Errorf("Sort(1D_Descending) mismatch:\n%s", diff)
			}
		})

		t.Run("2D_Axis1", func(t *testing.T) {
			y, err := testutil.Exec1(b, []any{[][]int32{{3, 1, 2}, {9, 7, 8}}},
				func(f compute.Function, p []compute.Value) (compute.Value, error) {
					comp, err := f.Closure()
					if err != nil {
						return nil, err
					}
					lhs, _ := comp.Parameter("lhs", shapes.Make(dtypes.Int32), nil)
					rhs, _ := comp.Parameter("rhs", shapes.Make(dtypes.Int32), nil)
					lt, _ := comp.LessThan(lhs, rhs)
					_ = comp.Return([]compute.Value{lt}, nil)
					outs, err := f.Sort(comp, 1, false, p[0])
					if err != nil {
						return nil, err
					}
					return outs[0], nil
				})
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Sort(2D_Axis1) not implemented: %v", err)
				}
				t.Fatalf("Sort(2D_Axis1) failed: %+v", err)
			}
			if ok, diff := testutil.IsEqual([][]int32{{1, 2, 3}, {7, 8, 9}}, y); !ok {
				t.Errorf("Sort(2D_Axis1) mismatch:\n%s", diff)
			}
		})

		t.Run("MultiTensor_KeyValue_Stable", func(t *testing.T) {
			builder := b.Builder("test_sort_kv")
			mainFn := builder.Main()
			keys, _ := mainFn.Parameter("keys", shapes.Make(dtypes.Float32, 5), nil)
			vals, _ := mainFn.Parameter("vals", shapes.Make(dtypes.Int32, 5), nil)

			comp, _ := mainFn.Closure()
			kLhs, _ := comp.Parameter("k_lhs", shapes.Make(dtypes.Float32), nil)
			kRhs, _ := comp.Parameter("k_rhs", shapes.Make(dtypes.Float32), nil)
			_, _ = comp.Parameter("v_lhs", shapes.Make(dtypes.Int32), nil)
			_, _ = comp.Parameter("v_rhs", shapes.Make(dtypes.Int32), nil)
			lt, _ := comp.LessThan(kLhs, kRhs)
			_ = comp.Return([]compute.Value{lt}, nil)

			outs, err := mainFn.Sort(comp, 0, true, keys, vals)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Sort(MultiTensor) not implemented: %v", err)
				}
				t.Fatalf("Sort(MultiTensor) failed: %+v", err)
			}
			_ = mainFn.Return(outs, nil)

			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bKeys, _ := testutil.ToBuffer(b, []float32{3, 1, 2, 1, 2})
			bVals, _ := testutil.ToBuffer(b, []int32{30, 10, 20, 11, 21})
			defer bKeys.Finalize()
			defer bVals.Finalize()

			res, err := exec.Execute([]compute.Buffer{bKeys, bVals}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			defer res[0].Finalize()
			defer res[1].Finalize()

			gotKeys, _ := testutil.FromBuffer(b, res[0])
			gotVals, _ := testutil.FromBuffer(b, res[1])
			if ok, diff := testutil.IsEqual([]float32{1, 1, 2, 2, 3}, gotKeys); !ok {
				t.Errorf("Sorted keys mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([]int32{10, 11, 20, 21, 30}, gotVals); !ok {
				t.Errorf("Sorted values mismatch:\n%s", diff)
			}
		})
	})

	t.Run("If", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeIf)

		t.Run("Basic", func(t *testing.T) {
			builder := b.Builder("test_if_basic")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			ten, _ := trueBranch.Constant([]float32{10, 10, 10}, 3)
			tOut, _ := trueBranch.Add(x, ten)
			if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			two, _ := falseBranch.Constant([]float32{2, 2, 2}, 3)
			fOut, _ := falseBranch.Mul(x, two)
			if err := falseBranch.Return([]compute.Value{fOut}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			if err := mainFn.Return(ifOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{1, 2, 3})
			defer bx.Finalize()

			for _, tc := range []struct {
				pred bool
				want []float32
			}{
				{true, []float32{11, 12, 13}},
				{false, []float32{2, 4, 6}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
				_ = bp.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("If(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})

		// CapturedSingleBranchOwned exercises an owned intermediate value captured by only one branch
		// (so backends supporting donation can donate it to that branch), returned directly from If,
		// and consumed by a downstream op. Tests both taken and untaken branches.
		t.Run("CapturedSingleBranchOwned", func(t *testing.T) {
			builder := b.Builder("test_if_captured_single_branch_owned")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
			negX, _ := mainFn.Neg(x) // Only captured by trueBranch.

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := trueBranch.Return([]compute.Value{negX}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{x}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			out, _ := mainFn.Neg(ifOuts[0])
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{1, -2, 3, -4})
			defer bx.Finalize()

			for _, tc := range []struct {
				pred bool
				want []float32
			}{
				{true, []float32{1, -2, 3, -4}},
				{false, []float32{-1, 2, -3, 4}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
				_ = bp.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("CapturedSingleBranchOwned(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})

		// CapturedSingleBranchInPlace exercises a donated single-branch captured intermediate
		// mutated in-place inside the taken branch and consumed downstream.
		t.Run("CapturedSingleBranchInPlace", func(t *testing.T) {
			builder := b.Builder("test_if_captured_single_branch_inplace")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
			two, _ := mainFn.Constant([]float32{2, 2, 2, 2}, 4)
			scaled, _ := mainFn.Mul(x, two) // Only captured by trueBranch.

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			one, _ := trueBranch.Constant([]float32{1, 1, 1, 1}, 4)
			tOut, _ := trueBranch.Add(scaled, one)
			if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{x}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			ten, _ := mainFn.Constant([]float32{10, 10, 10, 10}, 4)
			out, _ := mainFn.Add(ifOuts[0], ten)
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{1, 2, 3, 4})
			defer bx.Finalize()

			for _, tc := range []struct {
				pred bool
				want []float32
			}{
				{true, []float32{13, 15, 17, 19}},
				{false, []float32{11, 12, 13, 14}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
				_ = bp.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("CapturedSingleBranchInPlace(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})

		// CapturedSingleBranchConsumedAndReused exercises a donated capture that is freed inside the
		// branch (via ConvertDType to a different dtype) and whose pooled buffer may be reacquired for
		// the branch's same-sized output buffer — catching double-release bugs even without pass-through.
		t.Run("CapturedSingleBranchConsumedAndReused", func(t *testing.T) {
			builder := b.Builder("test_if_captured_consumed_reused")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
			negX, _ := mainFn.Neg(x) // Only captured by trueBranch.

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			asInt, _ := trueBranch.ConvertDType(negX, dtypes.Int32)
			backF32, _ := trueBranch.ConvertDType(asInt, dtypes.Float32)
			if err := trueBranch.Return([]compute.Value{backF32}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{x}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			one, _ := mainFn.Constant([]float32{1, 1, 1, 1}, 4)
			out, _ := mainFn.Add(ifOuts[0], one)
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{1, 2, 3, 4})
			defer bx.Finalize()

			for _, tc := range []struct {
				pred bool
				want []float32
			}{
				{true, []float32{0, -1, -2, -3}},
				{false, []float32{2, 3, 4, 5}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
				_ = bp.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("CapturedSingleBranchConsumedAndReused(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})

		// CapturedDonatedParameter exercises a donated input parameter captured by a single branch.
		t.Run("CapturedDonatedParameter", func(t *testing.T) {
			builder := b.Builder("test_if_captured_donated_param")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := trueBranch.Return([]compute.Value{x}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			zeros, _ := falseBranch.Constant([]float32{0, 0, 0, 0}, 4)
			if err := falseBranch.Return([]compute.Value{zeros}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			out, _ := mainFn.Neg(ifOuts[0])
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			for _, tc := range []struct {
				pred bool
				want []float32
			}{
				{true, []float32{-1, -2, -3, -4}},
				{false, []float32{0, 0, 0, 0}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				bx, _ := testutil.ToBuffer(b, []float32{1, 2, 3, 4})
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, []bool{false, true}, 0)
				_ = bp.Finalize()
				_ = bx.Finalize() // No-op after donation.
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("CapturedDonatedParameter(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})

		// ParallelSiblingsSharedCapture runs two sibling If ops sharing an owned captured value
		// across repeated iterations, exercising concurrent captured-buffer cleanup under -race.
		t.Run("ParallelSiblingsSharedCapture", func(t *testing.T) {
			builder := b.Builder("test_if_parallel_siblings_shared_capture")
			mainFn := builder.Main()
			x, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
			negX, _ := mainFn.Neg(x)
			pred, _ := mainFn.Constant([]bool{true})

			makeIf := func(addBias float32) compute.Value {
				tBranch, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure failed: %+v", err)
				}
				bias, _ := tBranch.Constant([]float32{addBias, addBias, addBias, addBias}, 4)
				tOut, _ := tBranch.Add(negX, bias)
				if err := tBranch.Return([]compute.Value{tOut}, nil); err != nil {
					t.Fatalf("tBranch.Return failed: %+v", err)
				}

				fBranch, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure failed: %+v", err)
				}
				if err := fBranch.Return([]compute.Value{negX}, nil); err != nil {
					t.Fatalf("fBranch.Return failed: %+v", err)
				}

				outs, err := mainFn.If(pred, tBranch, fBranch)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("If not implemented: %v", err)
					}
					t.Fatalf("If failed: %+v", err)
				}
				return outs[0]
			}

			sum, _ := mainFn.Add(makeIf(1), makeIf(2))
			if err := mainFn.Return([]compute.Value{sum}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{1, 2, 3, 4})
			defer bx.Finalize()
			// (-x + 1) + (-x + 2) = -2x + 3
			want := []float32{1, -1, -3, -5}
			for iter := range 50 {
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				if err != nil {
					t.Fatalf("iter %d Execute failed: %+v", iter, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("iter %d FromBuffer failed: %+v", iter, err)
				}
				if ok, diff := testutil.IsEqual(want, got); !ok {
					t.Fatalf("iter %d mismatch:\n%s", iter, diff)
				}
			}
		})

		// CapturedParentOnlyOps exercises operations inside If branches whose operands are all
		// captured from the parent scope (binary ops, unary ops, and scalar broadcasting),
		// ensuring they execute inside the branch closure and can be returned from it.
		t.Run("CapturedParentOnlyOps", func(t *testing.T) {
			builder := b.Builder("test_if_captured_parent_only_ops")
			mainFn := builder.Main()
			pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			if err != nil {
				t.Fatalf("Parameter(pred) failed: %+v", err)
			}
			x, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}
			y, err := mainFn.Parameter("y", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("Parameter(y) failed: %+v", err)
			}
			scale, err := mainFn.Parameter("scale", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("Parameter(scale) failed: %+v", err)
			}

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			quot, err := trueBranch.Div(x, y)
			if err != nil {
				t.Fatalf("trueBranch.Div failed: %+v", err)
			}
			scaled, err := trueBranch.Mul(quot, scale)
			if err != nil {
				t.Fatalf("trueBranch.Mul failed: %+v", err)
			}
			negX, err := trueBranch.Neg(x)
			if err != nil {
				t.Fatalf("trueBranch.Neg failed: %+v", err)
			}
			if err := trueBranch.Return([]compute.Value{scaled, negX}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			prod, err := falseBranch.Mul(x, y)
			if err != nil {
				t.Fatalf("falseBranch.Mul failed: %+v", err)
			}
			shifted, err := falseBranch.Add(prod, scale)
			if err != nil {
				t.Fatalf("falseBranch.Add failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{shifted, y}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			if err := mainFn.Return(ifOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with If not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, []float32{6, 12, 18})
			by, _ := testutil.ToBuffer(b, []float32{2, 3, 6})
			bScale, _ := testutil.ToBuffer(b, float32(10))
			defer bx.Finalize()
			defer by.Finalize()
			defer bScale.Finalize()

			for _, tc := range []struct {
				pred  bool
				want0 []float32
				want1 []float32
			}{
				{true, []float32{30, 40, 30}, []float32{-6, -12, -18}},
				{false, []float32{22, 46, 118}, []float32{2, 3, 6}},
			} {
				bp, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bp, bx, by, bScale}, nil, 0)
				_ = bp.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got0, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v, 0) failed: %+v", tc.pred, err)
				}
				got1, err := testutil.FromBuffer(b, outs[1])
				_ = outs[1].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v, 1) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want0, got0); !ok {
					t.Errorf("CapturedParentOnlyOps(pred=%v) out0 mismatch:\n%s", tc.pred, diff)
				}
				if ok, diff := testutil.IsEqual(tc.want1, got1); !ok {
					t.Errorf("CapturedParentOnlyOps(pred=%v) out1 mismatch:\n%s", tc.pred, diff)
				}
			}
		})
	})

	t.Run("While", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeWhile)

		// BasicWithCapturedComputedValues captures owned computed values (not constants) in both
		// cond and body closures, verifying captured buffers survive across multiple iterations.
		t.Run("BasicWithCapturedComputedValues", func(t *testing.T) {
			builder := b.Builder("test_while_captured_computed")
			mainFn := builder.Main()
			initCounter, _ := mainFn.Parameter("counter", shapes.Make(dtypes.Float32), nil)
			negStep, _ := mainFn.Parameter("neg_step", shapes.Make(dtypes.Float32), nil)
			negLimit, _ := mainFn.Parameter("neg_limit", shapes.Make(dtypes.Float32), nil)
			step, _ := mainFn.Neg(negStep)
			limit, _ := mainFn.Neg(negLimit)

			cond, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			cParam, _ := cond.Parameter("c", shapes.Make(dtypes.Float32), nil)
			lt, _ := cond.LessThan(cParam, limit)
			if err := cond.Return([]compute.Value{lt}, nil); err != nil {
				t.Fatalf("cond.Return failed: %+v", err)
			}

			body, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			bParam, _ := body.Parameter("c", shapes.Make(dtypes.Float32), nil)
			next, _ := body.Add(bParam, step)
			if err := body.Return([]compute.Value{next}, nil); err != nil {
				t.Fatalf("body.Return failed: %+v", err)
			}

			whileOuts, err := mainFn.While(cond, body, initCounter)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("While not implemented: %v", err)
				}
				t.Fatalf("While failed: %+v", err)
			}
			one, _ := mainFn.Constant([]float32{1})
			out, _ := mainFn.Add(whileOuts[0], one)
			if err := mainFn.Return([]compute.Value{out}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with While not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bCounter, _ := testutil.ToBuffer(b, float32(0))
			bNegStep, _ := testutil.ToBuffer(b, float32(-1))
			bNegLimit, _ := testutil.ToBuffer(b, float32(-5))
			defer bCounter.Finalize()
			defer bNegStep.Finalize()
			defer bNegLimit.Finalize()

			outs, err := exec.Execute([]compute.Buffer{bCounter, bNegStep, bNegLimit}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			got, err := testutil.FromBuffer(b, outs[0])
			_ = outs[0].Finalize()
			if err != nil {
				t.Fatalf("FromBuffer failed: %+v", err)
			}
			if ok, diff := testutil.IsEqual(float32(6), got); !ok {
				t.Errorf("While output mismatch:\n%s", diff)
			}
		})

		// ParallelSiblingsSharedCapture runs two sibling While ops sharing owned computed captures
		// across repeated iterations, exercising concurrent captured-buffer cleanup under -race.
		t.Run("ParallelSiblingsSharedCapture", func(t *testing.T) {
			builder := b.Builder("test_while_parallel_siblings_shared_capture")
			mainFn := builder.Main()
			initCounter, _ := mainFn.Parameter("counter", shapes.Make(dtypes.Float32), nil)
			negStep, _ := mainFn.Parameter("neg_step", shapes.Make(dtypes.Float32), nil)
			step, _ := mainFn.Neg(negStep)
			limit, _ := mainFn.Constant([]float32{4})

			makeWhile := func() compute.Value {
				cond, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure failed: %+v", err)
				}
				cParam, _ := cond.Parameter("c", shapes.Make(dtypes.Float32), nil)
				lt, _ := cond.LessThan(cParam, limit)
				if err := cond.Return([]compute.Value{lt}, nil); err != nil {
					t.Fatalf("cond.Return failed: %+v", err)
				}

				body, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure failed: %+v", err)
				}
				bParam, _ := body.Parameter("c", shapes.Make(dtypes.Float32), nil)
				next, _ := body.Add(bParam, step)
				if err := body.Return([]compute.Value{next}, nil); err != nil {
					t.Fatalf("body.Return failed: %+v", err)
				}

				outs, err := mainFn.While(cond, body, initCounter)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("While not implemented: %v", err)
					}
					t.Fatalf("While failed: %+v", err)
				}
				return outs[0]
			}

			sum, _ := mainFn.Add(makeWhile(), makeWhile())
			if err := mainFn.Return([]compute.Value{sum}, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with While not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bCounter, _ := testutil.ToBuffer(b, float32(0))
			bNegStep, _ := testutil.ToBuffer(b, float32(-1))
			defer bCounter.Finalize()
			defer bNegStep.Finalize()

			for iter := range 50 {
				outs, err := exec.Execute([]compute.Buffer{bCounter, bNegStep}, nil, 0)
				if err != nil {
					t.Fatalf("iter %d Execute failed: %+v", iter, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("iter %d FromBuffer failed: %+v", iter, err)
				}
				if ok, diff := testutil.IsEqual(float32(8), got); !ok {
					t.Fatalf("iter %d mismatch:\n%s", iter, diff)
				}
			}
		})

		// CapturedLoopInvariants exercises While closures capturing loop-invariant values from the
		// parent scope across binary ops (including Div and scalar broadcasting), parent-only ops,
		// and closure parameters that reuse the same name as a captured parent parameter.
		t.Run("CapturedLoopInvariants", func(t *testing.T) {
			builder := b.Builder("test_while_captured_loop_invariants")
			mainFn := builder.Main()
			x, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}
			divisor, err := mainFn.Parameter("divisor", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("Parameter(divisor) failed: %+v", err)
			}
			limit, err := mainFn.Parameter("limit", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("Parameter(limit) failed: %+v", err)
			}
			vec, err := mainFn.Parameter("vec", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("Parameter(vec) failed: %+v", err)
			}
			initAcc, err := mainFn.Constant([]float32{0, 0, 0}, 3)
			if err != nil {
				t.Fatalf("Constant(initAcc) failed: %+v", err)
			}

			cond, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			// Reuse parameter name "x" to verify closure params don't shadow parent SSA captures.
			cX, err := cond.Parameter("x", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("cond.Parameter(x) failed: %+v", err)
			}
			if _, err := cond.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil); err != nil {
				t.Fatalf("cond.Parameter(acc) failed: %+v", err)
			}
			gt, err := cond.GreaterThan(cX, limit)
			if err != nil {
				t.Fatalf("cond.GreaterThan failed: %+v", err)
			}
			if err := cond.Return([]compute.Value{gt}, nil); err != nil {
				t.Fatalf("cond.Return failed: %+v", err)
			}

			body, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			// Reuse parameter name "x" while also capturing parent's "x".
			bX, err := body.Parameter("x", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("body.Parameter(x) failed: %+v", err)
			}
			bAcc, err := body.Parameter("acc", shapes.Make(dtypes.Float32, 3), nil)
			if err != nil {
				t.Fatalf("body.Parameter(acc) failed: %+v", err)
			}
			nextX, err := body.Div(bX, divisor)
			if err != nil {
				t.Fatalf("body.Div(bX, divisor) failed: %+v", err)
			}
			parentHalf, err := body.Div(x, divisor)
			if err != nil {
				t.Fatalf("body.Div(parent x, divisor) failed: %+v", err)
			}
			scaledVec, err := body.Mul(vec, nextX)
			if err != nil {
				t.Fatalf("body.Mul(vec, nextX) failed: %+v", err)
			}
			term, err := body.Add(scaledVec, parentHalf)
			if err != nil {
				t.Fatalf("body.Add(scaledVec, parentHalf) failed: %+v", err)
			}
			nextAcc, err := body.Add(bAcc, term)
			if err != nil {
				t.Fatalf("body.Add(bAcc, term) failed: %+v", err)
			}
			if err := body.Return([]compute.Value{nextX, nextAcc}, nil); err != nil {
				t.Fatalf("body.Return failed: %+v", err)
			}

			whileOuts, err := mainFn.While(cond, body, x, initAcc)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("While not implemented: %v", err)
				}
				t.Fatalf("While failed: %+v", err)
			}
			if err := mainFn.Return(whileOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile with While not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bx, _ := testutil.ToBuffer(b, float32(16))
			bDiv, _ := testutil.ToBuffer(b, float32(2))
			bLim, _ := testutil.ToBuffer(b, float32(1))
			bVec, _ := testutil.ToBuffer(b, []float32{1, 2, 3})
			defer bx.Finalize()
			defer bDiv.Finalize()
			defer bLim.Finalize()
			defer bVec.Finalize()

			outs, err := exec.Execute([]compute.Buffer{bx, bDiv, bLim, bVec}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			gotX, err := testutil.FromBuffer(b, outs[0])
			_ = outs[0].Finalize()
			if err != nil {
				t.Fatalf("FromBuffer(x) failed: %+v", err)
			}
			gotAcc, err := testutil.FromBuffer(b, outs[1])
			_ = outs[1].Finalize()
			if err != nil {
				t.Fatalf("FromBuffer(acc) failed: %+v", err)
			}
			// Iterations: nextX = 8, 4, 2, 1; parentHalf = 16/2 = 8 each iteration.
			// Sum(nextX) = 15, Sum(parentHalf) = 32 -> acc = [1*15+32, 2*15+32, 3*15+32] = [47, 62, 77].
			if ok, diff := testutil.IsEqual(float32(1), gotX); !ok {
				t.Errorf("CapturedLoopInvariants final x mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([]float32{47, 62, 77}, gotAcc); !ok {
				t.Errorf("CapturedLoopInvariants final acc mismatch:\n%s", diff)
			}
		})
	})

	t.Run("NestedControlFlowCapture", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeIf)
		testutil.SkipIfMissing(t, b, compute.OpTypeWhile)

		t.Run("IfInsideWhile", func(t *testing.T) {
			builder := b.Builder("test_if_inside_while_capture")
			mainFn := builder.Main()
			initVal, _ := mainFn.Parameter("init", shapes.Make(dtypes.Float32), nil)
			limit, _ := mainFn.Parameter("limit", shapes.Make(dtypes.Float32), nil)
			factor, _ := mainFn.Parameter("factor", shapes.Make(dtypes.Float32), nil)
			useMul, _ := mainFn.Parameter("use_mul", shapes.Make(dtypes.Bool), nil)

			cond, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			cVal, _ := cond.Parameter("v", shapes.Make(dtypes.Float32), nil)
			lt, err := cond.LessThan(cVal, limit)
			if err != nil {
				t.Fatalf("cond.LessThan failed: %+v", err)
			}
			if err := cond.Return([]compute.Value{lt}, nil); err != nil {
				t.Fatalf("cond.Return failed: %+v", err)
			}

			body, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			bVal, _ := body.Parameter("v", shapes.Make(dtypes.Float32), nil)

			trueBranch, err := body.Closure()
			if err != nil {
				t.Fatalf("body.Closure(true) failed: %+v", err)
			}
			mulRes, err := trueBranch.Mul(bVal, factor)
			if err != nil {
				t.Fatalf("trueBranch.Mul failed: %+v", err)
			}
			if err := trueBranch.Return([]compute.Value{mulRes}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := body.Closure()
			if err != nil {
				t.Fatalf("body.Closure(false) failed: %+v", err)
			}
			addRes, err := falseBranch.Add(bVal, factor)
			if err != nil {
				t.Fatalf("falseBranch.Add failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{addRes}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := body.If(useMul, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("nested If not implemented: %v", err)
				}
				t.Fatalf("body.If failed: %+v", err)
			}
			if err := body.Return(ifOuts, nil); err != nil {
				t.Fatalf("body.Return failed: %+v", err)
			}

			whileOuts, err := mainFn.While(cond, body, initVal)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("While not implemented: %v", err)
				}
				t.Fatalf("mainFn.While failed: %+v", err)
			}
			if err := mainFn.Return(whileOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile failed (not implemented): %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bInit, _ := testutil.ToBuffer(b, float32(1))
			bLim, _ := testutil.ToBuffer(b, float32(4))
			bFactor, _ := testutil.ToBuffer(b, float32(2))
			defer bInit.Finalize()
			defer bLim.Finalize()
			defer bFactor.Finalize()

			for _, tc := range []struct {
				useMul bool
				want   float32
			}{
				{true, 4},  // 1 -> 2 -> 4
				{false, 5}, // 1 -> 3 -> 5
			} {
				bPred, _ := testutil.ToBuffer(b, tc.useMul)
				outs, err := exec.Execute([]compute.Buffer{bInit, bLim, bFactor, bPred}, nil, 0)
				_ = bPred.Finalize()
				if err != nil {
					t.Fatalf("Execute(useMul=%v) failed: %+v", tc.useMul, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(useMul=%v) failed: %+v", tc.useMul, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("IfInsideWhile(useMul=%v) mismatch:\n%s", tc.useMul, diff)
				}
			}
		})

		t.Run("WhileInsideIf", func(t *testing.T) {
			builder := b.Builder("test_while_inside_if_capture")
			mainFn := builder.Main()
			pred, _ := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			initVal, _ := mainFn.Parameter("init", shapes.Make(dtypes.Float32), nil)
			step, _ := mainFn.Parameter("step", shapes.Make(dtypes.Float32), nil)
			limit, _ := mainFn.Parameter("limit", shapes.Make(dtypes.Float32), nil)

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure failed: %+v", err)
			}
			cond, err := trueBranch.Closure()
			if err != nil {
				t.Fatalf("trueBranch.Closure(cond) failed: %+v", err)
			}
			cVal, _ := cond.Parameter("v", shapes.Make(dtypes.Float32), nil)
			lt, err := cond.LessThan(cVal, limit)
			if err != nil {
				t.Fatalf("cond.LessThan failed: %+v", err)
			}
			if err := cond.Return([]compute.Value{lt}, nil); err != nil {
				t.Fatalf("cond.Return failed: %+v", err)
			}

			body, err := trueBranch.Closure()
			if err != nil {
				t.Fatalf("trueBranch.Closure(body) failed: %+v", err)
			}
			bVal, _ := body.Parameter("v", shapes.Make(dtypes.Float32), nil)
			nextVal, err := body.Add(bVal, step)
			if err != nil {
				t.Fatalf("body.Add failed: %+v", err)
			}
			if err := body.Return([]compute.Value{nextVal}, nil); err != nil {
				t.Fatalf("body.Return failed: %+v", err)
			}

			whileOuts, err := trueBranch.While(cond, body, initVal)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("nested While not implemented: %v", err)
				}
				t.Fatalf("trueBranch.While failed: %+v", err)
			}
			if err := trueBranch.Return(whileOuts, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{initVal}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If not implemented: %v", err)
				}
				t.Fatalf("mainFn.If failed: %+v", err)
			}
			if err := mainFn.Return(ifOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}

			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile failed (not implemented): %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			bInit, _ := testutil.ToBuffer(b, float32(0))
			bStep, _ := testutil.ToBuffer(b, float32(2))
			bLim, _ := testutil.ToBuffer(b, float32(6))
			defer bInit.Finalize()
			defer bStep.Finalize()
			defer bLim.Finalize()

			for _, tc := range []struct {
				pred bool
				want float32
			}{
				{true, 6},
				{false, 0},
			} {
				bPred, _ := testutil.ToBuffer(b, tc.pred)
				outs, err := exec.Execute([]compute.Buffer{bPred, bInit, bStep, bLim}, nil, 0)
				_ = bPred.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v) failed: %+v", tc.pred, err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(pred=%v) failed: %+v", tc.pred, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("WhileInsideIf(pred=%v) mismatch:\n%s", tc.pred, diff)
				}
			}
		})
	})

	// ReductionsInClosures uses the same reduction (same op and dtype) in the main function and in both
	// branches of an If. Backends that lower reductions to cached sub-computations (e.g.: the StableHLO
	// regions of XLA's reduce, select_and_scatter) must not share them across functions or closures.
	t.Run("ReductionsInClosures", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeIf)
		testutil.SkipIfMissing(t, b, compute.OpTypeNeg)
		for _, tc := range []struct {
			name   string
			opType compute.OpType
			reduce func(f compute.Function, x compute.Value) (compute.Value, error)
			// wantPos and wantNeg are the expected results of reduce(x) and reduce(-x), for x=[1, 2, 3].
			wantPos, wantNeg any
		}{
			{
				name:   "ReduceSum",
				opType: compute.OpTypeReduceSum,
				reduce: func(f compute.Function, x compute.Value) (compute.Value, error) {
					return f.ReduceSum(x)
				},
				wantPos: float32(6),
				wantNeg: float32(-6),
			},
			{
				name:   "ArgMinMax",
				opType: compute.OpTypeArgMinMax,
				reduce: func(f compute.Function, x compute.Value) (compute.Value, error) {
					return f.ArgMinMax(x, 0, dtypes.Int32, false)
				},
				wantPos: int32(2),
				wantNeg: int32(0),
			},
			{
				name:   "SelectAndScatterMax",
				opType: compute.OpTypeSelectAndScatterMax,
				reduce: func(f compute.Function, x compute.Value) (compute.Value, error) {
					source, err := f.Constant([]float32{10}, 1)
					if err != nil {
						return nil, err
					}
					return f.SelectAndScatterMax(x, source, []int{3}, []int{3}, nil)
				},
				wantPos: []float32{0, 0, 10},
				wantNeg: []float32{10, 0, 0},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				testutil.SkipIfMissing(t, b, tc.opType)
				builder := b.Builder("test_reductions_in_closures_" + tc.name)
				mainFn := builder.Main()
				pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
				if err != nil {
					t.Fatalf("Parameter(pred) failed: %+v", err)
				}
				x, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
				if err != nil {
					t.Fatalf("Parameter(x) failed: %+v", err)
				}
				mainOut, err := tc.reduce(mainFn, x)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("%s not implemented: %v", tc.name, err)
					}
					t.Fatalf("%s in main function failed: %+v", tc.name, err)
				}

				trueBranch, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure failed: %+v", err)
				}
				tOut, err := tc.reduce(trueBranch, x)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("%s in If true branch not implemented: %v", tc.name, err)
					}
					t.Fatalf("%s in If true branch failed: %+v", tc.name, err)
				}
				if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
					t.Fatalf("trueBranch.Return failed: %+v", err)
				}

				falseBranch, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure failed: %+v", err)
				}
				negX, err := falseBranch.Neg(x)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Neg in If false branch not implemented: %v", err)
					}
					t.Fatalf("Neg in If false branch failed: %+v", err)
				}
				fOut, err := tc.reduce(falseBranch, negX)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("%s in If false branch not implemented: %v", tc.name, err)
					}
					t.Fatalf("%s in If false branch failed: %+v", tc.name, err)
				}
				if err := falseBranch.Return([]compute.Value{fOut}, nil); err != nil {
					t.Fatalf("falseBranch.Return failed: %+v", err)
				}

				ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("If not implemented: %v", err)
					}
					t.Fatalf("If failed: %+v", err)
				}
				if err := mainFn.Return([]compute.Value{mainOut, ifOuts[0]}, nil); err != nil {
					t.Fatalf("mainFn.Return failed: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Compile with If not implemented: %v", err)
					}
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				bx, err := testutil.ToBuffer(b, []float32{1, 2, 3})
				if err != nil {
					t.Fatalf("ToBuffer(x) failed: %+v", err)
				}
				defer bx.Finalize()
				for _, predValue := range []bool{true, false} {
					bp, err := testutil.ToBuffer(b, predValue)
					if err != nil {
						t.Fatalf("ToBuffer(pred=%v) failed: %+v", predValue, err)
					}
					outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
					_ = bp.Finalize()
					if err != nil {
						t.Fatalf("Execute(pred=%v) failed: %+v", predValue, err)
					}
					wantIf := tc.wantNeg
					if predValue {
						wantIf = tc.wantPos
					}
					for i, want := range []any{tc.wantPos, wantIf} {
						got, err := testutil.FromBuffer(b, outs[i])
						_ = outs[i].Finalize()
						if err != nil {
							t.Fatalf("FromBuffer(pred=%v, output #%d) failed: %+v", predValue, i, err)
						}
						if ok, diff := testutil.IsEqual(want, got); !ok {
							t.Errorf("%s(pred=%v) output #%d mismatch:\n%s", tc.name, predValue, i, diff)
						}
					}
				}
			})
		}
	})

	t.Run("DynamicCapturedTensors", func(t *testing.T) {
		testutil.SkipIfMissingDynamicShapes(t, b)

		t.Run("If", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeIf)
			testutil.SkipIfMissing(t, b, compute.OpTypeAdd)
			testutil.SkipIfMissing(t, b, compute.OpTypeMul)

			dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
			builder := b.Builder("test_if_dynamic_capture")
			mainFn := builder.Main()

			pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
			if err != nil {
				t.Fatalf("Parameter(pred) failed: %+v", err)
			}
			x, err := mainFn.Parameter("x", dynShape, nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}

			trueBranch, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure(true) failed: %+v", err)
			}
			tOut, err := trueBranch.Add(x, x)
			if err != nil {
				t.Fatalf("trueBranch.Add failed: %+v", err)
			}
			if err := trueBranch.Return([]compute.Value{tOut}, nil); err != nil {
				t.Fatalf("trueBranch.Return failed: %+v", err)
			}

			falseBranch, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure(false) failed: %+v", err)
			}
			three, err := falseBranch.Constant([]float32{3})
			if err != nil {
				t.Fatalf("falseBranch.Constant failed: %+v", err)
			}
			fOut, err := falseBranch.Mul(x, three)
			if err != nil {
				t.Fatalf("falseBranch.Mul failed: %+v", err)
			}
			if err := falseBranch.Return([]compute.Value{fOut}, nil); err != nil {
				t.Fatalf("falseBranch.Return failed: %+v", err)
			}

			ifOuts, err := mainFn.If(pred, trueBranch, falseBranch)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("If with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("If failed: %+v", err)
			}
			if err := mainFn.Return(ifOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile If with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			for _, tc := range []struct {
				pred bool
				x    [][]float32
				want [][]float32
			}{
				{pred: true, x: [][]float32{{1, 2}, {3, 4}}, want: [][]float32{{2, 4}, {6, 8}}},
				{pred: false, x: [][]float32{{1, 2}, {3, 4}}, want: [][]float32{{3, 6}, {9, 12}}},
				{pred: true, x: [][]float32{{1, 2}, {3, 4}, {5, 6}}, want: [][]float32{{2, 4}, {6, 8}, {10, 12}}},
				{pred: false, x: [][]float32{{1, 2}, {3, 4}, {5, 6}}, want: [][]float32{{3, 6}, {9, 12}, {15, 18}}},
			} {
				bp, err := testutil.ToBuffer(b, tc.pred)
				if err != nil {
					t.Fatalf("ToBuffer(pred) failed: %+v", err)
				}
				bx, err := testutil.ToBuffer(b, tc.x)
				if err != nil {
					_ = bp.Finalize()
					t.Fatalf("ToBuffer(x) failed: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{bp, bx}, nil, 0)
				_ = bp.Finalize()
				_ = bx.Finalize()
				if err != nil {
					t.Fatalf("Execute(pred=%v, batch=%d) failed: %+v", tc.pred, len(tc.x), err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer failed: %+v", err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("If(pred=%v, batch=%d) mismatch:\n%s", tc.pred, len(tc.x), diff)
				}
			}
		})

		t.Run("While", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeWhile)
			testutil.SkipIfMissing(t, b, compute.OpTypeDynamicDimensionSize)
			testutil.SkipIfMissing(t, b, compute.OpTypeReduceSum)
			testutil.SkipIfMissing(t, b, compute.OpTypeLessThan)
			testutil.SkipIfMissing(t, b, compute.OpTypeAdd)

			dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2}, []string{"batch", ""})
			builder := b.Builder("test_while_dynamic_capture")
			mainFn := builder.Main()

			x, err := mainFn.Parameter("x", dynShape, nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}
			initIter, err := mainFn.Constant([]int64{0})
			if err != nil {
				t.Fatalf("Constant(0) failed: %+v", err)
			}
			initAcc, err := mainFn.Constant([]float32{0})
			if err != nil {
				t.Fatalf("Constant(0.0) failed: %+v", err)
			}

			// Loop state is purely static (iter, acc); dynamic x enters only as a captured value.
			cond, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure(cond) failed: %+v", err)
			}
			cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int64), nil)
			if err != nil {
				t.Fatalf("cond.Parameter(iter) failed: %+v", err)
			}
			if _, err := cond.Parameter("acc", shapes.Make(dtypes.Float32), nil); err != nil {
				t.Fatalf("cond.Parameter(acc) failed: %+v", err)
			}
			batchSize, err := cond.DynamicDimensionSize(x, 0)
			if err != nil {
				t.Fatalf("cond.DynamicDimensionSize failed: %+v", err)
			}
			cRes, err := cond.LessThan(cIter, batchSize)
			if err != nil {
				t.Fatalf("cond.LessThan failed: %+v", err)
			}
			if err := cond.Return([]compute.Value{cRes}, nil); err != nil {
				t.Fatalf("cond.Return failed: %+v", err)
			}

			body, err := mainFn.Closure()
			if err != nil {
				t.Fatalf("Closure(body) failed: %+v", err)
			}
			bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int64), nil)
			if err != nil {
				t.Fatalf("body.Parameter(iter) failed: %+v", err)
			}
			bAcc, err := body.Parameter("acc", shapes.Make(dtypes.Float32), nil)
			if err != nil {
				t.Fatalf("body.Parameter(acc) failed: %+v", err)
			}
			sumX, err := body.ReduceSum(x, 0, 1)
			if err != nil {
				t.Fatalf("body.ReduceSum failed: %+v", err)
			}
			newAcc, err := body.Add(bAcc, sumX)
			if err != nil {
				t.Fatalf("body.Add(acc) failed: %+v", err)
			}
			one, err := body.Constant([]int64{1})
			if err != nil {
				t.Fatalf("body.Constant(1) failed: %+v", err)
			}
			newIter, err := body.Add(bIter, one)
			if err != nil {
				t.Fatalf("body.Add(iter) failed: %+v", err)
			}
			if err := body.Return([]compute.Value{newIter, newAcc}, nil); err != nil {
				t.Fatalf("body.Return failed: %+v", err)
			}

			whileOuts, err := mainFn.While(cond, body, initIter, initAcc)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("While with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("While failed: %+v", err)
			}
			if err := mainFn.Return(whileOuts, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile While with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			for _, tc := range []struct {
				x        [][]float32
				wantIter int64
				wantAcc  float32
			}{
				// batch=2: sum(x)=10, 2 iterations -> acc=20
				{x: [][]float32{{1, 2}, {3, 4}}, wantIter: 2, wantAcc: 20},
				// batch=3: sum(x)=21, 3 iterations -> acc=63
				{x: [][]float32{{1, 2}, {3, 4}, {5, 6}}, wantIter: 3, wantAcc: 63},
			} {
				bx, err := testutil.ToBuffer(b, tc.x)
				if err != nil {
					t.Fatalf("ToBuffer(x) failed: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{bx}, nil, 0)
				_ = bx.Finalize()
				if err != nil {
					t.Fatalf("Execute(batch=%d) failed: %+v", len(tc.x), err)
				}
				gotIter, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(iter) failed: %+v", err)
				}
				gotAcc, err := testutil.FromBuffer(b, outs[1])
				_ = outs[1].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer(acc) failed: %+v", err)
				}
				if ok, diff := testutil.IsEqual(tc.wantIter, gotIter); !ok {
					t.Errorf("While(batch=%d) iter mismatch:\n%s", len(tc.x), diff)
				}
				if ok, diff := testutil.IsEqual(tc.wantAcc, gotAcc); !ok {
					t.Errorf("While(batch=%d) acc mismatch:\n%s", len(tc.x), diff)
				}
			}
		})

		t.Run("WhileVaryingShape", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeWhile)
			testutil.SkipIfMissing(t, b, compute.OpTypeConcatenate)
			testutil.SkipIfMissing(t, b, compute.OpTypeAdd)
			testutil.SkipIfMissing(t, b, compute.OpTypeLessThan)
			testutil.SkipIfMissing(t, b, compute.OpTypeReshape)
			testutil.SkipIfMissing(t, b, compute.OpTypeReduceSum)

			t.Run("Growing1DHistory", func(t *testing.T) {
				builder := b.Builder("test_while_varying_1d")
				mainFn := builder.Main()

				steps, err := mainFn.Parameter("steps", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("Parameter(steps) failed: %+v", err)
				}
				initIter, err := mainFn.Constant([]int64{0})
				if err != nil {
					t.Fatalf("Constant(initIter) failed: %+v", err)
				}
				initHist, err := mainFn.Constant([]int64{10}, 1)
				if err != nil {
					t.Fatalf("Constant(initHist) failed: %+v", err)
				}

				histParamShape := shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim}, []string{"hist_len"})

				cond, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure(cond) failed: %+v", err)
				}
				cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("cond.Parameter(iter) failed: %+v", err)
				}
				if _, err := cond.Parameter("hist", histParamShape, nil); err != nil {
					t.Fatalf("cond.Parameter(hist) failed: %+v", err)
				}
				keepGoing, err := cond.LessThan(cIter, steps)
				if err != nil {
					t.Fatalf("cond.LessThan failed: %+v", err)
				}
				if err := cond.Return([]compute.Value{keepGoing}, nil); err != nil {
					t.Fatalf("cond.Return failed: %+v", err)
				}

				body, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure(body) failed: %+v", err)
				}
				bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("body.Parameter(iter) failed: %+v", err)
				}
				bHist, err := body.Parameter("hist", histParamShape, nil)
				if err != nil {
					t.Fatalf("body.Parameter(hist) failed: %+v", err)
				}
				one, err := body.Constant([]int64{1})
				if err != nil {
					t.Fatalf("body.Constant(1) failed: %+v", err)
				}
				nextIter, err := body.Add(bIter, one)
				if err != nil {
					t.Fatalf("body.Add(iter) failed: %+v", err)
				}
				elem, err := body.Reshape(nextIter, 1)
				if err != nil {
					t.Fatalf("body.Reshape(nextIter) failed: %+v", err)
				}
				nextHist, err := body.Concatenate(0, bHist, elem)
				if err != nil {
					t.Fatalf("body.Concatenate failed: %+v", err)
				}
				if err := body.Return([]compute.Value{nextIter, nextHist}, nil); err != nil {
					t.Fatalf("body.Return failed: %+v", err)
				}

				whileOuts, err := mainFn.While(cond, body, initIter, initHist)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("While with varying state shape not implemented: %v", err)
					}
					t.Fatalf("mainFn.While failed: %+v", err)
				}
				// Also verify downstream op on varying-shape output.
				histSum, err := mainFn.ReduceSum(whileOuts[1], 0)
				if err != nil {
					t.Fatalf("mainFn.ReduceSum failed: %+v", err)
				}
				if err := mainFn.Return([]compute.Value{whileOuts[1], histSum}, nil); err != nil {
					t.Fatalf("mainFn.Return failed: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Compile While with varying state shape not implemented: %v", err)
					}
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				for _, tc := range []struct {
					steps    int64
					wantHist []int64
					wantSum  int64
				}{
					{steps: 0, wantHist: []int64{10}, wantSum: 10},
					{steps: 1, wantHist: []int64{10, 1}, wantSum: 11},
					{steps: 4, wantHist: []int64{10, 1, 2, 3, 4}, wantSum: 20},
				} {
					bSteps, err := testutil.ToBuffer(b, tc.steps)
					if err != nil {
						t.Fatalf("ToBuffer(steps) failed: %+v", err)
					}
					outs, err := exec.Execute([]compute.Buffer{bSteps}, nil, 0)
					_ = bSteps.Finalize()
					if err != nil {
						t.Fatalf("Execute(steps=%d) failed: %+v", tc.steps, err)
					}
					gotHist, err := testutil.FromBuffer(b, outs[0])
					_ = outs[0].Finalize()
					if err != nil {
						_ = outs[1].Finalize()
						t.Fatalf("FromBuffer(hist) failed: %+v", err)
					}
					gotSum, err := testutil.FromBuffer(b, outs[1])
					_ = outs[1].Finalize()
					if err != nil {
						t.Fatalf("FromBuffer(sum) failed: %+v", err)
					}
					if ok, diff := testutil.IsEqual(tc.wantHist, gotHist); !ok {
						t.Errorf("WhileVaryingShape(steps=%d) hist mismatch:\n%s", tc.steps, diff)
					}
					if ok, diff := testutil.IsEqual(tc.wantSum, gotSum); !ok {
						t.Errorf("WhileVaryingShape(steps=%d) sum mismatch:\n%s", tc.steps, diff)
					}
				}
			})

			t.Run("GrowingKVCacheFromZeroWithDynamicBatch", func(t *testing.T) {
				// Simulates autoregressive KV cache growing from [batch=?, 2, 0, 3] by +1 each step.
				builder := b.Builder("test_while_varying_kv")
				mainFn := builder.Main()

				stepTokenShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 1, 3}, []string{"batch", "", "", ""})
				initKVShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 0, 3}, []string{"batch", "", "", ""})
				paramKVShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, shapes.DynamicDim, 3}, []string{"batch", "", "past", ""})

				steps, err := mainFn.Parameter("steps", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("Parameter(steps) failed: %+v", err)
				}
				stepTok, err := mainFn.Parameter("step_tok", stepTokenShape, nil)
				if err != nil {
					t.Fatalf("Parameter(step_tok) failed: %+v", err)
				}
				initKV, err := mainFn.Parameter("init_kv", initKVShape, nil)
				if err != nil {
					t.Fatalf("Parameter(init_kv) failed: %+v", err)
				}
				initIter, err := mainFn.Constant([]int64{0})
				if err != nil {
					t.Fatalf("Constant(initIter) failed: %+v", err)
				}

				cond, err := mainFn.Closure()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Closure not implemented: %v", err)
					}
					t.Fatalf("Closure(cond) failed: %+v", err)
				}
				cIter, err := cond.Parameter("iter", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("cond.Parameter(iter) failed: %+v", err)
				}
				if _, err := cond.Parameter("kv", paramKVShape, nil); err != nil {
					t.Fatalf("cond.Parameter(kv) failed: %+v", err)
				}
				keepGoing, err := cond.LessThan(cIter, steps)
				if err != nil {
					t.Fatalf("cond.LessThan failed: %+v", err)
				}
				if err := cond.Return([]compute.Value{keepGoing}, nil); err != nil {
					t.Fatalf("cond.Return failed: %+v", err)
				}

				body, err := mainFn.Closure()
				if err != nil {
					t.Fatalf("Closure(body) failed: %+v", err)
				}
				bIter, err := body.Parameter("iter", shapes.Make(dtypes.Int64), nil)
				if err != nil {
					t.Fatalf("body.Parameter(iter) failed: %+v", err)
				}
				bKV, err := body.Parameter("kv", paramKVShape, nil)
				if err != nil {
					t.Fatalf("body.Parameter(kv) failed: %+v", err)
				}
				one, err := body.Constant([]int64{1})
				if err != nil {
					t.Fatalf("body.Constant(1) failed: %+v", err)
				}
				nextIter, err := body.Add(bIter, one)
				if err != nil {
					t.Fatalf("body.Add(iter) failed: %+v", err)
				}
				nextKV, err := body.Concatenate(2, bKV, stepTok)
				if err != nil {
					t.Fatalf("body.Concatenate failed: %+v", err)
				}
				if err := body.Return([]compute.Value{nextIter, nextKV}, nil); err != nil {
					t.Fatalf("body.Return failed: %+v", err)
				}

				whileOuts, err := mainFn.While(cond, body, initIter, initKV)
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("While with varying KV cache not implemented: %v", err)
					}
					t.Fatalf("mainFn.While failed: %+v", err)
				}
				if err := mainFn.Return([]compute.Value{whileOuts[1]}, nil); err != nil {
					t.Fatalf("mainFn.Return failed: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					if compute.IsNotImplemented(err) {
						t.Skipf("Compile While with varying KV cache not implemented: %v", err)
					}
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()

				for _, tc := range []struct {
					batch int
					steps int64
				}{
					{batch: 1, steps: 0},
					{batch: 1, steps: 3},
					{batch: 2, steps: 2},
				} {
					tokData := make([]float32, tc.batch*2*1*3)
					for i := range tokData {
						tokData[i] = float32(i + 1)
					}
					bSteps, err := testutil.ToBuffer(b, tc.steps)
					if err != nil {
						t.Fatalf("ToBuffer(steps) failed: %+v", err)
					}
					bTok, err := b.BufferFromFlatData(0, tokData, shapes.Make(dtypes.Float32, tc.batch, 2, 1, 3))
					if err != nil {
						_ = bSteps.Finalize()
						t.Fatalf("BufferFromFlatData(tok) failed: %+v", err)
					}
					bInitKV, err := b.BufferFromFlatData(0, []float32{}, shapes.Make(dtypes.Float32, tc.batch, 2, 0, 3))
					if err != nil {
						_ = bSteps.Finalize()
						_ = bTok.Finalize()
						t.Fatalf("BufferFromFlatData(initKV) failed: %+v", err)
					}
					outs, err := exec.Execute([]compute.Buffer{bSteps, bTok, bInitKV}, nil, 0)
					_ = bSteps.Finalize()
					_ = bTok.Finalize()
					_ = bInitKV.Finalize()
					if err != nil {
						t.Fatalf("Execute(batch=%d, steps=%d) failed: %+v", tc.batch, tc.steps, err)
					}
					gotShape, err := outs[0].Shape()
					if err != nil {
						_ = outs[0].Finalize()
						t.Fatalf("Shape failed: %+v", err)
					}
					wantShape := shapes.Make(dtypes.Float32, tc.batch, 2, int(tc.steps), 3)
					if !gotShape.Equal(wantShape) {
						_ = outs[0].Finalize()
						t.Fatalf("WhileVaryingKV(batch=%d, steps=%d): got shape %s, want %s", tc.batch, tc.steps, gotShape, wantShape)
					}
					if tc.steps > 0 {
						gotFlat := make([]float32, wantShape.Size())
						if err := outs[0].ToFlatData(gotFlat); err != nil {
							_ = outs[0].Finalize()
							t.Fatalf("ToFlatData failed: %+v", err)
						}
						// Each head [b, h, t, d] should equal tokData[b, h, 0, d].
						for bi := range tc.batch {
							for hi := range 2 {
								for ti := range int(tc.steps) {
									for di := range 3 {
										gotV := gotFlat[((bi*2+hi)*int(tc.steps)+ti)*3+di]
										wantV := tokData[(bi*2+hi)*3+di]
										if gotV != wantV {
											t.Errorf("WhileVaryingKV(b=%d,h=%d,t=%d,d=%d)=%v, want %v", bi, hi, ti, di, gotV, wantV)
										}
									}
								}
							}
						}
					}
					_ = outs[0].Finalize()
				}
			})
		})

		t.Run("Sort", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeSort)
			testutil.SkipIfMissing(t, b, compute.OpTypeGather)
			testutil.SkipIfMissing(t, b, compute.OpTypeReshape)
			testutil.SkipIfMissing(t, b, compute.OpTypeAdd)
			testutil.SkipIfMissing(t, b, compute.OpTypeLessThan)

			nShape := shapes.MakeDynamic(dtypes.Int32, []int{shapes.DynamicDim}, []string{"n"})
			mShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim}, []string{"m"})
			builder := b.Builder("test_sort_dynamic_capture")
			mainFn := builder.Main()

			keys, err := mainFn.Parameter("keys", nShape, nil)
			if err != nil {
				t.Fatalf("Parameter(keys) failed: %+v", err)
			}
			scores, err := mainFn.Parameter("scores", mShape, nil)
			if err != nil {
				t.Fatalf("Parameter(scores) failed: %+v", err)
			}

			// Comparator has purely static scalar parameters and captures dynamic scores.
			comp, err := mainFn.Closure()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Closure not implemented: %v", err)
				}
				t.Fatalf("Closure(comp) failed: %+v", err)
			}
			lhs, err := comp.Parameter("lhs", shapes.Make(dtypes.Int32), nil)
			if err != nil {
				t.Fatalf("comp.Parameter(lhs) failed: %+v", err)
			}
			rhs, err := comp.Parameter("rhs", shapes.Make(dtypes.Int32), nil)
			if err != nil {
				t.Fatalf("comp.Parameter(rhs) failed: %+v", err)
			}
			doubledScores, err := comp.Add(scores, scores)
			if err != nil {
				t.Fatalf("comp.Add(scores, scores) failed: %+v", err)
			}
			lhsIdx, err := comp.Reshape(lhs, 1)
			if err != nil {
				t.Fatalf("comp.Reshape(lhs) failed: %+v", err)
			}
			rhsIdx, err := comp.Reshape(rhs, 1)
			if err != nil {
				t.Fatalf("comp.Reshape(rhs) failed: %+v", err)
			}
			lhsVal, err := comp.Gather(doubledScores, lhsIdx, 0, nil, []int{0}, []int{0}, []int{1}, false)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Gather with dynamic operand in Sort comparator not implemented: %v", err)
				}
				t.Fatalf("comp.Gather(lhs) failed: %+v", err)
			}
			rhsVal, err := comp.Gather(doubledScores, rhsIdx, 0, nil, []int{0}, []int{0}, []int{1}, false)
			if err != nil {
				t.Fatalf("comp.Gather(rhs) failed: %+v", err)
			}
			lt, err := comp.LessThan(lhsVal, rhsVal)
			if err != nil {
				t.Fatalf("comp.LessThan failed: %+v", err)
			}
			if err := comp.Return([]compute.Value{lt}, nil); err != nil {
				t.Fatalf("comp.Return failed: %+v", err)
			}

			sorted, err := mainFn.Sort(comp, 0, true, keys)
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Sort with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("Sort failed: %+v", err)
			}
			if err := mainFn.Return(sorted, nil); err != nil {
				t.Fatalf("mainFn.Return failed: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				if compute.IsNotImplemented(err) {
					t.Skipf("Compile Sort with dynamic capture not implemented: %v", err)
				}
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			for _, tc := range []struct {
				keys   []int32
				scores []float32
				want   []int32
			}{
				{keys: []int32{0, 1, 2, 3}, scores: []float32{10, 5, 1, 2}, want: []int32{2, 3, 1, 0}},
				{keys: []int32{0, 1, 2, 3, 4}, scores: []float32{3, 9, 2, 7, 4, 1}, want: []int32{2, 0, 4, 3, 1}},
				{keys: []int32{2, 0, 1}, scores: []float32{5, 1, 3}, want: []int32{1, 2, 0}},
			} {
				bk, err := testutil.ToBuffer(b, tc.keys)
				if err != nil {
					t.Fatalf("ToBuffer(keys) failed: %+v", err)
				}
				bs, err := testutil.ToBuffer(b, tc.scores)
				if err != nil {
					_ = bk.Finalize()
					t.Fatalf("ToBuffer(scores) failed: %+v", err)
				}
				outs, err := exec.Execute([]compute.Buffer{bk, bs}, nil, 0)
				_ = bk.Finalize()
				_ = bs.Finalize()
				if err != nil {
					t.Fatalf("Execute(n=%d, m=%d) failed: %+v", len(tc.keys), len(tc.scores), err)
				}
				got, err := testutil.FromBuffer(b, outs[0])
				_ = outs[0].Finalize()
				if err != nil {
					t.Fatalf("FromBuffer failed: %+v", err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("Sort(n=%d, m=%d) mismatch:\n%s", len(tc.keys), len(tc.scores), diff)
				}
			}
		})
	})
}
