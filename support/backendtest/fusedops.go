// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
	"github.com/gomlx/compute/support/xslices"
)

// tolerance for floating point comparison.
const fusedTestTolerance = 1e-6

// matmulFloat32Tolerance is a relaxed tolerance for multi-element Float32 matrix multiplications,
// accommodating accelerators with reduced-mantissa tensor cores (e.g. CUDA TF32's 10-bit mantissa, ~1e-3 relative precision)
// while still catching genuine mathematical or indexing errors.
const matmulFloat32Tolerance = 1e-2

func skipIfFusedNotImplemented(t *testing.T, b compute.Backend, err error) {
	t.Helper()
	if err != nil && compute.IsNotImplemented(err) {
		t.Skipf("Skipping unsupported fused op configuration on %q: %v", b.Name(), err)
	}
}

func TestFusedOps(t *testing.T, b compute.Backend) {
	t.Run("FusedSoftmax", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedSoftmax)
		t.Run("1D", func(t *testing.T) {
			input := []float32{1.0, 2.0, 3.0, 4.0}
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 0)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax failed: %+v", err)
			}
			// Known-correct softmax([1,2,3,4]).
			want := []float32{0.0320586, 0.0871443, 0.2368828, 0.6439143}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("Result not within delta %f:\n%s", fusedTestTolerance, diff)
			}
		})

		t.Run("2D", func(t *testing.T) {
			input := [][]float32{{1, 2, 3}, {4, 5, 6}}
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 1)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax failed: %+v", err)
			}
			gotSlice := got.([][]float32)
			// Each row should sum to 1.
			for row := range 2 {
				sum := gotSlice[row][0] + gotSlice[row][1] + gotSlice[row][2]
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, fusedTestTolerance); !ok {
					t.Errorf("row %d: result not within delta %f:\n%s", row, fusedTestTolerance, diff)
				}
			}
		})

		t.Run("LargeAndRemainder", func(t *testing.T) {
			const numRows, rowSize = 3, 37
			input := make([][]float32, numRows)
			for r := range numRows {
				input[r] = make([]float32, rowSize)
				for c := range rowSize {
					input[r][c] = float32(r*10 + c%7)
				}
			}
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 1)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax failed: %+v", err)
			}
			gotSlice := got.([][]float32)
			for r := range numRows {
				var sum float32
				for c := range rowSize {
					sum += gotSlice[r][c]
				}
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, fusedTestTolerance); !ok {
					t.Errorf("row %d: sum %f not within delta %f:\n%s", r, sum, fusedTestTolerance, diff)
				}
			}
		})

		t.Run("NegativeAxis", func(t *testing.T) {
			builder := b.Builder("fused_test")
			mainFn := builder.Main()
			param, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3), nil)
			_, err := mainFn.FusedSoftmax(param, -1)
			if err == nil {
				t.Errorf("FusedSoftmax should reject negative axis")
			}
		})

		t.Run("Stability", func(t *testing.T) {
			input := []float32{1000, 1001, 1002}
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 0)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax failed: %+v", err)
			}
			gotSlice := got.([]float32)
			var sum float32
			for _, v := range gotSlice {
				sum += v
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Errorf("softmax produced NaN/Inf")
				}
			}
			if ok, diff := testutil.IsInDelta(float32(1.0), sum, fusedTestTolerance); !ok {
				t.Errorf("Result not within delta %f:\n%s", fusedTestTolerance, diff)
			}
		})

		t.Run("Float16", func(t *testing.T) {
			f16 := float16.FromFloat32
			// 1D
			got, err := testutil.Exec1(b, []any{[]float16.Float16{f16(1), f16(2), f16(3), f16(4)}},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedSoftmax(params[0], 0)
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax Float16 1D failed: %+v", err)
			}
			want1D := []float16.Float16{f16(0.0320586), f16(0.0871443), f16(0.2368828), f16(0.6439143)}
			if ok, diff := testutil.IsInDelta(want1D, got, 1e-2); !ok {
				t.Errorf("1D mismatch:\n%s", diff)
			}

			// 2D non-trailing axis 0 + trailing axis 1 + larger SIMD/remainder width (rowSize=37) + large stability values.
			const numRows, rowSize = 3, 37
			input2D := make([][]float16.Float16, numRows)
			for r := range numRows {
				input2D[r] = make([]float16.Float16, rowSize)
				for c := range rowSize {
					input2D[r][c] = f16(float32(1000 + r*3 + c%7))
				}
			}
			got2D, err := testutil.Exec1(b, []any{input2D}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 1)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax Float16 2D axis=1 failed: %+v", err)
			}
			got2DSlice := got2D.([][]float16.Float16)
			for r := range numRows {
				var sum float32
				for c := range rowSize {
					v := got2DSlice[r][c].Float32()
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("Float16 axis=1 produced NaN/Inf at [%d][%d]", r, c)
					}
					sum += v
				}
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, 1e-2); !ok {
					t.Errorf("axis=1 row %d sum mismatch:\n%s", r, diff)
				}
			}

			gotAxis0, err := testutil.Exec1(b, []any{[][]float16.Float16{{f16(1), f16(2)}, {f16(2), f16(4)}, {f16(3), f16(6)}}},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedSoftmax(params[0], 0)
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax Float16 2D axis=0 failed: %+v", err)
			}
			gotAxis0Slice := gotAxis0.([][]float16.Float16)
			for c := range 2 {
				sum := gotAxis0Slice[0][c].Float32() + gotAxis0Slice[1][c].Float32() + gotAxis0Slice[2][c].Float32()
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, 1e-2); !ok {
					t.Errorf("axis=0 col %d sum mismatch:\n%s", c, diff)
				}
			}
		})

		t.Run("BFloat16", func(t *testing.T) {
			bf16 := bfloat16.FromFloat32
			// 1D
			got, err := testutil.Exec1(b, []any{[]bfloat16.BFloat16{bf16(1), bf16(2), bf16(3), bf16(4)}},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedSoftmax(params[0], 0)
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax BFloat16 1D failed: %+v", err)
			}
			want1D := []bfloat16.BFloat16{bf16(0.0320586), bf16(0.0871443), bf16(0.2368828), bf16(0.6439143)}
			if ok, diff := testutil.IsInDelta(want1D, got, 2e-2); !ok {
				t.Errorf("1D mismatch:\n%s", diff)
			}

			// 2D trailing axis=1 with large width (rowSize=37) + large stability values + non-trailing axis=0.
			const numRows, rowSize = 3, 37
			input2D := make([][]bfloat16.BFloat16, numRows)
			for r := range numRows {
				input2D[r] = make([]bfloat16.BFloat16, rowSize)
				for c := range rowSize {
					input2D[r][c] = bf16(float32(1000 + r*3 + c%7))
				}
			}
			got2D, err := testutil.Exec1(b, []any{input2D}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedSoftmax(params[0], 1)
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax BFloat16 2D axis=1 failed: %+v", err)
			}
			got2DSlice := got2D.([][]bfloat16.BFloat16)
			for r := range numRows {
				var sum float32
				for c := range rowSize {
					v := got2DSlice[r][c].Float32()
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("BFloat16 axis=1 produced NaN/Inf at [%d][%d]", r, c)
					}
					sum += v
				}
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, 2e-2); !ok {
					t.Errorf("axis=1 row %d sum mismatch:\n%s", r, diff)
				}
			}

			gotAxis0, err := testutil.Exec1(b, []any{[][]bfloat16.BFloat16{{bf16(1), bf16(2)}, {bf16(2), bf16(4)}, {bf16(3), bf16(6)}}},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedSoftmax(params[0], 0)
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedSoftmax BFloat16 2D axis=0 failed: %+v", err)
			}
			gotAxis0Slice := gotAxis0.([][]bfloat16.BFloat16)
			for c := range 2 {
				sum := gotAxis0Slice[0][c].Float32() + gotAxis0Slice[1][c].Float32() + gotAxis0Slice[2][c].Float32()
				if ok, diff := testutil.IsInDelta(float32(1.0), sum, 2e-2); !ok {
					t.Errorf("axis=0 col %d sum mismatch:\n%s", c, diff)
				}
			}
		})
	})

	t.Run("FusedActivation", func(t *testing.T) { testFusedActivation(t, b) })
	t.Run("FusedActivationVJP", func(t *testing.T) { testFusedActivationVJP(t, b) })

	t.Run("FusedLayerNorm", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedLayerNorm)
		t.Run("Simple", func(t *testing.T) {
			input := [][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}}
			epsilon := 1e-5
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedLayerNorm(params[0], nil, nil, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: epsilon})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedLayerNorm failed: %+v", err)
			}
			gotSlice := got.([][]float32)
			for row := range 2 {
				var sum, varSum float32
				for i := range 4 {
					sum += gotSlice[row][i]
				}
				mean := sum / 4.0
				if math.Abs(float64(mean)) > 1e-5 {
					t.Errorf("row %d mean %f too large", row, mean)
				}
				for i := range 4 {
					diff := gotSlice[row][i] - mean
					varSum += diff * diff
				}
				variance := varSum / 4.0
				if ok, diff := testutil.IsInDelta(float32(1.0), variance, 1e-3); !ok {
					t.Errorf("row %d variance mismatch:\n%s", row, diff)
				}
			}
		})

		t.Run("WithGammaBeta", func(t *testing.T) {
			input := []float32{1, 2, 3}
			gamma := []float32{2, 2, 2}
			beta := []float32{1, 1, 1}
			epsilon := 1e-5
			got, err := testutil.Exec1(b, []any{input, gamma, beta}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedLayerNorm(params[0], params[1], params[2], compute.FusedLayerNormConfig{Axes: []int{0}, Epsilon: epsilon})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedLayerNorm failed: %+v", err)
			}
			// mean=2, var=2/3
			invStd := float32(1.0 / math.Sqrt(2.0/3.0+epsilon))
			want := []float32{(1.0-2.0)*invStd*2.0 + 1.0, (2.0-2.0)*invStd*2.0 + 1.0, (3.0-2.0)*invStd*2.0 + 1.0}
			if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
				t.Errorf("LayerNorm with gamma/beta mismatch:\n%s", diff)
			}
		})

		t.Run("VJP", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeFusedLayerNormVJP)
			input := [][]float32{{1, 2, 3}, {4, 6, 8}}
			dy := [][]float32{{0.5, -1.0, 1.5}, {1.0, 0.0, -0.5}}
			gamma := []float32{2.0, 0.5, 1.5}
			beta := []float32{0.1, -0.2, 0.3}
			epsilon := 1e-5
			outs, err := testutil.Exec(b, []any{input, dy, gamma, beta}, func(f compute.Function, params []compute.Value) ([]compute.Value, error) {
				dx, dg, db, err := f.FusedLayerNormVJP(params[0], params[1], params[2], params[3], compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: epsilon})
				if err != nil {
					return nil, err
				}
				return []compute.Value{dx, dg, db}, nil
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedLayerNormVJP failed: %+v", err)
			}
			wantDX := make([][]float32, 2)
			wantDG := make([]float32, 3)
			wantDB := make([]float32, 3)
			for r := range 2 {
				wantDX[r] = make([]float32, 3)
				var sum float32
				for c := range 3 {
					sum += input[r][c]
				}
				mean := sum / 3.0
				var varSum, sumG, sumGD float32
				for c := range 3 {
					d := input[r][c] - mean
					varSum += d * d
					g := dy[r][c] * gamma[c]
					sumG += g
					sumGD += g * d
				}
				invStd := float32(1.0 / math.Sqrt(float64(varSum/3.0)+epsilon))
				meanG := sumG / 3.0
				meanGHat := (sumGD / 3.0) * invStd
				for c := range 3 {
					xHat := (input[r][c] - mean) * invStd
					g := dy[r][c] * gamma[c]
					wantDX[r][c] = invStd * (g - meanG - xHat*meanGHat)
					wantDG[c] += dy[r][c] * xHat
					wantDB[c] += dy[r][c]
				}
			}
			if ok, diff := testutil.IsInDelta(wantDX, outs[0], 1e-4); !ok {
				t.Errorf("FusedLayerNormVJP dx mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsInDelta(wantDG, outs[1], 1e-4); !ok {
				t.Errorf("FusedLayerNormVJP dGamma mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsInDelta(wantDB, outs[2], 1e-4); !ok {
				t.Errorf("FusedLayerNormVJP dBeta mismatch:\n%s", diff)
			}
		})

		t.Run("ResidualAddFusion", func(t *testing.T) {
			testutil.SkipIfMissing(t, b, compute.OpTypeAdd)
			const outerSize, normSize = 4, 71
			epsilon := 1e-5
			in0 := make([][]float32, outerSize)
			in1 := make([][]float32, outerSize)
			sumIn := make([][]float32, outerSize)
			for r := range outerSize {
				in0[r] = make([]float32, normSize)
				in1[r] = make([]float32, normSize)
				sumIn[r] = make([]float32, normSize)
				for c := range normSize {
					in0[r][c] = float32((r*13+c*7)%19 - 9)
					in1[r][c] = float32((r*5+c*11)%23-11) * 0.5
					sumIn[r][c] = in0[r][c] + in1[r][c]
				}
			}
			gamma := make([]float32, normSize)
			beta := make([]float32, normSize)
			for c := range normSize {
				gamma[c] = 1.0 + float32(c%5)*0.25
				beta[c] = float32(c%7-3) * 0.1
			}

			t.Run("Float32", func(t *testing.T) {
				cfg := compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: epsilon}
				want, err := testutil.Exec1(b, []any{sumIn, gamma, beta}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], params[2], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm reference failed: %+v", err)
				}

				got, err := testutil.Exec1(b, []any{in0, in1, gamma, beta}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					added, err := f.Add(params[0], params[1])
					if err != nil {
						return nil, err
					}
					return f.FusedLayerNorm(added, params[2], params[3], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(Add) failed: %+v", err)
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
					t.Errorf("FusedLayerNorm(Add) Float32 mismatch:\n%s", diff)
				}
			})

			t.Run("Float64", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.Float64)
				in0F64 := make([][]float64, outerSize)
				in1F64 := make([][]float64, outerSize)
				sumInF64 := make([][]float64, outerSize)
				for r := range outerSize {
					in0F64[r] = make([]float64, normSize)
					in1F64[r] = make([]float64, normSize)
					sumInF64[r] = make([]float64, normSize)
					for c := range normSize {
						in0F64[r][c] = float64(in0[r][c])
						in1F64[r][c] = float64(in1[r][c])
						sumInF64[r][c] = in0F64[r][c] + in1F64[r][c]
					}
				}
				gammaF64 := make([]float64, normSize)
				betaF64 := make([]float64, normSize)
				for c := range normSize {
					gammaF64[c] = float64(gamma[c])
					betaF64[c] = float64(beta[c])
				}
				cfg := compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: epsilon}
				wantF64, err := testutil.Exec1(b, []any{sumInF64, gammaF64, betaF64}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], params[2], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm Float64 reference failed: %+v", err)
				}
				gotF64, err := testutil.Exec1(b, []any{in0F64, in1F64, gammaF64, betaF64}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					added, err := f.Add(params[0], params[1])
					if err != nil {
						return nil, err
					}
					return f.FusedLayerNorm(added, params[2], params[3], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(Add) Float64 failed: %+v", err)
				}
				if ok, diff := testutil.IsInDelta(wantF64, gotF64, 1e-12); !ok {
					t.Errorf("FusedLayerNorm(Add) Float64 mismatch:\n%s", diff)
				}
			})

			// Also test non-trailing axis (axes=[0]) to exercise generic fallback path (or skip if backend requires trailing axes).
			t.Run("NonTrailingAxis", func(t *testing.T) {
				gamma0 := make([]float32, outerSize)
				beta0 := make([]float32, outerSize)
				for r := range outerSize {
					gamma0[r] = 1.0 + float32(r)*0.25
					beta0[r] = float32(r-1) * 0.1
				}
				cfg := compute.FusedLayerNormConfig{Axes: []int{0}, Epsilon: epsilon}
				wantAxis0, err := testutil.Exec1(b, []any{sumIn, gamma0, beta0}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], params[2], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm axis 0 reference failed: %+v", err)
				}
				gotAxis0, err := testutil.Exec1(b, []any{in0, in1, gamma0, beta0}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					added, err := f.Add(params[0], params[1])
					if err != nil {
						return nil, err
					}
					return f.FusedLayerNorm(added, params[2], params[3], cfg)
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(Add) axis 0 failed: %+v", err)
				}
				if ok, diff := testutil.IsInDelta(wantAxis0, gotAxis0, 1e-5); !ok {
					t.Errorf("FusedLayerNorm(Add) axis 0 mismatch:\n%s", diff)
				}
			})
		})

		t.Run("RMSNorm", func(t *testing.T) {
			t.Run("Simple", func(t *testing.T) {
				input := [][]float32{{1, 2, 3, 4}, {-2, 0, 2, 4}}
				epsilon := 1e-6
				got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					// Empty Axes defaults to [-1].
					return f.FusedLayerNorm(params[0], nil, nil, compute.FusedLayerNormConfig{
						Epsilon: epsilon,
						RMSNorm: true,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm Simple) failed: %+v", err)
				}
				want := make([][]float32, len(input))
				for r, row := range input {
					want[r] = make([]float32, len(row))
					var sumSq float64
					for _, v := range row {
						sumSq += float64(v) * float64(v)
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(row))+epsilon))
					for c, v := range row {
						want[r][c] = v * invRMS
					}
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
					t.Errorf("RMSNorm Simple mismatch:\n%s", diff)
				}
			})

			t.Run("WithGamma", func(t *testing.T) {
				input := [][]float32{{1, 2, 3, 4}, {5, -6, 7, -8}}
				gamma := []float32{0.5, 1.5, 2.0, -0.5}
				epsilon := 1e-6
				got, err := testutil.Exec1(b, []any{input, gamma}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:    []int{-1},
						Epsilon: epsilon,
						RMSNorm: true,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm WithGamma) failed: %+v", err)
				}
				want := make([][]float32, len(input))
				for r, row := range input {
					want[r] = make([]float32, len(row))
					var sumSq float64
					for _, v := range row {
						sumSq += float64(v) * float64(v)
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(row))+epsilon))
					for c, v := range row {
						want[r][c] = v * invRMS * gamma[c]
					}
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
					t.Errorf("RMSNorm WithGamma mismatch:\n%s", diff)
				}
			})

			t.Run("WithGammaOffset", func(t *testing.T) {
				input := [][]float32{{1, -2, 3, -4}, {2, 4, 6, 8}}
				gamma := []float32{0.1, -0.2, 0.3, 0.0}
				gammaOffset := 1.0
				epsilon := 1e-6
				got, err := testutil.Exec1(b, []any{input, gamma}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:        []int{1},
						Epsilon:     epsilon,
						RMSNorm:     true,
						GammaOffset: gammaOffset,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm WithGammaOffset) failed: %+v", err)
				}
				want := make([][]float32, len(input))
				for r, row := range input {
					want[r] = make([]float32, len(row))
					var sumSq float64
					for _, v := range row {
						sumSq += float64(v) * float64(v)
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(row))+epsilon))
					for c, v := range row {
						want[r][c] = v * invRMS * (gamma[c] + float32(gammaOffset))
					}
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
					t.Errorf("RMSNorm WithGammaOffset mismatch:\n%s", diff)
				}
			})

			t.Run("BFloat16", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.BFloat16)
				const rows, cols = 4, 64
				epsilon := 1e-6
				gammaOffset := 1.0
				inBF16 := make([][]bfloat16.BFloat16, rows)
				gammaBF16 := make([]bfloat16.BFloat16, cols)
				for c := range cols {
					gammaBF16[c] = bfloat16.FromFloat32(float32(c%7-3) * 0.1)
				}
				wantF32 := make([][]float32, rows)
				for r := range rows {
					inBF16[r] = make([]bfloat16.BFloat16, cols)
					wantF32[r] = make([]float32, cols)
					var sumSq float64
					for c := range cols {
						inBF16[r][c] = bfloat16.FromFloat32(float32((r*17+c*5)%23-11) * 0.25)
						v := float64(inBF16[r][c].Float32())
						sumSq += v * v
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cols)+epsilon))
					for c := range cols {
						v := inBF16[r][c].Float32() * invRMS * (gammaBF16[c].Float32() + float32(gammaOffset))
						wantF32[r][c] = bfloat16.FromFloat32(v).Float32()
					}
				}
				got, err := testutil.Exec1(b, []any{inBF16, gammaBF16}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:               []int{-1},
						Epsilon:            epsilon,
						RMSNorm:            true,
						GammaOffset:        gammaOffset,
						NormalizationDType: dtypes.Float32,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm BFloat16) failed: %+v", err)
				}
				gotBF16 := got.([][]bfloat16.BFloat16)
				gotF32 := make([][]float32, rows)
				for r := range rows {
					gotF32[r] = make([]float32, cols)
					for c := range cols {
						gotF32[r][c] = gotBF16[r][c].Float32()
					}
				}
				if ok, diff := testutil.IsInDelta(wantF32, gotF32, 2e-2); !ok {
					t.Errorf("RMSNorm BFloat16 mismatch:\n%s", diff)
				}
			})

			t.Run("Float16", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.Float16)
				const rows, cols = 3, 32
				epsilon := 1e-6
				inF16 := make([][]float16.Float16, rows)
				gammaF16 := make([]float16.Float16, cols)
				for c := range cols {
					gammaF16[c] = float16.FromFloat32(0.5 + float32(c%5)*0.25)
				}
				wantF32 := make([][]float32, rows)
				for r := range rows {
					inF16[r] = make([]float16.Float16, cols)
					wantF32[r] = make([]float32, cols)
					var sumSq float64
					for c := range cols {
						inF16[r][c] = float16.FromFloat32(float32((r*13+c*3)%19-9) * 0.25)
						v := float64(inF16[r][c].Float32())
						sumSq += v * v
					}
					invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cols)+epsilon))
					for c := range cols {
						v := inF16[r][c].Float32() * invRMS * gammaF16[c].Float32()
						wantF32[r][c] = float16.FromFloat32(v).Float32()
					}
				}
				got, err := testutil.Exec1(b, []any{inF16, gammaF16}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:               []int{-1},
						Epsilon:            epsilon,
						RMSNorm:            true,
						NormalizationDType: dtypes.Float32,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm Float16) failed: %+v", err)
				}
				gotF16 := got.([][]float16.Float16)
				gotF32 := make([][]float32, rows)
				for r := range rows {
					gotF32[r] = make([]float32, cols)
					for c := range cols {
						gotF32[r][c] = gotF16[r][c].Float32()
					}
				}
				if ok, diff := testutil.IsInDelta(wantF32, gotF32, 5e-3); !ok {
					t.Errorf("RMSNorm Float16 mismatch:\n%s", diff)
				}
			})

			t.Run("Float64", func(t *testing.T) {
				testutil.SkipIfMissingDType(t, b, dtypes.Float64)
				input := [][]float64{{1.5, -2.5, 3.5, -4.5}, {0.5, 1.0, 1.5, 2.0}}
				gamma := []float64{1.2, 0.8, 1.5, -0.5}
				epsilon := 1e-8
				got, err := testutil.Exec1(b, []any{input, gamma}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:    []int{1},
						Epsilon: epsilon,
						RMSNorm: true,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm Float64) failed: %+v", err)
				}
				want := make([][]float64, len(input))
				for r, row := range input {
					want[r] = make([]float64, len(row))
					var sumSq float64
					for _, v := range row {
						sumSq += v * v
					}
					invRMS := 1.0 / math.Sqrt(sumSq/float64(len(row))+epsilon)
					for c, v := range row {
						want[r][c] = v * invRMS * gamma[c]
					}
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-12); !ok {
					t.Errorf("RMSNorm Float64 mismatch:\n%s", diff)
				}
			})

			t.Run("NonTrailingAxis", func(t *testing.T) {
				input := [][]float32{{1, 2, 3}, {4, 5, 6}}
				gamma := []float32{2.0, 0.5}
				epsilon := 1e-6
				got, err := testutil.Exec1(b, []any{input, gamma}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
					return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
						Axes:    []int{0},
						Epsilon: epsilon,
						RMSNorm: true,
					})
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNorm(RMSNorm NonTrailingAxis) failed: %+v", err)
				}
				want := [][]float32{make([]float32, 3), make([]float32, 3)}
				for c := range 3 {
					sumSq := float64(input[0][c])*float64(input[0][c]) + float64(input[1][c])*float64(input[1][c])
					invRMS := float32(1.0 / math.Sqrt(sumSq/2.0+epsilon))
					want[0][c] = input[0][c] * invRMS * gamma[0]
					want[1][c] = input[1][c] * invRMS * gamma[1]
				}
				if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
					t.Errorf("RMSNorm NonTrailingAxis mismatch:\n%s", diff)
				}
			})

			t.Run("VJP", func(t *testing.T) {
				testutil.SkipIfMissing(t, b, compute.OpTypeFusedLayerNormVJP)
				input := [][]float32{{1, -2, 3}, {4, 6, -8}}
				dy := [][]float32{{0.5, -1.0, 1.5}, {1.0, 0.25, -0.5}}
				gamma := []float32{0.5, -0.25, 0.75}
				gammaOffset := 1.0
				epsilon := 1e-6
				outs, err := testutil.Exec(b, []any{input, dy, gamma}, func(f compute.Function, params []compute.Value) ([]compute.Value, error) {
					dx, dg, _, err := f.FusedLayerNormVJP(params[0], params[1], params[2], nil, compute.FusedLayerNormConfig{
						Axes:        []int{1},
						Epsilon:     epsilon,
						RMSNorm:     true,
						GammaOffset: gammaOffset,
					})
					if err != nil {
						return nil, err
					}
					return []compute.Value{dx, dg}, nil
				})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("FusedLayerNormVJP(RMSNorm) failed: %+v", err)
				}
				wantDX := make([][]float32, 2)
				wantDG := make([]float32, 3)
				for r := range 2 {
					wantDX[r] = make([]float32, 3)
					var sumSq, sumGX float64
					for c := range 3 {
						x := float64(input[r][c])
						s := float64(gamma[c]) + gammaOffset
						g := float64(dy[r][c]) * s
						sumSq += x * x
						sumGX += g * x
					}
					invRMS := 1.0 / math.Sqrt(sumSq/3.0+epsilon)
					meanGHat := (sumGX / 3.0) * invRMS
					for c := range 3 {
						x := float64(input[r][c])
						xHat := x * invRMS
						s := float64(gamma[c]) + gammaOffset
						g := float64(dy[r][c]) * s
						wantDX[r][c] = float32(invRMS * (g - xHat*meanGHat))
						wantDG[c] += float32(float64(dy[r][c]) * xHat)
					}
				}
				if ok, diff := testutil.IsInDelta(wantDX, outs[0], 1e-4); !ok {
					t.Errorf("FusedLayerNormVJP(RMSNorm) dx mismatch:\n%s", diff)
				}
				if ok, diff := testutil.IsInDelta(wantDG, outs[1], 1e-4); !ok {
					t.Errorf("FusedLayerNormVJP(RMSNorm) dGamma mismatch:\n%s", diff)
				}
			})
		})
	})

	t.Run("FusedDense", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedDense)
		x := [][]float32{{1, 2, 3}, {4, 5, 6}}
		w := [][]float32{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}
		bias := []float32{10, 20, 30, 40}

		t.Run("None", func(t *testing.T) {
			got, err := testutil.Exec1(b, []any{x, w, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationNone}})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense failed: %+v", err)
			}
			want := [][]float32{{11, 22, 33, 46}, {14, 25, 36, 55}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense mismatch:\n%s", diff)
			}
		})

		t.Run("Relu", func(t *testing.T) {
			x2 := [][]float32{{1, -1}}
			w2 := [][]float32{{1, 1}, {0, -1}}
			b2 := []float32{-1, -1}
			got, err := testutil.Exec1(b, []any{x2, w2, b2}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationRelu}})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense failed: %+v", err)
			}
			want := [][]float32{{0, 1}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense Relu mismatch:\n%s", diff)
			}
		})

		t.Run("OutputsInput", func(t *testing.T) {
			// w transposed: [4, 3]
			wT := [][]float32{
				{1, 0, 0},
				{0, 1, 0},
				{0, 0, 1},
				{1, 1, 1},
			}
			got, err := testutil.Exec1(b, []any{x, wT, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{
					Activation:   compute.ActivationConfig{Type: compute.ActivationNone},
					WeightLayout: compute.DenseLayoutOutputsInput,
				})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense failed: %+v", err)
			}
			want := [][]float32{{11, 22, 33, 46}, {14, 25, 36, 55}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense OutputsInput mismatch:\n%s", diff)
			}
		})

		t.Run("BFloat16", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.BFloat16)
			bf16 := bfloat16.FromFloat32
			xBF16 := [][]bfloat16.BFloat16{{bf16(1), bf16(2), bf16(3)}, {bf16(4), bf16(5), bf16(6)}}
			wBF16 := [][]bfloat16.BFloat16{
				{bf16(1), bf16(0), bf16(0), bf16(1)},
				{bf16(0), bf16(1), bf16(0), bf16(1)},
				{bf16(0), bf16(0), bf16(1), bf16(1)},
			}
			bBF16 := []bfloat16.BFloat16{bf16(10), bf16(20), bf16(30), bf16(40)}
			got, err := testutil.Exec1(b, []any{xBF16, wBF16, bBF16}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationNone}})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense failed: %+v", err)
			}
			want := [][]bfloat16.BFloat16{{bf16(11), bf16(22), bf16(33), bf16(46)}, {bf16(14), bf16(25), bf16(36), bf16(55)}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense BF16 mismatch:\n%s", diff)
			}
		})

		t.Run("Float16", func(t *testing.T) {
			f16 := float16.FromFloat32
			xF16 := [][]float16.Float16{{f16(1), f16(2), f16(3)}, {f16(4), f16(5), f16(6)}}
			wF16 := [][]float16.Float16{
				{f16(1), f16(0), f16(0), f16(1)},
				{f16(0), f16(1), f16(0), f16(1)},
				{f16(0), f16(0), f16(1), f16(1)},
			}
			bF16 := []float16.Float16{f16(10), f16(20), f16(30), f16(40)}
			got, err := testutil.Exec1(b, []any{xF16, wF16, bF16}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationNone}})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense F16 failed: %+v", err)
			}
			want := [][]float16.Float16{{f16(11), f16(22), f16(33), f16(46)}, {f16(14), f16(25), f16(36), f16(55)}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense F16 mismatch:\n%s", diff)
			}
		})

		t.Run("Float64", func(t *testing.T) {
			testutil.SkipIfMissingDType(t, b, dtypes.Float64)
			xF64 := [][]float64{{1, 2, 3}, {4, 5, 6}}
			wF64 := [][]float64{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}
			bF64 := []float64{10, 20, 30, 40}
			got, err := testutil.Exec1(b, []any{xF64, wF64, bF64}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationRelu}})
			})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedDense Float64 failed: %+v", err)
			}
			want := [][]float64{{11, 22, 33, 46}, {14, 25, 36, 55}}
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Errorf("FusedDense Float64 mismatch:\n%s", diff)
			}
		})

		t.Run("Activations", func(t *testing.T) {
			input1D := []float32{0, -1, 2, -3, 4, -5, 6}
			n := len(input1D)
			x1D := [][]float32{input1D}
			wIdentity := make([][]float32, n)
			for i := range wIdentity {
				wIdentity[i] = make([]float32, n)
				wIdentity[i][i] = 1.0
			}
			biasZeros := make([]float32, n)

			tests := []struct {
				name      string
				actType   compute.ActivationType
				want      []float32
				tolerance float64
			}{
				{"None", compute.ActivationNone, []float32{0, -1, 2, -3, 4, -5, 6}, xslices.Epsilon},
				{"Relu", compute.ActivationRelu, []float32{0, 0, 2, 0, 4, 0, 6}, xslices.Epsilon},
				{"Sigmoid", compute.ActivationSigmoid, []float32{0.5, 0.26894143, 0.8807971, 0.047425873, 0.98201376, 0.006692851, 0.9975274}, 1e-5},
				{"HardSigmoid", compute.ActivationHardSigmoid, []float32{0.5, 0.3, 0.9, 0.0, 1.0, 0.0, 1.0}, xslices.Epsilon},
				{"LeakyRelu", compute.ActivationLeakyRelu, []float32{0, -0.3, 2, -0.9, 4, -1.5, 6}, xslices.Epsilon},
				{"Selu", compute.ActivationSelu, []float32{0.0, -1.1113307, 2.101402, -1.6705687, 4.202804, -1.7462534, 6.304206}, 1e-5},
				{"Silu", compute.ActivationSilu, []float32{0, -0.26894143, 1.7615942, -0.14227763, 3.928055, -0.03346425, 5.9851646}, 1e-5},
				{"HardSwish", compute.ActivationHardSwish, []float32{0, -0.33333334, 1.6666666, 0, 4, 0, 6}, xslices.Epsilon},
				{"Tanh", compute.ActivationTanh, []float32{0, -0.76159416, 0.9640276, -0.99505475, 0.9993293, -0.9999092, 0.9999877}, 1e-5},
				{"GeluExact", compute.ActivationGelu, []float32{0, -0.15865526, 1.9544997, -4.0496886e-03, 3.9998736, -1.3411045e-06, 6}, 1e-5},
				{"GeluApproximate", compute.ActivationGeluApproximate, []float32{0, -0.15880796, 1.9545977, -3.6375225e-03, 3.9999294, 0, 6}, 0.01},
			}

			for _, tc := range tests {
				t.Run(tc.name, func(t *testing.T) {
					got, err := testutil.Exec1(b, []any{x1D, wIdentity, biasZeros}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
						return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{
							Activation: compute.ActivationConfig{Type: tc.actType},
						})
					})
					skipIfFusedNotImplemented(t, b, err)
					if err != nil {
						t.Fatalf("FusedDense(%s) failed: %+v", tc.name, err)
					}
					want2D := [][]float32{tc.want}
					if ok, diff := testutil.IsInDelta(want2D, got, tc.tolerance); !ok {
						t.Errorf("FusedDense(%s) result mismatch:\n%s", tc.name, diff)
					}
				})
			}
		})

		t.Run("LargeMultiPanel", func(t *testing.T) {
			// M*K*N = 64*128*600 = 4,915,200 >= SmallMatMulSizeThreshold (512,000),
			// and N=600 spans multiple Nc=512 panels with a non-aligned remainder width.
			const M, K, N = 64, 128, 600
			xLarge := make([][]float32, M)
			for m := range M {
				xLarge[m] = make([]float32, K)
				for k := range K {
					xLarge[m][k] = float32(((m*17+k*31)%29)-14) * 0.05
				}
			}
			wLarge := make([][]float32, K)
			for k := range K {
				wLarge[k] = make([]float32, N)
				for n := range N {
					wLarge[k][n] = float32(((k*13+n*7)%23)-11) * 0.05
				}
			}
			biasLarge := make([]float32, N)
			for n := range N {
				biasLarge[n] = float32((n%19)-9) * 0.1
			}

			// Compute reference linear output: xLarge * wLarge + biasLarge
			linearWant := make([][]float64, M)
			for m := range M {
				linearWant[m] = make([]float64, N)
				for n := range N {
					sum := float64(biasLarge[n])
					for k := range K {
						sum += float64(xLarge[m][k]) * float64(wLarge[k][n])
					}
					linearWant[m][n] = sum
				}
			}

			sqrt2ByPi := math.Sqrt(2.0 / math.Pi)
			for _, tc := range []struct {
				name      string
				actType   compute.ActivationType
				tolerance float64
				actFn     func(float64) float32
			}{
				{
					name:      "GeluExact",
					actType:   compute.ActivationGelu,
					tolerance: matmulFloat32Tolerance,
					actFn: func(v float64) float32 {
						return float32(v * 0.5 * (1.0 + math.Erf(v/math.Sqrt2)))
					},
				},
				{
					name:      "GeluApproximate",
					actType:   compute.ActivationGeluApproximate,
					tolerance: matmulFloat32Tolerance,
					actFn: func(v float64) float32 {
						inner := sqrt2ByPi * (v + 0.044715*v*v*v)
						return float32(v * 0.5 * (1.0 + math.Tanh(inner)))
					},
				},
				{
					name:      "Relu",
					actType:   compute.ActivationRelu,
					tolerance: matmulFloat32Tolerance,
					actFn: func(v float64) float32 {
						if v < 0 {
							return 0
						}
						return float32(v)
					},
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					got, err := testutil.Exec1(b, []any{xLarge, wLarge, biasLarge}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
						return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{
							Activation: compute.ActivationConfig{Type: tc.actType},
						})
					})
					skipIfFusedNotImplemented(t, b, err)
					if err != nil {
						t.Fatalf("FusedDense LargeMultiPanel(%s) failed: %+v", tc.name, err)
					}
					want := make([][]float32, M)
					for m := range M {
						want[m] = make([]float32, N)
						for n := range N {
							want[m][n] = tc.actFn(linearWant[m][n])
						}
					}
					if ok, diff := testutil.IsInDelta(want, got, tc.tolerance); !ok {
						t.Errorf("FusedDense LargeMultiPanel(%s) mismatch:\n%s", tc.name, diff)
					}
				})
			}
		})

		t.Run("SwiGLU_Rejected", func(t *testing.T) {
			builder := b.Builder("fused_dense_swiglu_reject")
			mainFn := builder.Main()
			xVal, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 1, 4), nil)
			wVal, _ := mainFn.Parameter("w", shapes.Make(dtypes.Float32, 4, 4), nil)
			_, err := mainFn.FusedDense(xVal, wVal, nil, compute.DenseConfig{Activation: compute.ActivationConfig{Type: compute.ActivationSwiGLU}})
			if err == nil {
				t.Errorf("FusedDense should reject SwiGLU")
			}
		})
	})

	t.Run("FusedScaledDotProductAttention", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedScaledDotProductAttention)
		t.Run("BHSD_Causal", func(t *testing.T) {
			q := [][][][]float32{{{{1}, {1}}}} // [1,1,2,1]
			k := [][][][]float32{{{{1}, {1}}}}
			v := [][][][]float32{{{{10}, {20}}}}
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			want := [][][][]float32{{{{10}, {15}}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("BHSD_Causal_Dim32", func(t *testing.T) {
			onesX32 := xslices.SliceWithValue(32, float32(1))
			tensX32 := xslices.SliceWithValue(32, float32(10))
			twentyX32 := xslices.SliceWithValue(32, float32(20))
			q := [][][][]float32{{{onesX32, onesX32}}} // [1,1,2,32]
			k := [][][][]float32{{{onesX32, onesX32}}}
			v := [][][][]float32{{{tensX32, twentyX32}}} // [1,1,2,32]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX32 := xslices.SliceWithValue(32, float32(15))
			want := [][][][]float32{{{tensX32, fifteenX32}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal Dim32 mismatch:\n%s", diff)
			}
		})

		t.Run("BHSD_NonCausal_Dim32", func(t *testing.T) {
			onesX32 := xslices.SliceWithValue(32, float32(1))
			tensX32 := xslices.SliceWithValue(32, float32(10))
			twentyX32 := xslices.SliceWithValue(32, float32(20))
			q := [][][][]float32{{{onesX32, onesX32}}} // [1,1,2,32]
			k := [][][][]float32{{{onesX32, onesX32}}}
			v := [][][][]float32{{{tensX32, twentyX32}}} // [1,1,2,32]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: false})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX32 := xslices.SliceWithValue(32, float32(15))
			want := [][][][]float32{{{fifteenX32, fifteenX32}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA non-causal Dim32 mismatch:\n%s", diff)
			}
		})

		t.Run("BHSD_Causal_Dim64", func(t *testing.T) {
			onesX64 := xslices.SliceWithValue(64, float32(1))
			tensX64 := xslices.SliceWithValue(64, float32(10))
			twentyX64 := xslices.SliceWithValue(64, float32(20))
			q := [][][][]float32{{{onesX64, onesX64}}} // [1,1,2,64]
			k := [][][][]float32{{{onesX64, onesX64}}}
			v := [][][][]float32{{{tensX64, twentyX64}}} // [1,1,2,64]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX64 := xslices.SliceWithValue(64, float32(15))
			want := [][][][]float32{{{tensX64, fifteenX64}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal Dim64 mismatch:\n%s", diff)
			}
		})

		t.Run("BSHD_Causal_Dim32", func(t *testing.T) {
			onesX32 := xslices.SliceWithValue(32, float32(1))
			tensX32 := xslices.SliceWithValue(32, float32(10))
			twentyX32 := xslices.SliceWithValue(32, float32(20))
			q := [][][][]float32{{{onesX32}, {onesX32}}} // [1,2,1,32]
			k := [][][][]float32{{{onesX32}, {onesX32}}}
			v := [][][][]float32{{{tensX32}, {twentyX32}}} // [1,2,1,32]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX32 := xslices.SliceWithValue(32, float32(15))
			want := [][][][]float32{{{tensX32}, {fifteenX32}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA BSHD Dim32 mismatch:\n%s", diff)
			}
		})

		t.Run("BHSD_Causal_BF16", func(t *testing.T) {
			bf16 := bfloat16.FromFloat32
			// For cuDNN hidden dim must be multiple of 8.
			onesX8 := xslices.SliceWithValue(8, bf16(1))
			tensX8 := xslices.SliceWithValue(8, bf16(10))
			twentyX8 := xslices.SliceWithValue(8, bf16(20))
			q := [][][][]bfloat16.BFloat16{{{onesX8, onesX8}}} // [1,1,2,8]
			k := [][][][]bfloat16.BFloat16{{{onesX8, onesX8}}}
			v := [][][][]bfloat16.BFloat16{{{tensX8, twentyX8}}} // [1, 1, 2, 8]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX8 := xslices.SliceWithValue(8, bf16(15))
			want := [][][][]bfloat16.BFloat16{{{tensX8, fifteenX8}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("BHSD_Causal_F16", func(t *testing.T) {
			f16 := float16.FromFloat32
			onesX8 := xslices.SliceWithValue(8, f16(1))
			tensX8 := xslices.SliceWithValue(8, f16(10))
			twentyX8 := xslices.SliceWithValue(8, f16(20))
			q := [][][][]float16.Float16{{{onesX8, onesX8}}} // [1,1,2,8]
			k := [][][][]float16.Float16{{{onesX8, onesX8}}}
			v := [][][][]float16.Float16{{{tensX8, twentyX8}}} // [1, 1, 2, 8]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX8 := xslices.SliceWithValue(8, f16(15))
			want := [][][][]float16.Float16{{{tensX8, fifteenX8}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("BSHD_Causal", func(t *testing.T) {
			q := [][][][]float32{{{{1}}, {{1}}}} // [1,2,1,1]
			k := [][][][]float32{{{{1}}, {{1}}}}
			v := [][][][]float32{{{{10}}, {{20}}}}
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			want := [][][][]float32{{{{10}}, {{15}}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("BSHD_Causal_BF16", func(t *testing.T) {
			bf16 := bfloat16.FromFloat32
			// For cuDNN hidden dim must be multiple of 8.
			onesX8 := xslices.SliceWithValue(8, bf16(1))
			tensX8 := xslices.SliceWithValue(8, bf16(10))
			twentyX8 := xslices.SliceWithValue(8, bf16(20))
			q := [][][][]bfloat16.BFloat16{{{onesX8}, {onesX8}}} // [1,2,1,8]
			k := [][][][]bfloat16.BFloat16{{{onesX8}, {onesX8}}}
			v := [][][][]bfloat16.BFloat16{{{tensX8}, {twentyX8}}} // [1, 2, 1, 8]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX8 := xslices.SliceWithValue(8, bf16(15))
			want := [][][][]bfloat16.BFloat16{{{tensX8}, {fifteenX8}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("BSHD_Causal_F16", func(t *testing.T) {
			f16 := float16.FromFloat32
			// For cuDNN hidden dim must be multiple of 8.
			onesX8 := xslices.SliceWithValue(8, f16(1))
			tensX8 := xslices.SliceWithValue(8, f16(10))
			twentyX8 := xslices.SliceWithValue(8, f16(20))
			q := [][][][]float16.Float16{{{onesX8}, {onesX8}}} // [1,2,1,8]
			k := [][][][]float16.Float16{{{onesX8}, {onesX8}}}
			v := [][][][]float16.Float16{{{tensX8}, {twentyX8}}} // [1, 2, 1, 8]
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBSHD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			fifteenX8 := xslices.SliceWithValue(8, f16(15))
			want := [][][][]float16.Float16{{{tensX8}, {fifteenX8}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA causal mismatch:\n%s", diff)
			}
		})

		t.Run("FiniteAdditiveMask", func(t *testing.T) {
			q := [][][][]float32{{{{1}, {1}}}}
			k := [][][][]float32{{{{0}, {10000}}}}
			v := [][][][]float32{{{{2}, {9}}}}
			mask := [][][][]float32{{{{0, -10000}}}}
			got, err := testutil.Exec1(b, []any{q, k, v, mask}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1, Mask: params[3]})
				return out, err
			})
			if compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			// Scores [0, 10000] plus the mask are [0, 0]: both values have equal weight.
			want := [][][][]float32{{{{5.5}, {5.5}}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA with finite additive mask mismatch:\n%s", diff)
			}
		})

		t.Run("WithBooleanMask", func(t *testing.T) {
			q := [][][][]float32{{{{1}}}}        // [1,1,1,1]
			k := [][][][]float32{{{{1}, {1}}}}   // [1,1,2,1]
			v := [][][][]float32{{{{10}, {20}}}} // [1,1,2,1]
			mask := [][]bool{{true, false}}      // [1, 2]
			got, err := testutil.Exec1(b, []any{q, k, v, mask}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: false, Mask: params[3]})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			want := [][][][]float32{{{{10}}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA with mask mismatch:\n%s", diff)
			}
		})

		t.Run("QuantizedMatmuls", func(t *testing.T) {
			q := [][][][]float32{{{{1}, {1}}}} // [1,1,2,1]
			k := [][][][]float32{{{{1}, {1}}}}
			v := [][][][]float32{{{{10}, {20}}}}
			got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{Scale: 1.0, Causal: true, QuantizedMatmuls: true})
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA failed: %+v", err)
			}
			want := [][][][]float32{{{{10}, {15}}}}
			if ok, diff := testutil.IsInDelta(want, got, fusedTestTolerance); !ok {
				t.Errorf("SDPA quantized matmuls mismatch:\n%s", diff)
			}
		})

		t.Run("Bias", func(t *testing.T) {
			// f32 bias contract. Skips on cuDNN backends (XLA lowers f32 attention to the decomposed
			// path; the fused flash kernels are half-precision only on every NVIDIA arch), so this runs
			// on a future f32-capable fused backend (CPU SIMD, ONNXRuntime CPU). The bf16 fused path is
			// exercised by Bias_BF16 below.
			// Additive attention-score bias shifts softmax weights; bias strongly favors key 1.
			// Raw scores (scale=1): q@k^T = [[1,1],[1,1]]. Bias [[-10,10],[-10,10]] -> scores [[-9,11],[-9,11]].
			// softmax([-9,11]) ~ [~0,~1] -> output ~ v[1] = 20 for both queries.
			q := [][][][]float32{{{{1}, {1}}}}                // [1,1,2,1]
			k := [][][][]float32{{{{1}, {1}}}}                // [1,1,2,1]
			v := [][][][]float32{{{{10}, {20}}}}              // [1,1,2,1]
			bias := [][][][]float32{{{{-10, 10}, {-10, 10}}}} // [1,1,2,2] batch,head,seqLen,kvLen
			got, err := testutil.Exec1(b, []any{q, k, v, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				cfg := &compute.ScaledDotProductAttentionConfig{Bias: params[3], Scale: 1.0, Causal: false}
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA with bias failed: %+v", err)
			}
			// softmax([-9,11]) ~ [sigma_neg, sigma_pos]; sigma_neg ~ 1/(1+e^20) ~ 2e-9.
			softmaxPos := float32(1.0 / (1.0 + math.Exp(-20)))
			softmaxNeg := 1 - softmaxPos
			wantVal := float32(softmaxNeg*10 + softmaxPos*20)
			want := [][][][]float32{{{{wantVal}, {wantVal}}}}
			if ok, diff := testutil.IsInDelta(want, got, 0.01); !ok {
				t.Errorf("SDPA with bias mismatch:\n%s", diff)
			}
		})

		t.Run("BiasWithCausal", func(t *testing.T) {
			// Additive bias and causal mask combine: causal zeroes future positions, bias
			// shifts scores in valid positions. Bias [[0,-100],[0,10]].
			// q0: causal masks k1 -> attends only k0 -> output = v[0] = 10.
			// q1: scores = [1+0, 1+10] = [1,11]; softmax([1,11]) -> weight on k1 ~ 1 -> output ~ 20.
			q := [][][][]float32{{{{1}, {1}}}}              // [1,1,2,1]
			k := [][][][]float32{{{{1}, {1}}}}              // [1,1,2,1]
			v := [][][][]float32{{{{10}, {20}}}}            // [1,1,2,1]
			bias := [][][][]float32{{{{0, -100}, {0, 10}}}} // [1,1,2,2]
			got, err := testutil.Exec1(b, []any{q, k, v, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				cfg := &compute.ScaledDotProductAttentionConfig{Bias: params[3], Scale: 1.0, Causal: true}
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA bias+causal failed: %+v", err)
			}
			// q0: causal -> only k0 -> output=10. q1: softmax([1,11]) -> weight on k1 ~ 1/(1+e^-10).
			softmaxQ1K1 := float32(1.0 / (1.0 + math.Exp(-10)))
			softmaxQ1K0 := 1 - softmaxQ1K1
			wantQ1 := float32(softmaxQ1K0*10 + softmaxQ1K1*20)
			want := [][][][]float32{{{{10}, {wantQ1}}}}
			if ok, diff := testutil.IsInDelta(want, got, 0.01); !ok {
				t.Errorf("SDPA bias+causal mismatch:\n%s", diff)
			}
		})

		t.Run("Bias_BF16", func(t *testing.T) {
			// bf16 additive bias through the fused path. D=8 (cuDNN needs hidden dim multiple of 8).
			// q=k=ones so raw scores are equal; a strong bias toward key 1 pulls both query outputs to
			// v[1]=20. This is the half-precision path cuDNN actually fuses; the f32 cases above skip here.
			bf16 := bfloat16.FromFloat32
			onesX8 := xslices.SliceWithValue(8, bf16(1))
			tensX8 := xslices.SliceWithValue(8, bf16(10))
			twentyX8 := xslices.SliceWithValue(8, bf16(20))
			q := [][][][]bfloat16.BFloat16{{{onesX8, onesX8}}}   // [1,1,2,8]
			k := [][][][]bfloat16.BFloat16{{{onesX8, onesX8}}}   // [1,1,2,8]
			v := [][][][]bfloat16.BFloat16{{{tensX8, twentyX8}}} // [1,1,2,8]
			// Bias [1,1,2,2]: both queries strongly favor key 1.
			bias := [][][][]bfloat16.BFloat16{{{
				{bf16(-100), bf16(100)},
				{bf16(-100), bf16(100)},
			}}}
			got, err := testutil.Exec1(b, []any{q, k, v, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				cfg := &compute.ScaledDotProductAttentionConfig{Bias: params[3], Scale: 1.0, Causal: false}
				out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
				return out, err
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("SDPA bf16 bias failed: %+v", err)
			}
			want := [][][][]bfloat16.BFloat16{{{twentyX8, twentyX8}}}
			if ok, diff := testutil.IsInDelta(want, got, 0.05); !ok {
				t.Errorf("SDPA bf16 bias mismatch:\n%s", diff)
			}
		})

		t.Run("HalfPrecision_GQA_Masks_And_SeqLens", func(t *testing.T) {
			// Exercise Float16 and BFloat16 with headDim=64, GQA (4 query heads, 2 KV heads),
			// BHSD/BSHD layouts, boolean mask, additive bias, and QuerySeqLen/KeyValueSeqLen,
			// cross-checking against a Float32 execution of the same problem.
			const (
				batchSize  = 2
				numHeads   = 4
				numKVHeads = 2
				seqLen     = 6
				kvLen      = 8
				headDim    = 64
			)
			scale := 1.0 / math.Sqrt(headDim)
			qF32 := make([][][][]float32, batchSize)
			kF32 := make([][][][]float32, batchSize)
			vF32 := make([][][][]float32, batchSize)
			maskBool := make([][][][]bool, batchSize)
			biasF32 := make([][][][]float32, batchSize)
			for bi := range batchSize {
				qF32[bi] = make([][][]float32, numHeads)
				maskBool[bi] = make([][][]bool, 1)
				maskBool[bi][0] = make([][]bool, seqLen)
				biasF32[bi] = make([][][]float32, numHeads)
				for qi := range seqLen {
					maskBool[bi][0][qi] = make([]bool, kvLen)
					for ki := range kvLen {
						maskBool[bi][0][qi][ki] = ki <= qi+1
					}
				}
				for hi := range numHeads {
					qF32[bi][hi] = make([][]float32, seqLen)
					biasF32[bi][hi] = make([][]float32, seqLen)
					for qi := range seqLen {
						qF32[bi][hi][qi] = make([]float32, headDim)
						for di := range headDim {
							qF32[bi][hi][qi][di] = 0.25 * float32(math.Sin(float64(bi*100+hi*17+qi*5+di)))
						}
						biasF32[bi][hi][qi] = make([]float32, kvLen)
						for ki := range kvLen {
							biasF32[bi][hi][qi][ki] = 0.2 * float32(math.Cos(float64(hi+qi-ki)))
						}
					}
				}
				kF32[bi] = make([][][]float32, numKVHeads)
				vF32[bi] = make([][][]float32, numKVHeads)
				for kvi := range numKVHeads {
					kF32[bi][kvi] = make([][]float32, kvLen)
					vF32[bi][kvi] = make([][]float32, kvLen)
					for ki := range kvLen {
						kF32[bi][kvi][ki] = make([]float32, headDim)
						vF32[bi][kvi][ki] = make([]float32, headDim)
						for di := range headDim {
							kF32[bi][kvi][ki][di] = 0.25 * float32(math.Cos(float64(bi*50+kvi*13+ki*7+di)))
							vF32[bi][kvi][ki][di] = float32(math.Sin(float64(bi*31 + kvi*11 + ki*3 + di)))
						}
					}
				}
			}
			qLens := []int32{4, 6}
			kvLens := []int32{5, 7}

			refBoolGot, err := testutil.Exec1(b, []any{qF32, kF32, vF32, maskBool, qLens, kvLens},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					cfg := &compute.ScaledDotProductAttentionConfig{
						Scale: scale, Mask: params[3], QuerySeqLen: params[4], KeyValueSeqLen: params[5],
					}
					out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
					return out, err
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("SDPA Float32 reference (bool mask + seqlens) failed: %+v", err)
			}

			refBiasGot, err := testutil.Exec1(b, []any{qF32, kF32, vF32, biasF32},
				func(f compute.Function, params []compute.Value) (compute.Value, error) {
					cfg := &compute.ScaledDotProductAttentionConfig{
						Scale: scale, Causal: true, Bias: params[3],
					}
					out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
					return out, err
				})
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("SDPA Float32 reference (causal + bias) failed: %+v", err)
			}

			conv4DF16 := func(src [][][][]float32) [][][][]float16.Float16 {
				dst := make([][][][]float16.Float16, len(src))
				for i, a := range src {
					dst[i] = make([][][]float16.Float16, len(a))
					for j, bv := range a {
						dst[i][j] = make([][]float16.Float16, len(bv))
						for k, c := range bv {
							dst[i][j][k] = make([]float16.Float16, len(c))
							for l, v := range c {
								dst[i][j][k][l] = float16.FromFloat32(v)
							}
						}
					}
				}
				return dst
			}
			conv4DBF16 := func(src [][][][]float32) [][][][]bfloat16.BFloat16 {
				dst := make([][][][]bfloat16.BFloat16, len(src))
				for i, a := range src {
					dst[i] = make([][][]bfloat16.BFloat16, len(a))
					for j, bv := range a {
						dst[i][j] = make([][]bfloat16.BFloat16, len(bv))
						for k, c := range bv {
							dst[i][j][k] = make([]bfloat16.BFloat16, len(c))
							for l, v := range c {
								dst[i][j][k][l] = bfloat16.FromFloat32(v)
							}
						}
					}
				}
				return dst
			}

			t.Run("Float16_BoolMask_SeqLens", func(t *testing.T) {
				got, err := testutil.Exec1(b, []any{conv4DF16(qF32), conv4DF16(kF32), conv4DF16(vF32), maskBool, qLens, kvLens},
					func(f compute.Function, params []compute.Value) (compute.Value, error) {
						cfg := &compute.ScaledDotProductAttentionConfig{
							Scale: scale, Mask: params[3], QuerySeqLen: params[4], KeyValueSeqLen: params[5],
						}
						out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
						return out, err
					})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("SDPA Float16 bool mask + seqlens failed: %+v", err)
				}
				want := conv4DF16(refBoolGot.([][][][]float32))
				if ok, diff := testutil.IsInDelta(want, got, 1e-2); !ok {
					t.Errorf("Float16 bool mask + seqlens mismatch:\n%s", diff)
				}
			})

			t.Run("Float16_Causal_Bias", func(t *testing.T) {
				got, err := testutil.Exec1(b, []any{conv4DF16(qF32), conv4DF16(kF32), conv4DF16(vF32), conv4DF16(biasF32)},
					func(f compute.Function, params []compute.Value) (compute.Value, error) {
						cfg := &compute.ScaledDotProductAttentionConfig{
							Scale: scale, Causal: true, Bias: params[3],
						}
						out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
						return out, err
					})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("SDPA Float16 causal + bias failed: %+v", err)
				}
				want := conv4DF16(refBiasGot.([][][][]float32))
				if ok, diff := testutil.IsInDelta(want, got, 1e-2); !ok {
					t.Errorf("Float16 causal + bias mismatch:\n%s", diff)
				}
			})

			t.Run("BFloat16_BoolMask_SeqLens", func(t *testing.T) {
				got, err := testutil.Exec1(b, []any{conv4DBF16(qF32), conv4DBF16(kF32), conv4DBF16(vF32), maskBool, qLens, kvLens},
					func(f compute.Function, params []compute.Value) (compute.Value, error) {
						cfg := &compute.ScaledDotProductAttentionConfig{
							Scale: scale, Mask: params[3], QuerySeqLen: params[4], KeyValueSeqLen: params[5],
						}
						out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
						return out, err
					})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("SDPA BFloat16 bool mask + seqlens failed: %+v", err)
				}
				want := conv4DBF16(refBoolGot.([][][][]float32))
				if ok, diff := testutil.IsInDelta(want, got, 2e-2); !ok {
					t.Errorf("BFloat16 bool mask + seqlens mismatch:\n%s", diff)
				}
			})

			t.Run("BFloat16_Causal_Bias", func(t *testing.T) {
				got, err := testutil.Exec1(b, []any{conv4DBF16(qF32), conv4DBF16(kF32), conv4DBF16(vF32), conv4DBF16(biasF32)},
					func(f compute.Function, params []compute.Value) (compute.Value, error) {
						cfg := &compute.ScaledDotProductAttentionConfig{
							Scale: scale, Causal: true, Bias: params[3],
						}
						out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, cfg)
						return out, err
					})
				skipIfFusedNotImplemented(t, b, err)
				if err != nil {
					t.Fatalf("SDPA BFloat16 causal + bias failed: %+v", err)
				}
				want := conv4DBF16(refBiasGot.([][][][]float32))
				if ok, diff := testutil.IsInDelta(want, got, 2e-2); !ok {
					t.Errorf("BFloat16 causal + bias mismatch:\n%s", diff)
				}
			})
		})
	})

	t.Run("FusedAttentionQKVProjection", func(t *testing.T) {
		testutil.SkipIfMissing(t, b, compute.OpTypeFusedAttentionQKVProjection)
		t.Run("2D", func(t *testing.T) {
			x := [][]float32{{1, 2, 3}}
			wQKV := [][]float32{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}
			bq := []float32{10, 20}
			bk := []float32{100}
			bv := []float32{1000}

			gotQ, gotK, gotV, err := testutil.Exec3(b, []any{x, wQKV, bq, bk, bv}, func(f compute.Function, params []compute.Value) (compute.Value, compute.Value, compute.Value, error) {
				return f.FusedAttentionQKVProjection(params[0], params[1], params[2], params[3], params[4], 2, 1)
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("QKV Projection failed: %+v", err)
			}

			if ok, diff := testutil.IsEqual([][]float32{{11, 22}}, gotQ); !ok {
				t.Errorf("Q mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][]float32{{103}}, gotK); !ok {
				t.Errorf("K mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][]float32{{1006}}, gotV); !ok {
				t.Errorf("V mismatch:\n%s", diff)
			}
		})

		t.Run("3D", func(t *testing.T) {
			x := [][][]float32{{{1, 2, 3}, {4, 5, 6}}}
			wQKV := [][]float32{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}
			bq := []float32{10, 20}
			bk := []float32{100}
			bv := []float32{1000}

			gotQ, gotK, gotV, err := testutil.Exec3(b, []any{x, wQKV, bq, bk, bv}, func(f compute.Function, params []compute.Value) (compute.Value, compute.Value, compute.Value, error) {
				return f.FusedAttentionQKVProjection(params[0], params[1], params[2], params[3], params[4], 2, 1)
			})
			if err != nil && compute.IsNotImplemented(err) {
				t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
			}
			if err != nil {
				t.Fatalf("QKV Projection 3D failed: %+v", err)
			}

			if ok, diff := testutil.IsEqual([][][]float32{{{11, 22}, {14, 25}}}, gotQ); !ok {
				t.Errorf("Q mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][][]float32{{{103}, {106}}}, gotK); !ok {
				t.Errorf("K mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][][]float32{{{1006}, {1015}}}, gotV); !ok {
				t.Errorf("V mismatch:\n%s", diff)
			}
		})

		t.Run("Dynamic", func(t *testing.T) {
			testutil.SkipIfMissingDynamicShapes(t, b)
			builder := b.Builder("fused_qkv_dynamic")
			mainFn := builder.Main()
			xShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, shapes.DynamicDim, 3}, []string{"batch", "seq", ""})
			pX, _ := mainFn.Parameter("x", xShape, nil)
			pW, _ := mainFn.Parameter("w", shapes.Make(dtypes.Float32, 3, 4), nil)
			pBQ, _ := mainFn.Parameter("bq", shapes.Make(dtypes.Float32, 2), nil)
			pBK, _ := mainFn.Parameter("bk", shapes.Make(dtypes.Float32, 1), nil)
			pBV, _ := mainFn.Parameter("bv", shapes.Make(dtypes.Float32, 1), nil)
			q, k, v, err := mainFn.FusedAttentionQKVProjection(pX, pW, pBQ, pBK, pBV, 2, 1)
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("FusedAttentionQKVProjection failed: %+v", err)
			}
			mainFn.Return([]compute.Value{q, k, v}, nil)
			exec, err := builder.Compile()
			skipIfFusedNotImplemented(t, b, err)
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			xVal := [][][]float32{{{1, 2, 3}, {4, 5, 6}}}
			wVal := [][]float32{{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}}
			bqVal := []float32{10, 20}
			bkVal := []float32{100}
			bvVal := []float32{1000}
			bufX, _ := testutil.ToBuffer(b, xVal)
			bufW, _ := testutil.ToBuffer(b, wVal)
			bufBQ, _ := testutil.ToBuffer(b, bqVal)
			bufBK, _ := testutil.ToBuffer(b, bkVal)
			bufBV, _ := testutil.ToBuffer(b, bvVal)
			outputs, err := exec.Execute([]compute.Buffer{bufX, bufW, bufBQ, bufBK, bufBV}, nil, 0)
			if err != nil {
				t.Fatalf("Execute failed: %+v", err)
			}
			gotQ, _ := testutil.FromBuffer(b, outputs[0])
			gotK, _ := testutil.FromBuffer(b, outputs[1])
			gotV, _ := testutil.FromBuffer(b, outputs[2])
			if ok, diff := testutil.IsEqual([][][]float32{{{11, 22}, {14, 25}}}, gotQ); !ok {
				t.Errorf("Dynamic Q mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][][]float32{{{103}, {106}}}, gotK); !ok {
				t.Errorf("Dynamic K mismatch:\n%s", diff)
			}
			if ok, diff := testutil.IsEqual([][][]float32{{{1006}, {1015}}}, gotV); !ok {
				t.Errorf("Dynamic V mismatch:\n%s", diff)
			}
		})

		t.Run("Large", func(t *testing.T) {
			// Exercise the large-matrix Multi-RHS path (flops >= matmul.SmallMatMulSizeThreshold = 2,097,152)
			// with non-multiple-of-32 rows, multiple sub-chunks, and both parameter and constant wQKV.
			const (
				mRows      = 131
				inFeatures = 256
				qDim       = 192
				kvDim      = 96
				totalOut   = qDim + 2*kvDim
			)
			x := make([][]float32, mRows)
			for i := range mRows {
				x[i] = make([]float32, inFeatures)
				for k := range inFeatures {
					x[i][k] = float32((i*17+k*31)%29-14) * 0.125
				}
			}
			wQKV := make([][]float32, inFeatures)
			wQKVFlat := make([]float32, inFeatures*totalOut)
			for k := range inFeatures {
				wQKV[k] = make([]float32, totalOut)
				for j := range totalOut {
					val := float32((k*13+j*23)%19-9) * 0.0625
					wQKV[k][j] = val
					wQKVFlat[k*totalOut+j] = val
				}
			}
			bq := make([]float32, qDim)
			for j := range qDim {
				bq[j] = float32(j%11-5) * 0.25
			}
			bk := make([]float32, kvDim)
			bv := make([]float32, kvDim)
			for j := range kvDim {
				bk[j] = float32(j%7-3) * 0.5
				bv[j] = float32(j%13-6) * 0.125
			}

			wantQ := make([][]float32, mRows)
			wantK := make([][]float32, mRows)
			wantV := make([][]float32, mRows)
			for i := range mRows {
				wantQ[i] = make([]float32, qDim)
				for j := range qDim {
					sum := bq[j]
					for k := range inFeatures {
						sum += x[i][k] * wQKV[k][j]
					}
					wantQ[i][j] = sum
				}
				wantK[i] = make([]float32, kvDim)
				for j := range kvDim {
					sum := bk[j]
					for k := range inFeatures {
						sum += x[i][k] * wQKV[k][qDim+j]
					}
					wantK[i][j] = sum
				}
				wantV[i] = make([]float32, kvDim)
				for j := range kvDim {
					sum := bv[j]
					for k := range inFeatures {
						sum += x[i][k] * wQKV[k][qDim+kvDim+j]
					}
					wantV[i][j] = sum
				}
			}

			t.Run("ParamWeights", func(t *testing.T) {
				gotQ, gotK, gotV, err := testutil.Exec3(b, []any{x, wQKV, bq, bk, bv}, func(f compute.Function, params []compute.Value) (compute.Value, compute.Value, compute.Value, error) {
					return f.FusedAttentionQKVProjection(params[0], params[1], params[2], params[3], params[4], qDim, kvDim)
				})
				if err != nil && compute.IsNotImplemented(err) {
					t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
				}
				if err != nil {
					t.Fatalf("Large QKV Projection (param weights) failed: %+v", err)
				}
				if ok, diff := testutil.IsInDelta(wantQ, gotQ, matmulFloat32Tolerance); !ok {
					t.Errorf("Large Q mismatch:\n%s", diff)
				}
				if ok, diff := testutil.IsInDelta(wantK, gotK, matmulFloat32Tolerance); !ok {
					t.Errorf("Large K mismatch:\n%s", diff)
				}
				if ok, diff := testutil.IsInDelta(wantV, gotV, matmulFloat32Tolerance); !ok {
					t.Errorf("Large V mismatch:\n%s", diff)
				}
			})

			t.Run("ConstWeights", func(t *testing.T) {
				gotQ, gotK, gotV, err := testutil.Exec3(b, []any{x, bq, bk, bv}, func(f compute.Function, params []compute.Value) (compute.Value, compute.Value, compute.Value, error) {
					wConst, err := f.Constant(wQKVFlat, inFeatures, totalOut)
					if err != nil {
						return nil, nil, nil, err
					}
					return f.FusedAttentionQKVProjection(params[0], wConst, params[1], params[2], params[3], qDim, kvDim)
				})
				if err != nil && compute.IsNotImplemented(err) {
					t.Skipf("Skipping for %q, these parameters not supported: %v", b, err)
				}
				if err != nil {
					t.Fatalf("Large QKV Projection (const weights) failed: %+v", err)
				}
				if ok, diff := testutil.IsInDelta(wantQ, gotQ, matmulFloat32Tolerance); !ok {
					t.Errorf("Large ConstWeights Q mismatch:\n%s", diff)
				}
				if ok, diff := testutil.IsInDelta(wantK, gotK, matmulFloat32Tolerance); !ok {
					t.Errorf("Large ConstWeights K mismatch:\n%s", diff)
				}
				if ok, diff := testutil.IsInDelta(wantV, gotV, matmulFloat32Tolerance); !ok {
					t.Errorf("Large ConstWeights V mismatch:\n%s", diff)
				}
			})
		})
	})

	testFusedQuantizedDense(t, b)
	testFusedQuantizedDenseVJP(t, b)
	testQuantizedGather(t, b)
	testFusedRoPE(t, b)
	testFusedLinearAttention(t, b)
}
