// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend_test

import (
	"math"
	"sync"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestFoldedConstantSubgraphCaching(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	builder := b.Builder("test_folded_constants")
	fn := builder.Main()

	// Build a constant chain like Qwen3.5 conv1d_weight: BF16 [4, 3] -> Transpose [3, 4] -> ConvertDType(F32)
	// plus a constant returned directly as an output, and a runtime parameter added to the frontier.
	rawVals := make([]bfloat16.BFloat16, 12)
	for i := range rawVals {
		rawVals[i] = bfloat16.FromFloat32(float32(i + 1))
	}
	c, err := fn.Constant(rawVals, 4, 3)
	if err != nil {
		t.Fatalf("Constant: %+v", err)
	}
	ct, err := fn.Transpose(c, 1, 0)
	if err != nil {
		t.Fatalf("Transpose: %+v", err)
	}
	cf, err := fn.ConvertDType(ct, dtypes.Float32)
	if err != nil {
		t.Fatalf("ConvertDType: %+v", err)
	}
	x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 3, 4), nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	sum, err := fn.Add(x, cf)
	if err != nil {
		t.Fatalf("Add: %+v", err)
	}
	// Also test slicing/reshaping a folded constant (view over cached buffer).
	sliced, err := fn.Slice(cf, []int{1, 0}, []int{3, 4}, []int{1, 1})
	if err != nil {
		t.Fatalf("Slice: %+v", err)
	}
	reshaped, err := fn.Reshape(sliced, 8)
	if err != nil {
		t.Fatalf("Reshape: %+v", err)
	}
	if err := fn.Return([]compute.Value{sum, cf, reshaped}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}

	// Run concurrently across goroutines to exercise CAS race, view refcounts, and output cloning.
	const numGoroutines = 8
	const numIters = 10
	var wg sync.WaitGroup
	errCh := make(chan error, numGoroutines)
	for g := range numGoroutines {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for iter := range numIters {
				offset := float32(gid*100 + iter)
				inData := make([]float32, 12)
				for i := range inData {
					inData[i] = offset + float32(i)*0.5
				}
				inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 3, 4))
				if err != nil {
					errCh <- err
					return
				}
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					errCh <- err
					return
				}
				gotSum := make([]float32, 12)
				gotCF := make([]float32, 12)
				gotView := make([]float32, 8)
				if err := outs[0].ToFlatData(gotSum); err != nil {
					errCh <- err
					return
				}
				if err := outs[1].ToFlatData(gotCF); err != nil {
					errCh <- err
					return
				}
				if err := outs[2].ToFlatData(gotView); err != nil {
					errCh <- err
					return
				}
				for _, o := range outs {
					_ = o.Finalize()
				}
				// Verify transposed [3, 4] values: ct[r, col] = raw[col*3 + r] = col*3 + r + 1.
				for r := range 3 {
					for col := range 4 {
						idx := r*4 + col
						wantCF := float32(col*3 + r + 1)
						if math.Abs(float64(gotCF[idx]-wantCF)) > 1e-5 {
							t.Errorf("cf[%d]=%v, want %v", idx, gotCF[idx], wantCF)
							return
						}
						wantSum := inData[idx] + wantCF
						if math.Abs(float64(gotSum[idx]-wantSum)) > 1e-5 {
							t.Errorf("sum[%d]=%v, want %v", idx, gotSum[idx], wantSum)
							return
						}
					}
				}
				for i := range 8 {
					if math.Abs(float64(gotView[i]-gotCF[4+i])) > 1e-5 {
						t.Errorf("view[%d]=%v, want %v", i, gotView[i], gotCF[4+i])
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Execute error: %+v", err)
	}

	exec.Finalize()
}

func TestFoldedConstantPureDenseMultiFrontier(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	builder := b.Builder("test_folded_dense_multi_frontier")
	fn := builder.Main()

	// Mimic a looped transformer conditioning DAG:
	//   c0 [1, 4] -> FusedDense(w0 [4, 4]) -> shared cond [1, 4]
	//     -> FusedDense(wGamma [8, 4], bGamma [8]) -> scale [1, 8]
	//     -> FusedDense(wBeta  [8, 4], bBeta  [8]) -> shift [1, 8]
	//   out = x * scale + shift
	c0, err := fn.Constant([]float32{1, 2, -1, 0.5}, 1, 4)
	if err != nil {
		t.Fatalf("Constant c0: %+v", err)
	}
	w0Data := []float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 2,
	}
	w0, err := fn.Constant(w0Data, 4, 4)
	if err != nil {
		t.Fatalf("Constant w0: %+v", err)
	}
	denseCfg := compute.DenseConfig{WeightLayout: compute.DenseLayoutOutputsInput}
	cond, err := fn.FusedDense(c0, w0, nil, denseCfg) // [1, 4] = [1, 2, -1, 1]
	if err != nil {
		t.Fatalf("FusedDense cond: %+v", err)
	}

	wGammaData := make([]float32, 8*4)
	wBetaData := make([]float32, 8*4)
	bGammaData := make([]float32, 8)
	bBetaData := make([]float32, 8)
	for o := range 8 {
		wGammaData[o*4+(o%4)] = 1.0
		wBetaData[o*4+((o+1)%4)] = 0.5
		bGammaData[o] = 1.0
		bBetaData[o] = float32(o) * 0.25
	}
	wGamma, err := fn.Constant(wGammaData, 8, 4)
	if err != nil {
		t.Fatalf("Constant wGamma: %+v", err)
	}
	bGamma, err := fn.Constant(bGammaData, 8)
	if err != nil {
		t.Fatalf("Constant bGamma: %+v", err)
	}
	wBeta, err := fn.Constant(wBetaData, 8, 4)
	if err != nil {
		t.Fatalf("Constant wBeta: %+v", err)
	}
	bBeta, err := fn.Constant(bBetaData, 8)
	if err != nil {
		t.Fatalf("Constant bBeta: %+v", err)
	}

	scale, err := fn.FusedDense(cond, wGamma, bGamma, denseCfg) // [1, 8]
	if err != nil {
		t.Fatalf("FusedDense scale: %+v", err)
	}
	shift, err := fn.FusedDense(cond, wBeta, bBeta, denseCfg) // [1, 8]
	if err != nil {
		t.Fatalf("FusedDense shift: %+v", err)
	}

	x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 8), nil)
	if err != nil {
		t.Fatalf("Parameter x: %+v", err)
	}
	scaled, err := fn.Mul(x, scale)
	if err != nil {
		t.Fatalf("Mul: %+v", err)
	}
	out, err := fn.Add(scaled, shift)
	if err != nil {
		t.Fatalf("Add: %+v", err)
	}
	if err := fn.Return([]compute.Value{out}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}

	condVals := []float32{1, 2, -1, 1}
	wantScale := make([]float32, 8)
	wantShift := make([]float32, 8)
	for o := range 8 {
		wantScale[o] = condVals[o%4] + 1.0
		wantShift[o] = 0.5*condVals[(o+1)%4] + float32(o)*0.25
	}

	const numGoroutines = 8
	const numIters = 10
	var wg sync.WaitGroup
	errCh := make(chan error, numGoroutines)
	for g := range numGoroutines {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for iter := range numIters {
				inData := make([]float32, 8)
				for i := range inData {
					inData[i] = float32(gid*10+iter) + float32(i)*0.1
				}
				inBuf, err := b.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 1, 8))
				if err != nil {
					errCh <- err
					return
				}
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{true}, 0)
				if err != nil {
					errCh <- err
					return
				}
				got := make([]float32, 8)
				if err := outs[0].ToFlatData(got); err != nil {
					errCh <- err
					return
				}
				_ = outs[0].Finalize()
				for i := range 8 {
					want := inData[i]*wantScale[i] + wantShift[i]
					if math.Abs(float64(got[i]-want)) > 1e-5 {
						t.Errorf("got[%d]=%v, want %v", i, got[i], want)
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Execute error: %+v", err)
	}

	exec.Finalize()
}
