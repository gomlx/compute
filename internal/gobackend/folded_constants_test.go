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
