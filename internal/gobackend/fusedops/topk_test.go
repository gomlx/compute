// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestFusedTopKLargeAndSpecials(t *testing.T) {
	bPar, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer bPar.Finalize()

	bSeq, err := gobackend.New("parallelism=1")
	if err != nil {
		t.Fatalf("gobackend.New(parallelism=1): %+v", err)
	}
	defer bSeq.Finalize()

	for _, dt := range []dtypes.DType{dtypes.Float32, dtypes.Float16, dtypes.BFloat16} {
		for _, smallest := range []bool{false, true} {
			for _, k := range []int{1, 16, 32} {
				name := fmt.Sprintf("%s_smallest=%v_k=%d", dt, smallest, k)
				t.Run(name, func(t *testing.T) {
					const rows, cols = 4, 65537
					shape := shapes.Make(dt, 1, rows, cols)
					rawF32 := make([]float32, rows*cols)
					for r := range rows {
						for c := range cols {
							idx := r*cols + c
							v := float32(math.Sin(float64(r+1)*0.7+float64(c)*0.013) * 10.0)
							// Inject ties, NaNs, and +/-Inf to test exact ordering and tie-breaking.
							switch c {
							case 100, 20000, 50000:
								v = 12.5
							case 101, 20001, 50001:
								v = -12.5
							case 5, 32768:
								v = float32(math.NaN())
							case 777:
								if r == 1 {
									v = float32(math.Inf(1))
								}
							case 888:
								if r == 2 {
									v = float32(math.Inf(-1))
								}
							}
							rawF32[idx] = v
						}
					}

					var data any
					switch dt {
					case dtypes.Float32:
						data = rawF32
					case dtypes.Float16:
						s := make([]float16.Float16, len(rawF32))
						for i, v := range rawF32 {
							s[i] = float16.FromFloat32(v)
						}
						data = s
					case dtypes.BFloat16:
						s := make([]bfloat16.BFloat16, len(rawF32))
						for i, v := range rawF32 {
							s[i] = bfloat16.FromFloat32(v)
						}
						data = s
					}

					runOn := func(b compute.Backend) ([]float32, []int32) {
						builder := b.Builder("topk_test")
						fn := builder.Main()
						xP, _ := fn.Parameter("x", shape, nil)
						vOut, iOut, err := fn.FusedTopK(xP, k, compute.FusedTopKConfig{Axis: -1, Smallest: smallest})
						if err != nil {
							t.Fatalf("FusedTopK: %+v", err)
						}
						_ = fn.Return([]compute.Value{vOut, iOut}, nil)
						exec, err := builder.Compile()
						if err != nil {
							t.Fatalf("Compile: %+v", err)
						}
						defer exec.Finalize()

						xBuf, _ := b.BufferFromFlatData(0, data, shape)
						defer xBuf.Finalize()
						outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
						if err != nil {
							t.Fatalf("Execute: %+v", err)
						}
						defer outs[0].Finalize()
						defer outs[1].Finalize()

						idxs := make([]int32, rows*k)
						_ = outs[1].ToFlatData(idxs)
						vals := make([]float32, rows*k)
						switch dt {
						case dtypes.Float32:
							_ = outs[0].ToFlatData(vals)
						case dtypes.Float16:
							raw := make([]float16.Float16, rows*k)
							_ = outs[0].ToFlatData(raw)
							for i, v := range raw {
								vals[i] = v.Float32()
							}
						case dtypes.BFloat16:
							raw := make([]bfloat16.BFloat16, rows*k)
							_ = outs[0].ToFlatData(raw)
							for i, v := range raw {
								vals[i] = v.Float32()
							}
						}
						return vals, idxs
					}

					gotV, gotI := runOn(bPar)
					wantV, wantI := runOn(bSeq)
					for i := range wantI {
						if gotI[i] != wantI[i] {
							t.Fatalf("idx[%d]: got=%d (val=%v) want=%d (val=%v)", i, gotI[i], gotV[i], wantI[i], wantV[i])
						}
						if math.IsNaN(float64(wantV[i])) {
							if !math.IsNaN(float64(gotV[i])) {
								t.Fatalf("val[%d]: got=%v want=NaN", i, gotV[i])
							}
						} else if gotV[i] != wantV[i] {
							t.Fatalf("val[%d]: got=%v want=%v", i, gotV[i], wantV[i])
						}
					}
				})
			}
		}
	}
}

func BenchmarkFusedTopK(b *testing.B) {
	be, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %+v", err)
	}
	defer be.Finalize()

	for _, tc := range []struct {
		name string
		dt   dtypes.DType
		rows int
		cols int
		k    int
	}{
		{"DFlash2_F16_4x202048_k16", dtypes.Float16, 4, 202048, 16},
		{"DFlash2_F32_4x202048_k16", dtypes.Float32, 4, 202048, 16},
		{"DFlash2_F16_15x202048_k16", dtypes.Float16, 15, 202048, 16},
	} {
		b.Run(tc.name, func(b *testing.B) {
			shape := shapes.Make(tc.dt, 1, tc.rows, tc.cols)
			builder := be.Builder("topk_bench")
			fn := builder.Main()
			xP, _ := fn.Parameter("x", shape, nil)
			vOut, iOut, err := fn.FusedTopK(xP, tc.k, compute.FusedTopKConfig{Axis: -1})
			if err != nil {
				b.Fatalf("FusedTopK: %+v", err)
			}
			_ = fn.Return([]compute.Value{vOut, iOut}, nil)
			exec, err := builder.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			var data any
			if tc.dt == dtypes.Float32 {
				s := make([]float32, tc.rows*tc.cols)
				for i := range s {
					s[i] = float32(math.Sin(float64(i)*0.017) * 8.0)
				}
				data = s
			} else {
				s := make([]float16.Float16, tc.rows*tc.cols)
				for i := range s {
					s[i] = float16.FromFloat32(float32(math.Sin(float64(i)*0.017) * 8.0))
				}
				data = s
			}
			xBuf, _ := be.BufferFromFlatData(0, data, shape)
			defer xBuf.Finalize()

			for range 3 {
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
				outs[1].Finalize()
			}
			b.ResetTimer()
			for b.Loop() {
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
				outs[1].Finalize()
			}
		})
	}
}
