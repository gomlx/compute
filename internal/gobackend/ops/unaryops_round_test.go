// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package ops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/ops"
	"github.com/gomlx/compute/shapes"
)

func runUnaryRoundOp(t *testing.T, opName string, opFn func(*gobackend.Function, compute.Value) (compute.Value, error), shape shapes.Shape, data any) any {
	t.Helper()
	builder := backend.Builder(opName).(*gobackend.Builder)
	main := builder.Main().(*gobackend.Function)
	inNode, err := main.Parameter("x", shape, nil)
	if err != nil {
		t.Fatalf("Parameter failed: %+v", err)
	}
	outNode, err := opFn(main, inNode)
	if err != nil {
		t.Fatalf("%s failed: %+v", opName, err)
	}
	if err := main.Return([]compute.Value{outNode}, nil); err != nil {
		t.Fatalf("Return failed: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile failed: %+v", err)
	}
	defer exec.Finalize()

	inBuf, err := backend.BufferFromFlatData(0, data, shape)
	if err != nil {
		t.Fatalf("BufferFromFlatData failed: %+v", err)
	}
	defer inBuf.Finalize()

	outputs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer outputs[0].Finalize()

	outFlat := outputs[0].(*gobackend.Buffer).Flat
	// Clone so buffer finalization cannot reuse it.
	switch s := outFlat.(type) {
	case []float32:
		return append([]float32(nil), s...)
	case []float64:
		return append([]float64(nil), s...)
	case []float16.Float16:
		return append([]float16.Float16(nil), s...)
	case []bfloat16.BFloat16:
		return append([]bfloat16.BFloat16(nil), s...)
	default:
		t.Fatalf("unexpected output slice type %T", outFlat)
		return nil
	}
}

func TestRoundFloorCeilSIMD(t *testing.T) {
	type roundOpSpec struct {
		name string
		fn   func(*gobackend.Function, compute.Value) (compute.Value, error)
		ref  func(float64) float64
	}
	roundOps := []roundOpSpec{
		{"Round", ops.Round, math.RoundToEven},
		{"Floor", ops.Floor, math.Floor},
		{"Ceil", ops.Ceil, math.Ceil},
	}

	edgeF64 := []float64{
		-3.5, -2.5, -1.5, -0.5, -0.1, math.Copysign(0, -1), 0.0, 0.1,
		0.5, 1.5, 2.5, 3.5, -127.49, 127.51, 255.0, -255.0,
		8388607.5, -8388607.5, 8388608.0, -8388608.0,
		math.Inf(1), math.Inf(-1), math.NaN(),
	}
	lengths := []int{1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 2050, 70000}

	sameFloat32 := func(got, want float32) bool {
		if math.IsNaN(float64(want)) {
			return math.IsNaN(float64(got))
		}
		return got == want && math.Signbit(float64(got)) == math.Signbit(float64(want))
	}
	sameFloat64 := func(got, want float64) bool {
		if math.IsNaN(want) {
			return math.IsNaN(got)
		}
		return got == want && math.Signbit(got) == math.Signbit(want)
	}

	for _, spec := range roundOps {
		t.Run(spec.name, func(t *testing.T) {
			t.Run("Float32_Edges", func(t *testing.T) {
				in := make([]float32, len(edgeF64))
				for i, v := range edgeF64 {
					in[i] = float32(v)
				}
				got := runUnaryRoundOp(t, spec.name+"_f32_edges", spec.fn, shapes.Make(dtypes.Float32, len(in)), in).([]float32)
				for i, x := range in {
					want := float32(spec.ref(float64(x)))
					if !sameFloat32(got[i], want) {
						t.Errorf("idx %d (in=%v): got %v (sign=%v), want %v (sign=%v)",
							i, x, got[i], math.Signbit(float64(got[i])), want, math.Signbit(float64(want)))
					}
				}
			})

			t.Run("Float64_Edges", func(t *testing.T) {
				got := runUnaryRoundOp(t, spec.name+"_f64_edges", spec.fn, shapes.Make(dtypes.Float64, len(edgeF64)), edgeF64).([]float64)
				for i, x := range edgeF64 {
					want := spec.ref(x)
					if !sameFloat64(got[i], want) {
						t.Errorf("idx %d (in=%v): got %v (sign=%v), want %v (sign=%v)",
							i, x, got[i], math.Signbit(got[i]), want, math.Signbit(want))
					}
				}
			})

			for _, n := range lengths {
				t.Run(fmt.Sprintf("Float32_N%d", n), func(t *testing.T) {
					in := make([]float32, n)
					for i := range in {
						in[i] = float32((i%511)-255)*0.25 + 0.125*float32(i%3)
					}
					got := runUnaryRoundOp(t, fmt.Sprintf("%s_f32_%d", spec.name, n), spec.fn, shapes.Make(dtypes.Float32, n), in).([]float32)
					for i, x := range in {
						want := float32(spec.ref(float64(x)))
						if !sameFloat32(got[i], want) {
							t.Fatalf("idx %d (in=%v): got %v, want %v", i, x, got[i], want)
						}
					}
				})
			}

			for _, n := range []int{1, 7, 16, 33, 2050} {
				t.Run(fmt.Sprintf("Float64_N%d", n), func(t *testing.T) {
					in := make([]float64, n)
					for i := range in {
						in[i] = float64((i%511)-255) * 0.25
					}
					got := runUnaryRoundOp(t, fmt.Sprintf("%s_f64_%d", spec.name, n), spec.fn, shapes.Make(dtypes.Float64, n), in).([]float64)
					for i, x := range in {
						want := spec.ref(x)
						if !sameFloat64(got[i], want) {
							t.Fatalf("idx %d (in=%v): got %v, want %v", i, x, got[i], want)
						}
					}
				})

				t.Run(fmt.Sprintf("Float16_N%d", n), func(t *testing.T) {
					in := make([]float16.Float16, n)
					for i := range in {
						in[i] = float16.FromFloat32(float32((i%127)-63) * 0.25)
					}
					got := runUnaryRoundOp(t, fmt.Sprintf("%s_f16_%d", spec.name, n), spec.fn, shapes.Make(dtypes.Float16, n), in).([]float16.Float16)
					for i, x := range in {
						want := float16.FromFloat32(float32(spec.ref(float64(x.Float32()))))
						if got[i] != want {
							t.Fatalf("idx %d (in=%v): got %v, want %v", i, x.Float32(), got[i].Float32(), want.Float32())
						}
					}
				})

				t.Run(fmt.Sprintf("BFloat16_N%d", n), func(t *testing.T) {
					in := make([]bfloat16.BFloat16, n)
					for i := range in {
						in[i] = bfloat16.FromFloat32(float32((i%127)-63) * 0.25)
					}
					got := runUnaryRoundOp(t, fmt.Sprintf("%s_bf16_%d", spec.name, n), spec.fn, shapes.Make(dtypes.BFloat16, n), in).([]bfloat16.BFloat16)
					for i, x := range in {
						want := bfloat16.FromFloat32(float32(spec.ref(float64(x.Float32()))))
						if got[i] != want {
							t.Fatalf("idx %d (in=%v): got %v, want %v", i, x.Float32(), got[i].Float32(), want.Float32())
						}
					}
				})
			}
		})
	}
}
