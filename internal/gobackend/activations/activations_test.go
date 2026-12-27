// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package activations_test

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/support/testutil"
)

func TestActivationsFloat32(t *testing.T) {
	sizes := []int{1, 7, 8, 15, 16, 31, 32, 65, 1000, 8192}

	for _, sz := range sizes {
		inputs := make([]float32, sz)
		for i := range inputs {
			inputs[i] = float32(i-sz/2) * 0.1
		}

		t.Run("Relu", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationRelu)
			if fn == nil {
				t.Fatal("Relu implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				want := max(x, 0)
				if data[i] != want {
					t.Fatalf("Relu[%d] got %f, want %f", i, data[i], want)
				}
			}
		})

		t.Run("Relu2", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationRelu2)
			if fn == nil {
				t.Fatal("Relu2 implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				r := max(x, 0)
				want := r * r
				if ok, diff := testutil.IsInDelta(want, data[i], 1e-4); !ok {
					t.Fatalf("Relu2[%d] (x=%f) mismatch: %s", i, x, diff)
				}
			}
		})

		t.Run("HardSwish", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationHardSwish)
			if fn == nil {
				t.Fatal("HardSwish implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				shapeX := min(max(x*(1.0/6.0)+0.5, 0), 1)
				want := x * shapeX
				if ok, diff := testutil.IsInDelta(want, data[i], 1e-5); !ok {
					t.Fatalf("HardSwish[%d] mismatch: %s", i, diff)
				}
			}
		})

		t.Run("Silu", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationSilu)
			if fn == nil {
				t.Fatal("Silu implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				want := float32(float64(x) / (1.0 + math.Exp(float64(-x))))
				// Fast exp allows relative error < 1e-4
				if ok, diff := testutil.IsInRelativeDelta(want, data[i], 1e-4); !ok {
					if math.Abs(float64(want-data[i])) > 1e-5 {
						t.Fatalf("Silu[%d] (x=%f) mismatch: %s", i, x, diff)
					}
				}
			}
		})

		t.Run("Tanh", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationTanh)
			if fn == nil {
				t.Fatal("Tanh implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				want := float32(math.Tanh(float64(x)))
				if ok, diff := testutil.IsInDelta(want, data[i], 1e-4); !ok {
					t.Fatalf("Tanh[%d] (x=%f) mismatch: %s", i, x, diff)
				}
			}
		})

		t.Run("Gelu", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationGelu)
			if fn == nil {
				t.Fatal("Gelu implementation not found")
			}
			fn(data)
			for i, x := range inputs {
				xf := float64(x)
				want := float32(xf * 0.5 * (1.0 + math.Erf(xf/math.Sqrt2)))
				if ok, diff := testutil.IsInDelta(want, data[i], 1e-4); !ok {
					t.Fatalf("Gelu[%d] (x=%f) mismatch: %s", i, x, diff)
				}
			}
		})

		t.Run("GeluApproximate", func(t *testing.T) {
			data := append([]float32(nil), inputs...)
			fn := activations.Get[float32](compute.ActivationGeluApproximate)
			if fn == nil {
				t.Fatal("GeluApproximate implementation not found")
			}
			fn(data)
			sqrt2ByPi := float64(math.Sqrt(2.0 / math.Pi))
			for i, x := range inputs {
				xf := float64(x)
				inner := sqrt2ByPi * (xf + 0.044715*xf*xf*xf)
				want := float32(xf * 0.5 * (1.0 + math.Tanh(inner)))
				if ok, diff := testutil.IsInDelta(want, data[i], 1e-4); !ok {
					t.Fatalf("GeluApproximate[%d] (x=%f) mismatch: %s", i, x, diff)
				}
			}
		})

		t.Run("Softplus", func(t *testing.T) {
			for _, beta := range []float64{0, 0.5, 2.5} {
				effBeta := beta
				if effBeta == 0 {
					effBeta = 1.0
				}
				data := append([]float32(nil), inputs...)
				fn, _ := activations.GetForConfig[float32](compute.ActivationConfig{
					Type: compute.ActivationSoftplus,
					Beta: beta,
				})
				if fn == nil {
					t.Fatalf("Softplus(beta=%v) implementation not found", beta)
				}
				fn(data)
				for i, x := range inputs {
					z := effBeta * float64(x)
					var want float32
					if z > 0 {
						want = float32((z + math.Log1p(math.Exp(-z))) / effBeta)
					} else {
						want = float32(math.Log1p(math.Exp(z)) / effBeta)
					}
					if ok, diff := testutil.IsInDelta(want, data[i], 1e-5); !ok {
						t.Fatalf("Softplus(beta=%v)[%d] (x=%f) mismatch: %s", beta, i, x, diff)
					}
				}
			}
		})
	}
}

func TestActivationsBFloat16(t *testing.T) {
	data := []bfloat16.BFloat16{
		bfloat16.FromFloat32(-2.0),
		bfloat16.FromFloat32(-0.5),
		bfloat16.FromFloat32(0.0),
		bfloat16.FromFloat32(0.5),
		bfloat16.FromFloat32(2.0),
	}
	reluFn := activations.Get[bfloat16.BFloat16](compute.ActivationRelu)
	if reluFn == nil {
		t.Fatal("Relu BF16 implementation not found")
	}
	res := append([]bfloat16.BFloat16(nil), data...)
	reluFn(res)

	if res[0].Float32() != 0 || res[1].Float32() != 0 || res[2].Float32() != 0 {
		t.Errorf("Relu BF16 negative values should be zero")
	}
	if res[3].Float32() != 0.5 || res[4].Float32() != 2.0 {
		t.Errorf("Relu BF16 positive values unchanged")
	}
}

func TestActivationsFloat16(t *testing.T) {
	data := []float16.Float16{
		float16.FromFloat32(-2.0),
		float16.FromFloat32(-0.5),
		float16.FromFloat32(0.0),
		float16.FromFloat32(0.5),
		float16.FromFloat32(2.0),
	}
	reluFn := activations.Get[float16.Float16](compute.ActivationRelu)
	if reluFn == nil {
		t.Fatal("Relu F16 implementation not found")
	}
	res := append([]float16.Float16(nil), data...)
	reluFn(res)

	if res[0].Float32() != 0 || res[1].Float32() != 0 || res[2].Float32() != 0 {
		t.Errorf("Relu F16 negative values should be zero")
	}
	if res[3].Float32() != 0.5 || res[4].Float32() != 2.0 {
		t.Errorf("Relu F16 positive values unchanged")
	}
}

func TestVJPFromOutput(t *testing.T) {
	supportedActs := []compute.ActivationType{
		compute.ActivationNone,
		compute.ActivationRelu,
		compute.ActivationSigmoid,
		compute.ActivationHardSigmoid,
		compute.ActivationLeakyRelu,
		compute.ActivationSelu,
		compute.ActivationTanh,
	}

	t.Run("Float32", func(t *testing.T) {
		xs := []float32{-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0}
		dOut := []float32{1.0, -1.0, 2.0, 0.5, -2.0, 1.0, -0.5}

		for _, act := range supportedActs {
			t.Run(act.String(), func(t *testing.T) {
				ys := make([]float32, len(xs))
				activations.Execute[float32](nil, act, xs, ys)

				dz := make([]float32, len(xs))
				err := activations.ExecuteVJPFromOutput[float32](nil, act, ys, dOut, dz)
				if err != nil {
					t.Fatalf("unexpected error: %+v", err)
				}

				// Expected from full VJP with x
				expected := make([]float32, len(xs))
				activations.ExecuteVJP[float32](nil, act, ys, xs, dOut, expected)

				for i := range dz {
					if ok, diff := testutil.IsInDelta(expected[i], dz[i], 1e-4); !ok {
						t.Errorf("VJPFromOutput[%d] mismatch for %s: %s (got %f, want %f)", i, act, diff, dz[i], expected[i])
					}
				}
			})
		}
	})

	t.Run("Float64", func(t *testing.T) {
		xs := []float64{-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0}
		dOut := []float64{1.0, -1.0, 2.0, 0.5, -2.0, 1.0, -0.5}

		for _, act := range supportedActs {
			t.Run(act.String(), func(t *testing.T) {
				ys := make([]float64, len(xs))
				activations.Execute[float64](nil, act, xs, ys)

				dz := make([]float64, len(xs))
				err := activations.ExecuteVJPFromOutput[float64](nil, act, ys, dOut, dz)
				if err != nil {
					t.Fatalf("unexpected error: %+v", err)
				}

				expected := make([]float64, len(xs))
				activations.ExecuteVJP[float64](nil, act, ys, xs, dOut, expected)

				for i := range dz {
					if ok, diff := testutil.IsInDelta(expected[i], dz[i], 1e-6); !ok {
						t.Errorf("VJPFromOutput[%d] mismatch for %s: %s", i, act, diff)
					}
				}
			})
		}
	})

	t.Run("BFloat16", func(t *testing.T) {
		xsF32 := []float32{-2.0, -0.5, 0.0, 0.5, 2.0}
		dOutF32 := []float32{1.0, 1.0, 1.0, 1.0, 1.0}

		xs := make([]bfloat16.BFloat16, len(xsF32))
		dOut := make([]bfloat16.BFloat16, len(dOutF32))
		for i := range xs {
			xs[i] = bfloat16.FromFloat32(xsF32[i])
			dOut[i] = bfloat16.FromFloat32(dOutF32[i])
		}

		for _, act := range supportedActs {
			t.Run(act.String(), func(t *testing.T) {
				ys := make([]bfloat16.BFloat16, len(xs))
				activations.Execute[bfloat16.BFloat16](nil, act, xs, ys)

				dz := make([]bfloat16.BFloat16, len(xs))
				err := activations.ExecuteVJPFromOutput[bfloat16.BFloat16](nil, act, ys, dOut, dz)
				if err != nil {
					t.Fatalf("unexpected error: %+v", err)
				}

				expected := make([]bfloat16.BFloat16, len(xs))
				activations.ExecuteVJP[bfloat16.BFloat16](nil, act, ys, xs, dOut, expected)

				for i := range dz {
					if ok, diff := testutil.IsInDelta(expected[i].Float32(), dz[i].Float32(), 1e-2); !ok {
						t.Errorf("VJPFromOutput[%d] mismatch for %s: %s", i, act, diff)
					}
				}
			})
		}
	})

	t.Run("Float16", func(t *testing.T) {
		xsF32 := []float32{-2.0, -0.5, 0.0, 0.5, 2.0}
		dOutF32 := []float32{1.0, 1.0, 1.0, 1.0, 1.0}

		xs := make([]float16.Float16, len(xsF32))
		dOut := make([]float16.Float16, len(dOutF32))
		for i := range xs {
			xs[i] = float16.FromFloat32(xsF32[i])
			dOut[i] = float16.FromFloat32(dOutF32[i])
		}

		for _, act := range supportedActs {
			t.Run(act.String(), func(t *testing.T) {
				ys := make([]float16.Float16, len(xs))
				activations.Execute[float16.Float16](nil, act, xs, ys)

				dz := make([]float16.Float16, len(xs))
				err := activations.ExecuteVJPFromOutput[float16.Float16](nil, act, ys, dOut, dz)
				if err != nil {
					t.Fatalf("unexpected error: %+v", err)
				}

				expected := make([]float16.Float16, len(xs))
				activations.ExecuteVJP[float16.Float16](nil, act, ys, xs, dOut, expected)

				for i := range dz {
					if ok, diff := testutil.IsInDelta(expected[i].Float32(), dz[i].Float32(), 1e-2); !ok {
						t.Errorf("VJPFromOutput[%d] mismatch for %s: %s", i, act, diff)
					}
				}
			})
		}
	})

	t.Run("UnsupportedRejection", func(t *testing.T) {
		dummy := []float32{1.0}
		err := activations.ExecuteVJPFromOutput[float32](nil, compute.ActivationSilu, dummy, dummy, dummy)
		if err == nil {
			t.Errorf("expected error for ActivationSilu, got nil")
		}
		err = activations.ExecuteVJPFromOutput[float32](nil, compute.ActivationGelu, dummy, dummy, dummy)
		if err == nil {
			t.Errorf("expected error for ActivationGelu, got nil")
		}
		err = activations.ExecuteVJPFromOutput[float32](nil, compute.ActivationSoftplus, dummy, dummy, dummy)
		if err == nil {
			t.Errorf("expected error for ActivationSoftplus, got nil")
		}
	})
}

func TestRowPostOpAllElementwiseActivations(t *testing.T) {
	configs := []struct {
		name string
		cfg  compute.ActivationConfig
	}{
		{"Relu", compute.ActivationConfig{Type: compute.ActivationRelu}},
		{"Sigmoid", compute.ActivationConfig{Type: compute.ActivationSigmoid}},
		{"HardSigmoid", compute.ActivationConfig{Type: compute.ActivationHardSigmoid}},
		{"LeakyRelu", compute.ActivationConfig{Type: compute.ActivationLeakyRelu}},
		{"Selu", compute.ActivationConfig{Type: compute.ActivationSelu}},
		{"Silu", compute.ActivationConfig{Type: compute.ActivationSilu}},
		{"HardSwish", compute.ActivationConfig{Type: compute.ActivationHardSwish}},
		{"Tanh", compute.ActivationConfig{Type: compute.ActivationTanh}},
		{"Gelu", compute.ActivationConfig{Type: compute.ActivationGelu}},
		{"GeluApprox", compute.ActivationConfig{Type: compute.ActivationGeluApproximate}},
		{"Softplus", compute.ActivationConfig{Type: compute.ActivationSoftplus}},
		{"SoftplusBeta2_5", compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: 2.5}},
	}
	sizes := []int{0, 1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 129}

	t.Run("Float32", func(t *testing.T) {
		for _, tc := range configs {
			t.Run(tc.name, func(t *testing.T) {
				rowFn := activations.GetRowPostOpForConfig[float32](tc.cfg)
				if rowFn == nil {
					t.Fatalf("GetRowPostOpForConfig(%v) returned nil", tc.cfg)
				}
				refKernel, _ := activations.GetKernelForConfig[float32](tc.cfg)
				if refKernel == nil {
					t.Fatalf("GetKernelForConfig(%v) returned nil", tc.cfg)
				}
				for _, sz := range sizes {
					src := make([]float32, sz)
					res := make([]float32, sz)
					for i := range sz {
						src[i] = float32((i%23)-11) * 0.35
						res[i] = float32((i%13)-6) * 0.25
					}
					const bias = float32(-0.4)
					for _, hasBias := range []bool{false, true} {
						for _, hasRes := range []bool{false, true} {
							var resIn []float32
							if hasRes {
								resIn = res
							}
							// Reference: add bias/res then apply standalone kernel.
							tmp := make([]float32, sz)
							for i := range sz {
								v := src[i]
								if hasBias {
									v += bias
								}
								if hasRes {
									v += res[i]
								}
								tmp[i] = v
							}
							want := make([]float32, sz)
							refKernel(tmp, want)

							// Out-of-place
							gotOut := make([]float32, sz)
							rowFn(gotOut, src, resIn, hasBias, bias)
							for i := range sz {
								if math.Abs(float64(gotOut[i]-want[i])) > 1e-4*(1+math.Abs(float64(want[i]))) {
									t.Fatalf("out-of-place sz=%d hasBias=%v hasRes=%v [%d]: got %v, want %v",
										sz, hasBias, hasRes, i, gotOut[i], want[i])
								}
							}

							// In-place (dst == src)
							gotInPlace := append([]float32(nil), src...)
							rowFn(gotInPlace, gotInPlace, resIn, hasBias, bias)
							for i := range sz {
								if math.Abs(float64(gotInPlace[i]-want[i])) > 1e-4*(1+math.Abs(float64(want[i]))) {
									t.Fatalf("in-place sz=%d hasBias=%v hasRes=%v [%d]: got %v, want %v",
										sz, hasBias, hasRes, i, gotInPlace[i], want[i])
								}
							}
						}
					}
				}
			})
		}
	})

	t.Run("Float64", func(t *testing.T) {
		for _, tc := range configs {
			t.Run(tc.name, func(t *testing.T) {
				rowFn := activations.GetRowPostOpForConfig[float64](tc.cfg)
				if rowFn == nil {
					t.Fatalf("GetRowPostOpForConfig(%v) returned nil", tc.cfg)
				}
				refKernel, _ := activations.GetKernelForConfig[float64](tc.cfg)
				if refKernel == nil {
					t.Fatalf("GetKernelForConfig(%v) returned nil", tc.cfg)
				}
				for _, sz := range sizes {
					src := make([]float64, sz)
					res := make([]float64, sz)
					for i := range sz {
						src[i] = float64((i%23)-11) * 0.35
						res[i] = float64((i%13)-6) * 0.25
					}
					const bias = -0.4
					for _, hasBias := range []bool{false, true} {
						for _, hasRes := range []bool{false, true} {
							var resIn []float64
							if hasRes {
								resIn = res
							}
							tmp := make([]float64, sz)
							for i := range sz {
								v := src[i]
								if hasBias {
									v += bias
								}
								if hasRes {
									v += res[i]
								}
								tmp[i] = v
							}
							want := make([]float64, sz)
							refKernel(tmp, want)

							gotOut := make([]float64, sz)
							rowFn(gotOut, src, resIn, hasBias, bias)
							for i := range sz {
								if math.Abs(gotOut[i]-want[i]) > 1e-5*(1+math.Abs(want[i])) {
									t.Fatalf("out-of-place sz=%d hasBias=%v hasRes=%v [%d]: got %v, want %v",
										sz, hasBias, hasRes, i, gotOut[i], want[i])
								}
							}

							gotInPlace := append([]float64(nil), src...)
							rowFn(gotInPlace, gotInPlace, resIn, hasBias, bias)
							for i := range sz {
								if math.Abs(gotInPlace[i]-want[i]) > 1e-5*(1+math.Abs(want[i])) {
									t.Fatalf("in-place sz=%d hasBias=%v hasRes=%v [%d]: got %v, want %v",
										sz, hasBias, hasRes, i, gotInPlace[i], want[i])
								}
							}
						}
					}
				}
			})
		}
	})
}

