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

func buildQ4KWeightBytes(N, K int) []uint8 {
	bytesPerRow := (K / 256) * compute.GGMLQ4_K.BytesPerBlock()
	w := make([]uint8, N*bytesPerRow)
	// Fill with valid non-zero FP16 d/dmin scales and deterministic nibbles.
	dBits := float16.FromFloat32(0.02).Bits()
	dminBits := float16.FromFloat32(0.01).Bits()
	for n := range N {
		row := w[n*bytesPerRow : (n+1)*bytesPerRow]
		for b := range K / 256 {
			blk := row[b*144 : (b+1)*144]
			blk[0] = byte(dBits)
			blk[1] = byte(dBits >> 8)
			blk[2] = byte(dminBits)
			blk[3] = byte(dminBits >> 8)
			for i := 4; i < 16; i++ {
				blk[i] = byte((n + b + i) & 0x3F)
			}
			for i := 16; i < 144; i++ {
				blk[i] = byte(((n*7 + b*3 + i) & 0x0F) | (((n + b*5 + i*3) & 0x0F) << 4))
			}
		}
	}
	return w
}

func buildQ8_0WeightBytes(N, K int) []uint8 {
	bytesPerRow := (K / 32) * compute.GGMLQ8_0.BytesPerBlock()
	w := make([]uint8, N*bytesPerRow)
	dBits := float16.FromFloat32(0.015).Bits()
	for n := range N {
		row := w[n*bytesPerRow : (n+1)*bytesPerRow]
		for b := range K / 32 {
			blk := row[b*34 : (b+1)*34]
			blk[0] = byte(dBits)
			blk[1] = byte(dBits >> 8)
			for i := 2; i < 34; i++ {
				blk[i] = byte(int8(((n*5 + b*3 + i*7) % 11) - 5))
			}
		}
	}
	return w
}

func TestFusedQuantizedDenseHalfFusedActAndOut(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	type tc struct {
		name      string
		dt        dtypes.DType
		wType     compute.GGMLQuantType
		M, K, N   int
		act       compute.ActivationType
		withBias  bool
		multiSibs int
		tol       float64
	}
	cases := []tc{
		{"F16_Q4K_Single_M5_K512_N64", dtypes.Float16, compute.GGMLQ4_K, 5, 512, 64, compute.ActivationNone, true, 1, 2e-2},
		{"F16_Q4K_Single_M17_K4608_N96_SiLU", dtypes.Float16, compute.GGMLQ4_K, 17, 4608, 96, compute.ActivationSilu, false, 1, 5e-2},
		{"BF16_Q4K_Single_M9_K4352_N64", dtypes.BFloat16, compute.GGMLQ4_K, 9, 4352, 64, compute.ActivationNone, true, 1, 8e-2},
		{"F16_Q8_0_Single_M7_K4128_N48", dtypes.Float16, compute.GGMLQ8_0, 7, 4128, 48, compute.ActivationNone, false, 1, 5e-2},
		{"F16_Q4K_Multi_Prefill_M16_K4352_N64", dtypes.Float16, compute.GGMLQ4_K, 16, 4352, 64, compute.ActivationNone, true, 3, 5e-2},
		{"BF16_Q4K_Multi_Decode_M5_K512_N48", dtypes.BFloat16, compute.GGMLQ4_K, 5, 512, 48, compute.ActivationSilu, false, 2, 8e-2},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			xF32 := make([]float32, c.M*c.K)
			for i := range xF32 {
				xF32[i] = float32(math.Sin(float64(i)*0.07)) * 0.25
			}
			// Round-trip xF32 through target half dtype so F32 reference sees identical input values.
			var xHalf any
			switch c.dt {
			case dtypes.Float16:
				s := make([]float16.Float16, len(xF32))
				for i, v := range xF32 {
					s[i] = float16.FromFloat32(v)
					xF32[i] = s[i].Float32()
				}
				xHalf = s
			case dtypes.BFloat16:
				s := make([]bfloat16.BFloat16, len(xF32))
				for i, v := range xF32 {
					s[i] = bfloat16.FromFloat32(v)
					xF32[i] = s[i].Float32()
				}
				xHalf = s
			}

			bytesPerRow := (c.K / c.wType.ValuesPerBlock()) * c.wType.BytesPerBlock()
			wList := make([][]uint8, c.multiSibs)
			biasListF32 := make([][]float32, c.multiSibs)
			biasListHalf := make([]any, c.multiSibs)
			for s := range c.multiSibs {
				if c.wType == compute.GGMLQ4_K {
					wList[s] = buildQ4KWeightBytes(c.N, c.K)
				} else {
					wList[s] = buildQ8_0WeightBytes(c.N, c.K)
				}
				if c.withBias {
					bf := make([]float32, c.N)
					for j := range c.N {
						bf[j] = float32(s+1) * 0.05 * float32(math.Cos(float64(j)*0.2))
					}
					switch c.dt {
					case dtypes.Float16:
						bh := make([]float16.Float16, c.N)
						for j, v := range bf {
							bh[j] = float16.FromFloat32(v)
							bf[j] = bh[j].Float32()
						}
						biasListHalf[s] = bh
					case dtypes.BFloat16:
						bh := make([]bfloat16.BFloat16, c.N)
						for j, v := range bf {
							bh[j] = bfloat16.FromFloat32(v)
							bf[j] = bh[j].Float32()
						}
						biasListHalf[s] = bh
					}
					biasListF32[s] = bf
				}
			}

			runGraph := func(dt dtypes.DType, xData any, biases []any) [][]float32 {
				builder := b.Builder("test_qd_half")
				fn := builder.Main()
				xParam, err := fn.Parameter("x", shapes.Make(dt, c.M, c.K), nil)
				if err != nil {
					t.Fatalf("Parameter x: %+v", err)
				}
				outs := make([]compute.Value, c.multiSibs)
				for s := range c.multiSibs {
					wConst, err := fn.Constant(wList[s], c.N, bytesPerRow)
					if err != nil {
						t.Fatalf("Constant w: %+v", err)
					}
					var bVal compute.Value
					if c.withBias {
						bVal, err = fn.Constant(biases[s], c.N)
						if err != nil {
							t.Fatalf("Constant bias: %+v", err)
						}
					}
					y, err := fn.FusedQuantizedDense(xParam, wConst, bVal, compute.FusedQuantizedDenseConfig{
						WeightQuantization: &compute.Quantization{
							Scheme:   compute.QuantGGML,
							GGMLType: c.wType,
						},
						WeightLayout:    compute.DenseLayoutOutputsInput,
						QuantizedMatmul: true,
						Activation:      compute.ActivationConfig{Type: c.act},
					})
					if err != nil {
						t.Fatalf("FusedQuantizedDense: %+v", err)
					}
					outs[s] = y
				}
				if err := fn.Return(outs, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				xBuf, err := b.BufferFromFlatData(0, xData, shapes.Make(dt, c.M, c.K))
				if err != nil {
					t.Fatalf("BufferFromFlatData: %+v", err)
				}
				defer xBuf.Finalize()

				resBufs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				res := make([][]float32, len(resBufs))
				for i, rb := range resBufs {
					defer rb.Finalize()
					switch dt {
					case dtypes.Float32:
						got := make([]float32, c.M*c.N)
						if err := rb.ToFlatData(got); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						res[i] = got
					case dtypes.Float16:
						raw := make([]float16.Float16, c.M*c.N)
						if err := rb.ToFlatData(raw); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						got := make([]float32, len(raw))
						for j, v := range raw {
							got[j] = v.Float32()
						}
						res[i] = got
					case dtypes.BFloat16:
						raw := make([]bfloat16.BFloat16, c.M*c.N)
						if err := rb.ToFlatData(raw); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						got := make([]float32, len(raw))
						for j, v := range raw {
							got[j] = v.Float32()
						}
						res[i] = got
					}
				}
				return res
			}

			biasesF32Any := make([]any, c.multiSibs)
			for s := range c.multiSibs {
				biasesF32Any[s] = biasListF32[s]
			}
			want := runGraph(dtypes.Float32, xF32, biasesF32Any)
			got := runGraph(c.dt, xHalf, biasListHalf)

			for s := range c.multiSibs {
				maxDiff := 0.0
				for i := range want[s] {
					w := want[s][i]
					switch c.dt {
					case dtypes.Float16:
						w = float16.FromFloat32(w).Float32()
					case dtypes.BFloat16:
						w = bfloat16.FromFloat32(w).Float32()
					}
					d := math.Abs(float64(got[s][i] - w))
					if d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff > 0 {
					t.Fatalf("sibling %d: maxDiff=%g (expected exact match with rounded Float32 reference)", s, maxDiff)
				}
			}
		})
	}
}

func TestFusedMultiQuantizedDenseGatedMulFallback(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer b.Finalize()

	// Parameter (uncached) weights force execFusedMultiQuantizedDense with data.gatedMul == true
	// (len(outputs) == 1, numSibs == 2) through the sequential fallback path across both
	// decode (M <= 6) and prefill (M > 6) shapes and Float32/Float16/BFloat16 dtypes.
	cases := []struct {
		name    string
		dt      dtypes.DType
		M, K, N int
	}{
		{"F32_Prefill_M8_K32_N64", dtypes.Float32, 8, 32, 64},
		{"F16_Prefill_M8_K32_N64", dtypes.Float16, 8, 32, 64},
		{"BF16_Decode_M2_K32_N32", dtypes.BFloat16, 2, 32, 32},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			bytesPerRow := (c.K / compute.GGMLQ8_0.ValuesPerBlock()) * compute.GGMLQ8_0.BytesPerBlock()
			wGate := buildQ8_0WeightBytes(c.N, c.K)
			wUp := buildQ8_0WeightBytes(c.N, c.K)
			// Perturb wUp so gate and up projections differ.
			for i := 2; i < len(wUp); i += 7 {
				wUp[i] ^= 0x03
			}

			xF32 := make([]float32, c.M*c.K)
			for i := range xF32 {
				xF32[i] = float32(math.Sin(float64(i)*0.11)) * 0.25
			}
			var xData any = xF32
			switch c.dt {
			case dtypes.Float16:
				s := make([]float16.Float16, len(xF32))
				for i, v := range xF32 {
					s[i] = float16.FromFloat32(v)
					xF32[i] = s[i].Float32()
				}
				xData = s
			case dtypes.BFloat16:
				s := make([]bfloat16.BFloat16, len(xF32))
				for i, v := range xF32 {
					s[i] = bfloat16.FromFloat32(v)
					xF32[i] = s[i].Float32()
				}
				xData = s
			}

			run := func(dt dtypes.DType, xIn any, fusedGated bool) []float32 {
				builder := b.Builder("test_gated_fallback")
				fn := builder.Main()
				xParam, err := fn.Parameter("x", shapes.Make(dt, c.M, c.K), nil)
				if err != nil {
					t.Fatalf("Parameter x: %+v", err)
				}
				wgParam, err := fn.Parameter("wg", shapes.Make(dtypes.Uint8, c.N, bytesPerRow), nil)
				if err != nil {
					t.Fatalf("Parameter wg: %+v", err)
				}
				wuParam, err := fn.Parameter("wu", shapes.Make(dtypes.Uint8, c.N, bytesPerRow), nil)
				if err != nil {
					t.Fatalf("Parameter wu: %+v", err)
				}
				qCfg := func(act compute.ActivationType) compute.FusedQuantizedDenseConfig {
					return compute.FusedQuantizedDenseConfig{
						WeightQuantization: &compute.Quantization{
							Scheme:   compute.QuantGGML,
							GGMLType: compute.GGMLQ8_0,
						},
						WeightLayout:    compute.DenseLayoutOutputsInput,
						QuantizedMatmul: true,
						Activation:      compute.ActivationConfig{Type: act},
					}
				}
				gate, err := fn.FusedQuantizedDense(xParam, wgParam, nil, qCfg(compute.ActivationSilu))
				if err != nil {
					t.Fatalf("gate: %+v", err)
				}
				up, err := fn.FusedQuantizedDense(xParam, wuParam, nil, qCfg(compute.ActivationNone))
				if err != nil {
					t.Fatalf("up: %+v", err)
				}
				var ret []compute.Value
				if fusedGated {
					prod, err := fn.Mul(gate, up)
					if err != nil {
						t.Fatalf("Mul: %+v", err)
					}
					ret = []compute.Value{prod}
				} else {
					ret = []compute.Value{gate, up}
				}
				if err := fn.Return(ret, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				xBuf, err := b.BufferFromFlatData(0, xIn, shapes.Make(dt, c.M, c.K))
				if err != nil {
					t.Fatalf("xBuf: %+v", err)
				}
				defer xBuf.Finalize()
				wgBuf, err := b.BufferFromFlatData(0, wGate, shapes.Make(dtypes.Uint8, c.N, bytesPerRow))
				if err != nil {
					t.Fatalf("wgBuf: %+v", err)
				}
				defer wgBuf.Finalize()
				wuBuf, err := b.BufferFromFlatData(0, wUp, shapes.Make(dtypes.Uint8, c.N, bytesPerRow))
				if err != nil {
					t.Fatalf("wuBuf: %+v", err)
				}
				defer wuBuf.Finalize()

				resBufs, err := exec.Execute([]compute.Buffer{xBuf, wgBuf, wuBuf}, []bool{false, false, false}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				toF32 := func(rb compute.Buffer) []float32 {
					defer rb.Finalize()
					switch dt {
					case dtypes.Float32:
						out := make([]float32, c.M*c.N)
						if err := rb.ToFlatData(out); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						return out
					case dtypes.Float16:
						raw := make([]float16.Float16, c.M*c.N)
						if err := rb.ToFlatData(raw); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						out := make([]float32, len(raw))
						for i, v := range raw {
							out[i] = v.Float32()
						}
						return out
					case dtypes.BFloat16:
						raw := make([]bfloat16.BFloat16, c.M*c.N)
						if err := rb.ToFlatData(raw); err != nil {
							t.Fatalf("ToFlatData: %+v", err)
						}
						out := make([]float32, len(raw))
						for i, v := range raw {
							out[i] = v.Float32()
						}
						return out
					default:
						t.Fatalf("unexpected dtype %s", dt)
						return nil
					}
				}
				if fusedGated {
					return toF32(resBufs[0])
				}
				g := toF32(resBufs[0])
				u := toF32(resBufs[1])
				prod := make([]float32, len(g))
				for i := range prod {
					prod[i] = g[i] * u[i]
				}
				return prod
			}

			want := run(dtypes.Float32, xF32, false)
			got := run(c.dt, xData, true)
			for i := range want {
				w := want[i]
				switch c.dt {
				case dtypes.Float16:
					w = float16.FromFloat32(w).Float32()
				case dtypes.BFloat16:
					w = bfloat16.FromFloat32(w).Float32()
				}
				if diff := math.Abs(float64(got[i] - w)); diff > 1e-6 {
					t.Fatalf("idx %d: got=%g want=%g diff=%g", i, got[i], w, diff)
				}
			}
		})
	}
}

func BenchmarkFusedQuantizedDenseHalfFused(b *testing.B) {
	be, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %+v", err)
	}
	defer be.Finalize()

	cases := []struct {
		name    string
		M, K, N int
	}{
		{"Prefill_F16_Q4K_M1024_K19968_N6656", 1024, 19968, 6656},
		{"Prefill_F16_Q4K_M1024_K6656_N4096", 1024, 6656, 4096},
		{"Decode_F16_Q4K_M5_K19968_N6656", 5, 19968, 6656},
		{"Decode_F16_Q4K_M5_K6656_N6656", 5, 6656, 6656},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			bytesPerRow := (tc.K / 256) * compute.GGMLQ4_K.BytesPerBlock()
			wBytes := buildQ4KWeightBytes(tc.N, tc.K)
			xF16 := make([]float16.Float16, tc.M*tc.K)
			for i := range xF16 {
				xF16[i] = float16.FromFloat32(float32(i%17-8) * 0.05)
			}

			builder := be.Builder(fmt.Sprintf("bench_%s", tc.name))
			fn := builder.Main()
			xParam, err := fn.Parameter("x", shapes.Make(dtypes.Float16, tc.M, tc.K), nil)
			if err != nil {
				b.Fatalf("Parameter: %+v", err)
			}
			wConst, err := fn.Constant(wBytes, tc.N, bytesPerRow)
			if err != nil {
				b.Fatalf("Constant: %+v", err)
			}
			y, err := fn.FusedQuantizedDense(xParam, wConst, nil, compute.FusedQuantizedDenseConfig{
				WeightQuantization: &compute.Quantization{
					Scheme:   compute.QuantGGML,
					GGMLType: compute.GGMLQ4_K,
				},
				WeightLayout:    compute.DenseLayoutOutputsInput,
				QuantizedMatmul: true,
			})
			if err != nil {
				b.Fatalf("FusedQuantizedDense: %+v", err)
			}
			if err := fn.Return([]compute.Value{y}, nil); err != nil {
				b.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			xBuf, err := be.BufferFromFlatData(0, xF16, shapes.Make(dtypes.Float16, tc.M, tc.K))
			if err != nil {
				b.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer xBuf.Finalize()

			// Warm up (prepacks Q4_K weights into ConstantData).
			for range 2 {
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("warmup Execute: %+v", err)
				}
				outs[0].Finalize()
			}

			b.ResetTimer()
			for b.Loop() {
				outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
			}
		})
	}
}
