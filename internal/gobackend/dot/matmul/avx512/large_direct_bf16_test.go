// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"fmt"
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
)

func TestDirectLHSBF16Correctness(t *testing.T) {
	if !gobackend.IsAVX512Allowed || !AVX512UseBF16 {
		t.Skip("AVX512_BF16 is not supported or allowed on this host")
	}
	bInt, err := gobackend.New("")
	if err != nil {
		t.Fatal(err)
	}
	b := bInt.(*gobackend.Backend)
	defer b.Finalize()

	params := AVX512ParamsBFloat16
	cases := []struct {
		M, K, N int
	}{
		{1, 1, 32},
		{2, 256, 128},
		{3, 513, 192},
		{4, 512, 256},
		{5, 3, 64},
		{6, 17, 64},
		{7, 33, 96},
		{8, 515, 192},
		{9, 257, 128},
		{10, 512, 128},
		{11, 255, 65},
		{13, 256, 128},
		{19, 257, 160},
		{25, 513, 544}, // crosses Nc=512 panel boundary with odd trailing strip + odd K + M%6!=0
		{70, 1025, 1000},
		{130, 512, 1536},
	}

	for _, tc := range cases {
		t.Run(fmt.Sprintf("M%d_K%d_N%d", tc.M, tc.K, tc.N), func(t *testing.T) {
			lhs := make([]bfloat16.BFloat16, tc.M*tc.K)
			w0 := make([]bfloat16.BFloat16, tc.N*tc.K)
			w1 := make([]bfloat16.BFloat16, tc.N*tc.K)
			for i := range lhs {
				lhs[i] = bfloat16.FromFloat32(float32((i%19)-9) * 0.05)
			}
			for i := range w0 {
				w0[i] = bfloat16.FromFloat32(float32((i%23)-11) * 0.03)
				w1[i] = bfloat16.FromFloat32(float32((i%17)-8) * 0.04)
			}

			ref0, panels0 := avx512PrepackRHSBFloat16(b, dot.LayoutTransposed, w0, 1, tc.N, tc.K, params, nil)
			defer b.PutBuffer(ref0)
			ref1, panels1 := avx512PrepackRHSBFloat16(b, dot.LayoutTransposed, w1, 1, tc.N, tc.K, params, nil)
			defer b.PutBuffer(ref1)

			// Reference single-target FP32 matmul
			want0 := make([]float32, tc.M*tc.N)
			want1 := make([]float32, tc.M*tc.N)
			for m := range tc.M {
				for n := range tc.N {
					var s0, s1 float32
					for k := range tc.K {
						a := lhs[m*tc.K+k].Float32()
						s0 += a * w0[n*tc.K+k].Float32()
						s1 += a * w1[n*tc.K+k].Float32()
					}
					want0[m*tc.N+n] = s0
					want1[m*tc.N+n] = s1
				}
			}

			got0 := make([]float32, tc.M*tc.N)
			ok := avx512LargeNTiledCachedRHSBFloat16Direct(
				b, lhs, got0, tc.M, tc.N, tc.K, params, 16, panels0, matmul.Epilogue[float32]{},
			)
			if !ok {
				t.Fatalf("avx512LargeNTiledCachedRHSBFloat16Direct returned false")
			}
			for i := range want0 {
				diff := math.Abs(float64(got0[i] - want0[i]))
				tol := 1e-3 + 1e-3*math.Abs(float64(want0[i]))
				if diff > tol {
					t.Fatalf("single-target mismatch at %d: want=%f got=%f (diff=%f)", i, want0[i], got0[i], diff)
				}
			}

			gotGated := make([]float32, tc.M*tc.N)
			ok = avx512LargeGatedMultiBFloat16Direct(
				b, lhs, tc.M, tc.N, tc.K, params, 16, panels0, panels1,
				matmul.Epilogue[float32]{}, matmul.Epilogue[float32]{}, gotGated, nil,
			)
			if !ok {
				t.Fatalf("avx512LargeGatedMultiBFloat16Direct returned false")
			}
			for i := range want0 {
				want := want0[i] * want1[i]
				diff := math.Abs(float64(gotGated[i] - want))
				tol := 1e-3 + 2e-3*math.Abs(float64(want))
				if diff > tol {
					t.Fatalf("gated mismatch at %d: want=%f got=%f (diff=%f)", i, want, gotGated[i], diff)
				}
			}
		})
	}
}

func TestDirectLHSBF16MultiTargetCorrectness(t *testing.T) {
	if !gobackend.IsAVX512Allowed || !AVX512UseBF16 {
		t.Skip("AVX512_BF16 is not supported or allowed on this host")
	}
	bInt, err := gobackend.New("")
	if err != nil {
		t.Fatal(err)
	}
	b := bInt.(*gobackend.Backend)
	defer b.Finalize()

	params := AVX512ParamsBFloat16
	M, K := 37, 515 // M%6!=0, K > Kc and odd
	ns := []int{256, 96, 130}

	lhs := make([]bfloat16.BFloat16, M*K)
	for i := range lhs {
		lhs[i] = bfloat16.FromFloat32(float32((i%19)-9) * 0.05)
	}

	targets := make([]matmul.MultiRHSTarget[bfloat16.BFloat16, float32], len(ns))
	panelsList := make([][][]bfloat16.BFloat16, len(ns))
	wants := make([][]float32, len(ns))
	for tIdx, N := range ns {
		w := make([]bfloat16.BFloat16, N*K)
		for i := range w {
			w[i] = bfloat16.FromFloat32(float32(((i+tIdx*7)%23)-11) * 0.03)
		}
		ref, panels := avx512PrepackRHSBFloat16(b, dot.LayoutTransposed, w, 1, N, K, params, nil)
		defer b.PutBuffer(ref)
		panelsList[tIdx] = panels
		out := make([]float32, M*N)
		targets[tIdx] = matmul.MultiRHSTarget[bfloat16.BFloat16, float32]{
			RHS:          w,
			RHSCrossSize: N,
			Output:       out,
		}
		want := make([]float32, M*N)
		for m := range M {
			for n := range N {
				var sum float32
				for k := range K {
					sum += lhs[m*K+k].Float32() * w[n*K+k].Float32()
				}
				want[m*N+n] = sum
			}
		}
		wants[tIdx] = want
	}

	if !avx512LargeMultiBFloat16Direct(b, lhs, M, K, params, 16, targets, panelsList) {
		t.Fatalf("avx512LargeMultiBFloat16Direct returned false")
	}
	for tIdx, N := range ns {
		got := targets[tIdx].Output
		want := wants[tIdx]
		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			tol := 1e-3 + 1e-3*math.Abs(float64(want[i]))
			if diff > tol {
				t.Fatalf("target %d (N=%d) mismatch at %d: want=%f got=%f", tIdx, N, i, want[i], got[i])
			}
		}
	}
}

func TestDirectLHSBF16FusedStoreCorrectness(t *testing.T) {
	if !gobackend.IsAVX512Allowed || !AVX512UseBF16 {
		t.Skip("AVX512_BF16 is not supported or allowed on this host")
	}
	bInt, err := gobackend.New("")
	if err != nil {
		t.Fatal(err)
	}
	b := bInt.(*gobackend.Backend)
	defer b.Finalize()

	params := AVX512ParamsBFloat16
	cases := []struct {
		M, K, N int
	}{
		{1, 17, 64},   // single-subK (!accumulate), rem1 only
		{2, 513, 128}, // multi-K + odd K, rem2
		{3, 515, 128}, // multi-K + odd K, rem2 + rem1
		{4, 512, 256}, // single-K + exact rem4
		{4, 1025, 128}, // multi-K + odd K, exact rem4
		{5, 256, 128}, // single-subK (!accumulate), rem4 + rem1
		{6, 513, 128}, // exact 6x64
		{8, 515, 128}, // 6x64 + rem2
		{10, 513, 128}, // 6x64 + rem4
		{11, 257, 160},
		{25, 513, 576}, // multi-K + odd K + M%6!=0 + crosses Nc=512 + trailing 64-col block
		{18, 1024, 128},
	}

	makeFallbackStore := func(dst []bfloat16.BFloat16, stride int) func([]float32, int, int, int, int, int) {
		return func(tile []float32, tileStride, rowStart, rowEnd, colStart, colEnd int) {
			for r := rowStart; r < rowEnd; r++ {
				for c := colStart; c < colEnd; c++ {
					dst[r*stride+c] = bfloat16.FromFloat32(tile[(r-rowStart)*tileStride+(c-colStart)])
				}
			}
		}
	}

	for _, tc := range cases {
		t.Run(fmt.Sprintf("M%d_K%d_N%d", tc.M, tc.K, tc.N), func(t *testing.T) {
			lhs := make([]bfloat16.BFloat16, tc.M*tc.K)
			w0 := make([]bfloat16.BFloat16, tc.N*tc.K)
			w1 := make([]bfloat16.BFloat16, tc.N*tc.K)
			for i := range lhs {
				lhs[i] = bfloat16.FromFloat32(float32((i%19)-9) * 0.05)
			}
			for i := range w0 {
				w0[i] = bfloat16.FromFloat32(float32((i%23)-11) * 0.03)
				w1[i] = bfloat16.FromFloat32(float32((i%17)-8) * 0.04)
			}

			ref0, panels0 := avx512PrepackRHSBFloat16(b, dot.LayoutTransposed, w0, 1, tc.N, tc.K, params, nil)
			defer b.PutBuffer(ref0)
			ref1, panels1 := avx512PrepackRHSBFloat16(b, dot.LayoutTransposed, w1, 1, tc.N, tc.K, params, nil)
			defer b.PutBuffer(ref1)

			// Reference FP32 results
			want0 := make([]float32, tc.M*tc.N)
			want1 := make([]float32, tc.M*tc.N)
			for m := range tc.M {
				for n := range tc.N {
					var s0, s1 float32
					for k := range tc.K {
						a := lhs[m*tc.K+k].Float32()
						s0 += a * w0[n*tc.K+k].Float32()
						s1 += a * w1[n*tc.K+k].Float32()
					}
					want0[m*tc.N+n] = s0
					want1[m*tc.N+n] = s1
				}
			}

			// 1. Single-target fused DirectOut BF16 store
			gotBF16 := make([]bfloat16.BFloat16, tc.M*tc.N)
			ep := matmul.Epilogue[float32]{
				DirectTileStore: makeFallbackStore(gotBF16, tc.N),
				DirectOut:       gotBF16,
			}
			if !avx512LargeNTiledCachedRHSBFloat16Direct(b, lhs, nil, tc.M, tc.N, tc.K, params, 16, panels0, ep) {
				t.Fatalf("NTiled DirectOut returned false")
			}
			for i, wv := range want0 {
				got := gotBF16[i].Float32()
				want := bfloat16.FromFloat32(wv).Float32()
				tol := 2e-2 + 2e-2*math.Abs(float64(want))
				if math.Abs(float64(got-want)) > tol {
					t.Fatalf("single fused BF16 mismatch at %d: want=%f got=%f", i, want, got)
				}
			}

			// 1b. Single-target fused Relu & Relu2 DirectOut BF16 store.
			for _, actTC := range []struct {
				name string
				typ  compute.ActivationType
				fn   func([]float32)
				ref  func(float32) float32
			}{
				{
					name: "Relu",
					typ:  compute.ActivationRelu,
					fn: func(xs []float32) {
						for i, v := range xs {
							if v < 0 {
								xs[i] = 0
							}
						}
					},
					ref: func(v float32) float32 { return max(v, 0) },
				},
				{
					name: "Relu2",
					typ:  compute.ActivationRelu2,
					fn: func(xs []float32) {
						for i, v := range xs {
							if v <= 0 {
								xs[i] = 0
							} else {
								xs[i] = v * v
							}
						}
					},
					ref: func(v float32) float32 {
						r := max(v, 0)
						return r * r
					},
				},
			} {
				gotActBF16 := make([]bfloat16.BFloat16, tc.M*tc.N)
				epAct := matmul.Epilogue[float32]{
					Activation:      actTC.fn,
					ActivationType:  actTC.typ,
					DirectTileStore: makeFallbackStore(gotActBF16, tc.N),
					DirectOut:       gotActBF16,
				}
				if !avx512LargeNTiledCachedRHSBFloat16Direct(b, lhs, nil, tc.M, tc.N, tc.K, params, 16, panels0, epAct) {
					t.Fatalf("NTiled DirectOut (%s) returned false", actTC.name)
				}
				for i, wv := range want0 {
					got := gotActBF16[i].Float32()
					want := bfloat16.FromFloat32(actTC.ref(wv)).Float32()
					tol := 2e-2 + 3e-2*math.Abs(float64(want))
					if math.Abs(float64(got-want)) > tol {
						t.Fatalf("single fused BF16 %s mismatch at %d: want=%f got=%f (raw=%f)", actTC.name, i, want, got, wv)
					}
				}
			}

			// 2. Gated-MLP fused Mul + DirectOut BF16 store (with in-place activation on gate)
			actFn := func(xs []float32) {
				for i, v := range xs {
					if v < 0 {
						xs[i] = 0.25 * v // leaky relu
					}
				}
			}
			gotGatedBF16 := make([]bfloat16.BFloat16, tc.M*tc.N)
			ep0 := matmul.Epilogue[float32]{
				Activation: actFn,
				DirectOut:  gotGatedBF16,
			}
			if !avx512LargeGatedMultiBFloat16Direct(
				b, lhs, tc.M, tc.N, tc.K, params, 16, panels0, panels1,
				ep0, matmul.Epilogue[float32]{}, nil, makeFallbackStore(gotGatedBF16, tc.N),
			) {
				t.Fatalf("Gated DirectOut returned false")
			}
			for i := range want0 {
				g := want0[i]
				if g < 0 {
					g *= 0.25
				}
				want := bfloat16.FromFloat32(g * want1[i]).Float32()
				got := gotGatedBF16[i].Float32()
				tol := 2e-2 + 2e-2*math.Abs(float64(want))
				if math.Abs(float64(got-want)) > tol {
					t.Fatalf("gated fused BF16 mismatch at %d: want=%f got=%f", i, want, got)
				}
			}

			// 3. Multi-target fused DirectOut BF16 store (requires M >= 2)
			if tc.M < 2 {
				return
			}
			gotM0 := make([]bfloat16.BFloat16, tc.M*tc.N)
			gotM1 := make([]bfloat16.BFloat16, tc.M*tc.N)
			targets := []matmul.MultiRHSTarget[bfloat16.BFloat16, float32]{
				{
					RHSCrossSize: tc.N,
					Epilogue: matmul.Epilogue[float32]{
						DirectTileStore: makeFallbackStore(gotM0, tc.N),
						DirectOut:       gotM0,
					},
				},
				{
					RHSCrossSize: tc.N,
					Epilogue: matmul.Epilogue[float32]{
						DirectTileStore: makeFallbackStore(gotM1, tc.N),
						DirectOut:       gotM1,
					},
				},
			}
			if !avx512LargeMultiBFloat16Direct(b, lhs, tc.M, tc.K, params, 16, targets, [][][]bfloat16.BFloat16{panels0, panels1}) {
				t.Fatalf("Multi DirectOut returned false")
			}
			for i := range want0 {
				w0v := bfloat16.FromFloat32(want0[i]).Float32()
				w1v := bfloat16.FromFloat32(want1[i]).Float32()
				if math.Abs(float64(gotM0[i].Float32()-w0v)) > 2e-2+2e-2*math.Abs(float64(w0v)) {
					t.Fatalf("multi[0] fused BF16 mismatch at %d: want=%f got=%f", i, w0v, gotM0[i].Float32())
				}
				if math.Abs(float64(gotM1[i].Float32()-w1v)) > 2e-2+2e-2*math.Abs(float64(w1v)) {
					t.Fatalf("multi[1] fused BF16 mismatch at %d: want=%f got=%f", i, w1v, gotM1[i].Float32())
				}
			}
		})
	}
}
