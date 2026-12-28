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
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestQuantizedDenseLUT4SIMDCoverage(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	if err != nil {
		t.Fatalf("failed to create go backend: %+v", err)
	}
	defer backend.Finalize()

	type testCase struct {
		name      string
		scheme    compute.QuantizationScheme
		scaleDT   dtypes.DType
		actDT     dtypes.DType
		blkSize   int
		M, K, N   int
		withBias  bool
		actType   compute.ActivationType
	}

	cases := []testCase{
		// NVFP4 (blkSize=16, BF16 scales, BF16 activations) across all M=1..9 + prefill M=17
		{name: "FP4_BF16_M1_N1", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 1, K: 32, N: 1},
		{name: "FP4_BF16_M1_N5", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 1, K: 64, N: 5, withBias: true},
		{name: "FP4_BF16_M1_N67", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 1, K: 128, N: 67, actType: compute.ActivationRelu2},
		{name: "FP4_BF16_M2_N19", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 2, K: 64, N: 19, withBias: true},
		{name: "FP4_BF16_M3_N17", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 3, K: 48, N: 17},
		{name: "FP4_BF16_M4_N65", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 4, K: 128, N: 65, withBias: true, actType: compute.ActivationSilu},
		{name: "FP4_BF16_M5_N13", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 5, K: 64, N: 13},
		{name: "FP4_BF16_M6_N34", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 6, K: 96, N: 34, actType: compute.ActivationRelu},
		{name: "FP4_BF16_M7_N15", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 7, K: 64, N: 15},
		{name: "FP4_BF16_M8_N64", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 8, K: 128, N: 64, withBias: true},
		{name: "FP4_BF16_M17_N65_Prefill", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 17, K: 128, N: 65, withBias: true},
		// MXFP4 (blkSize=32, F32 & F16 scales)
		{name: "FP4_F32_B32_M1", scheme: compute.QuantFP4, scaleDT: dtypes.Float32, actDT: dtypes.Float32, blkSize: 32, M: 1, K: 128, N: 35, withBias: true},
		{name: "FP4_F32_B32_M4", scheme: compute.QuantFP4, scaleDT: dtypes.Float32, actDT: dtypes.Float32, blkSize: 32, M: 4, K: 128, N: 35},
		{name: "FP4_F16_B32_M6", scheme: compute.QuantFP4, scaleDT: dtypes.Float16, actDT: dtypes.Float32, blkSize: 32, M: 6, K: 128, N: 33},
		{name: "FP4_F16_B32_M12_Prefill", scheme: compute.QuantFP4, scaleDT: dtypes.Float16, actDT: dtypes.Float32, blkSize: 32, M: 12, K: 128, N: 33},
		// QLoRA NF4 (blkSize=64, F32 & BF16 & F16 scales)
		{name: "NF4_F32_B64_M1", scheme: compute.QuantNF4, scaleDT: dtypes.Float32, actDT: dtypes.Float32, blkSize: 64, M: 1, K: 192, N: 37, withBias: true},
		{name: "NF4_BF16_B64_M4", scheme: compute.QuantNF4, scaleDT: dtypes.BFloat16, actDT: dtypes.Float32, blkSize: 64, M: 4, K: 192, N: 37},
		{name: "NF4_F16_B64_M8", scheme: compute.QuantNF4, scaleDT: dtypes.Float16, actDT: dtypes.Float32, blkSize: 64, M: 8, K: 192, N: 33},
		{name: "NF4_F32_B64_M16_Prefill", scheme: compute.QuantNF4, scaleDT: dtypes.Float32, actDT: dtypes.Float32, blkSize: 64, M: 16, K: 192, N: 37},
		// Large N/K to exercise multi-worker parallel dispatch
		{name: "FP4_BF16_Large_M1", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 1, K: 512, N: 259, withBias: true},
		{name: "FP4_BF16_Large_M4", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 4, K: 512, N: 259, withBias: true},
		{name: "FP4_BF16_Large_M8", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 8, K: 512, N: 257},
		{name: "FP4_BF16_Large_M24_Prefill", scheme: compute.QuantFP4, scaleDT: dtypes.BFloat16, actDT: dtypes.BFloat16, blkSize: 16, M: 24, K: 512, N: 259},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			numBlks := tc.K / tc.blkSize
			bytesPerRow := tc.K / 2

			// Build deterministic inputs.
			xF32 := make([]float32, tc.M*tc.K)
			for i := range xF32 {
				v := float32(((i*17+3)%23)-11) * 0.07
				if tc.actDT == dtypes.BFloat16 {
					v = bfloat16.FromFloat32(v).Float32()
				}
				xF32[i] = v
			}

			wPacked := make([]uint8, tc.N*bytesPerRow)
			for i := range wPacked {
				lo := uint8((i*7 + 1) & 0x0F)
				hi := uint8((i*13 + 5) & 0x0F)
				wPacked[i] = lo | (hi << 4)
			}

			scaleF32 := make([]float32, tc.N*numBlks)
			for i := range scaleF32 {
				v := float32(((i*11+2)%19)-9) * 0.05
				switch tc.scaleDT {
				case dtypes.BFloat16:
					v = bfloat16.FromFloat32(v).Float32()
				case dtypes.Float16:
					v = float16.FromFloat32(v).Float32()
				}
				scaleF32[i] = v
			}

			var biasF32 []float32
			if tc.withBias {
				biasF32 = make([]float32, tc.N)
				for i := range biasF32 {
					v := float32(((i*5+1)%13)-6) * 0.1
					if tc.actDT == dtypes.BFloat16 {
						v = bfloat16.FromFloat32(v).Float32()
					}
					biasF32[i] = v
				}
			}

			// Exact reference calculation.
			var lut [16]float32
			if tc.scheme == compute.QuantNF4 {
				lut = compute.NF4LookupTable
			} else {
				lut = compute.FP4E2M1LookupTable
			}
			want := make([]float32, tc.M*tc.N)
			for m := range tc.M {
				for n := range tc.N {
					var sum float32
					for k := range tc.K {
						b := wPacked[n*bytesPerRow+(k>>1)]
						var nib uint8
						if k&1 == 0 {
							nib = b & 0x0F
						} else {
							nib = b >> 4
						}
						sc := scaleF32[n*numBlks+k/tc.blkSize]
						sum += xF32[m*tc.K+k] * lut[nib] * sc
					}
					if tc.withBias {
						sum += biasF32[n]
					}
					switch tc.actType {
					case compute.ActivationRelu:
						if sum < 0 {
							sum = 0
						}
					case compute.ActivationRelu2:
						if sum < 0 {
							sum = 0
						} else {
							sum = sum * sum
						}
					case compute.ActivationSilu:
						sum = sum / (1 + float32(math.Exp(float64(-sum))))
					}
					if tc.actDT == dtypes.BFloat16 {
						sum = bfloat16.FromFloat32(sum).Float32()
					}
					want[m*tc.N+n] = sum
				}
			}

			// Build and run FusedQuantizedDense graph.
			builder := backend.Builder(fmt.Sprintf("test_lut4_%s", tc.name))
			mainFn := builder.Main()

			xParam, err := mainFn.Parameter("x", shapes.Make(tc.actDT, tc.M, tc.K), nil)
			if err != nil {
				t.Fatalf("Parameter x: %+v", err)
			}
			wParam, err := mainFn.Parameter("w", shapes.Make(dtypes.Uint8, tc.N, bytesPerRow), nil)
			if err != nil {
				t.Fatalf("Parameter w: %+v", err)
			}
			sParam, err := mainFn.Parameter("s", shapes.Make(tc.scaleDT, tc.N, numBlks), nil)
			if err != nil {
				t.Fatalf("Parameter s: %+v", err)
			}
			var bParam compute.Value
			if tc.withBias {
				bParam, err = mainFn.Parameter("b", shapes.Make(tc.actDT, tc.N), nil)
				if err != nil {
					t.Fatalf("Parameter b: %+v", err)
				}
			}

			q := &compute.Quantization{
				Scheme:      tc.scheme,
				Scale:       sParam,
				BlockAxis:   1,
				BlockSize:   tc.blkSize,
				PackedDType: dtypes.Uint4,
			}
			cfg := compute.FusedQuantizedDenseConfig{
				WeightQuantization: q,
				WeightLayout:       compute.DenseLayoutOutputsInput,
				Activation:         compute.ActivationConfig{Type: tc.actType},
			}
			outVal, err := mainFn.FusedQuantizedDense(xParam, wParam, bParam, cfg)
			if err != nil {
				t.Fatalf("FusedQuantizedDense build: %+v", err)
			}
			if err := mainFn.Return([]compute.Value{outVal}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			var xBuf compute.Buffer
			if tc.actDT == dtypes.BFloat16 {
				xBF := make([]bfloat16.BFloat16, len(xF32))
				for i, v := range xF32 {
					xBF[i] = bfloat16.FromFloat32(v)
				}
				xBuf, err = backend.BufferFromFlatData(0, xBF, shapes.Make(dtypes.BFloat16, tc.M, tc.K))
			} else {
				xBuf, err = backend.BufferFromFlatData(0, xF32, shapes.Make(dtypes.Float32, tc.M, tc.K))
			}
			if err != nil {
				t.Fatalf("xBuf: %+v", err)
			}
			defer xBuf.Finalize()

			wBuf, err := backend.BufferFromFlatData(0, wPacked, shapes.Make(dtypes.Uint8, tc.N, bytesPerRow))
			if err != nil {
				t.Fatalf("wBuf: %+v", err)
			}
			defer wBuf.Finalize()

			var sBuf compute.Buffer
			switch tc.scaleDT {
			case dtypes.BFloat16:
				sBF := make([]bfloat16.BFloat16, len(scaleF32))
				for i, v := range scaleF32 {
					sBF[i] = bfloat16.FromFloat32(v)
				}
				sBuf, err = backend.BufferFromFlatData(0, sBF, shapes.Make(dtypes.BFloat16, tc.N, numBlks))
			case dtypes.Float16:
				sF16 := make([]float16.Float16, len(scaleF32))
				for i, v := range scaleF32 {
					sF16[i] = float16.FromFloat32(v)
				}
				sBuf, err = backend.BufferFromFlatData(0, sF16, shapes.Make(dtypes.Float16, tc.N, numBlks))
			default:
				sBuf, err = backend.BufferFromFlatData(0, scaleF32, shapes.Make(dtypes.Float32, tc.N, numBlks))
			}
			if err != nil {
				t.Fatalf("sBuf: %+v", err)
			}
			defer sBuf.Finalize()

			inputs := []compute.Buffer{xBuf, wBuf, sBuf}
			if tc.withBias {
				var bBuf compute.Buffer
				if tc.actDT == dtypes.BFloat16 {
					bBF := make([]bfloat16.BFloat16, len(biasF32))
					for i, v := range biasF32 {
						bBF[i] = bfloat16.FromFloat32(v)
					}
					bBuf, err = backend.BufferFromFlatData(0, bBF, shapes.Make(dtypes.BFloat16, tc.N))
				} else {
					bBuf, err = backend.BufferFromFlatData(0, biasF32, shapes.Make(dtypes.Float32, tc.N))
				}
				if err != nil {
					t.Fatalf("bBuf: %+v", err)
				}
				defer bBuf.Finalize()
				inputs = append(inputs, bBuf)
			}

			outs, err := exec.Execute(inputs, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer outs[0].Finalize()

			got := make([]float32, tc.M*tc.N)
			if tc.actDT == dtypes.BFloat16 {
				gotBF := make([]bfloat16.BFloat16, tc.M*tc.N)
				if err := outs[0].ToFlatData(gotBF); err != nil {
					t.Fatalf("ToFlatData: %+v", err)
				}
				for i, v := range gotBF {
					got[i] = v.Float32()
				}
			} else {
				if err := outs[0].ToFlatData(got); err != nil {
					t.Fatalf("ToFlatData: %+v", err)
				}
			}

			for i, wv := range want {
				diff := math.Abs(float64(got[i] - wv))
				tol := 1e-4 + 1e-4*math.Abs(float64(wv))
				if tc.actDT == dtypes.BFloat16 {
					tol = 2e-2 + 2e-2*math.Abs(float64(wv))
				}
				if diff > tol {
					t.Fatalf("mismatch at (%d, %d): want=%f got=%f (diff=%f, tol=%f)",
						i/tc.N, i%tc.N, wv, got[i], diff, tol)
				}
			}
		})
	}
}
