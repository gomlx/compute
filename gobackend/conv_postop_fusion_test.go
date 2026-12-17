// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	internalgb "github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestConvPostOpFusion(t *testing.T) {
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	type testCase struct {
		name      string
		inDims    []int
		kerDims   []int
		strides   []int
		paddings  [][2]int
		inDils    []int
		groups    int
		withBias  bool
		withRes   bool
		actCfg    compute.ActivationConfig
		withClamp bool
		clampLo   float32
		clampHi   float32
	}

	cases := []testCase{
		{
			name:     "Pointwise1x1_Small_Bias_Relu",
			inDims:   []int{4, 16, 7, 7},
			kerDims:  []int{24, 16, 1, 1},
			strides:  []int{1, 1},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:     "Pointwise1x1_Large_Bias_Residual_Relu",
			inDims:   []int{4, 32, 28, 28},
			kerDims:  []int{32, 32, 1, 1},
			strides:  []int{1, 1},
			withBias: true,
			withRes:  true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:     "Pointwise1x1_Spatial1x1_Bias_HardSwish",
			inDims:   []int{8, 24, 1, 1},
			kerDims:  []int{16, 24, 1, 1},
			strides:  []int{1, 1},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationHardSwish},
		},
		{
			name:      "Winograd3x3_Bias_Residual_ClampReLU6",
			inDims:    []int{2, 16, 14, 14},
			kerDims:   []int{16, 16, 3, 3},
			strides:   []int{1, 1},
			paddings:  [][2]int{{1, 1}, {1, 1}},
			withBias:  true,
			withRes:   true,
			withClamp: true,
			clampLo:   0,
			clampHi:   6,
		},
		{
			name:     "Winograd3x3_Odd_Bias_Relu",
			inDims:   []int{2, 16, 13, 15},
			kerDims:  []int{20, 16, 3, 3},
			strides:  []int{1, 1},
			paddings: [][2]int{{1, 1}, {1, 1}},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:     "Im2col_Strided3x3_s2_Bias_Relu",
			inDims:   []int{4, 16, 28, 28},
			kerDims:  []int{24, 16, 3, 3},
			strides:  []int{2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:      "Depthwise2D_s1_Padded_Bias_ClampReLU6",
			inDims:    []int{4, 24, 14, 14},
			kerDims:   []int{24, 1, 5, 5},
			strides:   []int{1, 1},
			paddings:  [][2]int{{2, 2}, {2, 2}},
			groups:    24,
			withBias:  true,
			withClamp: true,
			clampLo:   0,
			clampHi:   6,
		},
		{
			name:     "Depthwise2D_s1_Wide_Bias_Residual_Silu",
			inDims:   []int{2, 16, 36, 36},
			kerDims:  []int{16, 1, 3, 3},
			strides:  []int{1, 1},
			paddings: [][2]int{{1, 1}, {1, 1}},
			groups:   16,
			withBias: true,
			withRes:  true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationSilu},
		},
		{
			name:     "Depthwise2D_s2_Bias_HardSwish",
			inDims:   []int{4, 16, 28, 28},
			kerDims:  []int{16, 1, 3, 3},
			strides:  []int{2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			groups:   16,
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationHardSwish},
		},
		{
			name:      "Depthwise2D_3x3_s1_Wide56_Bias_Residual_ClampReLU6",
			inDims:    []int{2, 16, 56, 56},
			kerDims:   []int{16, 1, 3, 3},
			strides:   []int{1, 1},
			paddings:  [][2]int{{1, 1}, {1, 1}},
			groups:    16,
			withBias:  true,
			withRes:   true,
			withClamp: true,
			clampLo:   0,
			clampHi:   6,
		},
		{
			name:     "Depthwise2D_3x3_s1_WideOdd37_LargePad_Bias_Relu",
			inDims:   []int{2, 16, 37, 37},
			kerDims:  []int{16, 1, 3, 3},
			strides:  []int{1, 1},
			paddings: [][2]int{{3, 3}, {2, 2}},
			groups:   16,
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:      "Depthwise2D_3x3_s2_Wide56_Bias_Residual_ClampReLU6",
			inDims:    []int{2, 16, 112, 112},
			kerDims:   []int{16, 1, 3, 3},
			strides:   []int{2, 2},
			paddings:  [][2]int{{1, 1}, {1, 1}},
			groups:    16,
			withBias:  true,
			withRes:   true,
			withClamp: true,
			clampLo:   0,
			clampHi:   6,
		},
		{
			name:     "Depthwise2D_3x3_s2_Wide28_Tail11_Bias_Relu",
			inDims:   []int{2, 16, 56, 56},
			kerDims:  []int{16, 1, 3, 3},
			strides:  []int{2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			groups:   16,
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:     "Winograd3x3_Wide72_Bias_Residual_Relu",
			inDims:   []int{2, 24, 72, 72},
			kerDims:  []int{24, 24, 3, 3},
			strides:  []int{1, 1},
			paddings: [][2]int{{1, 1}, {1, 1}},
			withBias: true,
			withRes:  true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:     "Winograd3x3_Alias64_Bias_Relu",
			inDims:   []int{4, 16, 64, 64},
			kerDims:  []int{16, 16, 3, 3},
			strides:  []int{1, 1},
			paddings: [][2]int{{1, 1}, {1, 1}},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:      "Im2col_Direct_Strided3x3_LargeK_Bias_Residual_Clamp",
			inDims:    []int{2, 32, 56, 56},
			kerDims:   []int{24, 32, 3, 3},
			strides:   []int{2, 2},
			paddings:  [][2]int{{1, 1}, {1, 1}},
			withBias:  true,
			withRes:   true,
			withClamp: true,
			clampLo:   -1,
			clampHi:   6,
		},
		{
			name:     "ConvTranspose_inDil2_Bias_Relu",
			inDims:   []int{2, 16, 14, 14},
			kerDims:  []int{16, 16, 2, 2},
			paddings: [][2]int{{1, 1}, {1, 1}},
			inDils:   []int{2, 2},
			withBias: true,
			actCfg:   compute.ActivationConfig{Type: compute.ActivationRelu},
		},
	}
	for _, actTC := range []struct {
		name string
		cfg  compute.ActivationConfig
	}{
		{"LeakyRelu", compute.ActivationConfig{Type: compute.ActivationLeakyRelu}},
		{"HardSigmoid", compute.ActivationConfig{Type: compute.ActivationHardSigmoid}},
		{"Sigmoid", compute.ActivationConfig{Type: compute.ActivationSigmoid}},
		{"Selu", compute.ActivationConfig{Type: compute.ActivationSelu}},
		{"Tanh", compute.ActivationConfig{Type: compute.ActivationTanh}},
		{"Gelu", compute.ActivationConfig{Type: compute.ActivationGelu}},
		{"GeluApprox", compute.ActivationConfig{Type: compute.ActivationGeluApproximate}},
		{"Softplus", compute.ActivationConfig{Type: compute.ActivationSoftplus}},
		{"SoftplusBeta2_5", compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: 2.5}},
	} {
		cases = append(cases, testCase{
			name:     "Pointwise1x1_Bias_Res_" + actTC.name,
			inDims:   []int{2, 16, 7, 11},
			kerDims:  []int{16, 16, 1, 1},
			strides:  []int{1, 1},
			withBias: true,
			withRes:  true,
			actCfg:   actTC.cfg,
		})
	}

	rng := rand.New(rand.NewPCG(2026, 1216))
	randSlice := func(n int, scale float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = (rng.Float32() - 0.5) * 2 * scale
		}
		return s
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(dtypes.Float32, tc.inDims...)
			kerShape := shapes.Make(dtypes.Float32, tc.kerDims...)
			inData := randSlice(inShape.Size(), 1.5)
			kerData := randSlice(kerShape.Size(), 0.4)

			// Build graph: Conv -> [Add(bias)] -> [Add(res)] -> [Act | Clamp]
			// Build two executables:
			// 1. Fused (normal compilation: only final output returned, so fuseConvPostOps absorbs intermediates).
			// 2. Reference (returns conv output too so fuseConvPostOps must NOT fuse it).
			buildGraph := func(alsoReturnConv bool) (compute.Executable, shapes.Shape) {
				b := backend.Builder(tc.name)
				f := b.Main()
				pIn, err := f.Parameter("in", inShape, nil)
				if err != nil {
					t.Fatalf("Parameter in: %+v", err)
				}
				pKer, err := f.Parameter("ker", kerShape, nil)
				if err != nil {
					t.Fatalf("Parameter ker: %+v", err)
				}
				groups := tc.groups
				if groups == 0 {
					groups = 1
				}
				convV, err := f.ConvGeneral(pIn, pKer, axesNCHW, tc.strides, tc.paddings, tc.inDils, nil, groups, 1)
				if err != nil {
					t.Fatalf("ConvGeneral: %+v", err)
				}
				outShape := convV.(*internalgb.Node).Shape
				cur := convV

				if tc.withBias {
					biasShape := shapes.Make(dtypes.Float32, 1, outShape.Dimensions[1], 1, 1)
					pBias, err := f.Parameter("bias", biasShape, nil)
					if err != nil {
						t.Fatalf("Parameter bias: %+v", err)
					}
					cur, err = f.Add(cur, pBias)
					if err != nil {
						t.Fatalf("Add bias: %+v", err)
					}
				}
				if tc.withRes {
					pRes, err := f.Parameter("res", outShape, nil)
					if err != nil {
						t.Fatalf("Parameter res: %+v", err)
					}
					cur, err = f.Add(cur, pRes)
					if err != nil {
						t.Fatalf("Add res: %+v", err)
					}
				}
				if tc.actCfg.Type != compute.ActivationNone {
					cur, err = f.FusedActivation(cur, tc.actCfg)
					if err != nil {
						t.Fatalf("FusedActivation: %+v", err)
					}
				} else if tc.withClamp {
					loV, err := f.Constant([]float32{tc.clampLo})
					if err != nil {
						t.Fatalf("Constant lo: %+v", err)
					}
					hiV, err := f.Constant([]float32{tc.clampHi})
					if err != nil {
						t.Fatalf("Constant hi: %+v", err)
					}
					cur, err = f.Clamp(loV, cur, hiV)
					if err != nil {
						t.Fatalf("Clamp: %+v", err)
					}
				}

				if alsoReturnConv {
					if err := f.Return([]compute.Value{cur, convV}, nil); err != nil {
						t.Fatalf("Return: %+v", err)
					}
				} else {
					if err := f.Return([]compute.Value{cur}, nil); err != nil {
						t.Fatalf("Return: %+v", err)
					}
				}
				exec, err := b.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				return exec, outShape
			}

			fusedExec, outShape := buildGraph(false)
			defer fusedExec.Finalize()
			refExec, _ := buildGraph(true)
			defer refExec.Finalize()

			// Verify fusion actually happened in fusedExec (no live Add/FusedActivation/Clamp nodes remain).
			gbExec := fusedExec.(*internalgb.Executable)
			fe := gbExec.MainFuncExec()
			for idx := range fe.NumNodesToProcess {
				if fe.NumUses[idx] == 0 {
					continue
				}
				op := fe.Function.Nodes[idx].OpType
				if op == compute.OpTypeAdd || op == compute.OpTypeFusedActivation || op == compute.OpTypeClamp {
					t.Fatalf("expected %s at node %d to be fused into ConvGeneral", op, idx)
				}
			}

			inBuf, err := backend.BufferFromFlatData(0, inData, inShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData in: %+v", err)
			}
			defer inBuf.Finalize()
			kerBuf, err := backend.BufferFromFlatData(0, kerData, kerShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData ker: %+v", err)
			}
			defer kerBuf.Finalize()

			inputs := []compute.Buffer{inBuf, kerBuf}
			if tc.withBias {
				biasShape := shapes.Make(dtypes.Float32, 1, outShape.Dimensions[1], 1, 1)
				biasData := randSlice(outShape.Dimensions[1], 0.5)
				biasBuf, err := backend.BufferFromFlatData(0, biasData, biasShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData bias: %+v", err)
				}
				defer biasBuf.Finalize()
				inputs = append(inputs, biasBuf)
			}
			if tc.withRes {
				resData := randSlice(outShape.Size(), 1.0)
				resBuf, err := backend.BufferFromFlatData(0, resData, outShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData res: %+v", err)
				}
				defer resBuf.Finalize()
				inputs = append(inputs, resBuf)
			}
			donate := make([]bool, len(inputs))

			gotOuts, err := fusedExec.Execute(inputs, donate, 0)
			if err != nil {
				t.Fatalf("fused Execute: %+v", err)
			}
			defer gotOuts[0].Finalize()

			refOuts, err := refExec.Execute(inputs, donate, 0)
			if err != nil {
				t.Fatalf("ref Execute: %+v", err)
			}
			defer refOuts[0].Finalize()
			defer refOuts[1].Finalize()

			got := make([]float32, outShape.Size())
			want := make([]float32, outShape.Size())
			if err := gotOuts[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData got: %+v", err)
			}
			if err := refOuts[0].ToFlatData(want); err != nil {
				t.Fatalf("ToFlatData want: %+v", err)
			}

			maxDiff := 0.0
			for i := range got {
				diff := math.Abs(float64(got[i] - want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				if diff > 1e-4 || math.IsNaN(float64(got[i])) {
					t.Fatalf("idx %d: got %v, want %v (diff=%v)", i, got[i], want[i], diff)
				}
			}
			t.Logf("%s: fused cleanly, maxDiff=%.2e", tc.name, maxDiff)
		})
	}
}
