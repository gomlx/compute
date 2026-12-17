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

func TestConvConcatInputFusion(t *testing.T) {
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}
	axesNCW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2},
	}

	type testCase struct {
		name        string
		batch       int
		branchCs    []int
		spatialDims []int // len 1 (NCW) or len 2 (NCHW)
		outC        int
		withBias    bool
		withRes     bool
		actCfg      compute.ActivationConfig
		withClamp   bool
		clampLo     float32
		clampHi     float32
		dupFirst    bool // pass branch 0 twice to Concatenate
	}

	cases := []testCase{
		{
			name:        "Spatial1x1_Bias_HardSwish",
			batch:       8,
			branchCs:    []int{12, 20, 16},
			spatialDims: []int{1, 1},
			outC:        24,
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationHardSwish},
		},
		{
			name:        "SingleTile_B1_Bias_Res_Gelu",
			batch:       1,
			branchCs:    []int{16, 24, 8},
			spatialDims: []int{7, 7},
			outC:        24,
			withBias:    true,
			withRes:     true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationGelu},
		},
		{
			name:        "SingleTile_B4_PlainNoPostOp",
			batch:       4,
			branchCs:    []int{16, 32},
			spatialDims: []int{7, 9},
			outC:        20,
		},
		{
			name:        "NCW1D_Bias_Relu",
			batch:       4,
			branchCs:    []int{12, 20, 16},
			spatialDims: []int{64},
			outC:        24,
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:        "L2Tiled_MultiTile_BalancedBatch_Bias_Relu",
			batch:       16,
			branchCs:    []int{64, 48, 80, 64},
			spatialDims: []int{36, 36},
			outC:        64,
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:        "L2Tiled_MultiTile_SmallBatch_Bias_Res_ClampReLU6",
			batch:       2,
			branchCs:    []int{64, 64, 64},
			spatialDims: []int{40, 40},
			outC:        48,
			withBias:    true,
			withRes:     true,
			withClamp:   true,
			clampLo:     0,
			clampHi:     6,
		},
		{
			name:        "L2Tiled_MultiTile_B1_Bias_Silu",
			batch:       1,
			branchCs:    []int{64, 48, 80},
			spatialDims: []int{40, 40},
			outC:        32,
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationSilu},
		},
		{
			name:        "PerImage_MediumWeight_Bias_Relu",
			batch:       4,
			branchCs:    []int{256, 192, 192},
			spatialDims: []int{8, 8},
			outC:        512, // 512*640 = 327680 > 262144 (1 MiB)
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:        "MultiRHS_LargeWeight_Bias_Relu",
			batch:       2,
			branchCs:    []int{1152, 1152},
			spatialDims: []int{3, 3},
			outC:        1024, // 1024*2304 = 2359296 > 2097152 (8 MiB)
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationRelu},
		},
		{
			name:        "DuplicateBranchInput_Bias_Relu",
			batch:       4,
			branchCs:    []int{16, 24},
			spatialDims: []int{12, 12},
			outC:        32,
			withBias:    true,
			actCfg:      compute.ActivationConfig{Type: compute.ActivationRelu},
			dupFirst:    true,
		},
	}

	rng := rand.New(rand.NewPCG(2026, 1217))
	randSlice := func(n int, scale float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = (rng.Float32() - 0.5) * 2 * scale
		}
		return s
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			is1D := len(tc.spatialDims) == 1
			axes := axesNCHW
			strides := []int{1, 1}
			if is1D {
				axes = axesNCW
				strides = []int{1}
			}

			inC := 0
			for _, c := range tc.branchCs {
				inC += c
			}
			if tc.dupFirst {
				inC += tc.branchCs[0]
			}
			kerDims := append([]int{tc.outC, inC}, make([]int, len(tc.spatialDims))...)
			for i := range tc.spatialDims {
				kerDims[2+i] = 1
			}
			kerShape := shapes.Make(dtypes.Float32, kerDims...)

			branchShapes := make([]shapes.Shape, len(tc.branchCs))
			for j, cj := range tc.branchCs {
				dims := append([]int{tc.batch, cj}, tc.spatialDims...)
				branchShapes[j] = shapes.Make(dtypes.Float32, dims...)
			}

			buildGraph := func(alsoReturnConcat bool) (compute.Executable, shapes.Shape) {
				b := backend.Builder(tc.name)
				f := b.Main()
				branchVals := make([]compute.Value, len(branchShapes))
				for j, s := range branchShapes {
					v, err := f.Parameter("x"+string(rune('0'+j)), s, nil)
					if err != nil {
						t.Fatalf("Parameter x%d: %+v", j, err)
					}
					branchVals[j] = v
				}
				concatOps := make([]compute.Value, 0, len(branchVals)+1)
				concatOps = append(concatOps, branchVals...)
				if tc.dupFirst {
					concatOps = append(concatOps, branchVals[0])
				}
				concatV, err := f.Concatenate(1, concatOps...)
				if err != nil {
					t.Fatalf("Concatenate: %+v", err)
				}
				pKer, err := f.Parameter("ker", kerShape, nil)
				if err != nil {
					t.Fatalf("Parameter ker: %+v", err)
				}
				convV, err := f.ConvGeneral(concatV, pKer, axes, strides, nil, nil, nil, 1, 1)
				if err != nil {
					t.Fatalf("ConvGeneral: %+v", err)
				}
				outShape := convV.(*internalgb.Node).Shape
				cur := convV

				if tc.withBias {
					biasDims := make([]int, len(tc.spatialDims)+2)
					biasDims[0] = 1
					biasDims[1] = tc.outC
					for i := range tc.spatialDims {
						biasDims[2+i] = 1
					}
					pBias, err := f.Parameter("bias", shapes.Make(dtypes.Float32, biasDims...), nil)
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

				if alsoReturnConcat {
					if err := f.Return([]compute.Value{cur, concatV}, nil); err != nil {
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

			// Verify Concatenate and post-ops were fused into ConvGeneral in fusedExec.
			gbFused := fusedExec.(*internalgb.Executable)
			fe := gbFused.MainFuncExec()
			for idx := range fe.NumNodesToProcess {
				if fe.NumUses[idx] == 0 {
					continue
				}
				op := fe.Function.Nodes[idx].OpType
				if op == compute.OpTypeConcatenate || op == compute.OpTypeAdd || op == compute.OpTypeFusedActivation || op == compute.OpTypeClamp {
					t.Fatalf("expected %s at node %d to be fused into ConvGeneral", op, idx)
				}
			}

			// Verify multi-consumer guard kept Concatenate alive in refExec.
			gbRef := refExec.(*internalgb.Executable)
			refFE := gbRef.MainFuncExec()
			foundConcat := false
			for idx := range refFE.NumNodesToProcess {
				if refFE.NumUses[idx] > 0 && refFE.Function.Nodes[idx].OpType == compute.OpTypeConcatenate {
					foundConcat = true
					break
				}
			}
			if !foundConcat {
				t.Fatalf("expected Concatenate to remain unfused when also returned as output")
			}

			var inputs []compute.Buffer
			for _, s := range branchShapes {
				buf, err := backend.BufferFromFlatData(0, randSlice(s.Size(), 1.5), s)
				if err != nil {
					t.Fatalf("BufferFromFlatData branch: %+v", err)
				}
				defer buf.Finalize()
				inputs = append(inputs, buf)
			}
			kerBuf, err := backend.BufferFromFlatData(0, randSlice(kerShape.Size(), 0.2), kerShape)
			if err != nil {
				t.Fatalf("BufferFromFlatData ker: %+v", err)
			}
			defer kerBuf.Finalize()
			inputs = append(inputs, kerBuf)

			if tc.withBias {
				biasDims := make([]int, len(tc.spatialDims)+2)
				biasDims[0] = 1
				biasDims[1] = tc.outC
				for i := range tc.spatialDims {
					biasDims[2+i] = 1
				}
				biasShape := shapes.Make(dtypes.Float32, biasDims...)
				biasBuf, err := backend.BufferFromFlatData(0, randSlice(tc.outC, 0.5), biasShape)
				if err != nil {
					t.Fatalf("BufferFromFlatData bias: %+v", err)
				}
				defer biasBuf.Finalize()
				inputs = append(inputs, biasBuf)
			}
			if tc.withRes {
				resBuf, err := backend.BufferFromFlatData(0, randSlice(outShape.Size(), 1.0), outShape)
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

			gotFlat := make([]float32, outShape.Size())
			refFlat := make([]float32, outShape.Size())
			if err := gotOuts[0].ToFlatData(gotFlat); err != nil {
				t.Fatalf("ToFlatData got: %+v", err)
			}
			if err := refOuts[0].ToFlatData(refFlat); err != nil {
				t.Fatalf("ToFlatData ref: %+v", err)
			}

			maxDiff := 0.0
			for i := range gotFlat {
				diff := math.Abs(float64(gotFlat[i] - refFlat[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
				tol := 2e-4 + 1e-4*math.Abs(float64(refFlat[i]))
				if diff > tol || math.IsNaN(float64(gotFlat[i])) {
					t.Fatalf("mismatch at idx %d: got=%v, want=%v (diff=%v, tol=%v)", i, gotFlat[i], refFlat[i], diff, tol)
				}
			}
			t.Logf("%s: maxDiff=%.3e (n=%d)", tc.name, maxDiff, len(gotFlat))
		})
	}
}

func TestConvConcatInputFusionDynamicBatch(t *testing.T) {
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	dynShape := func(c int) shapes.Shape {
		return shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, c, 14, 14}, []string{"batch", "", "", ""})
	}
	kerShape := shapes.Make(dtypes.Float32, 32, 48, 1, 1)
	biasShape := shapes.Make(dtypes.Float32, 1, 32, 1, 1)

	buildDynamic := func(alsoReturnConcat bool) compute.Executable {
		b := backend.Builder("dyn_concat_conv")
		f := b.Main()
		p0, err := f.Parameter("x0", dynShape(16), nil)
		if err != nil {
			t.Fatalf("Parameter x0: %+v", err)
		}
		p1, err := f.Parameter("x1", dynShape(32), nil)
		if err != nil {
			t.Fatalf("Parameter x1: %+v", err)
		}
		concatV, err := f.Concatenate(1, p0, p1)
		if err != nil {
			t.Fatalf("Concatenate: %+v", err)
		}
		pKer, err := f.Parameter("ker", kerShape, nil)
		if err != nil {
			t.Fatalf("Parameter ker: %+v", err)
		}
		convV, err := f.ConvGeneral(concatV, pKer, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral: %+v", err)
		}
		pBias, err := f.Parameter("bias", biasShape, nil)
		if err != nil {
			t.Fatalf("Parameter bias: %+v", err)
		}
		addV, err := f.Add(convV, pBias)
		if err != nil {
			t.Fatalf("Add: %+v", err)
		}
		outV, err := f.FusedActivation(addV, compute.ActivationConfig{Type: compute.ActivationRelu})
		if err != nil {
			t.Fatalf("FusedActivation: %+v", err)
		}
		if alsoReturnConcat {
			if err := f.Return([]compute.Value{outV, concatV}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
		} else {
			if err := f.Return([]compute.Value{outV}, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return exec
	}

	fusedExec := buildDynamic(false)
	defer fusedExec.Finalize()
	refExec := buildDynamic(true)
	defer refExec.Finalize()

	// Verify Concatenate was fused even with a dynamic batch axis.
	fe := fusedExec.(*internalgb.Executable).MainFuncExec()
	for idx := range fe.NumNodesToProcess {
		if fe.NumUses[idx] > 0 && fe.Function.Nodes[idx].OpType == compute.OpTypeConcatenate {
			t.Fatalf("expected Concatenate at node %d to be fused for dynamic batch shape", idx)
		}
	}

	rng := rand.New(rand.NewPCG(42, 99))
	randSlice := func(n int, scale float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = (rng.Float32() - 0.5) * 2 * scale
		}
		return s
	}

	kerBuf, err := backend.BufferFromFlatData(0, randSlice(kerShape.Size(), 0.3), kerShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData ker: %+v", err)
	}
	defer kerBuf.Finalize()
	biasBuf, err := backend.BufferFromFlatData(0, randSlice(biasShape.Size(), 0.5), biasShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData bias: %+v", err)
	}
	defer biasBuf.Finalize()

	for _, batch := range []int{0, 1, 4, 16} {
		s0 := shapes.Make(dtypes.Float32, batch, 16, 14, 14)
		s1 := shapes.Make(dtypes.Float32, batch, 32, 14, 14)
		b0, err := backend.BufferFromFlatData(0, randSlice(s0.Size(), 1.2), s0)
		if err != nil {
			t.Fatalf("BufferFromFlatData b0 (B=%d): %+v", batch, err)
		}
		b1, err := backend.BufferFromFlatData(0, randSlice(s1.Size(), 1.2), s1)
		if err != nil {
			b0.Finalize()
			t.Fatalf("BufferFromFlatData b1 (B=%d): %+v", batch, err)
		}

		inputs := []compute.Buffer{b0, b1, kerBuf, biasBuf}
		donate := make([]bool, len(inputs))
		gotOuts, err := fusedExec.Execute(inputs, donate, 0)
		if err != nil {
			b0.Finalize()
			b1.Finalize()
			t.Fatalf("fused Execute (B=%d): %+v", batch, err)
		}
		refOuts, err := refExec.Execute(inputs, donate, 0)
		if err != nil {
			gotOuts[0].Finalize()
			b0.Finalize()
			b1.Finalize()
			t.Fatalf("ref Execute (B=%d): %+v", batch, err)
		}

		outShape := shapes.Make(dtypes.Float32, batch, 32, 14, 14)
		gotFlat := make([]float32, outShape.Size())
		refFlat := make([]float32, outShape.Size())
		if outShape.Size() > 0 {
			if err := gotOuts[0].ToFlatData(gotFlat); err != nil {
				t.Fatalf("ToFlatData got (B=%d): %+v", batch, err)
			}
			if err := refOuts[0].ToFlatData(refFlat); err != nil {
				t.Fatalf("ToFlatData ref (B=%d): %+v", batch, err)
			}
			for i := range gotFlat {
				diff := math.Abs(float64(gotFlat[i] - refFlat[i]))
				tol := 2e-4 + 1e-4*math.Abs(float64(refFlat[i]))
				if diff > tol {
					t.Fatalf("B=%d mismatch at %d: got=%v, want=%v", batch, i, gotFlat[i], refFlat[i])
				}
			}
		}
		gotOuts[0].Finalize()
		refOuts[0].Finalize()
		refOuts[1].Finalize()
		b0.Finalize()
		b1.Finalize()
	}
}

func TestConvConcatInputFusionNon1x1NotFused(t *testing.T) {
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}
	b := backend.Builder("non1x1_not_fused")
	f := b.Main()
	p0, err := f.Parameter("x0", shapes.Make(dtypes.Float32, 2, 16, 14, 14), nil)
	if err != nil {
		t.Fatalf("Parameter x0: %+v", err)
	}
	p1, err := f.Parameter("x1", shapes.Make(dtypes.Float32, 2, 16, 14, 14), nil)
	if err != nil {
		t.Fatalf("Parameter x1: %+v", err)
	}
	concatV, err := f.Concatenate(1, p0, p1)
	if err != nil {
		t.Fatalf("Concatenate: %+v", err)
	}
	pKer, err := f.Parameter("ker", shapes.Make(dtypes.Float32, 32, 32, 3, 3), nil)
	if err != nil {
		t.Fatalf("Parameter ker: %+v", err)
	}
	convV, err := f.ConvGeneral(concatV, pKer, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
	if err != nil {
		t.Fatalf("ConvGeneral: %+v", err)
	}
	if err := f.Return([]compute.Value{convV}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := b.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	fe := exec.(*internalgb.Executable).MainFuncExec()
	foundConcat := false
	for idx := range fe.NumNodesToProcess {
		if fe.NumUses[idx] > 0 && fe.Function.Nodes[idx].OpType == compute.OpTypeConcatenate {
			foundConcat = true
			break
		}
	}
	if !foundConcat {
		t.Fatalf("expected Concatenate feeding 3x3 ConvGeneral to remain unfused")
	}
}
