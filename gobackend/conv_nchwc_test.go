// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend/conv"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestConvNCHWcParity(t *testing.T) {
	blk := conv.ActiveNCHWcBlockSize()
	t.Logf("Active NCHWc block size: %d", blk)

	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	makeRand := func(seed uint64, n int, scale float32) []float32 {
		rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}

	compileAndRun := func(t *testing.T, enableNCHWc bool, buildFn func(fn compute.Function) ([]compute.Value, error), inputs [][]float32, inputShapes []shapes.Shape) [][]float32 {
		t.Helper()
		restore := conv.SetNCHWcEnabledForTest(enableNCHWc)
		defer restore()

		b, err := New("")
		if err != nil {
			t.Fatalf("New backend failed: %+v", err)
		}
		defer b.Finalize()

		builder := b.Builder("nchwc_parity")
		fn := builder.Main()
		outs, err := buildFn(fn)
		if err != nil {
			t.Fatalf("buildFn failed: %+v", err)
		}
		if err := fn.Return(outs, nil); err != nil {
			t.Fatalf("Return failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		bufs := make([]compute.Buffer, len(inputs))
		for i, data := range inputs {
			buf, err := b.BufferFromFlatData(0, data, inputShapes[i])
			if err != nil {
				t.Fatalf("BufferFromFlatData[%d]: %+v", i, err)
			}
			defer buf.Finalize()
			bufs[i] = buf
		}

		outBufs, err := exec.Execute(bufs, nil, 0)
		if err != nil {
			t.Fatalf("Execute failed: %+v", err)
		}
		res := make([][]float32, len(outBufs))
		for i, ob := range outBufs {
			defer ob.Finalize()
			sh, err := ob.Shape()
			if err != nil {
				t.Fatalf("Shape[%d]: %+v", i, err)
			}
			flat := make([]float32, sh.Size())
			if err := ob.ToFlatData(flat); err != nil {
				t.Fatalf("ToFlatData[%d]: %+v", i, err)
			}
			res[i] = flat
		}
		return res
	}

	assertParity := func(t *testing.T, got, want [][]float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("output count mismatch: got %d, want %d", len(got), len(want))
		}
		for o := range got {
			if len(got[o]) != len(want[o]) {
				t.Fatalf("out[%d] len mismatch: got %d, want %d", o, len(got[o]), len(want[o]))
			}
			var maxDiff float64
			maxIdx := -1
			for i := range got[o] {
				g, w := float64(got[o][i]), float64(want[o][i])
				if math.IsNaN(g) != math.IsNaN(w) {
					t.Fatalf("out[%d][%d] NaN mismatch: got %v, want %v", o, i, g, w)
				}
				d := math.Abs(g - w)
				if d > maxDiff {
					maxDiff = d
					maxIdx = i
				}
			}
			if maxDiff > tol {
				t.Fatalf("out[%d] maxDiff=%g > tol=%g at idx %d (got=%v, want=%v)",
					o, maxDiff, tol, maxIdx, got[o][maxIdx], want[o][maxIdx])
			}
		}
	}

	// Subtest 1: Stem + 3x3 s1/s2 + 1x1 + Depthwise 3x3/5x5 + Residual + ReLU/Clamp +
	// Concat->1x1 + MaxPool + AvgPool + Batched SE [B,C,1,1] Mul + Sigmoid + ReduceSum(2,3).
	// Tests both non-aligned channels (C=17, 24, 35) and aligned channels, with both Const and Param weights.
	for _, constWeights := range []bool{true, false} {
		modeName := "ParamWeights"
		if constWeights {
			modeName = "ConstWeights"
		}
		t.Run("FullVisionGraph_"+modeName, func(t *testing.T) {
			const B, H, W = 2, 29, 31
			const inC = 3
			const c1 = 24 // multiple of 8 (AVX2), non-multiple of 16 (AVX-512)
			const c2 = 35 // non-multiple of both 8 and 16
			const c3 = 17 // non-multiple of both 8 and 16
			const c4 = 48 // multiple of both 8 and 16

			xData := makeRand(1, B*inC*H*W, 1.0)
			wStem := makeRand(2, c1*inC*3*3, 0.2)
			bStem := makeRand(3, c1, 0.1)
			w3x3 := makeRand(4, c2*c1*3*3, 0.1)
			b3x3 := makeRand(5, c2, 0.1)
			wDW3 := makeRand(6, c2*1*3*3, 0.2)
			bDW3 := makeRand(7, c2, 0.1)
			w1x1 := makeRand(8, c3*c2*1*1, 0.15)
			b1x1 := makeRand(9, c3, 0.1)
			wDW5 := makeRand(10, c3*1*5*5, 0.15)
			bDW5 := makeRand(11, c3, 0.1)
			wSkip := makeRand(12, c3*c2*1*1, 0.15)
			wCat := makeRand(13, c4*(c3+c3)*1*1, 0.1)
			bCat := makeRand(14, c4, 0.1)
			wSE1 := makeRand(15, 16*c4*1*1, 0.2)
			bSE1 := makeRand(16, 16, 0.1)
			wSE2 := makeRand(17, c4*16*1*1, 0.2)
			bSE2 := makeRand(18, c4, 0.1)
			wStr2 := makeRand(19, c4*c4*3*3, 0.08)
			bStr2 := makeRand(20, c4, 0.1)

			xShape := shapes.Make(dtypes.Float32, B, inC, H, W)
			wSpecs := []struct {
				data []float32
				sh   shapes.Shape
			}{
				{wStem, shapes.Make(dtypes.Float32, c1, inC, 3, 3)},
				{bStem, shapes.Make(dtypes.Float32, 1, c1, 1, 1)},
				{w3x3, shapes.Make(dtypes.Float32, c2, c1, 3, 3)},
				{b3x3, shapes.Make(dtypes.Float32, 1, c2, 1, 1)},
				{wDW3, shapes.Make(dtypes.Float32, c2, 1, 3, 3)},
				{bDW3, shapes.Make(dtypes.Float32, 1, c2, 1, 1)},
				{w1x1, shapes.Make(dtypes.Float32, c3, c2, 1, 1)},
				{b1x1, shapes.Make(dtypes.Float32, 1, c3, 1, 1)},
				{wDW5, shapes.Make(dtypes.Float32, c3, 1, 5, 5)},
				{bDW5, shapes.Make(dtypes.Float32, 1, c3, 1, 1)},
				{wSkip, shapes.Make(dtypes.Float32, c3, c2, 1, 1)},
				{wCat, shapes.Make(dtypes.Float32, c4, c3+c3, 1, 1)},
				{bCat, shapes.Make(dtypes.Float32, 1, c4, 1, 1)},
				{wSE1, shapes.Make(dtypes.Float32, 16, c4, 1, 1)},
				{bSE1, shapes.Make(dtypes.Float32, 1, 16, 1, 1)},
				{wSE2, shapes.Make(dtypes.Float32, c4, 16, 1, 1)},
				{bSE2, shapes.Make(dtypes.Float32, 1, c4, 1, 1)},
				{wStr2, shapes.Make(dtypes.Float32, c4, c4, 3, 3)},
				{bStr2, shapes.Make(dtypes.Float32, 1, c4, 1, 1)},
			}

			inputs := [][]float32{xData}
			inShapes := []shapes.Shape{xShape}
			if !constWeights {
				for _, ws := range wSpecs {
					inputs = append(inputs, ws.data)
					inShapes = append(inShapes, ws.sh)
				}
			}

			build := func(fn compute.Function) ([]compute.Value, error) {
				x, err := fn.Parameter("x", xShape, nil)
				if err != nil {
					return nil, err
				}
				ws := make([]compute.Value, len(wSpecs))
				for i, sp := range wSpecs {
					if constWeights {
						ws[i], err = fn.Constant(sp.data, sp.sh.Dimensions...)
					} else {
						ws[i], err = fn.Parameter("w", sp.sh, nil)
					}
					if err != nil {
						return nil, err
					}
				}
				// Stem 3x3 s=2 + Bias + ReLU
				y, err := fn.ConvGeneral(x, ws[0], axesNCHW, []int{2, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				y, err = fn.Add(y, ws[1])
				if err != nil {
					return nil, err
				}
				y, err = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
				if err != nil {
					return nil, err
				}
				// 3x3 s=1 + Bias + Clamp(0.5, 3.0)
				y, err = fn.ConvGeneral(y, ws[2], axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				y, err = fn.Add(y, ws[3])
				if err != nil {
					return nil, err
				}
				lo, _ := fn.Constant([]float32{0.5})
				hi, _ := fn.Constant([]float32{3.0})
				y, err = fn.Clamp(lo, y, hi)
				if err != nil {
					return nil, err
				}
				// DW 3x3 s=1 + Bias + ReLU
				dw, err := fn.ConvGeneral(y, ws[4], axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, c2, 1)
				if err != nil {
					return nil, err
				}
				dw, err = fn.Add(dw, ws[5])
				if err != nil {
					return nil, err
				}
				dw, err = fn.FusedActivation(dw, compute.ActivationConfig{Type: compute.ActivationRelu})
				if err != nil {
					return nil, err
				}
				// 1x1 + Bias + Residual from skip 1x1 + ReLU6
				skip, err := fn.ConvGeneral(y, ws[10], axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				p1, err := fn.ConvGeneral(dw, ws[6], axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				p1, err = fn.Add(p1, ws[7])
				if err != nil {
					return nil, err
				}
				p1, err = fn.Add(p1, skip)
				if err != nil {
					return nil, err
				}
				c0, _ := fn.Constant([]float32{0})
				c6, _ := fn.Constant([]float32{6})
				p1, err = fn.Clamp(c0, p1, c6)
				if err != nil {
					return nil, err
				}
				// DW 5x5 s=1 + Bias
				p2, err := fn.ConvGeneral(p1, ws[8], axesNCHW, []int{1, 1}, [][2]int{{2, 2}, {2, 2}}, nil, nil, c3, 1)
				if err != nil {
					return nil, err
				}
				p2, err = fn.Add(p2, ws[9])
				if err != nil {
					return nil, err
				}
				// Concat(p1, p2) -> 1x1 + Bias + ReLU
				cat, err := fn.Concatenate(1, p1, p2)
				if err != nil {
					return nil, err
				}
				z, err := fn.ConvGeneral(cat, ws[11], axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				z, err = fn.Add(z, ws[12])
				if err != nil {
					return nil, err
				}
				z, err = fn.FusedActivation(z, compute.ActivationConfig{Type: compute.ActivationRelu})
				if err != nil {
					return nil, err
				}
				// MaxPool 3x3 s=1 p=1
				zPool, err := fn.ReduceWindow(z, compute.ReduceOpMax, []int{1, 1, 3, 3}, []int{1, 1, 1, 1}, nil, nil, [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}})
				if err != nil {
					return nil, err
				}
				// SE block: ReduceSum(2,3) -> Reshape [B,C,1,1] -> 1x1 -> ReLU -> 1x1 -> Logistic -> Mul with zPool
				se, err := fn.ReduceSum(zPool, 2, 3)
				if err != nil {
					return nil, err
				}
				se, err = fn.Reshape(se, B, c4, 1, 1)
				if err != nil {
					return nil, err
				}
				se, err = fn.ConvGeneral(se, ws[13], axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				se, err = fn.Add(se, ws[14])
				if err != nil {
					return nil, err
				}
				se, err = fn.FusedActivation(se, compute.ActivationConfig{Type: compute.ActivationRelu})
				if err != nil {
					return nil, err
				}
				se, err = fn.ConvGeneral(se, ws[15], axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				se, err = fn.Add(se, ws[16])
				if err != nil {
					return nil, err
				}
				// Before Logistic both inputs are blocked. Sub checks operand order
				// when the [B,C,1,1] tensor on the left is broadcast over zPool.
				seMinusPool, err := fn.Sub(se, zPool)
				if err != nil {
					return nil, err
				}
				se, err = fn.Logistic(se)
				if err != nil {
					return nil, err
				}
				zSE, err := fn.Mul(zPool, se)
				if err != nil {
					return nil, err
				}
				// 3x3 s=2 + Bias + ReLU -> ReduceSum(2,3)
				out4D, err := fn.ConvGeneral(zSE, ws[17], axesNCHW, []int{2, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
				if err != nil {
					return nil, err
				}
				out4D, err = fn.Add(out4D, ws[18])
				if err != nil {
					return nil, err
				}
				out4D, err = fn.FusedActivation(out4D, compute.ActivationConfig{Type: compute.ActivationRelu})
				if err != nil {
					return nil, err
				}
				pooled, err := fn.ReduceSum(out4D, 2, 3)
				if err != nil {
					return nil, err
				}
				return []compute.Value{out4D, pooled, seMinusPool}, nil
			}

			want := compileAndRun(t, false, build, inputs, inShapes)
			got := compileAndRun(t, true, build, inputs, inShapes)
			assertParity(t, got, want, 1e-4)
		})
	}

	// A blocked scalar has one physical block. Test channel counts below and above its width.
	for _, channels := range []int{4, 32} {
		t.Run(fmt.Sprintf("BlockedScalarBroadcast/C%d", channels), func(t *testing.T) {
			shape := shapes.Make(dtypes.Float32, 1, 2, 1, 1)
			build := func(fn compute.Function) ([]compute.Value, error) {
				x := testutil.Must1(fn.Parameter("x", shape, nil))
				conv1x1 := func(outC int) compute.Value {
					w := testutil.Must1(fn.Constant(makeRand(41, 2*outC, 1), outC, 2, 1, 1))
					return testutil.Must1(fn.ConvGeneral(x, w, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1))
				}
				scalar, vector := conv1x1(1), conv1x1(channels)
				return []compute.Value{
					testutil.Must1(fn.Sub(scalar, vector)),
					testutil.Must1(fn.Sub(vector, scalar)),
				}, nil
			}
			inputs, inShapes := [][]float32{{1, 2}}, []shapes.Shape{shape}
			want := compileAndRun(t, false, build, inputs, inShapes)
			got := compileAndRun(t, true, build, inputs, inShapes)
			assertParity(t, got, want, 1e-4)
		})
	}

	// Subtest 2: Dynamic batch dimension B (verifies specialization preserves CustomExecutor
	// and executes accurately across multiple concrete batch sizes B=1, B=4).
	t.Run("DynamicBatch", func(t *testing.T) {
		const inC, H, W = 3, 18, 22
		const c1, c2 = 24, 32
		wStem := makeRand(101, c1*inC*3*3, 0.2)
		bStem := makeRand(102, c1, 0.1)
		wDW := makeRand(103, c1*1*3*3, 0.2)
		bDW := makeRand(104, c1, 0.1)
		wPW := makeRand(105, c2*c1*1*1, 0.15)
		bPW := makeRand(106, c2, 0.1)

		dynShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, inC, H, W}, []string{"batch", "", "", ""})
		buildDyn := func(fn compute.Function) ([]compute.Value, error) {
			x, err := fn.Parameter("x", dynShape, nil)
			if err != nil {
				return nil, err
			}
			cWStem, _ := fn.Constant(wStem, c1, inC, 3, 3)
			cBStem, _ := fn.Constant(bStem, 1, c1, 1, 1)
			cWDW, _ := fn.Constant(wDW, c1, 1, 3, 3)
			cBDW, _ := fn.Constant(bDW, 1, c1, 1, 1)
			cWPW, _ := fn.Constant(wPW, c2, c1, 1, 1)
			cBPW, _ := fn.Constant(bPW, 1, c2, 1, 1)

			y, err := fn.ConvGeneral(x, cWStem, axesNCHW, []int{2, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			y, _ = fn.Add(y, cBStem)
			y, _ = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})

			y, err = fn.ConvGeneral(y, cWDW, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, c1, 1)
			if err != nil {
				return nil, err
			}
			y, _ = fn.Add(y, cBDW)
			y, _ = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})

			y, err = fn.ConvGeneral(y, cWPW, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			y, _ = fn.Add(y, cBPW)
			y, _ = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})

			pooled, err := fn.ReduceSum(y, 2, 3)
			if err != nil {
				return nil, err
			}
			return []compute.Value{y, pooled}, nil
		}

		compileExec := func(enableNCHWc bool) (compute.Backend, compute.Executable) {
			restore := conv.SetNCHWcEnabledForTest(enableNCHWc)
			defer restore()
			b, err := New("")
			if err != nil {
				t.Fatalf("New: %+v", err)
			}
			builder := b.Builder("nchwc_dyn")
			fn := builder.Main()
			outs, err := buildDyn(fn)
			if err != nil {
				t.Fatalf("buildDyn: %+v", err)
			}
			if err := fn.Return(outs, nil); err != nil {
				t.Fatalf("Return: %+v", err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatalf("Compile: %+v", err)
			}
			return b, exec
		}

		bRef, execRef := compileExec(false)
		defer bRef.Finalize()
		defer execRef.Finalize()
		bOpt, execOpt := compileExec(true)
		defer bOpt.Finalize()
		defer execOpt.Finalize()

		runOne := func(b compute.Backend, exec compute.Executable, data []float32, sh shapes.Shape) [][]float32 {
			buf, err := b.BufferFromFlatData(0, data, sh)
			if err != nil {
				t.Fatalf("BufferFromFlatData: %+v", err)
			}
			defer buf.Finalize()
			outs, err := exec.Execute([]compute.Buffer{buf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			res := make([][]float32, len(outs))
			for i, ob := range outs {
				defer ob.Finalize()
				osh, err := ob.Shape()
				if err != nil {
					t.Fatalf("Shape: %+v", err)
				}
				flat := make([]float32, osh.Size())
				if err := ob.ToFlatData(flat); err != nil {
					t.Fatalf("ToFlatData: %+v", err)
				}
				res[i] = flat
			}
			return res
		}

		for _, B := range []int{1, 4, 3} {
			sh := shapes.Make(dtypes.Float32, B, inC, H, W)
			x := makeRand(uint64(200+B), B*inC*H*W, 1.0)
			want := runOne(bRef, execRef, x, sh)
			got := runOne(bOpt, execOpt, x, sh)
			assertParity(t, got, want, 1e-4)
		}
	})

	// Subtest 3: Aligned-channel Concat->1x1 (e.g. HGNetV2 style 3 branches of 24ch -> 1x1)
	// and DW 3x3 s=2 (stride-2 depthwise interior + border paths).
	t.Run("AlignedConcat1x1_And_DW3x3_S2", func(t *testing.T) {
		const B, H, W = 2, 23, 25
		const cBr = 24
		const cOut = 48
		x0 := makeRand(301, B*cBr*H*W, 1.0)
		x1 := makeRand(302, B*cBr*H*W, 1.0)
		x2 := makeRand(303, B*cBr*H*W, 1.0)
		wCat := makeRand(304, cOut*(3*cBr)*1*1, 0.1)
		bCat := makeRand(305, cOut, 0.1)
		wDW := makeRand(306, cOut*1*3*3, 0.2)
		bDW := makeRand(307, cOut, 0.1)

		shBr := shapes.Make(dtypes.Float32, B, cBr, H, W)
		build := func(fn compute.Function) ([]compute.Value, error) {
			p0, _ := fn.Parameter("p0", shBr, nil)
			p1, _ := fn.Parameter("p1", shBr, nil)
			p2, _ := fn.Parameter("p2", shBr, nil)
			cwCat, _ := fn.Constant(wCat, cOut, 3*cBr, 1, 1)
			cbCat, _ := fn.Constant(bCat, 1, cOut, 1, 1)
			cwDW, _ := fn.Constant(wDW, cOut, 1, 3, 3)
			cbDW, _ := fn.Constant(bDW, 1, cOut, 1, 1)

			cat, err := fn.Concatenate(1, p0, p1, p2)
			if err != nil {
				return nil, err
			}
			y, err := fn.ConvGeneral(cat, cwCat, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			y, _ = fn.Add(y, cbCat)
			y, _ = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})

			y, err = fn.ConvGeneral(y, cwDW, axesNCHW, []int{2, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, cOut, 1)
			if err != nil {
				return nil, err
			}
			y, _ = fn.Add(y, cbDW)
			y, _ = fn.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
			return []compute.Value{y}, nil
		}

		want := compileAndRun(t, false, build, [][]float32{x0, x1, x2}, []shapes.Shape{shBr, shBr, shBr})
		got := compileAndRun(t, true, build, [][]float32{x0, x1, x2}, []shapes.Shape{shBr, shBr, shBr})
		assertParity(t, got, want, 1e-4)
	})

	// Subtest 4: Unaligned-channel standalone Concatenate(axis=1) (both 2-piece half-block
	// Concat(24,24)->48 and general multi-piece Concat(11,13,7)->31), unaligned Concat->1x1,
	// and separable 2x2/3x3 ReduceWindow (MaxPool & AvgPool, including NaN propagation).
	t.Run("UnalignedConcat_And_ReduceWindowNaN", func(t *testing.T) {
		const B, H, W = 2, 18, 20
		const cIn = 24
		const cA, cB, cC = 11, 13, 7
		xData := makeRand(401, B*cIn*H*W, 1.0)
		// Inject a NaN in one interior pixel to verify NaN propagation through 2x2 MaxPool.
		xData[5*H*W+7*W+9] = float32(math.NaN())
		wBrA := makeRand(402, cIn*cIn*3*3, 0.1)
		wBrB := makeRand(403, cA*48*1*1, 0.1)
		wBrC := makeRand(404, cB*48*1*1, 0.1)
		wBrD := makeRand(405, cC*48*1*1, 0.1)
		wPost := makeRand(406, 32*(cA+cB+cC)*3*3, 0.08)
		wCat1x1 := makeRand(407, 40*(cA+cB+cC)*1*1, 0.1)

		xShape := shapes.Make(dtypes.Float32, B, cIn, H, W)
		build := func(fn compute.Function) ([]compute.Value, error) {
			x, _ := fn.Parameter("x", xShape, nil)
			cwA, _ := fn.Constant(wBrA, cIn, cIn, 3, 3)
			cwB, _ := fn.Constant(wBrB, cA, 48, 1, 1)
			cwC, _ := fn.Constant(wBrC, cB, 48, 1, 1)
			cwD, _ := fn.Constant(wBrD, cC, 48, 1, 1)
			cwPost, _ := fn.Constant(wPost, 32, cA+cB+cC, 3, 3)
			cwCat1x1, _ := fn.Constant(wCat1x1, 40, cA+cB+cC, 1, 1)

			// Branch 0: Conv3x3(24->24), Branch 1: MaxPool 2x2 s=1 (same H,W) on a clean conv output.
			base, err := fn.ConvGeneral(x, cwA, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			pool2, err := fn.ReduceWindow(base, compute.ReduceOpMax, []int{1, 1, 2, 2}, []int{1, 1, 1, 1}, nil, nil, [][2]int{{0, 0}, {0, 0}, {0, 1}, {0, 1}})
			if err != nil {
				return nil, err
			}
			// Standalone unaligned Concat(24, 24) -> 48 (2-piece 8+8 splice on cBlk=16).
			cat48, err := fn.Concatenate(1, base, pool2)
			if err != nil {
				return nil, err
			}
			// 3x3 AvgPool (Sum) s=2.
			avg3, err := fn.ReduceWindow(cat48, compute.ReduceOpSum, []int{1, 1, 3, 3}, []int{1, 1, 2, 2}, nil, nil, [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}})
			if err != nil {
				return nil, err
			}
			// Three arbitrary unaligned branches: 11, 13, 7 -> 31 channels.
			bA, err := fn.ConvGeneral(avg3, cwB, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			bB, err := fn.ConvGeneral(avg3, cwC, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			bC, err := fn.ConvGeneral(avg3, cwD, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			// Output 0: standalone general multi-piece Concat(11, 13, 7) -> 3x3 Conv.
			cat31, err := fn.Concatenate(1, bA, bB, bC)
			if err != nil {
				return nil, err
			}
			out0, err := fn.ConvGeneral(cat31, cwPost, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			// Output 1: fused unaligned Concat(11, 13, 7) -> 1x1 Conv.
			cat31b, err := fn.Concatenate(1, bA, bB, bC)
			if err != nil {
				return nil, err
			}
			out1, err := fn.ConvGeneral(cat31b, cwCat1x1, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
			if err != nil {
				return nil, err
			}
			return []compute.Value{out0, out1}, nil
		}

		want := compileAndRun(t, false, build, [][]float32{xData}, []shapes.Shape{xShape})
		got := compileAndRun(t, true, build, [][]float32{xData}, []shapes.Shape{xShape})
		assertParity(t, got, want, 1e-4)
	})
}

func TestConvNCHWcDynamicZeroBatch(t *testing.T) {
	restore := conv.SetNCHWcEnabledForTest(true)
	defer restore()

	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	b, err := New("")
	if err != nil {
		t.Fatalf("New backend failed: %+v", err)
	}
	defer b.Finalize()

	const C, H, W = 16, 8, 8
	dynXShape := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, C, H, W}, []string{"batch", "", "", ""})
	w1 := make([]float32, C*C*3*3)
	for i := range w1 {
		w1[i] = 0.05
	}
	bias := make([]float32, C)
	for i := range bias {
		bias[i] = 0.1
	}

	builder := b.Builder("nchwc_dynamic_zero_batch")
	fn := builder.Main()
	x, err := fn.Parameter("x", dynXShape, nil)
	if err != nil {
		t.Fatalf("Parameter: %+v", err)
	}
	cw1, err := fn.Constant(w1, C, C, 3, 3)
	if err != nil {
		t.Fatalf("Constant w1: %+v", err)
	}
	cb, err := fn.Constant(bias, 1, C, 1, 1)
	if err != nil {
		t.Fatalf("Constant bias: %+v", err)
	}
	cMin, err := fn.Constant([]float32{-1.0})
	if err != nil {
		t.Fatalf("Constant cMin: %+v", err)
	}
	cMax, err := fn.Constant([]float32{1.0})
	if err != nil {
		t.Fatalf("Constant cMax: %+v", err)
	}

	// Build a graph whose NCHWc pass exercises Conv, Binary (same-shape & channel-broadcast),
	// standalone Unary (both non-owned and owned activation + Clamp), Concat, ReduceWindow,
	// and spatial ReduceSum, all with a dynamic batch dimension.
	c1, err := fn.ConvGeneral(x, cw1, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
	if err != nil {
		t.Fatalf("ConvGeneral: %+v", err)
	}
	// Multi-use of c1 ensures non-owned inputs to standalone execUnaryNCHWc (hitting &outFlat[0] != &inFlat[0]).
	actNonOwned, err := fn.FusedActivation(c1, compute.ActivationConfig{Type: compute.ActivationSilu})
	if err != nil {
		t.Fatalf("FusedActivation(silu): %+v", err)
	}
	clamped, err := fn.Clamp(cMin, c1, cMax)
	if err != nil {
		t.Fatalf("Clamp: %+v", err)
	}
	sumBin, err := fn.Add(actNonOwned, clamped)
	if err != nil {
		t.Fatalf("Add(same-shape): %+v", err)
	}
	sumBias, err := fn.Add(sumBin, cb)
	if err != nil {
		t.Fatalf("Add(channel-bias): %+v", err)
	}
	// Single-use owned input to standalone execUnaryNCHWc.
	actOwned, err := fn.FusedActivation(sumBias, compute.ActivationConfig{Type: compute.ActivationRelu})
	if err != nil {
		t.Fatalf("FusedActivation(relu): %+v", err)
	}
	cat, err := fn.Concatenate(1, actOwned, c1)
	if err != nil {
		t.Fatalf("Concatenate: %+v", err)
	}
	pooled, err := fn.ReduceWindow(cat, compute.ReduceOpMax, []int{1, 1, 2, 2}, []int{1, 1, 2, 2}, nil, nil, nil)
	if err != nil {
		t.Fatalf("ReduceWindow: %+v", err)
	}
	reduced, err := fn.ReduceSum(pooled, 2, 3)
	if err != nil {
		t.Fatalf("ReduceSum: %+v", err)
	}
	if err := fn.Return([]compute.Value{pooled, reduced}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	for _, batch := range []int{0, 2} {
		inShape := shapes.Make(dtypes.Float32, batch, C, H, W)
		inData := make([]float32, inShape.Size())
		for i := range inData {
			inData[i] = float32(i%7) * 0.1
		}
		inBuf, err := b.BufferFromFlatData(0, inData, inShape)
		if err != nil {
			t.Fatalf("B=%d BufferFromFlatData: %+v", batch, err)
		}
		outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		_ = inBuf.Finalize()
		if err != nil {
			t.Fatalf("B=%d Execute failed: %+v", batch, err)
		}
		wantPooled := shapes.Make(dtypes.Float32, batch, 2*C, H/2, W/2)
		wantReduced := shapes.Make(dtypes.Float32, batch, 2*C)
		gotPooled, err := outs[0].Shape()
		if err != nil {
			t.Fatalf("B=%d outs[0].Shape: %+v", batch, err)
		}
		gotReduced, err := outs[1].Shape()
		if err != nil {
			t.Fatalf("B=%d outs[1].Shape: %+v", batch, err)
		}
		if !gotPooled.Equal(wantPooled) {
			t.Errorf("B=%d pooled shape=%s, want %s", batch, gotPooled, wantPooled)
		}
		if !gotReduced.Equal(wantReduced) {
			t.Errorf("B=%d reduced shape=%s, want %s", batch, gotReduced, wantReduced)
		}
		for _, ob := range outs {
			_ = ob.Finalize()
		}
	}
}

// TestConvNCHWcUnresolvedDynamicBatch verifies that NCHWc blocked nodes fed by an
// unbound/data-dependent dynamic batch axis (produced by DynamicReshape rather than
// directly bound by a parameter axis) specialize cleanly in specializeNode and match
// baseline NCHW across multiple batch sizes.
func TestConvNCHWcUnresolvedDynamicBatch(t *testing.T) {
	if conv.ActiveNCHWcBlockSize() == 0 {
		t.Skip("NCHWc is not active on this host")
	}

	const inC, c1, c2, H, W = 3, 32, 48, 12, 12
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         []int{2, 3},
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        []int{2, 3},
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        []int{2, 3},
	}

	makeRand := func(seed uint64, n int, scale float32) []float32 {
		rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}

	wStem := makeRand(701, c1*inC*3*3, 0.2)
	bStem := makeRand(702, c1, 0.1)
	wMid := makeRand(703, c2*c1*3*3, 0.15)
	bMid := makeRand(704, c2, 0.1)
	wPW := makeRand(705, c1*(c1+c2)*1*1, 0.1)

	flatParam := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, inC * H * W}, []string{"batch_flat", ""})
	build := func(fn compute.Function) ([]compute.Value, error) {
		xFlat, err := fn.Parameter("x_flat", flatParam, nil)
		if err != nil {
			return nil, err
		}
		// Introduce an unbound inferred batch axis via DynamicReshape.
		x, err := fn.DynamicReshape(xFlat,
			compute.DynamicDimensionSpec{Name: shapes.UniqueAxisName("#inferred_b")},
			compute.DynamicDimensionSpec{Static: inC},
			compute.DynamicDimensionSpec{Static: H},
			compute.DynamicDimensionSpec{Static: W},
		)
		if err != nil {
			return nil, err
		}
		cWStem, _ := fn.Constant(wStem, c1, inC, 3, 3)
		cBStem, _ := fn.Constant(bStem, 1, c1, 1, 1)
		cWMid, _ := fn.Constant(wMid, c2, c1, 3, 3)
		cBMid, _ := fn.Constant(bMid, 1, c2, 1, 1)
		cWPW, _ := fn.Constant(wPW, c1, c1+c2, 1, 1)

		y1, err := fn.ConvGeneral(x, cWStem, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			return nil, err
		}
		y1, _ = fn.Add(y1, cBStem)
		y1, _ = fn.FusedActivation(y1, compute.ActivationConfig{Type: compute.ActivationRelu})

		y2, err := fn.ConvGeneral(y1, cWMid, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			return nil, err
		}
		y2, _ = fn.Add(y2, cBMid)
		y2, _ = fn.FusedActivation(y2, compute.ActivationConfig{Type: compute.ActivationRelu})

		cat, err := fn.Concatenate(1, y1, y2)
		if err != nil {
			return nil, err
		}
		y3, err := fn.ConvGeneral(cat, cWPW, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			return nil, err
		}
		y3, _ = fn.Add(y3, y1)
		pooled, err := fn.ReduceSum(y3, 2, 3)
		if err != nil {
			return nil, err
		}
		return []compute.Value{y3, pooled}, nil
	}

	compileExec := func(enableNCHWc bool) (compute.Backend, compute.Executable) {
		restore := conv.SetNCHWcEnabledForTest(enableNCHWc)
		defer restore()
		b, err := New("")
		if err != nil {
			t.Fatalf("New: %+v", err)
		}
		builder := b.Builder("nchwc_unbound_dyn")
		fn := builder.Main()
		outs, err := build(fn)
		if err != nil {
			t.Fatalf("build: %+v", err)
		}
		if err := fn.Return(outs, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return b, exec
	}

	bRef, execRef := compileExec(false)
	defer bRef.Finalize()
	defer execRef.Finalize()
	bOpt, execOpt := compileExec(true)
	defer bOpt.Finalize()
	defer execOpt.Finalize()

	runOne := func(b compute.Backend, exec compute.Executable, data []float32, B int) [][]float32 {
		buf, err := b.BufferFromFlatData(0, data, shapes.Make(dtypes.Float32, B, inC*H*W))
		if err != nil {
			t.Fatalf("BufferFromFlatData: %+v", err)
		}
		defer buf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{buf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute(B=%d): %+v", B, err)
		}
		res := make([][]float32, len(outs))
		for i, ob := range outs {
			defer ob.Finalize()
			osh, err := ob.Shape()
			if err != nil {
				t.Fatalf("Shape: %+v", err)
			}
			flat := make([]float32, osh.Size())
			if err := ob.ToFlatData(flat); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			res[i] = flat
		}
		return res
	}

	for _, B := range []int{1, 3} {
		data := makeRand(uint64(800+B), B*inC*H*W, 1.0)
		want := runOne(bRef, execRef, data, B)
		got := runOne(bOpt, execOpt, data, B)
		for oi := range want {
			if len(got[oi]) != len(want[oi]) {
				t.Fatalf("B=%d out[%d] len=%d, want %d", B, oi, len(got[oi]), len(want[oi]))
			}
			var maxDiff float64
			for i := range want[oi] {
				d := math.Abs(float64(got[oi][i] - want[oi][i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-4 {
				t.Errorf("B=%d out[%d] max abs diff %g > 1e-4", B, oi, maxDiff)
			}
		}
	}
}

// TestConvNCHWcParamKernelCacheInvalidation verifies that the NCHWc parameter-kernel
// packing cache hits across repeated inference calls and invalidates cleanly when:
//  1. A new weight buffer is passed (training variable replacement), or
//  2. A NewSharedBuffer weight slice is mutated in-place between executions.
func TestConvNCHWcParamKernelCacheInvalidation(t *testing.T) {
	if conv.ActiveNCHWcBlockSize() == 0 {
		t.Skip("NCHWc is not active on this host")
	}

	const B, C, H, W = 1, 32, 8, 8
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	compileConv := func(enableNCHWc bool) (compute.Backend, compute.Executable) {
		restore := conv.SetNCHWcEnabledForTest(enableNCHWc)
		defer restore()
		b, err := New("")
		if err != nil {
			t.Fatalf("New: %+v", err)
		}
		builder := b.Builder("nchwc_param_cache")
		fn := builder.Main()
		x, _ := fn.Parameter("x", shapes.Make(dtypes.Float32, B, C, H, W), nil)
		w1, _ := fn.Parameter("w1", shapes.Make(dtypes.Float32, C, C, 3, 3), nil)
		w2, _ := fn.Parameter("w2", shapes.Make(dtypes.Float32, C, C, 1, 1), nil)
		y, err := fn.ConvGeneral(x, w1, axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral #1: %+v", err)
		}
		y, err = fn.ConvGeneral(y, w2, axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("ConvGeneral #2: %+v", err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		return b, exec
	}

	bRef, execRef := compileConv(false)
	defer bRef.Finalize()
	defer execRef.Finalize()
	bOpt, execOpt := compileConv(true)
	defer bOpt.Finalize()
	defer execOpt.Finalize()

	makeRand := func(seed uint64, n int) []float32 {
		rng := rand.New(rand.NewPCG(seed, seed^0x55555555))
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * 0.2
		}
		return out
	}

	xData := makeRand(1, B*C*H*W)
	w1Data := makeRand(2, C*C*3*3)
	w2Data := makeRand(3, C*C*1*1)

	runExec := func(exec compute.Executable, xBuf, w1Buf, w2Buf compute.Buffer) []float32 {
		outs, err := exec.Execute([]compute.Buffer{xBuf, w1Buf, w2Buf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute: %+v", err)
		}
		defer outs[0].Finalize()
		sh, _ := outs[0].Shape()
		res := make([]float32, sh.Size())
		if err := outs[0].ToFlatData(res); err != nil {
			t.Fatalf("ToFlatData: %+v", err)
		}
		return res
	}
	checkEqual := func(label string, got, want []float32) {
		t.Helper()
		var maxDiff float64
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("%s: max abs diff %g > 1e-4", label, maxDiff)
		}
	}

	xRef, _ := bRef.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, B, C, H, W))
	defer xRef.Finalize()
	xOpt, _ := bOpt.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, B, C, H, W))
	defer xOpt.Finalize()

	// 1. Shared buffer: repeated execution (cache hit), then in-place mutation of a single weight.
	w1SharedBuf, w1FlatAny, err := bOpt.NewSharedBuffer(0, shapes.Make(dtypes.Float32, C, C, 3, 3))
	if err != nil {
		t.Fatalf("NewSharedBuffer(w1): %+v", err)
	}
	defer w1SharedBuf.Finalize()
	w1Flat := w1FlatAny.([]float32)
	copy(w1Flat, w1Data)

	w2SharedBuf, w2FlatAny, err := bOpt.NewSharedBuffer(0, shapes.Make(dtypes.Float32, C, C, 1, 1))
	if err != nil {
		t.Fatalf("NewSharedBuffer(w2): %+v", err)
	}
	defer w2SharedBuf.Finalize()
	w2Flat := w2FlatAny.([]float32)
	copy(w2Flat, w2Data)

	w1Ref1, _ := bRef.BufferFromFlatData(0, w1Data, shapes.Make(dtypes.Float32, C, C, 3, 3))
	w2Ref1, _ := bRef.BufferFromFlatData(0, w2Data, shapes.Make(dtypes.Float32, C, C, 1, 1))
	want1 := runExec(execRef, xRef, w1Ref1, w2Ref1)
	w1Ref1.Finalize()
	w2Ref1.Finalize()

	// Two runs on unchanged shared buffers (cold pack + warm cache hit).
	checkEqual("shared run 1", runExec(execOpt, xOpt, w1SharedBuf, w2SharedBuf), want1)
	checkEqual("shared run 2 (cache hit)", runExec(execOpt, xOpt, w1SharedBuf, w2SharedBuf), want1)

	// Mutate a single weight in-place inside the shared buffer!
	w1Flat[17] += 1.5
	w2Flat[3] -= 0.75
	w1Ref2, _ := bRef.BufferFromFlatData(0, w1Flat, shapes.Make(dtypes.Float32, C, C, 3, 3))
	w2Ref2, _ := bRef.BufferFromFlatData(0, w2Flat, shapes.Make(dtypes.Float32, C, C, 1, 1))
	want2 := runExec(execRef, xRef, w1Ref2, w2Ref2)
	w1Ref2.Finalize()
	w2Ref2.Finalize()
	checkEqual("shared run 3 (after in-place mutation)", runExec(execOpt, xOpt, w1SharedBuf, w2SharedBuf), want2)

	// 2. Non-shared BufferFromFlatData: cache hit + replacement buffer invalidation.
	w1DataNew := makeRand(4, C*C*3*3)
	w2DataNew := makeRand(5, C*C*1*1)
	w1OptNew, _ := bOpt.BufferFromFlatData(0, w1DataNew, shapes.Make(dtypes.Float32, C, C, 3, 3))
	w2OptNew, _ := bOpt.BufferFromFlatData(0, w2DataNew, shapes.Make(dtypes.Float32, C, C, 1, 1))
	defer w1OptNew.Finalize()
	defer w2OptNew.Finalize()
	w1Ref3, _ := bRef.BufferFromFlatData(0, w1DataNew, shapes.Make(dtypes.Float32, C, C, 3, 3))
	w2Ref3, _ := bRef.BufferFromFlatData(0, w2DataNew, shapes.Make(dtypes.Float32, C, C, 1, 1))
	want3 := runExec(execRef, xRef, w1Ref3, w2Ref3)
	w1Ref3.Finalize()
	w2Ref3.Finalize()
	checkEqual("non-shared run 1", runExec(execOpt, xOpt, w1OptNew, w2OptNew), want3)
	checkEqual("non-shared run 2 (cache hit)", runExec(execOpt, xOpt, w1OptNew, w2OptNew), want3)
}
