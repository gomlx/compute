// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func toHalfFlat(dt dtypes.DType, src []float32) any {
	switch dt {
	case dtypes.Float16:
		dst := make([]float16.Float16, len(src))
		for i, v := range src {
			dst[i] = float16.FromFloat32(v)
		}
		return dst
	case dtypes.BFloat16:
		dst := make([]bfloat16.BFloat16, len(src))
		for i, v := range src {
			dst[i] = bfloat16.FromFloat32(v)
		}
		return dst
	default:
		return src
	}
}

func fromHalfFlat(dt dtypes.DType, flat any) []float32 {
	switch dt {
	case dtypes.Float16:
		src := flat.([]float16.Float16)
		dst := make([]float32, len(src))
		for i, v := range src {
			dst[i] = v.Float32()
		}
		return dst
	case dtypes.BFloat16:
		src := flat.([]bfloat16.BFloat16)
		dst := make([]float32, len(src))
		for i, v := range src {
			dst[i] = v.Float32()
		}
		return dst
	default:
		return flat.([]float32)
	}
}

func makeRandF32(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func execToFloat32(t *testing.T, be compute.Backend, exec compute.Executable, inputs []compute.Buffer) []float32 {
	t.Helper()
	outs, err := exec.Execute(inputs, nil, 0)
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	defer func() {
		for _, o := range outs {
			_ = o.Finalize()
		}
	}()
	s, err := outs[0].Shape()
	if err != nil {
		t.Fatalf("Shape failed: %+v", err)
	}
	var flat any
	switch s.DType {
	case dtypes.Float32:
		flat = make([]float32, s.Size())
	case dtypes.Float16:
		flat = make([]float16.Float16, s.Size())
	case dtypes.BFloat16:
		flat = make([]bfloat16.BFloat16, s.Size())
	default:
		t.Fatalf("unexpected output dtype %s", s.DType)
	}
	if err := outs[0].ToFlatData(flat); err != nil {
		t.Fatalf("ToFlatData failed: %+v", err)
	}
	return fromHalfFlat(s.DType, flat)
}

func TestConvHalfPrecisionNCHWcAndFusions(t *testing.T) {
	be, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer be.Finalize()

	rng := rand.New(rand.NewSource(42))
	// Non-multiple-of-16 channels throughout to exercise tail-lane zeroing and half-tile boundaries.
	const (
		inC    = 3
		midC   = 20
		br1C   = 11
		br2C   = 9
		outC   = 13
		inH    = 16
		inW    = 16
		poolIn = 8
	)
	wStem := makeRandF32(rng, midC*inC*3*3, 0.3)
	bStem := makeRandF32(rng, midC, 0.1)
	wDW := makeRandF32(rng, midC*1*3*3, 0.3)
	bDW := makeRandF32(rng, midC, 0.1)
	wPW := makeRandF32(rng, midC*midC*1*1, 0.2)
	bPW := makeRandF32(rng, midC, 0.1)
	wBr1 := makeRandF32(rng, br1C*midC*1*1, 0.2)
	wBr2 := makeRandF32(rng, br2C*midC*1*1, 0.2)
	wCat := makeRandF32(rng, outC*(br1C+br2C)*1*1, 0.2)
	bCat := makeRandF32(rng, outC, 0.1)

	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}

	buildAndRun := func(dt dtypes.DType, enableNCHWc bool, batch int, xF32 []float32) []float32 {
		restore := conv.SetNCHWcEnabledForTest(enableNCHWc)
		defer restore()

		b := be.Builder("conv_half_pipeline")
		f := b.Main()
		xShape := shapes.MakeDynamic(dt, []int{shapes.DynamicDim, inC, inH, inW}, []string{"batch", "", "", ""})
		x, err := f.Parameter("x", xShape, nil)
		if err != nil {
			t.Fatalf("Parameter failed: %+v", err)
		}
		mkConst := func(vals []float32, dims ...int) compute.Value {
			v, err := f.Constant(toHalfFlat(dt, vals), dims...)
			if err != nil {
				t.Fatalf("Constant failed: %+v", err)
			}
			return v
		}

		// 1. Stem 3x3 stride 2 + Bias + ReLU -> [B, 20, 8, 8]
		y, err := f.ConvGeneral(x, mkConst(wStem, midC, inC, 3, 3), axesNCHW, []int{2, 2}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("stem conv failed: %+v", err)
		}
		y, err = f.Add(y, mkConst(bStem, 1, midC, 1, 1))
		if err != nil {
			t.Fatalf("stem bias failed: %+v", err)
		}
		y, err = f.FusedActivation(y, compute.ActivationConfig{Type: compute.ActivationRelu})
		if err != nil {
			t.Fatalf("stem relu failed: %+v", err)
		}

		// 2. Depthwise 3x3 + Bias + Clamp(0, 6) -> [B, 20, 8, 8]
		dw, err := f.ConvGeneral(y, mkConst(wDW, midC, 1, 3, 3), axesNCHW, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, midC, 1)
		if err != nil {
			t.Fatalf("dw conv failed: %+v", err)
		}
		dw, err = f.Add(dw, mkConst(bDW, 1, midC, 1, 1))
		if err != nil {
			t.Fatalf("dw bias failed: %+v", err)
		}
		dw, err = f.Clamp(mkConst([]float32{0}), dw, mkConst([]float32{6}))
		if err != nil {
			t.Fatalf("dw clamp failed: %+v", err)
		}

		// 3. Pointwise 1x1 + Bias + Residual Add + HardSwish -> [B, 20, 8, 8]
		pw, err := f.ConvGeneral(dw, mkConst(wPW, midC, midC, 1, 1), axesNCHW, []int{1, 1}, [][2]int{{0, 0}, {0, 0}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("pw conv failed: %+v", err)
		}
		pw, err = f.Add(pw, mkConst(bPW, 1, midC, 1, 1))
		if err != nil {
			t.Fatalf("pw bias failed: %+v", err)
		}
		pw, err = f.Add(pw, y)
		if err != nil {
			t.Fatalf("pw residual failed: %+v", err)
		}
		pw, err = f.FusedActivation(pw, compute.ActivationConfig{Type: compute.ActivationHardSwish})
		if err != nil {
			t.Fatalf("pw hardswish failed: %+v", err)
		}

		// 4. Two branches + Concatenate(axis=1) -> 1x1 Conv + Bias -> [B, 13, 8, 8]
		br1, err := f.ConvGeneral(pw, mkConst(wBr1, br1C, midC, 1, 1), axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("br1 conv failed: %+v", err)
		}
		br2, err := f.ConvGeneral(pw, mkConst(wBr2, br2C, midC, 1, 1), axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("br2 conv failed: %+v", err)
		}
		cat, err := f.Concatenate(1, br1, br2)
		if err != nil {
			t.Fatalf("concat failed: %+v", err)
		}
		out, err := f.ConvGeneral(cat, mkConst(wCat, outC, br1C+br2C, 1, 1), axesNCHW, []int{1, 1}, nil, nil, nil, 1, 1)
		if err != nil {
			t.Fatalf("concat 1x1 conv failed: %+v", err)
		}
		out, err = f.Add(out, mkConst(bCat, 1, outC, 1, 1))
		if err != nil {
			t.Fatalf("concat 1x1 bias failed: %+v", err)
		}

		// 5. Spatial ReduceWindow MaxPool 2x2 -> [B, 13, 4, 4]
		out, err = f.ReduceWindow(out, compute.ReduceOpMax, []int{1, 1, 2, 2}, []int{1, 1, 2, 2}, nil, nil, nil)
		if err != nil {
			t.Fatalf("reducewindow failed: %+v", err)
		}

		// 6. Spatial ReduceSum(axes=[2,3]) -> [B, 13]
		out, err = f.ReduceSum(out, 2, 3)
		if err != nil {
			t.Fatalf("reducesum failed: %+v", err)
		}

		if err := f.Return([]compute.Value{out}, nil); err != nil {
			t.Fatalf("Return failed: %+v", err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatalf("Compile failed: %+v", err)
		}
		defer exec.Finalize()

		inBuf, err := be.BufferFromFlatData(0, toHalfFlat(dt, xF32), shapes.Make(dt, batch, inC, inH, inW))
		if err != nil {
			t.Fatalf("BufferFromFlatData failed: %+v", err)
		}
		defer inBuf.Finalize()
		return execToFloat32(t, be, exec, []compute.Buffer{inBuf})
	}

	_ = poolIn
	for _, batch := range []int{1, 4} {
		xF32 := makeRandF32(rng, batch*inC*inH*inW, 1.0)
		refF32 := buildAndRun(dtypes.Float32, true, batch, xF32)

		for _, tc := range []struct {
			dt    dtypes.DType
			delta float64
		}{
			{dtypes.Float16, 0.08},
			{dtypes.BFloat16, 0.25},
		} {
			t.Run(tc.dt.String()+"_B"+string(rune('0'+batch)), func(t *testing.T) {
				gotNCHWc := buildAndRun(tc.dt, true, batch, xF32)
				gotNCHW := buildAndRun(tc.dt, false, batch, xF32)

				if ok, diff := testutil.IsInDelta(refF32, gotNCHWc, tc.delta); !ok {
					t.Errorf("%s NCHWc vs Float32 ref mismatch:\n%s", tc.dt, diff)
				}
				if ok, diff := testutil.IsInDelta(refF32, gotNCHW, tc.delta); !ok {
					t.Errorf("%s baseline NCHW vs Float32 ref mismatch:\n%s", tc.dt, diff)
				}
				if ok, diff := testutil.IsInDelta(gotNCHW, gotNCHWc, tc.delta); !ok {
					t.Errorf("%s NCHWc vs baseline NCHW mismatch:\n%s", tc.dt, diff)
				}
			})
		}
	}
}

func TestConvHalfPrecisionStandaloneVariants(t *testing.T) {
	be, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer be.Finalize()

	rng := rand.New(rand.NewSource(99))
	axesNCHW := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 1, InputSpatial: []int{2, 3},
		KernelOutputChannels: 0, KernelInputChannels: 1, KernelSpatial: []int{2, 3},
		OutputBatch: 0, OutputChannels: 1, OutputSpatial: []int{2, 3},
	}
	axesNHWC := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 3, InputSpatial: []int{1, 2},
		KernelOutputChannels: 3, KernelInputChannels: 2, KernelSpatial: []int{0, 1},
		OutputBatch: 0, OutputChannels: 3, OutputSpatial: []int{1, 2},
	}
	axes1DNWC := compute.ConvolveAxesConfig{
		InputBatch: 0, InputChannels: 2, InputSpatial: []int{1},
		KernelOutputChannels: 2, KernelInputChannels: 1, KernelSpatial: []int{0},
		OutputBatch: 0, OutputChannels: 2, OutputSpatial: []int{1},
	}

	type testCase struct {
		name     string
		inDims   []int
		kerDims  []int
		axes     compute.ConvolveAxesConfig
		strides  []int
		pads     [][2]int
		kerDil   []int
		groups   int
		maxDelta map[dtypes.DType]float64
	}
	cases := []testCase{
		{
			name: "NCHW_Grouped", inDims: []int{2, 12, 9, 9}, kerDims: []int{18, 4, 3, 3},
			axes: axesNCHW, strides: []int{1, 1}, pads: [][2]int{{1, 1}, {1, 1}}, groups: 3,
			maxDelta: map[dtypes.DType]float64{dtypes.Float16: 0.03, dtypes.BFloat16: 0.15},
		},
		{
			name: "NCHW_Dilated", inDims: []int{2, 8, 11, 11}, kerDims: []int{10, 8, 3, 3},
			axes: axesNCHW, strides: []int{1, 1}, pads: [][2]int{{2, 2}, {2, 2}}, kerDil: []int{2, 2}, groups: 1,
			maxDelta: map[dtypes.DType]float64{dtypes.Float16: 0.03, dtypes.BFloat16: 0.15},
		},
		{
			name: "NHWC_Standard", inDims: []int{2, 10, 10, 12}, kerDims: []int{3, 3, 12, 20},
			axes: axesNHWC, strides: []int{2, 2}, pads: [][2]int{{1, 1}, {1, 1}}, groups: 1,
			maxDelta: map[dtypes.DType]float64{dtypes.Float16: 0.03, dtypes.BFloat16: 0.15},
		},
		{
			name: "NHWC_Depthwise2D", inDims: []int{2, 10, 10, 17}, kerDims: []int{3, 3, 1, 17},
			axes: axesNHWC, strides: []int{1, 1}, pads: [][2]int{{1, 1}, {1, 1}}, groups: 17,
			maxDelta: map[dtypes.DType]float64{dtypes.Float16: 0.02, dtypes.BFloat16: 0.1},
		},
		{
			name: "NWC_Depthwise1D", inDims: []int{2, 19, 13}, kerDims: []int{4, 1, 13},
			axes: axes1DNWC, strides: []int{1}, pads: [][2]int{{1, 2}}, groups: 13,
			maxDelta: map[dtypes.DType]float64{dtypes.Float16: 0.02, dtypes.BFloat16: 0.1},
		},
	}

	for _, tc := range cases {
		inSize := shapes.Make(dtypes.Float32, tc.inDims...).Size()
		kerSize := shapes.Make(dtypes.Float32, tc.kerDims...).Size()
		inF32 := makeRandF32(rng, inSize, 0.8)
		kerF32 := makeRandF32(rng, kerSize, 0.3)

		run := func(dt dtypes.DType) []float32 {
			b := be.Builder(tc.name)
			f := b.Main()
			x, _ := f.Parameter("x", shapes.Make(dt, tc.inDims...), nil)
			k, _ := f.Parameter("k", shapes.Make(dt, tc.kerDims...), nil)
			y, err := f.ConvGeneral(x, k, tc.axes, tc.strides, tc.pads, nil, tc.kerDil, tc.groups, 1)
			if err != nil {
				t.Fatalf("ConvGeneral failed: %+v", err)
			}
			_ = f.Return([]compute.Value{y}, nil)
			exec, err := b.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			inBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, inF32), shapes.Make(dt, tc.inDims...))
			kerBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, kerF32), shapes.Make(dt, tc.kerDims...))
			defer inBuf.Finalize()
			defer kerBuf.Finalize()
			return execToFloat32(t, be, exec, []compute.Buffer{inBuf, kerBuf})
		}

		ref := run(dtypes.Float32)
		for _, dt := range []dtypes.DType{dtypes.Float16, dtypes.BFloat16} {
			t.Run(tc.name+"/"+dt.String(), func(t *testing.T) {
				got := run(dt)
				if ok, diff := testutil.IsInDelta(ref, got, tc.maxDelta[dt]); !ok {
					t.Errorf("%s %s mismatch:\n%s", tc.name, dt, diff)
				}
			})
		}
	}
}

func TestClampHalfPrecisionSIMDAndParallel(t *testing.T) {
	be, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer be.Finalize()

	rng := rand.New(rand.NewSource(123))
	sizes := []int{17, 1024 + 37, 65536 + 19}
	modes := []struct {
		name      string
		minScalar bool
		maxScalar bool
	}{
		{"SS", true, true},
		{"SV", true, false},
		{"VS", false, true},
		{"VV", false, false},
	}

	for _, dt := range []dtypes.DType{dtypes.Float16, dtypes.BFloat16} {
		for _, n := range sizes {
			xF32 := makeRandF32(rng, n, 10.0)
			loVecF32 := makeRandF32(rng, n, 2.0)
			hiVecF32 := make([]float32, n)
			for i := range n {
				hiVecF32[i] = loVecF32[i] + 1.0 + rng.Float32()*3.0
			}
			xHalf := fromHalfFlat(dt, toHalfFlat(dt, xF32))
			loVecHalf := fromHalfFlat(dt, toHalfFlat(dt, loVecF32))
			hiVecHalf := fromHalfFlat(dt, toHalfFlat(dt, hiVecF32))
			loScalar := float32(-1.5)
			hiScalar := float32(4.5)

			for _, m := range modes {
				t.Run(dt.String()+"/"+m.name, func(t *testing.T) {
					b := be.Builder("clamp_half")
					f := b.Main()
					minShape := shapes.Make(dt, n)
					if m.minScalar {
						minShape = shapes.Make(dt)
					}
					maxShape := shapes.Make(dt, n)
					if m.maxScalar {
						maxShape = shapes.Make(dt)
					}
					pMin, _ := f.Parameter("min", minShape, nil)
					pX, _ := f.Parameter("x", shapes.Make(dt, n), nil)
					pMax, _ := f.Parameter("max", maxShape, nil)
					y, err := f.Clamp(pMin, pX, pMax)
					if err != nil {
						t.Fatalf("Clamp failed: %+v", err)
					}
					_ = f.Return([]compute.Value{y}, nil)
					exec, err := b.Compile()
					if err != nil {
						t.Fatalf("Compile failed: %+v", err)
					}
					defer exec.Finalize()

					var minData, maxData []float32
					if m.minScalar {
						minData = []float32{loScalar}
					} else {
						minData = loVecF32
					}
					if m.maxScalar {
						maxData = []float32{hiScalar}
					} else {
						maxData = hiVecF32
					}

					minBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, minData), minShape)
					xBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, xF32), shapes.Make(dt, n))
					maxBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, maxData), maxShape)
					defer minBuf.Finalize()
					defer xBuf.Finalize()
					defer maxBuf.Finalize()

					got := execToFloat32(t, be, exec, []compute.Buffer{minBuf, xBuf, maxBuf})
					for i := range n {
						lo := loScalar
						if !m.minScalar {
							lo = loVecHalf[i]
						}
						hi := hiScalar
						if !m.maxScalar {
							hi = hiVecHalf[i]
						}
						want := xHalf[i]
						if want < lo {
							want = lo
						}
						if want > hi {
							want = hi
						}
						if got[i] != want {
							t.Fatalf("idx %d: got %v, want %v (x=%v, lo=%v, hi=%v)", i, got[i], want, xHalf[i], lo, hi)
						}
					}
				})
			}
		}
	}
}

func TestLayerNormHalfStridedParallel(t *testing.T) {
	be, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer be.Finalize()

	rng := rand.New(rand.NewSource(777))
	// ConvNeXt-style NCHW channel-axis LayerNorm (axes=[1]): large enough for parallel aDim chunking.
	const (
		B   = 8
		C   = 32
		H   = 16
		W   = 16
		eps = 1e-5
	)
	n := B * C * H * W
	xF32 := makeRandF32(rng, n, 2.0)
	gF32 := makeRandF32(rng, C, 1.5)
	bF32 := makeRandF32(rng, C, 0.5)

	// Reference in Float64.
	want := make([]float32, n)
	hw := H * W
	for bi := range B {
		base := bi * C * hw
		for p := range hw {
			var sum float64
			for c := range C {
				sum += float64(xF32[base+c*hw+p])
			}
			mean := sum / float64(C)
			var vSum float64
			for c := range C {
				d := float64(xF32[base+c*hw+p]) - mean
				vSum += d * d
			}
			invStd := 1.0 / math.Sqrt(vSum/float64(C)+eps)
			for c := range C {
				v := (float64(xF32[base+c*hw+p])-mean)*invStd*float64(gF32[c]) + float64(bF32[c])
				want[base+c*hw+p] = float32(v)
			}
		}
	}

	for _, tc := range []struct {
		dt    dtypes.DType
		delta float64
	}{
		{dtypes.Float16, 0.02},
		{dtypes.BFloat16, 0.1},
	} {
		t.Run(tc.dt.String(), func(t *testing.T) {
			b := be.Builder("ln_strided_half")
			f := b.Main()
			x, _ := f.Parameter("x", shapes.Make(tc.dt, B, C, H, W), nil)
			g, _ := f.Parameter("g", shapes.Make(tc.dt, C), nil)
			beta, _ := f.Parameter("b", shapes.Make(tc.dt, C), nil)
			y, err := f.FusedLayerNorm(x, g, beta, compute.FusedLayerNormConfig{Axes: []int{1}, Epsilon: eps})
			if err != nil {
				t.Fatalf("FusedLayerNorm failed: %+v", err)
			}
			_ = f.Return([]compute.Value{y}, nil)
			exec, err := b.Compile()
			if err != nil {
				t.Fatalf("Compile failed: %+v", err)
			}
			defer exec.Finalize()

			xBuf, _ := be.BufferFromFlatData(0, toHalfFlat(tc.dt, xF32), shapes.Make(tc.dt, B, C, H, W))
			gBuf, _ := be.BufferFromFlatData(0, toHalfFlat(tc.dt, gF32), shapes.Make(tc.dt, C))
			bBuf, _ := be.BufferFromFlatData(0, toHalfFlat(tc.dt, bF32), shapes.Make(tc.dt, C))
			defer xBuf.Finalize()
			defer gBuf.Finalize()
			defer bBuf.Finalize()

			got := execToFloat32(t, be, exec, []compute.Buffer{xBuf, gBuf, bBuf})
			if ok, diff := testutil.IsInDelta(want, got, tc.delta); !ok {
				t.Errorf("%s strided LayerNorm mismatch:\n%s", tc.dt, diff)
			}
		})
	}
}

func TestReduceWindowHalfPrecision(t *testing.T) {
	be, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer be.Finalize()

	rng := rand.New(rand.NewSource(555))
	layouts := []struct {
		name    string
		dims    []int
		win     []int
		strides []int
		pads    [][2]int
	}{
		{"NCHW_MaxPool", []int{2, 20, 15, 15}, []int{1, 1, 3, 3}, []int{1, 1, 2, 2}, [][2]int{{0, 0}, {0, 0}, {1, 1}, {1, 1}}},
		{"NHWC_MaxPool", []int{2, 15, 15, 20}, []int{1, 3, 3, 1}, []int{1, 2, 2, 1}, [][2]int{{0, 0}, {1, 1}, {1, 1}, {0, 0}}},
	}

	for _, lay := range layouts {
		inF32 := makeRandF32(rng, shapes.Make(dtypes.Float32, lay.dims...).Size(), 4.0)
		for _, redType := range []compute.ReduceOpType{compute.ReduceOpMax, compute.ReduceOpMin, compute.ReduceOpSum} {
			run := func(dt dtypes.DType) []float32 {
				b := be.Builder("rw_half")
				f := b.Main()
				x, _ := f.Parameter("x", shapes.Make(dt, lay.dims...), nil)
				y, err := f.ReduceWindow(x, redType, lay.win, lay.strides, nil, nil, lay.pads)
				if err != nil {
					t.Fatalf("ReduceWindow failed: %+v", err)
				}
				_ = f.Return([]compute.Value{y}, nil)
				exec, err := b.Compile()
				if err != nil {
					t.Fatalf("Compile failed: %+v", err)
				}
				defer exec.Finalize()
				inBuf, _ := be.BufferFromFlatData(0, toHalfFlat(dt, inF32), shapes.Make(dt, lay.dims...))
				defer inBuf.Finalize()
				return execToFloat32(t, be, exec, []compute.Buffer{inBuf})
			}
			ref := run(dtypes.Float32)
			for _, tc := range []struct {
				dt    dtypes.DType
				delta float64
			}{
				{dtypes.Float16, 0.05},
				{dtypes.BFloat16, 0.25},
			} {
				t.Run(lay.name+"/"+redType.String()+"/"+tc.dt.String(), func(t *testing.T) {
					got := run(tc.dt)
					if ok, diff := testutil.IsInDelta(ref, got, tc.delta); !ok {
						t.Errorf("%s %s %s mismatch:\n%s", lay.name, redType, tc.dt, diff)
					}
				})
			}
		}
	}
}
