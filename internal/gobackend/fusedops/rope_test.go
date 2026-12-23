// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	_ "github.com/gomlx/compute/internal/gobackend/avx2"
	_ "github.com/gomlx/compute/internal/gobackend/avx512"
	_ "github.com/gomlx/compute/internal/gobackend/neon"
	"github.com/gomlx/compute/shapes"
)

func TestExecFusedRoPEValidationErrorDoesNotLeakBuffer(t *testing.T) {
	beAny, err := gobackend.New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*gobackend.Backend)
	defer b.Finalize()

	// Large shape (>= 64 KiB) so backend.GetBuffer allocates from activationArena.
	xShape := shapes.Make(dtypes.Float32, 4, 256, 64) // 256 KiB
	xBuf, err := b.GetBuffer(xShape)
	if err != nil {
		t.Fatalf("GetBuffer(x): %+v", err)
	}
	defer b.PutBuffer(xBuf)

	// Probe the next lowest-address arena slot (after xBuf) before triggering errors.
	probe, err := b.GetBuffer(xShape)
	if err != nil {
		t.Fatalf("GetBuffer(probe): %+v", err)
	}
	wantAddr := unsafe.SliceData(probe.RawBytes)
	b.PutBuffer(probe)

	t.Run("DimStartPlusRotaryDimExceedsHeadDim", func(t *testing.T) {
		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 16}, // 16 + 2*32 = 80 > 64
		}
		for _, owned := range []bool{false, true} {
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			out, err := execFusedRoPE(b, node, inputs, []bool{owned, false, false})
			if err == nil {
				t.Fatalf("owned=%v: expected error when dimStart+rotaryDim > headDim", owned)
			}
			if out != nil {
				t.Fatalf("owned=%v: expected nil output buffer on error", owned)
			}
			if inputs[0] != xBuf || !xBuf.InUse {
				t.Fatalf("owned=%v: input buffer must remain intact and in-use on error", owned)
			}
		}

		check, err := b.GetBuffer(xShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantAddr {
			t.Fatalf("activationArena leaked a buffer: next allocation landed at %p, want %p", gotAddr, wantAddr)
		}
	})

	t.Run("MismatchedCosSeqDim", func(t *testing.T) {
		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 128, 32)) // seq=128 != 256
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 128, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 0},
		}
		for _, owned := range []bool{false, true} {
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			out, err := execFusedRoPE(b, node, inputs, []bool{owned, false, false})
			if err == nil {
				t.Fatalf("owned=%v: expected error on mismatched cos seq dim", owned)
			}
			if out != nil {
				t.Fatalf("owned=%v: expected nil output buffer on error", owned)
			}
			if inputs[0] != xBuf || !xBuf.InUse {
				t.Fatalf("owned=%v: input buffer must remain intact and in-use on error", owned)
			}
		}

		check, err := b.GetBuffer(xShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantAddr {
			t.Fatalf("activationArena leaked a buffer: next allocation landed at %p, want %p", gotAddr, wantAddr)
		}
	})

	t.Run("UnsupportedDType", func(t *testing.T) {
		intXShape := shapes.Make(dtypes.Int32, 4, 256, 64) // 256 KiB
		intXBuf, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(intX): %+v", err)
		}
		defer b.PutBuffer(intXBuf)

		// Probe the slot right after intXBuf.
		probeInt, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(probeInt): %+v", err)
		}
		wantIntAddr := unsafe.SliceData(probeInt.RawBytes)
		b.PutBuffer(probeInt)

		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Int32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Int32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 0},
		}
		inputs := []*gobackend.Buffer{intXBuf, cosBuf, sinBuf}
		out, err := execFusedRoPE(b, node, inputs, []bool{false, false, false})
		if !compute.IsNotImplemented(err) {
			t.Fatalf("expected ErrNotImplemented for unsupported dtype, got: %v", err)
		}
		if out != nil {
			t.Fatalf("expected nil output buffer on error")
		}

		check, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantIntAddr {
			t.Fatalf("activationArena leaked a buffer on unsupported dtype: next allocation landed at %p, want %p", gotAddr, wantIntAddr)
		}
	})
}

func TestExecFusedRoPEInterleavedMatchesScalar(t *testing.T) {
	beAny, err := gobackend.New("")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*gobackend.Backend)
	defer b.Finalize()

	type tc struct {
		name      string
		xDType    dtypes.DType
		cosDType  dtypes.DType
		dims      []int
		seqAxis   int
		dimStart  int
		halfDim   int
		inverse   bool
		inPlace   bool
		tolerance float64
	}
	cases := []tc{
		{"F32_MuseVerify_1x5x32x128", dtypes.Float32, dtypes.Float32, []int{1, 5, 32, 128}, 1, 0, 64, false, false, 1e-5},
		{"F32_Inverse_InPlace_OddHalf", dtypes.Float32, dtypes.Float32, []int{2, 4, 3, 50}, 1, 6, 19, true, true, 1e-5},
		{"F16_F32Tables_MuseVerify", dtypes.Float16, dtypes.Float32, []int{1, 5, 32, 128}, 1, 0, 64, false, false, 2e-3},
		{"F16_F32Tables_Inverse_Partial", dtypes.Float16, dtypes.Float32, []int{1, 7, 4, 42}, 1, 4, 15, true, true, 2e-3},
		{"F16_F16Tables_MuseVerify", dtypes.Float16, dtypes.Float16, []int{1, 5, 32, 128}, 1, 0, 64, false, false, 3e-3},
		{"BF16_F32Tables_MuseVerify", dtypes.BFloat16, dtypes.Float32, []int{1, 5, 32, 128}, 1, 0, 64, false, false, 2e-2},
		{"BF16_BF16Tables_Inverse", dtypes.BFloat16, dtypes.BFloat16, []int{2, 3, 4, 38}, 1, 2, 17, true, false, 2e-2},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			xShape := shapes.Make(c.xDType, c.dims...)
			seqLen := c.dims[c.seqAxis]
			cosShape := shapes.Make(c.cosDType, seqLen, c.halfDim)
			headDim := c.dims[len(c.dims)-1]
			totalRows := xShape.Size() / headDim

			xF32 := make([]float32, xShape.Size())
			for i := range xF32 {
				xF32[i] = float32(math.Sin(float64(i)*0.13 + 0.5))
			}
			cosF32 := make([]float32, cosShape.Size())
			sinF32 := make([]float32, cosShape.Size())
			for s := range seqLen {
				for j := range c.halfDim {
					ang := float64(s+1) * float64(j+1) * 0.03
					cosF32[s*c.halfDim+j] = float32(math.Cos(ang))
					sinF32[s*c.halfDim+j] = float32(math.Sin(ang))
				}
			}

			// Compute reference using scalar Float32 math on quantized inputs.
			xRefIn := make([]float32, len(xF32))
			cosRefIn := make([]float32, len(cosF32))
			sinRefIn := make([]float32, len(sinF32))

			xBuf, err := b.GetBuffer(xShape)
			if err != nil {
				t.Fatalf("GetBuffer(x): %+v", err)
			}
			cosBuf, err := b.GetBuffer(cosShape)
			if err != nil {
				t.Fatalf("GetBuffer(cos): %+v", err)
			}
			defer b.PutBuffer(cosBuf)
			sinBuf, err := b.GetBuffer(cosShape)
			if err != nil {
				t.Fatalf("GetBuffer(sin): %+v", err)
			}
			defer b.PutBuffer(sinBuf)

			switch c.xDType {
			case dtypes.Float32:
				copy(xBuf.Flat.([]float32), xF32)
				copy(xRefIn, xF32)
			case dtypes.Float16:
				dst := xBuf.Flat.([]float16.Float16)
				for i, v := range xF32 {
					dst[i] = float16.FromFloat32(v)
					xRefIn[i] = dst[i].Float32()
				}
			case dtypes.BFloat16:
				dst := xBuf.Flat.([]bfloat16.BFloat16)
				for i, v := range xF32 {
					dst[i] = bfloat16.FromFloat32(v)
					xRefIn[i] = dst[i].Float32()
				}
			}
			switch c.cosDType {
			case dtypes.Float32:
				copy(cosBuf.Flat.([]float32), cosF32)
				copy(sinBuf.Flat.([]float32), sinF32)
				copy(cosRefIn, cosF32)
				copy(sinRefIn, sinF32)
			case dtypes.Float16:
				cd, sd := cosBuf.Flat.([]float16.Float16), sinBuf.Flat.([]float16.Float16)
				for i := range cosF32 {
					cd[i] = float16.FromFloat32(cosF32[i])
					sd[i] = float16.FromFloat32(sinF32[i])
					cosRefIn[i] = cd[i].Float32()
					sinRefIn[i] = sd[i].Float32()
				}
			case dtypes.BFloat16:
				cd, sd := cosBuf.Flat.([]bfloat16.BFloat16), sinBuf.Flat.([]bfloat16.BFloat16)
				for i := range cosF32 {
					cd[i] = bfloat16.FromFloat32(cosF32[i])
					sd[i] = bfloat16.FromFloat32(sinF32[i])
					cosRefIn[i] = cd[i].Float32()
					sinRefIn[i] = sd[i].Float32()
				}
			}

			want := make([]float32, len(xRefIn))
			copy(want, xRefIn)
			innerHeads := 1
			for d := c.seqAxis + 1; d < len(c.dims)-1; d++ {
				innerHeads *= c.dims[d]
			}
			for r := range totalRows {
				sIdx := (r / innerHeads) % seqLen
				xBase := r * headDim
				cBase := sIdx * c.halfDim
				for i := range c.halfDim {
					idx1 := xBase + c.dimStart + 2*i
					idx2 := idx1 + 1
					a, bv := xRefIn[idx1], xRefIn[idx2]
					cv, sv := cosRefIn[cBase+i], sinRefIn[cBase+i]
					if c.inverse {
						sv = -sv
					}
					want[idx1] = a*cv - bv*sv
					want[idx2] = a*sv + bv*cv
				}
			}

			node := &gobackend.Node{
				Data: &nodeFusedRoPE{
					seqAxis:     c.seqAxis,
					interleaved: true,
					dimStart:    c.dimStart,
					inverse:     c.inverse,
				},
			}
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			outBuf, err := execFusedRoPE(b, node, inputs, []bool{c.inPlace, false, false})
			if err != nil {
				t.Fatalf("execFusedRoPE failed: %+v", err)
			}
			if !c.inPlace {
				defer b.PutBuffer(xBuf)
			}
			defer b.PutBuffer(outBuf)

			var got []float32
			switch c.xDType {
			case dtypes.Float32:
				got = outBuf.Flat.([]float32)
			case dtypes.Float16:
				src := outBuf.Flat.([]float16.Float16)
				got = make([]float32, len(src))
				for i, v := range src {
					got[i] = v.Float32()
				}
			case dtypes.BFloat16:
				src := outBuf.Flat.([]bfloat16.BFloat16)
				got = make([]float32, len(src))
				for i, v := range src {
					got[i] = v.Float32()
				}
			}

			maxDiff := 0.0
			for i := range want {
				diff := math.Abs(float64(got[i] - want[i]))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
			if maxDiff > c.tolerance {
				t.Fatalf("maxDiff=%g exceeds tolerance %g", maxDiff, c.tolerance)
			}
		})
	}
}

func BenchmarkFusedRoPEInterleaved(b *testing.B) {
	beAny, err := gobackend.New("")
	if err != nil {
		b.Fatalf("New failed: %+v", err)
	}
	be := beAny.(*gobackend.Backend)
	defer be.Finalize()

	cases := []struct {
		name        string
		xDType      dtypes.DType
		cosDType    dtypes.DType
		dims        []int
		interleaved bool
	}{
		{"MuseVerify_F16_F32Tab_Interleaved_1x5x32x128", dtypes.Float16, dtypes.Float32, []int{1, 5, 32, 128}, true},
		{"MuseVerify_F16_F32Tab_SplitHalf_1x5x32x128", dtypes.Float16, dtypes.Float32, []int{1, 5, 32, 128}, false},
		{"MusePrefill_F16_F32Tab_Interleaved_1x166x32x128", dtypes.Float16, dtypes.Float32, []int{1, 166, 32, 128}, true},
		{"MuseVerify_F32_Interleaved_1x5x32x128", dtypes.Float32, dtypes.Float32, []int{1, 5, 32, 128}, true},
		{"MuseVerify_BF16_F32Tab_Interleaved_1x5x32x128", dtypes.BFloat16, dtypes.Float32, []int{1, 5, 32, 128}, true},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			xShape := shapes.Make(tc.xDType, tc.dims...)
			seqLen := tc.dims[1]
			halfDim := tc.dims[3] / 2
			cosShape := shapes.Make(tc.cosDType, seqLen, halfDim)

			xBuf, err := be.GetBuffer(xShape)
			if err != nil {
				b.Fatalf("GetBuffer(x): %+v", err)
			}
			defer be.PutBuffer(xBuf)
			cosBuf, err := be.GetBuffer(cosShape)
			if err != nil {
				b.Fatalf("GetBuffer(cos): %+v", err)
			}
			defer be.PutBuffer(cosBuf)
			sinBuf, err := be.GetBuffer(cosShape)
			if err != nil {
				b.Fatalf("GetBuffer(sin): %+v", err)
			}
			defer be.PutBuffer(sinBuf)

			if tc.cosDType == dtypes.Float32 {
				cf, sf := cosBuf.Flat.([]float32), sinBuf.Flat.([]float32)
				for i := range cf {
					cf[i] = float32(math.Cos(float64(i) * 0.01))
					sf[i] = float32(math.Sin(float64(i) * 0.01))
				}
			}

			node := &gobackend.Node{
				Data: &nodeFusedRoPE{
					seqAxis:     1,
					interleaved: tc.interleaved,
				},
			}
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			for b.Loop() {
				out, err := execFusedRoPE(be, node, inputs, []bool{false, false, false})
				if err != nil {
					b.Fatalf("execFusedRoPE: %+v", err)
				}
				be.PutBuffer(out)
			}
		})
	}
}
