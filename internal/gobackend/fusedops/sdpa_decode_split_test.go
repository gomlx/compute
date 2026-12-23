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

// TestSDPADecodeSplitKV verifies Split-KV FlashDecoding (seqLen=1, kvLimit>=128, GQA/MQA)
// matches reference single-threaded execution across BSHD/BHSD and Float32/BFloat16.
func TestSDPADecodeSplitKV(t *testing.T) {
	bPar, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer bPar.Finalize()

	bSeq, err := gobackend.New("parallelism=1")
	if err != nil {
		t.Fatalf("gobackend.New(parallelism=1): %+v", err)
	}
	defer bSeq.Finalize()

	type tc struct {
		numHeads   int
		numKVHeads int
		kvCap      int
		kvLimit    int
		headDim    int
		layout     compute.AttentionAxesLayout
		dtype      dtypes.DType
	}
	cases := []tc{
		{8, 1, 512, 356, 256, compute.AttentionAxesLayoutBSHD, dtypes.BFloat16},
		{8, 2, 512, 356, 256, compute.AttentionAxesLayoutBSHD, dtypes.BFloat16},
		{8, 2, 1024, 513, 128, compute.AttentionAxesLayoutBSHD, dtypes.Float32},
		{32, 2, 2048, 270, 128, compute.AttentionAxesLayoutBSHD, dtypes.Float32},
		{32, 2, 2048, 1024, 128, compute.AttentionAxesLayoutBSHD, dtypes.BFloat16},
		{16, 4, 1024, 360, 256, compute.AttentionAxesLayoutBSHD, dtypes.BFloat16},
		{6, 2, 512, 257, 72, compute.AttentionAxesLayoutBHSD, dtypes.Float32},
		{5, 1, 512, 200, 128, compute.AttentionAxesLayoutBHSD, dtypes.BFloat16},
	}

	for _, c := range cases {
		name := fmt.Sprintf("H%d_KV%d_L%d_D%d_%v_%s", c.numHeads, c.numKVHeads, c.kvLimit, c.headDim, c.layout, c.dtype)
		t.Run(name, func(t *testing.T) {
			var qShape, kvShape shapes.Shape
			if c.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(c.dtype, 1, 1, c.numHeads, c.headDim)
				kvShape = shapes.Make(c.dtype, 1, c.kvCap, c.numKVHeads, c.headDim)
			} else {
				qShape = shapes.Make(c.dtype, 1, c.numHeads, 1, c.headDim)
				kvShape = shapes.Make(c.dtype, 1, c.numKVHeads, c.kvCap, c.headDim)
			}

			makeVals := func(n int, seed float64) any {
				if c.dtype == dtypes.Float32 {
					out := make([]float32, n)
					for i := range n {
						out[i] = float32(math.Sin(seed+float64(i)*0.13) * 0.5)
					}
					return out
				}
				out := make([]bfloat16.BFloat16, n)
				for i := range n {
					out[i] = bfloat16.FromFloat32(float32(math.Sin(seed+float64(i)*0.13) * 0.5))
				}
				return out
			}

			qData := makeVals(qShape.Size(), 1.0)
			kData := makeVals(kvShape.Size(), 2.0)
			vData := makeVals(kvShape.Size(), 3.0)
			qLenData := []int32{1}
			kvLenData := []int32{int32(c.kvLimit)}

			runOn := func(b compute.Backend) []float32 {
				builder := b.Builder("sdpa_split_test")
				fn := builder.Main()
				qP, err := fn.Parameter("q", qShape, nil)
				if err != nil {
					t.Fatalf("Parameter q: %+v", err)
				}
				kP, err := fn.Parameter("k", kvShape, nil)
				if err != nil {
					t.Fatalf("Parameter k: %+v", err)
				}
				vP, err := fn.Parameter("v", kvShape, nil)
				if err != nil {
					t.Fatalf("Parameter v: %+v", err)
				}
				qlP, err := fn.Parameter("ql", shapes.Make(dtypes.Int32, 1), nil)
				if err != nil {
					t.Fatalf("Parameter ql: %+v", err)
				}
				kvlP, err := fn.Parameter("kvl", shapes.Make(dtypes.Int32, 1), nil)
				if err != nil {
					t.Fatalf("Parameter kvl: %+v", err)
				}
				outVal, _, err := fn.FusedScaledDotProductAttention(
					qP, kP, vP, c.layout,
					&compute.ScaledDotProductAttentionConfig{
						Scale:          1.0 / math.Sqrt(float64(c.headDim)),
						QuerySeqLen:    qlP,
						KeyValueSeqLen: kvlP,
					},
				)
				if err != nil {
					t.Fatalf("FusedScaledDotProductAttention: %+v", err)
				}
				if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
					t.Fatalf("Return: %+v", err)
				}
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				qBuf, _ := b.BufferFromFlatData(0, qData, qShape)
				kBuf, _ := b.BufferFromFlatData(0, kData, kvShape)
				vBuf, _ := b.BufferFromFlatData(0, vData, kvShape)
				qlBuf, _ := b.BufferFromFlatData(0, qLenData, shapes.Make(dtypes.Int32, 1))
				kvlBuf, _ := b.BufferFromFlatData(0, kvLenData, shapes.Make(dtypes.Int32, 1))
				outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, qlBuf, kvlBuf}, []bool{true, true, true, true, true}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()
				if c.dtype == dtypes.Float32 {
					res := make([]float32, qShape.Size())
					_ = outs[0].ToFlatData(res)
					return res
				}
				raw := make([]bfloat16.BFloat16, qShape.Size())
				_ = outs[0].ToFlatData(raw)
				res := make([]float32, len(raw))
				for i, x := range raw {
					res[i] = x.Float32()
				}
				return res
			}

			got := runOn(bPar)
			want := runOn(bSeq)
			tol := 1e-4
			if c.dtype == dtypes.BFloat16 {
				tol = 1e-2
			}
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > tol {
					t.Fatalf("mismatch at %d: got=%v want=%v (diff=%v > %v)", i, got[i], want[i], math.Abs(float64(got[i]-want[i])), tol)
				}
			}
		})
	}
}

func BenchmarkSDPADecodeSplitKV(b *testing.B) {
	be, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %+v", err)
	}
	defer be.Finalize()

	for _, kvLimit := range []int{270, 1024} {
		b.Run(fmt.Sprintf("H32_KV2_D128_L%d_BSHD_F32", kvLimit), func(b *testing.B) {
			const numHeads, numKVHeads, headDim, kvCap = 32, 2, 128, 2048
			qShape := shapes.Make(dtypes.Float32, 1, 1, numHeads, headDim)
			kvShape := shapes.Make(dtypes.Float32, 1, kvCap, numKVHeads, headDim)
			lenShape := shapes.Make(dtypes.Int32, 1)

			builder := be.Builder("sdpa_split_bench")
			fn := builder.Main()
			qP, _ := fn.Parameter("q", qShape, nil)
			kP, _ := fn.Parameter("k", kvShape, nil)
			vP, _ := fn.Parameter("v", kvShape, nil)
			qlP, _ := fn.Parameter("ql", lenShape, nil)
			kvlP, _ := fn.Parameter("kvl", lenShape, nil)
			outVal, _, err := fn.FusedScaledDotProductAttention(
				qP, kP, vP, compute.AttentionAxesLayoutBSHD,
				&compute.ScaledDotProductAttentionConfig{
					Scale:          1.0 / math.Sqrt(float64(headDim)),
					QuerySeqLen:    qlP,
					KeyValueSeqLen: kvlP,
				},
			)
			if err != nil {
				b.Fatalf("FusedScaledDotProductAttention: %+v", err)
			}
			_ = fn.Return([]compute.Value{outVal}, nil)
			exec, err := builder.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			qData := make([]float32, qShape.Size())
			kData := make([]float32, kvShape.Size())
			vData := make([]float32, kvShape.Size())
			for i := range qData {
				qData[i] = float32(math.Sin(float64(i)*0.13) * 0.5)
			}
			for i := range kData {
				kData[i] = float32(math.Sin(float64(i)*0.07) * 0.5)
				vData[i] = float32(math.Cos(float64(i)*0.05) * 0.5)
			}
			qBuf, _ := be.BufferFromFlatData(0, qData, qShape)
			kBuf, _ := be.BufferFromFlatData(0, kData, kvShape)
			vBuf, _ := be.BufferFromFlatData(0, vData, kvShape)
			qlBuf, _ := be.BufferFromFlatData(0, []int32{1}, lenShape)
			kvlBuf, _ := be.BufferFromFlatData(0, []int32{int32(kvLimit)}, lenShape)
			defer qBuf.Finalize()
			defer kBuf.Finalize()
			defer vBuf.Finalize()
			defer qlBuf.Finalize()
			defer kvlBuf.Finalize()

			inputs := []compute.Buffer{qBuf, kBuf, vBuf, qlBuf, kvlBuf}
			donate := []bool{false, false, false, false, false}
			// Warmup.
			for range 5 {
				outs, err := exec.Execute(inputs, donate, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
			}
			b.ResetTimer()
			for b.Loop() {
				outs, err := exec.Execute(inputs, donate, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
			}
		})
	}
}

func TestSDPASpeculativeSparseAndGQA(t *testing.T) {
	bPar, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	defer bPar.Finalize()

	bSeq, err := gobackend.New("parallelism=1")
	if err != nil {
		t.Fatalf("gobackend.New(parallelism=1): %+v", err)
	}
	defer bSeq.Finalize()

	type tc struct {
		name       string
		numHeads   int
		numKVHeads int
		seqLen     int
		kvCap      int
		activePref int
		activeSuf  int
		layout     compute.AttentionAxesLayout
		dtype      dtypes.DType
	}
	cases := []tc{
		{"Verify_BSHD_F16_GQA16_S5", 32, 2, 5, 256, 110, 0, compute.AttentionAxesLayoutBSHD, dtypes.Float16},
		{"Verify_BHSD_F16_GQA16_S5", 32, 2, 5, 256, 110, 0, compute.AttentionAxesLayoutBHSD, dtypes.Float16},
		{"Verify_BSHD_F32_GQA16_S5", 32, 2, 5, 256, 110, 0, compute.AttentionAxesLayoutBSHD, dtypes.Float32},
		{"Draft_BSHD_F16_GQA4_Sparse", 32, 8, 5, 512, 60, 10, compute.AttentionAxesLayoutBSHD, dtypes.Float16},
		{"Draft_BHSD_F16_GQA4_Sparse", 32, 8, 5, 512, 60, 10, compute.AttentionAxesLayoutBHSD, dtypes.Float16},
		{"Draft_BSHD_F16_GQA16_Sparse", 32, 2, 5, 512, 60, 10, compute.AttentionAxesLayoutBSHD, dtypes.Float16},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			const headDim = 128
			var qShape, kvShape, maskShape shapes.Shape
			if c.layout == compute.AttentionAxesLayoutBSHD {
				qShape = shapes.Make(c.dtype, 1, c.seqLen, c.numHeads, headDim)
				kvShape = shapes.Make(c.dtype, 1, c.kvCap, c.numKVHeads, headDim)
				maskShape = shapes.Make(dtypes.Bool, 1, c.seqLen, 1, c.kvCap)
			} else {
				qShape = shapes.Make(c.dtype, 1, c.numHeads, c.seqLen, headDim)
				kvShape = shapes.Make(c.dtype, 1, c.numKVHeads, c.kvCap, headDim)
				maskShape = shapes.Make(dtypes.Bool, 1, 1, c.seqLen, c.kvCap)
			}

			makeVals := func(n int, seed float64) any {
				if c.dtype == dtypes.Float32 {
					out := make([]float32, n)
					for i := range n {
						out[i] = float32(math.Sin(seed+float64(i)*0.13) * 0.5)
					}
					return out
				}
				out := make([]float16.Float16, n)
				for i := range n {
					out[i] = float16.FromFloat32(float32(math.Sin(seed+float64(i)*0.13) * 0.5))
				}
				return out
			}

			qData := makeVals(qShape.Size(), 1.0)
			kData := makeVals(kvShape.Size(), 2.0)
			vData := makeVals(kvShape.Size(), 3.0)
			maskData := make([]bool, maskShape.Size())
			for r := range c.seqLen {
				rowOff := r * c.kvCap
				for ki := range min(c.activePref+r+1, c.kvCap) {
					maskData[rowOff+ki] = true
				}
				if c.activeSuf > 0 {
					for ki := c.kvCap - c.activeSuf; ki < c.kvCap-c.seqLen+r+1; ki++ {
						if ki >= 0 && ki < c.kvCap {
							maskData[rowOff+ki] = true
						}
					}
				}
			}

			runOn := func(b compute.Backend) []float32 {
				builder := b.Builder("sdpa_spec_test")
				fn := builder.Main()
				qP, _ := fn.Parameter("q", qShape, nil)
				kP, _ := fn.Parameter("k", kvShape, nil)
				vP, _ := fn.Parameter("v", kvShape, nil)
				mP, _ := fn.Parameter("m", maskShape, nil)
				outVal, _, err := fn.FusedScaledDotProductAttention(
					qP, kP, vP, c.layout,
					&compute.ScaledDotProductAttentionConfig{
						Scale: 1.0 / math.Sqrt(float64(headDim)),
						Mask:  mP,
					},
				)
				if err != nil {
					t.Fatalf("FusedScaledDotProductAttention: %+v", err)
				}
				_ = fn.Return([]compute.Value{outVal}, nil)
				exec, err := builder.Compile()
				if err != nil {
					t.Fatalf("Compile: %+v", err)
				}
				defer exec.Finalize()

				qBuf, _ := b.BufferFromFlatData(0, qData, qShape)
				kBuf, _ := b.BufferFromFlatData(0, kData, kvShape)
				vBuf, _ := b.BufferFromFlatData(0, vData, kvShape)
				mBuf, _ := b.BufferFromFlatData(0, maskData, maskShape)
				defer qBuf.Finalize()
				defer kBuf.Finalize()
				defer vBuf.Finalize()
				defer mBuf.Finalize()

				outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, mBuf}, []bool{false, false, false, false}, 0)
				if err != nil {
					t.Fatalf("Execute: %+v", err)
				}
				defer outs[0].Finalize()

				if c.dtype == dtypes.Float32 {
					res := make([]float32, qShape.Size())
					_ = outs[0].ToFlatData(res)
					return res
				}
				raw := make([]float16.Float16, qShape.Size())
				_ = outs[0].ToFlatData(raw)
				res := make([]float32, len(raw))
				for i, v := range raw {
					res[i] = v.Float32()
				}
				return res
			}

			got := runOn(bPar)
			want := runOn(bSeq)
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > 1e-3 {
					t.Fatalf("mismatch at %d: got=%v want=%v", i, got[i], want[i])
				}
			}
		})
	}
}

func BenchmarkSDPASpeculativeF16(b *testing.B) {
	be, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %+v", err)
	}
	defer be.Finalize()

	type benchCase struct {
		name       string
		numHeads   int
		numKVHeads int
		seqLen     int
		kvCap      int
		activePref int
		activeSuf  int
	}
	cases := []benchCase{
		{"Verify_F16_GQA16_S5_KV2048_Act250", 32, 2, 5, 2048, 250, 0},
		{"Verify_F16_GQA16_S5_KV2048_Act1024", 32, 2, 5, 2048, 1024, 0},
		{"Draft_F16_GQA4_S5_KV2058_Sparse210", 32, 8, 5, 2058, 200, 10},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			const headDim = 128
			qShape := shapes.Make(dtypes.Float16, 1, tc.seqLen, tc.numHeads, headDim)
			kvShape := shapes.Make(dtypes.Float16, 1, tc.kvCap, tc.numKVHeads, headDim)
			maskShape := shapes.Make(dtypes.Bool, 1, tc.seqLen, 1, tc.kvCap)

			builder := be.Builder("sdpa_spec_bench")
			fn := builder.Main()
			qP, _ := fn.Parameter("q", qShape, nil)
			kP, _ := fn.Parameter("k", kvShape, nil)
			vP, _ := fn.Parameter("v", kvShape, nil)
			mP, _ := fn.Parameter("m", maskShape, nil)
			outVal, _, err := fn.FusedScaledDotProductAttention(
				qP, kP, vP, compute.AttentionAxesLayoutBSHD,
				&compute.ScaledDotProductAttentionConfig{
					Scale: 1.0 / math.Sqrt(float64(headDim)),
					Mask:  mP,
				},
			)
			if err != nil {
				b.Fatalf("FusedScaledDotProductAttention: %+v", err)
			}
			_ = fn.Return([]compute.Value{outVal}, nil)
			exec, err := builder.Compile()
			if err != nil {
				b.Fatalf("Compile: %+v", err)
			}
			defer exec.Finalize()

			qData := make([]float16.Float16, qShape.Size())
			kData := make([]float16.Float16, kvShape.Size())
			vData := make([]float16.Float16, kvShape.Size())
			maskData := make([]bool, maskShape.Size())
			for i := range qData {
				qData[i] = float16.FromFloat32(float32(math.Sin(float64(i)*0.13) * 0.5))
			}
			for i := range kData {
				kData[i] = float16.FromFloat32(float32(math.Sin(float64(i)*0.07) * 0.5))
				vData[i] = float16.FromFloat32(float32(math.Cos(float64(i)*0.05) * 0.5))
			}
			for r := range tc.seqLen {
				rowOff := r * tc.kvCap
				prefEnd := min(tc.activePref+r+1, tc.kvCap)
				for ki := range prefEnd {
					maskData[rowOff+ki] = true
				}
				if tc.activeSuf > 0 {
					for ki := tc.kvCap - tc.activeSuf; ki < tc.kvCap-tc.seqLen+r+1; ki++ {
						if ki >= 0 && ki < tc.kvCap {
							maskData[rowOff+ki] = true
						}
					}
				}
			}
			qBuf, _ := be.BufferFromFlatData(0, qData, qShape)
			kBuf, _ := be.BufferFromFlatData(0, kData, kvShape)
			vBuf, _ := be.BufferFromFlatData(0, vData, kvShape)
			mBuf, _ := be.BufferFromFlatData(0, maskData, maskShape)
			defer qBuf.Finalize()
			defer kBuf.Finalize()
			defer vBuf.Finalize()
			defer mBuf.Finalize()

			inputs := []compute.Buffer{qBuf, kBuf, vBuf, mBuf}
			donate := []bool{false, false, false, false}
			for range 5 {
				outs, err := exec.Execute(inputs, donate, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
			}
			b.ResetTimer()
			for b.Loop() {
				outs, err := exec.Execute(inputs, donate, 0)
				if err != nil {
					b.Fatalf("Execute: %+v", err)
				}
				outs[0].Finalize()
			}
		})
	}
}
