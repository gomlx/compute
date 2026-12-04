// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
	_ "github.com/gomlx/compute/internal/gobackend/dot/matmul"
	_ "github.com/gomlx/compute/internal/gobackend/dot/matmul/avx2"
	_ "github.com/gomlx/compute/internal/gobackend/dot/matmul/avx512"
	_ "github.com/gomlx/compute/internal/gobackend/dot/matmul/neon"
	"github.com/gomlx/compute/shapes"
)

// TestLinearAttentionChunkedVsRecurrent verifies numerical equivalence between the chunkwise
// matmul-backed path and the column-tiled recurrent path across sequence lengths (single-chunk,
// multi-chunk, multi-seqBlock), GVA head ratios, layouts, extreme decays, and dtypes.
func TestLinearAttentionChunkedVsRecurrent(t *testing.T) {
	bRaw, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %+v", err)
	}
	b := bRaw.(*gobackend.Backend)
	defer b.Finalize()

	type tc struct {
		name             string
		batch, seq       int
		numKHeads        int
		numVHeads        int
		headKDim         int
		headVDim         int
		layout           compute.AttentionAxesLayout
		dtype            dtypes.DType
		hasDecay         bool
		extremeNegDecay  bool
		positiveDecay    bool
		hasBeta          bool
		hasInitState     bool
		returnFinalState bool
		tiledKVHeads     bool
		useQKL2Norm      bool
	}

	cases := []tc{
		// Single chunk without state (S <= 128, skips state matmuls)
		{"SingleChunk_S16_GatedDelta_F32", 1, 16, 2, 4, 32, 32, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, true, false, false, false, true},
		{"SingleChunk_S70_Qwen35_Tiled_F32", 1, 70, 2, 4, 64, 64, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, true, false, false, true, true},
		{"SingleChunk_S70_Qwen35_BF16", 1, 70, 2, 4, 64, 64, compute.AttentionAxesLayoutBSHD, dtypes.BFloat16, true, false, false, true, false, false, false, true},
		{"SingleChunk_S96_BHSD_Simple_F32", 2, 96, 2, 2, 48, 36, compute.AttentionAxesLayoutBHSD, dtypes.Float32, false, false, false, false, false, false, false, false},
		// Multi-chunk with and without initial/final state
		{"MultiChunk_S140_WithInitAndFinal_F32", 1, 140, 2, 4, 32, 40, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, true, true, true, false, true},
		{"MultiChunk_S150_HighHeadRepeat_F32", 1, 150, 1, 6, 32, 32, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, true, false, true, true, true},
		{"MultiChunk_S270_MultiSeqBlock_F32", 1, 270, 1, 2, 24, 24, compute.AttentionAxesLayoutBHSD, dtypes.Float32, true, false, false, true, true, true, false, true},
		{"MultiChunk_S130_DeltaNoDecay_F32", 1, 130, 2, 2, 32, 32, compute.AttentionAxesLayoutBSHD, dtypes.Float32, false, false, false, true, true, true, false, true},
		{"MultiChunk_S130_Mamba2NoBeta_F32", 1, 130, 2, 4, 32, 32, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, false, true, true, false, false},
		// Extreme decay regimes (minG < -40 overflow-free path, and positive decay fallback)
		{"ExtremeNegDecay_S80_F32", 1, 80, 1, 2, 32, 32, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, true, false, true, true, true, false, true},
		{"PositiveDecayFallback_S40_F32", 1, 40, 1, 2, 16, 16, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, true, true, true, true, false, true},
		// Odd non-SIMD-aligned head dimensions
		{"OddDims_S45_Dk19_Dv29_F32", 1, 45, 2, 4, 19, 29, compute.AttentionAxesLayoutBSHD, dtypes.Float32, true, false, false, true, true, true, false, true},
	}

	rng := rand.New(rand.NewPCG(42, 1001))
	randF32 := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}

	makeBuf := func(sh shapes.Shape, data []float32) *gobackend.Buffer {
		buf, err := b.GetBuffer(sh)
		if err != nil {
			t.Fatalf("GetBuffer: %+v", err)
		}
		switch sh.DType {
		case dtypes.Float32:
			copy(buf.Flat.([]float32), data)
		case dtypes.BFloat16:
			dst := buf.Flat.([]bfloat16.BFloat16)
			for i, v := range data {
				dst[i] = bfloat16.FromFloat32(v)
			}
		}
		return buf
	}

	toF32 := func(buf *gobackend.Buffer) []float32 {
		switch buf.RawShape.DType {
		case dtypes.Float32:
			out := make([]float32, len(buf.Flat.([]float32)))
			copy(out, buf.Flat.([]float32))
			return out
		case dtypes.BFloat16:
			src := buf.Flat.([]bfloat16.BFloat16)
			out := make([]float32, len(src))
			for i, v := range src {
				out[i] = v.Float32()
			}
			return out
		}
		return nil
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			isBSHD := c.layout == compute.AttentionAxesLayoutBSHD
			var qShape, vShape, gbShape shapes.Shape
			if isBSHD {
				qShape = shapes.Make(c.dtype, c.batch, c.seq, c.numKHeads, c.headKDim)
				vShape = shapes.Make(c.dtype, c.batch, c.seq, c.numVHeads, c.headVDim)
				gbShape = shapes.Make(dtypes.Float32, c.batch, c.seq, c.numVHeads)
			} else {
				qShape = shapes.Make(c.dtype, c.batch, c.numKHeads, c.seq, c.headKDim)
				vShape = shapes.Make(c.dtype, c.batch, c.numVHeads, c.seq, c.headVDim)
				gbShape = shapes.Make(dtypes.Float32, c.batch, c.numVHeads, c.seq)
			}

			qBuf := makeBuf(qShape, randF32(qShape.Size(), 0.5))
			kBuf := makeBuf(qShape, randF32(qShape.Size(), 0.5))
			vBuf := makeBuf(vShape, randF32(vShape.Size(), 0.5))
			defer b.PutBuffer(qBuf)
			defer b.PutBuffer(kBuf)
			defer b.PutBuffer(vBuf)

			var gBuf, betaBuf, initStateBuf *gobackend.Buffer
			if c.hasDecay {
				gVals := randF32(gbShape.Size(), 1.0)
				for i, x := range gVals {
					switch {
					case c.extremeNegDecay:
						gVals[i] = float32(-1.5 - math.Abs(float64(x)))
					case c.positiveDecay:
						gVals[i] = 1.5
					default:
						gVals[i] = -0.05 - 0.15*float32(math.Abs(float64(x)))
					}
				}
				gBuf = makeBuf(gbShape, gVals)
				defer b.PutBuffer(gBuf)
			}
			if c.hasBeta {
				bVals := randF32(gbShape.Size(), 0.4)
				for i, x := range bVals {
					bVals[i] = 0.5 + x
				}
				betaBuf = makeBuf(gbShape, bVals)
				defer b.PutBuffer(betaBuf)
			}
			if c.hasInitState {
				sShape := shapes.Make(dtypes.Float32, c.batch, c.numVHeads, c.headKDim, c.headVDim)
				initStateBuf = makeBuf(sShape, randF32(sShape.Size(), 0.3))
				defer b.PutBuffer(initStateBuf)
			}

			data := &nodeFusedLinearAttention{
				axesLayout:       c.layout,
				useQKL2Norm:      c.useQKL2Norm,
				tiledKVHeads:     c.tiledKVHeads,
				returnFinalState: c.returnFinalState,
			}
			scaleF32 := float32(1.0 / math.Sqrt(float64(c.headKDim)))
			headRepeat := c.numVHeads / c.numKHeads
			totalKGroups := c.batch * c.numKHeads
			totalHeads := c.batch * c.numVHeads

			outChunk, _ := b.GetBuffer(vShape)
			outRec, _ := b.GetBuffer(vShape)
			defer b.PutBuffer(outChunk)
			defer b.PutBuffer(outRec)

			var stChunk, stRec *gobackend.Buffer
			if c.returnFinalState {
				sShape := shapes.Make(dtypes.Float32, c.batch, c.numVHeads, c.headKDim, c.headVDim)
				stChunk, _ = b.GetBuffer(sShape)
				stRec, _ = b.GetBuffer(sShape)
				defer b.PutBuffer(stChunk)
				defer b.PutBuffer(stRec)
			}

			ok := execFusedLinearAttentionChunkedF32(
				b, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outChunk, stChunk,
				c.batch, c.seq, c.numKHeads, c.numVHeads, c.headKDim, c.headVDim, headRepeat,
				totalKGroups, totalHeads, 1, isBSHD, c.hasBeta, true, scaleF32,
			)
			if !ok {
				t.Fatalf("execFusedLinearAttentionChunkedF32 returned false")
			}

			execFusedLinearAttentionF32(
				b, data, qBuf, kBuf, vBuf, gBuf, betaBuf, initStateBuf, outRec, stRec,
				c.batch, c.seq, c.numKHeads, c.numVHeads, c.headKDim, c.headVDim, headRepeat,
				totalKGroups, totalHeads, 1, isBSHD, c.hasBeta, true, scaleF32,
			)

			tol := 2e-4
			if c.dtype == dtypes.BFloat16 {
				tol = 2e-2
			}
			if c.positiveDecay {
				tol = 1e-2
			}
			gotOut := toF32(outChunk)
			wantOut := toF32(outRec)
			maxDiff := 0.0
			for i := range wantOut {
				d := math.Abs(float64(gotOut[i] - wantOut[i]))
				denom := math.Max(1.0, math.Abs(float64(wantOut[i])))
				if d/denom > maxDiff {
					maxDiff = d / denom
				}
			}
			if maxDiff > tol {
				t.Errorf("output max relative diff %g > tol %g", maxDiff, tol)
			}
			if c.returnFinalState {
				gotSt := toF32(stChunk)
				wantSt := toF32(stRec)
				maxStDiff := 0.0
				for i := range wantSt {
					d := math.Abs(float64(gotSt[i] - wantSt[i]))
					denom := math.Max(1.0, math.Abs(float64(wantSt[i])))
					if d/denom > maxStDiff {
						maxStDiff = d / denom
					}
				}
				if maxStDiff > tol {
					t.Errorf("finalState max relative diff %g > tol %g", maxStDiff, tol)
				}
			}
		})
	}
}

// BenchmarkLinearAttentionChunkedVsRecurrent directly compares the chunkwise matmul path
// against the column-tiled recurrent path at various sequence lengths.
func BenchmarkLinearAttentionChunkedVsRecurrent(b *testing.B) {
	bRaw, err := gobackend.New("parallelism=1")
	if err != nil {
		b.Fatalf("gobackend.New: %+v", err)
	}
	backend := bRaw.(*gobackend.Backend)
	defer backend.Finalize()

	rng := rand.New(rand.NewPCG(7, 9))
	randF32 := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}

	for _, seq := range []int{8, 16, 32, 64, 70, 128, 256} {
		for _, withState := range []bool{false, true} {
			const (
				batch     = 1
				numKHeads = 16
				numVHeads = 32
				headKDim  = 128
				headVDim  = 128
			)
			qShape := shapes.Make(dtypes.Float32, batch, seq, numKHeads, headKDim)
			vShape := shapes.Make(dtypes.Float32, batch, seq, numVHeads, headVDim)
			gbShape := shapes.Make(dtypes.Float32, batch, seq, numVHeads)

			qBuf, _ := backend.GetBuffer(qShape)
			kBuf, _ := backend.GetBuffer(qShape)
			vBuf, _ := backend.GetBuffer(vShape)
			gBuf, _ := backend.GetBuffer(gbShape)
			betaBuf, _ := backend.GetBuffer(gbShape)
			outBuf, _ := backend.GetBuffer(vShape)
			copy(qBuf.Flat.([]float32), randF32(qShape.Size(), 0.5))
			copy(kBuf.Flat.([]float32), randF32(qShape.Size(), 0.5))
			copy(vBuf.Flat.([]float32), randF32(vShape.Size(), 0.5))
			gVals := randF32(gbShape.Size(), 0.1)
			for i, x := range gVals {
				gVals[i] = -0.05 - float32(math.Abs(float64(x)))
			}
			copy(gBuf.Flat.([]float32), gVals)
			bVals := randF32(gbShape.Size(), 0.3)
			for i, x := range bVals {
				bVals[i] = 0.5 + x
			}
			copy(betaBuf.Flat.([]float32), bVals)

			var stateBuf *gobackend.Buffer
			if withState {
				stateBuf, _ = backend.GetBuffer(shapes.Make(dtypes.Float32, batch, numVHeads, headKDim, headVDim))
			}

			data := &nodeFusedLinearAttention{
				axesLayout:       compute.AttentionAxesLayoutBSHD,
				useQKL2Norm:      true,
				returnFinalState: withState,
			}
			scaleF32 := float32(1.0 / math.Sqrt(float64(headKDim)))
			tag := fmt.Sprintf("S%d_State%v", seq, withState)

			b.Run(tag+"/ChunkedMatmul", func(b *testing.B) {
				for b.Loop() {
					execFusedLinearAttentionChunkedF32(
						backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, nil, outBuf, stateBuf,
						batch, seq, numKHeads, numVHeads, headKDim, headVDim, 2,
						numKHeads, numVHeads, 1, true, true, true, scaleF32,
					)
				}
			})
			b.Run(tag+"/RecurrentSIMD", func(b *testing.B) {
				for b.Loop() {
					execFusedLinearAttentionF32(
						backend, data, qBuf, kBuf, vBuf, gBuf, betaBuf, nil, outBuf, stateBuf,
						batch, seq, numKHeads, numVHeads, headKDim, headVDim, 2,
						numKHeads, numVHeads, 1, true, true, true, scaleF32,
					)
				}
			})

			backend.PutBuffer(qBuf)
			backend.PutBuffer(kBuf)
			backend.PutBuffer(vBuf)
			backend.PutBuffer(gBuf)
			backend.PutBuffer(betaBuf)
			backend.PutBuffer(outBuf)
			if stateBuf != nil {
				backend.PutBuffer(stateBuf)
			}
		}
	}
}
