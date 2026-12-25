// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"math"
	"testing"

	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/internal/gobackend"
)

func sdpaReferenceF64(
	q, k, v []bfloat16.BFloat16,
	qOff, kvOff, qSeqStride, kvSeqStride, qGroupStride int,
	addMask []float32, boolMask []bool, maskGroupStride, maskSeqStride int,
	addBias []float32, biasGroupStride, biasSeqStride int,
	groupSize, qStart, qEnd, kvLen, headDim int,
	scale float32, causal bool,
	qLimit, kvLimit int,
) []float64 {
	out := make([]float64, len(q))
	kvLim := min(kvLen, kvLimit)
	qValidEnd := min(qEnd, qLimit)

	for g := range groupSize {
		gQOff := qOff + g*qGroupStride
		gMOff := g * maskGroupStride
		gBOff := g * biasGroupStride
		for qi := qStart; qi < qValidEnd; qi++ {
			qBase := gQOff + qi*qSeqStride
			rowKV := kvLim
			if causal && qi+1 < rowKV {
				rowKV = qi + 1
			}
			scores := make([]float64, rowKV)
			maxS := math.Inf(-1)
			for ki := range rowKV {
				if len(boolMask) > 0 && !boolMask[gMOff+qi*maskSeqStride+ki] {
					scores[ki] = math.Inf(-1)
					continue
				}
				var dot float64
				kBase := kvOff + ki*kvSeqStride
				for d := range headDim {
					dot += float64(q[qBase+d].Float32()) * float64(k[kBase+d].Float32())
				}
				s := dot * float64(scale)
				if len(addMask) > 0 {
					s += float64(addMask[gMOff+qi*maskSeqStride+ki])
				}
				if len(addBias) > 0 {
					s += float64(addBias[gBOff+qi*biasSeqStride+ki])
				}
				scores[ki] = s
				if s > maxS {
					maxS = s
				}
			}
			if math.IsInf(maxS, -1) {
				continue
			}
			var sumExp float64
			for ki := range rowKV {
				if math.IsInf(scores[ki], -1) {
					scores[ki] = 0
				} else {
					e := math.Exp(scores[ki] - maxS)
					scores[ki] = e
					sumExp += e
				}
			}
			if sumExp == 0 {
				continue
			}
			for ki := range rowKV {
				w := scores[ki] / sumExp
				if w == 0 {
					continue
				}
				vBase := kvOff + ki*kvSeqStride
				for d := range headDim {
					out[qBase+d] += w * float64(v[vBase+d].Float32())
				}
			}
		}
	}
	return out
}

func TestDispatchSDPABFloat16AVX512_Comprehensive(t *testing.T) {
	if !gobackend.IsAVX512BF16Allowed {
		t.Skip("AVX-512 BF16 is not supported or allowed on this host")
	}

	type testCase struct {
		name      string
		groupSize int
		seqLen    int
		kvLen     int
		headDim   int
		bshd      bool
		causal    bool
		maskMode  int // 0=none, 1=addMask+bias, 2=slidingWindowBool, 3=allFalseRowBool
	}
	cases := []testCase{
		{"D32_S1_KV1_G1", 1, 1, 1, 32, false, false, 0},
		{"D32_S2_KV3_G1_Causal", 1, 2, 3, 32, false, true, 0},
		{"D64_S3_KV5_G4_BSHD", 4, 3, 5, 64, true, false, 0},
		{"D64_S5_KV17_G4_AddMaskBias", 4, 5, 17, 64, false, true, 1},
		{"D128_S9_KV33_G2_SlidingBool", 2, 9, 33, 128, true, false, 2},
		{"D256_S1_KV65_G8_GQADecode", 8, 1, 65, 256, true, false, 0},
		{"D256_S11_KV129_G2_SlidingBool", 2, 11, 129, 256, true, false, 2},
		{"D512_S7_KV67_G1_Causal", 1, 7, 67, 512, false, true, 0},
		{"D64_S5_KV19_G1_AllFalseRow", 1, 5, 19, 64, false, false, 3},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var qSeqStride, kvSeqStride, qGroupStride int
			var qTotal, kvTotal int
			if tc.bshd {
				qSeqStride = tc.groupSize * tc.headDim
				qGroupStride = tc.headDim
				kvSeqStride = tc.headDim
				qTotal = tc.seqLen * qSeqStride
				kvTotal = tc.kvLen * kvSeqStride
			} else {
				qSeqStride = tc.headDim
				qGroupStride = tc.seqLen * tc.headDim
				kvSeqStride = tc.headDim
				qTotal = tc.groupSize * qGroupStride
				kvTotal = tc.kvLen * kvSeqStride
			}

			q := make([]bfloat16.BFloat16, qTotal)
			k := make([]bfloat16.BFloat16, kvTotal)
			v := make([]bfloat16.BFloat16, kvTotal)
			for i := range q {
				q[i] = bfloat16.FromFloat32(float32((i*7)%19-9) * 0.1)
			}
			for i := range k {
				k[i] = bfloat16.FromFloat32(float32((i*11)%17-8) * 0.1)
			}
			for i := range v {
				v[i] = bfloat16.FromFloat32(float32((i*13)%23-11) * 0.15)
			}

			var addMask, addBias []float32
			var boolMask []bool
			maskSeqStride := 0
			biasSeqStride := 0
			switch tc.maskMode {
			case 1:
				addMask = make([]float32, tc.seqLen*tc.kvLen)
				addBias = make([]float32, tc.seqLen*tc.kvLen)
				maskSeqStride = tc.kvLen
				biasSeqStride = tc.kvLen
				for qi := range tc.seqLen {
					for ki := range tc.kvLen {
						if ki%7 == 6 {
							addMask[qi*tc.kvLen+ki] = float32(math.Inf(-1))
						}
						addBias[qi*tc.kvLen+ki] = float32((qi+ki)%5-2) * 0.05
					}
				}
			case 2:
				// Sliding window boolean mask: attends only to [max(0, qi-12), min(kvLen, qi+20)]
				// with leading and trailing false spans.
				boolMask = make([]bool, tc.seqLen*tc.kvLen)
				maskSeqStride = tc.kvLen
				for qi := range tc.seqLen {
					lo := qi * 6
					hi := min(tc.kvLen, lo+21)
					for ki := lo; ki < hi; ki++ {
						boolMask[qi*tc.kvLen+ki] = true
					}
				}
			case 3:
				boolMask = make([]bool, tc.seqLen*tc.kvLen)
				maskSeqStride = tc.kvLen
				for qi := range tc.seqLen {
					if qi == 2 {
						continue // all-false row -> output must be 0
					}
					for ki := 3; ki < tc.kvLen-2; ki++ {
						boolMask[qi*tc.kvLen+ki] = true
					}
				}
			}

			scale := float32(1.0 / math.Sqrt(float64(tc.headDim)))
			got := make([]bfloat16.BFloat16, qTotal)
			scratch := make([]float32, max(6*((tc.kvLen+31)&^15), 192))

			ok := DispatchSDPABFloat16AVX512(
				q, k, v, got,
				0, 0, qSeqStride, kvSeqStride, qGroupStride,
				addMask, boolMask, 0,
				addBias, 0,
				scratch,
				tc.groupSize, 0, tc.seqLen, tc.kvLen, tc.headDim,
				scale, tc.causal,
				tc.seqLen, tc.kvLen,
			)
			if !ok {
				t.Fatalf("DispatchSDPABFloat16AVX512 returned false")
			}

			want := sdpaReferenceF64(
				q, k, v,
				0, 0, qSeqStride, kvSeqStride, qGroupStride,
				addMask, boolMask, 0, maskSeqStride,
				addBias, 0, biasSeqStride,
				tc.groupSize, 0, tc.seqLen, tc.kvLen, tc.headDim,
				scale, tc.causal,
				tc.seqLen, tc.kvLen,
			)

			const tol = 2e-2
			for i := range want {
				g := float64(got[i].Float32())
				diff := math.Abs(g - want[i])
				if diff > tol {
					t.Fatalf("idx %d: got=%v, want=%v (diff=%v > tol=%v)", i, g, want[i], diff, tol)
				}
			}
		})
	}
}

func TestDispatchRMSNormBFloat16RowsAVX512BF16(t *testing.T) {
	if !gobackend.IsAVX512BF16Allowed {
		t.Skip("AVX-512 BF16 is not supported or allowed on this host")
	}

	for _, normSize := range []int{32, 64, 96, 128, 256, 1536} {
		for _, withScale := range []bool{false, true} {
			numRows := 7
			in := make([]bfloat16.BFloat16, numRows*normSize)
			out := make([]bfloat16.BFloat16, numRows*normSize)
			for i := range in {
				in[i] = bfloat16.FromFloat32(float32((i*13)%29-14) * 0.25)
			}
			var scale []float32
			if withScale {
				scale = make([]float32, normSize)
				for i := range scale {
					scale[i] = 0.75 + float32(i%11)*0.1
				}
			}
			eps := 1e-6
			ok := DispatchRMSNormBFloat16RowsAVX512BF16(in, out, scale, numRows, normSize, eps)
			if !ok {
				t.Fatalf("normSize=%d withScale=%v: returned false", normSize, withScale)
			}
			for r := range numRows {
				var sumSq float64
				for c := range normSize {
					v := float64(in[r*normSize+c].Float32())
					sumSq += v * v
				}
				invRMS := 1.0 / math.Sqrt(sumSq/float64(normSize)+eps)
				for c := range normSize {
					want := float64(in[r*normSize+c].Float32()) * invRMS
					if withScale {
						want *= float64(scale[c])
					}
					got := float64(out[r*normSize+c].Float32())
					if math.Abs(got-want) > 2e-2 {
						t.Fatalf("normSize=%d withScale=%v row=%d col=%d: got=%v want=%v",
							normSize, withScale, r, c, got, want)
					}
				}
			}
		}
	}
}
