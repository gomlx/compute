package fusedops

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestOnlyNegativeInfinityMaskCanTrim(t *testing.T) {
	cases := []struct {
		mask []float32
		want int
	}{
		{[]float32{0, -10000}, 2}, {[]float32{0, -1e20}, 2},
		{[]float32{0, float32(math.Inf(-1))}, 1},
		{[]float32{-10000, -10000}, 2}, {[]float32{0, 0}, 2},
	}
	for _, tc := range cases {
		_, n := sdpaTrimAdditiveKeyMaskFloat(tc.mask, 2)
		if n != tc.want {
			t.Errorf("mask %v: limit=%d want=%d", tc.mask, n, tc.want)
		}
	}
}

// TestSDPAHalfActivePrefixBHSDMask verifies that BHSD Float16 SDPA with a boolean mask
// covering only an active prefix (e.g. past_present_share_buffer KV cache) trims and converts
// only active KV slots, never touching masked-out tail slots (even when poisoned with NaN).
func TestSDPAHalfActivePrefixBHSDMask(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New: %v", err)
	}
	defer b.Finalize()

	for _, tc := range []struct {
		name      string
		seqLen    int
		kvCap     int
		activeKV  int
		numHeads  int
		numKVHead int
		headDim   int
	}{
		{"LocalKV_ShortPrompt", 12, 128, 12, 8, 2, 64},
		{"GlobalKV_LongPrompt", 300, 512, 300, 4, 2, 128},
	} {
		t.Run(tc.name, func(t *testing.T) {
			builder := b.Builder(tc.name)
			fn := builder.Main()
			qParam, _ := fn.Parameter("q", shapes.Make(dtypes.Float16, 1, tc.numHeads, tc.seqLen, tc.headDim), nil)
			kParam, _ := fn.Parameter("k", shapes.Make(dtypes.Float16, 1, tc.numKVHead, tc.kvCap, tc.headDim), nil)
			vParam, _ := fn.Parameter("v", shapes.Make(dtypes.Float16, 1, tc.numKVHead, tc.kvCap, tc.headDim), nil)
			mParam, _ := fn.Parameter("m", shapes.Make(dtypes.Bool, 1, 1, tc.seqLen, tc.kvCap), nil)

			out, _, err := fn.FusedScaledDotProductAttention(
				qParam, kParam, vParam, compute.AttentionAxesLayoutBHSD,
				&compute.ScaledDotProductAttentionConfig{
					Mask:  mParam,
					Scale: 1.0 / math.Sqrt(float64(tc.headDim)),
				},
			)
			if err != nil {
				t.Fatal(err)
			}
			_ = fn.Return([]compute.Value{out}, nil)
			exec, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			qData := make([]float16.Float16, tc.numHeads*tc.seqLen*tc.headDim)
			for i := range qData {
				qData[i] = float16.FromFloat32(float32((i%13)-6) * 0.05)
			}
			kData := make([]float16.Float16, tc.numKVHead*tc.kvCap*tc.headDim)
			vData := make([]float16.Float16, tc.numKVHead*tc.kvCap*tc.headDim)
			nanF16 := float16.FromFloat32(float32(math.NaN()))
			for h := range tc.numKVHead {
				for s := range tc.kvCap {
					for d := range tc.headDim {
						idx := (h*tc.kvCap+s)*tc.headDim + d
						if s < tc.activeKV {
							kData[idx] = float16.FromFloat32(float32(((h+s+d)%11)-5) * 0.05)
							vData[idx] = float16.FromFloat32(float32(((h*3+s+d)%9)-4) * 0.1)
						} else {
							// Poison inactive KV tail with NaN to ensure inactive slots are never used.
							kData[idx] = nanF16
							vData[idx] = nanF16
						}
					}
				}
			}
			mData := make([]bool, tc.seqLen*tc.kvCap)
			for r := range tc.seqLen {
				for c := range tc.kvCap {
					mData[r*tc.kvCap+c] = c <= r && c < tc.activeKV
				}
			}

			qBuf, _ := b.BufferFromFlatData(0, qData, shapes.Make(dtypes.Float16, 1, tc.numHeads, tc.seqLen, tc.headDim))
			kBuf, _ := b.BufferFromFlatData(0, kData, shapes.Make(dtypes.Float16, 1, tc.numKVHead, tc.kvCap, tc.headDim))
			vBuf, _ := b.BufferFromFlatData(0, vData, shapes.Make(dtypes.Float16, 1, tc.numKVHead, tc.kvCap, tc.headDim))
			mBuf, _ := b.BufferFromFlatData(0, mData, shapes.Make(dtypes.Bool, 1, 1, tc.seqLen, tc.kvCap))
			defer qBuf.Finalize()
			defer kBuf.Finalize()
			defer vBuf.Finalize()
			defer mBuf.Finalize()

			outs, err := exec.Execute([]compute.Buffer{qBuf, kBuf, vBuf, mBuf}, []bool{false, false, false, false}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer outs[0].Finalize()
			got := make([]float16.Float16, len(qData))
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				if math.IsNaN(float64(v.Float32())) || math.IsInf(float64(v.Float32()), 0) {
					t.Fatalf("output[%d] is non-finite (%v); poisoned KV tail leaked!", i, v.Float32())
				}
			}
		})
	}
}
