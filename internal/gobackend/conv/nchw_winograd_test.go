// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package conv

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gomlx/compute/internal/gobackend"
)

func conv3x3NCHWRef(
	in, ker []float32,
	B, inC, inH, inW, outC, outH, outW, padTop, padLeft int,
) []float32 {
	out := make([]float32, B*outC*outH*outW)
	for b := range B {
		for oc := range outC {
			for oy := range outH {
				for ox := range outW {
					var sum float64
					for ic := range inC {
						inBase := (b*inC + ic) * inH * inW
						kBase := (oc*inC + ic) * 9
						for ky := range 3 {
							iy := oy - padTop + ky
							if iy < 0 || iy >= inH {
								continue
							}
							for kx := range 3 {
								ix := ox - padLeft + kx
								if ix < 0 || ix >= inW {
									continue
								}
								sum += float64(in[inBase+iy*inW+ix]) * float64(ker[kBase+ky*3+kx])
							}
						}
					}
					out[((b*outC+oc)*outH+oy)*outW+ox] = float32(sum)
				}
			}
		}
	}
	return out
}

func TestWinograd3x3NCHWMatchesReference(t *testing.T) {
	bIface, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer bIface.Finalize()
	b := bIface.(*gobackend.Backend)

	cases := []struct {
		name                           string
		B, inC, inH, inW, outC         int
		padTop, padBottom, padL, padR  int
	}{
		{"HGNet_Even_36x36_pad1", 4, 24, 36, 36, 32, 1, 1, 1, 1},
		{"HGNet_Even_72x72_pad1", 2, 20, 72, 72, 24, 1, 1, 1, 1},
		{"Odd_37x41_pad1", 2, 16, 37, 41, 16, 1, 1, 1, 1},
		{"Odd_19x17_noPad", 2, 16, 19, 17, 20, 0, 0, 0, 0},
		{"AsymPad_25x35", 2, 16, 25, 35, 18, 0, 2, 2, 0},
		{"Small_7x7_pad1", 3, 16, 7, 7, 16, 1, 1, 1, 1},
		{"LargeSingleImage_ChunkedRows", 1, 16, 224, 224, 16, 1, 1, 1, 1},
	}

	rng := rand.New(rand.NewPCG(42, 99))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			outH := tc.inH + tc.padTop + tc.padBottom - 2
			outW := tc.inW + tc.padL + tc.padR - 2
			inData := make([]float32, tc.B*tc.inC*tc.inH*tc.inW)
			for i := range inData {
				inData[i] = (rng.Float32() - 0.5) * 2
			}
			kerData := make([]float32, tc.outC*tc.inC*9)
			for i := range kerData {
				kerData[i] = (rng.Float32() - 0.5) * 0.5
			}
			got := make([]float32, tc.B*tc.outC*outH*outW)
			if err := execConvNCHWWinograd3x3(
				b, inData, kerData, got,
				tc.B, tc.inC, tc.inH, tc.inW, tc.outC, outH, outW, tc.padTop, tc.padL, nil,
			); err != nil {
				t.Fatalf("execConvNCHWWinograd3x3 failed: %+v", err)
			}

			// For the huge 224x224 case, spot-check rows via direct reference on a subset of outputs
			// to keep the test fast under -race.
			if tc.inH == 224 {
				for _, oc := range []int{0, 7, 15} {
					for _, oy := range []int{0, 1, 111, 112, 222, 223} {
						for _, ox := range []int{0, 1, 15, 33, 222, 223} {
							var sum float64
							for ic := range tc.inC {
								inBase := ic * tc.inH * tc.inW
								kBase := (oc*tc.inC + ic) * 9
								for ky := range 3 {
									iy := oy - tc.padTop + ky
									if iy < 0 || iy >= tc.inH {
										continue
									}
									for kx := range 3 {
										ix := ox - tc.padL + kx
										if ix < 0 || ix >= tc.inW {
											continue
										}
										sum += float64(inData[inBase+iy*tc.inW+ix]) * float64(kerData[kBase+ky*3+kx])
									}
								}
							}
							g := got[(oc*outH+oy)*outW+ox]
							if diff := math.Abs(float64(g) - sum); diff > 1e-4 {
								t.Fatalf("oc=%d oy=%d ox=%d: got %v, want %v (diff=%v)", oc, oy, ox, g, sum, diff)
							}
						}
					}
				}
				return
			}

			want := conv3x3NCHWRef(inData, kerData, tc.B, tc.inC, tc.inH, tc.inW, tc.outC, outH, outW, tc.padTop, tc.padL)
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
			t.Logf("%s: maxDiff=%.2e", tc.name, maxDiff)
		})
	}
}
