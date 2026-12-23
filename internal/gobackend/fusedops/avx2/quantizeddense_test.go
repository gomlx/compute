// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/fusedops"
)

func TestQuantizedPanelGEMMAVX2_NarrowAndWideSaturation(t *testing.T) {
	if !gobackend.IsAVX2Allowed {
		t.Skip("AVX2 is not supported or allowed on this machine")
	}

	// 1. Test extreme 8-bit saturation corner case: uw = 255 * qx = -128 across all 4 bytes!
	// Naive VPMADDUBSW would saturate 255 * -128 * 2 = -65280 to -32768; our wide split must be exact!
	{
		const M, N, numSubBlocks, quads = 5, 19, 2, 4
		kPadded := numSubBlocks * quads * 4
		qx := make([]int8, M*kPadded)
		for i := range qx {
			qx[i] = -128
		}
		dxPairs := make([]float32, M*numSubBlocks*2)
		for i := range M * numSubBlocks {
			dxPairs[2*i] = 0.01
			dxPairs[2*i+1] = 0.01 * float32(-128*16)
		}

		numStrips := (N + 15) / 16
		subBlkBytes := gobackend.QuantizedPanelStripSubBlockBytes(quads)
		stripBytes := numSubBlocks * subBlkBytes
		panel := make([]uint8, numStrips*stripBytes)
		for s := range numStrips {
			validC := min(16, N-s*16)
			strip := panel[s*stripBytes : (s+1)*stripBytes]
			for b := range numSubBlocks {
				sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
				for q := range quads {
					for c := range validC {
						off := q*64 + 4*c
						sb[off+0] = 255
						sb[off+1] = 255
						sb[off+2] = 255
						sb[off+3] = 255
					}
				}
				for c := range validC {
					dw := float32(0.05) * float32(c+1)
					mw := float32(-6.4)
					binary.LittleEndian.PutUint32(sb[quads*64+4*c:], math.Float32bits(dw))
					binary.LittleEndian.PutUint32(sb[quads*64+64+4*c:], math.Float32bits(mw))
				}
			}
		}

		got := make([]float32, M*N)
		want := make([]float32, M*N)
		cfgGot := gobackend.QuantizedPanelGEMMConfig{
			Qx: qx, DxPairs: dxPairs, Panel: panel, Out: got,
			M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
			NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads, WideUnsigned: true,
		}
		cfgWant := cfgGot
		cfgWant.Out = want

		DispatchQuantizedPanelGEMMAVX2(&cfgGot)
		gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-3 {
				t.Fatalf("saturation test mismatch at %d: got %v, want %v", i, got[i], want[i])
			}
		}
	}

	// 2. Test both narrow (uw <= 63) and wide (uw <= 255) across odd M and N shapes.
	for _, wide := range []bool{false, true} {
		for _, M := range []int{1, 2, 3, 7} {
			for _, N := range []int{1, 15, 16, 17, 33} {
				const numSubBlocks, quads = 3, 8
				kPadded := numSubBlocks * quads * 4
				qx := make([]int8, M*kPadded)
				for i := range qx {
					qx[i] = int8((i*11)%255 - 127)
				}
				dxPairs := make([]float32, M*numSubBlocks*2)
				for i := range M * numSubBlocks {
					dx := float32((i%5)+1) * 0.02
					m := i / numSubBlocks
					b := i % numSubBlocks
					var sumQ int32
					for k := range quads * 4 {
						sumQ += int32(qx[m*kPadded+b*quads*4+k])
					}
					dxPairs[2*i] = dx
					dxPairs[2*i+1] = dx * float32(sumQ)
				}

				numStrips := (N + 15) / 16
				subBlkBytes := gobackend.QuantizedPanelStripSubBlockBytes(quads)
				stripBytes := numSubBlocks * subBlkBytes
				panel := make([]uint8, numStrips*stripBytes)
				maxMask := uint8(0x3F)
				if wide {
					maxMask = 0xFF
				}
				for s := range numStrips {
					validC := min(16, N-s*16)
					strip := panel[s*stripBytes : (s+1)*stripBytes]
					for b := range numSubBlocks {
						sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
						for q := range quads {
							for c := range validC {
								off := q*64 + 4*c
								sb[off+0] = uint8(s*31+b*17+q*13+c*5) & maxMask
								sb[off+1] = uint8(s*29+b*19+q*11+c*7) & maxMask
								sb[off+2] = uint8(s*23+b*13+q*7+c*11) & maxMask
								sb[off+3] = uint8(s*19+b*11+q*5+c*13) & maxMask
							}
						}
						for c := range validC {
							dw := float32((c%5)+1) * 0.02
							mw := float32((c%3)-1) * 0.1
							binary.LittleEndian.PutUint32(sb[quads*64+4*c:], math.Float32bits(dw))
							binary.LittleEndian.PutUint32(sb[quads*64+64+4*c:], math.Float32bits(mw))
						}
					}
				}

				bias := make([]float32, N)
				for i := range bias {
					bias[i] = float32(i) * 0.05
				}

				got := make([]float32, M*N)
				want := make([]float32, M*N)
				cfgGot := gobackend.QuantizedPanelGEMMConfig{
					Qx: qx, DxPairs: dxPairs, Panel: panel, Bias: bias, Out: got,
					M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
					NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads, WideUnsigned: wide,
				}
				cfgWant := cfgGot
				cfgWant.Out = want

				DispatchQuantizedPanelGEMMAVX2(&cfgGot)
				gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

				for i := range want {
					if math.Abs(float64(got[i]-want[i])) > 1e-3 {
						t.Fatalf("wide=%v M=%d N=%d idx=%d: got %v, want %v", wide, M, N, i, got[i], want[i])
					}
				}
			}
		}
	}
}

func TestQuantizeGGMLActivationsAVX2_MatchesScalar(t *testing.T) {
	if !gobackend.IsAVX2Allowed {
		t.Skip("AVX2 is not supported or allowed on this machine")
	}
	for _, tc := range []struct {
		K, subBlk int
		q8K       bool
	}{
		{384, 32, false},
		{512, 32, true},
		{512, 16, true},
	} {
		const M = 5
		x := make([]float32, M*tc.K)
		for i := range x {
			x[i] = float32(math.Cos(float64(i)*0.13)) * 2.7
		}
		numSub := tc.K / tc.subBlk
		qxGot := make([]int8, M*tc.K)
		dxGot := make([]float32, M*numSub*2)
		qxWant := make([]int8, M*tc.K)
		dxWant := make([]float32, M*numSub*2)

		QuantizeGGMLActivationsAVX2(x, qxGot, dxGot, 0, M, tc.K, tc.subBlk, tc.q8K)
		fusedops.QuantizeGGMLPanelActivationsScalar(x, qxWant, dxWant, 0, M, tc.K, tc.subBlk, tc.q8K)

		for i := range qxWant {
			if math.Abs(float64(qxGot[i]-qxWant[i])) > 1 {
				t.Fatalf("K=%d sub=%d q8K=%v qx[%d]: got %d, want %d", tc.K, tc.subBlk, tc.q8K, i, qxGot[i], qxWant[i])
			}
		}
		for i := range dxWant {
			if math.Abs(float64(dxGot[i]-dxWant[i])) > 1e-3 {
				t.Fatalf("K=%d sub=%d q8K=%v dx[%d]: got %v, want %v", tc.K, tc.subBlk, tc.q8K, i, dxGot[i], dxWant[i])
			}
		}
	}
}

func TestQuantizedPanelGEMMAVX2_CompactFormats(t *testing.T) {
	if !gobackend.IsAVX2Allowed {
		t.Skip("AVX2 is not supported or allowed on this machine")
	}

	cases := []struct {
		name      string
		format    gobackend.QuantizedPanelFormat
		wide      bool
		symOffset float32
	}{
		{"Uint4F16", gobackend.QuantizedPanelUint4F16, false, 0},
		{"Uint4F16Sym", gobackend.QuantizedPanelUint4F16Sym, false, -8},
		{"Uint8F16_narrow", gobackend.QuantizedPanelUint8F16, false, 0},
		{"Uint8F16_wide", gobackend.QuantizedPanelUint8F16, true, 0},
		{"Uint8F16Sym_narrow", gobackend.QuantizedPanelUint8F16Sym, false, -32},
		{"Uint8F16Sym_wide", gobackend.QuantizedPanelUint8F16Sym, true, -128},
		{"Q4K", gobackend.QuantizedPanelQ4K, false, 0},
	}

	for _, tc := range cases {
		quadList := []int{4, 8, 6}
		numSubBlocks := 4
		if tc.format == gobackend.QuantizedPanelQ4K {
			quadList = []int{8}
			numSubBlocks = 16
		}
		for _, quads := range quadList {
			for _, M := range []int{1, 2, 3, 7} {
				for _, N := range []int{1, 15, 16, 17, 33} {
					kPadded := numSubBlocks * quads * 4
					qx := make([]int8, M*kPadded)
					for i := range qx {
						qx[i] = int8((i*11)%255 - 127)
					}
					dxPairs := make([]float32, M*numSubBlocks*2)
					for i := range M * numSubBlocks {
						m := i / numSubBlocks
						b := i % numSubBlocks
						dxKey := i
						if tc.format == gobackend.QuantizedPanelQ4K {
							dxKey = m*(numSubBlocks/8) + (b / 8)
						}
						dx := float32((dxKey%5)+1) * 0.02
						var sumQ int32
						for k := range quads * 4 {
							sumQ += int32(qx[m*kPadded+b*quads*4+k])
						}
						dxPairs[2*i] = dx
						dxPairs[2*i+1] = dx * float32(sumQ)
					}

					numStrips := (N + 15) / 16
					stripBytes := gobackend.QuantizedPanelStripBytes(tc.format, numSubBlocks, quads)
					panel := make([]uint8, numStrips*stripBytes)
					maxMask := uint8(0x3F)
					if tc.wide {
						maxMask = 0xFF
					}
					for s := range numStrips {
						validC := min(16, N-s*16)
						strip := panel[s*stripBytes : (s+1)*stripBytes]
						switch tc.format {
						case gobackend.QuantizedPanelUint4F16:
							halfQuads := quads / 2
							subBytes := halfQuads*64 + 64
							for b := range numSubBlocks {
								sb := strip[b*subBytes : (b+1)*subBytes]
								for p := range halfQuads {
									for c := range validC {
										off := p*64 + 4*c
										for k := range 4 {
											lo := uint8((s*7 + b*5 + p*3 + c + k) & 0x0F)
											hi := uint8((s*11 + b*3 + p*7 + c*2 + k) & 0x0F)
											sb[off+k] = lo | (hi << 4)
										}
									}
								}
								for c := range validC {
									dw := float16.FromFloat32(float32((c%5)+1) * 0.02).Bits()
									mw := float16.FromFloat32(float32((c%3)-1) * 0.1).Bits()
									binary.LittleEndian.PutUint16(sb[halfQuads*64+2*c:], dw)
									binary.LittleEndian.PutUint16(sb[halfQuads*64+32+2*c:], mw)
								}
							}
						case gobackend.QuantizedPanelUint4F16Sym:
							halfQuads := quads / 2
							wBytes := halfQuads * 64
							pairBytes := 2*wBytes + 64
							for p := range numSubBlocks / 2 {
								pb := strip[p*pairBytes : (p+1)*pairBytes]
								for half := range 2 {
									b := 2*p + half
									wb := pb[half*wBytes : (half+1)*wBytes]
									for hp := range halfQuads {
										for c := range validC {
											off := hp*64 + 4*c
											for k := range 4 {
												lo := uint8((s*7 + b*5 + hp*3 + c + k) & 0x0F)
												hi := uint8((s*11 + b*3 + hp*7 + c*2 + k) & 0x0F)
												wb[off+k] = lo | (hi << 4)
											}
										}
									}
									for c := range validC {
										dw := float16.FromFloat32(float32((c%5)+1+half) * 0.02).Bits()
										binary.LittleEndian.PutUint16(pb[2*wBytes+half*32+2*c:], dw)
									}
								}
							}
						case gobackend.QuantizedPanelUint8F16:
							subBytes := quads*64 + 64
							for b := range numSubBlocks {
								sb := strip[b*subBytes : (b+1)*subBytes]
								for q := range quads {
									for c := range validC {
										off := q*64 + 4*c
										for k := range 4 {
											sb[off+k] = uint8(s*31+b*17+q*13+c*5+k*3) & maxMask
										}
									}
								}
								for c := range validC {
									dw := float16.FromFloat32(float32((c%5)+1) * 0.02).Bits()
									mw := float16.FromFloat32(float32((c%3)-1) * 0.1).Bits()
									binary.LittleEndian.PutUint16(sb[quads*64+2*c:], dw)
									binary.LittleEndian.PutUint16(sb[quads*64+32+2*c:], mw)
								}
							}
						case gobackend.QuantizedPanelUint8F16Sym:
							wBytes := quads * 64
							pairBytes := 2*wBytes + 64
							for p := range numSubBlocks / 2 {
								pb := strip[p*pairBytes : (p+1)*pairBytes]
								for half := range 2 {
									b := 2*p + half
									wb := pb[half*wBytes : (half+1)*wBytes]
									for q := range quads {
										for c := range validC {
											off := q*64 + 4*c
											for k := range 4 {
												wb[off+k] = uint8(s*29+b*19+q*11+c*7+k*5) & maxMask
											}
										}
									}
									for c := range validC {
										dw := float16.FromFloat32(float32((c%5)+1+half) * 0.015).Bits()
										binary.LittleEndian.PutUint16(pb[2*wBytes+half*32+2*c:], dw)
									}
								}
							}
						case gobackend.QuantizedPanelQ4K:
							for sbIdx := range numSubBlocks / 8 {
								sb := strip[sbIdx*2304 : (sbIdx+1)*2304]
								for c := range validC {
									d := float16.FromFloat32(float32((c%5)+1) * 0.01).Bits()
									dmin := float16.FromFloat32(float32((c%3)+1) * 0.008).Bits()
									binary.LittleEndian.PutUint16(sb[2*c:], d)
									binary.LittleEndian.PutUint16(sb[32+2*c:], dmin)
									for j := range 12 {
										sb[64+j*16+c] = uint8((s*37 + sbIdx*19 + j*23 + c*11 + 5) & 0xFF)
									}
								}
								for sIdx := range 8 {
									wSub := sb[256+sIdx*256 : 256+(sIdx+1)*256]
									for p := range 4 {
										for c := range validC {
											off := p*64 + 4*c
											for k := range 4 {
												lo := uint8((s*7 + sbIdx*13 + sIdx*5 + p*3 + c + k) & 0x0F)
												hi := uint8((s*11 + sbIdx*17 + sIdx*3 + p*7 + c*2 + k) & 0x0F)
												wSub[off+k] = lo | (hi << 4)
											}
										}
									}
								}
							}
						}
					}

					var bias []float32
					if N%2 == 1 {
						bias = make([]float32, N)
						for i := range bias {
							bias[i] = float32(i) * 0.05
						}
					}

					got := make([]float32, M*N)
					want := make([]float32, M*N)
					cfgGot := gobackend.QuantizedPanelGEMMConfig{
						Qx: qx, DxPairs: dxPairs, Panel: panel, Bias: bias, Out: got,
						M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
						NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads,
						Format: tc.format, SymOffset: tc.symOffset, WideUnsigned: tc.wide,
					}
					cfgWant := cfgGot
					cfgWant.Out = want

					DispatchQuantizedPanelGEMMAVX2(&cfgGot)
					gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

					for i := range want {
						if math.Abs(float64(got[i]-want[i])) > 1e-3 {
							t.Fatalf("case=%s quads=%d M=%d N=%d idx=%d: got %v, want %v", tc.name, quads, M, N, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

func BenchmarkQuantizedPanelQ4KAVX2(b *testing.B) {
	if !gobackend.IsAVX2Allowed {
		b.Skip("AVX2 is not supported or allowed on this machine")
	}
	beIface, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %v", err)
	}
	defer beIface.Finalize()
	be := beIface.(*gobackend.Backend)

	for _, tc := range []struct {
		name    string
		M, K, N int
	}{
		{"Prefill_M166_K6656_N19968", 166, 6656, 19968},
		{"Prefill_M512_K6656_N19968", 512, 6656, 19968},
	} {
		b.Run(tc.name, func(b *testing.B) {
			numSubBlocks := tc.K / 32
			numStrips := (tc.N + 15) / 16
			stripBytes := gobackend.QuantizedPanelStripBytes(gobackend.QuantizedPanelQ4K, numSubBlocks, 8)
			panel := make([]uint8, numStrips*stripBytes)
			gobackend.AdviseHugePages(panel)
			for i := range panel {
				panel[i] = uint8(i*17 + 3)
			}
			qx := make([]int8, tc.M*tc.K)
			for i := range qx {
				qx[i] = int8((i*7)%251 - 125)
			}
			dxPairs := make([]float32, tc.M*numSubBlocks*2)
			for i := range dxPairs {
				dxPairs[i] = 0.01
			}
			out := make([]float32, tc.M*tc.N)
			cfg := gobackend.QuantizedPanelGEMMConfig{
				Backend: be, Qx: qx, DxPairs: dxPairs, Panel: panel, Out: out,
				M: tc.M, N: tc.N, NStart: 0, ChunkCols: tc.N, KPadded: tc.K,
				NumSubBlocks: numSubBlocks, QuadsPerSubBlk: 8,
				Format: gobackend.QuantizedPanelQ4K,
			}
			DispatchQuantizedPanelGEMMAVX2(&cfg)
			b.ResetTimer()
			for b.Loop() {
				DispatchQuantizedPanelGEMMAVX2(&cfg)
			}
			b.StopTimer()
			gops := 2.0 * float64(tc.M) * float64(tc.K) * float64(tc.N) / 1e9
			b.ReportMetric(gops/b.Elapsed().Seconds()*float64(b.N), "GOPS/s")
		})
	}
}
