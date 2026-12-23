// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx512

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/fusedops"
)

func TestQuantizedPanelGEMMAVX512VNNI_SignednessAndShapes(t *testing.T) {
	if !gobackend.IsAVX512VNNIAllowed {
		t.Skip("AVX-512 VNNI is not supported or allowed on this machine")
	}

	// 1. Explicit signedness check: uw = 200 (unsigned > 127) * qx = -5 (signed < 0) = -1000 per element.
	{
		const M, N, numSubBlocks, quads = 7, 35, 2, 4 // 16 elements per sub-block, non-multiples of 6 and 32
		kPadded := numSubBlocks * quads * 4
		qx := make([]int8, M*kPadded)
		for i := range qx {
			qx[i] = -5
		}
		dxPairs := make([]float32, M*numSubBlocks*2)
		for m := range M {
			for b := range numSubBlocks {
				dx := float32(0.5) * float32(m+1)
				dxPairs[(m*numSubBlocks+b)*2] = dx
				dxPairs[(m*numSubBlocks+b)*2+1] = dx * float32(-5*16)
			}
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
						sb[off+0] = 200
						sb[off+1] = 200
						sb[off+2] = 200
						sb[off+3] = 200
					}
				}
				for c := range validC {
					dw := float32(0.25) * float32(c+1)
					mw := float32(-1.5)
					binary.LittleEndian.PutUint32(sb[quads*64+4*c:], math.Float32bits(dw))
					binary.LittleEndian.PutUint32(sb[quads*64+64+4*c:], math.Float32bits(mw))
				}
			}
		}

		bias := make([]float32, N)
		for i := range bias {
			bias[i] = float32(i) * 0.125
		}

		got := make([]float32, M*N)
		want := make([]float32, M*N)
		cfgGot := gobackend.QuantizedPanelGEMMConfig{
			Qx: qx, DxPairs: dxPairs, Panel: panel, Bias: bias, Out: got,
			M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
			NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads, WideUnsigned: true,
		}
		cfgWant := cfgGot
		cfgWant.Out = want

		DispatchQuantizedPanelGEMMAVX512VNNI(&cfgGot)
		gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > 1e-4 {
				t.Fatalf("mismatch at idx %d (m=%d, n=%d): got %v, want %v", i, i/N, i%N, got[i], want[i])
			}
		}
	}

	// 2. Sweep quadsPerSubBlk in {4, 8, 5} (unrolled 4, unrolled 8, generic loop) and tail shapes.
	for _, quads := range []int{4, 8, 5} {
		for _, M := range []int{1, 5, 6, 13} {
			for _, N := range []int{1, 15, 16, 17, 32, 49} {
				const numSubBlocks = 3
				kPadded := numSubBlocks * quads * 4
				qx := make([]int8, M*kPadded)
				for i := range qx {
					qx[i] = int8((i*7)%251 - 125)
				}
				dxPairs := make([]float32, M*numSubBlocks*2)
				for i := range M * numSubBlocks {
					dx := float32((i%7)+1) * 0.03
					var sumQ int32
					m := i / numSubBlocks
					b := i % numSubBlocks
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
				for s := range numStrips {
					validC := min(16, N-s*16)
					strip := panel[s*stripBytes : (s+1)*stripBytes]
					for b := range numSubBlocks {
						sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
						for q := range quads {
							for c := range validC {
								off := q*64 + 4*c
								sb[off+0] = uint8((s*31 + b*17 + q*13 + c*5) & 0xFF)
								sb[off+1] = uint8((s*29 + b*19 + q*11 + c*7) & 0xFF)
								sb[off+2] = uint8((s*23 + b*13 + q*7 + c*11) & 0xFF)
								sb[off+3] = uint8((s*19 + b*11 + q*5 + c*13) & 0xFF)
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

				got := make([]float32, M*N)
				want := make([]float32, M*N)
				cfgGot := gobackend.QuantizedPanelGEMMConfig{
					Qx: qx, DxPairs: dxPairs, Panel: panel, Out: got,
					M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
					NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads, WideUnsigned: true,
				}
				cfgWant := cfgGot
				cfgWant.Out = want

				DispatchQuantizedPanelGEMMAVX512VNNI(&cfgGot)
				gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

				for i := range want {
					if math.Abs(float64(got[i]-want[i])) > 1e-3 {
						t.Fatalf("quads=%d M=%d N=%d idx=%d: got %v, want %v", quads, M, N, i, got[i], want[i])
					}
				}
			}
		}
	}
}

func TestQuantizeGGMLActivationsAVX512_MatchesScalar(t *testing.T) {
	if !gobackend.IsAVX512Allowed {
		t.Skip("AVX-512 is not supported or allowed on this machine")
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
			if i >= tc.K && i < 2*tc.K {
				x[i] = 0 // test all-zero row handling
			} else {
				x[i] = float32(math.Sin(float64(i)*0.17)) * 3.5
			}
		}
		numSub := tc.K / tc.subBlk
		qxGot := make([]int8, M*tc.K)
		dxGot := make([]float32, M*numSub*2)
		qxWant := make([]int8, M*tc.K)
		dxWant := make([]float32, M*numSub*2)

		QuantizeGGMLActivationsAVX512(x, qxGot, dxGot, 0, M, tc.K, tc.subBlk, tc.q8K)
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

func TestQuantizedPanelGEMMAVX512VNNI_CompactFormats(t *testing.T) {
	if !gobackend.IsAVX512VNNIAllowed {
		t.Skip("AVX-512 VNNI is not supported or allowed on this machine")
	}

	formats := []struct {
		name      string
		format    gobackend.QuantizedPanelFormat
		symOffset float32
	}{
		{"Uint4F16", gobackend.QuantizedPanelUint4F16, 0},
		{"Uint4F16Sym", gobackend.QuantizedPanelUint4F16Sym, -8},
		{"Uint8F16", gobackend.QuantizedPanelUint8F16, 0},
		{"Uint8F16Sym", gobackend.QuantizedPanelUint8F16Sym, -128},
		{"Q4K", gobackend.QuantizedPanelQ4K, 0},
	}

	for _, fm := range formats {
		quadList := []int{4, 8, 6}
		numSubBlocks := 4 // even for Uint8F16Sym
		if fm.format == gobackend.QuantizedPanelQ4K {
			quadList = []int{8}
			numSubBlocks = 16 // 2 super-blocks of 8 sub-blocks
		}
		for _, quads := range quadList {
			for _, M := range []int{1, 5, 6, 13} {
				for _, N := range []int{1, 15, 16, 17, 32, 49} {
					kPadded := numSubBlocks * quads * 4
					qx := make([]int8, M*kPadded)
					for i := range qx {
						qx[i] = int8((i*7)%251 - 125)
					}
					dxPairs := make([]float32, M*numSubBlocks*2)
					for i := range M * numSubBlocks {
						m := i / numSubBlocks
						b := i % numSubBlocks
						dxKey := i
						if fm.format == gobackend.QuantizedPanelQ4K {
							dxKey = m*(numSubBlocks/8) + (b / 8)
						}
						dx := float32((dxKey%7)+1) * 0.03
						var sumQ int32
						for k := range quads * 4 {
							sumQ += int32(qx[m*kPadded+b*quads*4+k])
						}
						dxPairs[2*i] = dx
						dxPairs[2*i+1] = dx * float32(sumQ)
					}

					numStrips := (N + 15) / 16
					stripBytes := gobackend.QuantizedPanelStripBytes(fm.format, numSubBlocks, quads)
					panel := make([]uint8, numStrips*stripBytes)
					for s := range numStrips {
						validC := min(16, N-s*16)
						strip := panel[s*stripBytes : (s+1)*stripBytes]
						switch fm.format {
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
											sb[off+k] = uint8((s*31 + b*17 + q*13 + c*5 + k*3) & 0xFF)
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
												wb[off+k] = uint8((s*29 + b*19 + q*11 + c*7 + k*5) & 0xFF)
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
							bias[i] = float32(i-N/2) * 0.05
						}
					}

					got := make([]float32, M*N)
					want := make([]float32, M*N)
					cfgGot := gobackend.QuantizedPanelGEMMConfig{
						Qx: qx, DxPairs: dxPairs, Panel: panel, Bias: bias, Out: got,
						M: M, N: N, NStart: 0, ChunkCols: N, KPadded: kPadded,
						NumSubBlocks: numSubBlocks, QuadsPerSubBlk: quads,
						Format: fm.format, SymOffset: fm.symOffset, WideUnsigned: true,
					}
					cfgWant := cfgGot
					cfgWant.Out = want

					DispatchQuantizedPanelGEMMAVX512VNNI(&cfgGot)
					gobackend.ExecQuantizedPanelGEMMScalar(&cfgWant)

					for i := range want {
						tol := 1e-3 + 1e-5*math.Abs(float64(want[i]))
						if math.Abs(float64(got[i]-want[i])) > tol {
							t.Fatalf("fmt=%s quads=%d M=%d N=%d idx=%d: got %v, want %v", fm.name, quads, M, N, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

func BenchmarkQuantizedPanelQ4KAVX512VNNI(b *testing.B) {
	if !gobackend.IsAVX512VNNIAllowed {
		b.Skip("AVX-512 VNNI is not supported or allowed on this machine")
	}
	beIface, err := gobackend.New("")
	if err != nil {
		b.Fatalf("gobackend.New: %v", err)
	}
	defer beIface.Finalize()
	be := beIface.(*gobackend.Backend)

	// Prefill (compute-bound): Muse-Glimmer FFN shapes.
	prefillCases := []struct {
		name    string
		M, K, N int
	}{
		{"Prefill_M166_K6656_N19968", 166, 6656, 19968},
		{"Prefill_M166_K19968_N6656", 166, 19968, 6656},
		{"Prefill_M512_K6656_N19968", 512, 6656, 19968},
	}
	for _, tc := range prefillCases {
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
			// Warmup.
			DispatchQuantizedPanelGEMMAVX512VNNI(&cfg)
			b.ResetTimer()
			for b.Loop() {
				DispatchQuantizedPanelGEMMAVX512VNNI(&cfg)
			}
			b.StopTimer()
			gops := 2.0 * float64(tc.M) * float64(tc.K) * float64(tc.N) / 1e9
			b.ReportMetric(gops/b.Elapsed().Seconds()*float64(b.N), "GOPS/s")
		})
	}

	// Decode & Speculative Verify (DRAM-bound, M=1..6): stream across a 1.2 GiB rotating ring of
	// Q4_K panels (> 9x 128 MiB L3 cache) with realistic non-zero Q4_K headers & nibbles so every
	// iteration measures true DRAM streaming throughput.
	{
		const K, N = 6656, 39936 // 2 * 19968 = 149.5 MiB per panel
		const ring = 8           // 1.196 GiB total (> 9x 128 MiB L3)
		numSubBlocks := K / 32
		numStrips := (N + 15) / 16
		stripBytes := gobackend.QuantizedPanelStripBytes(gobackend.QuantizedPanelQ4K, numSubBlocks, 8)
		panelBytes := numStrips * stripBytes
		dBits := float16.FromFloat32(0.015).Bits()
		dmBits := float16.FromFloat32(0.008).Bits()
		var sbTmpl [2304]uint8
		for c := range 16 {
			binary.LittleEndian.PutUint16(sbTmpl[2*c:], dBits)
			binary.LittleEndian.PutUint16(sbTmpl[32+2*c:], dmBits)
		}
		for i := 64; i < 2304; i++ {
			sbTmpl[i] = uint8(i*37 + 13)
		}
		var panels [][]uint8
		initPanels := func() {
			if panels != nil {
				return
			}
			panels = make([][]uint8, ring)
			for r := range ring {
				p := make([]uint8, panelBytes)
				gobackend.AdviseHugePages(p)
				for off := 0; off+2304 <= len(p); off += 2304 {
					copy(p[off:off+2304], sbTmpl[:])
				}
				panels[r] = p
			}
		}
		for _, tc := range []struct {
			name string
			M    int
		}{
			{"Decode_M1_DRAM_K6656_N39936", 1},
			{"Verify_M2_DRAM_K6656_N39936", 2},
			{"Verify_M3_DRAM_K6656_N39936", 3},
			{"Verify_M4_DRAM_K6656_N39936", 4},
			{"Verify_M5_DRAM_K6656_N39936", 5},
			{"Verify_M6_DRAM_K6656_N39936", 6},
		} {
			b.Run(tc.name, func(b *testing.B) {
				initPanels()
				qx := make([]int8, tc.M*K)
				for i := range qx {
					qx[i] = int8((i*7)%251 - 125)
				}
				dxPairs := make([]float32, tc.M*numSubBlocks*2)
				for i := range dxPairs {
					dxPairs[i] = 0.01
				}
				out := make([]float32, tc.M*N)
				cfg := gobackend.QuantizedPanelGEMMConfig{
					Backend: be, Qx: qx, DxPairs: dxPairs, Panel: panels[0], Out: out,
					M: tc.M, N: N, NStart: 0, ChunkCols: N, KPadded: K,
					NumSubBlocks: numSubBlocks, QuadsPerSubBlk: 8,
					Format: gobackend.QuantizedPanelQ4K,
				}
				for r := range ring {
					cfg.Panel = panels[r]
					DispatchQuantizedPanelGEMMAVX512VNNI(&cfg)
				}
				idx := 0
				b.ResetTimer()
				for b.Loop() {
					cfg.Panel = panels[idx%ring]
					idx++
					DispatchQuantizedPanelGEMMAVX512VNNI(&cfg)
				}
				b.StopTimer()
				gb := float64(panelBytes) / 1e9
				b.ReportMetric(gb/b.Elapsed().Seconds()*float64(b.N), "GB/s")
			})
		}
	}
}
