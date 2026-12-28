// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"encoding/binary"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
)

// QuantizedPanelStripCols is the column width (16) of a single K4-interleaved weight strip:
// 16 columns * 4 uint8 k-elements = 64 bytes (1 ZMM register on AVX-512, 2 YMM registers on AVX2,
// or 4 128-bit NEON registers on ARM64).
const QuantizedPanelStripCols = 16

// QuantizedPanelFormat identifies the binary layout of a 16-column K4-interleaved weight panel.
type QuantizedPanelFormat uint8

const (
	// QuantizedPanelUint8F32 is the original K4-interleaved layout:
	// per sub-block (16 cols x quads*4 K):
	//   [quads*64 B uint8 weights][64 B float32 d_w][64 B float32 m_w]
	QuantizedPanelUint8F32 QuantizedPanelFormat = iota

	// QuantizedPanelUint4F16 is the compact 4-bit K4-interleaved affine layout (quads must be even):
	// per sub-block (16 cols x quads*4 K):
	//   [(quads/2)*64 B packed uint4 weights][32 B float16 d_w][32 B float16 m_w]
	// Each 64-byte weight chunk p packs quad 2p in low nibbles and quad 2p+1 in high nibbles.
	QuantizedPanelUint4F16

	// QuantizedPanelUint4F16Sym is the exact-size (1.00x raw for 4-bit + F16 scale) K4-interleaved
	// symmetric 4-bit layout (quads and numSubBlocks must both be even), grouping pairs of adjacent
	// sub-blocks (2p, 2p+1) for exact 64-byte alignment:
	// per pair of sub-blocks (2p, 2p+1):
	//   [(quads/2)*64 B packed uint4 weights for 2p][(quads/2)*64 B packed uint4 weights for 2p+1]
	//   [32 B float16 d_w for 2p][32 B float16 d_w for 2p+1]
	// The offset is reconstructed on the fly as m_w = SymOffset * d_w (e.g. -8 for Q4_0 / Int4 / Uint4 zp=8).
	QuantizedPanelUint4F16Sym

	// QuantizedPanelUint8F16 is the compact 8-bit K4-interleaved affine layout:
	// per sub-block (16 cols x quads*4 K):
	//   [quads*64 B uint8 weights][32 B float16 d_w][32 B float16 m_w]
	QuantizedPanelUint8F16

	// QuantizedPanelUint8F16Sym is the compact 8-bit K4-interleaved symmetric layout,
	// grouping pairs of adjacent sub-blocks (numSubBlocks must be even) for exact 64-byte alignment:
	// per pair of sub-blocks (2p, 2p+1):
	//   [quads*64 B uint8 weights for 2p][quads*64 B uint8 weights for 2p+1]
	//   [32 B float16 d_w for 2p][32 B float16 d_w for 2p+1]
	// The offset is reconstructed on the fly as m_w = SymOffset * d_w (e.g. -128 for Q8_0, -32 for Q6_K).
	QuantizedPanelUint8F16Sym

	// QuantizedPanelQ4K is the exact-size (1.00x raw Q4_K, 2304 B = 36*64 B) K4-interleaved
	// super-block layout for 256-value Q4_K super-blocks (8 sub-blocks of 32 values, quads == 8):
	// per super-block (16 cols x 256 K):
	//   [0..31]:    32 B float16 d[16]     (super-block scale per col)
	//   [32..63]:   32 B float16 dmin[16]  (super-block min scale per col, positive; subtracted in dot)
	//   [64..255]:  192 B packed 6-bit scales/mins: 12 x 16-byte vectors (GGML Q4_K scales[0..11]
	//               transposed across the 16 columns so byte j for col c is at offset 64+j*16+c)
	//   [256..2303]: 8 x 256 B K4-interleaved packed uint4 weights (same nibble layout as Uint4F16).
	QuantizedPanelQ4K
)

// QuantizedPanelStripSubBlockBytes returns the byte size of one sub-block in a 16-column strip
// for the default QuantizedPanelUint8F32 layout:
// quadsPerSubBlk * 64 bytes (u_w) + 64 bytes (d'_w) + 64 bytes (m'_w).
func QuantizedPanelStripSubBlockBytes(quadsPerSubBlk int) int {
	return quadsPerSubBlk*64 + 128
}

// QuantizedPanelStripBytes returns the total byte size of one 16-column strip for the given format.
func QuantizedPanelStripBytes(format QuantizedPanelFormat, numSubBlocks, quadsPerSubBlk int) int {
	switch format {
	case QuantizedPanelUint4F16:
		return numSubBlocks * ((quadsPerSubBlk/2)*64 + 64)
	case QuantizedPanelUint4F16Sym:
		return (numSubBlocks / 2) * (quadsPerSubBlk*64 + 64)
	case QuantizedPanelUint8F16:
		return numSubBlocks * (quadsPerSubBlk*64 + 64)
	case QuantizedPanelUint8F16Sym:
		return (numSubBlocks / 2) * (2*quadsPerSubBlk*64 + 64)
	case QuantizedPanelQ4K:
		return (numSubBlocks / 8) * 2304
	default:
		return numSubBlocks * QuantizedPanelStripSubBlockBytes(quadsPerSubBlk)
	}
}

// QuantizedPanelGEMMConfig holds all parameters for executing a tiled quantized integer GEMM
// over a prepared activation matrix Qx [M, KPadded] and an unpacked weight panel chunk [ChunkCols].
type QuantizedPanelGEMMConfig struct {
	Backend        *Backend
	Qx             []int8                  // [M * KPadded] signed int8 activations
	DxPairs        []float32               // [M * NumSubBlocks * 2] interleaved {dx, dx * sum_qx}
	Panel          []uint8                 // [numStrips * StripBytes] K4-interleaved weight strips
	Bias           []float32               // [ChunkCols] float32 bias slice for [NStart : NStart+ChunkCols], or nil
	Out            []float32               // [M * N] output matrix
	M              int                     // Total rows
	N              int                     // Full output row stride
	NStart         int                     // Starting output column of this chunk
	ChunkCols      int                     // Number of valid columns in this chunk (1..N-NStart)
	KPadded        int                     // Padded K stride per row of Qx (NumSubBlocks * QuadsPerSubBlk * 4)
	NumSubBlocks   int                     // Number of K sub-blocks per row
	QuadsPerSubBlk int                     // Number of 4-byte quads per sub-block (B_pad / 4)
	Format         QuantizedPanelFormat    // Binary layout of Panel (default QuantizedPanelUint8F32)
	SymOffset      float32                 // Multiplier for m_w = SymOffset * d_w when Format is Uint4F16Sym or Uint8F16Sym
	WideUnsigned   bool                    // True if unsigned weight values can exceed 63 (e.g. 8-bit formats)
	ActFn          func(in, out []float32)                   // Optional in-tile elementwise activation applied in L1/L2 cache
	TilePostFn     func(rowSlice []float32, m, colStart int) // Optional L2-hot tile post-op after ActFn (e.g. gated-FFN multiply)
}

// QuantizedPanelGEMMArchFn executes a tiled quantized panel GEMM chunk.
type QuantizedPanelGEMMArchFn func(cfg *QuantizedPanelGEMMConfig)

// QuantizeGGMLActivationsArchFn quantizes float32 rows [mStart:mEnd, K] directly into canonical
// (qx [M, K] int8, dxPairs [M, numSubBlocks*2] float32) using GGML Q8_0 or Q8_K scale semantics.
type QuantizeGGMLActivationsArchFn func(
	xF32 []float32,
	qx []int8,
	dxPairs []float32,
	mStart, mEnd, K, subBlockSize int,
	q8KSuperBlocks bool,
)

// QuantizeSymmetricInt8ActivationsArchFn quantizes float32 rows [mStart:mEnd, K] per kBlock into
// canonical (qx [M, kPadded] int8, dxPairs [M, numSubBlocks*2] float32).
type QuantizeSymmetricInt8ActivationsArchFn func(
	xF32 []float32,
	qx []int8,
	dxPairs []float32,
	mStart, mEnd, K, kBlock, kPadded, numSubBlocks int,
)

// QuantLUT4ScaleKind selects the raw element encoding of the scale slice passed to
// architecture-specific packed 4-bit LUT (QuantFP4 / QuantNF4) kernels.
type QuantLUT4ScaleKind int

const (
	QuantLUT4ScaleF32  QuantLUT4ScaleKind = 0
	QuantLUT4ScaleBF16 QuantLUT4ScaleKind = 1
	QuantLUT4ScaleF16  QuantLUT4ScaleKind = 2
)

// QuantLUT4ArchOps holds SIMD kernels for packed 4-bit LUT weights (QuantFP4 / QuantNF4)
// in DenseLayoutOutputsInput layout with RowBlockSize == 1, ColBlockSize >= 16 (multiple of 16),
// and K % ColBlockSize == 0.
type QuantLUT4ArchOps struct {
	// DequantRows dequantizes numRows contiguous rows from wBytes (numRows * (K/2) bytes)
	// and scales starting at sPtr into dst (numRows * K float32s).
	DequantRows func(
		wBytes []uint8,
		sPtr unsafe.Pointer,
		lut *[16]float32,
		dst []float32,
		numRows, K, numColBlks, subBlocksPerScale int,
		scaleKind QuantLUT4ScaleKind,
	)

	// SmallGEMM computes out[m*outStride + r] = sum_k x[m*K + k] * LUT[w[r, k]] * scale[r, k/blk]
	// for 1 <= M <= 8 and numRows contiguous weight rows starting at wBytes[0] / sPtr.
	// out points to column nStart of row 0 (so element (m, r) is at out[m*outStride + r]).
	SmallGEMM func(
		x []float32,
		wBytes []uint8,
		sPtr unsafe.Pointer,
		lut *[16]float32,
		out []float32,
		M, K, outStride, numRows, numColBlks, subBlocksPerScale int,
		scaleKind QuantLUT4ScaleKind,
	)

	// PrefillBF16GEMM executes out = act(x @ dequant(W)^T + bias) for BFloat16 activations x [M, K]
	// and packed 4-bit LUT weights W [N, K/2] by streaming L1d-resident K-tiles directly into
	// K2-packed BFloat16 strips and running VDPBF16PS microkernels (avoiding full FP32 dequant
	// scratch buffers and weight repacking). Returns (appliedAct, convertedHalf, handled).
	PrefillBF16GEMM func(
		backend *Backend,
		xBF16 []bfloat16.BFloat16,
		wBytes []uint8,
		sPtr unsafe.Pointer,
		lut *[16]float32,
		biasF32 []float32,
		outF32 []float32,
		outBF16 []bfloat16.BFloat16,
		M, K, N, numColBlks, subBlocksPerScale int,
		scaleKind QuantLUT4ScaleKind,
		actType compute.ActivationType,
		inTileAct func(in, out []float32),
		tilePostFn func(tileRow []float32, m, colStart int),
	) (appliedAct, convertedHalf, handled bool)
}

var (
	quantizedPanelGEMMArchFn   QuantizedPanelGEMMArchFn
	quantizedPanelGEMMPriority RegisterPriority = -1

	quantizeGGMLActArchFn   QuantizeGGMLActivationsArchFn
	quantizeGGMLActPriority RegisterPriority = -1

	quantizeSymInt8ActArchFn   QuantizeSymmetricInt8ActivationsArchFn
	quantizeSymInt8ActPriority RegisterPriority = -1

	quantLUT4ArchOps      *QuantLUT4ArchOps
	quantLUT4ArchPriority RegisterPriority = -1
)

// SetQuantLUT4ArchOps registers architecture-specific SIMD kernels for QuantFP4/QuantNF4.
func SetQuantLUT4ArchOps(priority RegisterPriority, ops *QuantLUT4ArchOps) {
	if ops != nil && priority > quantLUT4ArchPriority {
		quantLUT4ArchPriority = priority
		quantLUT4ArchOps = ops
	}
}

// GetQuantLUT4ArchOps returns the highest-priority registered QuantFP4/QuantNF4 SIMD ops, or nil.
func GetQuantLUT4ArchOps() *QuantLUT4ArchOps {
	return quantLUT4ArchOps
}

// SetQuantizedPanelGEMMArchDispatcher registers an architecture-specific K4-interleaved quantized panel GEMM kernel.
func SetQuantizedPanelGEMMArchDispatcher(priority RegisterPriority, fn QuantizedPanelGEMMArchFn) {
	if fn != nil && priority > quantizedPanelGEMMPriority {
		quantizedPanelGEMMPriority = priority
		quantizedPanelGEMMArchFn = fn
	}
}

// GetQuantizedPanelGEMMArchDispatcher returns the highest-priority registered panel GEMM kernel, or nil.
func GetQuantizedPanelGEMMArchDispatcher() QuantizedPanelGEMMArchFn {
	return quantizedPanelGEMMArchFn
}

// SetQuantizeGGMLActivationsArchDispatcher registers an architecture-specific SIMD activation quantizer for GGML.
func SetQuantizeGGMLActivationsArchDispatcher(priority RegisterPriority, fn QuantizeGGMLActivationsArchFn) {
	if fn != nil && priority > quantizeGGMLActPriority {
		quantizeGGMLActPriority = priority
		quantizeGGMLActArchFn = fn
	}
}

// GetQuantizeGGMLActivationsArchDispatcher returns the highest-priority registered GGML activation quantizer, or nil.
func GetQuantizeGGMLActivationsArchDispatcher() QuantizeGGMLActivationsArchFn {
	return quantizeGGMLActArchFn
}

// SetQuantizeSymmetricInt8ActivationsArchDispatcher registers an architecture-specific SIMD activation quantizer
// for symmetric per-block Int8.
func SetQuantizeSymmetricInt8ActivationsArchDispatcher(priority RegisterPriority, fn QuantizeSymmetricInt8ActivationsArchFn) {
	if fn != nil && priority > quantizeSymInt8ActPriority {
		quantizeSymInt8ActPriority = priority
		quantizeSymInt8ActArchFn = fn
	}
}

// GetQuantizeSymmetricInt8ActivationsArchDispatcher returns the highest-priority symmetric Int8 activation quantizer, or nil.
func GetQuantizeSymmetricInt8ActivationsArchDispatcher() QuantizeSymmetricInt8ActivationsArchFn {
	return quantizeSymInt8ActArchFn
}

// ExecQuantizedPanelGEMMScalar is the portable reference implementation of the K4-interleaved
// quantized panel GEMM across all QuantizedPanelFormat layouts.
func ExecQuantizedPanelGEMMScalar(cfg *QuantizedPanelGEMMConfig) {
	M := cfg.M
	N := cfg.N
	nStart := cfg.NStart
	chunkCols := cfg.ChunkCols
	numStrips := (chunkCols + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
	stripBytes := QuantizedPanelStripBytes(cfg.Format, cfg.NumSubBlocks, cfg.QuadsPerSubBlk)
	quads := cfg.QuadsPerSubBlk

	readF16 := func(b []uint8, off int) float32 {
		return float16.FromBits(binary.LittleEndian.Uint16(b[off : off+2])).Float32()
	}

	runRows := func(mStart, mEnd int) {
		for m := mStart; m < mEnd; m++ {
			qxRow := cfg.Qx[m*cfg.KPadded : (m+1)*cfg.KPadded]
			dxRow := cfg.DxPairs[m*cfg.NumSubBlocks*2 : (m+1)*cfg.NumSubBlocks*2]
			outRow := cfg.Out[m*N+nStart : m*N+nStart+chunkCols]

			for s := range numStrips {
				colOff := s * QuantizedPanelStripCols
				validCols := min(QuantizedPanelStripCols, chunkCols-colOff)
				strip := cfg.Panel[s*stripBytes : (s+1)*stripBytes]

				var accF32 [QuantizedPanelStripCols]float32
				switch cfg.Format {
				case QuantizedPanelUint4F16:
					halfQuads := quads / 2
					dwOff := halfQuads * 64
					mwOff := dwOff + 32
					subBlkBytes := dwOff + 64
					for b := range cfg.NumSubBlocks {
						sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
						dx := dxRow[2*b]
						dxSum := dxRow[2*b+1]
						qxSub := qxRow[b*quads*4 : (b+1)*quads*4]

						var dot [QuantizedPanelStripCols]int32
						for p := range halfQuads {
							pOff := p * 64
							xe0 := int32(qxSub[8*p+0])
							xe1 := int32(qxSub[8*p+1])
							xe2 := int32(qxSub[8*p+2])
							xe3 := int32(qxSub[8*p+3])
							xo0 := int32(qxSub[8*p+4])
							xo1 := int32(qxSub[8*p+5])
							xo2 := int32(qxSub[8*p+6])
							xo3 := int32(qxSub[8*p+7])
							for c := range validCols {
								wOff := pOff + 4*c
								b0, b1, b2, b3 := sb[wOff+0], sb[wOff+1], sb[wOff+2], sb[wOff+3]
								dot[c] += int32(b0&0x0F)*xe0 + int32(b1&0x0F)*xe1 + int32(b2&0x0F)*xe2 + int32(b3&0x0F)*xe3 +
									int32(b0>>4)*xo0 + int32(b1>>4)*xo1 + int32(b2>>4)*xo2 + int32(b3>>4)*xo3
							}
						}
						for c := range validCols {
							dw := readF16(sb, dwOff+2*c)
							mw := readF16(sb, mwOff+2*c)
							accF32[c] += (dx*dw)*float32(dot[c]) + dxSum*mw
						}
					}

				case QuantizedPanelUint8F16:
					dwOff := quads * 64
					mwOff := dwOff + 32
					subBlkBytes := dwOff + 64
					for b := range cfg.NumSubBlocks {
						sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
						dx := dxRow[2*b]
						dxSum := dxRow[2*b+1]
						qxSub := qxRow[b*quads*4 : (b+1)*quads*4]

						var dot [QuantizedPanelStripCols]int32
						for q := range quads {
							qOff := q * 64
							x0 := int32(qxSub[4*q+0])
							x1 := int32(qxSub[4*q+1])
							x2 := int32(qxSub[4*q+2])
							x3 := int32(qxSub[4*q+3])
							for c := range validCols {
								wOff := qOff + 4*c
								dot[c] += int32(sb[wOff+0])*x0 +
									int32(sb[wOff+1])*x1 +
									int32(sb[wOff+2])*x2 +
									int32(sb[wOff+3])*x3
							}
						}
						for c := range validCols {
							dw := readF16(sb, dwOff+2*c)
							mw := readF16(sb, mwOff+2*c)
							accF32[c] += (dx*dw)*float32(dot[c]) + dxSum*mw
						}
					}

				case QuantizedPanelUint4F16Sym:
					halfQuads := quads / 2
					wBytes := halfQuads * 64
					pairBytes := 2*wBytes + 64
					dw0Off := 2 * wBytes
					dw1Off := dw0Off + 32
					symOff := cfg.SymOffset
					numPairs := cfg.NumSubBlocks / 2
					for p := range numPairs {
						pb := strip[p*pairBytes : (p+1)*pairBytes]
						for half := range 2 {
							b := 2*p + half
							wb := pb[half*wBytes : (half+1)*wBytes]
							dwOff := dw0Off
							if half == 1 {
								dwOff = dw1Off
							}
							dx := dxRow[2*b]
							dxSum := dxRow[2*b+1]
							qxSub := qxRow[b*quads*4 : (b+1)*quads*4]

							var dot [QuantizedPanelStripCols]int32
							for hp := range halfQuads {
								qOff := hp * 64
								xe0 := int32(qxSub[8*hp+0])
								xe1 := int32(qxSub[8*hp+1])
								xe2 := int32(qxSub[8*hp+2])
								xe3 := int32(qxSub[8*hp+3])
								xo0 := int32(qxSub[8*hp+4])
								xo1 := int32(qxSub[8*hp+5])
								xo2 := int32(qxSub[8*hp+6])
								xo3 := int32(qxSub[8*hp+7])
								for c := range validCols {
									wOff := qOff + 4*c
									b0 := wb[wOff+0]
									b1 := wb[wOff+1]
									b2 := wb[wOff+2]
									b3 := wb[wOff+3]
									dot[c] += int32(b0&0x0F)*xe0 + int32(b1&0x0F)*xe1 +
										int32(b2&0x0F)*xe2 + int32(b3&0x0F)*xe3 +
										int32(b0>>4)*xo0 + int32(b1>>4)*xo1 +
										int32(b2>>4)*xo2 + int32(b3>>4)*xo3
								}
							}
							for c := range validCols {
								dw := readF16(pb, dwOff+2*c)
								accF32[c] += (dx*dw)*float32(dot[c]) + dxSum*(symOff*dw)
							}
						}
					}

				case QuantizedPanelUint8F16Sym:
					wBytes := quads * 64
					pairBytes := 2*wBytes + 64
					dw0Off := 2 * wBytes
					dw1Off := dw0Off + 32
					symOff := cfg.SymOffset
					numPairs := cfg.NumSubBlocks / 2
					for p := range numPairs {
						pb := strip[p*pairBytes : (p+1)*pairBytes]
						for half := range 2 {
							b := 2*p + half
							wb := pb[half*wBytes : (half+1)*wBytes]
							dwOff := dw0Off
							if half == 1 {
								dwOff = dw1Off
							}
							dx := dxRow[2*b]
							dxSum := dxRow[2*b+1]
							qxSub := qxRow[b*quads*4 : (b+1)*quads*4]

							var dot [QuantizedPanelStripCols]int32
							for q := range quads {
								qOff := q * 64
								x0 := int32(qxSub[4*q+0])
								x1 := int32(qxSub[4*q+1])
								x2 := int32(qxSub[4*q+2])
								x3 := int32(qxSub[4*q+3])
								for c := range validCols {
									wOff := qOff + 4*c
									dot[c] += int32(wb[wOff+0])*x0 +
										int32(wb[wOff+1])*x1 +
										int32(wb[wOff+2])*x2 +
										int32(wb[wOff+3])*x3
								}
							}
							for c := range validCols {
								dw := readF16(pb, dwOff+2*c)
								accF32[c] += (dx*dw)*float32(dot[c]) + dxSum*(symOff*dw)
							}
						}
					}

				case QuantizedPanelQ4K:
					const (
						superBytes = 2304
						scOff      = 64
						wBaseOff   = 256
					)
					numSuper := cfg.NumSubBlocks / 8
					for sbIdx := range numSuper {
						sb := strip[sbIdx*superBytes : (sbIdx+1)*superBytes]
						var dCol, dminCol [QuantizedPanelStripCols]float32
						for c := range validCols {
							dCol[c] = readF16(sb, 2*c)
							dminCol[c] = readF16(sb, 32+2*c)
						}
						dx := dxRow[2*(sbIdx*8)]
						var sumScDot [QuantizedPanelStripCols]int32
						var sumM [QuantizedPanelStripCols]float32
						for sIdx := range 8 {
							b := sbIdx*8 + sIdx
							dxSum := dxRow[2*b+1]
							qxSub := qxRow[b*32 : (b+1)*32]
							wSub := sb[wBaseOff+sIdx*256 : wBaseOff+(sIdx+1)*256]

							var dot [QuantizedPanelStripCols]int32
							for p := range 4 {
								pOff := p * 64
								xe0 := int32(qxSub[8*p+0])
								xe1 := int32(qxSub[8*p+1])
								xe2 := int32(qxSub[8*p+2])
								xe3 := int32(qxSub[8*p+3])
								xo0 := int32(qxSub[8*p+4])
								xo1 := int32(qxSub[8*p+5])
								xo2 := int32(qxSub[8*p+6])
								xo3 := int32(qxSub[8*p+7])
								for c := range validCols {
									wOff := pOff + 4*c
									b0, b1, b2, b3 := wSub[wOff+0], wSub[wOff+1], wSub[wOff+2], wSub[wOff+3]
									dot[c] += int32(b0&0x0F)*xe0 + int32(b1&0x0F)*xe1 + int32(b2&0x0F)*xe2 + int32(b3&0x0F)*xe3 +
										int32(b0>>4)*xo0 + int32(b1>>4)*xo1 + int32(b2>>4)*xo2 + int32(b3>>4)*xo3
								}
							}
							for c := range validCols {
								var sc, m uint8
								if sIdx < 4 {
									sc = sb[scOff+sIdx*16+c] & 0x3F
									m = sb[scOff+(sIdx+4)*16+c] & 0x3F
								} else {
									k := sIdx - 4
									b8 := sb[scOff+(8+k)*16+c]
									sc = (b8 & 0x0F) | ((sb[scOff+k*16+c] & 0xC0) >> 2)
									m = (b8 >> 4) | ((sb[scOff+(4+k)*16+c] & 0xC0) >> 2)
								}
								sumScDot[c] += int32(sc) * dot[c]
								sumM[c] += float32(m) * dxSum
							}
						}
						for c := range validCols {
							accF32[c] += (dx*dCol[c])*float32(sumScDot[c]) - dminCol[c]*sumM[c]
						}
					}

				default: // QuantizedPanelUint8F32
					subBlkBytes := QuantizedPanelStripSubBlockBytes(quads)
					dwOff := quads * 64
					mwOff := dwOff + 64
					for b := range cfg.NumSubBlocks {
						sb := strip[b*subBlkBytes : (b+1)*subBlkBytes]
						dw := unsafe.Slice((*float32)(unsafe.Pointer(&sb[dwOff])), QuantizedPanelStripCols)
						mw := unsafe.Slice((*float32)(unsafe.Pointer(&sb[mwOff])), QuantizedPanelStripCols)
						dx := dxRow[2*b]
						dxSum := dxRow[2*b+1]
						qxSub := qxRow[b*quads*4 : (b+1)*quads*4]

						var dot [QuantizedPanelStripCols]int32
						for q := range quads {
							qOff := q * 64
							x0 := int32(qxSub[4*q+0])
							x1 := int32(qxSub[4*q+1])
							x2 := int32(qxSub[4*q+2])
							x3 := int32(qxSub[4*q+3])
							for c := range validCols {
								wOff := qOff + 4*c
								dot[c] += int32(sb[wOff+0])*x0 +
									int32(sb[wOff+1])*x1 +
									int32(sb[wOff+2])*x2 +
									int32(sb[wOff+3])*x3
							}
						}
						for c := range validCols {
							accF32[c] += (dx*dw[c])*float32(dot[c]) + dxSum*mw[c]
						}
					}
				}
				if cfg.Bias != nil {
					for c := range validCols {
						accF32[c] += cfg.Bias[colOff+c]
					}
				}
				copy(outRow[colOff:colOff+validCols], accF32[:validCols])
			}
			if cfg.ActFn != nil {
				cfg.ActFn(outRow, outRow)
			}
			if cfg.TilePostFn != nil {
				cfg.TilePostFn(outRow, m, nStart)
			}
		}
	}

	totalWork := M * cfg.KPadded * chunkCols
	if cfg.Backend != nil && cfg.Backend.Scheduler != nil && cfg.Backend.Scheduler.IsEnabled() &&
		totalWork > 4096 && M > 1 {
		cfg.Backend.Scheduler.ParallelizeChunks(M, 1, runRows)
	} else {
		runRows(0, M)
	}
}
