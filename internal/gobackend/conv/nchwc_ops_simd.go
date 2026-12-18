// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package conv

import (
	"simd"

	"github.com/gomlx/compute"
)

func init() {
	nchwcBinarySameShapeFn = nchwcBinarySameShapeSIMD
	nchwcBinaryChanBlockFn = nchwcBinaryChanBlockSIMD
}

func nchwcBinarySameShapeSIMD(a, b, out []float32, op compute.OpType) {
	n := len(out)
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen4 := 4 * vLen
	i := 0
	switch op {
	case compute.OpTypeAdd:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(a[i:]).Add(simd.LoadFloat32s(b[i:])).Store(out[i:])
			simd.LoadFloat32s(a[i+vLen:]).Add(simd.LoadFloat32s(b[i+vLen:])).Store(out[i+vLen:])
			simd.LoadFloat32s(a[i+2*vLen:]).Add(simd.LoadFloat32s(b[i+2*vLen:])).Store(out[i+2*vLen:])
			simd.LoadFloat32s(a[i+3*vLen:]).Add(simd.LoadFloat32s(b[i+3*vLen:])).Store(out[i+3*vLen:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(a[i:]).Add(simd.LoadFloat32s(b[i:])).Store(out[i:])
		}
		for ; i < n; i++ {
			out[i] = a[i] + b[i]
		}
	case compute.OpTypeSub:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(a[i:]).Sub(simd.LoadFloat32s(b[i:])).Store(out[i:])
			simd.LoadFloat32s(a[i+vLen:]).Sub(simd.LoadFloat32s(b[i+vLen:])).Store(out[i+vLen:])
			simd.LoadFloat32s(a[i+2*vLen:]).Sub(simd.LoadFloat32s(b[i+2*vLen:])).Store(out[i+2*vLen:])
			simd.LoadFloat32s(a[i+3*vLen:]).Sub(simd.LoadFloat32s(b[i+3*vLen:])).Store(out[i+3*vLen:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(a[i:]).Sub(simd.LoadFloat32s(b[i:])).Store(out[i:])
		}
		for ; i < n; i++ {
			out[i] = a[i] - b[i]
		}
	case compute.OpTypeMul:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])).Store(out[i:])
			simd.LoadFloat32s(a[i+vLen:]).Mul(simd.LoadFloat32s(b[i+vLen:])).Store(out[i+vLen:])
			simd.LoadFloat32s(a[i+2*vLen:]).Mul(simd.LoadFloat32s(b[i+2*vLen:])).Store(out[i+2*vLen:])
			simd.LoadFloat32s(a[i+3*vLen:]).Mul(simd.LoadFloat32s(b[i+3*vLen:])).Store(out[i+3*vLen:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])).Store(out[i:])
		}
		for ; i < n; i++ {
			out[i] = a[i] * b[i]
		}
	case compute.OpTypeDiv:
		for ; i+vLen4 <= n; i += vLen4 {
			simd.LoadFloat32s(a[i:]).Div(simd.LoadFloat32s(b[i:])).Store(out[i:])
			simd.LoadFloat32s(a[i+vLen:]).Div(simd.LoadFloat32s(b[i+vLen:])).Store(out[i+vLen:])
			simd.LoadFloat32s(a[i+2*vLen:]).Div(simd.LoadFloat32s(b[i+2*vLen:])).Store(out[i+2*vLen:])
			simd.LoadFloat32s(a[i+3*vLen:]).Div(simd.LoadFloat32s(b[i+3*vLen:])).Store(out[i+3*vLen:])
		}
		for ; i+vLen <= n; i += vLen {
			simd.LoadFloat32s(a[i:]).Div(simd.LoadFloat32s(b[i:])).Store(out[i:])
		}
		for ; i < n; i++ {
			out[i] = a[i] / b[i]
		}
	}
}

func nchwcBinaryChanBlockSIMD(xBlk, oBlk, cVec []float32, hw, cBlk int, op compute.OpType, lhsBlocked bool) {
	vLen := simd.BroadcastFloat32s(0).Len()
	nElems := hw * cBlk

	// Fast path 1: vLen == cBlk (AVX-512 cBlk=16, AVX2 cBlk=8, NEON cBlk=4) or
	// cBlk divides vLen (e.g., AVX2 cBlk=8 on AVX-512 hardware where vLen=16).
	// Replicating cVec into a single vLen register allows flat 4x-unrolled streaming.
	if vLen >= cBlk && vLen%cBlk == 0 && vLen <= 32 {
		var repBuf [32]float32
		for off := 0; off < vLen; off += cBlk {
			copy(repBuf[off:off+cBlk], cVec[:cBlk])
		}
		vc := simd.LoadFloat32s(repBuf[:vLen])
		vLen4 := 4 * vLen
		i := 0
		switch op {
		case compute.OpTypeAdd:
			for ; i+vLen4 <= nElems; i += vLen4 {
				simd.LoadFloat32s(xBlk[i:]).Add(vc).Store(oBlk[i:])
				simd.LoadFloat32s(xBlk[i+vLen:]).Add(vc).Store(oBlk[i+vLen:])
				simd.LoadFloat32s(xBlk[i+2*vLen:]).Add(vc).Store(oBlk[i+2*vLen:])
				simd.LoadFloat32s(xBlk[i+3*vLen:]).Add(vc).Store(oBlk[i+3*vLen:])
			}
			for ; i+vLen <= nElems; i += vLen {
				simd.LoadFloat32s(xBlk[i:]).Add(vc).Store(oBlk[i:])
			}
		case compute.OpTypeMul:
			for ; i+vLen4 <= nElems; i += vLen4 {
				simd.LoadFloat32s(xBlk[i:]).Mul(vc).Store(oBlk[i:])
				simd.LoadFloat32s(xBlk[i+vLen:]).Mul(vc).Store(oBlk[i+vLen:])
				simd.LoadFloat32s(xBlk[i+2*vLen:]).Mul(vc).Store(oBlk[i+2*vLen:])
				simd.LoadFloat32s(xBlk[i+3*vLen:]).Mul(vc).Store(oBlk[i+3*vLen:])
			}
			for ; i+vLen <= nElems; i += vLen {
				simd.LoadFloat32s(xBlk[i:]).Mul(vc).Store(oBlk[i:])
			}
		case compute.OpTypeSub:
			if lhsBlocked {
				for ; i+vLen4 <= nElems; i += vLen4 {
					simd.LoadFloat32s(xBlk[i:]).Sub(vc).Store(oBlk[i:])
					simd.LoadFloat32s(xBlk[i+vLen:]).Sub(vc).Store(oBlk[i+vLen:])
					simd.LoadFloat32s(xBlk[i+2*vLen:]).Sub(vc).Store(oBlk[i+2*vLen:])
					simd.LoadFloat32s(xBlk[i+3*vLen:]).Sub(vc).Store(oBlk[i+3*vLen:])
				}
				for ; i+vLen <= nElems; i += vLen {
					simd.LoadFloat32s(xBlk[i:]).Sub(vc).Store(oBlk[i:])
				}
			} else {
				for ; i+vLen4 <= nElems; i += vLen4 {
					vc.Sub(simd.LoadFloat32s(xBlk[i:])).Store(oBlk[i:])
					vc.Sub(simd.LoadFloat32s(xBlk[i+vLen:])).Store(oBlk[i+vLen:])
					vc.Sub(simd.LoadFloat32s(xBlk[i+2*vLen:])).Store(oBlk[i+2*vLen:])
					vc.Sub(simd.LoadFloat32s(xBlk[i+3*vLen:])).Store(oBlk[i+3*vLen:])
				}
				for ; i+vLen <= nElems; i += vLen {
					vc.Sub(simd.LoadFloat32s(xBlk[i:])).Store(oBlk[i:])
				}
			}
		case compute.OpTypeDiv:
			if lhsBlocked {
				for ; i+vLen4 <= nElems; i += vLen4 {
					simd.LoadFloat32s(xBlk[i:]).Div(vc).Store(oBlk[i:])
					simd.LoadFloat32s(xBlk[i+vLen:]).Div(vc).Store(oBlk[i+vLen:])
					simd.LoadFloat32s(xBlk[i+2*vLen:]).Div(vc).Store(oBlk[i+2*vLen:])
					simd.LoadFloat32s(xBlk[i+3*vLen:]).Div(vc).Store(oBlk[i+3*vLen:])
				}
				for ; i+vLen <= nElems; i += vLen {
					simd.LoadFloat32s(xBlk[i:]).Div(vc).Store(oBlk[i:])
				}
			} else {
				for ; i+vLen4 <= nElems; i += vLen4 {
					vc.Div(simd.LoadFloat32s(xBlk[i:])).Store(oBlk[i:])
					vc.Div(simd.LoadFloat32s(xBlk[i+vLen:])).Store(oBlk[i+vLen:])
					vc.Div(simd.LoadFloat32s(xBlk[i+2*vLen:])).Store(oBlk[i+2*vLen:])
					vc.Div(simd.LoadFloat32s(xBlk[i+3*vLen:])).Store(oBlk[i+3*vLen:])
				}
				for ; i+vLen <= nElems; i += vLen {
					vc.Div(simd.LoadFloat32s(xBlk[i:])).Store(oBlk[i:])
				}
			}
		}
		if i < nElems {
			remPixels := (nElems - i) / cBlk
			nchwcBinaryChanBlockScalar(xBlk[i:], oBlk[i:], cVec, remPixels, cBlk, op, lhsBlocked)
		}
		return
	}

	// Fast path 2: cBlk == 2*vLen (e.g., ARM64 NEON cBlk=8, vLen=4).
	if cBlk == 2*vLen {
		vc0 := simd.LoadFloat32s(cVec[0:])
		vc1 := simd.LoadFloat32s(cVec[vLen:])
		switch op {
		case compute.OpTypeAdd:
			for p := 0; p < nElems; p += cBlk {
				simd.LoadFloat32s(xBlk[p:]).Add(vc0).Store(oBlk[p:])
				simd.LoadFloat32s(xBlk[p+vLen:]).Add(vc1).Store(oBlk[p+vLen:])
			}
		case compute.OpTypeMul:
			for p := 0; p < nElems; p += cBlk {
				simd.LoadFloat32s(xBlk[p:]).Mul(vc0).Store(oBlk[p:])
				simd.LoadFloat32s(xBlk[p+vLen:]).Mul(vc1).Store(oBlk[p+vLen:])
			}
		case compute.OpTypeSub:
			if lhsBlocked {
				for p := 0; p < nElems; p += cBlk {
					simd.LoadFloat32s(xBlk[p:]).Sub(vc0).Store(oBlk[p:])
					simd.LoadFloat32s(xBlk[p+vLen:]).Sub(vc1).Store(oBlk[p+vLen:])
				}
			} else {
				for p := 0; p < nElems; p += cBlk {
					vc0.Sub(simd.LoadFloat32s(xBlk[p:])).Store(oBlk[p:])
					vc1.Sub(simd.LoadFloat32s(xBlk[p+vLen:])).Store(oBlk[p+vLen:])
				}
			}
		case compute.OpTypeDiv:
			if lhsBlocked {
				for p := 0; p < nElems; p += cBlk {
					simd.LoadFloat32s(xBlk[p:]).Div(vc0).Store(oBlk[p:])
					simd.LoadFloat32s(xBlk[p+vLen:]).Div(vc1).Store(oBlk[p+vLen:])
				}
			} else {
				for p := 0; p < nElems; p += cBlk {
					vc0.Div(simd.LoadFloat32s(xBlk[p:])).Store(oBlk[p:])
					vc1.Div(simd.LoadFloat32s(xBlk[p+vLen:])).Store(oBlk[p+vLen:])
				}
			}
		}
		return
	}

	// Fast path 3: cBlk == 4*vLen (e.g., ARM64 SME cBlk=16, vLen=4).
	if cBlk == 4*vLen {
		vc0 := simd.LoadFloat32s(cVec[0:])
		vc1 := simd.LoadFloat32s(cVec[vLen:])
		vc2 := simd.LoadFloat32s(cVec[2*vLen:])
		vc3 := simd.LoadFloat32s(cVec[3*vLen:])
		switch op {
		case compute.OpTypeAdd:
			for p := 0; p < nElems; p += cBlk {
				simd.LoadFloat32s(xBlk[p:]).Add(vc0).Store(oBlk[p:])
				simd.LoadFloat32s(xBlk[p+vLen:]).Add(vc1).Store(oBlk[p+vLen:])
				simd.LoadFloat32s(xBlk[p+2*vLen:]).Add(vc2).Store(oBlk[p+2*vLen:])
				simd.LoadFloat32s(xBlk[p+3*vLen:]).Add(vc3).Store(oBlk[p+3*vLen:])
			}
		case compute.OpTypeMul:
			for p := 0; p < nElems; p += cBlk {
				simd.LoadFloat32s(xBlk[p:]).Mul(vc0).Store(oBlk[p:])
				simd.LoadFloat32s(xBlk[p+vLen:]).Mul(vc1).Store(oBlk[p+vLen:])
				simd.LoadFloat32s(xBlk[p+2*vLen:]).Mul(vc2).Store(oBlk[p+2*vLen:])
				simd.LoadFloat32s(xBlk[p+3*vLen:]).Mul(vc3).Store(oBlk[p+3*vLen:])
			}
		case compute.OpTypeSub:
			if lhsBlocked {
				for p := 0; p < nElems; p += cBlk {
					simd.LoadFloat32s(xBlk[p:]).Sub(vc0).Store(oBlk[p:])
					simd.LoadFloat32s(xBlk[p+vLen:]).Sub(vc1).Store(oBlk[p+vLen:])
					simd.LoadFloat32s(xBlk[p+2*vLen:]).Sub(vc2).Store(oBlk[p+2*vLen:])
					simd.LoadFloat32s(xBlk[p+3*vLen:]).Sub(vc3).Store(oBlk[p+3*vLen:])
				}
			} else {
				for p := 0; p < nElems; p += cBlk {
					vc0.Sub(simd.LoadFloat32s(xBlk[p:])).Store(oBlk[p:])
					vc1.Sub(simd.LoadFloat32s(xBlk[p+vLen:])).Store(oBlk[p+vLen:])
					vc2.Sub(simd.LoadFloat32s(xBlk[p+2*vLen:])).Store(oBlk[p+2*vLen:])
					vc3.Sub(simd.LoadFloat32s(xBlk[p+3*vLen:])).Store(oBlk[p+3*vLen:])
				}
			}
		case compute.OpTypeDiv:
			if lhsBlocked {
				for p := 0; p < nElems; p += cBlk {
					simd.LoadFloat32s(xBlk[p:]).Div(vc0).Store(oBlk[p:])
					simd.LoadFloat32s(xBlk[p+vLen:]).Div(vc1).Store(oBlk[p+vLen:])
					simd.LoadFloat32s(xBlk[p+2*vLen:]).Div(vc2).Store(oBlk[p+2*vLen:])
					simd.LoadFloat32s(xBlk[p+3*vLen:]).Div(vc3).Store(oBlk[p+3*vLen:])
				}
			} else {
				for p := 0; p < nElems; p += cBlk {
					vc0.Div(simd.LoadFloat32s(xBlk[p:])).Store(oBlk[p:])
					vc1.Div(simd.LoadFloat32s(xBlk[p+vLen:])).Store(oBlk[p+vLen:])
					vc2.Div(simd.LoadFloat32s(xBlk[p+2*vLen:])).Store(oBlk[p+2*vLen:])
					vc3.Div(simd.LoadFloat32s(xBlk[p+3*vLen:])).Store(oBlk[p+3*vLen:])
				}
			}
		}
		return
	}

	nchwcBinaryChanBlockScalar(xBlk, oBlk, cVec, hw, cBlk, op, lhsBlocked)
}
