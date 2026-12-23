// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package fusedops

import (
	"simd/archsimd"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	switch {
	case gobackend.IsAVX512Allowed:
		ropeInterleavedFloat32Fn = ropeInterleavedFloat32AVX512
	case gobackend.IsAVX2Allowed && archsimd.X86.FMA():
		ropeInterleavedFloat32Fn = ropeInterleavedFloat32AVX2
	}
}

var (
	ropeDupLo16 = [16]uint32{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7}
	ropeDupHi16 = [16]uint32{8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15}
	ropeDupLo8  = [8]uint32{0, 0, 1, 1, 2, 2, 3, 3}
	ropeDupHi8  = [8]uint32{4, 4, 5, 5, 6, 6, 7, 7}

	// Sign-bit XOR masks for interleaved RoPE:
	//   forward:  even = x0*c + x1*(-s), odd = x1*c + x0*(+s)  -> flip sign on even lanes
	//   inverse:  even = x0*c + x1*(+s), odd = x1*c + x0*(-s)  -> flip sign on odd lanes
	ropeSignFwd16 = [16]uint32{
		0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0,
		0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0,
	}
	ropeSignInv16 = [16]uint32{
		0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000,
		0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000,
	}
	ropeSignFwd8 = [8]uint32{0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0}
	ropeSignInv8 = [8]uint32{0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000}
)

// ropeInterleavedFloat32AVX512 applies interleaved RoPE to x[0:2*halfDim] -> out[0:2*halfDim]
// using cos[0:halfDim] and sin[0:halfDim] with AVX-512 VPERMPS + VSHUFPS + VPXORD + VFMADD213PS.
// Safe when x and out alias (in-place rotation).
func ropeInterleavedFloat32AVX512(x, cos, sin, out []float32, halfDim int, inverse bool) {
	if halfDim <= 0 {
		return
	}
	_ = x[2*halfDim-1]
	_ = out[2*halfDim-1]
	_ = cos[halfDim-1]
	_ = sin[halfDim-1]

	dupLo := archsimd.LoadUint32x16Array(&ropeDupLo16)
	dupHi := archsimd.LoadUint32x16Array(&ropeDupHi16)
	var signMask archsimd.Uint32x16
	if !inverse {
		signMask = archsimd.LoadUint32x16Array(&ropeSignFwd16)
	} else {
		signMask = archsimd.LoadUint32x16Array(&ropeSignInv16)
	}

	xBase := unsafe.Pointer(unsafe.SliceData(x))
	outBase := unsafe.Pointer(unsafe.SliceData(out))
	cosBase := unsafe.Pointer(unsafe.SliceData(cos))
	sinBase := unsafe.Pointer(unsafe.SliceData(sin))

	i := 0
	for ; i+16 <= halfDim; i += 16 {
		csOff := uintptr(i) * 4
		xOff := uintptr(i) * 8
		vc := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(cosBase, csOff)))
		vs := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(sinBase, csOff)))

		vcLo := vc.Permute(dupLo)
		vsLo := vs.Permute(dupLo).AsUint32x16().Xor(signMask).AsFloat32x16()
		vx0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(xBase, xOff)))
		vx0Swap := vx0.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx0)
		vx0.MulAdd(vcLo, vx0Swap.Mul(vsLo)).StoreArray((*[16]float32)(unsafe.Add(outBase, xOff)))

		vcHi := vc.Permute(dupHi)
		vsHi := vs.Permute(dupHi).AsUint32x16().Xor(signMask).AsFloat32x16()
		vx1 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(xBase, xOff+64)))
		vx1Swap := vx1.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx1)
		vx1.MulAdd(vcHi, vx1Swap.Mul(vsHi)).StoreArray((*[16]float32)(unsafe.Add(outBase, xOff+64)))
	}
	if i+8 <= halfDim {
		csOff := uintptr(i) * 4
		xOff := uintptr(i) * 8
		var vc, vs archsimd.Float32x16
		vc = vc.SetLo(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(cosBase, csOff))))
		vs = vs.SetLo(archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(sinBase, csOff))))
		vcLo := vc.Permute(dupLo)
		vsLo := vs.Permute(dupLo).AsUint32x16().Xor(signMask).AsFloat32x16()
		vx0 := archsimd.LoadFloat32x16Array((*[16]float32)(unsafe.Add(xBase, xOff)))
		vx0Swap := vx0.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx0)
		vx0.MulAdd(vcLo, vx0Swap.Mul(vsLo)).StoreArray((*[16]float32)(unsafe.Add(outBase, xOff)))
		i += 8
	}
	if !inverse {
		for ; i < halfDim; i++ {
			a, b := x[2*i], x[2*i+1]
			c, s := cos[i], sin[i]
			out[2*i] = a*c - b*s
			out[2*i+1] = a*s + b*c
		}
	} else {
		for ; i < halfDim; i++ {
			a, b := x[2*i], x[2*i+1]
			c, s := cos[i], sin[i]
			out[2*i] = a*c + b*s
			out[2*i+1] = b*c - a*s
		}
	}
}

// ropeInterleavedFloat32AVX2 applies interleaved RoPE to x[0:2*halfDim] -> out[0:2*halfDim]
// using cos[0:halfDim] and sin[0:halfDim] with AVX2+FMA VPERMPS + VSHUFPS + VPXOR + VFMADD213PS.
// Safe when x and out alias (in-place rotation).
func ropeInterleavedFloat32AVX2(x, cos, sin, out []float32, halfDim int, inverse bool) {
	if halfDim <= 0 {
		return
	}
	_ = x[2*halfDim-1]
	_ = out[2*halfDim-1]
	_ = cos[halfDim-1]
	_ = sin[halfDim-1]

	dupLo := archsimd.LoadUint32x8Array(&ropeDupLo8)
	dupHi := archsimd.LoadUint32x8Array(&ropeDupHi8)
	var signMask archsimd.Uint32x8
	if !inverse {
		signMask = archsimd.LoadUint32x8Array(&ropeSignFwd8)
	} else {
		signMask = archsimd.LoadUint32x8Array(&ropeSignInv8)
	}

	xBase := unsafe.Pointer(unsafe.SliceData(x))
	outBase := unsafe.Pointer(unsafe.SliceData(out))
	cosBase := unsafe.Pointer(unsafe.SliceData(cos))
	sinBase := unsafe.Pointer(unsafe.SliceData(sin))

	i := 0
	for ; i+8 <= halfDim; i += 8 {
		csOff := uintptr(i) * 4
		xOff := uintptr(i) * 8
		vc := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(cosBase, csOff)))
		vs := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(sinBase, csOff)))

		vcLo := vc.Permute(dupLo)
		vsLo := vs.Permute(dupLo).AsUint32x8().Xor(signMask).AsFloat32x8()
		vx0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(xBase, xOff)))
		vx0Swap := vx0.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx0)
		vx0.MulAdd(vcLo, vx0Swap.Mul(vsLo)).StoreArray((*[8]float32)(unsafe.Add(outBase, xOff)))

		vcHi := vc.Permute(dupHi)
		vsHi := vs.Permute(dupHi).AsUint32x8().Xor(signMask).AsFloat32x8()
		vx1 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(xBase, xOff+32)))
		vx1Swap := vx1.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx1)
		vx1.MulAdd(vcHi, vx1Swap.Mul(vsHi)).StoreArray((*[8]float32)(unsafe.Add(outBase, xOff+32)))
	}
	if i+4 <= halfDim {
		csOff := uintptr(i) * 4
		xOff := uintptr(i) * 8
		var vc, vs archsimd.Float32x8
		vc = vc.SetLo(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(cosBase, csOff))))
		vs = vs.SetLo(archsimd.LoadFloat32x4Array((*[4]float32)(unsafe.Add(sinBase, csOff))))
		vcLo := vc.Permute(dupLo)
		vsLo := vs.Permute(dupLo).AsUint32x8().Xor(signMask).AsFloat32x8()
		vx0 := archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(xBase, xOff)))
		vx0Swap := vx0.ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx0)
		vx0.MulAdd(vcLo, vx0Swap.Mul(vsLo)).StoreArray((*[8]float32)(unsafe.Add(outBase, xOff)))
		i += 4
	}
	if !inverse {
		for ; i < halfDim; i++ {
			a, b := x[2*i], x[2*i+1]
			c, s := cos[i], sin[i]
			out[2*i] = a*c - b*s
			out[2*i+1] = a*s + b*c
		}
	} else {
		for ; i < halfDim; i++ {
			a, b := x[2*i], x[2*i+1]
			c, s := cos[i], sin[i]
			out[2*i] = a*c + b*s
			out[2*i+1] = b*c - a*s
		}
	}
}
