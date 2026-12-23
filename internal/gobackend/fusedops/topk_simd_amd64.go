// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package fusedops

import (
	"math/bits"
	"simd/archsimd"

	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	if gobackend.IsAVX512Allowed {
		scanTopKFloat32RangeFn = scanTopKFloat32RangeAVX512
	} else if gobackend.IsAVX2Allowed {
		scanTopKFloat32RangeFn = scanTopKFloat32RangeAVX2
	}
}

// scanTopKFloat32RangeAVX512 scans vals[0..n-1] (representing logical indices baseIdx..baseIdx+n-1)
// into an already-sorted top-k buffer buf[:k] using 4x16 (64-float) AVX-512 threshold pruning.
// Because scanning proceeds strictly in ascending index order, once buf[k-1].val is non-NaN,
// any subsequent element with v == buf[k-1].val has a larger index and can never beat buf[k-1],
// and NaN ranks last; therefore strict Greater (largest) / Less (smallest) is exact.
func scanTopKFloat32RangeAVX512(vals []float32, baseIdx int, buf []topKItem[float32], k int, smallest bool) {
	n := len(vals)
	i := 0
	// Advance scalar until buf[k-1] is non-NaN (NaN ranks last, so any non-NaN beats it).
	for i < n && buf[k-1].val != buf[k-1].val {
		v := vals[i]
		idx := int32(baseIdx + i)
		if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, smallest) {
			insertTopKF32(buf, k, v, idx, smallest)
		}
		i++
	}
	if i >= n {
		return
	}

	vThresh := archsimd.BroadcastFloat32x16(buf[k-1].val)
	if !smallest {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(vals[i : i+16])
			v1 := archsimd.LoadFloat32x16(vals[i+16 : i+32])
			v2 := archsimd.LoadFloat32x16(vals[i+32 : i+48])
			v3 := archsimd.LoadFloat32x16(vals[i+48 : i+64])
			m0 := v0.Greater(vThresh)
			m1 := v1.Greater(vThresh)
			m2 := v2.Greater(vThresh)
			m3 := v3.Greater(vThresh)
			if m0.Or(m1).Or(m2).Or(m3).ToBits() == 0 {
				continue
			}
			for chunk, mask := range [4]uint16{m0.ToBits(), m1.ToBits(), m2.ToBits(), m3.ToBits()} {
				off := i + chunk*16
				for mask != 0 {
					lane := bits.TrailingZeros16(mask)
					mask &= mask - 1
					pos := off + lane
					v := vals[pos]
					idx := int32(baseIdx + pos)
					if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, false) {
						insertTopKF32(buf, k, v, idx, false)
					}
				}
			}
			vThresh = archsimd.BroadcastFloat32x16(buf[k-1].val)
		}
		for ; i+16 <= n; i += 16 {
			m := archsimd.LoadFloat32x16(vals[i : i+16]).Greater(vThresh).ToBits()
			if m == 0 {
				continue
			}
			for m != 0 {
				lane := bits.TrailingZeros16(m)
				m &= m - 1
				pos := i + lane
				v := vals[pos]
				idx := int32(baseIdx + pos)
				if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, false) {
					insertTopKF32(buf, k, v, idx, false)
				}
			}
			vThresh = archsimd.BroadcastFloat32x16(buf[k-1].val)
		}
	} else {
		for ; i+64 <= n; i += 64 {
			v0 := archsimd.LoadFloat32x16(vals[i : i+16])
			v1 := archsimd.LoadFloat32x16(vals[i+16 : i+32])
			v2 := archsimd.LoadFloat32x16(vals[i+32 : i+48])
			v3 := archsimd.LoadFloat32x16(vals[i+48 : i+64])
			m0 := v0.Less(vThresh)
			m1 := v1.Less(vThresh)
			m2 := v2.Less(vThresh)
			m3 := v3.Less(vThresh)
			if m0.Or(m1).Or(m2).Or(m3).ToBits() == 0 {
				continue
			}
			for chunk, mask := range [4]uint16{m0.ToBits(), m1.ToBits(), m2.ToBits(), m3.ToBits()} {
				off := i + chunk*16
				for mask != 0 {
					lane := bits.TrailingZeros16(mask)
					mask &= mask - 1
					pos := off + lane
					v := vals[pos]
					idx := int32(baseIdx + pos)
					if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, true) {
						insertTopKF32(buf, k, v, idx, true)
					}
				}
			}
			vThresh = archsimd.BroadcastFloat32x16(buf[k-1].val)
		}
		for ; i+16 <= n; i += 16 {
			m := archsimd.LoadFloat32x16(vals[i : i+16]).Less(vThresh).ToBits()
			if m == 0 {
				continue
			}
			for m != 0 {
				lane := bits.TrailingZeros16(m)
				m &= m - 1
				pos := i + lane
				v := vals[pos]
				idx := int32(baseIdx + pos)
				if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, true) {
					insertTopKF32(buf, k, v, idx, true)
				}
			}
			vThresh = archsimd.BroadcastFloat32x16(buf[k-1].val)
		}
	}
	for ; i < n; i++ {
		v := vals[i]
		idx := int32(baseIdx + i)
		if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, smallest) {
			insertTopKF32(buf, k, v, idx, smallest)
		}
	}
}

func scanTopKFloat32RangeAVX2(vals []float32, baseIdx int, buf []topKItem[float32], k int, smallest bool) {
	n := len(vals)
	i := 0
	for i < n && buf[k-1].val != buf[k-1].val {
		v := vals[i]
		idx := int32(baseIdx + i)
		if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, smallest) {
			insertTopKF32(buf, k, v, idx, smallest)
		}
		i++
	}
	if i >= n {
		return
	}

	vThresh := archsimd.BroadcastFloat32x8(buf[k-1].val)
	if !smallest {
		for ; i+32 <= n; i += 32 {
			v0 := archsimd.LoadFloat32x8(vals[i : i+8])
			v1 := archsimd.LoadFloat32x8(vals[i+8 : i+16])
			v2 := archsimd.LoadFloat32x8(vals[i+16 : i+24])
			v3 := archsimd.LoadFloat32x8(vals[i+24 : i+32])
			m0 := v0.Greater(vThresh)
			m1 := v1.Greater(vThresh)
			m2 := v2.Greater(vThresh)
			m3 := v3.Greater(vThresh)
			if m0.Or(m1).Or(m2).Or(m3).ToBits() == 0 {
				continue
			}
			for chunk, mask := range [4]uint8{m0.ToBits(), m1.ToBits(), m2.ToBits(), m3.ToBits()} {
				off := i + chunk*8
				for mask != 0 {
					lane := bits.TrailingZeros8(mask)
					mask &= mask - 1
					pos := off + lane
					v := vals[pos]
					idx := int32(baseIdx + pos)
					if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, false) {
						insertTopKF32(buf, k, v, idx, false)
					}
				}
			}
			vThresh = archsimd.BroadcastFloat32x8(buf[k-1].val)
		}
		for ; i+8 <= n; i += 8 {
			m := archsimd.LoadFloat32x8(vals[i : i+8]).Greater(vThresh).ToBits()
			if m == 0 {
				continue
			}
			for m != 0 {
				lane := bits.TrailingZeros8(m)
				m &= m - 1
				pos := i + lane
				v := vals[pos]
				idx := int32(baseIdx + pos)
				if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, false) {
					insertTopKF32(buf, k, v, idx, false)
				}
			}
			vThresh = archsimd.BroadcastFloat32x8(buf[k-1].val)
		}
	} else {
		for ; i+32 <= n; i += 32 {
			v0 := archsimd.LoadFloat32x8(vals[i : i+8])
			v1 := archsimd.LoadFloat32x8(vals[i+8 : i+16])
			v2 := archsimd.LoadFloat32x8(vals[i+16 : i+24])
			v3 := archsimd.LoadFloat32x8(vals[i+24 : i+32])
			m0 := v0.Less(vThresh)
			m1 := v1.Less(vThresh)
			m2 := v2.Less(vThresh)
			m3 := v3.Less(vThresh)
			if m0.Or(m1).Or(m2).Or(m3).ToBits() == 0 {
				continue
			}
			for chunk, mask := range [4]uint8{m0.ToBits(), m1.ToBits(), m2.ToBits(), m3.ToBits()} {
				off := i + chunk*8
				for mask != 0 {
					lane := bits.TrailingZeros8(mask)
					mask &= mask - 1
					pos := off + lane
					v := vals[pos]
					idx := int32(baseIdx + pos)
					if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, true) {
						insertTopKF32(buf, k, v, idx, true)
					}
				}
			}
			vThresh = archsimd.BroadcastFloat32x8(buf[k-1].val)
		}
		for ; i+8 <= n; i += 8 {
			m := archsimd.LoadFloat32x8(vals[i : i+8]).Less(vThresh).ToBits()
			if m == 0 {
				continue
			}
			for m != 0 {
				lane := bits.TrailingZeros8(m)
				m &= m - 1
				pos := i + lane
				v := vals[pos]
				idx := int32(baseIdx + pos)
				if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, true) {
					insertTopKF32(buf, k, v, idx, true)
				}
			}
			vThresh = archsimd.BroadcastFloat32x8(buf[k-1].val)
		}
	}
	for ; i < n; i++ {
		v := vals[i]
		idx := int32(baseIdx + i)
		if topKBetter(v, idx, buf[k-1].val, buf[k-1].idx, smallest) {
			insertTopKF32(buf, k, v, idx, smallest)
		}
	}
}
