// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import "unsafe"

//go:noescape
func reorderBlockToNCHW8cFullNEONAsm(src, dst unsafe.Pointer, hw int)

//go:noescape
func reorderBlockFromNCHW8cFullNEONAsm(src, dst unsafe.Pointer, hw int)

func reorderBlockToNCHW8cNEON(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	p := 0
	if validC == 8 && hw >= 4 {
		reorderBlockToNCHW8cFullNEONAsm(
			unsafe.Pointer(unsafe.SliceData(src)),
			unsafe.Pointer(unsafe.SliceData(dst)),
			hw,
		)
		p = hw &^ 3
	}
	if p < hw {
		if validC < 8 {
			clear(dst[p*8 : hw*8])
		}
		for c := range validC {
			srcRow := src[c*hw:]
			for px := p; px < hw; px++ {
				dst[px*8+c] = srcRow[px]
			}
		}
	}
}

func reorderBlockFromNCHW8cNEON(src, dst []float32, validC, hw int) {
	if hw <= 0 || validC <= 0 {
		return
	}
	p := 0
	if validC == 8 && hw >= 4 {
		reorderBlockFromNCHW8cFullNEONAsm(
			unsafe.Pointer(unsafe.SliceData(src)),
			unsafe.Pointer(unsafe.SliceData(dst)),
			hw,
		)
		p = hw &^ 3
	}
	if p < hw {
		for c := range validC {
			dstRow := dst[c*hw:]
			for px := p; px < hw; px++ {
				dstRow[px] = src[px*8+c]
			}
		}
	}
}
