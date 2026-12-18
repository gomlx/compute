// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package ops

import (
	"simd"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
)

func init() {
	ConvertDTypePairMap.Register(dtypes.Int32, dtypes.Float32, PrioritySIMD, execConvertInt32ToFloat32SIMD)
	ConvertDTypePairMap.Register(dtypes.Float32, dtypes.Int32, PrioritySIMD, execConvertFloat32ToInt32SIMD)
}

func execConvertInt32ToFloat32SIMD(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]int32)
	dst := output.Flat.([]float32)
	n := len(src)
	vLen := simd.BroadcastInt32s(0).Len()
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		simd.LoadInt32s(src[i:]).ConvertToFloat32().Store(dst[i:])
		simd.LoadInt32s(src[i+vLen:]).ConvertToFloat32().Store(dst[i+vLen:])
		simd.LoadInt32s(src[i+2*vLen:]).ConvertToFloat32().Store(dst[i+2*vLen:])
		simd.LoadInt32s(src[i+3*vLen:]).ConvertToFloat32().Store(dst[i+3*vLen:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadInt32s(src[i:]).ConvertToFloat32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = float32(src[i])
	}
}

func execConvertFloat32ToInt32SIMD(operand, output *gobackend.Buffer) {
	src := operand.Flat.([]float32)
	dst := output.Flat.([]int32)
	n := len(src)
	vLen := simd.BroadcastFloat32s(0).Len()
	vLen4 := 4 * vLen
	i := 0
	for ; i+vLen4 <= n; i += vLen4 {
		simd.LoadFloat32s(src[i:]).ConvertToInt32().Store(dst[i:])
		simd.LoadFloat32s(src[i+vLen:]).ConvertToInt32().Store(dst[i+vLen:])
		simd.LoadFloat32s(src[i+2*vLen:]).ConvertToInt32().Store(dst[i+2*vLen:])
		simd.LoadFloat32s(src[i+3*vLen:]).ConvertToInt32().Store(dst[i+3*vLen:])
	}
	for ; i+vLen <= n; i += vLen {
		simd.LoadFloat32s(src[i:]).ConvertToInt32().Store(dst[i:])
	}
	for ; i < n; i++ {
		dst[i] = int32(src[i])
	}
}
