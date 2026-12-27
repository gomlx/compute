// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package activations

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/fastmath"
	"github.com/gomlx/compute/internal/gobackend"
)

const PriorityNoSIMD = gobackend.PriorityGeneric

var (
	// NoSIMDSimpleMetadata holds metadata for lightweight element-wise non-SIMD kernels
	// (e.g., Relu, LeakyRelu, HardSigmoid, HardSwish).
	NoSIMDSimpleMetadata = KernelMetadata{MinParallelChunk: 8192}

	// NoSIMDTranscendentalMetadata holds metadata for transcendental non-SIMD kernels
	// (e.g., Gelu, Sigmoid, Tanh, Silu, Selu, SwiGLU) that call math.Erf / math.Exp / math.Tanh.
	NoSIMDTranscendentalMetadata = KernelMetadata{MinParallelChunk: 2048}
)

func init() {
	registerNoSIMD()
}

func registerNoSIMD() {
	// Float32
	RegisterKernel[float32]("nosimd:relu", compute.ActivationRelu, ReluNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float32]("nosimd:sigmoid", compute.ActivationSigmoid, SigmoidNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float32]("nosimd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float32]("nosimd:selu", compute.ActivationSelu, SeluNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:silu", compute.ActivationSilu, SiluNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:hardswish", compute.ActivationHardSwish, HardSwishNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float32]("nosimd:tanh", compute.ActivationTanh, TanhNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:gelu", compute.ActivationGelu, GeluExactNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:geluapprox", compute.ActivationGeluApproximate, GeluApproxNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:softplus", compute.ActivationSoftplus, SoftplusNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float32]("nosimd:relu2", compute.ActivationRelu2, Relu2NoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// Float64
	RegisterKernel[float64]("nosimd:relu", compute.ActivationRelu, ReluNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float64]("nosimd:sigmoid", compute.ActivationSigmoid, SigmoidNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float64]("nosimd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float64]("nosimd:selu", compute.ActivationSelu, SeluNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:silu", compute.ActivationSilu, SiluNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:hardswish", compute.ActivationHardSwish, HardSwishNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float64]("nosimd:tanh", compute.ActivationTanh, TanhNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:gelu", compute.ActivationGelu, GeluExactNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:geluapprox", compute.ActivationGeluApproximate, GeluApproxNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:softplus", compute.ActivationSoftplus, SoftplusNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float64]("nosimd:relu2", compute.ActivationRelu2, Relu2NoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// BFloat16
	RegisterKernel[bfloat16.BFloat16]("nosimd:relu", compute.ActivationRelu, ReluBF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:sigmoid", compute.ActivationSigmoid, sigmoidBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:hardsigmoid", compute.ActivationHardSigmoid, hardSigmoidBF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:leakyrelu", compute.ActivationLeakyRelu, leakyReluBF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:selu", compute.ActivationSelu, seluBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:silu", compute.ActivationSilu, SiluBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:hardswish", compute.ActivationHardSwish, hardSwishBF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:tanh", compute.ActivationTanh, tanhBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:gelu", compute.ActivationGelu, geluExactBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:geluapprox", compute.ActivationGeluApproximate, geluApproxBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:softplus", compute.ActivationSoftplus, softplusBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("nosimd:relu2", compute.ActivationRelu2, Relu2BF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// Float16
	RegisterKernel[float16.Float16]("nosimd:relu", compute.ActivationRelu, ReluF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("nosimd:sigmoid", compute.ActivationSigmoid, sigmoidF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:hardsigmoid", compute.ActivationHardSigmoid, hardSigmoidF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("nosimd:leakyrelu", compute.ActivationLeakyRelu, leakyReluF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("nosimd:selu", compute.ActivationSelu, seluF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:silu", compute.ActivationSilu, SiluF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:hardswish", compute.ActivationHardSwish, hardSwishF16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("nosimd:tanh", compute.ActivationTanh, tanhF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:gelu", compute.ActivationGelu, geluExactF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:geluapprox", compute.ActivationGeluApproximate, geluApproxF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:softplus", compute.ActivationSoftplus, softplusF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("nosimd:relu2", compute.ActivationRelu2, Relu2F16NoSIMD, PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// SwiGLU
	RegisterSwiGLU[float32]("nosimd:swiglu", swigluNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLU[float64]("nosimd:swiglu", swigluNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLU[bfloat16.BFloat16]("nosimd:swiglu", swigluBF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLU[float16.Float16]("nosimd:swiglu", swigluF16NoSIMD, PriorityNoSIMD, &NoSIMDTranscendentalMetadata)

	// VJP Float32
	RegisterVJPKernel[float32]("nosimd:vjp_relu", compute.ActivationRelu, vjpReluNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_selu", compute.ActivationSelu, vjpSeluNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_silu", compute.ActivationSilu, VJPSiluNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishNoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_tanh", compute.ActivationTanh, vjpTanhNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_gelu", compute.ActivationGelu, vjpGeluExactNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("nosimd:vjp_relu2", compute.ActivationRelu2, vjpRelu2NoSIMD[float32], PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// VJP Float64
	RegisterVJPKernel[float64]("nosimd:vjp_relu", compute.ActivationRelu, vjpReluNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_selu", compute.ActivationSelu, vjpSeluNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_silu", compute.ActivationSilu, VJPSiluNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishNoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_tanh", compute.ActivationTanh, vjpTanhNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_gelu", compute.ActivationGelu, vjpGeluExactNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("nosimd:vjp_relu2", compute.ActivationRelu2, vjpRelu2NoSIMD[float64], PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// VJP BFloat16
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_relu", compute.ActivationRelu, MakeBF16VJPKernelFromF32(vjpReluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_sigmoid", compute.ActivationSigmoid, MakeBF16VJPKernelFromF32(vjpSigmoidNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_hardsigmoid", compute.ActivationHardSigmoid, MakeBF16VJPKernelFromF32(vjpHardSigmoidNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_leakyrelu", compute.ActivationLeakyRelu, MakeBF16VJPKernelFromF32(vjpLeakyReluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_selu", compute.ActivationSelu, MakeBF16VJPKernelFromF32(vjpSeluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_silu", compute.ActivationSilu, MakeBF16VJPKernelFromF32(VJPSiluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_hardswish", compute.ActivationHardSwish, MakeBF16VJPKernelFromF32(vjpHardSwishNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_tanh", compute.ActivationTanh, MakeBF16VJPKernelFromF32(vjpTanhNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_gelu", compute.ActivationGelu, MakeBF16VJPKernelFromF32(vjpGeluExactNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_geluapprox", compute.ActivationGeluApproximate, MakeBF16VJPKernelFromF32(vjpGeluApproxNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_softplus", compute.ActivationSoftplus, MakeBF16VJPKernelFromF32(vjpSoftplusNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("nosimd:vjp_relu2", compute.ActivationRelu2, MakeBF16VJPKernelFromF32(vjpRelu2NoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// VJP Float16
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_relu", compute.ActivationRelu, MakeF16VJPKernelFromF32(vjpReluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_sigmoid", compute.ActivationSigmoid, MakeF16VJPKernelFromF32(vjpSigmoidNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_hardsigmoid", compute.ActivationHardSigmoid, MakeF16VJPKernelFromF32(vjpHardSigmoidNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_leakyrelu", compute.ActivationLeakyRelu, MakeF16VJPKernelFromF32(vjpLeakyReluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_selu", compute.ActivationSelu, MakeF16VJPKernelFromF32(vjpSeluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_silu", compute.ActivationSilu, MakeF16VJPKernelFromF32(VJPSiluNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_hardswish", compute.ActivationHardSwish, MakeF16VJPKernelFromF32(vjpHardSwishNoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_tanh", compute.ActivationTanh, MakeF16VJPKernelFromF32(vjpTanhNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_gelu", compute.ActivationGelu, MakeF16VJPKernelFromF32(vjpGeluExactNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_geluapprox", compute.ActivationGeluApproximate, MakeF16VJPKernelFromF32(vjpGeluApproxNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_softplus", compute.ActivationSoftplus, MakeF16VJPKernelFromF32(vjpSoftplusNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("nosimd:vjp_relu2", compute.ActivationRelu2, MakeF16VJPKernelFromF32(vjpRelu2NoSIMD[float32]), PriorityNoSIMD, &NoSIMDSimpleMetadata)

	// VJP SwiGLU
	RegisterSwiGLUVJP[float32]("nosimd:vjp_swiglu", vjpSwiGLUNoSIMD[float32], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLUVJP[float64]("nosimd:vjp_swiglu", vjpSwiGLUNoSIMD[float64], PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLUVJP[bfloat16.BFloat16]("nosimd:vjp_swiglu", MakeBF16SwiGLUVJPFromF32(vjpSwiGLUNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
	RegisterSwiGLUVJP[float16.Float16]("nosimd:vjp_swiglu", MakeF16SwiGLUVJPFromF32(vjpSwiGLUNoSIMD[float32]), PriorityNoSIMD, &NoSIMDTranscendentalMetadata)
}

// Float32 / Float64 kernels:

func ReluNoSIMD[T float32 | float64](in, out []T) {
	for i, x := range in {
		if x < 0 {
			out[i] = 0
		} else {
			out[i] = x
		}
	}
}

func Relu2NoSIMD[T float32 | float64](in, out []T) {
	for i, x := range in {
		if x <= 0 {
			out[i] = 0
		} else {
			out[i] = x * x
		}
	}
}

func sigmoid32(x float32) float32 {
	if x >= 0 {
		return 1.0 / (1.0 + fastmath.Exp32(-x))
	}
	ex := fastmath.Exp32(x)
	return ex / (1.0 + ex)
}

func silu32(x float32) float32 {
	const minLogF = -88.02969187150841
	if x < minLogF {
		return 0
	}
	return x / (1.0 + fastmath.Exp32(-x))
}

func SigmoidNoSIMD[T float32 | float64](in, out []T) {
	if inF32, ok := any(in).([]float32); ok {
		outF32 := any(out).([]float32)
		for i, x := range inF32 {
			outF32[i] = sigmoid32(x)
		}
		return
	}
	for i, x := range in {
		out[i] = T(1.0 / (1.0 + math.Exp(float64(-x))))
	}
}

func HardSigmoidNoSIMD[T float32 | float64](in, out []T) {
	for i, x := range in {
		v := x*0.2 + 0.5
		if v < 0 {
			out[i] = 0
		} else if v > 1 {
			out[i] = 1
		} else {
			out[i] = v
		}
	}
}

func LeakyReluNoSIMD[T float32 | float64](in, out []T) {
	const alpha = 0.3
	for i, x := range in {
		if x >= 0 {
			out[i] = x
		} else {
			out[i] = T(alpha) * x
		}
	}
}

const (
	seluAlpha      = 1.6732632423543772848170429916717
	seluScale      = 1.0507009873554804934193349852946
	seluScaleAlpha = seluScale * seluAlpha
)

func SeluNoSIMD[T float32 | float64](in, out []T) {
	if inF32, ok := any(in).([]float32); ok {
		outF32 := any(out).([]float32)
		for i, x := range inF32 {
			if x > 0 {
				outF32[i] = float32(seluScale) * x
			} else {
				outF32[i] = float32(seluScaleAlpha) * (fastmath.Exp32(x) - 1.0)
			}
		}
		return
	}
	for i, x := range in {
		if x > 0 {
			out[i] = T(seluScale) * x
		} else {
			out[i] = T(seluScaleAlpha * (math.Exp(float64(x)) - 1.0))
		}
	}
}

func SiluNoSIMD[T float32 | float64](in, out []T) {
	if inF32, ok := any(in).([]float32); ok {
		outF32 := any(out).([]float32)
		for i, x := range inF32 {
			outF32[i] = silu32(x)
		}
		return
	}
	for i, x := range in {
		out[i] = x / (1.0 + T(math.Exp(float64(-x))))
	}
}

func HardSwishNoSIMD[T float32 | float64](in, out []T) {
	const scale = 1.0 / 6.0
	const bias = 0.5
	for i, x := range in {
		shapeX := min(max(x*scale+bias, 0), 1)
		out[i] = x * shapeX
	}
}

func TanhNoSIMD[T float32 | float64](in, out []T) {
	for i, x := range in {
		out[i] = T(math.Tanh(float64(x)))
	}
}

func GeluExactNoSIMD[T float32 | float64](in, out []T) {
	invSqrt2 := 1.0 / math.Sqrt2
	for i, x := range in {
		out[i] = x * 0.5 * T(1.0+math.Erf(float64(x)*invSqrt2))
	}
}

func GeluApproxNoSIMD[T float32 | float64](in, out []T) {
	sqrt2ByPi := T(math.Sqrt(2.0 / math.Pi))
	for i, x := range in {
		inner := sqrt2ByPi * (x + 0.044715*x*x*x)
		out[i] = x * 0.5 * (1.0 + T(math.Tanh(float64(inner))))
	}
}

func swigluNoSIMD[T float32 | float64](in, out []T, numRows, hiddenDim int) {
	if inF32, ok := any(in).([]float32); ok {
		outF32 := any(out).([]float32)
		for m := range numRows {
			inOffset := m * 2 * hiddenDim
			outOffset := m * hiddenDim
			for j := range hiddenDim {
				gate := inF32[inOffset+j]
				val := inF32[inOffset+hiddenDim+j]
				outF32[outOffset+j] = silu32(gate) * val
			}
		}
		return
	}
	for m := range numRows {
		inOffset := m * 2 * hiddenDim
		outOffset := m * hiddenDim
		for j := range hiddenDim {
			gate := in[inOffset+j]
			val := in[inOffset+hiddenDim+j]
			siluGate := gate / (1.0 + T(math.Exp(float64(-gate))))
			out[outOffset+j] = siluGate * val
		}
	}
}

// BFloat16 implementations:

func ReluBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		if v.Float32() < 0 {
			out[i] = bfloat16.BFloat16(0)
		} else {
			out[i] = v
		}
	}
}

func Relu2BF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		x := v.Float32()
		if x <= 0 {
			out[i] = bfloat16.BFloat16(0)
		} else {
			out[i] = bfloat16.FromFloat32(x * x)
		}
	}
}

func sigmoidBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		out[i] = bfloat16.FromFloat32(sigmoid32(v.Float32()))
	}
}

func hardSigmoidBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		x := v.Float32()
		val := min(max(x*0.2+0.5, 0), 1)
		out[i] = bfloat16.FromFloat32(val)
	}
}

func leakyReluBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		x := v.Float32()
		if x >= 0 {
			out[i] = v
		} else {
			out[i] = bfloat16.FromFloat32(0.3 * x)
		}
	}
}

func seluBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		x := v.Float32()
		var val float32
		if x > 0 {
			val = float32(seluScale) * x
		} else {
			val = float32(seluScaleAlpha) * (fastmath.Exp32(x) - 1.0)
		}
		out[i] = bfloat16.FromFloat32(val)
	}
}

func SiluBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		out[i] = bfloat16.FromFloat32(silu32(v.Float32()))
	}
}

func hardSwishBF16NoSIMD(in, out []bfloat16.BFloat16) {
	const scale = float32(1.0 / 6.0)
	const bias = float32(0.5)
	for i, v := range in {
		x := v.Float32()
		shapeX := min(max(x*scale+bias, 0), 1)
		out[i] = bfloat16.FromFloat32(x * shapeX)
	}
}

func tanhBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		val := float32(math.Tanh(float64(v.Float32())))
		out[i] = bfloat16.FromFloat32(val)
	}
}

func geluExactBF16NoSIMD(in, out []bfloat16.BFloat16) {
	invSqrt2 := 1.0 / math.Sqrt2
	for i, v := range in {
		x := v.Float32()
		val := x * 0.5 * float32(1.0+math.Erf(float64(x)*invSqrt2))
		out[i] = bfloat16.FromFloat32(val)
	}
}

func geluApproxBF16NoSIMD(in, out []bfloat16.BFloat16) {
	sqrt2ByPi := float32(math.Sqrt(2.0 / math.Pi))
	for i, v := range in {
		x := v.Float32()
		inner := sqrt2ByPi * (x + 0.044715*x*x*x)
		val := x * 0.5 * (1.0 + float32(math.Tanh(float64(inner))))
		out[i] = bfloat16.FromFloat32(val)
	}
}

func swigluBF16NoSIMD(in, out []bfloat16.BFloat16, numRows, hiddenDim int) {
	for m := range numRows {
		inOffset := m * 2 * hiddenDim
		outOffset := m * hiddenDim
		for j := range hiddenDim {
			gate := in[inOffset+j].Float32()
			val := in[inOffset+hiddenDim+j].Float32()
			out[outOffset+j] = bfloat16.FromFloat32(silu32(gate) * val)
		}
	}
}

// Float16 implementations:

func ReluF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		if v.Float32() < 0 {
			out[i] = float16.Float16(0)
		} else {
			out[i] = v
		}
	}
}

func Relu2F16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		x := v.Float32()
		if x <= 0 {
			out[i] = float16.Float16(0)
		} else {
			out[i] = float16.FromFloat32(x * x)
		}
	}
}

func sigmoidF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		out[i] = float16.FromFloat32(sigmoid32(v.Float32()))
	}
}

func hardSigmoidF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		x := v.Float32()
		val := min(max(x*0.2+0.5, 0), 1)
		out[i] = float16.FromFloat32(val)
	}
}

func leakyReluF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		x := v.Float32()
		if x >= 0 {
			out[i] = v
		} else {
			out[i] = float16.FromFloat32(0.3 * x)
		}
	}
}

func seluF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		x := v.Float32()
		var val float32
		if x > 0 {
			val = float32(seluScale) * x
		} else {
			val = float32(seluScaleAlpha) * (fastmath.Exp32(x) - 1.0)
		}
		out[i] = float16.FromFloat32(val)
	}
}

func SiluF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		out[i] = float16.FromFloat32(silu32(v.Float32()))
	}
}

func hardSwishF16NoSIMD(in, out []float16.Float16) {
	const scale = float32(1.0 / 6.0)
	const bias = float32(0.5)
	for i, v := range in {
		x := v.Float32()
		shapeX := min(max(x*scale+bias, 0), 1)
		out[i] = float16.FromFloat32(x * shapeX)
	}
}

func tanhF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		val := float32(math.Tanh(float64(v.Float32())))
		out[i] = float16.FromFloat32(val)
	}
}

func geluExactF16NoSIMD(in, out []float16.Float16) {
	invSqrt2 := 1.0 / math.Sqrt2
	for i, v := range in {
		x := v.Float32()
		val := x * 0.5 * float32(1.0+math.Erf(float64(x)*invSqrt2))
		out[i] = float16.FromFloat32(val)
	}
}

func geluApproxF16NoSIMD(in, out []float16.Float16) {
	sqrt2ByPi := float32(math.Sqrt(2.0 / math.Pi))
	for i, v := range in {
		x := v.Float32()
		inner := sqrt2ByPi * (x + 0.044715*x*x*x)
		val := x * 0.5 * (1.0 + float32(math.Tanh(float64(inner))))
		out[i] = float16.FromFloat32(val)
	}
}

func swigluF16NoSIMD(in, out []float16.Float16, numRows, hiddenDim int) {
	for m := range numRows {
		inOffset := m * 2 * hiddenDim
		outOffset := m * hiddenDim
		for j := range hiddenDim {
			gate := in[inOffset+j].Float32()
			val := in[inOffset+hiddenDim+j].Float32()
			out[outOffset+j] = float16.FromFloat32(silu32(gate) * val)
		}
	}
}

// VJP scalar implementations:

// vjpReluNoSIMD computes the ReLU VJP.
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpReluNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	if len(y) > 0 {
		for i, dOut := range dOutput {
			if y[i] > 0 {
				dx[i] = dOut
			} else {
				dx[i] = 0
			}
		}
	} else {
		for i, dOut := range dOutput {
			if x[i] > 0 {
				dx[i] = dOut
			} else {
				dx[i] = 0
			}
		}
	}
}

// vjpRelu2NoSIMD computes the Squared ReLU (Relu2) VJP:
// dx = dOutput * 2 * max(x, 0) (or dOutput * 2 * sqrt(y) if y > 0 else 0 when x is omitted).
func vjpRelu2NoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	if len(x) > 0 {
		for i, dOut := range dOutput {
			xi := x[i]
			if xi > 0 {
				dx[i] = dOut * (xi + xi)
			} else {
				dx[i] = 0
			}
		}
	} else {
		for i, dOut := range dOutput {
			yi := y[i]
			if yi > 0 {
				dx[i] = dOut * T(2.0*math.Sqrt(float64(yi)))
			} else {
				dx[i] = 0
			}
		}
	}
}

// vjpSigmoidNoSIMD computes the Sigmoid VJP: dx = dOutput * y * (1 - y).
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpSigmoidNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	if len(y) > 0 {
		for i, dOut := range dOutput {
			yi := y[i]
			dx[i] = dOut * yi * (1 - yi)
		}
	} else {
		for i, dOut := range dOutput {
			s := T(1.0 / (1.0 + math.Exp(-float64(x[i]))))
			dx[i] = dOut * s * (1 - s)
		}
	}
}

// vjpHardSigmoidNoSIMD computes the HardSigmoid VJP.
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpHardSigmoidNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	const slope = 0.2
	if len(y) > 0 {
		for i, dOut := range dOutput {
			if y[i] > 0 && y[i] < 1 {
				dx[i] = dOut * slope
			} else {
				dx[i] = 0
			}
		}
	} else {
		for i, dOut := range dOutput {
			if x[i] > -2.5 && x[i] < 2.5 {
				dx[i] = dOut * slope
			} else {
				dx[i] = 0
			}
		}
	}
}

// vjpLeakyReluNoSIMD computes the LeakyRelu VJP: dx = dOutput * (1 if y >= 0 else 0.3).
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpLeakyReluNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	const alpha = 0.3
	if len(y) > 0 {
		for i, dOut := range dOutput {
			if y[i] >= 0 {
				dx[i] = dOut
			} else {
				dx[i] = dOut * alpha
			}
		}
	} else {
		for i, dOut := range dOutput {
			if x[i] >= 0 {
				dx[i] = dOut
			} else {
				dx[i] = dOut * alpha
			}
		}
	}
}

// vjpSeluNoSIMD computes the SELU VJP.
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpSeluNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	const scale = 1.0507009873554804934193349852946
	const alpha = 1.6732632423543772848170429916717
	const scaleAlpha = scale * alpha
	if len(y) > 0 {
		for i, dOut := range dOutput {
			if y[i] > 0 {
				dx[i] = dOut * scale
			} else {
				dx[i] = dOut * (y[i] + scaleAlpha)
			}
		}
	} else {
		for i, dOut := range dOutput {
			if x[i] > 0 {
				dx[i] = dOut * scale
			} else {
				dx[i] = dOut * scaleAlpha * T(math.Exp(float64(x[i])))
			}
		}
	}
}

// vjpTanhNoSIMD computes the Tanh VJP: dx = dOutput * (1 - y^2).
// Note: x is optional; if not provided (nil or empty), the calculation only uses y.
func vjpTanhNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	if len(y) > 0 {
		for i, dOut := range dOutput {
			yi := y[i]
			dx[i] = dOut * (1 - yi*yi)
		}
	} else {
		for i, dOut := range dOutput {
			t := T(math.Tanh(float64(x[i])))
			dx[i] = dOut * (1 - t*t)
		}
	}
}

// ApplyBiasTileNoSIMD is the reference scalar implementation of BiasTileFn using actFn.
func ApplyBiasTileNoSIMD[T float32 | float64](actFn KernelFn[T], out []T, rowStride, numRows, width int, bias []T) {
	rowBuf := make([]T, width)
	for r := range numRows {
		row := out[r*rowStride : r*rowStride+width]
		for c := range width {
			rowBuf[c] = row[c] + bias[c]
		}
		actFn(rowBuf, row)
	}
}

func VJPSiluNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	for i, dOut := range dOutput {
		xi := float64(x[i])
		s := 1.0 / (1.0 + math.Exp(-xi))
		fPrime := s * (1.0 + xi*(1.0-s))
		dx[i] = dOut * T(fPrime)
	}
}

func vjpHardSwishNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	for i, dOut := range dOutput {
		xi := x[i]
		if xi <= -3 {
			dx[i] = 0
		} else if xi >= 3 {
			dx[i] = dOut
		} else {
			dx[i] = dOut * (xi*(1.0/3.0) + 0.5)
		}
	}
}

func vjpGeluExactNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	const invSqrt2 = 1.0 / math.Sqrt2
	const invSqrt2Pi = 0.39894228040143267793994605993438 // 1/sqrt(2*pi)
	for i, dOut := range dOutput {
		xi := float64(x[i])
		cdf := 0.5 * (1.0 + math.Erf(xi*invSqrt2))
		pdf := invSqrt2Pi * math.Exp(-0.5*xi*xi)
		fPrime := cdf + xi*pdf
		dx[i] = dOut * T(fPrime)
	}
}

func vjpGeluApproxNoSIMD[T float32 | float64](y, x, dOutput, dx []T) {
	sqrt2ByPi := math.Sqrt(2.0 / math.Pi)
	for i, dOut := range dOutput {
		xi := float64(x[i])
		x2 := xi * xi
		u := sqrt2ByPi * (xi + 0.044715*xi*x2)
		uPrime := sqrt2ByPi * (1.0 + 0.134145*x2)
		t := math.Tanh(u)
		fPrime := 0.5*(1.0+t) + 0.5*xi*(1.0-t*t)*uPrime
		dx[i] = dOut * T(fPrime)
	}
}

func vjpSwiGLUNoSIMD[T float32 | float64](x, dOutput, dx []T, numRows, hiddenDim int) {
	for m := range numRows {
		xOffset := m * 2 * hiddenDim
		dOutOffset := m * hiddenDim
		for j := range hiddenDim {
			gate := float64(x[xOffset+j])
			val := float64(x[xOffset+hiddenDim+j])
			g := float64(dOutput[dOutOffset+j])

			s := 1.0 / (1.0 + math.Exp(-gate))
			swish := gate * s
			swishPrime := s * (1.0 + gate*(1.0-s))

			dx[xOffset+j] = T(g * val * swishPrime)
			dx[xOffset+hiddenDim+j] = T(g * swish)
		}
	}
}

func softplus64(x float64) float64 {
	if math.IsNaN(x) {
		return x
	}
	if x > 0 {
		return x + math.Log1p(math.Exp(-x))
	}
	return math.Log1p(math.Exp(x))
}

func softplusBeta64(x, beta float64) float64 {
	if beta == 1.0 {
		return softplus64(x)
	}
	return softplus64(beta*x) / beta
}

func SoftplusNoSIMD[T float32 | float64](in, out []T) {
	for i, x := range in {
		out[i] = T(softplus64(float64(x)))
	}
}

func SoftplusWithBetaNoSIMD[T float32 | float64](in, out []T, beta float64) {
	for i, x := range in {
		out[i] = T(softplusBeta64(float64(x), beta))
	}
}

func softplusBF16NoSIMD(in, out []bfloat16.BFloat16) {
	for i, v := range in {
		out[i] = bfloat16.FromFloat32(float32(softplus64(float64(v.Float32()))))
	}
}

func softplusBF16WithBetaNoSIMD(in, out []bfloat16.BFloat16, beta float64) {
	for i, v := range in {
		out[i] = bfloat16.FromFloat32(float32(softplusBeta64(float64(v.Float32()), beta)))
	}
}

func softplusF16NoSIMD(in, out []float16.Float16) {
	for i, v := range in {
		out[i] = float16.FromFloat32(float32(softplus64(float64(v.Float32()))))
	}
}

func softplusF16WithBetaNoSIMD(in, out []float16.Float16, beta float64) {
	for i, v := range in {
		out[i] = float16.FromFloat32(float32(softplusBeta64(float64(v.Float32()), beta)))
	}
}

func sigmoid64(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	ex := math.Exp(x)
	return ex / (1.0 + ex)
}

func vjpSoftplusNoSIMD[T float32 | float64](_, x, dOutput, dx []T) {
	for i, dOut := range dOutput {
		dx[i] = dOut * T(sigmoid64(float64(x[i])))
	}
}

func vjpSoftplusWithBetaNoSIMD[T float32 | float64](_, x, dOutput, dx []T, beta float64) {
	for i, dOut := range dOutput {
		dx[i] = dOut * T(sigmoid64(beta*float64(x[i])))
	}
}
