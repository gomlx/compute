// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build goexperiment.simd && go1.27

package activations

//go:generate go run github.com/gomlx/compute/internal/cmd/alternates_generator -base=simd_full_base.go -tags=float64
//go:generate go run github.com/gomlx/compute/internal/cmd/alternates_generator -base=simd_half_base.go -tags=float16
//go:generate go run github.com/gomlx/compute/internal/cmd/alternates_generator -base=simd_rowpostop_base.go -tags=float64

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"simd"
)

const PrioritySIMD = gobackend.PriorityTyped + 5

var (
	// SIMDSimpleMetadata holds metadata for fast portable SIMD activation kernels.
	SIMDSimpleMetadata = KernelMetadata{MinParallelChunk: 32768}

	// SIMDTranscendentalMetadata holds metadata for portable SIMD activation kernels
	// using polynomial approximations for exp/tanh/erf.
	SIMDTranscendentalMetadata = KernelMetadata{MinParallelChunk: 8192}
)

// selectFloat32s performs branchless bitwise vector selection without using mask registers,
// avoiding an AVX-512 SSA register allocation bug in Go 1.27 when shifts are present.
func selectFloat32s(mask simd.Mask32s, trueVal, falseVal simd.Float32s) simd.Float32s {
	m := mask.ToInt32s().ToBits()
	return trueVal.ToBits().And(m).Or(falseVal.ToBits().AndNot(m)).BitsToFloat32()
}

func init() {
	registerSIMD()
}

func registerSIMD() {
	rowAddFloat32SIMDFn = RowAddFloat32SIMD
	rowAddFloat64SIMDFn = RowAddFloat64SIMD
	softplusWithBetaFloat32SIMDFn = SoftplusWithBetaFloat32SIMD
	softplusWithBetaFloat64SIMDFn = SoftplusWithBetaFloat64SIMD
	softplusWithBetaBF16SIMDFn = SoftplusWithBetaBFloat16SIMD
	softplusWithBetaF16SIMDFn = SoftplusWithBetaFloat16SIMD
	vjpSoftplusWithBetaFloat32SIMDFn = vjpSoftplusWithBetaFloat32SIMD
	vjpSoftplusWithBetaFloat64SIMDFn = vjpSoftplusWithBetaFloat64SIMD
	vjpSoftplusWithBetaBF16SIMDFn = vjpSoftplusWithBetaBFloat16SIMD
	vjpSoftplusWithBetaF16SIMDFn = vjpSoftplusWithBetaFloat16SIMD
	rowPostOpSoftplusBetaFloat32SIMDFn = RowPostOpSoftplusWithBetaFloat32SIMD
	rowPostOpSoftplusBetaFloat64SIMDFn = RowPostOpSoftplusWithBetaFloat64SIMD

	// Float32 Forward
	RegisterKernel[float32]("simd:relu", compute.ActivationRelu, ReluFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float32]("simd:sigmoid", compute.ActivationSigmoid, SigmoidFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float32]("simd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float32]("simd:selu", compute.ActivationSelu, SeluFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:silu", compute.ActivationSilu, SiluFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:hardswish", compute.ActivationHardSwish, HardSwishFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float32]("simd:tanh", compute.ActivationTanh, TanhFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:gelu", compute.ActivationGelu, GeluExactFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:geluapprox", compute.ActivationGeluApproximate, GeluApproxFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:softplus", compute.ActivationSoftplus, SoftplusFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float32]("simd:relu2", compute.ActivationRelu2, Relu2Float32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLU[float32]("simd:swiglu", SwiGLUFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float32 Fused RowPostOp (single-pass bias + residual + activation)
	RegisterRowPostOp[float32]("simd:row_relu", compute.ActivationRelu, RowPostOpReluFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_sigmoid", compute.ActivationSigmoid, RowPostOpSigmoidFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_hardsigmoid", compute.ActivationHardSigmoid, RowPostOpHardSigmoidFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_leakyrelu", compute.ActivationLeakyRelu, RowPostOpLeakyReluFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_selu", compute.ActivationSelu, RowPostOpSeluFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_silu", compute.ActivationSilu, RowPostOpSiluFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_hardswish", compute.ActivationHardSwish, RowPostOpHardSwishFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_tanh", compute.ActivationTanh, RowPostOpTanhFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_gelu", compute.ActivationGelu, RowPostOpGeluExactFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_geluapprox", compute.ActivationGeluApproximate, RowPostOpGeluApproxFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_softplus", compute.ActivationSoftplus, RowPostOpSoftplusFloat32SIMD, PrioritySIMD)
	RegisterRowPostOp[float32]("simd:row_relu2", compute.ActivationRelu2, RowPostOpRelu2Float32SIMD, PrioritySIMD)

	// Float64 Forward
	RegisterKernel[float64]("simd:relu", compute.ActivationRelu, ReluFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float64]("simd:sigmoid", compute.ActivationSigmoid, SigmoidFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float64]("simd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float64]("simd:selu", compute.ActivationSelu, SeluFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:silu", compute.ActivationSilu, SiluFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:hardswish", compute.ActivationHardSwish, HardSwishFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float64]("simd:tanh", compute.ActivationTanh, TanhFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:gelu", compute.ActivationGelu, GeluExactFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:geluapprox", compute.ActivationGeluApproximate, GeluApproxFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:softplus", compute.ActivationSoftplus, SoftplusFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float64]("simd:relu2", compute.ActivationRelu2, Relu2Float64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLU[float64]("simd:swiglu", SwiGLUFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float64 Fused RowPostOp (single-pass bias + residual + activation)
	RegisterRowPostOp[float64]("simd:row_relu", compute.ActivationRelu, RowPostOpReluFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_sigmoid", compute.ActivationSigmoid, RowPostOpSigmoidFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_hardsigmoid", compute.ActivationHardSigmoid, RowPostOpHardSigmoidFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_leakyrelu", compute.ActivationLeakyRelu, RowPostOpLeakyReluFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_selu", compute.ActivationSelu, RowPostOpSeluFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_silu", compute.ActivationSilu, RowPostOpSiluFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_hardswish", compute.ActivationHardSwish, RowPostOpHardSwishFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_tanh", compute.ActivationTanh, RowPostOpTanhFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_gelu", compute.ActivationGelu, RowPostOpGeluExactFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_geluapprox", compute.ActivationGeluApproximate, RowPostOpGeluApproxFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_softplus", compute.ActivationSoftplus, RowPostOpSoftplusFloat64SIMD, PrioritySIMD)
	RegisterRowPostOp[float64]("simd:row_relu2", compute.ActivationRelu2, RowPostOpRelu2Float64SIMD, PrioritySIMD)

	// BFloat16 Forward
	RegisterKernel[bfloat16.BFloat16]("simd:relu", compute.ActivationRelu, ReluBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:sigmoid", compute.ActivationSigmoid, SigmoidBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:selu", compute.ActivationSelu, SeluBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:silu", compute.ActivationSilu, SiluBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:hardswish", compute.ActivationHardSwish, HardSwishBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:tanh", compute.ActivationTanh, TanhBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:gelu", compute.ActivationGelu, GeluExactBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:geluapprox", compute.ActivationGeluApproximate, GeluApproxBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:softplus", compute.ActivationSoftplus, SoftplusBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[bfloat16.BFloat16]("simd:relu2", compute.ActivationRelu2, Relu2BFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLU[bfloat16.BFloat16]("simd:swiglu", SwiGLUBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float16 Forward
	RegisterKernel[float16.Float16]("simd:relu", compute.ActivationRelu, ReluFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("simd:sigmoid", compute.ActivationSigmoid, SigmoidFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:hardsigmoid", compute.ActivationHardSigmoid, HardSigmoidFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("simd:leakyrelu", compute.ActivationLeakyRelu, LeakyReluFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("simd:selu", compute.ActivationSelu, SeluFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:silu", compute.ActivationSilu, SiluFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:hardswish", compute.ActivationHardSwish, HardSwishFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterKernel[float16.Float16]("simd:tanh", compute.ActivationTanh, TanhFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:gelu", compute.ActivationGelu, GeluExactFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:geluapprox", compute.ActivationGeluApproximate, GeluApproxFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:softplus", compute.ActivationSoftplus, SoftplusFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterKernel[float16.Float16]("simd:relu2", compute.ActivationRelu2, Relu2Float16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLU[float16.Float16]("simd:swiglu", SwiGLUFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float32 VJP
	RegisterVJPKernel[float32]("simd:vjp_relu", compute.ActivationRelu, vjpReluFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float32]("simd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float32]("simd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float32]("simd:vjp_selu", compute.ActivationSelu, vjpSeluFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_silu", compute.ActivationSilu, vjpSiluFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishFloat32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float32]("simd:vjp_tanh", compute.ActivationTanh, vjpTanhFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_gelu", compute.ActivationGelu, GeluExactFloat32SIMDVJP, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float32]("simd:vjp_relu2", compute.ActivationRelu2, vjpRelu2Float32SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLUVJP[float32]("simd:vjp_swiglu", vjpSwiGLUFloat32SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float64 VJP
	RegisterVJPKernel[float64]("simd:vjp_relu", compute.ActivationRelu, vjpReluFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float64]("simd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float64]("simd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float64]("simd:vjp_selu", compute.ActivationSelu, vjpSeluFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_silu", compute.ActivationSilu, vjpSiluFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishFloat64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float64]("simd:vjp_tanh", compute.ActivationTanh, vjpTanhFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_gelu", compute.ActivationGelu, GeluExactFloat64SIMDVJP, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float64]("simd:vjp_relu2", compute.ActivationRelu2, vjpRelu2Float64SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLUVJP[float64]("simd:vjp_swiglu", vjpSwiGLUFloat64SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// BFloat16 VJP
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_relu", compute.ActivationRelu, vjpReluBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_selu", compute.ActivationSelu, vjpSeluBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_silu", compute.ActivationSilu, vjpSiluBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishBFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_tanh", compute.ActivationTanh, vjpTanhBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_gelu", compute.ActivationGelu, GeluExactBFloat16SIMDVJP, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[bfloat16.BFloat16]("simd:vjp_relu2", compute.ActivationRelu2, vjpRelu2BFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLUVJP[bfloat16.BFloat16]("simd:vjp_swiglu", vjpSwiGLUBFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)

	// Float16 VJP
	RegisterVJPKernel[float16.Float16]("simd:vjp_relu", compute.ActivationRelu, vjpReluFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_sigmoid", compute.ActivationSigmoid, vjpSigmoidFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_hardsigmoid", compute.ActivationHardSigmoid, vjpHardSigmoidFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_leakyrelu", compute.ActivationLeakyRelu, vjpLeakyReluFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_selu", compute.ActivationSelu, vjpSeluFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_silu", compute.ActivationSilu, vjpSiluFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_hardswish", compute.ActivationHardSwish, vjpHardSwishFloat16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_tanh", compute.ActivationTanh, vjpTanhFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_gelu", compute.ActivationGelu, GeluExactFloat16SIMDVJP, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_geluapprox", compute.ActivationGeluApproximate, vjpGeluApproxFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_softplus", compute.ActivationSoftplus, vjpSoftplusFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
	RegisterVJPKernel[float16.Float16]("simd:vjp_relu2", compute.ActivationRelu2, vjpRelu2Float16SIMD, PrioritySIMD, &SIMDSimpleMetadata)
	RegisterSwiGLUVJP[float16.Float16]("simd:vjp_swiglu", vjpSwiGLUFloat16SIMD, PrioritySIMD, &SIMDTranscendentalMetadata)
}
