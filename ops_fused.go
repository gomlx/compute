// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package compute

import (
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/pkg/errors"
)

// ActivationType specifies the activation function for fused operations.
//
// When adding a new element-wise ActivationType:
//   1. Add the enum constant below, update ActivationType.VJPRequiresInput(), and run `go generate .`.
//   2. Scalar fallback: implement & register forward and VJP kernels for Float32, Float64, BFloat16,
//      Float16 in internal/gobackend/activations/nosimd.go.
//   3. Portable SIMD: implement forward & VJP kernels in internal/gobackend/activations/simd_full_base.go
//      and simd_half_base.go (adding vector math helpers to support/simdmath/simdmath.go if needed),
//      implement the single-pass fused bias+residual+activation RowPostOp kernel in
//      internal/gobackend/activations/simd_rowpostop_base.go, register all of them in
//      internal/gobackend/activations/simd.go, and run `go generate ./internal/gobackend/activations/...`.
//   4. Optional arch assembly: if handwritten assembly in internal/gobackend/activations/{avx512,avx2,neon}
//      beats portable SIMD, register KernelFn, BiasTileFn, and/or activations.MakeTwoPassRowPostOp(kernel)
//      at PriorityAVX512/PriorityAVX2/PriorityNEON.
//   5. Tests: add unit tests in internal/gobackend/activations/activations_test.go and compliance tests
//      in support/backendtest/fusedops.go.
type ActivationType int

//go:generate go tool enumer -type ActivationType -trimprefix=Activation -output=gen_activationtype_enumer.go ops_fused.go

const (
	// ActivationNone specifies the identity function: y = x.
	ActivationNone ActivationType = iota

	// ActivationRelu is the Rectified Linear Unit activation:
	//
	//	y = max(x, 0)
	//
	// Introduced in "Rectified Linear Units Improve Restricted Boltzmann Machines"
	// (Vinod Nair, Geoffrey E. Hinton, ICML 2010), https://icml.cc/Conferences/2010/papers/432.pdf.
	ActivationRelu

	// ActivationSigmoid is the standard logistic sigmoid activation:
	//
	//	y = 1 / (1 + exp(-x))
	ActivationSigmoid

	// ActivationHardSigmoid is a piecewise linear approximation of the sigmoid function:
	//
	//	y = max(0, min(1, 0.2*x + 0.5))
	//
	// It is computationally cheaper on hardware without fast transcendental functions.
	ActivationHardSigmoid

	// ActivationLeakyRelu allows a small gradient when the unit is not active (x < 0):
	//
	//	y = x if x >= 0; 0.3*x if x < 0
	//
	// Here the negative slope alpha is fixed at 0.3.
	//
	// Introduced in "Rectifier Nonlinearities Improve Neural Network Acoustic Models"
	// (Andrew L. Maas, Awni Y. Hannun, Andrew Y. Ng, ICML 2013).
	ActivationLeakyRelu

	// ActivationSelu stands for Scaled Exponential Linear Unit:
	//
	//	y = scale * x if x > 0; scale * alpha * (exp(x) - 1) if x <= 0
	//
	// with fixed constants alpha ≈ 1.67326324 and scale ≈ 1.05070098.
	//
	// Self-normalizing neural networks induce self-normalizing properties such as
	// variance stabilization.
	//
	// Introduced in "Self-Normalizing Neural Networks"
	// (Günter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter, NeurIPS 2017),
	// https://arxiv.org/abs/1706.02515.
	ActivationSelu

	// ActivationSilu (also known as Swish) is the Sigmoid-Weighted Linear Unit:
	//
	//	y = x * sigmoid(x)
	//
	// Introduced in "Gaussian Error Linear Units (GELUs)"
	// (Dan Hendrycks, Kevin Gimpel, 2016), https://arxiv.org/abs/1606.08415 and
	// "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in
	// Reinforcement Learning" (Stefan Elfwing, Eiji Uchibe, Kenji Doya, 2017),
	// https://arxiv.org/abs/1702.03118, and independently discovered (and called Swish)
	// in "Searching for Activation Functions"
	// (Prajit Ramachandran, Barret Zoph, Quoc V. Le, 2017), https://arxiv.org/abs/1710.05941.
	ActivationSilu

	// ActivationHardSwish is a piecewise linear approximation of Swish:
	//
	//	y = x * ReLU6(x + 3) / 6 = x * max(0, min(1, x/6 + 0.5))
	//
	// Introduced in "Searching for MobileNetV3"
	// (Andrew Howard et al., ICCV 2019), https://arxiv.org/abs/1905.02244.
	ActivationHardSwish

	// ActivationTanh is the hyperbolic tangent activation:
	//
	//	y = tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
	ActivationTanh

	// ActivationGelu computes the Gaussian Error Linear Unit activation using the exact erf formulation:
	//
	//	y = x * Φ(x) = x * 0.5 * (1 + erf(x / √2))
	//
	// Introduced in "Gaussian Error Linear Units (GELUs)"
	// (Dan Hendrycks, Kevin Gimpel, 2016), https://arxiv.org/abs/1606.08415.
	ActivationGelu

	// ActivationGeluApproximate computes the GELU activation using the tanh approximation:
	//
	//	y = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x^3)))
	//
	// Introduced in "Gaussian Error Linear Units (GELUs)"
	// (Dan Hendrycks, Kevin Gimpel, 2016), https://arxiv.org/abs/1606.08415.
	ActivationGeluApproximate

	// ActivationSwiGLU applies the Swish-Gated Linear Unit activation to a pre-projected
	// tensor of shape [..., 2*hiddenDim], splitting the last dimension in half into gate
	// and value components:
	//
	//	SwiGLU(x) = Swish(x_gate) * x_value
	//
	// Output has shape [..., hiddenDim].
	//
	// Introduced in "GLU Variants Improve Transformer"
	// (Noam Shazeer, 2020), https://arxiv.org/abs/2002.05202.
	ActivationSwiGLU

	// ActivationSoftplus computes the Softplus activation:
	//
	//	y = (1 / beta) * log(1 + exp(beta * x))
	//
	// Evaluated in a numerically stable way equivalent to
	// max(x, 0) + (1/beta) * log1p(exp(-|beta * x|)).
	//
	// Parameters in [ActivationConfig]:
	//   - Beta: sharpness multiplier (> 0). Defaults to 1.0 when 0.
	ActivationSoftplus

	// ActivationRelu2 (also known as Squared ReLU) computes the squared Rectified Linear Unit activation:
	//
	//	y = max(x, 0)^2
	//
	// Introduced in "Primer: Searching for Efficient Transformers for Language Modeling"
	// (David R. So et al., NeurIPS 2021), https://arxiv.org/abs/2109.08668.
	ActivationRelu2
)

// ActivationSwish is an alias for ActivationSilu.
const ActivationSwish = ActivationSilu

// ActivationSquaredRelu is an alias for ActivationRelu2.
const ActivationSquaredRelu = ActivationRelu2

// VJPRequiresInput indicates whether the VJP of the activation requires the forward input `x`
// when the forward output `y` is already available.
//
// This indicates whether FusedDense+FusedDenseVJP can fuse the activation into a single
// kernel during training:
//   - If false: the VJP can be calculated solely from `y` and `dOutput` (i.e. `x` does not need
//     to be preserved during the forward pass). In this case, MatMul + Bias + Activation can be
//     fully fused during training.
//   - If true: the VJP requires the pre-activation input `x` (output of MatMul+Bias). In this
//     case, the activation cannot be fully fused with the dense layer during training, and
//     MatMul+Bias should be fused while leaving Activation as a separate node.
//
// Derivations when y is given:
//   - ActivationNone: dy/dx = 1 (no inputs needed).
//   - ActivationRelu: dy/dx = 1 if y > 0 else 0 (since y > 0 <=> x > 0).
//   - ActivationSigmoid: dy/dx = y * (1 - y).
//   - ActivationHardSigmoid: dy/dx = 0.2 if 0 < y < 1 else 0.
//   - ActivationLeakyRelu: dy/dx = 1 if y >= 0 else 0.3 (since alpha=0.3 > 0 preserves sign).
//   - ActivationSelu: dy/dx = scale if y > 0 else y + scale*alpha.
//   - ActivationTanh: dy/dx = 1 - y^2.
//   - ActivationRelu2: dy/dx = 2 * sqrt(y) if y > 0 else 0 (since y = x^2 > 0 <=> x > 0).
//   - ActivationSilu, ActivationHardSwish, ActivationGelu, ActivationGeluApproximate,
//     ActivationSwiGLU, ActivationSoftplus:
//     require x for the derivative computation.
func (a ActivationType) VJPRequiresInput() bool {
	switch a {
	case ActivationNone,
		ActivationRelu,
		ActivationSigmoid,
		ActivationHardSigmoid,
		ActivationLeakyRelu,
		ActivationSelu,
		ActivationTanh,
		ActivationRelu2:
		return false
	default:
		return true
	}
}

// ActivationConfig holds the configuration for activation functions.
//
// Only Type is required. Optional parameter fields are shared across activation types and
// interpreted according to Type (zero values select each activation's standard default):
//
//   - ActivationNone, ActivationRelu, ActivationRelu2 (ActivationSquaredRelu),
//     ActivationSigmoid, ActivationHardSigmoid, ActivationLeakyRelu (fixed negative slope 0.3),
//     ActivationSelu (fixed alpha/scale), ActivationSilu (ActivationSwish), ActivationHardSwish,
//     ActivationTanh, ActivationGelu, ActivationGeluApproximate, ActivationSwiGLU:
//     no extra parameters (all optional fields are ignored and should be left as 0).
//   - ActivationSoftplus:
//     uses Beta as the sharpness multiplier in y = (1/beta) * log(1 + exp(beta * x))
//     (defaults to 1.0 when Beta == 0; must be finite and >= 0).
type ActivationConfig struct {
	// Type of activation, see ActivationType.
	Type ActivationType

	// Beta is an optional activation-specific parameter:
	//   - ActivationSoftplus: sharpness multiplier beta > 0 (defaults to 1.0 when 0).
	//   - All other activations: unused (should be 0).
	Beta float64
}

// EffectiveBeta returns the effective beta parameter for ActivationSoftplus
// (1.0 when c.Beta == 0, otherwise c.Beta).
func (c ActivationConfig) EffectiveBeta() float64 {
	if c.Beta == 0 {
		return 1.0
	}
	return c.Beta
}

// Validate verifies that c.Type is a known ActivationType and that its activation-specific
// parameters are valid. Unknown activation types wrap ErrNotImplemented.
func (c ActivationConfig) Validate() error {
	if !c.Type.IsAActivationType() {
		return errors.Wrapf(ErrNotImplemented, "unsupported activation %v", c.Type)
	}
	if c.Type == ActivationSoftplus {
		if c.Beta < 0 || math.IsNaN(c.Beta) || math.IsInf(c.Beta, 0) {
			return errors.Errorf("ActivationSoftplus: Beta must be finite and >= 0 (0 defaults to 1.0), got %g", c.Beta)
		}
	}
	return nil
}

// AttentionAxesLayout specifies the ordering of axes in 4D attention tensors.
type AttentionAxesLayout int

const (
	// AttentionAxesLayoutBHSD is the [batch, heads, seq, dim] layout used by PyTorch's F.scaled_dot_product_attention,
	// ONNX, and most inference runtimes.
	AttentionAxesLayoutBHSD AttentionAxesLayout = iota

	// AttentionAxesLayoutBSHD is the [batch, seq, heads, dim] layout used internally by MultiHeadAttention
	// (after Dense projections which produce [batch, seq, heads, dim]).
	AttentionAxesLayoutBSHD
)

// String returns the name of the layout.
func (l AttentionAxesLayout) String() string {
	switch l {
	case AttentionAxesLayoutBHSD:
		return "BHSD"
	case AttentionAxesLayoutBSHD:
		return "BSHD"
	default:
		return "unknown"
	}
}

// SeqAxis returns the axis index for the sequence dimension.
func (l AttentionAxesLayout) SeqAxis() int {
	switch l {
	case AttentionAxesLayoutBSHD:
		return 1
	default: // AttentionAxesLayoutBHSD
		return 2
	}
}

// HeadsAxis returns the axis index for the heads dimension.
func (l AttentionAxesLayout) HeadsAxis() int {
	switch l {
	case AttentionAxesLayoutBSHD:
		return 2
	default: // AttentionAxesLayoutBHSD
		return 1
	}
}

// DenseLayout specifies the layout (axis ordering) of the weight matrix in Dense operations.
type DenseLayout int

const (
	// DenseLayoutInputOutputs specifies that weights have shape [in_features, out_features...] (0, default).
	DenseLayoutInputOutputs DenseLayout = iota
	// DenseLayoutOutputsInput specifies that weights have shape [out_features..., in_features].
	DenseLayoutOutputsInput
)

// String returns the name of the dense weight layout.
func (l DenseLayout) String() string {
	switch l {
	case DenseLayoutInputOutputs:
		return "InputOutputs"
	case DenseLayoutOutputsInput:
		return "OutputsInput"
	default:
		return "unknown"
	}
}

// DenseConfig holds configuration parameters for FusedDense operations.
type DenseConfig struct {
	// Activation is applied after the matmul+bias; set to ActivationNone for no activation.
	Activation ActivationConfig
	// WeightLayout specifies the layout of the weight matrix (DenseLayoutInputOutputs or DenseLayoutOutputsInput).
	WeightLayout DenseLayout
}

// QuantizationScheme specifies how quantized integer values map to floating-point values.
type QuantizationScheme int

const (
	// QuantNone indicates no scaling/zero-point/GGML dequantization (only optional sub-byte
	// unpacking to Int8 or Uint8 in QuantizedGather, optionally from a packed Uint8 input
	// when PackedDType is set). Scale and ZeroPoint must be nil.
	QuantNone QuantizationScheme = iota

	// QuantLinear is standard affine quantization: real_value = (float(quant_value) - float(zero_point)) * scale.
	// Used with Int2/Uint2/Int4/Uint4/Int8/Uint8 weights or activations (symmetric when ZeroPoint == nil).
	QuantLinear

	// QuantNF4 is 4-bit NormalFloat from QLoRA: nibble indices are looked up in a fixed
	// 16-entry table, then multiplied by scale.
	QuantNF4

	// QuantGGML indicates that the values are stored in native GGML block format
	// (e.g. Q4_0, Q8_0, K-quants, Q8_K). The scales and zero points are embedded in the
	// blocks themselves, so Scale/ZeroPoint/BlockAxis/BlockSize in Quantization are
	// unused; the GGMLType field specifies the concrete block format.
	// Weights must be [N, bytesPerRow] Uint8 with native GGML block layout;
	// GGML activations must be [batch..., bytesPerRow] Uint8 (GGMLQ8_0 or GGMLQ8_K).
	QuantGGML

	// QuantFP4 is 4-bit floating-point E2M1 (OCP MXFP4 / NVIDIA NVFP4): 4-bit nibble
	// indices are looked up in the fixed 16-entry FP4E2M1LookupTable, then multiplied
	// by per-block/per-channel/per-tensor scale (ZeroPoint must be nil).
	// For NVIDIA ModelOpt NVFP4 checkpoints, the per-tensor FP32 weight_scale_2 can be
	// folded into the per-16-element FP8 weight_scale (stored as BFloat16/Float16/Float32)
	// with BlockAxis=1, BlockSize=16, and PackedDType=Uint4.
	QuantFP4
)

// String returns the name of the quantization scheme.
func (q QuantizationScheme) String() string {
	switch q {
	case QuantNone:
		return "None"
	case QuantLinear:
		return "Linear"
	case QuantNF4:
		return "NF4"
	case QuantGGML:
		return "GGML"
	case QuantFP4:
		return "FP4"
	default:
		return "unknown"
	}
}

// NF4LookupTable contains the 16 fixed QLoRA NormalFloat4 dequantization values.
// Used by both the fused executor and the decomposed graph-level fallback.
var NF4LookupTable = [16]float32{
	-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
	-0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0,
	0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
	0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
}

// FP4E2M1LookupTable contains the 16 fixed OCP FP4 E2M1 (NVFP4 / MXFP4) dequantization values,
// indexed by the 4-bit code (bit 3 = sign, bits 2:1 = exponent with bias 1, bit 0 = mantissa).
// Used by both the fused executor and the decomposed graph-level fallback.
var FP4E2M1LookupTable = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

// IQ4NLLookupTable contains the 16 fixed IQ4_NL non-linear dequantization values.
// These map 4-bit nibble indices to pre-normalization integer values (not final floats).
// Final dequantized value = per-block scale * IQ4NLLookupTable[nibble].
// Values from llama.cpp's kvalues_iq4nl.
var IQ4NLLookupTable = [16]float32{
	-127, -104, -83, -65, -49, -35, -22, -10,
	1, 13, 25, 38, 53, 69, 89, 113,
}

// GGMLQuantType identifies the specific GGML block quantization format.
// Enum values are aligned with go-highway's gguf.QuantType for future integration.
type GGMLQuantType int

const (
	GGMLQ4_0  GGMLQuantType = iota // 18 bytes/block, 32 values
	GGMLQ8_0                       // 34 bytes/block, 32 values
	GGMLIQ4NL                      // 18 bytes/block, 32 values (non-linear lookup)
	GGMLQ2_K                       // 84 bytes/block, 256 values
	GGMLQ3_K                       // 110 bytes/block, 256 values
	GGMLQ4_K                       // 144 bytes/block, 256 values
	GGMLQ5_K                       // 176 bytes/block, 256 values
	GGMLQ6_K                       // 210 bytes/block, 256 values
	GGMLQ8_K                       // 292 bytes/block, 256 values (used for paired K-quant activations)
	GGMLQ4_1                       // 20 bytes/block, 32 values (fp16 d + fp16 m + 16B nibbles)
	GGMLQ5_0                       // 22 bytes/block, 32 values (fp16 d + 4B high bits + 16B nibbles)
	GGMLQ5_1                       // 24 bytes/block, 32 values (fp16 d + fp16 m + 4B high bits + 16B nibbles)
)

// ValuesPerBlock returns the number of float32 values represented by one block.
func (t GGMLQuantType) ValuesPerBlock() int {
	switch t {
	case GGMLQ4_0, GGMLQ4_1, GGMLQ5_0, GGMLQ5_1, GGMLQ8_0, GGMLIQ4NL:
		return 32
	case GGMLQ2_K, GGMLQ3_K, GGMLQ4_K, GGMLQ5_K, GGMLQ6_K, GGMLQ8_K:
		return 256
	default:
		return 0
	}
}

// BytesPerBlock returns the byte size of one quantized block.
func (t GGMLQuantType) BytesPerBlock() int {
	switch t {
	case GGMLQ4_0, GGMLIQ4NL:
		return 18
	case GGMLQ4_1:
		return 20
	case GGMLQ5_0:
		return 22
	case GGMLQ5_1:
		return 24
	case GGMLQ8_0:
		return 34
	case GGMLQ2_K:
		return 84
	case GGMLQ3_K:
		return 110
	case GGMLQ4_K:
		return 144
	case GGMLQ5_K:
		return 176
	case GGMLQ6_K:
		return 210
	case GGMLQ8_K:
		return 292
	default:
		return 0
	}
}

// String returns the name of the GGML quantization type.
func (t GGMLQuantType) String() string {
	switch t {
	case GGMLQ4_0:
		return "Q4_0"
	case GGMLQ4_1:
		return "Q4_1"
	case GGMLQ5_0:
		return "Q5_0"
	case GGMLQ5_1:
		return "Q5_1"
	case GGMLQ8_0:
		return "Q8_0"
	case GGMLIQ4NL:
		return "IQ4_NL"
	case GGMLQ2_K:
		return "Q2_K"
	case GGMLQ3_K:
		return "Q3_K"
	case GGMLQ4_K:
		return "Q4_K"
	case GGMLQ5_K:
		return "Q5_K"
	case GGMLQ6_K:
		return "Q6_K"
	case GGMLQ8_K:
		return "Q8_K"
	default:
		return "unknown"
	}
}

// Quantization describes how a quantized tensor maps to floating-point values
// (or how a floating-point output is re-quantized).
//
// For QuantLinear, the dequantization formula is the standard integer zero-point
// convention shared by ONNX QuantizeLinear/DequantizeLinear/QLinearMatMul/MatMulNBits,
// TFLite, PyTorch, and CoreML:
//
//	real_value = (float(quant_value) - float(zero_point)) * scale
//
// When ZeroPoint is nil, zero_point = 0 (symmetric quantization: real_value = float(quant_value) * scale).
//
// Migration note for existing callers:
//   - Callers with standard pre-scale integer/float zero-points (e.g. ONNX, PyTorch, TFLite, GPTQ/AWQ qzeros)
//     can pass them directly as ZeroPoint without negating or pre-multiplying by Scale.
//   - Callers migrating from the legacy post-scale additive offset convention
//     (real_value = float(quant_value) * scale + offset) should convert the offset via
//     zero_point = -offset / scale (in weight-only float mode XQuantization == nil, float ZeroPoint
//     values are subtracted directly in Float32 without integer rounding, preserving exact equivalence).
//   - Scalar [] / [1] and 1D [N] Scale/ZeroPoint tensors can now be passed directly without
//     broadcasting across K to [K, NumBlocks].
type Quantization struct {
	// Scheme selects QuantNone, QuantLinear, QuantNF4, QuantFP4, or QuantGGML.
	Scheme QuantizationScheme

	// Scale is the multiplicative scale factor (Float32, Float16, or BFloat16).
	// Supported shapes for a 2D weight tensor:
	//   - Scalar [] or [1]: per-tensor scale.
	//   - 1D [N]: per-output-channel scale (broadcast along K).
	//   - 2D [ceil(D0/BlockSize), D1] when BlockAxis == 0, or [D0, ceil(D1/BlockSize)] when BlockAxis == 1.
	//     Note: [1, N] on [K, N] weights is naturally BlockAxis=0, BlockSize=K (or BlockSize=0 meaning full axis).
	// Supported shapes for activations / outputs ([batch..., features]):
	//   - Scalar [] or [1] (per-tensor), [features] (per-channel), or broadcast-compatible per-token/per-block shapes.
	// Unused (must be nil) for QuantNone and QuantGGML.
	Scale Value

	// ZeroPoint is the pre-scale offset subtracted from quantized values (only for QuantLinear).
	// May have integer dtype matching the quantized tensor (e.g. Int8, Uint8, Int4, Uint4) or float dtype
	// matching Scale. Its shape must match Scale (or be broadcast-compatible with Scale).
	// Unused (must be nil) for QuantNone, QuantNF4, QuantFP4, and QuantGGML.
	// Note: PackedDType does not apply to ZeroPoint; ZeroPoint uses its own DType (unpacked integer/float
	// or native sub-byte when supported).
	ZeroPoint Value

	// BlockAxis is the axis of the quantized tensor partitioned into blocks of BlockSize elements:
	//   - For 2D weights [K, N]: BlockAxis=0 blocks along K (standard GPTQ/AWQ/ONNX MatMulNBits [K/G, N]);
	//     BlockAxis=1 blocks along N ([K, N/G]).
	//   - For 2D weights [N, K]: BlockAxis=1 blocks along K ([N, K/G]); BlockAxis=0 blocks along N ([N/G, K]).
	// Ignored when Scale is scalar or 1D, or when Scheme == QuantGGML.
	BlockAxis int

	// BlockSize is the number of elements along BlockAxis sharing one scale/zero-point.
	// When BlockSize == 0 and Scale is 2D, BlockSize is inferred as ceil(dim(BlockAxis) / scale.Dim(BlockAxis))
	// when divisible.
	// Unused for QuantGGML.
	BlockSize int

	// GGMLType specifies the concrete GGML block format (Q4_0, Q8_0, Q4_K, Q8_K, etc.).
	// Only used when Scheme == QuantGGML.
	GGMLType GGMLQuantType

	// QuantizedDType optionally specifies the target quantized integer dtype (Int8 or Uint8)
	// when Quantization is used as OutputQuantization. If InvalidDType, the dtype is inferred
	// from ZeroPoint (if ZeroPoint is Int8 or Uint8), or defaults to Int8.
	QuantizedDType dtypes.DType

	// PackedDType optionally specifies the logical sub-byte integer dtype (Int2, Uint2, Int4, or Uint4)
	// when the primary quantized tensor (e.g., x in QuantizedGather or weight in FusedQuantizedDense /
	// FusedQuantizedDenseVJP) is stored bit-packed in Uint8 along its last axis (shape [d0, d1 /
	// ValuesPerStorageUnit] with low bits first). Allows backends without native sub-byte dtype or
	// Bitcast support (e.g. ONNX Runtime, CUDA) to pass packed Uint8 sub-byte weights directly without
	// unpacking the full tensor. Unused (must be InvalidDType) when the tensor already has a
	// sub-byte/8-bit DType, for QuantGGML, or for XQuantization/OutputQuantization.
	PackedDType dtypes.DType
}

// FusedQuantizedDenseConfig configures FusedQuantizedDense and FusedQuantizedDenseVJP.
//
// Like ScaledDotProductAttentionConfig, fields fall into two categories:
//   - Correctness-affecting fields (WeightQuantization, XQuantization, OutputQuantization,
//     Activation, WeightLayout): backends that cannot honor the requested combination MUST
//     return errors.Wrapf(compute.ErrNotImplemented, ...) so callers fall back cleanly.
//   - Pure optimization hints (QuantizedMatmul): backends that do not support dynamic
//     integer matmul when XQuantization == nil may ignore the hint and compute in float.
type FusedQuantizedDenseConfig struct {
	// WeightQuantization describes how weight is quantized. Required (must not be nil).
	WeightQuantization *Quantization

	// XQuantization optionally describes a pre-quantized input activation x.
	//   - nil (default): x is floating-point (Float32, Float16, BFloat16).
	//   - QuantLinear: x is Int8 or Uint8 [batch..., K]; matmul accumulates in Int32
	//     (adding optional Int32 bias before rescaling, or floating-point bias after rescaling
	//     by xScale * wScale into Float32) before Activation and OutputQuantization.
	//   - QuantGGML: x is Uint8 [batch..., bytesPerRowX] with GGMLType == GGMLQ8_0 (paired with
	//     32-element weight blocks Q4_0/Q8_0/IQ4NL) or GGMLQ8_K (paired with 256-element K-quant
	//     weight blocks Q2_K..Q6_K).
	XQuantization *Quantization

	// OutputQuantization optionally specifies re-quantization of the post-activation output
	// (e.g. for ONNX QLinearMatMul where output is Int8 or Uint8 given yScale and yZeroPoint).
	// When nil (default), the output is floating-point (matching x's float dtype, or Float32
	// when x is pre-quantized).
	OutputQuantization *Quantization

	// QuantizedMatmul is an optimization hint used only when XQuantization == nil:
	// if true, backends with fast integer dot-product kernels may dynamically quantize
	// floating-point x on-the-fly (e.g. to Q8_0/Q8_K blocks for QuantGGML weights, or
	// per-row symmetric Int8 for QuantLinear weights) and accumulate in Int32.
	// Backends that do not support on-the-fly dynamic quantization ignore this hint.
	QuantizedMatmul bool

	// Activation is applied after matmul/rescaling and bias (and before OutputQuantization if set).
	// Defaults to ActivationNone (zero value).
	Activation ActivationConfig

	// WeightLayout specifies the logical axis order of weight:
	//   - DenseLayoutInputOutputs (0, default for Linear/NF4): weight is [K, N].
	//   - DenseLayoutOutputsInput (1, required for QuantGGML, also supported for Linear/NF4):
	//     weight is [N, K] (or [N, bytesPerRow] for QuantGGML).
	WeightLayout DenseLayout
}

// ScaledDotProductAttentionConfig holds optional optimization hints and fused-attention
// parameters for FusedScaledDotProductAttention.
// A nil *ScaledDotProductAttentionConfig means "use defaults" (all optimizations disabled).
// Correctness-affecting fields (Bias, QuerySeqLen, KeyValueSeqLen, dropout, etc.): backends
// that cannot honor them MUST return ErrNotImplemented so the caller falls back to the
// decomposed path.
// Pure optimization hints (e.g. QuantizedMatmuls): backends that do not support them may
// silently ignore them and compute a numerically equivalent result in float arithmetic.
// nil/zero means "unused".
type ScaledDotProductAttentionConfig struct {
	// QuantizedMatmuls: if true, the backend may use dynamic per-head symmetric
	// affine quantization (scale-only, no zero point) to convert float32 Q/K/V slices
	// to uint8 for the Q@K^T and attn@V matmul stages. Accumulation is done in int32,
	// then dequantized back to float32. Softmax and masking remain in float32.
	// This matches ONNX DynamicQuantizeLinear semantics and trades some numerical
	// precision for throughput on hardware with fast integer dot-product instructions
	// (e.g. ARM SDOT/UDOT, x86 VNNI). Backends that do not support quantized matmuls
	// ignore this flag and use float arithmetic.
	QuantizedMatmuls bool

	// QuerySeqLen, KeyValueSeqLen are optional per-batch actual sequence lengths
	// (int32 tensors, shape [B]). When set, the backend masks by sequence length
	// (padding mask) instead of a materialized [S,Skv] mask. Combined with causal=true
	// this is a padding-causal mask. nil = unused.
	QuerySeqLen, KeyValueSeqLen Value

	// Bias is an optional additive attention-score bias broadcast to [B,H,S,Skv]
	// (ALiBi / relative-position). NOT the Q/K/V projection bias. nil = unused.
	Bias Value

	// Scale is the scaling factor applied to query @ key^T.
	// If 0 (the default), it means 1/sqrt(headDim).
	Scale float64

	// Causal specifies whether to apply causal (lower-triangular) masking.
	Causal bool

	// Mask is an optional attention mask of shape [seqLen, kvLen] (or broadcastable).
	// Boolean mask: true = attend, false = ignore.
	// Float/additive mask: added to scores before softmax.
	Mask Value
}

// FusedLinearAttentionConfig holds optional parameters and optimization hints for
// FusedLinearAttention (covering Simple Linear Attention, Mamba-2/SSD, GLA, DeltaNet,
// Gated DeltaNet, and KDA).
//
// A nil *FusedLinearAttentionConfig means defaults (Simple Linear Attention: no decay,
// no delta erasure rule, zero initial state, no Q/K L2 normalization, QueryScale = 1/sqrt(headKDim),
// interleaved KV head expansion, finalState not returned).
//
// Correctness-affecting fields (LogDecay, Beta, InitialState, UseQKL2Norm, QueryScale,
// TiledKVHeads, ReturnFinalState): backends that cannot honor them MUST return
// ErrNotImplemented so the caller falls back to the decomposed path.
//
// Pure optimization hints (QuantizedMatmuls): backends that do not support them may
// silently ignore them and compute a numerically equivalent result in float arithmetic.
type FusedLinearAttentionConfig struct {
	// LogDecay (g) is the optional log-space decay factor (values <= 0; state is scaled by exp(g)).
	// Supported shapes (matching axesLayout):
	//   - nil: no decay (Simple Linear Attention or un-gated DeltaNet).
	//   - BSHD: [B, S, numVHeads] (scalar per-head decay: Mamba-2/SSD, Gated DeltaNet)
	//           or [B, S, numVHeads, headKDim] (channel-wise decay: GLA, KDA).
	//   - BHSD: [B, numVHeads, S] or [B, numVHeads, S, headKDim].
	// Must be floating-point (Float32, Float64, Float16, or BFloat16); internally promoted to
	// Float32 (or Float64 when query is Float64).
	LogDecay Value

	// Beta is the optional delta-rule update gate (typically in (0, 1)).
	//   - nil: pure associative write S_t = decay(S_{t-1}) + k_t v_t^T (Simple, Mamba-2/SSD, GLA).
	//   - non-nil: surgical delta rule S_t = decay(S_{t-1})(I - beta_t k_t k_t^T) + beta_t k_t v_t^T
	//     (DeltaNet, Gated DeltaNet, KDA).
	// Shape: [B, S, numVHeads] for BSHD, or [B, numVHeads, S] for BHSD.
	// Must be floating-point; internally promoted to Float32 (or Float64 when query is Float64).
	Beta Value

	// InitialState is the optional initial recurrent state shaped [B, numVHeads, headKDim, headVDim].
	// If nil, starts from an all-zero state. Must be floating-point; internally promoted to
	// Float32 (or Float64 when query is Float64).
	InitialState Value

	// UseQKL2Norm applies L2 normalization along headKDim (x * rsqrt(sum(x^2) + eps), eps=1e-6)
	// to query and key before query scaling and recurrence.
	UseQKL2Norm bool

	// QueryScale scales queries by this factor before the recurrence.
	//   - 0 (default): 1 / sqrt(headKDim).
	//   - < 0: disables query scaling (scale = 1.0).
	//   - > 0: uses this exact scale factor.
	QueryScale float64

	// TiledKVHeads controls how Q and K heads map to value heads when numVHeads > numKHeads:
	//   - false (default, HuggingFace / FLA): interleaved [k0, k0, ..., k1, k1, ...]
	//     (value head h reads kv head h / (numVHeads / numKHeads)).
	//   - true (llama.cpp / GGUF): tiled [k0, k1, ..., k0, k1, ...]
	//     (value head h reads kv head h % numKHeads).
	TiledKVHeads bool

	// ReturnFinalState, when true, asks the backend to return the updated recurrent state
	// shaped [B, numVHeads, headKDim, headVDim] (Float64 when query is Float64, Float32 otherwise).
	// When false, finalState is omitted (returned as nil) so backends can skip writing the final
	// state matrix to memory.
	ReturnFinalState bool

	// QuantizedMatmuls is an optional optimization hint analogous to
	// ScaledDotProductAttentionConfig.QuantizedMatmuls: when true, backends with fast
	// integer/low-precision dot-product kernels may use dynamic quantized matmuls while keeping
	// the recurrent state in Float32/Float64. Backends that do not support it ignore this flag.
	QuantizedMatmuls bool
}

// FusedTopKConfig configures FusedTopK.
type FusedTopKConfig struct {
	// Axis is the axis along which to select the top k elements.
	Axis int

	// Smallest selects the k smallest elements when true. The default selects the largest.
	Smallest bool
}

// FusedLayerNormConfig configures FusedLayerNorm and FusedLayerNormVJP.
type FusedLayerNormConfig struct {
	// Axes specifies the axes over which to normalize (negative indices are allowed, e.g. -1).
	// If empty, defaults to []int{-1} (the last axis).
	Axes []int

	// Epsilon is the numerical stability constant added inside sqrt (typically 1e-5 or 1e-6).
	Epsilon float64

	// RMSNorm disables mean-centering, computing Root Mean Square (RMS) normalization:
	//
	//	y = x / sqrt(mean(x^2) + Epsilon) * (gamma + GammaOffset) + beta
	//
	// instead of standard LayerNorm:
	//
	//	y = (x - mean(x)) / sqrt(var(x) + Epsilon) * (gamma + GammaOffset) + beta
	RMSNorm bool

	// GammaOffset is an optional constant added to gamma before scaling:
	//
	//	scale = gamma + GammaOffset
	//
	// Used by architectures with zero-centered scale weights such as Gemma 1/2/3 and Qwen 3.5
	// (GammaOffset = 1.0), vs standard scale weights (GammaOffset = 0.0, e.g. Llama, Gemma 4).
	// Ignored when gamma is nil.
	GammaOffset float64

	// NormalizationDType optionally specifies the floating-point dtype used for internal
	// reduction/normalization statistics (e.g. Float32 when x is Float16/BFloat16).
	// When InvalidDType (the zero value), backends default to Float32 for 16-bit floats
	// (Float16/BFloat16) and x's dtype otherwise.
	NormalizationDType dtypes.DType
}

// Clone returns a deep copy of FusedLayerNormConfig (cloning the Axes slice).
func (c FusedLayerNormConfig) Clone() FusedLayerNormConfig {
	if c.Axes != nil {
		axesCopy := make([]int, len(c.Axes))
		copy(axesCopy, c.Axes)
		c.Axes = axesCopy
	}
	return c
}

// FusedRoPEConfig holds configuration parameters for FusedRoPE (Rotary Position Embeddings).
type FusedRoPEConfig struct {
	// SeqAxis is the axis index in x corresponding to the sequence dimension.
	// Negative values count from the end (e.g., -2 for [batch, seq, headDim] or
	// [batch, heads, seq, headDim]; 1 for [batch, seq, heads, headDim]).
	// Must not refer to the last axis (the feature/headDim axis).
	SeqAxis int

	// Interleaved controls how pairs of dimensions along the last axis are formed:
	//   - false (default, "split-half" / NeoX / Llama / Qwen / Gemma / Mistral):
	//     pair i consists of (DimStart + i, DimStart + rotaryHalfDim + i).
	//   - true ("even/odd" / RoFormer / GPT-J / DeepSeek):
	//     pair i consists of (DimStart + 2*i, DimStart + 2*i + 1).
	Interleaved bool

	// DimStart is the starting offset (inclusive) along x's last axis where rotary
	// embeddings are applied (default 0). The rotated slice is
	// [DimStart : DimStart + 2*rotaryHalfDim], where rotaryHalfDim is the last
	// dimension of cos and sin. Elements outside this range are copied unchanged.
	DimStart int

	// Inverse, when true, applies the inverse rotation by -theta (equivalent to
	// negating sin: y1 = x1*cos + x2*sin, y2 = -x1*sin + x2*cos).
	// Used by reverse-mode autodiff (VJP) to compute dx in a single fused pass.
	Inverse bool
}

// FusedOps defines optional fused operations. Backends may implement these for
// better performance; the graph layer falls back to decomposed operations when
// unavailable.
//
// Like with standard ops, if the backend doesn't implement the fused op, return
// ErrNotImplemented (wrapped with a stack).
type FusedOps interface {
	// FusedActivation applies the configured activation function.
	// cfg.Type is obligatory, other fields are optional and specific for activations.
	FusedActivation(x Value, cfg ActivationConfig) (Value, error)

	// FusedActivationVJP computes the vector-jacobian product of the configured activation:
	// dx = dOutput * f'(x) (or dOutput * f'(y)).
	//
	// Parameters:
	//   - y: output of the activation, calculated presumably by FusedActivation.
	//   - x: input to the activation. If cfg.Type.VJPRequiresInput() is false, x can be nil if y is provided.
	//   - dOutput: the incoming adjoint gradient (the "V" in "VJP"), with the same shape as y.
	//   - cfg: the activation configuration.
	FusedActivationVJP(y, x, dOutput Value, cfg ActivationConfig) (Value, error)

	// FusedSoftmax computes softmax along the specified axis.
	//
	// Supported dtypes include Float32, Float64, Float16, and BFloat16 (backends that do not
	// support a given dtype return ErrNotImplemented). The output preserves x's shape and dtype.
	// For half-precision inputs (Float16, BFloat16), internal max-subtraction, exponentials,
	// summation, and normalization are performed in Float32 precision to avoid overflow/underflow
	// before rounding back to x's dtype.
	//
	// Note: unlike the generic softmax in GoMLX's graph package, the fused
	// softmax only accepts one axis. The axis must be non-negative (the caller
	// normalizes negative indices before calling).
	FusedSoftmax(x Value, axis int) (Value, error)

	// FusedLayerNorm applies layer normalization or RMS normalization over the axes specified in config.
	// gamma and beta can be nil if no learned scale/offset is needed.
	// See FusedLayerNormConfig for options (Axes, Epsilon, RMSNorm, GammaOffset, NormalizationDType).
	// Backends that do not support a given option combination (e.g. RMSNorm, GammaOffset != 0,
	// or a specific NormalizationDType) return ErrNotImplemented so callers can fall back cleanly.
	FusedLayerNorm(x, gamma, beta Value, config FusedLayerNormConfig) (Value, error)

	// FusedLayerNormVJP computes the vector-jacobian product (gradients) of FusedLayerNorm
	// with respect to its inputs (x, gamma, and beta).
	//
	// Parameters:
	//   - x: original input tensor to FusedLayerNorm.
	//   - dOutput: incoming adjoint gradient with respect to the output of FusedLayerNorm (same shape as x).
	//   - gamma: scale tensor passed to FusedLayerNorm (can be nil if FusedLayerNorm was called without gamma).
	//   - beta: offset tensor passed to FusedLayerNorm (can be nil if FusedLayerNorm was called without beta).
	//   - config: configuration passed to the forward FusedLayerNorm call.
	//
	// Outputs:
	//   - dx: gradient with respect to x (same shape as x).
	//   - dGamma: gradient with respect to gamma (same shape as gamma, or nil if gamma was nil).
	//   - dBeta: gradient with respect to beta (same shape as beta, or nil if beta was nil).
	FusedLayerNormVJP(x, dOutput, gamma, beta Value, config FusedLayerNormConfig) (dx, dGamma, dBeta Value, err error)

	// FusedDense performs fused matmul + optional bias + optional activation.
	//
	// It does y = activation(x @ W + bias) for DenseLayoutInputOutputs, or
	// y = activation(x @ W^T + bias) for DenseLayoutOutputsInput.
	// Where @ is a standard matmul.
	//
	// - x: [batch..., in_features]
	// - weight: [in_features, out_features...] (if WeightLayout is DenseLayoutInputOutputs)
	//   or [out_features..., in_features] (if WeightLayout is DenseLayoutOutputsInput)
	// - bias: [out_features...] (nil-able).
	// - options: DenseConfig options (activation and weight layout).
	//
	// Note: ActivationSwiGLU is explicitly not supported for FusedDense because it halves the
	// last dimension (output shape changes). This would require allocating temporary memory
	// and complicate the matmul implementation, eliminating the cache-locality gains of epilogue
	// fusion. Instead, use FusedDense with no activation, followed by FusedActivation with
	// ActivationSwiGLU as a separate operation.
	FusedDense(x, weight, bias Value, options DenseConfig) (Value, error)

	// FusedDenseVJP computes the vector-jacobian product (gradients) of FusedDense with respect to
	// its inputs (x, weight, and bias).
	//
	// Parameters:
	//   - x: original input tensor to FusedDense, of shape [batch..., in_features].
	//   - weight: weight tensor to FusedDense.
	//   - bias: bias tensor to FusedDense (can be nil if FusedDense was called without bias).
	//   - y: output of the forward FusedDense call.
	//   - dOutput: incoming adjoint gradient with respect to y (same shape as y).
	//   - options: configuration passed to the forward FusedDense call.
	//
	// Outputs:
	//   - dx: gradient with respect to x (same shape as x).
	//   - dWeight: gradient with respect to weight (same shape as weight).
	//   - dBias: gradient with respect to bias (same shape as bias, or nil if bias was nil).
	//
	// Note: FusedDenseVJP only works for activations that return false to
	// ActivationType.VJPRequiresInput() (such as ActivationNone, ActivationRelu, ActivationSigmoid,
	// ActivationHardSigmoid, ActivationLeakyRelu, ActivationSelu, and ActivationTanh).
	// If the activation requires the input (where VJPRequiresInput() returns true, such as
	// ActivationSilu, ActivationHardSwish, ActivationGelu, and ActivationGeluApproximate), it is
	// recommended to use FusedDense without an activation (ActivationNone), and then use
	// FusedActivation separately so that the pre-activation intermediate can be preserved for
	// FusedActivationVJP.
	FusedDenseVJP(x, weight, bias, y, dOutput Value, options DenseConfig) (dx, dWeight, dBias Value, err error)

	// FusedScaledDotProductAttention computes multi-head scaled dot-product attention.
	//
	// output = softmax(query @ key^T * scale + mask) @ value, computed per-head with GQA support.
	//
	// Conventions:
	// - "numHeads" refers to the number of heads for the query, and "numKVHeads" for the key and value.
	// - "seqLen" refers to the sequence length of the query, and "kvLen" is the sequence length for the key and value.
	//
	// Inputs:
	//   - query, key, value: 4D tensors with matching floating-point dtype (Float32, Float64,
	//     Float16, or BFloat16, as supported by the backend) whose axis ordering is determined
	//     by axesLayout:
	//     For AttentionAxesLayoutBHSD: query [batch, numHeads, seqLen, headDim],
	//                         key/value [batch, numKVHeads, kvLen, headDim].
	//     For AttentionAxesLayoutBSHD: query [batch, seqLen, numHeads, headDim],
	//                         key/value [batch, kvLen, numKVHeads, headDim].
	//   - axesLayout: determines the axis ordering of query/key/value tensors
	//   - options: optional parameters (nil uses defaults). See ScaledDotProductAttentionConfig.
	//     When options.Mask (non-Bool additive mask) or options.Bias is provided, its dtype
	//     must match query's dtype.
	//
	// Half-precision behavior:
	//   - For Float16 and BFloat16 inputs, Q@K^T, scaling, mask/bias addition, softmax
	//     reductions, and P@V weighted accumulation are performed in Float32 precision (or
	//     higher) before rounding the final output tensor back to query's dtype. Backends
	//     that do not support half-precision (or a given options combination) return
	//     ErrNotImplemented so callers can fall back cleanly.
	//
	// Outputs:
	//   - output: same shape and dtype as query.
	//   - statesForVJP: optional (may be nil/empty). When the backend supports a fused backward
	//     (FusedScaledDotProductAttentionVJP), it returns whatever backward-pass state that
	//     backend's fused VJP needs.
	//     The number, semantics and shapes of these values are backend-specific; the VJP is only
	//     ever called with the exact slice this call returned.
	//     Backends without a fused backward return nil/empty here and ErrNotImplemented from the
	//     VJP, so the caller differentiates the decomposed attention instead.
	FusedScaledDotProductAttention(
		query, key, value Value,
		axesLayout AttentionAxesLayout,
		options *ScaledDotProductAttentionConfig) (output Value, statesForVJP []Value, err error)

	// FusedScaledDotProductAttentionVJP computes the gradients (dQuery, dKey, dValue) of
	// FusedScaledDotProductAttention given the forward output, the statesForVJP it returned, and
	// the adjoint output gradient dOutput. The query/key/value and options parameters are
	// the same values passed to the forward call.
	//
	// Backends that return non-nil/non-empty statesForVJP from the forward and implement a fused
	// backward (e.g. the cuDNN flash backward) implement this. Others return ErrNotImplemented so
	// the caller falls back to differentiating the decomposed attention.
	FusedScaledDotProductAttentionVJP(
		query, key, value Value,
		axesLayout AttentionAxesLayout,
		options *ScaledDotProductAttentionConfig,
		output Value, statesForVJP []Value, dOutput Value) (dQuery, dKey, dValue Value, err error)

	// FusedLinearAttention computes multi-head causal linear attention and gated delta-rule
	// recurrences (Simple Linear Attention, Mamba-2/SSD, GLA, DeltaNet, Gated DeltaNet, KDA).
	//
	// Per step t = 0..S-1 and head h = 0..numVHeads-1 (with kv head hk mapped from h):
	//   - Optional L2 norm on q_t, k_t along headKDim (eps=1e-6), followed by q_t *= queryScale.
	//   - State decay: S <- S * exp(g_t) (scalar per-head or per-key-dim channel-wise, if LogDecay != nil).
	//   - Update:
	//     - If Beta != nil (delta rule): delta = (v_t - k_t^T S) * beta_t; S <- S + k_t delta^T
	//     - If Beta == nil (associative): S <- S + k_t v_t^T
	//   - Output: o_t = q_t^T S.
	//
	// Inputs:
	//   - query, key: 4D floating-point tensors (Float32, Float64, Float16, or BFloat16) with
	//     matching dtype and shape [B, S, numKHeads, headKDim] (BSHD) or [B, numKHeads, S, headKDim] (BHSD).
	//   - value: 4D floating-point tensor with matching dtype and shape [B, S, numVHeads, headVDim] (BSHD)
	//     or [B, numVHeads, S, headVDim] (BHSD), where numVHeads is a positive multiple of numKHeads.
	//   - axesLayout: AttentionAxesLayoutBSHD or AttentionAxesLayoutBHSD.
	//   - options: optional configuration (nil uses defaults). See FusedLinearAttentionConfig.
	//
	// Precision:
	//   - For Float16, BFloat16, and Float32 inputs, internal L2 normalization, decay, state
	//     accumulation, and delta updates run in Float32 before rounding output back to query's dtype.
	//   - For Float64 inputs, recurrence math and finalState run in Float64.
	//
	// Outputs:
	//   - output: same shape and dtype as value.
	//   - finalState: shaped [B, numVHeads, headKDim, headVDim] in Float32 (or Float64 when query
	//     is Float64) if options != nil && options.ReturnFinalState; otherwise nil.
	FusedLinearAttention(
		query, key, value Value,
		axesLayout AttentionAxesLayout,
		options *FusedLinearAttentionConfig) (output, finalState Value, err error)

	// QuantizedGather performs a quantized row gather (embedding lookup) with on-the-fly
	// unpacking / dequantization.
	//
	// This is the quantized analogue of row-level Gather (inspired by llama.cpp's ggml_get_rows)
	// and is also the supported way to gather rows from packed sub-byte tables (Int2/Uint2/Int4/Uint4),
	// which StandardOps.Gather does not support directly.
	//
	// Supported modes:
	//   - xQuantization == nil or QuantNone: gathers rows from Int2/Uint2/Int4/Uint4 (or Int8/Uint8) x
	//     and unpacks them losslessly into Int8 (for signed Int2/Int4/Int8) or Uint8 (for unsigned
	//     Uint2/Uint4/Uint8) without scaling. When PackedDType is set on QuantNone/QuantLinear/QuantNF4/QuantFP4,
	//     x may be stored bit-packed in Uint8 with shape [vocabSize, K / ValuesPerStorageUnit] and logical
	//     element dtype PackedDType.
	//   - QuantGGML: x is [vocabSize, bytesPerRow] Uint8 with native GGML block layout;
	//     output is Float32.
	//   - QuantLinear: x is [vocabSize, K] Int2/Uint2/Int4/Uint4/Int8/Uint8 (or [vocabSize, K/vpb] Uint8
	//     with PackedDType) with xQuantization.Scale (Float32/Float16/BFloat16; scalar, 1D [vocabSize], or
	//     2D block-wise) and optional xQuantization.ZeroPoint; output matches Scale's DType.
	//   - QuantNF4 / QuantFP4: x is [vocabSize, K] Int4/Uint4/Int8/Uint8 (or [vocabSize, K/2] Uint8 with
	//     PackedDType) with xQuantization.Scale (Float32/Float16/BFloat16); output matches Scale's DType.
	//
	// Inputs:
	//   - x: [vocabSize, bytesPerRow] Uint8 (QuantGGML), [vocabSize, K/vpb] Uint8 (when PackedDType is set),
	//     or [vocabSize, K] quantized integer (xQuantization == nil, QuantNone, QuantLinear, QuantNF4, or QuantFP4).
	//   - indices: integer tensor with last dimension = 1 (same as Gather convention).
	//     For embeddings: [batch, seqLen, 1].
	//   - xQuantization: describes how to unpack/dequantize the rows of x, or nil to gather and unpack
	//     sub-byte/8-bit integer elements directly to Int8/Uint8.
	//
	// Output: tensor with shape [batch..., K] (Float32 for QuantGGML, Scale.DType for
	// QuantLinear/QuantNF4/QuantFP4, or Int8/Uint8 when xQuantization == nil or QuantNone).
	//   For embeddings with indices [batch, seqLen, 1]: output is [batch, seqLen, K].
	QuantizedGather(x, indices Value,
		xQuantization *Quantization) (Value, error)

	// FusedQuantizedDense performs fused quantized matrix multiplication + optional bias +
	// optional activation (+ optional output re-quantization), without materializing the full
	// dequantized weight tensor in memory:
	//
	//   - Weight-only quantization (options.XQuantization == nil):
	//     z = x @ dequant(weight, options.WeightQuantization) + bias
	//     (transposing dequant(weight) when options.WeightLayout == DenseLayoutOutputsInput; if
	//     options.QuantizedMatmul is true, backends may dynamically quantize x internally to run
	//     integer SIMD dot products).
	//   - Pre-quantized x + weight integer matmul (options.XQuantization != nil):
	//     supports QuantLinear (exact Int32 accumulation of (x - xZP) @ (w - wZP) rescaled by
	//     xScale * wScale) and QuantGGML (GGMLQ8_0 / GGMLQ8_K paired per-block Int32 dot products
	//     scaled by d_x * d_w into Float32).
	//   - Bias conventions (when bias != nil, shape [N]):
	//     Floating-point bias (matching x's float DType when XQuantization == nil, or
	//     Float32/Float16/BFloat16 when XQuantization != nil) is already in real units and is added
	//     in floating-point AFTER dequantization / (xScale * wScale) rescaling and BEFORE
	//     options.Activation / options.OutputQuantization.
	//     Int32 bias (valid only for QuantLinear XQuantization when neither XQuantization.Scale nor
	//     WeightQuantization.Scale is sub-blocked along K) is pre-quantized at scale xScale * wScale[n]
	//     (i.e. bias_int32[n] = round(bias_float[n] / (xScale * wScale[n]))) and is added directly to
	//     the Int32 accumulator BEFORE converting to Float32 and multiplying by xScale * wScale:
	//     z[m, n] = float32(acc_int32[m, n] + bias[n]) * (xScale[m] * wScale[n]).
	//   - Optional output quantization (options.OutputQuantization != nil):
	//     re-quantizes the post-activation float output to Int8 or Uint8.
	//
	// Inputs:
	//   - x: [batch..., K] floating-point (when XQuantization == nil) or quantized integer/block
	//     tensor ([batch..., K] Int8/Uint8 for QuantLinear, [batch..., bytesPerRowX] Uint8 for QuantGGML).
	//   - weight: [K, N] (DenseLayoutInputOutputs) or [N, K] (DenseLayoutOutputsInput) with DType
	//     Int2/Uint2/Int4/Uint4/Int8/Uint8 for QuantLinear/QuantNF4/QuantFP4; or [N, bytesPerRow] Uint8 for
	//     QuantGGML (requires DenseLayoutOutputsInput, bytesPerRow = (K / valuesPerBlock) * bytesPerBlock).
	//   - bias: optional [N] tensor (nil for no bias); floating-point (added after dequantization/rescaling)
	//     or Int32 (added to the Int32 accumulator before xScale * wScale rescaling when XQuantization uses
	//     QuantLinear without K sub-blocking), applied before options.Activation and options.OutputQuantization.
	//   - options: FusedQuantizedDenseConfig (WeightQuantization must not be nil).
	//
	// Note: Like FusedDense, ActivationSwiGLU is not supported here because it halves the output dimension;
	// emit FusedQuantizedDense with ActivationNone followed by FusedActivation(ActivationSwiGLU).
	//
	// Migration note: quantization, layout, and activation options are grouped in FusedQuantizedDenseConfig,
	// QuantGGML weights require WeightLayout = DenseLayoutOutputsInput, scalar [] and 1D [N] scales no longer
	// need [K, NumBlocks] broadcasts, and QuantLinear ZeroPoint uses the standard pre-scale convention
	// real = (float(q) - float(zp)) * scale (legacy additive offsets convert via zero_point = -offset / scale).
	FusedQuantizedDense(x, weight, bias Value, options FusedQuantizedDenseConfig) (Value, error)

	// FusedQuantizedDenseVJP computes the vector-Jacobian product (backward pass) of FusedQuantizedDense
	// with respect to floating-point x and optional floating-point bias, keeping quantized weight frozen
	// (essential for QLoRA and quantized fine-tuning where gradients flow through frozen base weights into
	// trainable adapters without materializing [K, N] float weights in memory).
	//
	// Let z = x @ dequant(weight) + bias and y = activation(z). Given upstream dOutput = dL/dy:
	//   dZ    = dOutput * activation'(z)   (derived from y when Activation != ActivationNone)
	//   dx    = dZ @ dequant(weight)^T     (respecting options.WeightLayout)
	//   dBias = sum_{batch...}(dZ)         (nil if bias == nil)
	//
	// Memory-saving nil inputs:
	//   - x may be nil if !options.Activation.VJPRequiresInput() (since quantized weights are frozen,
	//     dWeight is not computed, so x does not need to be saved across the forward-backward boundary!).
	//   - y may be nil when options.Activation.Type == ActivationNone.
	//
	// Only supported when options.XQuantization == nil and options.OutputQuantization == nil.
	FusedQuantizedDenseVJP(x, weight, bias, y, dOutput Value, options FusedQuantizedDenseConfig) (dx, dBias Value, err error)

	// FusedAttentionQKVProjection performs fused Query-Key-Value projection: a single large matmul
	// merged with a scatter into separate query (Q), key (K), value (V) outputs with optional
	// per-projection bias.
	//
	// The caller is expected to flatten any leading dimensions (e.g. batch and sequence) into a
	// single "batch" axis before calling, and reshape the outputs afterwards. For example, with
	// BSHD layout the caller reshapes [batch, seqLen, inFeatures] → [batch*seqLen, inFeatures],
	// calls this method, then reshapes each output back to [batch, seqLen, ...].
	//
	// Inputs:
	//   - x: [batch, inFeatures] (batch may include a merged sequence dimension)
	//   - wQKV: [inFeatures, queryDim+2*keyValueDim] (Q/K/V weights concatenated along last axis)
	//   - biasQ: [queryDim] (optional, nil for no bias)
	//   - biasK: [keyValueDim] (optional, nil for no bias)
	//   - biasV: [keyValueDim] (optional, nil for no bias)
	//
	// Parameters:
	//   - queryDim: output dimension for query projection
	//   - keyValueDim: output dimension for key and value projections
	//
	// Outputs: query [batch, queryDim], key [batch, keyValueDim], value [batch, keyValueDim]
	FusedAttentionQKVProjection(
		x, wQKV, biasQ, biasK, biasV Value,
		queryDim, keyValueDim int) (
		query, key, value Value, err error)

	// FusedRoPE applies Rotary Position Embeddings (RoPE) to x using pre-computed cos and sin
	// frequency tables.
	//
	// Inputs:
	//   - x: floating-point tensor (Float32, Float64, Float16, or BFloat16) of rank >= 2,
	//     shaped [..., seqLen, ..., headDim], where config.SeqAxis identifies the sequence axis
	//     and the last axis is the feature/head dimension.
	//   - cos, sin: floating-point tensors with matching shape and dtype equal to x's dtype
	//     (or Float32 when x is Float16/BFloat16). Supported shapes:
	//       - 2D: [seqLen, rotaryHalfDim] (broadcast across all batch and head axes of x).
	//       - (seqAxis+2)D: [b_0, ..., b_{seqAxis-1}, seqLen, rotaryHalfDim] (batched positions).
	//       - Full rank (x.Rank()): [d_0, ..., d_{rank-2}, rotaryHalfDim] with size-1 broadcast axes.
	//
	// Rotation math for each pair (x1, x2) in [config.DimStart : config.DimStart + 2*rotaryHalfDim]:
	//   - Forward (config.Inverse == false):
	//       y1 = x1*cos - x2*sin
	//       y2 = x1*sin + x2*cos
	//   - Inverse (config.Inverse == true):
	//       y1 = x1*cos + x2*sin
	//       y2 = -x1*sin + x2*cos
	//
	// Elements outside [config.DimStart : config.DimStart + 2*rotaryHalfDim] along the last axis
	// are copied through unchanged (partial RoPE). For Float16/BFloat16 inputs, rotation arithmetic
	// is performed in Float32 before rounding back to x's dtype.
	//
	// Output: tensor with the same shape and dtype as x.
	FusedRoPE(x, cos, sin Value, config FusedRoPEConfig) (Value, error)

	// FusedTopK returns sorted values and Int32 indices of the k largest (or
	// smallest when cfg.Smallest is true) elements along cfg.Axis. Ties prefer the
	// lower original index. k must be positive and no larger than the axis.
	FusedTopK(operand Value, k int, cfg FusedTopKConfig) (values, indices Value, err error)
}
