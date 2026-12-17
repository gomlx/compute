// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package activations implements and registers activation functions, their VJPs,
// and fused epilogue kernels (BiasTileFn and RowPostOpFn) for gobackend.
//
// Adding a new element-wise compute.ActivationType:
//  1. compute/ops_fused.go: add enum value, VJPRequiresInput(), and regenerate enumer.
//  2. activations/nosimd.go: implement & register forward and VJP kernels for Float32, Float64, BFloat16, Float16.
//  3. activations/simd_full_base.go & simd_half_base.go: implement portable SIMD forward & VJP kernels
//     (using support/simdmath helpers as needed), and register them in activations/simd.go.
//  4. activations/simd_rowpostop_base.go: implement single-pass fused RowPostOp (bias+residual+activation)
//     for Float32/Float64 and register it in activations/simd.go. (If omitted, GetRowPostOpForConfig
//     falls back safely to a two-pass add + kernel wrapper.)
//  5. Optional arch-specific assembly in activations/{avx512,avx2,neon}: register KernelFn, BiasTileFn,
//     and/or MakeTwoPassRowPostOp at PriorityAVX512/PriorityAVX2/PriorityNEON when asm beats portable SIMD.
//  6. Run `go generate ./internal/gobackend/activations/...` and add tests in activations_test.go.
package activations

import (
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/dtypes/gotype"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

// InPlaceFn applies an activation function in-place to a contiguous slice of elements.
type InPlaceFn[T any] func(data []T)

// BiasTileFn applies bias addition and activation in-place to a 2D sub-tile of output rows:
//
//	for r := 0; r < numRows; r++ {
//	    for c := 0; c < width; c++ {
//	        out[r*rowStride + c] = act(out[r*rowStride + c] + bias[c])
//	    }
//	}
//
// out must have length at least (numRows-1)*rowStride + width, and bias must have length at least width.
type BiasTileFn[T any] func(out []T, rowStride, numRows, width int, bias []T)

// RowPostOpFn applies fused copy/in-place scalar bias, elementwise vector addition, and activation
// across a single contiguous row:
//
//	dst[i] = act(src[i] + (bias if hasBias) + (res[i] if len(res) >= len(dst)))
//
// dst and src may alias for in-place execution. res may be nil/empty, a ConvGeneral residual row,
// or a FusedDense column-bias vector (with hasBias == false).
type RowPostOpFn[T any] func(dst, src, res []T, hasBias bool, bias T)

// KernelFn applies an activation function from in to out (in and out can be the same slice).
type KernelFn[T any] func(in, out []T)

// SwiGLUFn applies SwiGLU activation: out[m*H + j] = silu(gate[m*2H + j]) * val[m*2H + H + j].
type SwiGLUFn[T any] func(in, out []T, numRows, hiddenDim int)

// VJPKernelFn applies the VJP of an activation: dx = dOutput * f'(y or x).
// Note: y and/or x may be empty/nil depending on whether the activation requires x.
type VJPKernelFn[T any] func(y, x, dOutput, dx []T)

// SwiGLUVJPFn applies SwiGLU VJP:
// x: input of shape [numRows, 2*hiddenDim]
// dOutput: adjoint gradient of shape [numRows, hiddenDim]
// dx: resulting gradient of shape [numRows, 2*hiddenDim]
type SwiGLUVJPFn[T any] func(x, dOutput, dx []T, numRows, hiddenDim int)

// DefaultMinParallelChunk is the default minimum number of elements per parallel worker chunk.
const DefaultMinParallelChunk = 32768

// KernelMetadata holds properties and platform-tunable parameters for a registered activation kernel.
// Because registrations store a *KernelMetadata pointer, package-level metadata structs can be
// initialized or adjusted at runtime for the target platform without re-registering kernels.
type KernelMetadata struct {
	// MinParallelChunk is the minimum number of elements per parallel worker chunk.
	// If <= 0, DefaultMinParallelChunk is used.
	MinParallelChunk int
}

// EffectiveMinParallelChunk returns MinParallelChunk if positive, or DefaultMinParallelChunk.
func (m *KernelMetadata) EffectiveMinParallelChunk() int {
	if m != nil && m.MinParallelChunk > 0 {
		return m.MinParallelChunk
	}
	return DefaultMinParallelChunk
}

// DefaultKernelMetadata is the default metadata used when nil is passed to Register*.
var DefaultKernelMetadata = KernelMetadata{
	MinParallelChunk: DefaultMinParallelChunk,
}

type registrationKey struct {
	act   compute.ActivationType
	dtype dtypes.DType
}

type registeredImpl struct {
	name     string
	inPlace  any
	kernel   any
	priority gobackend.RegisterPriority
	meta     *KernelMetadata
}

type registeredVJPImpl struct {
	name     string
	kernel   any
	priority gobackend.RegisterPriority
	meta     *KernelMetadata
}

type registeredSwiGLUImpl struct {
	name     string
	kernel   any
	priority gobackend.RegisterPriority
	meta     *KernelMetadata
}

var (
	registryMu        sync.RWMutex
	registry          = make(map[registrationKey]*registeredImpl)
	biasTileRegistry  = make(map[registrationKey]*registeredSwiGLUImpl)
	rowPostOpRegistry = make(map[registrationKey]*registeredSwiGLUImpl)
	swigluRegistry    = make(map[dtypes.DType]*registeredSwiGLUImpl)
	vjpRegistry       = make(map[registrationKey]*registeredVJPImpl)
	swigluVJPRegistry = make(map[dtypes.DType]*registeredSwiGLUImpl)

	// Optional portable SIMD hooks populated by simd.go when built with GOEXPERIMENT=simd.
	rowAddFloat32SIMDFn               func(dst, src, res []float32, hasBias bool, bias float32)
	rowAddFloat64SIMDFn               func(dst, src, res []float64, hasBias bool, bias float64)
	softplusWithBetaFloat32SIMDFn     func(in, out []float32, beta float64)
	softplusWithBetaFloat64SIMDFn     func(in, out []float64, beta float64)
	softplusWithBetaBF16SIMDFn        func(in, out []bfloat16.BFloat16, beta float64)
	softplusWithBetaF16SIMDFn         func(in, out []float16.Float16, beta float64)
	vjpSoftplusWithBetaFloat32SIMDFn  func(y, x, dOutput, dx []float32, beta float64)
	vjpSoftplusWithBetaFloat64SIMDFn  func(y, x, dOutput, dx []float64, beta float64)
	vjpSoftplusWithBetaBF16SIMDFn     func(y, x, dOutput, dx []bfloat16.BFloat16, beta float64)
	vjpSoftplusWithBetaF16SIMDFn      func(y, x, dOutput, dx []float16.Float16, beta float64)
	rowPostOpSoftplusBetaFloat32SIMDFn func(dst, src, res []float32, hasBias bool, bias float32, beta float64)
	rowPostOpSoftplusBetaFloat64SIMDFn func(dst, src, res []float64, hasBias bool, bias float64, beta float64)
)

// RegisterBiasTile registers a fused bias + activation 2D tile kernel for a specific activation type and data type.
func RegisterBiasTile[T gotype.Supported](name string, act compute.ActivationType, fn BiasTileFn[T], priority gobackend.RegisterPriority) {
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := biasTileRegistry[key]
	if exists && priority < current.priority {
		return
	}
	biasTileRegistry[key] = &registeredSwiGLUImpl{
		name:     name,
		kernel:   fn,
		priority: priority,
	}
	klog.V(2).Infof("Registered bias-tile activation %s/%s: %q (priority %d)", act, dtype, name, priority)
}

// GetBiasTile returns the registered fused bias + activation 2D tile kernel for the given activation type and data type T.
// Returns nil if none is registered.
func GetBiasTile[T gotype.Supported](act compute.ActivationType) BiasTileFn[T] {
	if act == compute.ActivationNone {
		return nil
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.RLock()
	impl, exists := biasTileRegistry[key]
	registryMu.RUnlock()

	if !exists || impl == nil {
		return nil
	}
	return impl.kernel.(BiasTileFn[T])
}

// RegisterRowPostOp registers a fused copy/in-place bias + residual + activation row kernel
// for a specific activation type and data type.
func RegisterRowPostOp[T gotype.Supported](name string, act compute.ActivationType, fn RowPostOpFn[T], priority gobackend.RegisterPriority) {
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := rowPostOpRegistry[key]
	if exists && priority < current.priority {
		return
	}
	rowPostOpRegistry[key] = &registeredSwiGLUImpl{
		name:     name,
		kernel:   fn,
		priority: priority,
	}
	klog.V(2).Infof("Registered row-postop activation %s/%s: %q (priority %d)", act, dtype, name, priority)
}

// GetRowPostOp returns the registered RowPostOpFn for the given activation type and data type T,
// or nil if none is explicitly registered.
func GetRowPostOp[T gotype.Supported](act compute.ActivationType) RowPostOpFn[T] {
	if act == compute.ActivationNone {
		return nil
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.RLock()
	impl, exists := rowPostOpRegistry[key]
	registryMu.RUnlock()

	if !exists || impl == nil {
		return nil
	}
	return impl.kernel.(RowPostOpFn[T])
}

// RowAdd applies fused copy/in-place scalar bias and/or elementwise vector addition:
//
//	dst[i] = src[i] + (bias if hasBias) + (res[i] if len(res) >= len(dst))
func RowAdd[T gotype.Supported](dst, src, res []T, hasBias bool, bias T) {
	n := len(dst)
	if n == 0 {
		return
	}
	switch d := any(dst).(type) {
	case []float32:
		s := any(src).([]float32)
		var r []float32
		if len(res) >= n {
			r = any(res).([]float32)
		}
		b := any(bias).(float32)
		if fn := rowAddFloat32SIMDFn; fn != nil {
			fn(d, s, r, hasBias, b)
			return
		}
		rowAddScalar(d, s, r, hasBias, b)
	case []float64:
		s := any(src).([]float64)
		var r []float64
		if len(res) >= n {
			r = any(res).([]float64)
		}
		b := any(bias).(float64)
		if fn := rowAddFloat64SIMDFn; fn != nil {
			fn(d, s, r, hasBias, b)
			return
		}
		rowAddScalar(d, s, r, hasBias, b)
	case []bfloat16.BFloat16:
		s := any(src).([]bfloat16.BFloat16)
		hasRes := len(res) >= n
		var r []bfloat16.BFloat16
		if hasRes {
			r = any(res).([]bfloat16.BFloat16)
		}
		b := any(bias).(bfloat16.BFloat16).Float32()
		for i := range n {
			v := s[i].Float32()
			if hasBias {
				v += b
			}
			if hasRes {
				v += r[i].Float32()
			}
			d[i] = bfloat16.FromFloat32(v)
		}
	case []float16.Float16:
		s := any(src).([]float16.Float16)
		hasRes := len(res) >= n
		var r []float16.Float16
		if hasRes {
			r = any(res).([]float16.Float16)
		}
		b := any(bias).(float16.Float16).Float32()
		for i := range n {
			v := s[i].Float32()
			if hasBias {
				v += b
			}
			if hasRes {
				v += r[i].Float32()
			}
			d[i] = float16.FromFloat32(v)
		}
	}
}

func rowAddScalar[T float32 | float64](dst, src, res []T, hasBias bool, bias T) {
	n := len(dst)
	hasRes := len(res) >= n
	switch {
	case hasBias && hasRes:
		for i := range n {
			dst[i] = src[i] + bias + res[i]
		}
	case hasBias:
		for i := range n {
			dst[i] = src[i] + bias
		}
	case hasRes:
		for i := range n {
			dst[i] = src[i] + res[i]
		}
	default:
		copy(dst, src[:n])
	}
}

// MakeTwoPassRowPostOp builds a RowPostOpFn that uses RowAdd followed by kernelFn in-place.
// When neither bias nor residual is present, it invokes kernelFn(src, dst) directly in one pass.
// Used both as the generic fallback and by arch packages whose handwritten assembly activation
// kernels (e.g. AVX-512/AVX2/NEON SiLU, GELU, Sigmoid, Tanh) outperform single-pass portable SIMD.
func MakeTwoPassRowPostOp[T gotype.Supported](kernelFn KernelFn[T]) RowPostOpFn[T] {
	return func(dst, src, res []T, hasBias bool, bias T) {
		n := len(dst)
		if n == 0 {
			return
		}
		if !hasBias && len(res) < n {
			kernelFn(src[:n], dst)
			return
		}
		RowAdd(dst, src, res, hasBias, bias)
		kernelFn(dst, dst)
	}
}

// Register registers an in-place activation function for a specific activation type and data type.
// If an implementation is already registered with a higher priority, this call is ignored.
func Register[T gotype.Supported](name string, act compute.ActivationType, fn InPlaceFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	kernel := func(in, out []T) {
		if len(in) > 0 && &in[0] != &out[0] {
			copy(out, in)
		}
		fn(out)
	}
	registerInternal[T](name, act, fn, kernel, priority, meta)
}

// RegisterKernel registers a kernel function (supporting both in-place and out-of-place).
func RegisterKernel[T gotype.Supported](name string, act compute.ActivationType, fn KernelFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	inPlace := func(data []T) {
		fn(data, data)
	}
	registerInternal[T](name, act, inPlace, fn, priority, meta)
}

func registerInternal[T gotype.Supported](name string, act compute.ActivationType, inPlace InPlaceFn[T], kernel KernelFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	if meta == nil {
		meta = &DefaultKernelMetadata
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := registry[key]
	if exists && priority < current.priority {
		klog.V(2).Infof("Activation %s/%s (%q) ignored: priority %d < existing %d",
			act, dtype, name, priority, current.priority)
		return
	}
	registry[key] = &registeredImpl{
		name:     name,
		inPlace:  inPlace,
		kernel:   kernel,
		priority: priority,
		meta:     meta,
	}
	klog.V(2).Infof("Registered activation %s/%s: %q (priority %d)", act, dtype, name, priority)
}

// RegisterSwiGLU registers a SwiGLU kernel for a specific data type.
func RegisterSwiGLU[T gotype.Supported](name string, fn SwiGLUFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	if meta == nil {
		meta = &DefaultKernelMetadata
	}
	dtype := dtypes.FromGenericsType[T]()
	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := swigluRegistry[dtype]
	if exists && priority < current.priority {
		return
	}
	swigluRegistry[dtype] = &registeredSwiGLUImpl{
		name:     name,
		kernel:   fn,
		priority: priority,
		meta:     meta,
	}
	klog.V(2).Infof("Registered SwiGLU/%s: %q (priority %d)", dtype, name, priority)
}

// Get returns the registered in-place activation function for the given activation type and data type T.
// Returns nil if activation is ActivationNone or if no implementation is registered.
func Get[T gotype.Supported](act compute.ActivationType) InPlaceFn[T] {
	fn, _ := GetWithMetadata[T](act)
	return fn
}

// GetWithMetadata returns the registered in-place activation function and its metadata.
// Returns (nil, nil) if activation is ActivationNone or if no implementation is registered.
func GetWithMetadata[T gotype.Supported](act compute.ActivationType) (InPlaceFn[T], *KernelMetadata) {
	if act == compute.ActivationNone {
		return nil, nil
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.RLock()
	impl, exists := registry[key]
	registryMu.RUnlock()

	if !exists || impl == nil {
		return nil, nil
	}
	return impl.inPlace.(InPlaceFn[T]), impl.meta
}

// GetKernel returns the registered kernel function for the given activation type and data type T.
func GetKernel[T gotype.Supported](act compute.ActivationType) KernelFn[T] {
	fn, _ := GetKernelWithMetadata[T](act)
	return fn
}

// GetKernelWithMetadata returns the registered kernel function and its metadata.
func GetKernelWithMetadata[T gotype.Supported](act compute.ActivationType) (KernelFn[T], *KernelMetadata) {
	if act == compute.ActivationNone {
		return nil, nil
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.RLock()
	impl, exists := registry[key]
	registryMu.RUnlock()

	if !exists || impl == nil {
		return nil, nil
	}
	return impl.kernel.(KernelFn[T]), impl.meta
}

// GetSwiGLU returns the registered SwiGLU function for data type T.
func GetSwiGLU[T gotype.Supported]() SwiGLUFn[T] {
	fn, _ := GetSwiGLUWithMetadata[T]()
	return fn
}

// GetSwiGLUWithMetadata returns the registered SwiGLU function and its metadata for data type T.
func GetSwiGLUWithMetadata[T gotype.Supported]() (SwiGLUFn[T], *KernelMetadata) {
	dtype := dtypes.FromGenericsType[T]()
	registryMu.RLock()
	impl, exists := swigluRegistry[dtype]
	registryMu.RUnlock()
	if !exists || impl == nil {
		return nil, nil
	}
	return impl.kernel.(SwiGLUFn[T]), impl.meta
}

// Apply applies the given activation function in-place across the slice.
// If the slice is large and workers are available, work is parallelized in chunks.
func Apply[T gotype.Supported](backend *gobackend.Backend, act compute.ActivationType, data []T) {
	Execute[T](backend, act, data, data)
}

// Execute applies the given activation function from in to out (in and out can be the same slice).
func Execute[T gotype.Supported](backend *gobackend.Backend, act compute.ActivationType, in, out []T) {
	ExecuteConfig[T](backend, compute.ActivationConfig{Type: act}, in, out)
}

// GetKernelForConfig returns the kernel and metadata for cfg, supporting parameterized
// activations such as ActivationSoftplus with custom Beta != 1.0.
func GetKernelForConfig[T gotype.Supported](cfg compute.ActivationConfig) (KernelFn[T], *KernelMetadata) {
	if cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0 {
		beta := cfg.EffectiveBeta()
		switch dtypes.FromGenericsType[T]() {
		case dtypes.Float32:
			if simdFn := softplusWithBetaFloat32SIMDFn; simdFn != nil {
				fn := KernelFn[float32](func(in, out []float32) { simdFn(in, out, beta) })
				return any(fn).(KernelFn[T]), &DefaultKernelMetadata
			}
			fn := KernelFn[float32](func(in, out []float32) { SoftplusWithBetaNoSIMD(in, out, beta) })
			return any(fn).(KernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.Float64:
			if simdFn := softplusWithBetaFloat64SIMDFn; simdFn != nil {
				fn := KernelFn[float64](func(in, out []float64) { simdFn(in, out, beta) })
				return any(fn).(KernelFn[T]), &DefaultKernelMetadata
			}
			fn := KernelFn[float64](func(in, out []float64) { SoftplusWithBetaNoSIMD(in, out, beta) })
			return any(fn).(KernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.BFloat16:
			if simdFn := softplusWithBetaBF16SIMDFn; simdFn != nil {
				fn := KernelFn[bfloat16.BFloat16](func(in, out []bfloat16.BFloat16) { simdFn(in, out, beta) })
				return any(fn).(KernelFn[T]), &DefaultKernelMetadata
			}
			fn := KernelFn[bfloat16.BFloat16](func(in, out []bfloat16.BFloat16) { softplusBF16WithBetaNoSIMD(in, out, beta) })
			return any(fn).(KernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.Float16:
			if simdFn := softplusWithBetaF16SIMDFn; simdFn != nil {
				fn := KernelFn[float16.Float16](func(in, out []float16.Float16) { simdFn(in, out, beta) })
				return any(fn).(KernelFn[T]), &DefaultKernelMetadata
			}
			fn := KernelFn[float16.Float16](func(in, out []float16.Float16) { softplusF16WithBetaNoSIMD(in, out, beta) })
			return any(fn).(KernelFn[T]), &NoSIMDTranscendentalMetadata
		}
	}
	return GetKernelWithMetadata[T](cfg.Type)
}

// GetRowPostOpForConfig returns the best fused RowPostOpFn for cfg (supporting all element-wise
// activations including parameterized Softplus with custom Beta != 1.0).
// If no specialized RowPostOpFn is registered for (cfg, T), falls back to MakeTwoPassRowPostOp
// wrapping GetKernelForConfig[T](cfg). Returns nil for ActivationNone or unimplemented activations.
func GetRowPostOpForConfig[T gotype.Supported](cfg compute.ActivationConfig) RowPostOpFn[T] {
	if cfg.Type == compute.ActivationNone {
		return nil
	}
	if cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0 {
		beta := cfg.EffectiveBeta()
		switch dtypes.FromGenericsType[T]() {
		case dtypes.Float32:
			if simdFn := rowPostOpSoftplusBetaFloat32SIMDFn; simdFn != nil {
				fn := RowPostOpFn[float32](func(dst, src, res []float32, hasBias bool, bias float32) {
					simdFn(dst, src, res, hasBias, bias, beta)
				})
				return any(fn).(RowPostOpFn[T])
			}
		case dtypes.Float64:
			if simdFn := rowPostOpSoftplusBetaFloat64SIMDFn; simdFn != nil {
				fn := RowPostOpFn[float64](func(dst, src, res []float64, hasBias bool, bias float64) {
					simdFn(dst, src, res, hasBias, bias, beta)
				})
				return any(fn).(RowPostOpFn[T])
			}
		}
		kernelFn, _ := GetKernelForConfig[T](cfg)
		if kernelFn == nil {
			return nil
		}
		return MakeTwoPassRowPostOp(kernelFn)
	}
	if fn := GetRowPostOp[T](cfg.Type); fn != nil {
		return fn
	}
	kernelFn, _ := GetKernelForConfig[T](cfg)
	if kernelFn == nil {
		return nil
	}
	return MakeTwoPassRowPostOp(kernelFn)
}

// GetForConfig returns the in-place activation function and metadata for cfg.
func GetForConfig[T gotype.Supported](cfg compute.ActivationConfig) (InPlaceFn[T], *KernelMetadata) {
	if cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0 {
		fn, meta := GetKernelForConfig[T](cfg)
		if fn == nil {
			return nil, nil
		}
		return func(data []T) { fn(data, data) }, meta
	}
	return GetWithMetadata[T](cfg.Type)
}

// GetBiasTileForConfig returns a fused bias+activation 2D tile kernel for cfg, or nil if
// none applies (including parameterized activations with non-default parameters).
func GetBiasTileForConfig[T gotype.Supported](cfg compute.ActivationConfig) BiasTileFn[T] {
	if cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0 {
		return nil
	}
	return GetBiasTile[T](cfg.Type)
}

// ApplyConfig applies cfg in-place across data.
func ApplyConfig[T gotype.Supported](backend *gobackend.Backend, cfg compute.ActivationConfig, data []T) {
	ExecuteConfig[T](backend, cfg, data, data)
}

// ExecuteConfig applies cfg from in to out (in and out may alias).
func ExecuteConfig[T gotype.Supported](backend *gobackend.Backend, cfg compute.ActivationConfig, in, out []T) {
	if len(in) == 0 {
		return
	}
	if cfg.Type == compute.ActivationNone {
		if &in[0] != &out[0] {
			copy(out, in)
		}
		return
	}
	fn, meta := GetKernelForConfig[T](cfg)
	if fn == nil {
		klog.Warningf("No registered activation implementation for act=%s dtype=%s",
			cfg.Type, dtypes.FromGenericsType[T]())
		return
	}

	n := len(in)
	minChunk := meta.EffectiveMinParallelChunk()
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && n > minChunk {
		backend.Scheduler.ParallelizeChunks(n, minChunk, func(start, end int) {
			fn(in[start:end], out[start:end])
		})
	} else {
		fn(in, out)
	}
}

// ExecuteSwiGLU applies SwiGLU activation across numRows rows of width 2*hiddenDim to out of width hiddenDim.
func ExecuteSwiGLU[T gotype.Supported](backend *gobackend.Backend, in, out []T, numRows, hiddenDim int) {
	fn, meta := GetSwiGLUWithMetadata[T]()
	if fn == nil {
		klog.Warningf("No registered SwiGLU implementation for dtype=%s", dtypes.FromGenericsType[T]())
		return
	}

	totalWork := numRows * hiddenDim
	minChunk := meta.EffectiveMinParallelChunk()
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalWork > minChunk && numRows > 1 {
		minRows := max(minChunk/hiddenDim, 1)
		backend.Scheduler.ParallelizeChunks(numRows, minRows, func(rStart, rEnd int) {
			chunkRows := rEnd - rStart
			inOffset := rStart * 2 * hiddenDim
			outOffset := rStart * hiddenDim
			fn(in[inOffset:inOffset+chunkRows*2*hiddenDim], out[outOffset:outOffset+chunkRows*hiddenDim], chunkRows, hiddenDim)
		})
	} else {
		fn(in, out, numRows, hiddenDim)
	}
}

// RegisterVJPKernel registers a VJP kernel function for a specific activation type and data type.
func RegisterVJPKernel[T gotype.Supported](name string, act compute.ActivationType, fn VJPKernelFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	if meta == nil {
		meta = &DefaultKernelMetadata
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := vjpRegistry[key]
	if exists && priority < current.priority {
		return
	}
	vjpRegistry[key] = &registeredVJPImpl{
		name:     name,
		kernel:   fn,
		priority: priority,
		meta:     meta,
	}
	klog.V(2).Infof("Registered activation VJP %s/%s: %q (priority %d)", act, dtype, name, priority)
}

// RegisterSwiGLUVJP registers a SwiGLU VJP kernel for a specific data type.
func RegisterSwiGLUVJP[T gotype.Supported](name string, fn SwiGLUVJPFn[T], priority gobackend.RegisterPriority, meta *KernelMetadata) {
	if meta == nil {
		meta = &DefaultKernelMetadata
	}
	dtype := dtypes.FromGenericsType[T]()
	registryMu.Lock()
	defer registryMu.Unlock()

	current, exists := swigluVJPRegistry[dtype]
	if exists && priority < current.priority {
		return
	}
	swigluVJPRegistry[dtype] = &registeredSwiGLUImpl{
		name:     name,
		kernel:   fn,
		priority: priority,
		meta:     meta,
	}
	klog.V(2).Infof("Registered SwiGLU VJP/%s: %q (priority %d)", dtype, name, priority)
}

// GetVJPKernel returns the registered VJP kernel function for the given activation type and data type T.
func GetVJPKernel[T gotype.Supported](act compute.ActivationType) VJPKernelFn[T] {
	fn, _ := GetVJPKernelWithMetadata[T](act)
	return fn
}

// GetVJPKernelWithMetadata returns the registered VJP kernel function and its metadata.
func GetVJPKernelWithMetadata[T gotype.Supported](act compute.ActivationType) (VJPKernelFn[T], *KernelMetadata) {
	if act == compute.ActivationNone {
		return func(y, x, dOutput, dx []T) {
			copy(dx, dOutput)
		}, &DefaultKernelMetadata
	}
	dtype := dtypes.FromGenericsType[T]()
	key := registrationKey{act: act, dtype: dtype}

	registryMu.RLock()
	impl, exists := vjpRegistry[key]
	registryMu.RUnlock()

	if !exists || impl == nil {
		return nil, nil
	}
	return impl.kernel.(VJPKernelFn[T]), impl.meta
}

// GetSwiGLUVJP returns the registered SwiGLU VJP function for data type T.
func GetSwiGLUVJP[T gotype.Supported]() SwiGLUVJPFn[T] {
	fn, _ := GetSwiGLUVJPWithMetadata[T]()
	return fn
}

// GetSwiGLUVJPWithMetadata returns the registered SwiGLU VJP function and its metadata for data type T.
func GetSwiGLUVJPWithMetadata[T gotype.Supported]() (SwiGLUVJPFn[T], *KernelMetadata) {
	dtype := dtypes.FromGenericsType[T]()
	registryMu.RLock()
	impl, exists := swigluVJPRegistry[dtype]
	registryMu.RUnlock()
	if !exists || impl == nil {
		return nil, nil
	}
	return impl.kernel.(SwiGLUVJPFn[T]), impl.meta
}

// GetVJPKernelForConfig returns the VJP kernel and metadata for cfg, supporting parameterized
// activations such as ActivationSoftplus with custom Beta != 1.0.
func GetVJPKernelForConfig[T gotype.Supported](cfg compute.ActivationConfig) (VJPKernelFn[T], *KernelMetadata) {
	if cfg.Type == compute.ActivationSoftplus && cfg.EffectiveBeta() != 1.0 {
		beta := cfg.EffectiveBeta()
		switch dtypes.FromGenericsType[T]() {
		case dtypes.Float32:
			if simdFn := vjpSoftplusWithBetaFloat32SIMDFn; simdFn != nil {
				fn := VJPKernelFn[float32](func(y, x, dOutput, dx []float32) { simdFn(y, x, dOutput, dx, beta) })
				return any(fn).(VJPKernelFn[T]), &DefaultKernelMetadata
			}
			fn := VJPKernelFn[float32](func(y, x, dOutput, dx []float32) { vjpSoftplusWithBetaNoSIMD(y, x, dOutput, dx, beta) })
			return any(fn).(VJPKernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.Float64:
			if simdFn := vjpSoftplusWithBetaFloat64SIMDFn; simdFn != nil {
				fn := VJPKernelFn[float64](func(y, x, dOutput, dx []float64) { simdFn(y, x, dOutput, dx, beta) })
				return any(fn).(VJPKernelFn[T]), &DefaultKernelMetadata
			}
			fn := VJPKernelFn[float64](func(y, x, dOutput, dx []float64) { vjpSoftplusWithBetaNoSIMD(y, x, dOutput, dx, beta) })
			return any(fn).(VJPKernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.BFloat16:
			if simdFn := vjpSoftplusWithBetaBF16SIMDFn; simdFn != nil {
				fn := VJPKernelFn[bfloat16.BFloat16](func(y, x, dOutput, dx []bfloat16.BFloat16) { simdFn(y, x, dOutput, dx, beta) })
				return any(fn).(VJPKernelFn[T]), &DefaultKernelMetadata
			}
			f32Fn := VJPKernelFn[float32](func(y, x, dOutput, dx []float32) { vjpSoftplusWithBetaNoSIMD(y, x, dOutput, dx, beta) })
			return any(MakeBF16VJPKernelFromF32(f32Fn)).(VJPKernelFn[T]), &NoSIMDTranscendentalMetadata
		case dtypes.Float16:
			if simdFn := vjpSoftplusWithBetaF16SIMDFn; simdFn != nil {
				fn := VJPKernelFn[float16.Float16](func(y, x, dOutput, dx []float16.Float16) { simdFn(y, x, dOutput, dx, beta) })
				return any(fn).(VJPKernelFn[T]), &DefaultKernelMetadata
			}
			f32Fn := VJPKernelFn[float32](func(y, x, dOutput, dx []float32) { vjpSoftplusWithBetaNoSIMD(y, x, dOutput, dx, beta) })
			return any(MakeF16VJPKernelFromF32(f32Fn)).(VJPKernelFn[T]), &NoSIMDTranscendentalMetadata
		}
	}
	return GetVJPKernelWithMetadata[T](cfg.Type)
}

// ExecuteVJP applies the VJP of the given activation function:
//
//	dx = dOutput * f'(y or x)
//
// Note: For activations where act.VJPRequiresInput() == false (e.g. Relu, Sigmoid, HardSigmoid,
// LeakyRelu, Selu, Tanh, None), the parameter x is optional (can be nil or empty), and the calculation
// will use only y.
func ExecuteVJP[T gotype.Supported](backend *gobackend.Backend, act compute.ActivationType, y, x, dOutput, dx []T) {
	ExecuteConfigVJP[T](backend, compute.ActivationConfig{Type: act}, y, x, dOutput, dx)
}

// ExecuteConfigVJP applies the VJP of cfg: dx = dOutput * f'(y or x).
func ExecuteConfigVJP[T gotype.Supported](backend *gobackend.Backend, cfg compute.ActivationConfig, y, x, dOutput, dx []T) {
	if len(dOutput) == 0 {
		return
	}
	if cfg.Type == compute.ActivationNone {
		if len(dx) > 0 && len(dOutput) > 0 && &dOutput[0] != &dx[0] {
			copy(dx, dOutput)
		}
		return
	}
	fn, meta := GetVJPKernelForConfig[T](cfg)
	if fn == nil {
		klog.Warningf("No registered activation VJP implementation for act=%s dtype=%s",
			cfg.Type, dtypes.FromGenericsType[T]())
		return
	}

	n := len(dOutput)
	minChunk := meta.EffectiveMinParallelChunk()
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && n > minChunk {
		backend.Scheduler.ParallelizeChunks(n, minChunk, func(start, end int) {
			var yChunk, xChunk []T
			if len(y) > 0 {
				yChunk = y[start:end]
			}
			if len(x) > 0 {
				xChunk = x[start:end]
			}
			fn(yChunk, xChunk, dOutput[start:end], dx[start:end])
		})
	} else {
		fn(y, x, dOutput, dx)
	}
}

// ExecuteVJPFromOutput applies the VJP of an activation that only depends on the forward output y:
//
//	dz = dOutput * f'(y)
//
// It requires that act.VJPRequiresInput() == false.
// dz and dOutput can be the same slice (in-place).
func ExecuteVJPFromOutput[T gotype.Supported](backend *gobackend.Backend, act compute.ActivationType, y, dOutput, dz []T) error {
	if act.VJPRequiresInput() {
		return errors.Errorf("ExecuteVJPFromOutput: activation %s requires input x (VJPRequiresInput() == true)", act)
	}
	if len(dOutput) == 0 {
		return nil
	}
	if act == compute.ActivationNone {
		if len(dz) > 0 && len(dOutput) > 0 && &dOutput[0] != &dz[0] {
			copy(dz, dOutput)
		}
		return nil
	}
	ExecuteVJP[T](backend, act, y, nil, dOutput, dz)
	return nil
}

// ExecuteSwiGLUVJP applies SwiGLU VJP across numRows rows.
func ExecuteSwiGLUVJP[T gotype.Supported](backend *gobackend.Backend, x, dOutput, dx []T, numRows, hiddenDim int) {
	fn, meta := GetSwiGLUVJPWithMetadata[T]()
	if fn == nil {
		klog.Warningf("No registered SwiGLU VJP implementation for dtype=%s", dtypes.FromGenericsType[T]())
		return
	}

	totalWork := numRows * hiddenDim
	minChunk := meta.EffectiveMinParallelChunk()
	if backend != nil && backend.Scheduler != nil && backend.Scheduler.IsEnabled() && totalWork > minChunk && numRows > 1 {
		minRows := max(minChunk/hiddenDim, 1)
		backend.Scheduler.ParallelizeChunks(numRows, minRows, func(rStart, rEnd int) {
			chunkRows := rEnd - rStart
			xOffset := rStart * 2 * hiddenDim
			dOutOffset := rStart * hiddenDim
			xChunk := x[xOffset : xOffset+chunkRows*2*hiddenDim]
			dOutChunk := dOutput[dOutOffset : dOutOffset+chunkRows*hiddenDim]
			dxChunk := dx[xOffset : xOffset+chunkRows*2*hiddenDim]
			fn(xChunk, dOutChunk, dxChunk, chunkRows, hiddenDim)
		})
	} else {
		fn(x, dOutput, dx, numRows, hiddenDim)
	}
}

// MakeBF16VJPKernelFromF32 wraps a float32 VJP kernel into a BFloat16 VJP kernel using chunked conversion.
func MakeBF16VJPKernelFromF32(f32Kernel VJPKernelFn[float32]) VJPKernelFn[bfloat16.BFloat16] {
	return func(y, x, dOutput, dx []bfloat16.BFloat16) {
		const halfChunk = 512
		var bufY, bufX, bufDOut, bufDx [halfChunk]float32
		n := len(dOutput)
		for i := 0; i < n; i += halfChunk {
			end := min(i+halfChunk, n)
			chunkLen := end - i
			var slY, slX []float32
			if len(y) > 0 {
				yChunk := y[i:end]
				for j, v := range yChunk {
					bufY[j] = v.Float32()
				}
				slY = bufY[:chunkLen]
			}
			if len(x) > 0 {
				xChunk := x[i:end]
				for j, v := range xChunk {
					bufX[j] = v.Float32()
				}
				slX = bufX[:chunkLen]
			}
			dOutChunk := dOutput[i:end]
			for j, v := range dOutChunk {
				bufDOut[j] = v.Float32()
			}
			slDOut := bufDOut[:chunkLen]
			slDx := bufDx[:chunkLen]
			f32Kernel(slY, slX, slDOut, slDx)
			dxChunk := dx[i:end]
			for j := range dxChunk {
				dxChunk[j] = bfloat16.FromFloat32(slDx[j])
			}
		}
	}
}

// MakeF16VJPKernelFromF32 wraps a float32 VJP kernel into a Float16 VJP kernel using chunked conversion.
func MakeF16VJPKernelFromF32(f32Kernel VJPKernelFn[float32]) VJPKernelFn[float16.Float16] {
	return func(y, x, dOutput, dx []float16.Float16) {
		const halfChunk = 512
		var bufY, bufX, bufDOut, bufDx [halfChunk]float32
		n := len(dOutput)
		for i := 0; i < n; i += halfChunk {
			end := min(i+halfChunk, n)
			chunkLen := end - i
			var slY, slX []float32
			if len(y) > 0 {
				yChunk := y[i:end]
				for j, v := range yChunk {
					bufY[j] = v.Float32()
				}
				slY = bufY[:chunkLen]
			}
			if len(x) > 0 {
				xChunk := x[i:end]
				for j, v := range xChunk {
					bufX[j] = v.Float32()
				}
				slX = bufX[:chunkLen]
			}
			dOutChunk := dOutput[i:end]
			for j, v := range dOutChunk {
				bufDOut[j] = v.Float32()
			}
			slDOut := bufDOut[:chunkLen]
			slDx := bufDx[:chunkLen]
			f32Kernel(slY, slX, slDOut, slDx)
			dxChunk := dx[i:end]
			for j := range dxChunk {
				dxChunk[j] = float16.FromFloat32(slDx[j])
			}
		}
	}
}

// MakeBF16SwiGLUVJPFromF32 wraps a float32 SwiGLU VJP kernel for BFloat16.
func MakeBF16SwiGLUVJPFromF32(f32SwiGLUVJP SwiGLUVJPFn[float32]) SwiGLUVJPFn[bfloat16.BFloat16] {
	return func(x, dOutput, dx []bfloat16.BFloat16, numRows, hiddenDim int) {
		xBuf := make([]float32, len(x))
		for i, v := range x {
			xBuf[i] = v.Float32()
		}
		dOutBuf := make([]float32, len(dOutput))
		for i, v := range dOutput {
			dOutBuf[i] = v.Float32()
		}
		dxBuf := make([]float32, len(dx))
		f32SwiGLUVJP(xBuf, dOutBuf, dxBuf, numRows, hiddenDim)
		for i := range dx {
			dx[i] = bfloat16.FromFloat32(dxBuf[i])
		}
	}
}

// MakeF16SwiGLUVJPFromF32 wraps a float32 SwiGLU VJP kernel for Float16.
func MakeF16SwiGLUVJPFromF32(f32SwiGLUVJP SwiGLUVJPFn[float32]) SwiGLUVJPFn[float16.Float16] {
	return func(x, dOutput, dx []float16.Float16, numRows, hiddenDim int) {
		xBuf := make([]float32, len(x))
		for i, v := range x {
			xBuf[i] = v.Float32()
		}
		dOutBuf := make([]float32, len(dOutput))
		for i, v := range dOutput {
			dOutBuf[i] = v.Float32()
		}
		dxBuf := make([]float32, len(dx))
		f32SwiGLUVJP(xBuf, dOutBuf, dxBuf, numRows, hiddenDim)
		for i := range dx {
			dx[i] = float16.FromFloat32(dxBuf[i])
		}
	}
}

// Ensure standard dtypes are referenced to satisfy compiler.
var (
	_ = float16.FromFloat32
	_ = bfloat16.FromFloat32
)
