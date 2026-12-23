// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/exceptions"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/humanize"
)

// makeBenchGGMLWeights generates a flat [N, bytesPerRow] byte slice of valid
// GGML quantized blocks by tiling a deterministic set of 8 distinct valid blocks.
// This keeps setup fast (< 1 ms) even for 50+ MiB matrices while preserving
// realistic block headers (finite FP16 scales/mins and varied nibble patterns).
func makeBenchGGMLWeights(wType compute.GGMLQuantType, N, K int) []uint8 {
	vpb := wType.ValuesPerBlock()
	bpb := wType.BytesPerBlock()
	blocksPerRow := K / vpb
	bytesPerRow := blocksPerRow * bpb
	totalBytes := N * bytesPerRow

	const numTemplates = 8
	templates := make([][]uint8, numTemplates)
	for i := range numTemplates {
		templates[i], _ = makeTestGGMLWeightRow(wType, 1, i+1)
	}

	out := make([]uint8, totalBytes)
	for row := range N {
		rowOff := row * bytesPerRow
		for blk := range blocksPerRow {
			tpl := templates[(row+blk)%numTemplates]
			copy(out[rowOff+blk*bpb:rowOff+(blk+1)*bpb], tpl)
		}
	}
	return out
}

// benchGGMLConst creates a graph constant for GGML weight bytes, preferring
// zero-copy donated ConstantFromBuffer when supported by the backend (which
// allows backends like cuda and go to pre-pack/repack weights once at compile
// time, matching real LLM inference).
func benchGGMLConst(backend compute.Backend, fn compute.Function, data []uint8, shape shapes.Shape) (compute.Value, error) {
	buf, err := backend.BufferFromFlatData(0, data, shape)
	if err == nil {
		val, cErr := fn.ConstantFromBuffer(buf, true)
		if cErr == nil {
			_ = buf.Finalize()
			return val, nil
		}
		_ = buf.Finalize()
		if !compute.IsNotImplemented(cErr) {
			return nil, cErr
		}
	}
	return fn.Constant(data, shape.Dimensions...)
}

func randomActivationSlice(dt dtypes.DType, n int) any {
	switch dt {
	case dtypes.Float32:
		return randomFloat32(n)
	case dtypes.Float16:
		return randomFloat16(n)
	case dtypes.BFloat16:
		return randomBFloat16(n)
	default:
		panic(fmt.Sprintf("unsupported activation dtype %s", dt))
	}
}

// runGGMLBench compiles a single-input graph with constant GGML weights, runs
// warmup + b.Loop(), reports duration/op and effective weight bandwidth (GB/s),
// and finalizes all backend resources via b.Cleanup.
func runGGMLBench(
	b *testing.B,
	backend compute.Backend,
	xShape shapes.Shape,
	weightBytes int,
	buildFn func(f compute.Function, x compute.Value) ([]compute.Value, error),
) {
	b.Helper()

	var (
		exec     compute.Executable
		buildErr error
	)
	panicErr := exceptions.TryCatch[error](func() {
		builder := backend.Builder("bench_ggml")
		fn := builder.Main()
		x, err := fn.Parameter("x", xShape, nil)
		if err != nil {
			buildErr = err
			return
		}
		outs, err := buildFn(fn, x)
		if err != nil {
			buildErr = err
			return
		}
		if err := fn.Return(outs, nil); err != nil {
			buildErr = err
			return
		}
		exec, buildErr = builder.Compile()
	})
	if panicErr != nil {
		if errors.Is(panicErr, compute.ErrNotImplemented) {
			b.Skipf("not implemented: %v", panicErr)
		}
		b.Fatalf("build panicked: %+v", panicErr)
	}
	if buildErr != nil {
		if errors.Is(buildErr, compute.ErrNotImplemented) {
			b.Skipf("not implemented: %v", buildErr)
		}
		b.Fatalf("compile failed: %+v", buildErr)
	}
	b.Cleanup(func() { exec.Finalize() })

	xBuf, err := backend.BufferFromFlatData(0, randomActivationSlice(xShape.DType, xShape.Size()), xShape)
	if err != nil {
		b.Fatalf("BufferFromFlatData(x) failed: %+v", err)
	}
	b.Cleanup(func() { _ = xBuf.Finalize() })

	inputs := []compute.Buffer{xBuf}
	for range 3 {
		outs, err := exec.Execute(inputs, nil, 0)
		if err != nil {
			if errors.Is(err, compute.ErrNotImplemented) {
				b.Skipf("Execute not implemented: %v", err)
			}
			b.Fatalf("warmup Execute failed: %+v", err)
		}
		for _, o := range outs {
			if err := o.Finalize(); err != nil {
				b.Fatalf("warmup Finalize failed: %+v", err)
			}
		}
	}

	for b.Loop() {
		outs, err := exec.Execute(inputs, nil, 0)
		if err != nil {
			if errors.Is(err, compute.ErrNotImplemented) {
				b.Skipf("Execute not implemented: %v", err)
			}
			b.Fatalf("Execute failed: %+v", err)
		}
		for _, o := range outs {
			if err := o.Finalize(); err != nil {
				b.Fatalf("Finalize failed: %+v", err)
			}
		}
	}

	elapsed := b.Elapsed()
	b.ReportMetric(humanize.DurationPerOp(elapsed, b.N))
	if weightBytes > 0 && elapsed > 0 && b.N > 0 {
		gbps := (float64(weightBytes) * float64(b.N)) / (elapsed.Seconds() * 1e9)
		b.ReportMetric(gbps, "GB/s")
	}
}

// BenchmarkQuantizedDenseGGML benchmarks GGML quantized matrix multiplications
// across single-token decode (M=1), small-batch / speculative verification
// (M=2, 4, 5, 8), and short prefill (M=16), covering standalone projections,
// SwiGLU gated MLPs, multi-output QKV projections, and Float32/Float16/BFloat16
// activations.
//
// Weights are supplied as donated constants (when supported by the backend) to
// reflect real LLM inference and allow compile-time weight repacking and sibling
// projection fusion. Each sub-benchmark reports duration/op and effective weight
// memory bandwidth (GB/s).
func BenchmarkQuantizedDenseGGML(b *testing.B, backend compute.Backend) {
	if !backend.Capabilities().Operations[compute.OpTypeFusedQuantizedDense] {
		b.Skipf("backend %q does not support FusedQuantizedDense", backend.Name())
	}

	// 1. Standalone projection: M sweep across key GGML formats at 4096x4096 (Float32).
	for _, wType := range []compute.GGMLQuantType{
		compute.GGMLQ4_K,
		compute.GGMLQ5_K,
		compute.GGMLQ8_0,
		compute.GGMLQ4_0,
	} {
		const K, N = 4096, 4096
		bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
		wShape := shapes.Make(dtypes.Uint8, N, bpr)
		wData := makeBenchGGMLWeights(wType, N, K)

		for _, M := range []int{1, 2, 4, 5, 8, 16} {
			name := fmt.Sprintf("Standalone/%s/F32/M%d_K%d_N%d", wType, M, K, N)
			b.Run(name, func(b *testing.B) {
				xShape := shapes.Make(dtypes.Float32, M, K)
				runGGMLBench(b, backend, xShape, len(wData), func(f compute.Function, x compute.Value) ([]compute.Value, error) {
					w, err := benchGGMLConst(backend, f, wData, wShape)
					if err != nil {
						return nil, err
					}
					y, err := f.FusedQuantizedDense(x, w, nil, compute.FusedQuantizedDenseConfig{
						WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
						QuantizedMatmul:    true,
						WeightLayout:       compute.DenseLayoutOutputsInput,
					})
					if err != nil {
						return nil, err
					}
					return []compute.Value{y}, nil
				})
			})
		}
	}

	// 2. Half-precision (Float16 / BFloat16) activations on Q4_K 4096x4096.
	{
		const K, N = 4096, 4096
		wType := compute.GGMLQ4_K
		bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
		wShape := shapes.Make(dtypes.Uint8, N, bpr)
		wData := makeBenchGGMLWeights(wType, N, K)

		for _, dt := range []dtypes.DType{dtypes.Float16, dtypes.BFloat16} {
			if !backend.Capabilities().DTypes[dt] {
				continue
			}
			for _, M := range []int{1, 5, 8} {
				name := fmt.Sprintf("Standalone/%s/%s/M%d_K%d_N%d", wType, dt, M, K, N)
				b.Run(name, func(b *testing.B) {
					xShape := shapes.Make(dt, M, K)
					runGGMLBench(b, backend, xShape, len(wData), func(f compute.Function, x compute.Value) ([]compute.Value, error) {
						w, err := benchGGMLConst(backend, f, wData, wShape)
						if err != nil {
							return nil, err
						}
						y, err := f.FusedQuantizedDense(x, w, nil, compute.FusedQuantizedDenseConfig{
							WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
							QuantizedMatmul:    true,
							WeightLayout:       compute.DenseLayoutOutputsInput,
						})
						if err != nil {
							return nil, err
						}
						return []compute.Value{y}, nil
					})
				})
			}
		}
	}

	// 3. SwiGLU Gated MLP (SiLU(gate(x)) * up(x)) in Q4_K: K=4096, N=11008 (~50.7 MiB weights).
	// Exercises sibling gated-MLP fusion and multi-row quantized matmul.
	{
		const K, N = 4096, 11008
		wType := compute.GGMLQ4_K
		bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
		wShape := shapes.Make(dtypes.Uint8, N, bpr)
		wGateData := makeBenchGGMLWeights(wType, N, K)
		wUpData := makeBenchGGMLWeights(wType, N, K)

		for _, M := range []int{1, 5, 8, 16} {
			name := fmt.Sprintf("GatedMLP/%s/F32/M%d_K%d_N%d", wType, M, K, N)
			b.Run(name, func(b *testing.B) {
				xShape := shapes.Make(dtypes.Float32, M, K)
				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
					QuantizedMatmul:    true,
					WeightLayout:       compute.DenseLayoutOutputsInput,
				}
				runGGMLBench(b, backend, xShape, len(wGateData)+len(wUpData), func(f compute.Function, x compute.Value) ([]compute.Value, error) {
					wGate, err := benchGGMLConst(backend, f, wGateData, wShape)
					if err != nil {
						return nil, err
					}
					wUp, err := benchGGMLConst(backend, f, wUpData, wShape)
					if err != nil {
						return nil, err
					}
					gate, err := f.FusedQuantizedDense(x, wGate, nil, cfg)
					if err != nil {
						return nil, err
					}
					up, err := f.FusedQuantizedDense(x, wUp, nil, cfg)
					if err != nil {
						return nil, err
					}
					actGate, err := f.FusedActivation(gate, compute.ActivationConfig{Type: compute.ActivationSilu})
					if err != nil {
						return nil, err
					}
					y, err := f.Mul(actGate, up)
					if err != nil {
						return nil, err
					}
					return []compute.Value{y}, nil
				})
			})
		}
	}

	// 4. Multi-Output QKV projection (sharing x) in Q4_K: K=4096 -> Nq=4096, Nk=1024, Nv=1024.
	// Exercises sibling multi-output QKV fusion.
	{
		const K, Nq, Nk, Nv = 4096, 4096, 1024, 1024
		wType := compute.GGMLQ4_K
		bpr := (K / wType.ValuesPerBlock()) * wType.BytesPerBlock()
		wqShape := shapes.Make(dtypes.Uint8, Nq, bpr)
		wkShape := shapes.Make(dtypes.Uint8, Nk, bpr)
		wvShape := shapes.Make(dtypes.Uint8, Nv, bpr)
		wqData := makeBenchGGMLWeights(wType, Nq, K)
		wkData := makeBenchGGMLWeights(wType, Nk, K)
		wvData := makeBenchGGMLWeights(wType, Nv, K)

		for _, M := range []int{1, 5, 8, 16} {
			name := fmt.Sprintf("QKV/%s/F32/M%d_K%d_N%d_%d_%d", wType, M, K, Nq, Nk, Nv)
			b.Run(name, func(b *testing.B) {
				xShape := shapes.Make(dtypes.Float32, M, K)
				cfg := compute.FusedQuantizedDenseConfig{
					WeightQuantization: &compute.Quantization{Scheme: compute.QuantGGML, GGMLType: wType},
					QuantizedMatmul:    true,
					WeightLayout:       compute.DenseLayoutOutputsInput,
				}
				totalBytes := len(wqData) + len(wkData) + len(wvData)
				runGGMLBench(b, backend, xShape, totalBytes, func(f compute.Function, x compute.Value) ([]compute.Value, error) {
					wq, err := benchGGMLConst(backend, f, wqData, wqShape)
					if err != nil {
						return nil, err
					}
					wk, err := benchGGMLConst(backend, f, wkData, wkShape)
					if err != nil {
						return nil, err
					}
					wv, err := benchGGMLConst(backend, f, wvData, wvShape)
					if err != nil {
						return nil, err
					}
					q, err := f.FusedQuantizedDense(x, wq, nil, cfg)
					if err != nil {
						return nil, err
					}
					k, err := f.FusedQuantizedDense(x, wk, nil, cfg)
					if err != nil {
						return nil, err
					}
					v, err := f.FusedQuantizedDense(x, wv, nil, cfg)
					if err != nil {
						return nil, err
					}
					return []compute.Value{q, k, v}, nil
				})
			})
		}
	}
}
