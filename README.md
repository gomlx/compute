[![Documentation](https://img.shields.io/badge/docs-gomlx.github.io-blue.svg)](https://gomlx.github.io/)
[![Sponsor GoMLX](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=github)](https://github.com/sponsors/gomlx)
<br/>
[![Linux/amd64 Tests](https://github.com/gomlx/compute/actions/workflows/linux_amd64_tests.yaml/badge.svg)](https://github.com/gomlx/compute/actions/workflows/linux_amd64_tests.yaml)
[![Linux/arm64 Tests](https://github.com/gomlx/compute/actions/workflows/linux_arm64_tests.yaml/badge.svg)](https://github.com/gomlx/compute/actions/workflows/linux_arm64_tests.yaml)
[![Darwin/arm64 Tests](https://github.com/gomlx/compute/actions/workflows/darwin_tests.yaml/badge.svg)](https://github.com/gomlx/compute/actions/workflows/darwin_tests.yaml)
[![Windows/amd64 Tests](https://github.com/gomlx/compute/actions/workflows/windows_amd64_tests.yaml/badge.svg)](https://github.com/gomlx/compute/actions/workflows/windows_amd64_tests.yaml)


# Compute Backend APIs

Package `compute` provides a modular API for defining and executing multidimensional computation graphs with pluggable backends.

It defines `shapes` (tensor shapes) and `dtypes` (data types) and the top-level `compute` package defines a `Backend` API (a series of interfaces), that
can be used to define a computation graph, JIT-compile it, transfer buffers (raw values) to/from the backend, and execute compiled computations.

It powers [GoMLX](https://github.com/gomlx/gomlx), the machine learning framework for Go, but can be used directly also. With the caveat that `compute.Backend` doesn't aim to be ergonomic, but instead "correct" and "minimal" (including minimal dependencies). 
For a more convenient API for complex computation and auto-differentiation, use GoMLX instead.

The default `compute.New()` function creates a backend object using any registered implementation, or inspects the `GOMLX_BACKEND` environment variable to select a specific backend and optional configuration. For example, to use the Go backend, set `GOMLX_BACKEND=go` (or `GOMLX_BACKEND="go:parallelism=4"` to configure it). If `GOMLX_BACKEND` is not set, `compute.New()` falls back to `compute.DefaultConfig` or the first registered backend.

## 🚀 New

- **Convolutions & Diffusion / U-Net Training Optimizations (`AVX2` / `AVX-512` & `NEON` / `SME`)**:
  - Added direct zero-`im2col` 2D forward/VJP-input convolution assembly microkernels and cache-sliced `(BatchSize, OutH)` outer-product kernel-gradient (`VJPKernel`) execution across AMD64 (`AVX2`, `AVX-512`) and ARM64 (`NEON`, `SME`), alongside parallel cache-tiled `FusedDenseVJP`, middle-axis `FusedLayerNorm` & `ReduceMiddle` SIMD, and 3-segment binary broadcast fast paths ([`docs/DiffusionOptimization.md`](docs/DiffusionOptimization.md)).
  - Accelerates `FlowMatching` U-Net diffusion training by **1.64× on AMD64 (`AVX-512`)** (`925.8 ms` $\to$ `563.0 ms`/step, outperforming `xla:cpu`) and **1.49×–1.50× on Apple M6** (`596.6 ms` $\to$ `400.3 ms`/step with `NEON+SME`, and `850.2 ms` $\to$ `565.2 ms`/step with `NEON-only`), while cutting heap allocations per step in half.
- **ARM64 NEON & Apple SME SIMD Acceleration (`darwin/arm64` and `linux/arm64`)**:
  - Added handwritten ARM64 NEON and Scalable Matrix Extension (`FEAT_SME`) SIMD kernels across `DotGeneral` / `FusedDense` (`Float32`, `Float16`, `BFloat16`, `Float64`), `FusedScaledDotProductAttention` (`SDPA`), reductions (`ReduceSum`, `ReduceMax`, `ReduceMin`, `ReduceProduct`), trailing-axis binary broadcasts, `Where`, and hardware half-precision conversions (`Float16` and `BFloat16`).
  - Asymmetric CPU cluster probing (`CNTVCT_EL0`) and hybrid SME + NEON co-execution dynamically balance work across Super, Performance, and Efficiency cores without tail stragglers:
    - Reaches up to **2.51 TFlops/s** on Apple M6 (**20×–25× faster** than `nosimd`).
    - Reduces `FusedScaledDotProductAttention` CPU time on `all-MiniLM-L6-v2` by **16.8×**, reaching **63.1K tokens/s** on MS-MARCO (**1.38× faster than `xla:cpu`** on Apple Silicon).
- **Hierarchical 3-Level Parallel Scheduler for the Go Backend**:
  - Replaced `workerspool` with a persistent, deadlock-free 3-level parallel scheduler ([`docs/GoBackendScheduler.md`](docs/GoBackendScheduler.md)) prioritizing `Inter-Call` > `Intra-Op` > `Inter-Op` parallelism with dynamic graph execution (`OpsExecutionDynamic`), Guided Self-Scheduling (GSS), and $2 \times W$ proportional chunking.
  - Broadened multi-core intra-op parallelization across `DotGeneral` (2D split & LHS panel caching), `FusedScaledDotProductAttention` (2D partitioning), unary/binary ops, activations, reductions, convolutions, and tensor manipulation ops.
- **Go Backend Memory Optimizations & Constant Weight Caching**:
  - Added `SharedConstants` capability, exact-sized non-pooled constant buffers (avoiding ~36% internal fragmentation), and one-time GEMM weight panel pre-packing with automatic raw buffer eviction—eliminating 2× weight duplication after warm-up ([`docs/GoBackendMemoryUsage.md`](docs/GoBackendMemoryUsage.md)).
- **New `CumMax` Standard Operator**:
  - Added `CumMax` (supporting `Exclusive` and `Reverse` options) to `compute.StandardOps`, `shapeinference`, `gobackend`, and `support/backendtest`.

## Available Backend Implementations

### The Native **"go"** Backend

This repository includes the package `gobackend` that implements the `compute.Backend` API using pure Go. 
It is very portable and has been heavily optimized for CPU execution, though generally slower than full compiler backends like XLA or GPU-accelerated ONNX Runtime for large models.

When built with `GOEXPERIMENT=simd` (Go 1.27+), it includes portable SIMD acceleration as well as architecture-specific handwritten assembly microkernels for **AMD64** (`AVX2` and `AVX-512`) and **ARM64** (`NEON` and `SME` on Apple Silicon / Linux ARM64). There are still plenty of opportunities to improve performance for anyone interested in contributing.

#### Backend Configuration Options (`GOMLX_BACKEND=go:...`)

When instantiating the Go backend (via `compute.New()` or `GOMLX_BACKEND`), options can be provided as a comma-separated list of `<option>` or `<option>=<value>`:

- `parallelism=<N>`: sets the maximum worker pool concurrency (number of worker goroutines and concurrent `Execute()` calls). Defaults to physical CPU cores when AVX-512 is active, or `GOMAXPROCS` otherwise.
- `intra_call_parallelism=<N>`: optional cap on workers used inside a single `Execute()` call (intra-op + inter-op) without limiting inter-call concurrency (default: `0`, same as `parallelism`). Useful on high-core-count servers so concurrent requests utilize all cores while each single call avoids cross-CCD/NUMA overhead.
- `num_executors=<N>`: maximum concurrent node executors in parallel mode (default: `8`).
- `ops_sequential`: forces graph operations to be executed sequentially.
- `ops_parallel`: forces independent graph operations to be executed in parallel where possible. (By default, ops execute in parallel when only one computation is running, and sequentially otherwise.)
- `dependency_order`: schedules graph nodes based on dependency order (default).
- `creation_order`: schedules graph nodes based on creation order.
- `quantized_cache=<always|balanced|never>`: constant weight/scale/zero-point/bias caching policy for `FusedQuantizedDense` (default: `balanced`; aliases: `true`/`1` or bare `quantized_cache` for `always`; `false`/`none`/`0` for `never`). See [`docs/GoBackendMemoryUsage.md`](docs/GoBackendMemoryUsage.md) for details.
- `constant_arena[=<true|false>]`: allocate cached/pre-packed constant buffers in 2 MiB-aligned off-heap `mmap` chunks advised with `MADV_HUGEPAGE` on Linux, reference-counted and unmapped when referencing executables are finalized (default: `true`; also configurable via `GOMLX_GO_CONSTANT_ARENA`).
- `activation_arena[=<true|false>]`: allocate transient execution activation and op scratch buffers (`>= 64 KiB`) from a dynamic coalescing 2 MiB-aligned off-heap `mmap` + `MADV_HUGEPAGE` arena instead of per-size-bucket Go-heap buffer pools, improving L3 locality, dTLB efficiency, and GC pause behavior without restricting execution order or parallelism (default: `true`; also configurable via `GOMLX_GO_ACTIVATION_ARENA`).
- `no_probe[=<true|false>]`: disable the one-time cached DRAM bandwidth saturation probe used to choose an optimal worker count for strictly memory-bandwidth-bound streaming ops such as `M == 1` LLM decode (default: `false`; also configurable via `GOMLX_GO_NO_PROBE`). Useful for small or memory-constrained processes that must avoid the temporary 256–512 MiB probe buffer RSS spike on cold start. Probe results are cached in `os.UserCacheDir()/gomlx/compute/hw_probe_v1.json`.
- `dram_workers=<N>`: explicitly set the worker cap used for memory-bandwidth-bound streaming ops without running the DRAM probe (default: `0` = auto-detect via cached probe; also configurable via `GOMLX_GO_DRAM_WORKERS`).
- `no_ops`: skip kernel math for scheduling/framework overhead benchmarking.

Passing an unknown option such as `GOMLX_BACKEND="go:help"` returns an error listing all valid options.

Example:
```bash
export GOMLX_BACKEND="go:parallelism=8,ops_parallel"
```

See the [Environment Variables](#environment-variables) section below for fine-grained control over SIMD features and optimizations.

### Other Backends

The `compute.Backend` API is currently implemented by:

- Package [`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda): a **Pure-Go (`CGO_ENABLED=0`) direct CUDA backend** (`"cuda"`) for NVIDIA GPUs (Turing `sm_75` through Blackwell `sm_120`). Dynamically loads NVIDIA's Driver API and cuBLAS at runtime with zero CGo or build-time CUDA Toolkit, executing embedded PTX kernels with native dynamic shapes, CUDA Graph capture/replay, and full `FusedOps` / GGML quantized kernels.
- Package
  [`github.com/gomlx/go-xla/compute/xla`](https://github.com/gomlx/go-xla/tree/main/compute/xla): an
  [XLA (PJRT)](https://openxla.org/) based implementation, the same engine used by JAX
  and TensorFlow. It uses CGO (it's a C++ library), but it supports GPUs and
  TPUs, as well as a fast CPU, proper JIT compilation. Limited to static shapes
  though. It includes an optional auto-installer.
- Package [`github.com/gomlx/compute-onnx`](https://github.com/gomlx/compute-onnx): an
  ONNX Runtime (ORT) based implementation. It converts a `compute.Backend` computation graph into an ONNX proto and executes it
  using ORT. It includes an optional auto-installer. Offers broader support for hardware, dynamic shape support on
  some platforms, and accelerated WebAssembly (using `"onnx:webgpu"`) with some caveats.
- The project [go-darwinml](https://github.com/gomlx/go-darwinml/):
  currently supports Apple's MPSGraph (`"mps"` backend) and MLX (`"mlx"` backend), with acceleration for GPU (Metal)
  and CPU (arm64).

## Using the `compute.Backend` interface

To use a backend, import the desired backend package (which registers itself) and call `compute.New()`:

```go
package main

import (
	"log"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend" // Registers the "go" backend
)

func main() {
	// Creates backend: uses $GOMLX_BACKEND if set, or the default registered backend.
	backend, err := compute.New()
	if err != nil {
		log.Fatalf("Failed to initialize backend: %+v", err)
	}
	defer backend.Finalize()

	// Use backend to build and execute computation graphs...
	_ = backend
}
```

## Roadmap

**Short term:**

- [x] Add basic dynamic shapes support, including data-dependent `NonZero` (experimental, see `./docs/DynamicShapes.md`).
- [x] Add initial SIMD implementation for the Go backend (AVX512 and AVX2, using plain `simd/archsimd`).
- [x] Add ARM64 NEON and Apple SME SIMD acceleration and hierarchical parallel scheduler for the Go backend.

**Future:**

We are exploring support (Backend implementations) for:

* [Apple MLX](https://github.com/ml-explore/mlx) based backend.
* [LiteRT](https://github.com/google-ai-edge/litert): Add LiteRT-based Backend implementation. Broad support for
  edge hardware (as well as WebAssembly), and supposedly very efficient.
* [llama.cpp](https://github.com/ggml-org/llama.cpp): using [github.com/hybridgroup/yzma](https://github.com/hybridgroup/yzma), a "pure-go" binding.

## Implementing your own backend

It's conceptually simple:

- Inherit from `notimplemented`, and return empty capabilities.
- Implement the transferring of buffers to/from your backend.
- Implement the operations that you need.
- Make sure you pass the "compliance" tests in `support/backendtest`, by calling
  the function `backendtest.RunAll(t *testing.T, b compute.Backend)`, or running
  the individual tests. Example:

```go
func TestCompliance(t *testing.T) {
	backendtest.RunAll(t, myBackend)
}
```

- In addition to tests, `support/backendtest` also provides standard compliance benchmarks (by calling `backendtest.RunAllBenchmarks(b *testing.B, backend compute.Backend)`). This includes benchmarks across various sizes and configurations of `DotGeneral` (matrix multiplication), as well as standard neural network operations (`Dense`, `QuantizedDense`, `Softmax`, `LayerNorm`, `Gelu`). Example:

```go
func BenchmarkCompliance(b *testing.B) {
	backendtest.RunAllBenchmarks(b, myBackend)
}
```

Consider using GoMLX tests against your Backend to test that they are working --
just set the environment variable `GOMLX_BACKEND` to your new backend, and you
can run arbitrary tests. Also, once you have enough ops implemented, you can use
some of the example models to benchmark your backend against some of the others.

## Environment Variables

- `GOMLX_BACKEND`: defines the backend engine to use (if using `compute.New()`). The value is formatted as "<backend_name>[:<backend_config>]",
  with the config part being optional. Examples:
  - `GOMLX_BACKEND=go`: Use the "Go backend", the pure Go implementation that is very portable.
  - `GOMLX_BACKEND="go:parallelism=4"`: Use the Go backend configured with at most 4 worker goroutines.
  - `GOMLX_BACKEND="go:no_probe"`: Use the Go backend without running the one-time DRAM bandwidth probe.
  - `GOMLX_BACKEND=cuda`: Use the Pure-Go direct CUDA backend (`github.com/gomlx/compute-cuda`) on NVIDIA GPUs.
  - `GOMLX_BACKEND="xla:cpu"`: Use XLA (only runs on Linux now) for CPU.
  - `GOMLX_BACKEND="xla:cuda"`: Use XLA for Nvidia CUDA.
  - `GOMLX_BACKEND="xla:/path/to/my/pjrt_plugin.so"`: Use XLA with an arbitrary PJRT. PJRT is a plugin system for XLA to support different hardware.
    One can install PJRTs built for NVIDIA GPUs (there is an installation script for that), there is also one for ROCm (not tested by the author),
    for TPU (Google Cloud) and reports of PJRTs being built for even newer accelerators (e.g.: [TensTorrent XLA](https://github.com/tenstorrent/tt-xla)).
- For the native Go backend:
  - `GOMLX_GO_NO_PROBE`: set to `1`/`true` to disable the one-time cached DRAM bandwidth saturation probe (`os.UserCacheDir()/gomlx/compute/hw_probe_v1.json`) for memory-bound ops (equivalent to `go:no_probe`). Default is `false`.
  - `GOMLX_GO_DRAM_WORKERS`: set to a positive integer `<N>` to override the worker cap for memory-bandwidth-bound streaming ops such as `M == 1` LLM decode without running the DRAM probe (equivalent to `go:dram_workers=<N>`). Default is `0` (auto-detect via cached probe).
  - `GOMLX_GO_CONSTANT_ARENA`: set to `0`/`false` to disable 2 MiB-aligned off-heap `mmap` (`MADV_HUGEPAGE`) arenas for cached constant buffers (equivalent to `go:constant_arena=false`). Default is `true`.
  - `GOMLX_GO_ACTIVATION_ARENA`: set to `0`/`false` to disable the dynamic coalescing 2 MiB-aligned off-heap `mmap` (`MADV_HUGEPAGE`) arena for transient execution activations and op scratch buffers `>= 64 KiB` (equivalent to `go:activation_arena=false`). Default is `true`.
  - `GOMLX_GO_SIMD_AVX512`: set to `0` or `false` to disable AVX512-specific SIMD implementations in the native Go backend (e.g. optimized matmul and activation kernels). Note: this only controls AVX512-specific code; generic portable SIMD operations will still use hardware vector features if available. The default is enabled if AVX512 is present.
  - `GOMLX_GO_SIMD_AVX512_BF16`: set to `0` or `false` to disable `AVX512_BF16` (`VDPBF16PS`) kernels. The default is enabled if `AVX512_BF16` is present.
  - `GOMLX_GO_SIMD_AVX2`: set to `0` or `false` to disable AVX2-specific SIMD implementations in the native Go backend (e.g. optimized matmul and activation kernels). Note: this only controls AVX2-specific code; generic portable SIMD operations will still use hardware vector features if available. The default is enabled if AVX2 is present.
  - `GOMLX_GO_SIMD_NEON`: set to `0` or `false` to disable ARM64 NEON SIMD implementations in the native Go backend. The default is enabled if NEON (`FEAT_ASIMD`) is present.
  - `GOMLX_GO_SIMD_SVE`: set to `0` or `false` to disable ARM64 SVE SIMD implementations in the native Go backend. The default is enabled if SVE is present.
  - `GOMLX_GO_SIMD_SME`: set to `0` or `false` to disable ARM64 Scalable Matrix Extension (`FEAT_SME`) implementations in the native Go backend. The default is enabled if SME is present.
  - `GOMLX_GO_AVX512_ASM`, `GOMLX_GO_AVX2_ASM`, `GOMLX_GO_NEON_ASM`: set to `0` or `false` to disable handwritten assembly microkernels and use Go SIMD kernels instead.
  - `GOMLX_GO_AVX512_KC`, `GOMLX_GO_AVX512_MC`, `GOMLX_GO_AVX512_NC` (and corresponding `GOMLX_GO_AVX2_*`, `GOMLX_GO_NEON_*`, `GOMLX_GO_NOSIMD_*`): cache blocking tuning parameters for matrix multiplication.
  - `GOMLX_GO_DOT_MATMUL`: set to `0` or `false` to disable the default matrix multiplication implementation in the native Go backend. The default is enabled.
  - `GOMLX_GO_FUSION`: if set to `0`, `false` to disable fused operations in the native Go backend. The default is enabled.
  - `GOMLX_GO_SPIN_POOL`: set to `1`/`true` or `0`/`false` to enable or disable adaptive hardware spin-waiting (`PAUSE` on `amd64`, `ISB` on `arm64`) in the intra-op scheduler queue (`xsync.SpinChan`) between tight back-to-back parallel waves (such as LLM autoregressive decode). Defaults to **enabled on `amd64`** and **disabled on `arm64` and other architectures** (where LIFO-parked wakeups avoid keeping E-cores awake on heterogeneous SoCs; see [`docs/GoBackendScheduler.md`](docs/GoBackendScheduler.md)).
  - `GOMLX_GO_AFFINE_SCHED`: set to `0`/`false` to disable worker-affine home-range partitioning (with lock-free work-stealing) in `Scheduler.ParallelizeChunks` and fall back to shared-front guided self-scheduling. Default is `true`.

## WebAssembly (WASM) Support

The "go" backend is well-supported in WebAssembly (WASM) environments.

It passes all compliance tests:

```bash
GOOS=js GOARCH=wasm go test -exec wasmbrowsertest ./... -count=1 -v
```
