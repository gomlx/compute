# Go Backend Optimization Notes

This document logs optimization experiments, benchmark results, and lessons learned (including approaches that were tried and discarded).

## 2026-12-04: Compact Quantized Weight Panels & SIMD Kernels (`FusedQuantizedDense`, Qwen3.5-4B Q4_K_M)

### Root Cause Analysis (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, AMD Ryzen 9 9950X3D, 16 physical cores, AVX-512)

Comparing `"go"` backend CPU generation (`benchmark_generate -n=11 -prompt_tokens=1024 -gen_tokens=512`) against Ollama (`llama.cpp`) CPU (`17.74 tok/s` decode, `344.27 tok/s` prefill) revealed two compounding bottlenecks in `FusedQuantizedDense`:

1. **`quantized_cache=balanced` skipped 98.4% of Qwen3.5-4B weights**: the `4 MiB` per-tensor cap (`DefaultQuantizedCacheMaxWeightBytes`) skipped almost every layer weight (`2,878 MiB` total across 97 `Q4_K` and 152 `Q8_0` tensors), causing pure-Go scalar `unpackGGMLWeightStrips` to burn **67.8% of CPU time** on every decode token (`5.15 tok/s`, `CPUTime/tok = 2.6s`, `avg_cores = 13.35`).
2. **Legacy `QuantizedPanelUint8F32` layout bloated 4-bit weights 2.22×**: even with `quantized_cache=always`, unpacking 4-bit `Q4_K` into `uint8` weights + FP32 `d_w`/`m_w` scales expanded `Q4_K` from `0.5625` to `1.25 B/weight` and Qwen3.5-4B overall by **1.74×** (`2,878 MiB → 5,013 MiB`, `6.0 GiB` MaxRSS). Reading `5.0 GiB` per decode token saturated DDR5 bandwidth (`~52 GB/s`) at `9.77 tok/s`, vs Ollama reading `2.88 GiB` at `17.74 tok/s`.

### Optimization 1: Compact 64-Byte-Aligned Panel Formats (`quantizeddense_arch.go`, `quantizeddense_ggml_unpack.go`)

Added three compact K4-interleaved 16-column strip layouts (`QuantizedPanelFormat`) alongside the original `QuantizedPanelUint8F32`, keeping every sub-block / pair an exact multiple of 64 bytes (cache-line & ZMM aligned):

| Format | Layout per 16-col sub-block (or pair) | Bytes (`quads=8` / `4`) | GGML Types | Panel / Raw Ratio |
| :--- | :--- | ---: | :--- | ---: |
| `QuantizedPanelUint4F16` | `[(quads/2)*64B packed uint4][32B F16 d_w][32B F16 m_w]` (quad `2p` low nibbles, `2p+1` high nibbles) | `320 B` / `192 B` | `Q4_K`, `Q4_0`, `Q4_1`, `Q3_K`, `Q2_K` | `1.00–1.11×` (`Q4_*`), `1.75×` (`Q3_K`), `2.29×` (`Q2_K`) |
| `QuantizedPanelUint8F16Sym` | Paired 2 sub-blocks: `[w0][w1][32B F16 d_w0][32B F16 d_w1]`, reconstructing `m_w = SymOffset * d_w` on the fly | `1088 B` / `576 B` (per pair) | `Q8_0`, `Q8_K`, `Q6_K`, `Q5_0`, `IQ4_NL` | `0.93–1.00×` (`Q8_*`), `1.37×` (`Q6_K`), `1.55×` (`Q5_0`) |
| `QuantizedPanelUint8F16` | `[quads*64B uint8][32B F16 d_w][32B F16 m_w]` | `576 B` / `320 B` | `Q5_K`, `Q5_1`, odd-subblock fallback | `1.50–1.64×` (`Q5_*`) |

- On Qwen3.5-4B (`Q4_K_M`), total 2D quantized panel size drops from **`5,013 MiB` (`1.74×`) → `3,051 MiB` (`1.06×` raw)**: `Q4_K` shrinks **2.0×** (`1.25 → 0.625 B/w`) and `Q8_0` shrinks to **1.00× raw** (`1.0625 B/w`).
- Added L1d-friendly block-outer unpacking fast paths in `unpackGGMLWeightStrips` for `Q4_K` and `Q8_0`.

### Optimization 2: Compact Panel SIMD Microkernels (`avx512`, `avx2`, `neon`, scalar)

Implemented `QuantizedPanelUint4F16`, `QuantizedPanelUint8F16`, and `QuantizedPanelUint8F16Sym` microkernels across all CPU architectures:

- **AVX-512 VNNI** (`fusedops/avx512/quantizeddense_amd64.s`): `6x32` and `1x32` kernels with `VPANDD`/`VPSRLD` nibble extraction, `VCVTPH2PS` FP16→FP32 scale conversion, unrolled `quads=8`/`4` fast paths, and dual int32 accumulator chains (`Z12/Z13` + `Z14/Z15`) in `1x32`.
- **AVX2** (`fusedops/avx2/quantizeddense_amd64.s`): `3x16` and `1x16` kernels with overflow-free narrow `VPMADDUBSW` for `Uint4F16` (values `<= 15 <= 63` never saturate int16), narrow/wide paths for `Uint8F16`/`Uint8F16Sym`, and F16C `VCVTPH2PS`.
- **ARM64 NEON / SME** (`fusedops/neon/quantizeddense_arm64.s`, `quantizeddense_sme.go`): `3x16` and `1x16` kernels using `AND`+`USHR #4`, `FCVTL`/`FCVTL2` FP16 widening, and `SDOT`/`USDOT` (`Uint4F16` nibbles in `[0..15]` use `SDOT` directly without XOR fixup on both DotProd and I8MM CPUs; `Uint8F16Sym` folds SDOT's `+128` offset into `effSymOffset = symOffset + 128`). SME2 falls back to NEON for compact formats.
- **Scalar** (`quantizeddense_arch.go`): updated `ExecQuantizedPanelGEMMScalar` as the portable reference verified against all SIMD kernels on `linux/amd64` and `darwin/arm64` (Apple M6).

### Optimization 3: Updated `quantized_cache=balanced` Policy (`gobackend.go`, `quantizeddense.go`)

- Added `DefaultQuantizedCacheCompactMaxRatio = 1.75`: under `quantized_cache=balanced` (default), compact quantized panels whose size is `<= 1.75×` raw (`Q4_*`, `Q5_*`, `Q6_K`, `Q8_*`, `Q3_K`) are cached regardless of the `4 MiB` per-tensor cap—including tied/shared `token_embd`/`lm_head` weights—while large `Q2_K` (`2.29×`) and Mode A Float32 (`4–7×`) tensors remain uncached by default.

### End-to-End Benchmark Results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, AMD Ryzen 9 9950X3D, 16 physical cores)

**Dolly generation benchmark (`-n=11`, 10 warm examples, `1526` prompt tokens, default `GOMLX_BACKEND=go`):**

| Configuration | Prefill (`1526 tok`) | Decode | `CPUTime/tok` | `avg_cores` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Before (`v0.1.38`, `balanced`, `Uint8F32`) | `4.8s` (`320.64 tok/s`) | `5.15 tok/s` | `2.6s` | `13.35` | 98.4% weights unpacked per token |
| Before (`v0.1.38`, `always`, `Uint8F32`, Ex #2) | `153 ms` (`124 tok/s`) | `9.77 tok/s` | — | — | `5.0 GiB` panels (`6.0 GiB` MaxRSS) |
| **After (`balanced`, compact, AVX-512)** | **`2.8s` (`553.07 tok/s`)** | **`15.43 tok/s`** | **`1.1s`** | **`16.42`** | **`+73%` prefill, `3.0×` decode vs `v0.1.38`** |
| After (`always`, compact, AVX2, Ex #2) | `126.1 ms` (`150.69 tok/s`) | `14.47 tok/s` | `1.7s` | `24.29` | Within `2.4%` of AVX-512 on decode |
| Ollama CPU (`llama.cpp`, saved reference) | `4.5s` (`344.27 tok/s`) | `17.74 tok/s` | — | — | `2.88 GiB` raw (`~53.9 GB/s` DDR5) |

- **Prefill** is **61% faster than Ollama CPU** (`553.07` vs `344.27 tok/s`).
- **Decode** improved **3.0×** (`5.15 → 15.43 tok/s`, **87% of Ollama CPU**), and `MaxRSS` on Ex #2 dropped **32%** vs old `always` (`6.0 GiB → 4.1 GiB`).
- CPU profiling shows `1x32Uint4F16` (`34.0 ms/tok`, `53.3 GB/s`) and `1x32Uint8F16Sym` (`26.3 ms/tok`, `52.7 GB/s`) sustain **~53.1 GB/s DDR5 bandwidth** (~98.5% of hardware ceiling), with the remaining `~7 ms/tok` in spin-wait (`3.0 ms/tok`), linear attention, and graph dispatch overhead.

### Follow-up Optimizations (2026-12-04): Decode Fast Paths, Sibling Fusion & Parallel Plan

Profiling the remaining `~9 ms/tok` gap vs Ollama (`15.43` vs `17.74 tok/s`) identified three targets:

1. **Direct in-place `seqLen == 1` `FusedLinearAttention`** (`linear_attention.go`, `linear_attention_simd.go`):
   - Reuses donated `InitialState` buffers in-place when `ReturnFinalState` is enabled and operates directly on `srcState -> dstState` in L1d-hot `2*vLen` column strips with 4-row unrolled portable SIMD (eliminating `loadStateTileF32`/`storeStateTileF32` `memmove` copies).
   - `BenchmarkCompliance/LinearAttention/Qwen35_Decode_S1_F32`: `59.0 µs → 46.3 µs` (`1.27×`). End-to-end `FusedLinearAttention` CPU dropped `6.62s → 3.56s` (`1.86×`), and `runtime.memmove` (`3.93s` previously) dropped below `1%`.
2. **Compile-time sibling fusion for `OpTypeFusedQuantizedDense`** (`executable.go`, `quantizeddense_multi.go`):
   - Merges sibling GGML projections sharing the same `x` and activation quantization key (`gate+up`, `q+k+v`, `in_proj_qkv+z+a+b`) into a single multi-output `OpTypeFusedQuantizedDense` node (mirroring `fuseSiblingFusedDenseNodes`).
   - Quantizes `x` once; for `M <= 6` (decode) with all panels cached, dispatches all siblings' 32-column strip groups in a single `ParallelizeChunks` wave (1 barrier instead of `S`), reducing Qwen3.5-4B decode matmul launches from `249 → 129` and cutting `1x32Uint8F16Sym` CPU by `-8.7%` (`84.07s → 76.79s`).
   - Eliminated inter-op contention where `Concatenate([1,3,8192],[1,1,8192])` (`76 → 7.8 µs`) and `Mul([1,4,8192],[1,4,8192])` (`72 → 7.9 µs`) had previously contended with parallel sibling projections.
3. **Compile-time parallel execution plan (`initParallelPlan`)** (`executable.go`):
   - Precomputes active dependency counts at compile time and resolves `OpTypeConstant`/`OpTypeParameter`/`OpTypeCapturedValue` leaves inline in `executeParallel` so ~500 leaf constants/parameters no longer traverse `readyQueue` or wake branch executors per token, and reuses per-executor input slices and stack-allocated ready buffers.

**Updated Dolly benchmark (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, 10 warm examples, `1526` prompt tokens):**
- **Prefill**: `553.07 → 566.69 tok/s` (`2.7s`, **65% faster than Ollama CPU** `344.27 tok/s`; short-prompt Ex #2 prefill `121.0 ms → 99.2 ms`, `+22%`).
- **Decode**: `15.43 → 15.62 tok/s` (`CPUTime/tok` `1.1s → 1.0s`, `avg_cores=15.80`; `15.82 tok/s` with `go:ops_sequential`, vs Ollama `17.74 tok/s`).
- **Remaining gap vs Ollama (`~7.6 ms/tok`)**: `FusedQuantizedDense` now accounts for **93.7%** (`60.3 / 64.3 ms/tok`) of total op wall time (`3.20 GB` streamed per token at `52.9–55.2 GB/s`), of which **`+3.3 ms/tok` (`+181 MB/tok`)** comes from `QuantizedPanelUint4F16` storing per-32-value FP16 scales/mins (`0.625 B/w`) vs raw `Q4_K`'s 6-bit sub-block scales (`0.5625 B/w`), **`~1.8 ms/tok`** from per-op wave/bandwidth overhead (`52.9` vs `55.2 GB/s`), and **`~2.5 ms/tok`** from remaining non-matmul ops (`FusedLinearAttention` `1.5 ms`, `SDPA` `0.3 ms`, conv1d/decay/norm `~2.2 ms`).

### Follow-up Optimization (2026-12-05): Exact-Size `QuantizedPanelQ4K` (`1.00×` Raw `Q4_K` with Packed 6-Bit Scales)

To eliminate the `+181 MB/tok` (`+3.3 ms/tok`) FP16 scale overhead of `QuantizedPanelUint4F16` on `Q4_K` weights while keeping full K4-interleaved matmul layout and 64-byte alignment, added `QuantizedPanelQ4K`:

- **Layout per 16-column × 256-K super-block (`2,304 B = 36 × 64 B`, exact `1.00×` raw `Q4_K`)**:
  - `[0..63]` (`1 × 64 B`): raw FP16 `d[16]` (`32 B`) + raw FP16 `dmin[16]` (`32 B`) — zero float conversion during panel packing (`writeStripSuperBlockQ4K`).
  - `[64..255]` (`3 × 64 B`): GGML's 12 packed 6-bit scale/min bytes transposed column-major across the 16 columns (`12 × 16 B` vectors).
  - `[256..2303]` (`32 × 64 B`): 8 × `256 B` K4-interleaved packed uint4 weight sub-blocks (identical nibble layout to `QuantizedPanelUint4F16`).
- **Kernels (`avx512`, `avx2`, `neon`, scalar)**:
  - Decode kernels (`1x32` AVX-512 VNNI, `1x16` AVX2, `1x16` ARM64 NEON) unpack the 6-bit scales/mins in vector registers, accumulate `sum(sc[s] * dot[s])` in pure `int32` across all 8 sub-blocks (max `~3.1e7 ≪ 2^31`, overflow-free), and perform only **one** FP16→FP32 conversion (`d`, `dmin`) and FMA/FNMADD pair per 256-K super-block.
  - Prefill kernels (`6x32` AVX-512 VNNI, `3x16` AVX2, `3x16` ARM64 NEON) unpack 6-bit scales/mins directly from the super-block header with zero register spills.
- **Results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, AMD Ryzen 9 9950X3D, 16 physical cores)**:
  - **Cached model panel size**: `3.20 GB` (`1.06×` raw) → **`3.02 GB` (`1.00×` raw)** (`-181 MB`; 10-warm `MaxRSS` `5.9 → 5.7 GiB`).
  - **10-warm Decode (`GOMLX_BACKEND=go`)**: `15.62 → 16.52 tok/s` (**`+5.8%`**, `CPUTime/tok` `1.0s → 956 ms`, **93.1% of Ollama CPU's `17.74 tok/s`**; `16.63 tok/s` with `go:ops_sequential`, `-3.6 ms/tok` matching the predicted `-3.3 ms/tok` DRAM savings).
  - **Prefill**: `552.70 tok/s` (`2.8s`, **61% faster than Ollama CPU** `344.27 tok/s`); short-prompt Ex #2 prefill improved `99.2 ms → 94.8 ms` (`200.47 tok/s`, `+29%` faster than Ollama `155.12 tok/s`).

### Follow-up Optimization (2026-12-05): `RMSNormGated` / `Softplus` / `Reshape`-Transparent Activation Fusion

Profiling the remaining `~2.05 ms/tok` of non-GEMM, non-attention ops on Qwen3.5-4B decode showed `RMSNormGated` (`260 µs`, 7 decomposed ops × 24 layers + `50 µs` `SiLU(z)`) and the decay/beta chain (`380 µs`, 8 decomposed `Softplus` ops + `Logistic` × 24 layers):

- **Reshape-transparent dense activation fusion** (`executable.go`): `fuseSingleConsumerDenseActivations` now walks through single-consumer `Reshape`/`DynamicReshape` views for elementwise activations, absorbing `SiLU(z)` into `in_proj_z` (`50 µs → 12.8 µs` pass-through) and `Sigmoid(b)` into `in_proj_b`.
- **Fused `RMSNormGated` (`gomlx/ml/layers/attention/linear/ops.go`)**: switched `RMSNormGated` to `nn.RMSNorm` (`FusedLayerNorm` with `RMSNorm: true`), collapsing 7 decomposed ops per layer (`260 µs → 100 µs` incl. gate `Mul`, `-144` ops/token).
- **`ActivationSoftplus` (`compute` + `gomlx/ml/layers/activation`)**: added `ActivationSoftplus` (with `ActivationConfig.Beta`, forward + VJP) and wired `linear.Builder`'s decay chain to `activation.Softplus`, collapsing 8 decomposed `LogAddExp` ops per layer into 1 `FusedActivation` (`380 µs → 89 µs` for the entire decay+beta chain, `-168` ops/token).
- **Results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, 10 warm Dolly examples)**:
  - Removed `~312` ops/token from the decode graph; JIT compile time dropped **-23%** (`30.5 ms → 23.5 ms`).
  - Non-GEMM/non-attention op wall time dropped `~2.05 ms → 1.45 ms/tok` (`FusedQuantizedDense` is now **94.6%** of op wall time at `56.8 / 60.1 ms/tok`).
  - **10-warm Decode**: **`16.65 tok/s`** (`go:ops_sequential`, peak `16.78 tok/s`, **93.9% of Ollama CPU `17.74 tok/s`**; `16.49 tok/s` default parallel; Ex #2 TTFT `94.8 ms → 92.4 ms`).

### Follow-up Optimization (2026-12-05): Contiguous `1x16` + Non-Temporal Prefetch (`PREFETCHNTA` / `PRFM PLDL1STRM`) Decode Kernels

Benchmarking pure DDR5 read bandwidth on AMD Ryzen 9 9950X3D (`512 MiB` with `MADV_HUGEPAGE`) showed a **`60.37 GB/s`** hardware ceiling (already saturated at 4 cores) vs `54.9 GB/s` in `1x32Q4K` on cold `849 MiB` DRAM (`32 × 26.5 MiB` layers):

- **AVX-512 VNNI** (`avx512/quantizeddense_amd64.s`, `avx512/quantizeddense.go`): added multi-strip contiguous `1x16` decode kernels for `Q4K`, `Uint8F16Sym`, `Uint4F16`, and `Uint8F16` dispatched for `M == 1` — streaming each worker's entire strip range in one assembly call (zero strip jumps, monotonic forward `Q4_K` header loads, one `VZEROUPPER` per chunk) with `PREFETCHNTA` (+512 B) to bypass L3 victim-cache pollution (and added `PREFETCHNTA` to the `1x32` remainder kernels for `M = 2..5`).
- **AVX2 & ARM64 NEON** (`avx2/quantizeddense_amd64.s`, `neon/quantizeddense_arm64.s`): added `PREFETCHNTA` (+512 B) to AVX2 `1x16` decode kernels and `PRFM PLDL1STRM` (+512 B) to ARM64 NEON `1x16` decode kernels.
- **Cold-DRAM microbenchmark (`32 × 26.5 MiB = 849 MiB` Q4_K, 0% L3)**: `1x32` baseline `54.93 GB/s` → `1x32 + PREFETCHNTA` `59.93 GB/s` (`+9.1%`) → **`1x16` contiguous + `PREFETCHNTA` `60.64 GB/s` (`+10.4%`)**, with zero regression on L3-hot `26.5 MiB` (`466.0 → 466.7 GB/s`).
- **End-to-end results (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, 10 warm Dolly examples)**:
  - `GOMLX_BACKEND=go` (default `w=16`): decode **`16.49 → 16.83 tok/s`** (`+2.1%`, `CPUTime/tok` `959 → 939 ms`, **94.9% of Ollama CPU `17.74 tok/s`**).
  - `GOMLX_BACKEND="go:ops_sequential"` (`w=16`): prefill **`566.23 tok/s`** (**64.5% faster than Ollama CPU**), decode **`16.65 → 16.99 tok/s`** (`+2.0%`, **95.8% of Ollama CPU**; `Total (Sum of Ops)` `60.1 → 58.5 ms`, `FusedQuantizedDense` `56.8 → 55.7 ms`, `SDPA` `345 → 132 µs` `2.6×` faster from L3/KV-cache preservation).
  - `GOMLX_BACKEND="go:ops_sequential,parallelism=4"` (Ex #2, 48 tok): **`17.49 tok/s`** (**98.6% of Ollama CPU**, `CPUTime/tok = 228.3 ms` — `4.1×` less CPU), motivating a cached DRAM-saturation worker probe for `M == 1` decode.

### Follow-up Optimization (2026-12-05): Cached DRAM Bandwidth Saturation Probe for `M == 1` Streaming Ops

Because DRAM bandwidth saturates at far fewer cores than compute-bound prefill — and the saturation point is strongly hardware-dependent (e.g., 4 cores on dual-channel DDR5 Ryzen 9950X3D & Intel i9-12900K vs 8 cores on Apple M6 unified memory) — added a one-time, cached hardware DRAM probe (`internal/gobackend/hw_probe*.go`) and wired `Backend.DRAMWorkers(streamingBytes)` + `scheduler.ParallelizeChunksUpTo` into strictly memory-bandwidth-bound `M == 1` / `seqLen == 1` ops (`FusedQuantizedDense` AVX-512/AVX2/NEON + fused multi-sibling, `FusedLinearAttention`, `FusedScaledDotProductAttention` split-KV) while keeping full `parallelism` for prefill (`M > 1`):

- **Design & Pitfalls Solved**:
  - **Exceeding LLC cleanly**: detects summed unique LLC size (Linux sysfs deduplicated by `(level, shared_cpu_list)`, macOS `sysctl` L3 / summed `hw.perflevel*.l2cachesize`) and allocates a temporary 2 MiB-aligned `mmap` buffer (`MADV_HUGEPAGE` on Linux) of `clamp(4 × totalLLC, 256 MiB, 512 MiB)`, unmapped immediately after probing.
  - **Quiet pre-execution warmup**: running the probe lazily inside `FusedQuantizedDense` during `ops_parallel` caused severe noise (`50–64 GB/s`) from `b.Scheduler`'s 15 spinning `SpinChan` workers. Instead, `FunctionExecutable.Execute` calls `backend.WarmDRAMProbe()` once before launching graph/worker execution (only when the graph contains a static dense weight `>= 4 MiB`, so small programs/tests never trigger the probe or its temporary RSS).
  - **Avoiding X3D L3 re-read artifacts**: each pass runs as an independent barrier-synchronized single-pass sweep (`runSingleSweep`) with rotated chunk index `(w + pass) % workers` so workers on CCD0's 96 MiB 3D V-Cache cannot re-read their own `< 96 MiB` slice out of L3; `selectDRAMWorkers` computes `peak` over `w >= min(4, maxWorkers)` and selects the smallest probed `w` achieving `>= 95%` of peak.
  - **Caching & Overrides**: persists atomically to `os.UserCacheDir()/gomlx/compute/hw_probe_v1.json` (with an explanatory `_README` field ignored on read). Configurable via `go:no_probe` (`GOMLX_GO_NO_PROBE`) and `go:dram_workers=<N>` (`GOMLX_GO_DRAM_WORKERS`).

- **Cross-Architecture Live Probe Results**:

| Machine | CPU Topology | Detected LLC | Probe Buffer | Probe Curve (`w: GB/s`) | Selected `DRAMWorkers` | Probe Time |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `galactica` | AMD Ryzen 9 9950X3D (`16p/32l`, AVX-512) | `128 MiB` | `512 MiB` | `4: 62.4, 6: 63.8, 8: 61.6, 12: 60.0, 16: 57.9` | **`4`** | `~0.4s` |
| `pea` | Apple M6 (`12c` P+E, ARM64 NEON/SME) | `40 MiB` | `256 MiB` | `4: 112.9, 6: 129.6, 8: 144.9, 12: 145.3` | **`8`** | `0.07s` |
| `wallabi` | Intel Core i9-12900K (`8P+8E = 24l`, AVX2) | `30 MiB` | `256 MiB` | `4: 35.4, 6: 35.9, 8: 35.5, 12: 36.3, 16: 35.4, 24: 33.7` | **`4`** | `0.28s` |

- **End-to-End Qwen3.5-4B Dolly Benchmark (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, `-n=11 -gen_tokens=32`, 10 warm examples, `1526` prompt tok, `319` gen tok, `galactica`)**:

| Configuration | Prefill (`1526 tok`) | Decode (`319 tok`) | % of Ollama Decode | `CPUTime/tok` | `avg_cores` | `MaxRSS` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GOMLX_BACKEND="go:no_probe"` (`w=16`) | `563.74 tok/s` (`2.7s`) | `16.89 tok/s` | `95.2%` | `935.2 ms` | `15.80` | `5.9 GiB` |
| **Default `GOMLX_BACKEND=go`** (cold probe → `w=4`) | **`558.38 tok/s` (`2.7s`)** | **`17.49 tok/s`** | **`98.6%`** | **`231.3 ms`** | **`4.05`** | `5.8 GiB` |
| **`GOMLX_BACKEND="go:ops_sequential"`** (cached → `w=4`) | **`555.81 tok/s` (`2.7s`)** | **`17.59 tok/s`** | **`99.2%`** | **`229.3 ms`** | **`4.03`** | **`5.4 GiB`** |
| Ollama CPU (`llama.cpp`, saved reference) | `344.27 tok/s` (`4.5s`) | `17.74 tok/s` | `100.0%` | — | — | — |

  - Default `GOMLX_BACKEND=go` now reaches **98.6% of Ollama CPU** on decode (`17.49 tok/s`) and `go:ops_sequential` reaches **99.2%** (`17.59 tok/s`), while cutting decode CPU/power usage **4.0×** (`935 → 229 ms/tok`), keeping 16-core prefill **62% faster than Ollama CPU** (`558` vs `344 tok/s`), and reducing cached `MaxRSS` to `5.4 GiB`.

---

## 2026-12-04: `FusedLinearAttention` Optimization (Qwen3.5-4B BF16 & Q4_K_M)

### Baseline Profiling (`Qwen/Qwen3.5-4B`, AMD Ryzen 9 9950X3D, 16 physical cores, AVX-512, `-bucket=0 -limit 10 -num_embedders=16 -warmup`)

- **`Qwen/Qwen3.5-4B` (BF16, `-dynamic=false`)**: `18.1s` (`459 tok/s`, `384 non-pad tok/s`, `4m43s` CPU, `10.0 GiB` MaxRSS).
  - `avx512LargeKernelBFloat16BF16Asm`: `182.97s` (`55.3%`)
  - `execFusedLinearAttention` (scalar Go, 4 state sweeps/token, per-head `make([]float32, 128*128)`): `116.46s` (`35.2%`)
- **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`-dynamic=true -mmap=false`)**: `14.4s` (`484 tok/s`, `3m42s` CPU, `6.5 GiB` MaxRSS).
  - `execFusedLinearAttention`: `155.76s` (`42.1%`)
  - `unpackGGMLRowToStripCol` (`unpackGGMLWeightStrips`): `100.83s` (`27.3%`)
  - `quantizedPanelKernel6x32AVX512VNNIAsm` + `1x32`: `102.55s` (`27.7%`)

### Optimization 1: Column-Tiled Lazy-Scale Portable SIMD Recurrence (`linear_attention.go`, `linear_attention_simd.go`, `linear_attention_arch.go`)

- Exploited column independence along `headVDim`: tiled `state[headKDim, tileV]` (`tileV = 2*vLen` = 32 on AVX-512, 16 on AVX2, 8 on NEON) so the active state tile stays 100% L1d-resident across timesteps.
- Added lazy cumulative scalar decay scaling (`S = alpha * S_tilde`, rescaling only when `alpha` leaves `[1e-6, 1e6]`) and fused the 4 state sweeps into 2 passes (read-only `k^T S_tilde`, then fused `S_tilde += k * delta^T; o += q^T S_tilde`).
- Pooled per-worker scratch buffers (`sync.Pool`), adaptive K-head grouping (`groupByKHead`), and SIMD `ActiveHalfSliceConverters()` for BF16/FP16 I/O.
- Result on Q4_K_M:
  - First pass (un-pinned SIMD inner loop): `execFusedLinearAttention` `155.8s → 33.2s` (`4.7×`), Q4_K_M `14.4s → 10.6s`, MaxRSS `6.5 GiB → 4.0 GiB`.
  - Register-pinned 4-row unrolled portable `simd`: `execFusedLinearAttention` `155.8s → 14.9s` (`10.5×`), Q4_K_M `14.4s → 10.3s` (`674 tok/s`).

### Optimization 2: Chunkwise WY Representation Reusing Existing `dot/matmul` (`linear_attention_chunked.go`)

- Instead of writing custom GEMM/linear-attention assembly, implemented the chunkwise WY representation (`seqLen >= 4`, scalar/no decay) delegating all matrix multiplications (`Q@K^T`, `K@K^T`, `W@S`, `Q_dec@S`, `A@V_new`, `K_dec^T@V_new`) to the existing registered `dot/matmul` implementations (AVX-512, AVX2, ARM64 NEON, Apple SME, and NoSIMD).
- Shared `Q@K^T` and `K@K^T` across all `headRepeat` V-heads in each `(b, hk)` group (halving intra-chunk dot FLOPs on Qwen3.5's 16:32 GVA).
- Single-chunk fast path for `InitialState == nil && !ReturnFinalState && seqLen <= 96` skips all state matmuls and state allocations; dynamic exact chunk lengths avoid padding waste.
- Direct in-place register-pinned SIMD forward substitution solves `(I + L) X = B` in half the FLOPs of triangular inversion.
- **Single-thread crossover benchmarks (`numK=16, numV=32, Dk=Dv=128`, `BenchmarkLinearAttentionChunkedVsRecurrent`)**:

| Shape | Zen 5 `ChunkedMatmul` | Zen 5 `RecurrentSIMD` | Apple M6 `ChunkedMatmul` | Apple M6 `RecurrentSIMD` |
| :--- | ---: | ---: | ---: | ---: |
| `S=8, State=false` | `28.1 µs` | `359.6 µs` (`12.8×`) | `46.9 µs` | `989.5 µs` (`21.1×`) |
| `S=16, State=false` | `72.8 µs` | `711.5 µs` (`9.8×`) | `123.5 µs` | `1,971 µs` (`16.0×`) |
| `S=32, State=false` | `209.4 µs` | `1,423 µs` (`6.8×`) | `389.8 µs` | `3,958 µs` (`10.2×`) |
| `S=64, State=false` | `679.9 µs` | `2,839 µs` (`4.2×`) | `1,197 µs` | `7,884 µs` (`6.6×`) |
| `S=64, State=true` | `968.6 µs` | `3,298 µs` (`3.4×`) | `1,349 µs` | `8,007 µs` (`5.9×`) |
| `S=70, State=false` | `959.7 µs` | `3,090 µs` (`3.2×`) | `1,403 µs` | `8,609 µs` (`6.1×`) |
| `S=128, State=true` | `2,759 µs` | `6,112 µs` (`2.2×`) | `3,810 µs` | `15,928 µs` (`4.2×`) |
| `S=256, State=true` | `6,349 µs` | `11,829 µs` (`1.9×`) | `8,582 µs` | `31,592 µs` (`3.7×`) |

- **Multi-core `BenchmarkCompliance/LinearAttention` results**:
  - AMD Ryzen 9 9950X3D (AVX-512, 16 cores): `Decode_S1_F32` `59.0 µs`, `Prefill_S64_NoState_F32` `200.2 µs`, `Prefill_S70_NoState_BF16` `244.5 µs`, `Prefill_S256_WithState_F32` `1.20 ms`, `Prefill_S512_NoState_F32` `2.20 ms`, `KDA_ChannelDecay_S64_F32` `233.7 µs`.
  - Apple M6 (NEON+SME, 12 cores): `Decode_S1_F32` `205.5 µs`, `Prefill_S64_NoState_F32` `530.1 µs`, `Prefill_S70_NoState_BF16` `492.3 µs`, `Prefill_S256_WithState_F32` `3.30 ms`, `Prefill_S512_NoState_F32` `6.60 ms`, `KDA_ChannelDecay_S64_F32` `487.4 µs`.
- **End-to-end Qwen3.5-4B impact**:
  - `Qwen3.5-4B-GGUF:Q4_K_M`: `FusedLinearAttention` CPU `155.8s → 6.7s` (**`23.2×`** faster, now `2.7%` of total); wall time `14.4s → 10.2s` (**`+41%`**, `484 → 683 tok/s`), MaxRSS `6.5 GiB → 4.0 GiB`.
  - `Qwen/Qwen3.5-4B` (BF16, `-bucket=0`): `FusedLinearAttention` CPU `116.5s → 5.3s` (**`22.0×`** faster, now `1.7%` of total); wall time `18.1s → 16.9s` (`459 → 492 tok/s`) because with `-bucket=0` (`batchSize=1`), streaming `8 GiB × 100 passages = 800 GB` of BF16 weights saturates DDR5 DRAM bandwidth (`~47 GB/s`, `avx512LargeKernelBFloat16BF16Asm` rises from `55.3%` to `84.1%` as cores stop stalling in scalar linear attention).

### Attempted & Discarded: Block-Outer / Batch-FP16 `unpackGGMLWeightStrips`

- After `FusedLinearAttention` shrank to `2.7%` on Q4_K_M, `unpackGGMLRowToStripCol` accounted for `50.4%` (`125.2s`) because large Q4_K/Q8_0 matrices exceed `DefaultQuantizedCacheMaxWeightBytes` (`4 MiB`) under `quantized_cache=balanced`.
- Tested (a) super-block-outer L1d-resident unpacking with batch SIMD `Float16ToFloat32` (`10.1s → 9.9s`, `125.2s → 125.4s` CPU) and (b) sequential row-major with per-row batch SIMD `Float16ToFloat32` (`10.3s`).
- Both were neutral within noise because unpacking uncached `~2.5 GiB` weights per passage across 16 concurrent embedders is DRAM-read-bandwidth bound; discarded to keep the codebase simple (callers with spare RAM can use `go:quantized_cache=always`).

---

## QuantLinear (`Uint4`/`Int4`/`Uint8`/`Int8`) LLM Decode & Prefill Optimization Log

Target workload: `KnightsAnalytics/qwen3-4B-int4` (ONNX `MatMulNBits` → `QuantLinear` `Uint4`, `kBlock=32`, scalar `zeroPoint=8`, `F16` scales, `2.26 GB` raw weights, 36 layers, GQA 32:8, `Float16` KV cache) on AMD Ryzen 9 9950X3D (16 cores, AVX-512 VNNI, `60.4 GB/s` DDR5, `DRAMWorkers = 4`), compared against ONNX Runtime CPU 1.31.1 (`ort-cpu-qwen3-4b-int4.json`: 10 warm examples `276.69 tok/s` prefill, `14.00 tok/s` decode; Ex #2 `19` prompt / `259` gen: `171.13 tok/s` prefill, `14.94 tok/s` decode).

### Baseline (`GOMLX_BACKEND=go`, Ex #2 `19` prompt / `32` gen)

- **Fix first (`45e90e1`):** `ConstantIdentitySignature` and `constantSubgraphExprSignature` (`internal/gobackend/constants.go`) now embed value signatures (`smallValSig`) for small constants (`<= 16 B`) instead of pointer addresses so separate prefill + decode graphs sharing donated `model.Store` `Uint4` weights with fresh per-graph scalar `Constant(uint8(8))` zero-points share one cached panel instead of colliding.
- **Baseline measurement:** Prefill `667.6ms` (`28.46 tok/s`), Decode `1.62 tok/s` (`CPUTime/tok = 7.4s`, `avg_cores = 11.94`), MaxRSS `11.0 GiB`, `64/64` (`100%`) teacher-forced parity.
- **Profile (`/tmp/go_qwen3_base.prof`):** `unpackQuantLinearStrips` + `unpackSubByteSpanInt8` + `BlockParamLayout.Index` = **`73.71%`** (`356.16s`). Root cause: `QuantLinear` always packed into legacy `QuantizedPanelUint8F32` (`1.25 B/w` = `2.22×` raw `Uint4`), exceeding `quantized_cache=balanced`'s `1.75×` threshold, so EVERY layer weight was unpacked from scratch on EVERY token!

### Optimization 1: Compact `QuantLinear` Panel Formats (`QuantizedPanelUint4F16`, `Uint8F16Sym`, `Uint8F16`) + Fast 4-Bit Packing

- Added `linearPanelSpec` (`internal/gobackend/fusedops/quantizeddense_panel.go`) selecting compact F16-scale K4 panels for `QuantLinear`:
  - `Uint4`/`Int4`/`Uint2`/`Int2` (with even `quads`, e.g., `kBlock` multiple of 8): `QuantizedPanelUint4F16` (`320 B` per 16×32 sub-block = `0.625 B/w` = `1.11×` raw `Uint4` — cuts panel footprint **2.0×**, passes `quantized_cache=balanced`'s `1.75×` gate, and dispatches `1x16Contig` + `PREFETCHNTA` + `DRAMWorkers` kernels across AVX-512, AVX2, NEON, and scalar).
  - `Uint8`/`Int8` without `wZP` (even `numSubBlocks`): `QuantizedPanelUint8F16Sym` (`1.00×` raw).
  - Other `QuantLinear` cases: `QuantizedPanelUint8F16` (instead of F32-scale `Uint8F32`).
- Added a direct zero-scratch packed 4-bit nibble-packing fast path in `unpackQuantLinearStrips` for `OutputsInput [N, K]` `Uint4`/`Int4` (using `xorMask = 0x88` for signed `Int4`). Also fixed `linearPanelKBlock` to accept per-tensor/per-channel `wZP` (`zpKBlock >= K`) when `K` is not a multiple of `kBlock`.
- **Result (Ex #2 `19` prompt / `32` gen):**
  - Prefill: `667.6ms (28.46 tok/s)` → **`104.1ms (182.46 tok/s)`** (**`6.4×`** faster; beats ORT `171.13 tok/s`)
  - Decode: `1.62 tok/s` → **`21.13 tok/s`** (**`13.0×`** faster; **`+41%`** faster than ORT `14.94 tok/s`!)
  - Decode CPU: `7,400 ms/tok` → **`288.4 ms/tok`** (**`25.7×`** less CPU time)
  - MaxRSS: `11.0 GiB` → **`5.8 GiB`**
  - Parity: **`64/64 (100.00%)`** exact match.
  - On `-n=4 -gen_tokens=64` (3 warm examples, `67` prompt / `192` gen): Prefill `324.6ms (206.44 tok/s)`, Decode `21.00 tok/s`, `CPUTime/tok = 290.3ms` (`avg_cores = 6.10`), MaxRSS `6.3 GiB`.

### Optimization 2: `QuantLinear` Sibling Fusion (`quantizeddense_multi.go`) + Hardware SIMD Half Conversions (`ActiveHalfSliceConverters`)

- Extended compile-time sibling fusion (`fuseSiblingFusedQuantizedDenseNodes` in `executable.go` and `quantizeddense_multi.go`) from GGML-only to `QuantLinear`, fusing `Q+K+V` (3→1) and `gate+up` (2→1) across all 36 layers (`253 → 145` matmul launches/token, single `ParallelizeChunksUpTo(DRAMWorkers)` wave per group, shared `qx`/`dxPairs` quantization, and baked weight/scale/zero-point constant caching).
- Upgraded `bufferToFloat32Slice`, `convertFloat32SliceToFloat16`, `convertFloat32SliceToBFloat16` (`fusedops/quantizeddense.go`), and half-precision activation wrappers (`activations/avx512/avx512.go`, `activations/avx2/avx2.go`) from scalar Go conversion loops to `gobackend.ActiveHalfSliceConverters()` (`VCVTPH2PS` / `VCVTPS2PH` / AVX2 F16C / NEON), and fused L1d-hot in-wave `F32 → F16/BF16` output conversion inside `execFusedMultiQuantizedDense`.
- **Note on interaction:** Sibling fusion alone (before SIMD F16 + in-wave conversion) dropped `CPUTime/tok` by `31.5%` (`290.3ms → 198.8ms`, `avg_cores 6.10 → 4.03`) while slightly slowing decode (`21.00 → 20.35 tok/s`) because scalar F16 conversion and `Sigmoid(gate)` serialized behind `up_proj`. Adding hardware SIMD F16 conversion and in-wave conversion immediately turned it into a decisive win across both decode and prefill.
- **Result (`-n=4 -gen_tokens=64`, 3 warm examples):**
  - Prefill: `324.6ms (206.44 tok/s)` → **`286.2ms (234.10 tok/s)`** (**`+13.4%`**, `+24.4%` faster than ORT `188.19 tok/s`)
  - Decode: `21.00 tok/s` → **`22.03 tok/s`** (**`+4.9%`**, **`+46.6%` faster than ORT `15.03 tok/s`**)
  - Decode CPU: `290.3 ms/tok` (`avg_cores = 6.10`) → **`184.3 ms/tok`** (`avg_cores = 4.06`, **`-36.5%` CPU time**, `12.2×` less CPU than ORT!)

### Optimization 3: Exact-Size `QuantizedPanelUint4F16Sym` (`1.00×` Raw) for Constant-ZP / Symmetric 4-Bit `QuantLinear` & GGML `Q4_0`

- Added `QuantizedPanelUint4F16Sym` (`internal/gobackend/quantizeddense_arch.go`): pairs adjacent 16×32 sub-blocks into 64-byte-aligned `576 B` (`9 × 64 B`) blocks `[256 B w0][256 B w1][32 B F16 d_w0][32 B F16 d_w1]` = **`288 B`/sub-block = `0.5625 B/w` = exact `1.00×` raw**, reconstructing `m_w = SymOffset * d_w` in-register instead of reading redundant `m_w` from DRAM (`-252 MB/tok` on Qwen3-4B, `-10.0%` DRAM traffic).
- Cached 1-element constant scalar values (`ConstantData.ScalarFloat32()` in `internal/gobackend/constants.go`) so `linearPanelSpec` deterministically selects `QuantizedPanelUint4F16Sym` for symmetric `Int4`/`Uint4`/`Int2`/`Uint2` and constant scalar zero-point `QuantLinear` (e.g., ONNX `MatMulNBits` `Uint4` with scalar `zeroPoint=8` → `SymOffset = -8.0`), as well as `QuantizedPanelUint8F16Sym` for constant-ZP 8-bit `QuantLinear`, even across multiple graph compilations after raw buffers are released. Also upgraded GGML `Q4_0` (`K%64 == 0`) from `QuantizedPanelUint4F16` (`1.11×`) to `QuantizedPanelUint4F16Sym` (`1.00×`).
- Implemented full assembly microkernels across all 3 SIMD architectures + scalar fallback:
  - **AVX-512 VNNI** (`fusedops/avx512/quantizeddense_amd64.s`): `6x32`, `1x32`, and strictly-forward-sequential `1x16Contig` (`0..512` B monotonic cache-line reads, `PREFETCHNTA` on every cache line, 3-instruction factored `SCALE_ROW_16_SYM`).
  - **AVX2** (`fusedops/avx2/quantizeddense_amd64.s`): `3x16` and `1x16` (+ `PREFETCHNTA`).
  - **ARM64 NEON** (`fusedops/neon/quantizeddense_arm64.s`): `3x16` and `1x16` (+ `PRFM PLDL1STRM`).
  - Verified with `-race` on AMD Ryzen 9 9950X3D (AVX-512 + AVX2), Intel Core i9-12900K (`wallabi`, AVX2), and Apple M6 (`pea`, ARM64 NEON).
- **Result (`-n=4 -gen_tokens=64`, 3 warm examples):**
  - Prefill: `286.2ms (234.10 tok/s)` → **`269.8ms (248.35 tok/s)`** (**`+6.1%`**, `+32.0%` faster than ORT `188.19 tok/s`)
  - Decode: `22.03 tok/s` → **`24.20 tok/s`** (**`+9.85%`**, **`+61.0%` faster than ORT `15.03 tok/s`**, `54.7 GB/s` effective end-to-end = `90.6%` of DDR5 ceiling!)
  - Decode CPU: `184.3 ms/tok` → **`167.9 ms/tok`** (`avg_cores = 4.06`, **`13.3×` less CPU than ORT**)
  - Parity: improved `252/256 (98.44%)` → **`254/256 (99.22%)`** (exact F32 `SymOffset * d_w` avoids F16 rounding of `m_w`).

### Optimization 4: Zero-Copy `Bitcast` Views + Active-Prefix `BHSD` Half-Precision `SDPA` + Decomposed `SiLU` Fusion (`Mul(x, Logistic(x))`)

- **Zero-copy `execBitcast` view (`internal/gobackend/ops/bitcast.go`):** When `Bitcast` has compatible Go backing storage (e.g. `Uint8 ↔ Uint4/Int4/Uint2/Int2`) and the input is non-owned (e.g. `OpTypeConstant` weights), return a zero-copy `src.NewView(node.Shape)` instead of copying the buffer via `runtime.memmove`. Eliminates `2.26 GB` of eager `Bitcast` weight copies during first-run warmup (`MaxRSS` `6.4 → 5.8 GiB`, `runtime.memmove` cut in half).
- **Active-prefix `SDPA` half-precision KV conversion (`internal/gobackend/fusedops/sdpa.go`):** `sdpaMultiHeadHalf` now scans boolean masks (8-byte word scan) and `keyValueSeqLen` up front to tighten per-batch `effKVLimits` before choosing `localKV` and before converting K/V, and trims per-head `[0..activeKV)` slices on `BHSD` (not just `BSHD` / single-head). On pre-allocated KV caches (`past_present_share_buffer=true`), short/medium prefills (`S <= 256`) stay L1/L2-local (`localKV=true`), completely eliminating global `kF32`/`vF32` allocation and conversion (`sdpaConvertHalfInputsToF32` `0.40s → 0s`), while long prefills convert only active prefix slots per KV head.
- **Decomposed `SiLU` fusion (`internal/gobackend/executable.go`):** Extended `fuseSingleConsumerDenseActivations` to detect ONNX-style `Mul(x, Logistic(x))` / `Mul(Logistic(x), x)` (and `FusedActivation(Sigmoid, x)`), absorbing `ActivationSilu` directly into `FusedDense` / `FusedQuantizedDense` (through optional `Reshape` chains) and dead-eliminating both `Logistic` and `Mul` nodes (72 fewer ops/token on Qwen3-4B; `SiLU` now executes in F32 inside the `gate+up` output tile before F16 conversion).
- **Result (`-n=4 -gen_tokens=64`, 3 warm examples):**
  - Prefill: `269.8ms (248.35 tok/s)` → **`228.8ms (292.80 tok/s)`** (**`+17.9%`**, **`+55.6%` faster than ORT `188.19 tok/s`**)
  - Decode: `24.20 tok/s` → **`24.37 tok/s`** (**`+62.1%` faster than ORT `15.03 tok/s`**)
  - Decode CPU: `167.9 ms/tok` → **`166.6 ms/tok`** (`avg_cores = 4.06`, **`13.4×` less CPU than ORT**)
  - MaxRSS: `6.4 GiB` → **`5.8 GiB`**.

### Full 11-Example Validation (`-n=11 -prompt_tokens=1024 -gen_tokens=512`, 10 Warm Examples)

Exact workload comparison against `ort-cpu-qwen3-4b-int4.json` (`1,511` prompt tokens, `3,984` generated tokens, `KnightsAnalytics/qwen3-4B-int4` on AMD Ryzen 9 9950X3D):

| Metric | ONNX Runtime CPU 1.31.1 | GoMLX `"go"` (Before) | GoMLX `"go"` (After Opt 1–4) | Speedup vs ORT CPU |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill (`1,511` tok)** | `5.5s` (`276.69 tok/s`) | ~`28.5 tok/s` | **`2.7s` (`565.36 tok/s`)** | **`2.04×`** |
| **Decode (`3,974` tok)** | `4m43s` (`14.00 tok/s`) | `1.62 tok/s` | **`2m48s` (`23.62 tok/s`)** | **`1.69×` (`+68.7%`)** |
| **Total Wall Time** | `4m49s` (`289.3s`) | ~`40m+` | **`2m50s` (`170.7s`)** | **`1.69×`** |
| **Decode CPUTime/tok** | `2,240 ms/tok` | `7,400 ms/tok` | **`174.7 ms/tok`** (`4.12` cores) | **`12.8×` less CPU** |
| **Teacher-Forced Parity** | reference | `100%` (short) | **`4,258 / 4,291 (99.23%)`** | — |

Final full-run CPU profile breakdown (`794.09s` total samples):
- `quantizedPanelKernel1x16Uint4F16SymContigAVX512VNNIAsm`: **`84.16%`** (`668.31s`)
- `xsync.CPUPause`: `4.43%` (`35.16s`)
- `quantizedPanelKernel6x32Uint4F16SymAVX512VNNIAsm`: `3.51%` (`27.91s`)
- `sdpaMultiHeadHalf` (total across `143,424` calls): `2.90%` (`23.06s`)
- All other transformer ops combined (`RMSNorm`, `RoPE`, `KV update`, `Add`, `Mul`, `ArgMax`, `Gather`, etc.): `< 4.5%`.

### Attempted & Discarded: L1d-Chunked Portable-SIMD Half Decode SDPA (`trySDPADecodeHalfL1Chunked`)

- Tested replacing `sdpaMultiHeadHalf` on single-token unmasked decode when `numKVHeads >= DRAMWorkers` with a `DRAMWorkers`-capped, `tileLen=64` L1d-chunked online-softmax loop calling portable-SIMD `sdpaDecodeSplitBlockSIMD`.
- Although it cut `float16ToFloat32AVX512Asm` from `2.31% → 0.96%` and `xsync.CPUPause` from `4.43% → 3.79%`, full `-n=11` decode slowed from **`23.62 → 22.97 tok/s`** (`2m48s → 2m53s`, `CPUTime/tok 174.7 → 177.2ms`) because on `kvLen = 500..1536` the KV cache is L3-resident on Ryzen 9 9950X3D (128 MiB L3), so `sdpaMultiHeadHalf`'s 8-head parallel hand-tuned AVX-512 assembly (`sdpaAVX512BlockFloat32`) outperformed 4-worker portable SIMD + online-softmax tile merges. Reverted to keep the faster path.


## 2026-12-15: 1D Depthwise `ConvGeneral` Parallelization Threshold & Chunk Sizing (PR #113 Investigation)

### Problem & Analysis

- In `internal/gobackend/ops/convgeneral_depthwise.go`, `execConv1DDepthwise` previously used a single constant `minParallelElems = 32768` for both the parallelization gate (`totalRows * C >= 32768`, where `totalRows = B * outS`) and the scheduler's minimum chunk size (`minRows = max(1, 32768 / C)`).
- Two issues with that heuristic:
  1. Reusing the gate as `minChunkSize` caused `ParallelizeChunks` to stay single-threaded at `totalRows * C == 32768` and severely under-parallelize medium/batched workloads (e.g., `8×1×6144` only spawned 2 workers; `16×192×48` capped at 5 chunks).
  2. Kernel size `K` was ignored even though compute scales linearly with `totalMACs = B * outS * C * K`.
- PR #113 proposed lowering `minParallelElems` to `512`, which caused **15–60% regressions** on small 1D depthwise shapes across AMD AVX-512, Intel AVX2, and Apple M6 NEON, and over-subscribed medium shapes in end-to-end `exec.Execute` benchmarks (e.g., `1×16×2048, K=4` regressed 43–46% on x86 when chunked down to `8192` MACs / 1 row per worker).
- Note: standard 2D depthwise convolutions (rank 4) do not hit `execConv1DDepthwise` (which requires rank 3); they currently fall through to scalar `execConvGeneric` (already parallelized at `>= 512` elements).

### Change

- Switched `execConv1DDepthwise` to Multiply-Accumulate (MAC) accounting (`rowMACs = C * K`, `totalMACs = totalRows * rowMACs`) with decoupled constants:
  - `minParallelMACs = 163840` (gate)
  - `minChunkMACs = 49152` (`minRows = max(1, minChunkMACs / max(1, rowMACs))`)
- Added `Depthwise1D` and `Depthwise2D` benchmark groups in `support/backendtest/bench_convgeneral.go`, a `1D ChannelsLast depthwise` compliance test in `support/backendtest/convgeneral.go`, and unit tests in `internal/gobackend/ops/convgeneral_depthwise_test.go`.

### Benchmark Results (`GOEXPERIMENT=simd`, `go1.27.4`)

Median of 3 runs (`BenchmarkCompliance/ConvGeneral/Depthwise1D`, `-benchtime=250ms -count=3`):

| Case (`B×S×C, K`) | MACs | Ryzen 9 9950X3D (AVX-512, 16p) | Intel i9-12900K (AVX2, 24p) | Apple M6 (NEON, 12p) |
| :--- | ---: | :--- | :--- | :--- |
| `Small:1x32x64_k4` | 8.2k | `2.22 → 2.06 µs` | `3.71 → 3.65 µs` | `1.87 → 1.90 µs` |
| `Small:1x24x96_k7` | 16.1k | `2.50 → 2.50 µs` | `5.93 → 6.04 µs` | `3.44 → 3.47 µs` |
| `Med:1x192x48_k7` | 64.5k | `8.91 → 8.89 µs` | `19.26 → 21.33 µs` | `13.60 → 13.63 µs` |
| `Med:1x312x96_k7` | 210k | `24.85 → 23.17 µs` (**+7%**) | `57.32 → 58.65 µs` | `41.13 → 35.25 µs` (**+17%**) |
| `Batched:16x192x48_k7` | 1.03M | `86.14 → 94.27 µs` (`86.0 µs` best) | `231.8 → 173.9 µs` (**+33%**) | `134.5 → 127.2 µs` (**+6%**) |
| `LLMDecodeB8:8x1x6144_k4` | 197k | `22.61 → 18.87 µs` (**+20%**) | `55.71 → 53.99 µs` (**+3%**) | `31.49 → 29.97 µs` (**+5%**) |
| `LLMPrefill:1x360x6144_k4` | 8.85M | `620.1 → 612.2 µs` (**+1.3%**) | `1.457 → 1.488 ms` | `459.8 → 442.3 µs` (**+4%**) |

### End-to-End Model Regression Checks (`linux/amd64`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd GOMLX_BACKEND=go`)

- `microsoft/resnet-50` (`-limit=512 -batch=16 -preload`): `2.833s (180.7 img/s)` → `2.837s (180.5 img/s)` (neutral)
- `google/vit-base-patch16-224` (`-limit=512 -batch=16 -preload`): `6.784s (75.5 img/s)` → `6.732s (76.1 img/s)` (neutral)
- `KnightsAnalytics/qwen3-4B-int4` (`-n=6`): Prefill `549.56 → 559.13 tok/s`, Decode `23.68 → 23.69 tok/s` (parity `1964/1983 = 99.04%`, identical)
- `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`-n=6`): Prefill `548.61 → 541.93 tok/s`, Decode `17.50 → 17.50 tok/s` (`CPUTime/tok 231.5 → 231.4ms`, parity `1545/1998 = 77.33%`, identical)
- `google/gemma-4-E2B-it` (`-n=6`): Prefill `582.68 → 563.31 tok/s`, Decode `11.53 → 11.56 tok/s` (neutral)

### 2D Depthwise Convolution SIMD Fast Path (`NHWC` + `NCHW`)

Implemented `execConv2DDepthwise` (`internal/gobackend/ops/convgeneral_depthwise2d.go`, `convgeneral_depthwise2d_simd.go`, `convgeneral_depthwise2d_simd_amd64.go`) supporting `Float32` 2D depthwise convolutions (`channelGroupCount == C`, `batchGroupCount == 1`, unit input dilations, arbitrary strides, non-negative paddings, and kernel dilations) for both `NHWC` and `NCHW`:
- `NHWC`: interior/border split per output row; specialized `3×3` interior kernel loads 9 kernel vectors once per channel chunk and sweeps `outX`; general `kH×kW` pixel kernel accumulates in `2×vLen` / `vLen` registers with `16/8/4` cascade on amd64.
- `NCHW`: register-accumulating interior loop (`outX` outer, `(ky,kx)` inner) for `strideW == 1` with `32/16/8/4` cascade on AVX-512 and `16/8/4` on AVX2 (and `8/4` portable `simd` on ARM64 NEON), tap-vectorized fallback for narrow feature maps (`outW = 7`), and bounds-split strided path for `strideW > 1`.
- Parallelized with the same MAC-based split (`minParallelMACs = 163840`, `minChunkMACs = 49152`) over `B * outH` (`NHWC`) and `B * C * outH` (`NCHW`).

Micro-benchmarks (`BenchmarkCompliance/ConvGeneral/Depthwise2D`, median of 3 runs, `GOEXPERIMENT=simd`, scalar `execConvGeneric` → SIMD `execConv2DDepthwise`):

| Case (`B×...`, `k`) | Ryzen 9 9950X3D (AVX-512) | Intel i9-12900K (AVX2) | Apple M6 (NEON) |
| :--- | :--- | :--- | :--- |
| `MobileNetV2_NHWC:1x56x56x144_k3x3` | `1.44 ms → 157.8 µs` (**9.1×**, `51.5 GFlops/s`) | `2.18 ms → 324.3 µs` (**6.7×**, `25.1 GFlops/s`) | `2.48 ms → 225.2 µs` (**11.0×**, `36.1 GFlops/s`) |
| `MobileNetV2_NCHW:1x144x56x56_k3x3` | `1.50 ms → 213.3 µs` (**7.0×**, `38.1 GFlops/s`) | `2.19 ms → 602.0 µs` (**3.6×**, `13.5 GFlops/s`) | `2.62 ms → 375.6 µs` (**7.0×**, `21.6 GFlops/s`) |
| `ConvNeXt_NHWC:1x56x56x96_k7x7` | `3.57 ms → 261.3 µs` (**13.7×**, `112.9 GFlops/s`) | `6.01 ms → 604.0 µs` (**10.0×**, `48.9 GFlops/s`) | `7.87 ms → 953.7 µs` (**8.3×**, `30.9 GFlops/s`) |
| `ConvNeXt_NCHW:1x96x56x56_k7x7` | `3.54 ms → 343.0 µs` (**10.3×**, `86.0 GFlops/s`) | `6.02 ms → 569.3 µs` (**10.6×**, `51.8 GFlops/s`) | `6.11 ms → 738.5 µs` (**8.3×**, `40.0 GFlops/s`) |
| `PPHGNet_NHWC:1x48x48x256_k5x5` | `3.95 ms → 363.4 µs` (**10.9×**, `81.2 GFlops/s`) | `6.65 ms → 751.2 µs` (**8.9×**, `39.3 GFlops/s`) | `6.79 ms → 1.00 ms` (**6.8×**, `29.4 GFlops/s`) |
| `PPHGNet_NHWC:1x24x24x512_k5x5` | `2.08 ms → 215.1 µs` (**9.7×**, `68.6 GFlops/s`) | `3.42 ms → 475.1 µs` (**7.2×**, `31.0 GFlops/s`) | `4.70 ms → 687.7 µs` (**6.8×**, `21.4 GFlops/s`) |

End-to-end Hugging Face ONNX 2D depthwise image classification models (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd GOMLX_BACKEND=go`):

- `Xenova/convnext-tiny-224` (`7×7` depthwise, `NCHW`): `18.015s (28.4 img/s)` → **`8.519s (60.1 img/s)`** (**`2.11×`**)
- `onnx-community/mobilenetv3_small_100.lamb_in1k` (`3×3`/`5×5` depthwise, `NCHW`): `2.457s (208.4 img/s)` → **`1.697s (301.7 img/s)`** (**`1.45×`**)
- `onnx-community/mobilenet_v2_1.0_224` (`3×3` depthwise, `NCHW`): `9.275s (55.2 img/s)` → **`6.844s (74.8 img/s)`** (**`1.36×`**)
- `PaddlePaddle/PP-OCRv6_small_det_onnx` (`3×3`/`5×5` depthwise, `NCHW`): `14.704s (34.8 img/s)` → **`12.032s (42.6 img/s)`** (**`1.22×`**)
- `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` (`3×3`/`5×5` depthwise, `NCHW`): `4.966s (103.1 img/s)` → **`4.328s (118.3 img/s)`** (**`1.15×`**)
- `bwbrook/tasmania-mewc-hgnetv2-b4` (PPHGNetV2-B4, `5×5` depthwise, `NCHW`, `288×288`): `2m12.531s (3.9 img/s)` → **`2m8.461s (4.0 img/s)`** (**`+3.2%`**, remaining ~95% is standard `NCHW` conv)


### Standard & Grouped `NCHW` (`ChannelsFirst`) `ConvGeneral` Fast Path (`im2col` + SIMD/SME GEMM)

Implemented `execConvNCHW` (`internal/gobackend/ops/convgeneral_nchw.go`) supporting `Float32` 1D (`NCW`) and 2D (`NCHW`) standard and grouped convolutions (`batchGroupCount == 1`, `!hasInputDilations`, non-negative padding, arbitrary strides and kernel dilations; declines 2D depthwise so `execConv2DDepthwise` handles it directly):
- **Zero-copy `1×1` pointwise fast path**: directly invokes `matmul.ExecuteWithEpilogue` (`LayoutNonTransposed`: `[outCPerGroup, inCPerGroup] @ [inCPerGroup, outHW] → [outCPerGroup, outHW]`) per `(batch, group)` with zero scratch allocation or transposition.
- **General `kH×kW` fast path**: parallel `im2colNCHWFloat32` (contiguous `copy` per row when `strideW == 1`, strided gather otherwise) followed by `matmul.ExecuteWithEpilogue`, automatically leveraging AVX-512, AVX2, ARM64 NEON, and Apple Silicon SME matmul kernels.

Micro-benchmarks (`BenchmarkCompliance/ConvGeneral/Standard2D_NCHW`, median of 3 runs, `GOEXPERIMENT=simd`):

| Case | AMD Ryzen 9 9950X3D (AVX-512, 16p) | Intel i9-12900K (AVX2, 24p) | Apple M6 (NEON/SME, 12p) |
| :--- | :--- | :--- | :--- |
| `Pointwise1x1:16x144x56x56_k24x144` | `1.85 ms` (`187.6 GFlops/s`) | `1.85 ms` (`187.6 GFlops/s`) | `2.15 ms` (`161.6 GFlops/s`) |
| `Conv3x3:16x128x72x72_k128x128` | `37.80 ms` (`647.2 GFlops/s`) | `76.20 ms` (`321.0 GFlops/s`) | `39.60 ms` (`617.8 GFlops/s`; `24.9 ms` / `984 GFlops/s` peak) |
| `Stem4x4_S4:16x3x224x224_k96x3` | `2.60 ms` (`177.7 GFlops/s`) | `3.80 ms` (`121.6 GFlops/s`) | `1.59 ms` (`290.1 GFlops/s`) |

End-to-end Hugging Face ONNX vision models (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd GOMLX_BACKEND=go`, Baseline → +2D Depthwise → +`NCHW` Standard Conv):

| Model | Baseline | +2D Depthwise | +`NCHW` Standard Conv | Total Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `2m12.5s` (`3.9 img/s`) | `2m8.5s` (`4.0 img/s`) | **`9.53s` (`53.7 img/s`)** | **13.9×** |
| `onnx-community/mobilenet_v2_1.0_224` (`224×224`) | `9.28s` (`55.2 img/s`) | `6.84s` (`74.8 img/s`) | **`1.85s` (`276.8 img/s`)** | **5.01×** |
| `Xenova/convnext-tiny-224` (`224×224`) | `18.02s` (`28.4 img/s`) | `8.52s` (`60.1 img/s`) | **`3.79s` (`135.2 img/s`)** | **4.76×** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` (`224×224`) | `14.70s` (`34.8 img/s`) | `12.03s` (`42.6 img/s`) | **`3.39s` (`151.2 img/s`)** | **4.34×** |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `4.97s` (`103.1 img/s`) | `4.33s` (`118.3 img/s`) | **`1.26s` (`407.2 img/s`)** | **3.95×** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `2.46s` (`208.4 img/s`) | `1.70s` (`301.7 img/s`) | **`0.75s` (`682.1 img/s`)** | **3.27×** |


### MobileNetV3-Small (`NCHW`) Deep Optimization: Batch-Parallel `1×1`/Small-`K` Convs, Padded/Deinterleaved `NCHW` Depthwise SIMD, and `HardSwish` Fusion

#### Problem & Profiling Diagnosis

Following the initial `NCHW` fast path, `onnx-community/mobilenetv3_small_100.lamb_in1k` (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D AVX-512, 16p) ran in `728ms` (`703.0 img/s`, `22.76ms/batch`; `705.5 img/s` over `-repeat=5`) vs `onnx:cpu` (`ONNX Runtime v1.32.0`) at `586ms` (`873.6 img/s`; `1,003.6 img/s` steady-state over `-repeat=5`).

Deterministic per-op profiling (`compute/profile`) and Go CPU `pprof` revealed four root causes:
1. **All 41 pointwise `1×1` convs ran 100% single-threaded (`8.74ms` wall, 38.5% of total time; `xsync.CPUPause` was 22.1% of CPU samples)**: `execConvNCHW` looped sequentially `for b := range B` calling `matmul.ExecuteWithEpilogue(..., batchSize=1, ...)`. Every pointwise layer in MobileNetV3-Small has per-image `M*N*K < SmallMatMulSizeThreshold` (`4M`), routing to `avx512SmallFloat32Parallel`, which only parallelized across `batchSize` (leaving 15/16 cores idle). In addition, the 19 `1×1` spatial Squeeze-and-Excite / head convs (`outHW == 1`) executed `B` sequential `N=1` GEMVs instead of a single `[B, inC] @ [outC, inC]^T` transposed GEMM.
2. **Unfused `HardSwish` in `onnx-gomlx` (`~6.3ms` elementwise traffic, `460 MiB/batch` intermediates)**: PyTorch opset-12 ONNX exports represent `HardSwish(x)` as `Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5))` (19 occurrences). Because `activation.HardSigmoidWith` only emits `FusedActivation(ActivationHardSigmoid)` for `alpha=0.2, beta=0.5`, each `HardSwish` expanded into 5 separate ops (`Mul`, `Add`, `Max`, `Min`, `Mul`) instead of the existing AVX-512/AVX2/NEON `FusedActivation(ActivationHardSwish)` kernel.
3. **`NCHW` 2D depthwise convs burned `71.6ms` CPU (`5.00ms` wall) for 119M MACs (`33.9%` of CPU samples)**: `strideW > 1` ran pure scalar (`conv2DDepthwiseNCHWRowStridedScalar`, 10.5% CPU); narrow feature maps (`7×7` and `14×14` with `5×5` kernels) missed AVX-512 completely, hitting scalar border loops (`6.6%` CPU) and 25× read-modify-write `conv2DDepthwiseNCHWRowStride1NarrowAVX2` (`7.3%` CPU).
4. **Stem `3×3` `stride=2` conv (`[16, 3, 224, 224] → [16, 16, 112, 112]`) took `2.19ms` wall / `28.4ms` CPU**: `execConvNCHW` ran `2*B = 32` sequential scheduler waves, scalar `strideW=2` `im2col` (`10.1ms` CPU), and re-packed the `21.6 MiB` `colBuf` + `1.7 KiB` kernel inside `avx512LargeFloat32` (`13.3ms` packing + atomic contention vs `5.8ms` FMA).

#### Changes

1. **Batch-parallel `execConvNCHW` + `SingleThreaded` matmul + SIMD strided `im2col`** (`compute/internal/gobackend/dot/dot.go`, `dot/matmul/{nosimd,avx512,avx2,neon}/*`, `ops/convgeneral_nchw.go`, `ops/convgeneral_nchw_simd_amd64.go`):
   - Added `dot.NodeData.SingleThreaded` (honored across `avx512`, `avx2`, `neon`, and `nosimd` routers/large kernels) so outer batch/group loops can run per-item matmul synchronously without nested `fanOut`.
   - Added single-batch LHS-row (`M`) splitting in `avx512/small.go` and `avx2/small.go` (matching `neon/small.go`), plus target-parallel small fallback inside `LargeMulti` across `avx512`/`avx2`/`neon`.
   - In `execConvNCHW`:
     - **`1×1` spatial (`outHW == 1 && groups == 1`)**: single zero-copy `LayoutTransposed` GEMM (`input[B, inC] @ kernel[outC, inC]^T`).
     - **Small per-item `1×1` pointwise (`perItemFlops < SmallMatMulSizeThreshold`)**: parallelize directly across `B * groups` with `SingleThreaded: true` (zero-packing `Small` SIMD/asm kernel). Note: routing these small `N=49`/`N=196` convs through `ExecuteMultiRHSWithEpilogue` (`LargeMulti`) was also tested and ran `3.13ms` wall / `31.5ms` CPU due to `sharedRHSPanels` packing and allocation overhead, vs **`2.16ms` wall / `16.7ms` CPU** with batch-parallel unpacked `Small` GEMM; large per-item `1×1` convs (`perItemFlops >= SmallMatMulSizeThreshold`, e.g. `16×144×56×56 → 24`) use `ExecuteMultiRHSWithEpilogue` to share packed LHS weights across the batch.
     - **Small-`K` batched general convs (`B*groups >= 2 && K <= 64`)**: single `ParallelizeChunks(B*groups, 1)` wave with L2-resident row-tiled `im2col` (`<= 256 KiB`) + `SingleThreaded` unpacked `Small` GEMM.
     - **SIMD `im2col` for `strideW == 2` and `strideW == 4`** (`convgeneral_nchw_simd_amd64.go`): AVX-512 `ConcatPermute` (`VPERMI2PS`) and AVX2 `ConcatPermuteScalarsGrouped`+`Permute` (`VSHUFPS`+`VPERMPS`).
2. **`HardSwish` and `Swish` ONNX fusion** (`onnx-gomlx/internal/onnxgomlx/fusion/activation.go`, `activation_test.go`):
   - Added `detectActivationFusionCandidates` (`Score = 10.0`, below `DenseActivation`'s `50.0`) fusing `Mul(x, HardSigmoid(x, alpha=1/6, beta=0.5))` → `activation.HardSwish(x)` and `Mul(x, Sigmoid(x))` → `activation.Swish(x)` (both input orders, guarded against multi-consumer or graph-output gates). Reduces MobileNetV3-Small compiled nodes from `365 → 289` and intermediate output traffic by `41%` (`4.6 → 2.7 GiB` per 10 batches).
3. **Horizontally-padded plane + deinterleaved `strideW == 2` `NCHW` 2D depthwise SIMD** (`ops/convgeneral_depthwise2d.go`, `ops/convgeneral_depthwise2d_nchw_amd64.go`, `ops/convgeneral_depthwise2d_nchw_simd.go`):
   - Parallelizes across `B * C` planes with kernel taps hoisted once per plane and a stack-allocated (`[4608]float32`, pooled fallback up to 256 KiB) horizontally zero-padded plane (`+16` guard), eliminating all scalar border and tail loops via `StorePart` (`Float32x8` for `outW <= 8`, `Float32x16` for `8 < outW <= 16`, `32/16/StorePart` for wider rows; AVX2 `16/8/StorePart` and portable `simd` for ARM64 NEON).
   - For `strideW == 2`, pads and deinterleaves each input row **once** into contiguous `evenPlane` and `oddPlane` (AVX-512 `VPERMI2PS` / AVX2 `VSHUFPS+VPERMPS`), turning strided depthwise conv into full-width unit-stride SIMD.
   - **Threshold tuning note**: enabling plane-padding unconditionally for `strideW == 1` regressed memory-bound `MobileNetV2_NCHW:1x144x56x56_k3x3` (`213 → 322 µs`) due to copying the full `56×56` plane for only 2 border pixels. Restricting `strideW == 1` plane-padding to `outW <= 32 || kW >= 7` preserved zero-copy `202 µs` on `56×56 k=3×3` while improving `ConvNeXt_NCHW:1x96x56x56_k7x7` (`343 → 313 µs`, `+9.7%`).

#### Micro-Benchmarks (`AMD Ryzen 9 9950X3D`, `GOEXPERIMENT=simd`, median of 3 runs)

| Benchmark (`BenchmarkCompliance/ConvGeneral/...`) | Before | After | Speedup |
| :--- | :--- | :--- | :--- |
| `Standard2D_NCHW/Pointwise1x1:16x144x56x56_k24x144` | `1.85 ms` (`187.6 GFlops/s`) | **`814.5 µs` (`425.8 GFlops/s`; `708 µs` / `490 GFlops/s` peak)** | **2.27×** |
| `Standard2D_NCHW/Stem4x4_S4:16x3x224x224_k96x3` | `2.60 ms` (`177.7 GFlops/s`) | **`1.40 ms` (`329.6 GFlops/s`)** | **1.86×** |
| `Standard2D_NCHW/Conv3x3:16x128x72x72_k128x128` | `37.80 ms` (`647.2 GFlops/s`) | **`38.60 ms` (`633.4 GFlops/s`)** | neutral |
| `Standard2D_NCHW/Pointwise1x1_Small:16x96x7x7_k576x96` | — *(was `~600 µs` in model)* | **`136.6 µs` (`634.8 GFlops/s`)** | **~4.4×** |
| `Standard2D_NCHW/Stem3x3_S2:16x3x224x224_k16x3` | — *(was `~2.2 ms` in model)* | **`913.9 µs` (`189.7 GFlops/s`)** | **~2.4×** |
| `Depthwise2D/MobileNetV2_NCHW:1x144x56x56_k3x3` | `213.3 µs` (`38.1 GFlops/s`) | **`202.0 µs` (`40.3 GFlops/s`)** | **+5.6%** |
| `Depthwise2D/ConvNeXt_NCHW:1x96x56x56_k7x7` | `343.0 µs` (`86.0 GFlops/s`) | **`312.8 µs` (`94.3 GFlops/s`)** | **+9.7%** |
| `Depthwise2D/MobileNetV3_NCHW:16x576x7x7_k5x5` | — *(was `~637 µs` in model)* | **`401.3 µs` (`56.3 GFlops/s`)** | **~1.6×** |
| `Depthwise2D/MobileNetV3_NCHW:16x240x14x14_k5x5` | — *(was `~586 µs` in model)* | **`405.6 µs` (`92.8 GFlops/s`)** | **~1.4×** |
| `Depthwise2D/MobileNetV3_NCHW:16x72x56x56_k3x3_s2` | — *(was `~602 µs` in model)* | **`339.4 µs` (`47.9 GFlops/s`)** | **~1.8×** |

#### End-to-End MobileNetV3-Small Comparison (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D)

| Backend / Stage | `-repeat=1` (512 imgs) | `-repeat=5` (2,560 imgs) | Mean / p50 per batch (`-repeat=5`) | vs `onnx:cpu` |
| :--- | :--- | :--- | :--- | :--- |
| `go` (AVX-512, Before) | `728ms` (`703.0 img/s`) | `3.628s` (`705.5 img/s`) | `22.68ms / 22.58ms` | `0.70×` |
| `go` (AVX-512, +`NCHW` Conv Opt) | — | `2.434s` (`1,051.7 img/s`) | `15.21ms / 15.22ms` | `1.05×` |
| `go` (AVX-512, +`HardSwish` Fusion) | — | `1.846s` (`1,387.1 img/s`) | `11.54ms / 11.41ms` | `1.09×` |
| **`go` (AVX-512, +`NCHW` Depthwise SIMD)** | **`278ms` (`1,843.6 img/s`)** | **`1.309s` (`1,955.5 img/s`)** | **`8.18ms / 8.30ms`** | **`1.53×` (`1.77×` on `-repeat=1`)** |
| `go` (AVX2, `GOMLX_GO_SIMD_AVX512=0`) | `346ms` (`1,478.9 img/s`) | — | `10.82ms / 10.77ms` (`-repeat=1`) | `1.42×` (`-repeat=1`) |
| `onnx:cpu` (`ONNX Runtime v1.32.0`, Before) | `586ms` (`873.6 img/s`) | `2.551s` (`1,003.6 img/s`) | `15.94ms / 15.30ms` | `1.00×` |
| `onnx:cpu` (`ONNX Runtime v1.32.0`, After `HardSwish` Fusion) | `491ms` (`1,043.2 img/s`) | `2.006s` (`1,276.1 img/s`) | `12.54ms / 11.63ms` | `1.00×` |

Parity check (`-test_backend=onnx:cpu`): `16/16` ArgMax matches, `max |logit diff| = 1.53e-05`.

#### End-to-End Related ONNX Vision Models (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd GOMLX_BACKEND=go`)

| Model | Before (this step) | After | Step Speedup | Cumulative vs Original Baseline |
| :--- | ---: | ---: | ---: | ---: |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `728ms` (`703.0 img/s`) | **`278ms` (`1,843.6 img/s`)** | **2.62×** | **8.85×** (`208.4 → 1,843.6 img/s`) |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `1.26s` (`407.2 img/s`) | **`617ms` (`829.2 img/s`)** | **2.04×** | **8.04×** (`103.1 → 829.2 img/s`) |
| `onnx-community/mobilenet_v2_1.0_224` | `1.85s` (`276.8 img/s`) | **`1.45s` (`353.0 img/s`)** | **1.28×** | **6.39×** (`55.2 → 353.0 img/s`) |
| `Xenova/convnext-tiny-224` | `3.79s` (`135.2 img/s`) | **`3.20s` (`159.9 img/s`)** | **1.18×** | **5.63×** (`28.4 → 159.9 img/s`) |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `3.39s` (`151.2 img/s`) | **`2.96s` (`172.8 img/s`)** | **1.14×** | **4.96×** (`34.8 → 172.8 img/s`) |


### Multi-Model ONNX Vision (`NCHW`) Optimization: Winograd `F(2×2, 3×3)`, L2-Tiled `im2col`, `NCHW` `ConvTranspose`, `ReduceWindow` SIMD, 2D `Pad`, Native `Clamp`, and Standalone `GELU` Fusion

#### Problem & Profiling Diagnosis

Following the MobileNetV3-Small pass, profiling four additional ONNX vision architectures (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D AVX-512, 16p) vs `onnx:cpu` (`ONNX Runtime v1.32.0`) revealed distinct bottlenecks across architectures:
- **`bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`)** (`9.139s` / `56.0 img/s` vs `onnx:cpu` `4.911s` / `104.2 img/s`):
  1. Scalar N-D `ReduceWindow(Max, 2×2, s=1)` on `[16, 32, 145, 145]` took `27.57ms/batch` (9.4% of the model); single-threaded `DynamicPad` took `4.58ms/batch`.
  2. Eleven `3×3 s=1` convolutions (`[16, 48, 72, 72]` and `[16, 96, 36, 36]`) burned `95.4ms/batch` through `im2col` + `PackRHS` (`~38%` of CPU in packing/copying).
  3. Strided/non-`1×1` `K > 64` convs (`3×3 s=2 K=576`, `2×2 s=1 K=128`) ran `2*B = 32` sequential barriers with multi-MiB DRAM `colBuf` + `PackRHS`.
  4. Multi-RHS `1×1` pointwise convs (`[16, 336, 72, 72] → [16, 64, 72, 72]`, `80.6ms` total across 40 `1×1` ops) allocated cold DRAM `sharedRHSPanels` even when workers owned disjoint targets/columns.
- **`onnx-community/mobilenetv4_conv_small.e2400_r224_in1k`** (`638ms` / `802.4 img/s` vs `onnx:cpu` `412ms` / `1,241.5 img/s`):
  - Two `3×3 s=2` convolutions with `K = 288 > 64` (`[16, 32, 112, 112] → [16, 32, 56, 56]` at `4.37ms` and `[16, 32, 56, 56] → [16, 96, 28, 28]` at `1.97ms`) accounted for `35.2%` of total inference time due to sequential batch barriers and full-image `im2col` + `PackRHS`.
- **`PaddlePaddle/PP-OCRv6_small_det_onnx`** (`2.974s` / `172.1 img/s` vs `onnx:cpu` `5.055s` / `101.3 img/s`):
  - `ReduceWindow(Max, 2×2, s=1, asym pad)` took `11.93ms/batch`; two `ConvTranspose` (`inputDilations=[2, 2]`) ops fell back to scalar `ExecConvGeneral` (`5.96ms/batch`); 13 standalone decomposed `GELU` patterns ran as 5 separate ops (`~6ms/batch`); `3×3` convs spent `14.1%` CPU in `PackRHS`.
- **`onnx-community/mobilenet_v2_1.0_224`** (`1.453s` / `352.3 img/s` vs `onnx:cpu` `1.781s` / `287.5 img/s`):
  - 35 `Clip(0, 6)` (`ReLU6`) ops emitted separate `Max` + `Min` nodes (`9.4ms/batch`, 22.1% of the model), and `gobackend`'s `Clamp` itself decomposed into two ops (`f.Max` + `f.Min`).

#### Changes

1. **ChannelsFirst (`NCW`/`NCHW`) `Float32` `ReduceWindow` SIMD & parallel 2D zero-fill `Pad`/`DynamicPad`** (`ops/reducewindow.go`, `ops/reducewindow_nchw.go`, `ops/reducewindow_nchw_simd_amd64.go`, `ops/reducewindow_nchw_simd.go`, `ops/pad.go`):
   - Added parallel `NCW`/`NCHW` `Float32` pooling (`Max`, `Min`, `Sum`) with NaN-preserving (`a.IfElse(a.IsNaN(), ...)`) AVX-512 (`16`-wide) and AVX2 (`8`-wide) kernels for `strideW == 1` and `strideW == 2` (`VPERMI2PS` / `VSHUFPS+VPERMPS`) plus portable `simd` (`strideW == 1`, ARM64 NEON). Cut HGNetV2-B4 `ReduceWindow` from `27.57ms → 1.48ms` (**18.6×**).
   - Added parallel zero-fill 2D spatial `Pad`/`DynamicPad` fast path skipping clears on overwritten interior bytes (`DynamicPad` `4.58ms → 2.28ms`, **2.0×**).
2. **Native single-pass SIMD `OpTypeClamp`, ONNX `Clip` → `Clamp`, and standalone decomposed `GELU` fusion** (`capabilities.go`, `ops/clamp.go`, `ops/clamp_simd.go`; `onnx-gomlx/internal/onnxgomlx/ops/clip.go`, `fusion/activation.go`):
   - Enabled `compute.OpTypeClamp: true` in `gobackend` with a native single-pass executor supporting in-place buffer reuse and portable 4×-unrolled SIMD (`Float32`, `Float64`) for scalar/elementwise bounds.
   - Updated ONNX `Clip` (both opset < 11 attributes and opset >= 11 tensor bounds) to emit `graph.Clamp` when both bounds are present.
   - Extended `onnx-gomlx` `detectActivationFusionCandidates` (`Score = 10.0`, below `DenseActivation`'s `50.0`) to fuse standalone decomposed exact `GELU` anchored on `Erf` across all 3 multiplication orders while permitting external consumers (e.g. residual skip connections) on `x`.
3. **Winograd `F(2×2, 3×3)` for `NCHW` `Float32` `3×3` `stride=1` `dil=1` `groups=1` convolutions** (`ops/convgeneral_nchw_winograd.go`, `ops/convgeneral_nchw_winograd_simd_amd64.go`, `ops/convgeneral_nchw.go`):
   - Gated for `inC >= 16 && outC >= 16 && outH >= 6 && outW >= 6` (`2.25×` fewer GEMM FLOPs and zero `im2col`).
   - Transforms filters `U = G g G^T` once, chunks images (or tile-rows for very large single images) to keep `V + M <= 16 MiB` L3-resident, vectorizes input `B^T d B` and output `A^T M A` transforms 16-wide (AVX-512) / 8-wide (AVX2) including stack-padded border tile-rows, and runs the 16 GEMMs via `SingleThreaded` per-point parallelization when `16 % effPar == 0` (or `batchSize = 16` batched GEMM otherwise).
   - Cut `Conv3x3:16x128x72x72_k128x128` from `38.60ms → 17.30ms` (`1,410 GFlops/s` effective, **2.23×**) and HGNetV2-B4's 11 `3×3 s=1` layers from `95.4ms → 40.4ms`.
4. **Unified L2-tiled `(bg, tileY)` parallel `im2col` + `SingleThreaded` GEMM, `NCHW` `ConvTranspose`, and `LargeMulti` `sharedRHSPanels` / L2 `1×1` dispatch** (`ops/convgeneral_nchw.go`, `ops/convgeneral_nchw_transpose.go`, `dot/matmul/{avx512,avx2}/large.go`):
   - Generalized `execConvNCHW` L2-tiled parallel `im2col` + `SingleThreaded` GEMM across `(bg, yTile)` strips whenever kernel size `outCPerGroup * K <= 512 KiB` (`131072` floats), eliminating `2*B` barriers and keeping `im2col → PackRHS → FMA` inside private L2.
   - **Threshold tuning note**: lowering the tiny-`K` `Small`-GEMM tile cap from `K <= 64` to `K <= 32` regressed `Stem4x4_S4:16x3x224x224_k96x3` (`K=48`) from `1.40ms → 1.70ms`; setting the cap to `K <= 48` restored `1.30ms` (`353.8 GFlops/s`) while allowing `K >= 64` (e.g. HGNetV2 `2×2` `K=64/128`, MobileNetV4 `3×3 s=2` `K=288`, HGNetV2 `3×3 s=2` `K=576`) to use 512 KiB L2 tiles (`4.37ms → 0.85ms`, `17.1ms → 3.0ms`).
   - Added `execConvNCHWInputDilated` (`convgeneral_nchw_transpose.go`) for `hasInputDilations` (`ConvTranspose` with unit strides/kernel dilations) via dense GEMM on non-zero input pixels + `col2im` scatter-add, avoiding `(inDilH * inDilW)×` zero multiplications and replacing scalar `ExecConvGeneral`.
   - Fixed `avx512` and `avx2` `Large`/`LargeMulti` to skip allocating `sharedRHSPanels` when no work item splits `M` and each work item fits in one `M` sub-chunk, and routed well-balanced (`totalBG % effPar == 0 || totalBG >= 2*effPar`) `1×1` pointwise convs with L2-resident kernels (`<= 1 MiB`) to batch-parallel `SingleThreaded` GEMM (`Pointwise1x1:16x144x56x56_k24x144`: `814.5 µs → 494.4 µs`, `701.5 GFlops/s`; HGNetV2-B4 `5.94s → 5.28s`; MobileNetV2 `1.30s → 1.14s`).

#### Micro-Benchmarks (`AMD Ryzen 9 9950X3D`, `GOEXPERIMENT=simd`, median of 3 runs)

| Benchmark (`BenchmarkCompliance/ConvGeneral/Standard2D_NCHW/...`) | Before (Phase 1) | After (Phase 2) | Phase 2 Speedup |
| :--- | :--- | :--- | :--- |
| `Pointwise1x1:16x144x56x56_k24x144` | `814.5 µs` (`425.8 GFlops/s`) | **`494.4 µs` (`701.5 GFlops/s`)** | **1.65×** |
| `Conv3x3:16x128x72x72_k128x128` | `38.60 ms` (`633.4 GFlops/s`) | **`17.30 ms` (`1,410 GFlops/s`)** | **2.23×** |
| `Stem4x4_S4:16x3x224x224_k96x3` | `1.40 ms` (`329.6 GFlops/s`) | **`1.30 ms` (`353.8 GFlops/s`)** | **1.08×** |
| `Pointwise1x1_Small:16x96x7x7_k576x96` | `136.6 µs` (`634.8 GFlops/s`) | **`157.0 µs` (`552.4 GFlops/s`)** | ~neutral |
| `Stem3x3_S2:16x3x224x224_k16x3` | `913.9 µs` (`189.7 GFlops/s`) | **`947.8 µs` (`183.0 GFlops/s`)** | ~neutral |

#### End-to-End ONNX Vision Models (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd`)

| Model | `go` Before Phase 2 | `go` After Phase 2 | Phase 2 Speedup | `onnx:cpu` (ORT v1.32.0) | `go` vs `onnx:cpu` | Cumulative vs Original Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `2.974s` (`172.1 img/s`) | **`1.413s` (`362.3 img/s`)** | **2.10×** | `4.903s` (`104.4 img/s`) | **`3.47×` faster** | **10.4×** (`34.8 → 362.3 img/s`) |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `9.139s` (`56.0 img/s`) | **`5.277s` (`97.0 img/s`)** | **1.73×** | `4.756s` (`107.6 img/s`) | **`0.90×`** | **24.9×** (`3.9 → 97.0 img/s`) |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `638ms` (`802.4 img/s`) | **`454ms` (`1,128.2 img/s`)** | **1.41×** | `408ms` (`1,255.9 img/s`) | **`0.90×`** | **10.9×** (`103.1 → 1,128.2 img/s`) |
| `onnx-community/mobilenet_v2_1.0_224` | `1.453s` (`352.3 img/s`) | **`1.137s` (`450.3 img/s`)** | **1.28×** | `1.748s` (`292.9 img/s`) | **`1.54×` faster** | **8.16×** (`55.2 → 450.3 img/s`) |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `278ms` (`1,843.6 img/s`) | **`296ms` (`1,730.4 img/s`)** | ~neutral | `491ms` (`1,043.2 img/s`) | **`1.66×` faster** | **8.30×** (`208.4 → 1,730.4 img/s`) |
| `Xenova/convnext-tiny-224` | `3.20s` (`159.9 img/s`) | **`3.127s` (`163.7 img/s`)** | **+2.4%** | — | — | **5.76×** (`28.4 → 163.7 img/s`) |

Parity checks (`-test_backend=onnx:cpu`, batch=16): `16/16` ArgMax matches on all 5 checked models (`max |logit diff|`: MobileNetV2 `1.53e-5`, MobileNetV4-Small `3.43e-5`, PP-OCRv6 `1.01e-3`, HGNetV2-B4 `4.50e-6`, MobileNetV3-Small `1.53e-5`).


### Phase 3: Shared `matmul.Epilogue` Extension, Compile-Time `ConvGeneral` Post-Op Fusion, and Parallel Single-Axis `Gather`

#### Problem & Diagnosis

Updating `compute-onnx` (`onnx:cpu`, ORT v1.32.0) to match native ONNX Runtime execution raised the baseline targets substantially (`MobileNetV3-Small` `278ms`, `MobileNetV4-Small` `252ms`, `MobileNetV2` `501ms`, `PP-OCRv6` `1.233s`, `HGNetV2-B4` `2.708s`, `ConvNeXt-Tiny` `4.418s`), because ORT fuses `Conv + Bias + Activation` on-the-fly (`ConvAddFusion` + `ConvActivationFusion` + `NchwcTransformer`).
In `gobackend`, per-op profiles showed:
1. **Unfused `Conv + Bias + Residual + Activation/Clamp`**: `Add` + `FusedActivation`/`Clamp` accounted for `26.8%` (`3.56ms/batch`) of MobileNetV4-Small, `11.3%` (`18.4ms/batch`) of HGNetV2-B4, and ~35 `ReLU6` (`Clamp(0, 6)`) + bias passes in MobileNetV2.
2. **Single-threaded non-leading-axis `Gather`**: in `PP-OCRv6_small_det_onnx`, nearest-neighbor `Resize` emits single-axis `Gather` ops along `H`/`W` (`[16, 96, 56, 56]`, `[16, 24, 56, 56]`), which ran `1.0×` in `execGatherGeneric` for `36.7ms/batch` (`50.3%` of total execution time!).

#### Changes

1. **Extended shared `matmul.Epilogue[T]`** (`internal/gobackend/dot/matmul/epilogue.go`, `epilogue_simd.go`, `matmul.go`):
   - Added `RowBias []T` (per-row scalar bias for `NCHW` output channels), `Residual []T` (same-layout elementwise residual add before activation), `ActivationType`, and scalar `Clamp` (`HasClamp`/`ClampMin`/`ClampMax`, e.g. `ReLU6`) directly to `matmul.Epilogue[T]` so `FusedDense` and `ConvGeneral` share one epilogue and one `activations.GetForConfig` kernel registry with zero activation duplication.
   - Added portable 4×-unrolled SIMD single-pass `ApplyRowPostOpFloat32` (`epilogue_simd.go`, compiling to AVX-512, AVX2, and ARM64 NEON) fusing copy/in-place `RowBias + Residual + Relu/Clamp` in one register pass, and made `ExecuteWithEpilogue`'s `Small` fallback respect `nodeData.SingleThreaded`.
2. **Compile-time `ConvGeneral` post-op fusion pass (`fuseConvPostOps`)** (`internal/gobackend/executable.go`, `ops/convgeneral*.go`, `gobackend/conv_postop_fusion_test.go`):
   - Added `ConvPostOpFusionTarget` on `convNode` (opting in `NCW`/`NCHW` `Float32` convs with `batchGroupCount == 1`) and `fe.fuseConvPostOps()` forward-folding single-consumer `ConvGeneral → [Add(bias)] → [Add(residual)] → [FusedActivation | Clamp(scalarMin, ·, scalarMax)]` chains into the final node (preserving topological order, merging profiling annotations, preserving `Recompute`/`EqualNodeData` invariants, and guarding against multi-consumer/output intermediates).
   - Wired inline L1/L2 epilogue execution across all `NCHW` fast paths (`1×1` spatial, batch-parallel `1×1`, Multi-RHS `1×1`, Winograd `3×3`, L2-tiled `(bg, yTile)` `im2col` fused directly into the tile copy, `ConvTranspose`, 2D depthwise, and `ExecConvGeneral` fallback).
3. **Parallel single-axis `Gather` fast path** (`internal/gobackend/ops/gather_axis.go`, `ops/gather.go`):
   - Added `tryExecGatherSingleAxis` handling single-axis `Gather` (`numpy.take` / ONNX `Gather` / nearest-neighbor `Resize`), clamping indices once and parallelizing across outer slices (with a tight 4-byte `uint32` loop for trailing-axis `Float32`/`Int32` gathers). Cut PP-OCRv6 from `1.802s → 1.055s` (`36.7ms` single-threaded `Gather` → `~1.5ms`).

#### End-to-End Vision Models vs Updated `onnx:cpu` (`-limit=512 -batch=16 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd`)

| Model | `go` Before Phase 3 | `go` After Phase 3 | Phase 3 Speedup | Updated `onnx:cpu` (ORT v1.32.0) | `go` vs `onnx:cpu` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `296ms` (`1,730 img/s`) | **`224ms` (`2,281 img/s`)** | **1.32×** | `278ms` (`1,844 img/s`) | **`1.24×` faster** |
| `Xenova/convnext-tiny-224` | `3.127s` (`163.7 img/s`) | **`2.963s` (`172.8 img/s`)** | **1.06×** | `4.418s` (`115.9 img/s`) | **`1.49×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `1.413s` (`362.3 img/s`) | **`1.055s` (`485.4 img/s`)** | **1.34×** | `1.233s` (`415.3 img/s`) | **`1.17×` faster** |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `454ms` (`1,128 img/s`) | **`307ms` (`1,667 img/s`)** | **1.48×** | `252ms` (`2,029 img/s`) | **`0.82×`** |
| `onnx-community/mobilenet_v2_1.0_224` | `1.137s` (`450.3 img/s`) | **`769ms` (`665.9 img/s`)** | **1.48×** | `501ms` (`1,021 img/s`) | **`0.65×`** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `5.277s` (`97.0 img/s`) | **`4.739s` (`108.0 img/s`)** | **1.11×** | `2.708s` (`189.1 img/s`) | **`0.57×`** |

Parity checks (`-test_backend=onnx:cpu`, batch=16): `16/16` ArgMax matches on all 5 checked models (`max |logit diff|`: MobileNetV3-Small `1.34e-5`, MobileNetV4-Small `3.43e-5`, MobileNetV2 `1.22e-5`, HGNetV2-B4 `8.70e-6`, PP-OCRv6 `1.02e-3`).

### Phase 3b: Unified `RowPostOp` Epilogues for All Element-Wise Activations & Portable SIMD `Softplus`

#### Problem & Diagnosis

The initial `applyRowPostOpFloat32SIMD` in `dot/matmul/epilogue_simd.go` only fused `ActivationNone`, `ActivationRelu`, and `Clamp` in a single register pass, falling back to a two-pass `RowAdd` + `actFn` sequence for all other element-wise activations (such as `HardSwish`, `HardSigmoid`, `LeakyRelu`, `Selu`, `Softplus`, and non-asm `Sigmoid`/`Tanh`), while `FusedDense` only fused `Bias + Activation` for the 3 activations with 2D-tile assembly (`Silu`, `Gelu`, `GeluApproximate`). In addition, `ActivationSoftplus` had no SIMD implementation at all (falling back to scalar `math.Log1p(math.Exp(...))`), and `SeluFloat32SIMD` called un-hoisted `simdmath.ExpFloat32` inside its loop.

#### Changes

1. **Unified `activations.RowPostOpFn[T]` registry** (`internal/gobackend/activations/activations.go`, `simd_rowpostop_base.go`, `gen_simd_rowpostop_float64.go`, `simd_full_base.go`, `simd.go`):
   - Added `RowPostOpFn[T]` (`dst[i] = act(src[i] + bias + res[i])`, supporting in-place and out-of-place) with hoisted-constant single-pass portable SIMD implementations for **all 11 element-wise activations** (`Relu`, `Sigmoid`, `HardSigmoid`, `LeakyRelu`, `Selu`, `Silu`, `HardSwish`, `Tanh`, `Gelu`, `GeluApproximate`, and `Softplus` including custom `Beta`) in `Float32` and `Float64`.
   - Delegated standalone portable SIMD forward activations (`simd_full_base.go`) to `RowPostOp*SIMD(out, in, nil, false, 0)`, eliminating ~475 lines of duplicate polynomial/loop code while hoisting constants for `Selu` and `Softplus`.
   - In arch packages (`activations/{avx512,avx2,neon}`), registered `MakeTwoPassRowPostOp(asmKernel)` at `PriorityAVX512`/`PriorityAVX2`/`PriorityNEON` **only** where handwritten assembly beats portable SIMD (`Silu`, `Sigmoid`, `Tanh`, `Gelu`, `GeluApproximate` on AVX-512; `Silu`, `Gelu`, `GeluApproximate` on AVX2/NEON); all other activations run single-pass portable SIMD automatically.
2. **Portable SIMD `Softplus` & `SoftplusBeta`** (`support/simdmath/simdmath.go`, `activations/simd_{full,half,rowpostop}_base.go`):
   - Implemented `SoftplusFloat32/64` and `SoftplusBetaFloat32/64` using `max(x, 0) + (1/beta) * log1p(exp(-|beta*x|))` with a branchless `< 1 ULP` polynomial `log1p(u) = 2t(1 + t^2/3 + ...)` for `t = u/(2+u) ∈ [0, 1/3]`, plus forward & VJP SIMD registrations across `Float32`, `Float64`, `BFloat16`, and `Float16`.
3. **Activation-agnostic `matmul.Epilogue[T]` shared by `ConvGeneral` and `FusedDense`** (`dot/matmul/epilogue.go`, `epilogue_simd.go`, `fusedops/dense/{dense,multidense}.go`, `fusedops/quantizeddense_float_matmul.go`, `ops/convgeneral*.go`):
   - Replaced `Epilogue.ActivationType` with `Epilogue.RowPostOp`, trimming `epilogue_simd.go` to only `Add` and `Clamp`, and wired `RowPostOp` into `FusedDense`, `FusedMultiDense`, `FusedQuantizedDense` (passing column bias as `res` when no `BiasTileActivation` applies), and `ConvGeneral`.
   - Documented the new-`ActivationType` implementation checklist in `ops_fused.go`, `activations/activations.go`, and `.agents/AGENTS.md`.

#### Micro-Benchmarks (`Ryzen 9 9950X3D`, `n = 512` `Float32`, `GOEXPERIMENT=simd`)

- **Fused `RowPostOp` (`dst = act(src + bias + res)`) vs Two-Pass (`RowAdd` + `PortableSIMD`)**:

| Activation | Two-Pass | Single-Pass `FusedRowPostOp` | Speedup |
| :--- | ---: | ---: | ---: |
| `Relu` | `76.0 ns` | **`41.8 ns`** | **1.82×** |
| `LeakyRelu` | `76.6 ns` | **`45.1 ns`** | **1.70×** |
| `HardSigmoid` | `70.6 ns` | **`41.0 ns`** | **1.72×** |
| `HardSwish` | `76.9 ns` | **`47.7 ns`** | **1.61×** |
| `Selu` | `148.7 ns` | **`133.3 ns`** | **1.12×** |
| `Tanh` | `176.3 ns` | **`150.3 ns`** | **1.17×** |
| `Gelu` | `189.3 ns` | **`160.6 ns`** | **1.18×** |
| `Sigmoid` | `208.9 ns` | **`180.5 ns`** | **1.16×** |
| `Silu` | `207.1 ns` | **`179.5 ns`** | **1.15×** |
| `GeluApprox` | `220.6 ns` | **`205.7 ns`** | **1.07×** |
| `Softplus` | `235.0 ns` | **`211.4 ns`** | **1.11×** (**32×** vs scalar) |

*(When `avx512`/`avx2`/`neon` are linked, assembly-backed transcendentals automatically override via priority, e.g. AVX-512 `Silu`/`Sigmoid`/`Tanh` at `~76 ns`.)*

- **Standalone `PortableSIMD` speedups**: `Softplus` (`512` elems) `6,866 → 184.4 ns` (**37.2×**; `65,536` elems `1.57 ms → 39.8 µs`, **39.6×**), `Selu` `217.2 → 110.1 ns` (**1.97×**), `HardSwish` `38.49 → 32.90 ns` (**1.17×**).

### Phase 4 (Step 1): Compile-Time `Concatenate(axis=C) → 1×1 ConvGeneral` Fusion

#### Problem & Diagnosis

Multi-branch / dense-block vision architectures (HGNetV2, DenseNet, Inception, U-Net, FPN/YOLO) concatenate $k$ feature maps `[B, c_j, H, W]` along `axis=1` into a large `[B, sum(c_j), H, W]` tensor and immediately project it with a `1×1` pointwise convolution. Profiling `bwbrook/tasmania-mewc-hgnetv2-b4` (`batch=16`, `288×288`) showed 7 `Concatenate` ops per forward pass consuming `18.0 ms/batch` (`12.2%` of wall time) and `360 MiB/batch` of transient DRAM traffic (`3.2 GiB` Peak MaxRSS), with 6 of the 7 feeding `1×1` convs directly (e.g. `[16, 336, 72, 72]` = `111 MiB` → `6.16 ms`).

#### Changes

- **Compile-time fusion pass (`fuseConvConcatInputs`)** (`internal/gobackend/executable.go`, `ops/convgeneral.go`, `ops/convgeneral_postop.go`, `ops/convgeneral_nchw.go`, `ops/convgeneral_depthwise2d.go`):
  - Added `ConvConcatInputFusionTarget` on `convNode` and `fe.fuseConvConcatInputs()` running immediately after `fe.fuseConvPostOps()`. Replaces `Inputs[0]` with `x_0`, leaves `Inputs[1]` (`kernel`) and any fused post-op inputs at their exact indices, and appends `x_1..x_{k-1}` at `[concatExtraStartIdx : concatExtraStartIdx+concatExtraCount]` (strictly preserving topological DAG order and supporting dynamic batch/spatial axes via `Recompute`).
- **Fused executor (`execConvNCHWConcat1x1`)** (`internal/gobackend/ops/convgeneral_nchw_concat.go`, `gobackend/conv_concat_fusion_test.go`):
  - **Spatial `1×1` (`outHW == 1`)**: gathers tiny `[B, inC]` and runs a single `LayoutTransposed` GEMM with `matmulEpilogueForSpatial1x1`.
  - **Small/medium weights (`W ≤ 1 MiB`)**: L2-tiled spatial streaming (`targetTileElems = 131072` floats = `512 KiB` combined input+output tile, multiple of 32), gathering `[inC, tileHW]` directly into private L2 cache, running `SingleThreaded` GEMM with full $K = C_{\text{in}}$, and scattering to `outFlat` while fusing `Bias + Residual + Activation/Clamp` via `matmul.ApplyRowPostOpFloat32`.
  - **Medium weights (`1 MiB < W ≤ 8 MiB`)**: per-image `SingleThreaded` streaming (`numTiles = 1`), gathering one image `[inC, HW]` into a worker-local pooled buffer and writing directly into `out[b]` with inline epilogue (also avoiding `MultiRHS` atomic panel-sync overhead).
  - **Very large weights (`W > 8 MiB`, `B > 1`)**: parallel per-batch gather into a transient pooled scratch buffer followed by `ExecuteMultiRHSWithEpilogue` so packed `W` panels are shared across all $B$ images.

#### Discarded Experiment: K-Branch Ping-Pong Multi-RHS

We also tested slicing large $W$ into $k$ contiguous `[outC, c_j]` chunks and accumulating $\sum_{j=0}^{k-1} W_j x_j$ via `k` ping-pong `ExecuteMultiRHSWithEpilogue` calls using `Epilogue.Residual`. On HGNetV2-B4 (`k = 7`, `outC ≈ inC / 3`), ping-ponging the output buffer $k-1 = 6$ times plus $k$ scheduler barriers and $W$ slicing generated ~2× more memory traffic than `Concatenate` (`[B, 512, 18, 18]` regressed from `6.5 ms → 7.4 ms`, `[B, 1024, 9, 9]` `5.2 ms → 5.65 ms`). Per-image/L2-tiled streaming beat it decisively (`5.5 ms` and `6.5–6.8 ms` — matching or beating unfused conv alone).

#### Results (`bwbrook/tasmania-mewc-hgnetv2-b4`, `-dtype=float32 -limit=512 -batch=16 -warmup=5 -preload`, Ryzen 9 9950X3D)

- **Wall / inference time**: `4.701s` (`108.9 img/s`, `146.9 ms/batch`) → **`4.297s` (`119.1 img/s`, `134.3 ms/batch`)** (**`+9.4%` throughput**, `-404 ms`).
- **Peak MaxRSS**: `3.2 GiB` → **`2.6 GiB`** (`-0.6 GiB`, `-19%`).
- **Per-node highlights**: Stage 1 `[B, 336, 72, 72] → [B, 64, 72, 72]` `9.70 → 4.33 ms` (**2.24×**), Stage 2 `[B, 704, 36, 36] → [B, 256, 36, 36]` `6.74 → 3.87 ms` (**1.74×**), Stage 3 `[B, 2176, 18, 18] → [B, 512, 18, 18]` (×2) `~8.85 → 6.83 & 6.46 ms`.
- **Parity vs `onnx:cpu` (`batch=16`)**: `16/16` ArgMax matches, `max |logit diff| = 8.67e-6`.

### Phase 4 (Step 2): Zero-`PackRHS` Direct Tiled `1×1` Pointwise Kernels with In-Register Epilogue

#### Problem & Diagnosis

Profiling MobileNetV2, MobileNetV4-Small, and HGNetV2-B4 after Step 1 showed three recurring bottlenecks in `1×1` pointwise `NCHW` convolutions:
1. **`PackRHS` (`10–13%` CPU)** and **`ApplyPackedOutput` (`2.6%` CPU)** inside `Large` GEMM: for small/medium `M = outC` (`16..256`), packing the full `[K, HW]` activation plane only to reuse it `M / 8` times doubled activation traffic, and spatial sizes with `HW % 32 != 0` (`7×7=49`, `9×9=81`, `14×14=196`, `18×18=324`, `28×28=784`, `36×36=1296`) fell back to temporary accumulation buffers.
2. **Separate post-op pass (`15.9%` CPU on MobileNetV2, `4.8%` on HGNetV2-B4)**: storing `8 × colTile` GEMM outputs to memory and immediately calling `ApplyRowPostOpFloat32` per row to add bias + residual + ReLU/Clamp doubled output memory traffic and incurred millions of Go calls on large spatial planes (`112×112`).
3. **Concat tile copy (`Step 1`)**: even with L2-tiled streaming, Step 1 still copied `[inC, tileHW]` from the `k` branch buffers into `inTileBuf` and scattered `outTileBuf → outFlat`.

#### Changes

- **Direct unpacked-RHS `1×1` microkernel registry & dispatcher** (`internal/gobackend/ops/convgeneral_nchw_pointwise.go`, wired into `convgeneral_nchw.go` and `convgeneral_nchw_concat.go`):
  - Packs `W` once across all `(group/branch, kPanel, mStrip)` tasks in a single balanced parallel wave (fixing multi-core underutilization when `numKPanels < effPar`), shared read-only across all workers.
  - Tiles spatial columns to target a `~16 KiB` L1D-resident `[min(K, 64), colTile]` RHS strip (`colTile ∈ [64..256]`, multiple of 32; skips `outHW % 512 == 0` to avoid L1D power-of-2 set-associativity aliasing) and tiles `M` in `MC = 256` chunks for large `M`.
  - Passes `Conv1x1DirectPostOp` **by value** into `Panel(...)` (fixing a `15.3%` CPU heap-escape trap observed during initial profiling when passed as `&dp` to a function value) so the final `K`-panel fuses `Bias + Residual + ReLU/Clamp` in SIMD registers with zero heap allocations.
  - For fused `Concatenate(axis=C) → 1×1 Conv`, reads each branch `x_j` directly in place across all $k$ branches with zero `inTileBuf`, zero `outTileBuf`, and zero `PackRHS`.
- **Architecture microkernels**:
  - **AVX-512** (`ops/avx512/conv1x1_amd64.{go,s}`, `conv1x1_test.go`): `MR=8, NR=32, KC=64`, 2-stage ping-pong `8×32` FMA pipeline reading unpacked `rhs` with `ADDQ rhsByteStride`, AVX-512 opmask tails for `17..31` and `1..16` cols (zero `ApplyPackedOutput`), and 5-stage in-register `accumulate + Bias + Residual + ReLU/Clamp + Store`.
  - **AVX2** (`ops/avx2/conv1x1_amd64.{go,s}`, `conv1x1_test.go`): `MR=4, NR=16, KC=64` with `4×16` + `4×8` assembly loops, in-register `Bias + Residual + ReLU/Clamp`, and Go scalar `1..7` col tail.
  - **ARM64 NEON** (`ops/neon/conv1x1_arm64.{go,s}`, registered when `!simdarch.IsSMEAllowed` so Apple Silicon SME retains its SME GEMM path): `MR=8, NR=8, KC=64` with `8×8` + `8×4` `FMLA_4S_LANE` assembly loops and Go scalar `1..3` col tail.

#### Results (`-dtype=float32 -limit=512 -batch=16 -warmup=5 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd`)

| Model | Baseline (Pre-Phase 4) | After Step 1 | After Step 2 | Step 2 Gain | `onnx:cpu` (ORT v1.32) | `go` vs `onnx:cpu` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Xenova/convnext-tiny-224` | `2.929s` (`174.8`) | `2.929s` | **`2.926s` (`175.0 img/s`)** | `1.00×` | `4.443s` (`115.2`) | **`1.52×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `1.029s` (`497.4`) | `1.029s` | **`977ms` (`524.1 img/s`)** | **1.05×** | `1.137s` (`450.3`) | **`1.16×` faster** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `205ms` (`2,495`) | `205ms` | **`199ms` (`2,576 img/s`)** | **1.03×** | `216ms` (`2,368`) | **`1.09×` faster** |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `286ms` (`1,791`) | `286ms` | **`272ms` (`1,881 img/s`)** | **1.05×** | `170ms` (`3,018`) | **`0.62×`** |
| `onnx-community/mobilenet_v2_1.0_224` | `736ms` (`696.0`) | `736ms` | **`672ms` (`761.9 img/s`)** | **1.10×** | `408ms` (`1,254`) | **`0.61×`** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `4.701s` (`108.9`, `3.2 GiB`) | `4.297s` (`119.1`, `2.6 GiB`) | **`3.997s` (`128.1 img/s`, `2.3 GiB`)** | **1.08×** (**1.18×** cum.) | `2.619s` (`195.5`, `1.7 GiB`) | **`0.66×`** |

Parity checks (`-test_backend=onnx:cpu`, batch=16): `16/16` ArgMax matches on all 4 checked models (`MobileNetV2` `1.19e-5`, `MobileNetV4-Small` `2.86e-5`, `MobileNetV3-Small` `1.76e-5`, `HGNetV2-B4` `9.15e-6`).



### Phase 4 (Steps 3 & 4): Zero-Copy `3×3` Depthwise + In-Register Post-Ops, Zero-`PackRHS` Winograd & Direct `im2col` GEMM

#### Problem & Diagnosis

Profiling MobileNetV2, MobileNetV4-Small, and HGNetV2-B4 after Step 2 revealed three remaining bottlenecks:
1. **`NCHW` 2D Depthwise (`8.2 ms/batch` = `39%` of MobileNetV2; `2.65 ms/batch` = `27%` of MobileNetV4-Small)**:
   - Wide `3×3` `strideW == 2` planes (`[16, 96, 56, 56]` from `112×112` = `2.17 ms`) spent `74%` of CPU time copying and deinterleaving into `evenPlane`/`oddPlane` (`padDeinterleaveNCHWPlaneStride2`).
   - Wide `3×3` `strideW == 1` planes (`[16, 32, 112, 112]` = `1.15 ms`, `[16, 144, 56, 56]` = `1.13 ms`) invoked per-row functions (`129k` calls/batch) without weight hoisting or fused post-op.
   - All plane-level depthwise kernels still ran a trailing `ApplyRowPostOpFloat32` pass (`5.9%` CPU on MobileNetV2) and zeroed an `18 KiB` `stackBuf[4608]` on every worker call (`1.6%` CPU in `memclrNoHeapPointers`), even for tiny `7×7`/`14×14` planes.
2. **Winograd `F(2×2, 3×3)` (`46.4 ms/batch` = `38%` of HGNetV2-B4)**:
   - The 16 batched GEMMs `M[p] = U[p] @ V[p]` (`48×48` / `96×96` × `chunkTiles`) spent `6.45%` of total HGNetV2-B4 CPU in `avx512PackRHSFullStripsAsm` packing `V[p]` and allocating per-worker matmul scratch buffers.
   - `winogradTransformOutputPlane` wrote `outRow0`/`outRow1` and immediately re-read them in `ApplyRowPostOpFloat32` (`4.42%` CPU).
   - `winogradTransformInputPlane` zeroed an `8 KiB` stack `borderStrip` per plane (`~110 MiB/batch`), ran nested `4×4` branch loops (`winogradInputTileBorder`, `2.8%` CPU) on every interior row's left/right border, and fell back to scalar `winogradInputTileInterior` (`2.5%` CPU) on `< 8`-tile remainders.
3. **Strided `3×3` `im2col` + GEMM (`2.57 ms/batch` = `26%` of MobileNetV4-Small; `1.14 ms` of MobileNetV2; `4.53 ms` of HGNetV2-B4)**:
   - L2-tiled `im2col` + `matmul.ExecuteWithEpilogue` re-packed kernel weights and `im2col` columns on every `(image, yTile)`, allocated a temporary `outTileBuf`, copied `curOut → outSlice`, and applied `ApplyRowPostOpFloat32` in a second pass.

#### Discarded Experiments & Key Lessons

- **Rolling `kH`-row ring-buffer for `NCHW` 2D depthwise**: Replacing the full-plane `padPlane` with a `kH`-row ring buffer (`padNCHWRowStride1` + `(y % kH)` + `rowOffs` indirection) **regressed all 5 tested models** (`MobileNetV2` `672 → 701ms`, `MobileNetV4-Small` `272 → 292ms`, `MobileNetV3-Small` `199 → 205ms`). Profiling revealed two hardware causes: (1) writing a padded row via `memmove` and immediately loading it unaligned (`rBase+1`, `rBase+2`) ~10 cycles later triggered x86 **store-to-load forwarding (STLF) stalls**, whereas full-plane `padPlane` writes the entire plane before reading so the store buffer drains; and (2) runtime integer modulo `% kH` + `rowOffs[ky]` indirection prevented clean register/address generation.
- **Zero-copy `3×3` depthwise on narrow maps (`7×7`, `14×14`, `28×28`) & non-inlined border calls**: Applying zero-copy `3×3` to `7×7`/`14×14` regressed MobileNetV2 (`672 → 800ms`) because (a) calling a non-inlined `dw3x3ScalarPixel` inside `for outY` spilled and reloaded all 12–15 caller-saved ZMM registers on every row (`26%` of kernel time), and (b) masked `LoadFloat32x16Part` + 2 border pixels per row was slower than a single unmasked `Float32x8`/`Float32x16` over an L1D-resident `padPlane` (`672 B` / `1.8 KiB`). Gating zero-copy `3×3` to wide maps (`outW > 32` for `strideW == 1`, `outW > 16` for `strideW == 2`) and inlining all per-row borders/tails eliminated every ZMM spill and delivered the full speedup.
- **16× masked `LoadFloat32x16Part` on Winograd tails**: Using `LoadFloat32x16Part` for all 16 `m0..m15` points on `rem = 2` (`36×36`) and `rem = 4` (`72×72`) cost `3.6%` CPU in Go's `Float32x16.Masked` opmask setup. Adding a `+16`-float trailing guard to `mBuf` let `winogradOutputRowAVX512` use unmasked `LoadFloat32x8` for `3..7` tails (and scalar for `1..2`), and gating the masked input tail to `rem >= 4` recovered the full gain (`HGNetV2-B4` `3.718s → 3.680s`).

#### Changes

- **Zero-copy `3×3` `NCHW` depthwise + in-register post-ops** (`ops/convgeneral_depthwise2d.go`, `ops/convgeneral_depthwise2d_nchw_3x3_amd64.go`, `ops/convgeneral_depthwise2d_nchw_amd64.go`, `ops/convgeneral_depthwise2d_nchw_simd.go`):
  - Added dedicated zero-copy `3×3` AVX-512 & AVX2 plane kernels (`conv2DDepthwiseNCHW3x3Plane{AVX512,AVX2}`) for wide maps (`strideW == 1 && outW > 32`, `strideW == 2 && outW > 16`): hoists all 9 kernel taps + post-op constants once per plane, reads directly from `inPlane` with zero scratch/copy/STLF stalls (in-register `ConcatPermute` deinterleaving for `strideW == 2`), uses 3 independent row FMA chains for ILP, inlines all per-row borders/tails (zero caller-saved ZMM/YMM spills), and fuses `Bias + Residual + ReLU/Clamp` in SIMD registers.
  - Added in-register `dwPlanePostOp` (`Bias + Residual + ReLU/Clamp`) across the full-plane padded AVX-512, AVX2, and portable `simd` (ARM64 NEON) kernels, unrolled `kW == 3`/`kW == 5` wide loops, and split worker stack scratch into `smallBuf[512]` vs `medBuf[4608]` to avoid zeroing `18 KiB` for narrow `7×7`/`14×14` planes.
- **Winograd `F(2×2, 3×3)` zero-`PackRHS` GEMM + fused output post-op + streamlined transforms** (`ops/convgeneral_nchw_winograd.go`, `ops/convgeneral_nchw_winograd_simd_amd64.go`):
  - Pre-packs `U[16, outC, inC]` once across all chunks and executes the 16 `M[p] = U[p] @ V[p]` GEMMs via `Conv1x1DirectKernel` whenever `canUseDirectConv1x1(chunkTiles)` holds, completely eliminating `avx512PackRHSFullStripsAsm` (`6.45%` CPU) and reducing `HGNetV2-B4` Peak MaxRSS from `2.3 → 2.1 GiB`.
  - Fused `Bias + Residual + ReLU/Clamp` directly into `winogradOutputRow{AVX512,AVX2}` with unmasked `Float32x8` tail loads (backed by a `+16`-float guard on `mBuf`), eliminating the trailing `ApplyRowPostOpFloat32` pass (`4.42%` CPU).
  - Hoisted `borderStrip` allocation to worker scope (eliminating per-plane `8 KiB` zeroing), added branchless left/right border tile fast paths for `padLeft == 1`, and added a `4..7`-tile masked AVX-512 input tail.
- **Direct `im2col` + unpacked-RHS tiled GEMM** (`ops/convgeneral_nchw_im2col_direct.go`, wired into `ops/convgeneral_nchw.go`):
  - Reuses `Conv1x1DirectKernel` for general `NCHW`/`NCW` convolutions with `canUseDirectConv1x1(outHW) && outW%512 != 0 && outCPerGroup*K <= 262144`: packs weights once across the batch, runs L1D/L2-tiled `im2col` straight into `dk.Panel` (zero `PackRHS`), writes directly into the strided output tensor (`outStride = outHW`, zero `outTileBuf`/copy), and fuses `Bias + Residual + ReLU/Clamp` in registers.
- **Tests** (`gobackend/conv_postop_fusion_test.go`): Added 7 end-to-end tests covering wide zero-copy `3×3` depthwise (`s=1`, `s=2`, odd widths, large padding), Winograd `72×72` and `64×64` alias fallback with post-ops, and multi-K direct `im2col` strided `3×3`. Verified `-race` on AVX-512 and AVX2, scalar (`GOEXPERIMENT=""`), `GOARCH=arm64` build, and `go vet`.

#### Results (`-dtype=float32 -limit=512 -batch=16 -warmup=5 -preload`, Ryzen 9 9950X3D, `GOEXPERIMENT=simd`)

| Model | After Step 2 (`feacd19`) | After Steps 3 & 4 | Steps 3–4 Gain | Cumulative Phase 4 Gain | `onnx:cpu` (ORT v1.32) | `go` vs `onnx:cpu` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Xenova/convnext-tiny-224` | `2.926s` (`175.0 img/s`) | **`2.858s` (`179.2 img/s`)** | **`+2.4%`** | **`+2.5%`** | `4.443s` (`115.2 img/s`) | **`1.55×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `977ms` (`524.1 img/s`) | **`930ms` (`550.4 img/s`)** | **`+5.0%`** | **`+10.7%`** | `1.137s` (`450.3 img/s`) | **`1.22×` faster** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `199ms` (`2,576 img/s`) | **`181ms` (`2,830 img/s`)** | **`+9.9%`** | **`+13.4%`** | `216ms` (`2,368 img/s`) | **`1.20×` faster** |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `272ms` (`1,881 img/s`) | **`239ms` (`2,139 img/s`)** | **`+13.7%`** | **`+19.4%`** | `170ms` (`3,018 img/s`) | **`0.71×`** |
| `onnx-community/mobilenet_v2_1.0_224` | `672ms` (`761.9 img/s`) | **`645ms` (`793.6 img/s`)** | **`+4.2%`** | **`+14.0%`** | `408ms` (`1,254 img/s`) | **`0.63×`** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `3.997s` (`128.1 img/s`, `2.3 GiB`) | **`3.660s` (`139.9 img/s`, `2.1 GiB`)** | **`+9.2%`** | **`+28.5%`** | `2.619s` (`195.5 img/s`, `1.7 GiB`) | **`0.72×`** |

Parity checks (`-test_backend=onnx:cpu`, `batch=16`): `16/16` ArgMax matches on all 6 models on AVX-512 (`MobileNetV2` `1.24e-5`, `MobileNetV4-Small` `3.24e-5`, `MobileNetV3-Small` `1.60e-5`, `PP-OCRv6` `1.02e-3`, `HGNetV2-B4` `9.33e-6`, `ConvNeXt-Tiny` `2.02e-4`) and on AVX2 (`MobileNetV2` `1.44e-5`, `HGNetV2-B4` `8.85e-6`).


### Phase 5: Parameterized `NCHWc` Blocked-Channel Vision Pipeline (`NCHW16c` AVX-512 & `NCHW8c` AVX2)

#### Problem & Diagnosis

Side-by-side profiling of GoMLX (`go`) vs ONNX Runtime v1.32.0 (`onnx:cpu`) after Phase 4 showed why ORT remained ~1.4× faster on `HGNetV2-B4`, `MobileNetV4-Small`, and `MobileNetV2`:
- ORT's `NchwcTransformer` rewrites contiguous `Conv → DW → PW → Pool → Binary/Unary → GlobalAvgPool` subgraphs into a blocked-channel layout (`[B, C/cBlk, H, W, cBlk]`), eliminating `im2col`, keeping `cBlk` channels contiguous per pixel for direct `kH×kW` and `1×1` register-blocked FMA kernels, and amortizing layout conversion once at graph boundaries.
- Meanwhile, using `cBlk = 16` on AVX2 (16 YMMs, 8 floats/register) doubles register pressure and channel padding on common widths (`C = 24, 40, 72, 120`, `Concat(24, 24)`), whereas `cBlk = 8` matches AVX2's 256-bit YMM width with zero spills and zero padding on multiples of 8.

#### Changes

- **Convolution package extraction & vision microbenchmark suite** (commit `160171b`):
  - Extracted all `ConvGeneral` implementations from `internal/gobackend/ops` into `internal/gobackend/conv/{,avx512,avx2,neon}`.
  - Added 18 representative `NCHW` vision benchmarks (`VisionOps_NCHW` and `VisionBlocks_NCHW`) to `support/backendtest/bench_convgeneral.go`.
- **Parameterized `NCHWc` core & compile-time layout pass** (`internal/gobackend/conv/nchwc*.go`, `internal/gobackend/{builder,executable,specialization}.go`, `ops/reducewindow.go`):
  - Introduced `NCHWcKernelSet` bundling `BlockSize ∈ {4, 8, 16}` with its matching architecture kernels (`DirectRow`, `StemRow`, `DepthwisePlane`, `ReorderTo`, `ReorderFrom`, `ReduceSumBlock`, `ReduceWinPlane`), registered by priority (`PriorityAVX512` → `16`, `PriorityAVX2` → `8`; ready for future `PriorityNEON` → `8` and `PrioritySME` → `16`). Toggleable via `GOMLX_GO_CONV_NCHWC=0`.
  - Added `Node.CustomExecutor` (preserved across `specializeFunction` & `specializeNode` for dynamic batch sizes `B`) and `RegisterLayoutOptimizationPass` running after `fuseConvConcatInputs()`.
  - Compile-time pre-packs constant `OIHW` kernels to `[ocBlocks, icBlocks, kH, kW, cBlk_ic, cBlk_oc]` (and stem/depthwise/bias weights), rewrites eligible `ConvGeneral` (stem, standard `kH×kW`, `1×1`, depthwise, aligned `Concat→1×1`), elementwise unary/binary (including `[1, C, 1, 1]` and batched SE `[B, C, 1, 1]`), aligned `Concatenate(axis=1)`, spatial `ReduceWindow`, and spatial `ReduceSum(2, 3)` into `NCHWc`, inserting deduplicated boundary reorders only where exiting to non-`NCHWc` ops.
  - Hoisted `NCHWcTileArgs` outside worker chunk loops (cutting heap allocs ~20× from `9,293 → 436`).
- **AVX-512 `NCHW16c` (`BlockSize: 16`) kernels** (`internal/gobackend/conv/avx512/nchwc*.{go,s}`):
  - Single-call row-looping `convNCHW16cRow{32,16}AVX512Asm` (`12×32`/`4×32`/`1×32` and `12×16`/`4×16`/`1×16` tiles, collapsed `kx × ic` inner loop, pinned bias/clamp ZMMs, single `VZEROUPPER` per row/tile, eliminating 10.3% Go→Asm call overhead).
  - Zero-scratch `3×3` (`s=1, 2`) and generic `kH×kW` depthwise, in-register `16×16` `VPERMI2PS` transpose reorders, 4-pixel unrolled stem conv, 4-way unrolled `ReduceSum`, and NaN-aware `ReduceWindow`.
- **AVX2 `NCHW8c` (`BlockSize: 8`) kernels** (`internal/gobackend/conv/avx2/nchwc*.{go,s}`):
  - Single-call row-looping `convNCHW8cRow{16,8}AVX2Asm` (`6×16`/`2×16`/`1×16` in 16 YMMs with zero spills, and `12×8`/`4×8`/`1×8` in 15 YMMs, collapsed `kx × ic` inner loop, 4-way unrolled `1×` tail).
  - Zero-spill `3×3` (`s=1, 2`) depthwise (9 pinned `Float32x8` weights + 4 accumulators + 1 sliding input register = 15 YMMs peak), generic `kH×kW` depthwise, in-register `8×8` `VSHUFPS`+`VPERM2F128` transpose reorders, stem conv, `ReduceSum`, and NaN-aware `ReduceWindow`.
- **Tests** (`gobackend/conv_nchwc_test.go`): Added `TestConvNCHWcParity` testing non-aligned channels (`C=17, 24, 35`), `ConstWeights` and `ParamWeights`, dynamic batch (`B=1, 4, 3`), aligned `Concat→1×1`, `DW 3×3 s=2`, `MaxPool`, batched SE `[B, C, 1, 1] Mul`, `Clamp(0.5, 3.0)`, and `ReduceSum(2, 3)` under `-race` on both AVX-512 (`16c`) and AVX2 (`8c`).

#### Results (`Ryzen 9 9950X3D`, `Float32`, `batch=16`, `GOEXPERIMENT=simd`)

##### Vision Microbenchmarks (`BenchmarkCompliance/ConvGeneral/Vision`)

| Benchmark | AVX2 Baseline (`NCHWC=0`) | AVX2 `NCHW8c` | AVX2 Speedup | AVX-512 `NCHW16c` |
| :--- | ---: | ---: | :---: | ---: |
| `Conv3x3_S1_4x:16x48x72x72` | `18.51 ms` (`744 GF/s`) | **`6.42 ms` (`2,143 GF/s`)** | **2.88×** | **`4.24 ms` (`3,247 GF/s`)** |
| `Conv3x3_S1_4x:16x96x36x36` | `10.72 ms` (`1,284 GF/s`) | **`6.45 ms` (`2,132 GF/s`)** | **1.66×** | **`4.01 ms` (`3,431 GF/s`)** |
| `Conv3x3_S2_Chain:16x3x224x224` | `2.07 ms` (`949 GF/s`) | **`1.74 ms` (`1,131 GF/s`)** | **1.19×** | **`1.15 ms` (`1,712 GF/s`)** |
| `DW3x3_S1_4x:16x384x14x14` | `1.01 ms` | **`576 µs`** | **1.76×** | **`533 µs`** |
| `DW5x5_S1_4x:16x192x18x18` | `1.47 ms` (`14.2 MB`) | **`564 µs` (`15 KB`)** | **2.60×** | **`542 µs` (`15 KB`)** |
| `Pointwise1x1_4x:16x14x14_64to384` | `910 µs` (`678 GF/s`) | **`581 µs` (`1,061 GF/s`)** | **1.57×** | **`491 µs` (`1,257 GF/s`)** |
| `Pointwise1x1_4x:16x18x18_192to384` | `2.91 ms` (`1,052 GF/s`) | **`1.64 ms` (`1,868 GF/s`)** | **1.77×** | **`1.22 ms` (`2,498 GF/s`)** |
| `MobileNetV2_IRB_Residual_3x:16x64x14x14` | `2.08 ms` | **`1.21 ms`** | **1.71×** | **`1.08 ms`** |
| `MobileNetV4_UIB_Residual_2x:16x64x28x28` | `2.86 ms` (`13.8 MB`) | **`2.03 ms` (`90 KB`)** | **1.41×** | **`1.92 ms` (`52 KB`)** |
| `HGNetV2_Block_Stage1:16x48x72x72` | `33.33 ms` (`775 GF/s`) | **`17.73 ms` (`1,456 GF/s`)** | **1.88×** | **`12.53 ms` (`2,061 GF/s`)** |
| `HGNetV2_Block_Stage2:16x96x36x36` | `20.51 ms` (`1,313 GF/s`) | **`16.07 ms` (`1,675 GF/s`)** | **1.28×** | **`12.06 ms` (`2,234 GF/s`)** |

##### End-to-End Vision Models (`-dtype=float32 -limit=512 -batch=16 -warmup=5 -preload`, AVX-512 `NCHW16c`)

| Model | After Phase 4 | After Phase 5 (`NCHW16c`) | Phase 5 Gain | `onnx:cpu` (ORT v1.32) | `go` vs `onnx:cpu` |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `Xenova/convnext-tiny-224` | `2.858s` (`179 img/s`) | **`2.908s` (`176 img/s`)** | `-1.7%` | `4.443s` (`115 img/s`) | **`1.53×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `930ms` (`550 img/s`) | **`1.087s` (`471 img/s`)** | `-14.4%`* | `1.137s` (`450 img/s`) | **`1.05×` faster** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `181ms` (`2,830 img/s`) | **`176ms` (`2,912 img/s`)** | **`+2.8%`** | `216ms` (`2,368 img/s`) | **`1.23×` faster** |
| `onnx-community/mobilenetv4_conv_small.e2400_r224_in1k` | `239ms` (`2,139 img/s`) | **`156ms` (`3,272 img/s`)** | **`+53.0%`** | `170ms` (`3,018 img/s`) | **`1.09×` faster** |
| `onnx-community/mobilenet_v2_1.0_224` | `645ms` (`794 img/s`) | **`597ms` (`857 img/s`)** | **`+8.0%`** | `408ms` (`1,254 img/s`) | `0.68×` |
| `bwbrook/tasmania-mewc-hgnetv2-b4` (`288×288`) | `3.660s` (`140 img/s`) | **`2.506s` (`204 img/s`)** | **`+46.0%`** | `2.619s` (`196 img/s`) | **`1.05×` faster** |

*\*Note*: Under AVX2 `NCHW8c` (`limit=128`), `PP-OCRv6` jumps `+16.5%` (`450 → 524 img/s`, faster than AVX-512 `NCHW16c`'s `471 img/s`) because its four `Concat(24, 24)` branches are natively aligned at `cBlk=8`; `MobileNetV4-Small` jumps `+71%` (`1,439 → 2,457 img/s`). Unaligned-`C` `Concat` directly in `NCHWc`, handwritten `3×3` `NCHWc` depthwise assembly, and SIMD weight packing for non-constant `Parameter` weights remain high-leverage follow-ups.

### Phase 5b: ARM64 NEON (`NCHW8c`) & ARM64 NEON+SME (`NCHW16c`) + Native AVX2 (`wallabi`) Verification

Extended the parameterized `NCHWc` layout pipeline to ARM64 (both pure NEON `cBlk=8` and Apple Silicon SME `cBlk=16`) and benchmarked AVX2 `NCHW8c` on native AVX2-only hardware (`Intel Core i9-12900K`).

#### Changes Made
- **Optional whole-conv `DirectConvExec` hook** (`internal/gobackend/conv/nchwc.go`): Added `NCHWcDirectConvParams` and optional `NCHWcKernelSet.DirectConvExec`, called at the top of `execStandard`, `execPointwise1x1`, and `execConcat1x1` (falling back to `DirectRow` when nil or returning `false`) so SME can sweep all `ocBlocks` over flat 32-pixel tiles in a single `SMSTART`/`SMSTOP`.
- **ARM64 Pure NEON `NCHW8c` (`BlockSize: 8`, `PriorityNEON`)** (`internal/gobackend/conv/neon/nchwc_neon_*`):
  - Zero-stack-frame (`$0-16`) direct conv assembly (`nchwc_neon_arm64.s`): `convNCHW8cRow16NEONAsm` (`4×16`/`2×16`/2-way-ILP `1×16`, 32 V-regs, zero spills, `FMLA_4S_LANE`) and `convNCHW8cRow8NEONAsm` (`8×8`/`4×8`/2-way-ILP `1×8`, 30 V-regs).
  - Zero-spill 32-V-reg `3×3` (`s=1,2`) depthwise assembly pinning all `9×2=18` weights + bias + 4 pixel accumulators + sliding input pair, plus `4×4` NEON `ZIP1/ZIP2` `NCHW ↔ NCHW8c` reorder assembly (`nchwc_neon_aux_arm64.s`).
  - 4-pixel-unrolled `StemRow`, `ReduceSumBlock`, and NaN-aware `ReduceWinPlane` (using `v.NotEqual(v)` since ARM64 `Float32x4` has no `IsNaN`).
- **ARM64 NEON+SME `NCHW16c` (`BlockSize: 16`, `PrioritySME`)** (`internal/gobackend/conv/neon/nchwc_sme_*`):
  - `convNCHW16cSMEAllOCAsm` (`nchwc_sme_arm64.s`): single `SMSTART`/`SMSTOP` sweeping all `ocBlocks` (`32×32` pairs via `ZA0..ZA3` + odd final `32×16` via `ZA0`+`ZA2`), per-tile Darwin signal canary (`Z31` + `LASTB`) retry, and in-register SVE `Bias + Residual + ReLU/Clamp` (`FADD`/`FMAX`/`FMIN`/`ST1W`). Raw single-thread throughput reaches **`1,334–1,623 GFlops/s`** (`BenchmarkNCHW16cSMEKernel`).
  - Unified flat 32-pixel tiles spanning row boundaries (`execConvDirectNCHW16cSME` + `packNCHW16cKx32NEONAsm` using 4× `TRANSPOSE_4x4_32`), packing padded borders into the same `[kxCount, 16_ic, 32_pix]` buffer so 100% of pixels execute on SME (eliminating the `140 GF/s` NEON border bottleneck). Unpacked NEON `convNCHW16cRow16NEONAsm` handles tiny / `1×1` spatial SE layers.
  - 2-pass 8-channel zero-spill 32-V-reg `3×3` depthwise + `16c` reorder assembly (`nchwc_sme_aux_arm64.s`) running in parallel across all cores with zero SME contention.
  - Scheduling: inline single-worker fast path for `flops <= 8M` on fast cluster; `WholeChip` + 1-cycle `TPIDR_EL0` `refreshSME()` (avoiding `runtime.LockOSThread()` which caused 73% `pthread_cond_wait` thrashing); adaptive `fastLimit = 3` (`numTiles > 128 && kTotal <= 512`) or `2` otherwise, plus mid-loop `!useSME` exit guard.

#### Discarded SME Experiments & Key Lessons
- **`runtime.LockOSThread()` inside `Scheduler.SaturateUpTo`**: caused 73% CPU time in `pthread_cond_wait`/`signal` worker-pool thrashing; replacing with 1-cycle `TPIDR_EL0` `refreshSME()` eliminated it cleanly.
- **Per-tile `AcquireSMEWithSpin(1, 1, 65536)` (1-thread SME serialization)**: **1.3×–1.7× slower** than `AcquireSMEWithLimit(2..3, 1)` because Apple M6 hardware pipelines `FMOPA` on Core A with `ST1W`/DRAM/packing on Core B.
- **Capping `maxWorkers = 5`**: risked all workers landing on Cluster 0 (E-cores) while leaving the SME cluster idle; always wake `AdjustedMaxParallelism()`.
- **`fastLimit = 4` on high-`K` / small-tile convs**: triggered occasional SME arbitration spikes (`HGNetV2_Block_Stage2` `102ms`, `16x14x14_64to384` `4.29ms`); adaptive `fastLimit = 3` (wide low-`K`) / `2` (otherwise) eliminated all spikes.

#### Results on Apple M6 (`pea`, `darwin/arm64`, `Float32`, `batch=16`)

##### End-to-End 5 Vision Models (`-dtype=float32 -limit=128 -batch=16 -preload`)

| Model | Pure NEON Baseline (`SME=0`) | Pure NEON `NCHW8c` | NEON Speedup | SME Baseline | SME `NCHW16c` | SME Speedup |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| `onnx-community/mobilenet_v2_1.0_224` | `541ms` (`236.5 img/s`) | **`220ms` (`582.5 img/s`)** | **2.46×** | `570ms` (`224.7 img/s`) | **`164ms` (`781.7 img/s`)** | **3.48×** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `894ms` (`143.1 img/s`) | **`662ms` (`193.5 img/s`)** | **1.35×** | `859ms` (`149.0 img/s`) | **`419ms` (`305.4 img/s`)** | **2.05×** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` | `2.89s` (`44.3 img/s`) | `2.93s` (`43.7 img/s`) | `0.99×` | `2.87s` (`44.6 img/s`) | **`1.444s` (`88.6 img/s`)** | **1.99×** |
| `onnx-community/mobilenetv4_conv_small` | `205ms` (`625.2 img/s`) | **`118ms` (`1,081.6 img/s`)** | **1.73×** | `138ms` (`924.4 img/s`) | **`93ms` (`1,373.3 img/s`)** | **1.49×** |
| `onnx-community/mobilenetv3_small_100` | `103ms` (`1,245.6 img/s`) | **`80ms` (`1,605.1 img/s`)** | **1.29×** | `83ms` (`1,534.0 img/s`) | **`57ms` (`2,229.7 img/s`)** | **1.45×** |

##### Selected Vision Microbenchmarks (`BenchmarkCompliance/ConvGeneral/Vision`, Apple M6)

| Benchmark | Pure NEON Base → `NCHW8c` | NEON Gain | SME Base → `NCHW16c` | SME Gain |
| :--- | :---: | :---: | :---: | :---: |
| `Conv3x3_S1_4x:16x48x72x72` | — | — | `20.32 ms (677 GF/s)` → **`16.91 ms (814 GF/s)`** | **1.20×** |
| `DW3x3_S1_4x:16x32x112x112` | `6.55 ms` → **`3.70 ms`** | **1.77×** | `6.51 ms` → **`3.87 ms`** | **1.68×** |
| `DW3x3_S1_4x:16x144x56x56` | — | — | `8.01 ms` → **`4.76 ms`** | **1.68×** |
| `DW3x3_S1_4x:16x384x14x14` | `2.04 ms` → **`1.04 ms`** | **1.96×** | `2.05 ms` → **`899 µs`** | **2.28×** |
| `DW5x5_S1_4x:16x192x18x18` | — | — | `2.82 ms (7.0 MB)` → **`1.72 ms (15 KB)`** | **1.64×** |
| `Pointwise1x1_4x:16x112x112_16to96` | — | — | `15.75 ms` → **`10.14 ms`** | **1.55×** |
| `Pointwise1x1_4x:16x56x56_24to144` | — | — | `5.84 ms` → **`3.76 ms`** | **1.55×** |
| `Pointwise1x1_4x:16x14x14_64to384` | `3.26 ms` → **`1.38 ms`** | **2.36×** | `1.83 ms` → **`950 µs`** | **1.93×** |
| `Pointwise1x1_4x:16x18x18_192to384` | — | — | `4.53 ms (675 GF/s)` → **`2.75 ms (1,113 GF/s)`** | **1.65×** |
| `MobileNetV2_IRB_Residual_2x` | `11.15 ms` → **`6.33 ms`** | **1.76×** | `10.28 ms` → **`5.12 ms`** | **2.01×** |
| `MobileNetV4_UIB_Residual_2x` | `8.42 ms` → **`4.77 ms`** | **1.76×** | `5.40 ms (7.0 MB)` → **`4.42 ms (11 KB)`** | **1.22×** |

#### Results on Native AVX2 Hardware (`wallabi`, Intel Core i9-12900K, `linux/amd64`, `Float32`, `batch=16`)

| Benchmark (`BenchmarkCompliance/ConvGeneral/Vision`) | AVX2 Baseline (`NCHWC=0`) | AVX2 `NCHW8c` | Speedup |
| :--- | ---: | ---: | :---: |
| `DW3x3_S1_4x:16x384x14x14` | `2.26 ms` | **`329 µs`** | **6.86×** |
| `DW3x3_S1_4x:16x144x56x56` | `50.38 ms` | **`9.04 ms`** | **5.57×** |
| `DW5x5_S1_4x:16x192x18x18` | `2.59 ms` (`11.6 MB`) | **`679 µs` (`15 KB`)** | **3.82×** |
| `DW3x3_S1_4x:16x32x112x112` | `26.74 ms` | **`7.22 ms`** | **3.71×** |
| `MobileNetV2_IRB_Residual_2x:16x24x56x56` | `29.12 ms` | **`9.33 ms`** | **3.12×** |
| `MobileNetV2_IRB_Residual_3x:16x64x14x14` | `3.22 ms` | **`1.07 ms`** | **3.02×** |
| `MobileNetV4_UIB_Residual_2x:16x64x28x28` | `4.12 ms` (`11.4 MB`) | **`1.79 ms` (`77 KB`)** | **2.31×** |
| `Pointwise1x1_4x:16x14x14_64to384` | `1.12 ms` (`550 GF/s`) | **`569 µs` (`1,084 GF/s`)** | **1.97×** |
| `Pointwise1x1_4x:16x18x18_192to384` | `4.01 ms` (`763 GF/s`) | **`2.36 ms` (`1,298 GF/s`)** | **1.70×** |
| `DW3x3_S2_Chain:16x144x56x56` | `4.29 ms` | **`2.57 ms`** | **1.67×** |
| `Conv3x3_S2_Chain:16x3x224x224` | `4.34 ms` | **`2.60 ms`** | **1.67×** |
| `MobileNetV2_IRB_Downsample:16x16x112x112` | `13.40 ms` | **`9.73 ms`** | **1.38×** |
| `Conv3x3_S1_4x:16x48x72x72` | `10.38 ms` (`4.76 MB`) | **`10.06 ms` (`93 KB`, `1,367 GF/s`)** | `1.03×` (`51×` less mem) |

### Phase 5c: Unaligned-`C` `Concat`, Separable `ReduceWindow`, Plane-Looping `DW3×3` Assembly & SIMD `Parameter` Weight Packing

#### Changes Made
- **Unaligned-`C` `Concatenate` & `Concat→1×1` in `NCHWc`** (`conv/nchwc.go`, `conv/nchwc_ops.go`, `conv/nchwc_pass.go`):
  - Removed the `C % cBlk == 0` gate on both standalone `OpTypeConcatenate(axis=1)` and fused `nchwcKindConcat1x1`.
  - For `nchwcKindConcat1x1`: `packKernelConcat1x1NCHWc` packs each branch's slice of the `1×1` kernel on a fresh `icBlock` boundary with zero-padded tail lanes, requiring zero input copy or kernel changes across AVX-512, AVX2, ARM64 NEON, and ARM64 SME.
  - For standalone `Concatenate(axis=1)`: precomputes per-output-block `buildConcatBlockPlans` at compile time (`wholeCopy` for aligned blocks, 2-piece half-block `[8]float32`/`[4]float32` fast paths for `Concat(24,24)` at `cBlk=16` / `Concat(12,12)` at `cBlk=8`, and general `k`-piece splice with inline tail-lane zeroing).
- **Separable `2×2`/`3×3` NaN-preserving `ReduceWindow` + parallel `zeroTailLanesNCHWc`** (`avx512/nchwc_reducewin_amd64.go`, `avx2/nchwc_reducewin_amd64.go`, `neon/nchwc_reducewin_arm64.go`, `nchwc_ops.go`):
  - Replaced nested per-pixel `wy/wx` loops with 4-pixel-unrolled separable vertical-then-horizontal `2×2`/`3×3` interior paths for `Max` (NaN-preserving via `b.IfElse(b.IsNaN(), a.Max(b))`) and `Sum`, cutting `PP-OCRv6`'s `ReduceWindow([16, 24, 112, 112])` from `1.5ms → <290µs` (`>5×`).
  - Parallelized `zeroTailLanesNCHWc` across batches and skipped it in `execReduceWindowNCHWc` whenever every output window overlaps the input (since input tail lanes are already `0`).
- **Plane-looping `3×3` depthwise assembly (`AVX-512` & `AVX2`)** (`avx512/nchwc_dw3x3_amd64.s`, `avx2/nchwc_dw3x3_amd64.s`):
  - Single-call plane-strip interior kernels (`8/4/1`-pixel unrolled AVX-512 in 22 ZMMs; `4/1`-pixel unrolled AVX2 in 16 YMMs), zero stack spills, non-destructive `VFMADD231PS`, loading the 9 weights & bias once per plane strip with a single `VZEROUPPER`.
- **SIMD `Parameter` weight packing** (`conv/nchwc.go`):
  - Reused `ks.ReorderTo` directly for `1×1` kernel packing (`packKernelStandardNCHWc` & aligned-prefix `packKernelConcat1x1NCHWc`), as `[ocValid, inC] → [inC, cBlk]` is bit-identical to `NCHW → NCHWc` block reorder across AVX-512 (`16×16` `VPERMI2PS`), AVX2 (`8×8`), and ARM64 NEON (`4×4` asm).
  - Reordered `kH×kW > 1` packing to `oc`-outer / `ic`-middle / `kPos`-inner for sequential `w` reads into L1D-hot `dst`, and lowered the parallelization threshold to `ocBlocks >= 2 && elems >= 16384`.

#### Results
- **AMD Ryzen 9 9950X3D (AVX-512 `NCHW16c`, `-limit=512 -batch=16 -warmup=5 -preload`, 16/16 ArgMax parity vs `onnx:cpu` on all 6 models)**:
  - `PP-OCRv6_small_det_onnx`: `1.087s` (`471 img/s`) → **`987ms` (`519.0 img/s`)** (**`+10.2%`**, **`1.15×` faster than ORT** `1.137s`).
  - `bwbrook/tasmania-mewc-hgnetv2-b4`: `2.506s` (`204 img/s`) → **`2.371s` (`215.9 img/s`)** (**`+5.7%`**, **`1.10×` faster than ORT** `2.619s`).
  - `onnx-community/mobilenetv3_small_100`: `176ms` → **`174ms` (`2,945 img/s`)** (**`1.24×` faster than ORT**).
- **Apple M6 (`pea`, SME `NCHW16c`, `-limit=128 -batch=16 -preload`)**:
  - `PP-OCRv6_small_det_onnx`: `419ms` (`305.4 img/s`) → **`324ms` (`395.5 img/s`)** (**`+29.5%`**, **`2.65×`** over pre-NCHWc SME baseline `859ms`).
- **Intel Core i9-12900K (`wallabi`, native AVX2 `NCHW8c`)**:
  - `DW3x3_S1_4x:16x384x14x14`: `329 µs` → **`276.1 µs` (`314.0 GF/s`)** (**`+19.2%`**, **`8.18×`** over pre-NCHWc baseline).
  - `DW3x3_S1_4x:16x144x56x56`: `9.04 ms` → **`8.09 ms`** (**`+11.7%`**, **`6.23×`** over baseline).
  - `DW3x3_S1_4x:16x32x112x112`: `7.22 ms` → **`6.53 ms`** (**`+10.5%`**, **`4.09×`** over baseline).
  - `MobileNetV2_IRB_Residual_2x`: `9.33 ms` → **`8.48 ms`** (**`+10.0%`**, **`3.43×`** over baseline).

#### Key Architectural Finding on `MobileNetV2` (`batch=16` vs `onnx:cpu` on Dual-CCD Ryzen 9 9950X3D)
Benchmarking `onnx-community/mobilenet_v2_1.0_224` across batch sizes and CCD pinning isolated the exact cause of the remaining `batch=16` gap (`857` vs `1,198 img/s`):
- **`batch=1`**: `go` is **`1.78×` faster** than `onnx:cpu` (`842.0` vs `473.2 img/s`).
- **`batch=4`**: `go` is **`1.12×` faster** than `onnx:cpu` (`1,086.5` vs `972.0 img/s`).
- **`batch=16` on CCD1 alone (8 cores, regular 32 MiB L3)**: `go` is **`1.34×` faster** than `onnx:cpu` (`857.6` vs `640.2 img/s`).
- **`batch=16` on CCD0 alone (8 cores, 96 MiB 3D V-Cache)**: `go` jumps **`+26%`** to **`1,080.4 img/s`** (`14.81ms`, vs ORT `1,287 img/s` / `12.43ms`).
- **Root cause**: On `batch=16`, MobileNetV2's early `[16, 96, 112, 112]` (`77 MB`) tensor + `gobackend`'s per-size-bucket `bufferPools` (`~220+ MB` distinct physical pages across buckets) exceeds L3 and evicts the `77 MB` buffer to DDR5 DRAM every batch (`16→96` + `DW3×3 s=2` jumps from `2.83ms` in L3-hot `MobileNetV2_IRB_Downsample` to `5.42ms` in full MobileNetV2), while unpinned 16-core guided work-stealing bounces chunks across the dual-CCD Infinity Fabric. A future compile-time activation **buffer arena** (aliasing non-overlapping lifetimes into a single `~96 MiB` slab like ORT's `BFCArena` / XLA buffer assignment) is the primary path to close this remaining gap and cut Peak MaxRSS.

### Phase 6: Dynamic Coalescing Activation Arena (`activation_arena` / BFC Slab Allocator)

#### Problem & Design
`gobackend`'s per-size-bucket `bufferPools` (`TwoBitBucketLen`) strand freed activation tensors in separate pools per size class (`48 MiB`, `32 MiB`, `24 MiB`, `16 MiB`, `12 MiB`, `8 MiB`, etc.) backed by 4 KiB Go-heap pages. On activation-heavy networks like MobileNetV2 (`batch=16`) and PP-OCRv6 (`640×640`), a single inference touched `250–500+ MiB` of disjoint physical addresses across pools even when peak live activation memory was only `~70–96 MiB` — constantly evicting L3 cache and thrashing the 4 KiB dTLB.

To eliminate cross-size fragmentation and dTLB misses **without restricting execution order, inter-op parallelism, concurrent `Execute()` calls, closures, or dynamic shapes** (as a fixed sequential static planner would), we implemented a dynamic coalescing activation arena (`internal/gobackend/activation_arena.go`, enabled by default, toggleable via `GOMLX_BACKEND="go:activation_arena=<true|false>"` or `GOMLX_GO_ACTIVATION_ARENA`):
- **Contiguous 2 MiB-aligned `MADV_HUGEPAGE` slabs**: Sub-allocates transient execution buffers `>= 64 KiB` (256-byte aligned) using `mmapConstantArenaChunk` (`mmap` + `MADV_HUGEPAGE` on Unix; `allocAlignedBytes` fallback on Windows/WASM). Smaller tensors (`< 64 KiB`, including scalars and `16×1000` classification logits) remain on the lock-free `bufferPool`.
- **Lowest-address first-fit + $O(1)$ neighbor coalescing**: Maintains chunks sorted descending by size (steady-state largest slab first) and an offset-sorted intrusive doubly-linked free list + physical adjacency list (`prev`/`next`) per chunk with pooled `*bfcBlock`/`*Buffer` wrappers (zero Go-heap allocations in steady state). Freed blocks coalesce left/right in $O(1)$, packing live activations of varying sizes tightly into `[0, ~PeakLiveBytes)` so subsequent layers immediately reuse the same L3-hot huge pages.
- **Dynamic growth & idle warmup chunk pruning**: Grows geometrically on demand (e.g. concurrent `Execute()` calls or unexpected inter-op branch concurrency), and `onExecutionFinished(0)` unmaps smaller unused warmup chunks once the largest slab absorbs steady-state traffic.
- **Strict escape safety**: Top-level `Executable.Execute()` outputs and `foldedConstants` detach arena-backed buffers via `cloneBufferOffArena`, guaranteeing no off-heap arena pointer ever escapes to user code (eliminating any risk of leaks when callers omit `Buffer.Finalize()` or use-after-free on `Buffer.Data()` after `Backend.Finalize()`). Zero-copy views (`NewView`/`NewSubView`) remain fully compatible via existing `viewRefCount`/`pendingPool` deferral.

#### Results (`Ryzen 9 9950X3D`, AVX-512 `NCHW16c`, `Float32`, `-limit=512 -batch=16 -warmup=5 -preload`, `GOEXPERIMENT=simd`, 16/16 ArgMax parity vs `onnx:cpu` on all 6 models)

| Model | `activation_arena=0` | **`activation_arena=1` (Default)** | Arena Speedup | `onnx:cpu` (ORT v1.32.0) | `go` vs `onnx:cpu` |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `onnx-community/mobilenet_v2_1.0_224` (`batch=16`) | `598ms` (`856 img/s`) | **`410–438ms` (`1,168–1,249 img/s`)** | **1.37×–1.46×** | `414ms` (`1,237 img/s`) | **Parity / `1.01×` faster** |
| `onnx-community/mobilenet_v2_1.0_224` (`batch=1`) | `163ms` (`784 img/s`) | **`124ms` (`1,035 img/s`, `966µs/img`)** | **1.32×** | `271ms` (`473 img/s`) | **`2.19×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `985ms` (`520 img/s`) | **`843ms` (`607 img/s`)** | **1.17×** | `1.137s` (`450 img/s`) | **`1.35×` faster** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` | `2.351s` (`218 img/s`) | **`2.197s` (`233 img/s`)** | **1.07×** | `2.619s` (`195 img/s`) | **`1.19×` faster** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `176ms` (`2,906 img/s`) | **`166ms` (`3,080 img/s`)** | **1.06×** | `216ms` (`2,374 img/s`) | **`1.30×` faster** |
| `onnx-community/mobilenetv4_conv_small` | `156ms` (`3,283 img/s`) | **`155ms` (`3,293 img/s`)** | `1.01×` | `170ms` (`3,004 img/s`) | **`1.10×` faster** |
| `Xenova/convnext-tiny-224` | `2.878s` (`178 img/s`) | **`2.849s` (`180 img/s`)** | `1.01×` | `4.443s` (`115 img/s`) | **`1.56×` faster** |

- **Intel Core i9-12900K (`wallabi`, native AVX2 `NCHW8c`, `-limit=128 -batch=16 -preload`)** — all 5/5 models improved:
  - `MobileNetV4-Small`: `90ms → 77ms` (**`+17.0%`**, `1,655 img/s`)
  - `MobileNetV3-Small`: `141ms → 125ms` (**`+13.4%`**, `1,026 img/s`)
  - `MobileNetV2`: `671ms → 630ms` (**`+6.6%`**, `203 img/s`)
  - `PP-OCRv6`: `547ms → 520ms` (**`+5.3%`**, `246 img/s`)
  - `HGNetV2-B4`: `1.380s → 1.359s` (**`+1.5%`**, `94.2 img/s`)
- **Apple M6 (`pea`, SME `NCHW16c`, `-limit=128 -batch=16 -preload`)** — neutral to faster (and eliminates large Go GC pauses):
  - `HGNetV2-B4`: `1.704s → 1.479s` (**`+15.2%`**, eliminated `520ms` p95 GC pause)
  - `MobileNetV2`: `138ms → 138ms` (`926 img/s`), `PP-OCRv6`: `473ms → 473ms` (`271 img/s`), `MobileNetV3-Small`: `58/68/86ms → 57/66/86ms` across P/E cluster states.

### Phase 7: Worker-Affine Partitioning with Work-Stealing Fallback (`scheduler.ParallelizeChunks`)

#### Motivation & Design
Because `NCHWc` and standard tensor ops already lay out `[0, totalItems)` with the outermost dimension (`batch b`, or `ocBlock` at `batch=1`) contiguous in memory, assigning each persistent intra-op worker a **stable 1-based `workerID`** (caller = `0`) and partitioning `[0, totalItems)` into `numWorkers` contiguous **home ranges** gives automatic cross-layer L2 and local-CCD L3 cache affinity across consecutive layers (`Stem → 1×1 Expand → DW3×3 → 1×1 Project → Residual Add → ReduceWindow → Unary/Binary`) — **without** compile-time pattern matching or restricting op schedules:
- **Worker-affine home ranges + lock-free work-stealing** (`internal/gobackend/scheduler/scheduler.go`, enabled by default; toggle: `GOMLX_GO_AFFINE_SCHED=0`):
  - On full-width waves (`numSlots == numWorkers`, `numActiveCalls <= 1`), each worker `w` first drains its own cache-line-padded home slot `[w*N/W, (w+1)*N/W)` in chunks of `max(minChunkSize, rem/8)`, using a zero-alloc pre-allocated `fastAffineSlots` array on `Scheduler` (with `sync.Pool` fallback for nested calls).
  - Once a worker finishes its own home range, it work-steals remaining chunks from other slots in staggered order `(w + off) % numSlots`, preventing straggler tails on hybrid P+E CPUs (Intel i9-12900K, Apple M6).
  - Partial waves (`numSlots < numWorkers`, e.g., tiny `batch=1` layers) fall back directly to the single-atomic guided path to avoid modulo-slot collisions.
- **LLC-sharing escape hatch (`ParallelizeChunksGuided`)** (`conv/nchwc.go:execConcat1x1`):
  - Profiling `HGNetV2-B4` on Intel i9-12900K (`30 MiB` L3) revealed that multi-branch `Concat→1×1` layers whose aggregate input across all batches exceeds L3 (`> 24 MiB`, e.g., `16 × 2176 × 18 × 18 = 45 MiB`, `numOCGroups = 32`) benefit from sweeping batches together so all workers share the active image's branches in LLC instead of streaming all 16 images concurrently from DRAM. `execConcat1x1` dispatches those layers to `ParallelizeChunksGuided`.

#### Results (`Ryzen 9 9950X3D`, AVX-512 `NCHW16c` + `activation_arena`, `-limit=512 -batch=16 -warmup=5 -preload`, `GOEXPERIMENT=simd`)

| Model | `affine=0` | **`affine=1` (Default)** | Affine Speedup | `onnx:cpu` (ORT v1.32.0) | **`go` vs `onnx:cpu`** |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `onnx-community/mobilenetv3_small_100.lamb_in1k` | `166ms` (`3,088 img/s`) | **`122ms` (`4,203 img/s`)** | **+36.1%** | `216ms` (`2,368 img/s`) | **`1.77×` faster** |
| `onnx-community/mobilenet_v2_1.0_224` (`batch=16`) | `445ms` (`1,151 img/s`) | **`338ms` (`1,514 img/s`)** | **+31.6%** | `408ms` (`1,254 img/s`) | **`1.21×` faster** |
| `onnx-community/mobilenetv4_conv_small` | `158ms` (`3,242 img/s`) | **`127ms` (`4,046 img/s`)** | **+24.8%** | `170ms` (`3,018 img/s`) | **`1.34×` faster** |
| `PaddlePaddle/PP-OCRv6_small_det_onnx` | `820ms` (`625 img/s`) | **`682ms` (`751 img/s`)** | **+20.3%** | `1.137s` (`450 img/s`) | **`1.67×` faster** |
| `Xenova/convnext-tiny-224` | `2.839s` (`180 img/s`) | **`2.508s` (`204 img/s`)** | **+13.2%** | `4.443s` (`115 img/s`) | **`1.77×` faster** |
| `bwbrook/tasmania-mewc-hgnetv2-b4` | `2.220s` (`231 img/s`) | **`2.091s` (`245 img/s`)** | **+6.2%** | `2.619s` (`196 img/s`) | **`1.25×` faster** |
| `onnx-community/mobilenet_v2_1.0_224` (`batch=1`) | `148ms` (`862 img/s`) | **`139ms` (`923 img/s`)** | **+7.1%** | `271ms` (`473 img/s`) | **`1.95×` faster** |

- **Intel Core i9-12900K (`wallabi`, hybrid AVX2 `NCHW8c`, `-limit=128 -batch=16`)**: `PP-OCRv6 +5.7%` (`537 → 508ms`), `MobileNetV2 +4.3%` (`631 → 605ms`), `MobileNetV4-Small +2.6%` (`76 → 74ms`), `MobileNetV3-Small +1.1%` (`122 → 121ms`), `HGNetV2-B4` `1.353s → 1.392s` (with `Concat→1×1` guided LLC sharing).
- **Apple M6 (`pea`, hybrid SME `NCHW16c`, `-limit=128 -batch=16`)**: `MobileNetV2 +13.0%` (`156 → 138ms`, `926 img/s`), `HGNetV2-B4 +6.7%` (`1.603 → 1.502s`), `MobileNetV3/V4` neutral.

### Phase 8: Half-Precision (`Float16` / `BFloat16`) Vision Ops (`ConvGeneral` + `NCHWc` + `Clamp` + `ReduceWindow` + Strided `FusedLayerNorm`)

#### Bottlenecks Identified
Profiling all `f16` and `q4f16` ONNX vision models revealed `4.4×–240×` slowdowns vs ONNX Runtime v1.32.0 due to scalar `Float16`/`BFloat16` fallbacks:
1. **`ConvGeneral` (`85%–96%` of `f16`/`q4f16` runtime)**: `fuseConvPostOps`, `fuseConvConcatInputs`, `optimizeNCHWc`, `execConvNCHW`, `execConv2DDepthwise`, `execConv1DDepthwise`, and ChannelsLast arch executors only accepted `Float32`, sending all `Float16`/`BFloat16` convolutions to the scalar nested loop in `conv/gen_exec_half.go` with per-MAC software FP16 conversion.
2. **`ReduceWindow` (`40.0 ms` on `HGNetV2-B4:f16`, 39% of post-conv runtime)**: `ops/reducewindow.go` only enabled its `ChannelsFirst`/`ChannelsLast` pooling fast paths for `Float32`.
3. **`Clamp` (`44 ms` on `MobileNetV2:f16`)**: `ops/clamp.go:execClampFloat16`/`execClampBFloat16` performed per-element software `.Float32()`/`FromFloat32()` conversion in a scalar loop without hoisting scalar bounds or using SIMD.
4. **Strided `FusedLayerNorm` (`57 ms` on `ConvNeXt-Tiny:f16` vs `3.3 ms` in `f32`)**: `fusedops/layernorm.go:layerNormHalf` allocated a full-tensor `make([]float32, totalElements)` on the heap and ran Half↔Float32 conversion and `layerNormStridedAxes` single-threaded.

#### Changes Made
- **`Float16`/`BFloat16` `ConvGeneral` + `NCHWc` + Fusions** (`conv/half.go`, `conv/postop.go`, `conv/nchwc*.go`, `conv/nchw*.go`, `conv/depthwise*.go`, `conv/{avx512,avx2,neon}/conv_*.go`, `internal/gobackend/executable.go`):
  - Extended `fuseConvPostOps`, `fuseConvConcatInputs`, and `optimizeNCHWc` to `Float16`/`BFloat16`. Constant kernels and biases convert to `Float32` and pack into `NCHWc` once at compile time; interior `NCHWc` activations remain in `Float32` across consecutive layers (zero intermediate FP16/BF16 round-trips); boundary `execReorderToNCHWc`/`execReorderFromNCHWc` fuse SIMD `Half ↔ Float32` conversion with `NCHW ↔ NCHWc` transposition in 16 KiB L1-resident stack tiles (zero heap allocation).
  - Bridged all non-`NCHWc` `Float16`/`BFloat16` convolutions (1D/2D `NCHW`, grouped, dilated, `Concat1x1`, 1D/2D depthwise, and ChannelsLast AVX-512/AVX2/NEON/SME via `conv.ExecHalfViaFloat32`) into the `Float32` SIMD/assembly paths using pooled buffers and `ParallelConvertSlice`.
- **Tiled SIMD `Clamp` for `Float16`/`BFloat16`** (`ops/clamp_simd.go`, `ops/clamp.go`): processes 1024-element L1-resident stack tiles using `ActiveHalfSliceConverters()` and `simdClamp{SS,SV,VS,VV}Float32` with hoisted scalar bounds.
- **`Float16`/`BFloat16` `ReduceWindow` fast path** (`ops/reducewindow.go`): bridges 1D/2D `ChannelsFirst`/`ChannelsLast` `Max`/`Min`/`Sum` pooling via pooled `Float32` scratch buffers and `ParallelConvertSlice`.
- **Parallel strided `layerNormHalf`** (`fusedops/layernorm.go`): parallelizes `classifyStridedLayerNormAxes` across `aDim` with pooled per-worker `sliceSize` `Float32` scratch buffers instead of a full-tensor heap allocation.

#### Results (`Ryzen 9 9950X3D`, AVX-512, `batch=16`, `-warmup=5 -preload`, `GOEXPERIMENT=simd`)

| Model & DType | `go` Before | **`go` After** | Speedup | `onnx:cpu` (ORT v1.32.0) | **`go` vs `onnx:cpu`** |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `onnx-community/mobilenet_v2_1.0_224:f16` | `1,367 ms` (`11.7 img/s`) | **`11.9 ms` (`1,340 img/s`)** | **`115×`** | `40.5 ms` (`395 img/s`) | **`3.39×` faster** |
| `onnx-community/mobilenetv3_small_100.lamb_in1k:f16` | `232.0 ms` (`69.0 img/s`) | **`6.05 ms` (`2,647 img/s`)** | **`38.4×`** | `7.25 ms` (`2,207 img/s`) | **`1.20×` faster** |
| `onnx-community/mobilenetv4_conv_small:f16` | `764.6 ms` (`20.9 img/s`) | **`4.74 ms` (`3,377 img/s`)** | **`161×`** | `4.95 ms` (`3,231 img/s`) | **`1.05×` faster** |
| `bwbrook/tasmania-mewc-hgnetv2-b4:f16` | `19,213 ms` (`0.8 img/s`) | **`66.1 ms` (`242.1 img/s`)** | **`291×`** | `80.1 ms` (`199.7 img/s`) | **`1.21×` faster** |
| `Xenova/convnext-tiny-224:f16` | `1,322 ms` (`12.1 img/s`) | **`111.1 ms` (`144.0 img/s`)** | **`11.9×`** | `291.7 ms` (`54.9 img/s`) | **`2.63×` faster** |
| `Xenova/convnext-tiny-224:q4f16` | `1,367 ms` (`11.7 img/s`) | **`160.0 ms` (`100.0 img/s`)** | **`8.5×`** | `307.6 ms` (`52.0 img/s`) | **`1.92×` faster** |

- **Apple M6 (`pea`, `darwin/arm64`, `batch=16`, `-warmup=5 -preload`)**:
  - NEON+SME (`NCHW16c`) beats ORT v1.32.0 by **`2.23×–4.25×`**: `MobileNetV2:f16` **`17.9 ms` (`893 img/s`, `3.74×`)**, `MobileNetV3-Small:f16` **`8.64 ms` (`1,853 img/s`, `2.23×`)**, `MobileNetV4-Small:f16` **`9.39 ms` (`1,703 img/s`, `4.25×`)**, `HGNetV2-B4:f16` **`201.8 ms` (`p50 187 ms`, `3.25×`)**, `ConvNeXt-Tiny:f16` **`251.4 ms` (`63.6 img/s`, `2.60×`)**.
  - Pure NEON (`GOMLX_GO_SIMD_SME=0`, `NCHW8c`) also beats ORT by **`1.50×–2.89×`** on every tested model.

### Phase 9: Pre-Quantized `FusedQuantizedDense` VNNI/SIMD Panels & `Int32` `ConvGeneral` SIMD (`q8` / `int8` / `uint8`)

#### Bottlenecks Identified
1. **Pre-quantized `FusedQuantizedDense` (`XQuantization != nil`, 74%–89% of `ConvNeXt-Tiny:{q8,int8,uint8}`)**: `execQuantizedDenseLinearIntMatmul` ran a 100% scalar Go loop without SIMD, VNNI, or cached weight packing, and performed an integer division `n / wZPLayout.ColBlockSize` inside the innermost `(m, k, n)` loop whenever `wZPs != nil` (causing `4.9s` on `q8`/`uint8` vs `1.7s` on `int8`).
2. **`Int32` `ConvGeneral` (ONNX `ConvInteger`, 80% of `MobileNetV2:q8` = `329 ms`, 20% of `ConvNeXt-Tiny:int8` = `470 ms`)**: fell through to the generic N-D coordinate iterator scalar loop in `conv/gen_exec_full.go`.

#### Changes Made
- **Pre-quantized `FusedQuantizedDense` via K4-interleaved `QuantizedPanelUint8F32`** (`fusedops/quantizeddense_prequant_panel.go`, `quantizeddense.go`, `quantizeddense_linear.go`):
  - Shifts `Uint8` activations to exact signed `Int8` via `q_x = x_u8 ^ 0x80` (`delta_x = 128 - z_x`, or `delta_x = -z_x` for `Int8`), reusing the existing AVX-512 VNNI (`VPDPBUSD`), AVX2 (`wideFlag=1` overflow-free split), ARM64 NEON (`USDOT`), and Apple M6 SME (`SMOPA`/`USMOPA`) panel GEMM kernels with exact `Float32` `d_w`/`m_w`.
  - Precomputes and caches exact per-sub-block weight column sums `C_w[b, n]` right after the packed panel in one 64B-aligned `ConstantData` allocation (`~1.03×–1.09×` raw weight size). For scalar `xScale`/`xZP` (`DynamicQuantizeLinear`), folds `(xScale * delta_x) * sum_b C_w` directly into `cfg.Bias` with zero extra output pass and fused in-tile activations (e.g. `GELU`).
- **Portable SIMD `Int32` `ConvGeneral`** (`conv/int32.go`, `conv/int32_simd.go`):
  - Added plane-parallel `dwPlaneInt32SIMD` (2-vector-unrolled `simd.Int32s` for stride-1 depthwise including ConvNeXt `7×7`), zero-copy `1×1` pointwise tiled `4×(2*vLen)` `gemmInt32SIMD`, and L2-tiled parallel `im2col` + `gemmInt32SIMD` for standard and grouped `kH×kW` convolutions across AVX-512 (16-wide), AVX2 (8-wide), and ARM64 NEON (4-wide).

#### Results (`Ryzen 9 9950X3D`, AVX-512, `batch=16`, `-warmup=5 -preload`, `GOEXPERIMENT=simd`)

| Model & DType | `go` Before | **`go` After** | Speedup | `onnx:cpu` (ORT v1.32.0) | **`go` vs `onnx:cpu`** |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `mobilenet_v2:q8` | `397.3 ms` (`40.3 img/s`) | **`97.3 ms` (`164.5 img/s`)** | **`4.08×`** | `189.2 ms` (`84.6 img/s`) | **`1.94×` faster** |
| `mobilenet_v2:int8` | `407.4 ms` (`39.3 img/s`) | **`97.5 ms` (`164.2 img/s`)** | **`4.18×`** | `187.9 ms` (`85.2 img/s`) | **`1.93×` faster** |
| `mobilenet_v2:uint8` | `397.6 ms` (`40.2 img/s`) | **`98.3 ms` (`162.7 img/s`)** | **`4.04×`** | `186.4 ms` (`85.8 img/s`) | **`1.90×` faster** |
| `mobilenetv3_small:q8` | `98.9 ms` (`161.8 img/s`) | **`29.4 ms` (`544.5 img/s`)** | **`3.36×`** | `47.4 ms` (`337.6 img/s`) | **`1.61×` faster** |
| `mobilenetv4_small:q8` | `194.7 ms` (`82.2 img/s`) | **`40.7 ms` (`392.9 img/s`)** | **`4.78×`** | `51.8 ms` (`308.9 img/s`) | **`1.27×` faster** |
| `convnext-tiny:q8` | `5,489 ms` (`2.9 img/s`) | **`169.7 ms` (`94.3 img/s`)** | **`32.3×`** | `345.8 ms` (`46.3 img/s`) | **`2.04×` faster** |
| `convnext-tiny:int8` | `2,323 ms` (`6.9 img/s`) | **`167.2 ms` (`95.7 img/s`)** | **`13.9×`** | `326.6 ms` (`49.0 img/s`) | **`1.95×` faster** |
| `convnext-tiny:uint8` | `5,461 ms` (`2.9 img/s`) | **`169.7 ms` (`94.3 img/s`)** | **`32.2×`** | `341.2 ms` (`46.9 img/s`) | **`2.01×` faster** |

- **Apple M6 (`pea`, SME, `batch=16`, `-limit=64 -warmup=3 -preload`)**: `ConvNeXt-Tiny:q8` `mean=473 ms` (`p50=401 ms`, **`1.13×–1.34×` faster than ORT `536 ms`**) and `MobileNetV2:q8` `p50=170 ms` (**`1.28×` faster than ORT `218 ms`**).

### Phase 10: `Conv + BatchNorm`/Affine Folding, SIMD `NCHWc` Binary/`Div`/`Identity`/`GlobalPool`, Per-Tile Activations & `kW=5` Depthwise Assembly (`PP-LCNet_x1_0_textline_ori_onnx`)

#### Bottlenecks Identified (`PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx`, `80×160×3`, `batch=1`, AMD Ryzen 9 9950X3D)
Profiling `PP-LCNet_x1_0_textline_ori_onnx` (`batch=1`, `-limit=2048 -preload`), where `"go"` (`6.282s`, `326.0 img/s`, `3.068 ms/img`) trailed `onnx:cpu` (`5.649s`, `362.6 img/s`, `2.758 ms/img`), revealed five compounding bottlenecks — all 32 convolutions took only `1.04 ms/img`, while surrounding ops burned `2.43 ms/img`:
1. **Scalar, single-threaded `execBinaryNCHWc` (`Sub` = 37.5% / `1.30 ms/img`)**: `execBinaryNCHWc` ran a pure scalar loop with a per-pixel `switch`, heap-allocated `paddedC` on every call, and checked `B*cBlocks*hw >= 8192` (missing `*cBlk`), keeping `[1, 512, 3, 80]` (`122,880` floats) single-threaded.
2. **`OpTypeDiv` and `OpTypeIdentity` broke `NCHWc` layout propagation (`Transpose` = 16.9% / `0.59 ms/img`, 63 reorders/step)**: every decomposed `BatchNormalization` (`Sub → Div → Mul → Add → HardSwish`) ran `Sub` in `NCHWc`, exited to `NCHW` before `Div`, and re-entered `NCHWc` before the next `Conv`.
3. **Unfolded `Conv → BatchNormalization → HardSwish` chains**: `fuseConvPostOps` only matched `Add(bias) → Add(residual) → Activation`, missing constant per-channel affine chains (`Sub(mean) → Div(Sqrt(Add(var, eps))) → Mul(scale) → Add(bias)`), preventing both zero-cost weight folding and subsequent `HardSwish` fusion.
4. **Full-tensor second-pass `applyGenericActivationNCHWc` + unbalanced `1×1` `pixTile` (`~200 µs/img`)**: fused `HardSwish` ran a second `ParallelizeChunks` wave over the entire output tensor on all 27 convs; `execPointwise1x1` tiled `hw=400` (`5×80`) as `384 + 16` pixels (`24:1` load imbalance) and woke workers for tiny `hw=1` SE-block convs (`16K–65K` MACs).
5. **Scalar `GlobalAveragePool` (`ReduceWindow` = `100 µs/img`) and Go-bounds-checked `5×5` depthwise (`convNCHW16cDepthwiseGenericPlaneAVX512` = `0.85s` CPU / `~193 µs/img`)**: `execReduceWindowNCHWc` didn't reuse `ks.ReduceSumBlock` for full-spatial `outH=1, outW=1` sum pooling, and `5×5` depthwise reloaded all 25 weights per 4 pixels.

#### Changes Made
- **Vectorized `NCHWc` binary ops, `Div`, `Identity` pass-through & `GlobalAveragePool`** (`conv/nchwc_ops_simd.go`, `conv/nchwc_ops.go`, `conv/nchwc_pass.go`):
  - Added portable Go 1.27 `simd.Float32s` kernels (`nchwcBinarySameShapeSIMD`, `nchwcBinaryChanBlockSIMD`) covering `Add`/`Sub`/`Mul`/`Div` across AVX-512, AVX2, and ARM64 NEON/SME (with stack-allocated `paddedC` and proper `1.0` tail-lane padding / tail-lane zeroing for unaligned-`C` `Div`), fixed the `*cBlk` parallelization threshold (`>= 32768` elements), propagated `NCHWc` through `OpTypeDiv` and `OpTypeIdentity`, and fast-pathed full-spatial `ReduceWindow(Sum)` directly into `ks.ReduceSumBlock`.
- **Compile-time `Conv + Constant Channel-Affine / BatchNorm` folding** (`internal/gobackend/conv_affine_fold.go`, `executable.go`, `conv/nchwc_pass.go`):
  - Added Stage 0 inside `fuseConvPostOps` to evaluate small pure-constant channel expressions in `float64` (`Constant`, `Reshape`, `Identity`, `BroadcastInDim`, `ConvertDType`, `Sqrt`, `Rsqrt`, `Neg`, `Abs`, `Add`, `Sub`, `Mul`, `Div`) and fold arbitrary constant per-channel affine chains directly into new constant kernel `W_eff` and bias `b_eff` nodes (for `Float32`, `Float16`, `BFloat16`, 1D/2D standard/pointwise/grouped/depthwise convs, static & dynamic batch), immediately unlocking Stage 2/3 residual and `FusedActivation`/`Clamp` fusion. Also unwrapped `Reshape`/`Identity` views when caching constant biases in `nchwc_pass.go`.
- **Per-tile L1-hot generic activations & balanced `1×1` pixel tiling** (`conv/nchwc.go`):
  - Passed resolved `activations.InPlaceFn[float32]` directly into `execPointwise1x1`, `execDepthwise`, `execStandard`, `execConcat1x1`, and `execStem` so `HardSwish`/`SiLU`/`GELU` run in-place on each worker's L1D-hot tile (eliminating 27 extra `ParallelizeChunks` barriers on `PP-LCNet`).
  - Balanced `execPointwise1x1` pixel tiling (`(hw + numPixTiles - 1) / numPixTiles` rounded to 8 pixels) to target `2 × MaxParallelism` tasks when `hw >= 128`, and added a `100K` MAC / `16K` work single-thread floor to skip worker wake-ups on tiny `hw=1` SE layers.
- **Single-pass `kW=5` depthwise kernels across AVX-512, AVX2, and ARM64 NEON/SME** (`conv/avx512/nchwc_dw5x5_amd64.{go,s}`, `conv/avx2/nchwc_dw5x5_amd64.{go,s}`, `conv/neon/nchwc_dw5x5_arm64.go`):
  - Added single-pass row-looping `kW=5` (`s=1,2`, arbitrary `kyCount >= 1` so top/bottom border rows and `H=3`/`H=5` planes hit the fast path) assembly kernels for AVX-512 (`8/4/1`-pixel unrolled in 18 ZMMs, zero spills) and AVX2 (`4/1`-pixel unrolled in 14 YMMs, zero spills), plus `unsafe.Pointer` NEON `NCHW8c`/`NCHW16c` kernels.
- **Discarded experiments**:
  - *`ky`-outer multi-pass Go `archsimd` `kW=5` kernel*: looping `ky` outside `outX` stored and reloaded `outRow` `kH` times (`470ms` of `760ms` CPU spent in `storeOut`), replaced by the single-pass assembly kernel above (`1,225 GFlops/s` on `DW5x5_S1_4x`).
  - *Aggressive `ParallelizeChunksUpTo` worker capping (`totalMACs / 400K`)*: regressed `PP-LCNet` `batch=1` by `+88 µs/img` (`699 → 787 µs`) because partial waves disable worker-affine scheduling and under-utilized `DW5x5` / `Conv.31`; replaced with a simple single-thread floor (`< 100K` MACs).

#### Results
- **`PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx` (Ryzen 9 9950X3D, AVX-512, `GOEXPERIMENT=simd`, `-preload`, exact ArgMax parity vs `onnx:cpu` with `max |logit diff| = 2.38e-7`)**:
  - **`batch=1` (`-limit=2048`)**: `6.282s` (`326.0 img/s`, `3.068 ms/img`) → `3.115s` (`657.6 img/s`, NCHWc binary/Div/Identity/GlobalPool) → `1.996s` (`1,026 img/s`, Conv+BN folding) → **`1.404s` (`1,459.0 img/s`, `685 µs/img`)** — **`4.47×` faster than baseline**, **`4.02×` faster than `onnx:cpu`** (`5.649s`, `362.6 img/s`, `2.758 ms/img`). Executed ops dropped `360 → 82`, `Transpose`s dropped `63 → 1`/step, and activation traffic dropped `7×` (`15.3 → 2.2 GiB` / 200 steps). (Pinning to 1 CCD via `taskset -c 0-7` reaches `1.276s` / `1,605 img/s` / `623 µs/img`.)
  - **`batch=16` (`-limit=256`)**: `198ms` (`1,295 img/s`) → **`79ms` (`3,242.7 img/s`, `4.93 ms/batch`)** — **`2.51×` faster than baseline**, **`7.41×` faster than `onnx:cpu`** (`585ms`, `437.7 img/s`).
- **Bonus wins across other ONNX vision models (`Ryzen 9 9950X3D`, `Float32`, `-limit=512 -batch=16 -warmup=5 -preload`, 16/16 ArgMax parity)**:
  - `MobileNetV3-Small`: `122ms` (`4,203 img/s`) → **`97ms` (`5,278 img/s`, `+25.6%`, `2.23×` faster than ORT `216ms`)**
  - `MobileNetV2`: `338ms` (`1,514 img/s`) → **`326ms` (`1,569 img/s`, `+3.6%`, `1.25×` faster than ORT `408ms`)**
  - `PP-OCRv6_small_det_onnx`: `682ms` (`751 img/s`) → **`660ms` (`775 img/s`, `+3.3%`, `1.72×` faster than ORT `1.137s`)**
  - `MobileNetV4-Small`: `127ms` (`4,046 img/s`) → **`125ms` (`4,085 img/s`, `+1.0%`, `1.36×` faster than ORT `170ms`)**
- **Cross-architecture `DW5x5_S1_4x:16x192x18x18` microbenchmark**:
  - **Ryzen 9 9950X3D (AVX-512)**: `542 µs` → **`162.6 µs` (`1,225 GFlops/s`, `3.33×` faster)**
  - **Intel Core i9-12900K (`wallabi`, native AVX2)**: `679 µs` → **`314.1 µs` (`633.8 GFlops/s`, `2.16×` faster)**
  - **Apple M6 (`pea`, ARM64 NEON+SME)**: `1.72 ms` → **`1.36 ms` (`146.0 GFlops/s`, `+26%`)**

### Phase 11: Quantized Vision (`q8`/`int8`/`uint8`) Pipeline Fusions, SIMD `ConvertDType`/`Round`, Parallel `ReduceAll`, and `Int32` Conv Optimizations

#### Bottlenecks Identified (`onnx-community/mobilenetv3_small_100.lamb_in1k:q8`, `batch=16`, Ryzen 9 9950X3D)
Profiling `MobileNetV3-Small:q8` (`29.82 ms/batch` profiled / `28.91 ms/batch` steady-state, `10.1 GiB` intermediate output across 10 steps) revealed four major hotspots around `DynamicQuantizeLinear` + `ConvInteger`:
1. **Unfused `DynamicQuantizeLinear` / `QuantizeLinear` & `ConvInteger` prep/dequant chains (`~17.7 ms/batch`, >55% of total time)**:
   - Every `DynamicQuantizeLinear` ran 5 separate full-tensor `Float32` passes (`Div → Round → Add → Clamp → ConvertDType(f32→u8)`) with scalar `ConvertDType` (`8.52 ms`, 27.9%) and scalar `math.RoundToEven` (`2.20 ms`, 7.2%), plus 5 DRAM round-trips and scheduler barriers.
   - Every `ConvInteger` ran separate `ConvertDType(u8/i8→i32) → Sub(zp)` on inputs and `ConvertDType(i32→f32) → Mul(scale) → Add(bias)` on outputs.
2. **Single-threaded `ReduceAll` on dynamic-shape tensors (`ReduceMax + ReduceMin = 3.54 ms/batch`, 11.6%)**:
   - `ReduceAll` ran single-threaded regardless of size, and `canExecuteReduceSIMD` didn't recompute `ReduceConfig` from concrete `operand.RawShape` when the graph node had a dynamic batch dimension.
3. **`Int32` Depthwise & `1×1` Pointwise `ConvGeneral` (`9.15 ms/batch`, 29.9%)**:
   - `dwPlaneInt32SIMD` fell back to 100% scalar whenever `outW < vLen` (`7×7`, `14×14` on AVX-512) and for all `strideW == 2` depthwise layers; `gemmInt32SIMD` fell back to 100% scalar for `N == 1` (`conv_head` `[16, 1024, 1, 1]` and Squeeze-and-Excite `1×1` convs) and used only 8 accumulators (`4×2`).

#### Changes Made
- **Bit-exact `QuantizeFusion` graph transformation** (`internal/gobackend/ops/fuse_quantize{,_simd,_amd64,_arm64}.go`, priority 80):
  - **Fused `QuantizeLinear`**: fuses `ConvertDType(Clamp(lo, [Add(] Round(Div|Mul(x, scale)) [, zp)], hi), Uint8|Int8)` into a single parallel SIMD pass across AVX-512 (64 elems/iter via `VRNDSCALEPS` + `VPMOVDB`), AVX2 (16 elems/iter via `VROUNDPS` + `VPACKSSDW`/`VPSHUFB`/`VPERMD`), and ARM64 NEON (16 elems/iter via `VFRINTN` + `VXTN`/`VZIP1`/`VTBL`).
  - **Fused `ConvertSubScalarInt32`**: fuses `Sub(ConvertDType(x_u8_or_i8, Int32), scalar_zp)` into a single parallel AVX-512/AVX2/NEON pass.
  - **Fused `DequantizeInt32Affine`**: fuses `[Add(] Mul(ConvertDType(x_i32, Float32), scale) [, bias)]` (scalar or single-axis per-channel, supporting NCHW planes, NHWC/`inner==1`, and dynamic batch) into a single parallel portable `simd.Int32s`/`simd.Float32s` pass (with explicit `float32(...)` conversion in scalar tails to prevent ARM64 FMA contraction).
- **SIMD `ConvertDType` for quantized int/float pairs** (`ops/convertdtype_simd{,_amd64,_arm64}.go`, `ops/convertdtype.go`):
  - Vectorized `Int32↔Float32` (portable `simd`, 4× unrolled) and `{Uint8,Int8}↔{Int32,Float32}` across AVX-512, pure AVX2, and ARM64 NEON, and lowered `convertDTypeMinParallelElems` (`262144 → 65536`).
- **SIMD `Round`, `Floor`, `Ceil`** (`ops/unaryops_round_{amd64,arm64}.go`):
  - Vectorized `Float32`/`Float64` (4× unrolled) and `Float16`/`BFloat16` (1024-elem L1-tiled) across AVX-512 (`*Scaled(0)`), AVX2 (`Round`/`Floor`/`Ceil`), and ARM64 NEON (`VFRINT*`).
- **Parallel `ReduceAll` & dynamic-shape `ReduceConfig` resolution** (`ops/reduce_simd.go`):
  - Added `runReduceAllSIMD` (zero-alloc `[256]T` stack partials, parallelized for `n >= 65536`) and `resolveReduceSIMDConfig` across `ReduceSum`, `ReduceMax`, `ReduceMin`, and `ReduceProduct`.
- **`Int32` `ConvGeneral` depthwise & GEMM optimizations** (`conv/int32.go`, `conv/int32_simd.go`):
  - Added worker-pooled (`sync.Pool` of `*[8192]int32`) zero-padded L1 scratch buffer for `strideW == 1` depthwise with a 4-row-unrolled narrow-plane fast path (`outW <= vLen`, covering `7×7` and `14×14` with zero border branches), plus even/odd half-row deinterleaving (`dwPlaneInt32Stride2SIMD`) for `strideW == 2`.
  - Widened `gemmInt32SIMD` to `6×(2*vLen)` (12 accumulators) and added a 4-row vectorized `K`-dot-product fast path for `N == 1`.
- **Discarded / caught issues during profiling**:
  - *Per-worker stack `var scratchBuf [8192]int32` passed to `planeFn` closure*: escaped to heap as a 32 KiB large object (`runtime.mallocgcLarge` + `mheap` lock contention), regressing `7×7` depthwise `0.29 → 1.27 ms/b`; replacing with a `sync.Pool` of `*[8192]int32` eliminated all allocations and dropped `7×7` depthwise to `0.18 ms/b`.

#### Results (`Ryzen 9 9950X3D`, AVX-512, `GOEXPERIMENT=simd`, `-limit=128 -warmup=3 -preload`)
- Intermediate activation traffic on `MobileNetV3-Small:q8` dropped **`61%`** (`10.1 GiB → 3.9 GiB` / 10 steps) with `16/16` ArgMax parity (`max |logit diff| = 4.41e-5` vs `onnx:cpu`).

| Model | Batch | `go` Before (Phase 10) | **`go` After (Phase 11)** | Speedup | `onnx:cpu` (ORT) | **`go` vs `onnx:cpu`** |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| `MobileNetV3-Small:q8` | 16 | `28.91 ms` (`554 img/s`) | **`12.87 ms` (`1,243 img/s`)** | **`2.25×`** | `47.07 ms` (`340 img/s`) | **`3.66×` faster** |
| `MobileNetV3-Small:q8` | 1 | — | **`1.86 ms` (`538 img/s`)** | — | `5.34 ms` (`187 img/s`) | **`2.87×` faster** |
| `MobileNetV4-Small:q8` | 16 | `40.67 ms` (`393 img/s`) | **`19.68 ms` (`813 img/s`)** | **`2.07×`** | `54.27 ms` (`295 img/s`) | **`2.76×` faster** |
| `MobileNetV2:q8` | 16 | `97.71 ms` (`164 img/s`) | **`44.67 ms` (`358 img/s`)** | **`2.19×`** | `184.94 ms` (`87 img/s`) | **`4.14×` faster** |
| `ConvNeXt-Tiny-224:q8` | 16 | `169.7 ms` (`94 img/s`) | **`81.30 ms` (`197 img/s`)** | **`2.09×`** | `341.89 ms` (`47 img/s`) | **`4.21×` faster** |

- **Apple M6 (`pea`, ARM64 NEON+SME, `batch=16`, `-limit=64 -warmup=3 -preload`)**: `MobileNetV2:q8` `p50` dropped **`170 ms → 108.0 ms/batch`** (**`1.57×` faster**, **`2.02×` faster than ORT `218 ms`**), and `MobileNetV3-Small:q8` runs at **`23.5 ms/batch`** (`677 img/s`).

---

## `While` Control-Flow & Closure Execution Overhead (2026-12-20)

### Bottlenecks Identified
Benchmarking a 200-iteration counted `While` loop (`for i := 0; i < 200; i += 1 { acc += delta }`) on `gobackend` (Ryzen 9 9950X3D) revealed `1,542 ns/iter` and `29.2 allocs/iter` (`1,200 B/iter`) at `vecLen=1`:
1. **`executeParallel` on tiny / non-branching closures (`~1,150 ns/iter`, `24 allocs/iter`)**: Under `OpsExecutionDynamic`, single-op `cond` (`i < limit`) and `body` (`acc += delta` + independent scalar `i += 1`) both ran `executeParallel`, allocating channels and `sync.OnceFunc` closures and waking an inter-op worker goroutine just to execute `i += 1`.
2. **Per-call `nil`-donate slice allocations (`2 allocs/call`)**: `FunctionExecutable.executeWithProfile` allocated `make([]bool, len(inputs))` / `make([]bool, len(capturedInputs))` whenever `donate`/`donateCaptures` were `nil`.
3. **Full `FunctionExecutable` dispatch for simple counted-loop `cond` (`~150 ns/iter`, `2–3 allocs/iter`)** and non-short-circuiting `LogicalAnd(i < limit, someCond)` evaluating `someCond` even on the final iteration when `i >= limit`.
4. **Discarded idea — eliminating `i += step` in `body`**: Measurements showed `Add(i, 1)` itself only costs `~15–20 ns/iter` and `~0 allocs` because `execWhile` already donates `state` buffers to `bodyFn` so `execAdd` updates `i` in-place; rewriting `body` outputs to skip `Add` was not worth the complexity.

### Changes Made
- **Compile-time `worthParallelExecution` analysis & zero-alloc nil-donate handling** (`internal/gobackend/executable.go`):
  - `initParallelPlan()` computes `worthParallelExecution` via a reverse-schedule bottom-up pass marking non-trivial subtrees (`isTinyInterOpNode` excludes simple static ops with `<= 64` elements on all inputs and output). Under `OpsExecutionDynamic`, functions with `< 2` concurrent non-trivial branches execute sequentially without channel/worker overhead (explicit `OpsExecutionParallel` still runs `executeParallel`).
  - Removed `make([]bool, ...)` allocations when `donate` / `donateCaptures` are empty.
- **Counted-loop `cond` optimization pass** (`internal/gobackend/passes/while_cond.go`, `internal/gobackend/ops/while.go`, `internal/gobackend/closure.go`):
  - `passes.WhileCondOptimization` (registered at priority 70) detects scalar bound comparisons `state[c] <cmp> limit` (either operand order; `<`, `<=`, `>`, `>=`, `==`, `!=`; signed/unsigned ints & float32/float64; `limit` from `Constant`, `CapturedValue`, or `[ConvertDType(]DynamicDimensionSize(captured, axis)[)]`) either as the sole `cond` output or as a conjunct inside a `LogicalAnd` tree, attaching an immutable `*ops.FastWhileCond` to `ops.WhileNode.FastCond`.
  - Pure counted loops evaluate the comparison directly in Go without calling `condFn`; `LogicalAnd` loops short-circuit immediately on loop exit without evaluating remaining `cond` ops. Falls back to `condFn` when `NoOps` or profiling is active.

### Results (`for i := 0; i < 200; i += 1 { acc += delta }`, Ryzen 9 9950X3D)

| `vecLen` | `While` Before | **`While` After** | Speedup | Allocs/iter | Bytes/iter | Unrolled `Add` Reference |
| ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `1` | `1,542.4 ns/iter` | **`223.9 ns/iter`** | **`6.89×`** | `29.2 → 3.1` | `1,200 → 36 B` | `97.8 ns/iter` |
| `1024` | `1,441.2 ns/iter` | **`255.6 ns/iter`** | **`5.64×`** | `29.2 → 3.1` | `1,220 → 57 B` | `124.9 ns/iter` |
| `65536` | `3,397.7 ns/iter` | **`2,101.1 ns/iter`** | **`1.62×`** | `29.2 → 3.1` | `2,521 → 1,352 B` | `1,960.1 ns/iter` |

---

## SLANet-plus (`While` Loop, Small Non-Transposed MatMul `M < 4`, `ArgMax`/`FusedTopK`, and Loop-Invariant Code Motion) (2026-12-20)

### Benchmark Setup (Fair Warmed-Up Measurement)
Benchmarking `ms://RapidAI/RapidTable` (`slanet-plus.onnx`, PaddleOCR table-structure recognition: CNN backbone + opset-14 `Loop` GRU/attention decoder) on **AMD Ryzen 9 9950X3D (16 cores, AVX-512 / AVX2)** comparing pure warmed-up `exec.Call` (`go` backend) vs pure warmed-up `session.Run` (ORT 1.32.0 CPU), with 3 warmup runs and 20 timed iterations (`batch=1`, `batch=2`) / 10 timed iterations (`batch=16`):
- `batch1_488`: `[1, 3, 488, 488]` → `[1, 10, 8]` + `[1, 10, 50]` (9 decoder loop iterations)
- `batch2_488`: `[2, 3, 488, 488]` → `[2, 18, 8]` + `[2, 18, 50]` (17 decoder loop iterations)
- `batch16_488`: `[16, 3, 488, 488]` → `[16, 103, 8]` + `[16, 103, 50]` (102 decoder loop iterations)

*(Note: `onnx-gomlx/modeltests` previously made `slanet-plus` look much slower on `go` (`83.5 ms`) because its `Infer` column measures cold execution including double static graph compilation `~49 ms` + input RNG generation `~6.9 ms` + file I/O, whereas ORT benchmarks measure warmed-up `session.Run`.)*

### Step-by-Step Bottlenecks & Changes

#### Step A: AVX-512 & AVX2 Small Non-Transposed MatMul Remainder Rows (`M % 4 != 0`)
- **Bottleneck**: `avx512SmallFloat32NonTransposedAsm` (`internal/gobackend/dot/matmul/avx512/small_nontransposed.go`) and `avx2SmallFloat32NonTransposedAsm` (`.../avx2/small_nontransposed.go`) — and their generated `bf16`/`f16`/`f64` variants — only executed the 4-row SIMD ASM microkernels for `row+3 < lhsCrossSize`. Any remainder rows (`M % 4 != 0`, i.e. 100% of `M ∈ {1, 2, 3}`) fell into a scalar, single-threaded, cache-hostile `for col { for k { rhs[k*N+col] } }` loop (~3.5 GFLOP/s; `[2,256]×[256,768]` took `223 µs`).
- **Change**: Routed partial row blocks (`remRows ∈ {1, 2, 3}`) through the existing 4-row SIMD ASM tiles (`4×64`/`4×16` AVX-512, `4×16`/`4×8` AVX2, `4×32`/`4×8` and `4×8`/`4×4` for `f64`) by clamping input row pointers (`min(row+r, M-1)`) and writing unused output rows to a stack `dummyOut` buffer (matching `neon/small_nontransposed.go` and `avx512/small_transposed.go`). Regenerated `gen_small_nontransposed_{bf16,f16,f64}.go`.
- **Gain (isolated `DotGeneral`, `go:ops_sequential`)**: `batch1_488` `3.09 ms → 0.65 ms` (**`4.75×`**), `batch2_488` `10.96 ms → 1.60 ms` (**`6.85×`**). End-to-end `batch2_488` dropped `22.08 ms → 16.33–16.71 ms` on AVX-512 (`24.36 ms → 18.93 ms` on AVX2).

#### Step B: Direct `ArgMinMax` in `onnx-gomlx` + Native `FusedTopK` in `gobackend`
- **Bottleneck**: `onnx-gomlx`'s `convertArgMinMax` (`onnx-gomlx/internal/onnxgomlx/ops/ranking.go`) lowered ONNX `ArgMax`/`ArgMin` via `graph.TopK(operand, 1, axis)`, and `gobackend` lacked `FusedTopK`, causing `TopK` to fall back to closure-based `SortFunc`. On `batch16_488` (102 loop steps), this executed **521,659 scalar `GreaterThan` closure calls per inference** (`157.9 ms`, >60% of total runtime; `3.36 ms` on `batch2_488`).
- **Change**:
  - Updated `onnx-gomlx` `convertArgMinMax` to lower directly to `graph.ArgMax`/`graph.ArgMin` (`compute.OpTypeArgMinMax`, natively supported across `go`, `xla`, `onnx`, and `cuda` with matching first-index tie-breaking) plus `InsertAxes` when `keepdims=1`.
  - Implemented native `FusedTopK` in `gobackend` (`internal/gobackend/fusedops/topk.go`, enabled `compute.OpTypeFusedTopK` in `capabilities.go`), supporting all sortable dtypes (`ints`, `uints`, `floats`, `Float16`, `BFloat16`), dynamic shapes, NaN-last / lower-index tie-breaking, O(N) `k=1` scan, insertion-sorted stack buffer for `k <= 16`, bounded heap for `k*4 < N`, and parallelization over slices.
- **Gain**: `batch16_488` dropped **`252.22 ms → 157.20 ms`** (**`-95.0 ms` / `1.60×`**, AVX2 `287.62 ms → 193.19 ms`), `batch2_488` dropped **`16.71 ms → 14.04 ms`** (beating ORT CPU `15.45 ms`), `batch1_488` dropped to **`7.49 ms`** (min `5.80 ms`).

#### Step C: `While` Pass-Through State Elimination & Loop-Invariant Code Motion (`WhileLoopInvariantMotion`)
- **Bottleneck**: `paddle2onnx` passes 18 constant weights and the CNN feature map (`transpose_0.tmp_0`) through the `Loop` as unchanged pass-through state variables (`body.Outputs[i] == body.Parameters[i]`). Inside the loop body, three expensive loop-invariant ops (`MatMul.0 [B,256,96]×[96,256]`, `Transpose(gru_cell_0.w_1 [768,256])`, `Transpose(gru_cell_0.w_0 [768,146])`) were recomputed on every iteration (9× / 17× / 102×; totaling `~21 ms/iter` in `batch16_488`).
- **Change**: Added `passes.WhileLoopInvariantMotion` (`internal/gobackend/passes/while_licm.go`, priority 110 — before fusion passes and `WhileCondOptimization`) and `Function.CompactUnusedCaptures()` (`internal/gobackend/closure.go`):
  1. **Pass-through state elimination**: detects `body.Outputs[i] == body.Parameters[i]` (keeping `>= 1` state slot), rewires outer uses of `While` output `i` directly to `initialState[i]`, rewires inner `cond`/`body` (and nested closure) uses to `CapturedValue(initialState[i])`, and compacts the `While` state tuple (`32 → 14` states on `slanet-plus`).
  2. **Loop-invariant code motion (LICM)**: after sorting `body`, marks pure non-trapping loop-invariant subgraphs in `body` (whose inputs are constants, captures, or other invariant ops), hoists the transitive closure feeding invariant frontier nodes into `parentFn` before `While` (processing innermost closures first so nested loops propagate outward), rewires `body` to capture the hoisted results, and compacts unused captures.
- **Gain**: All 3 invariant ops (`MatMul.0`, `Transpose.2`, `Transpose.4`) now execute **once** instead of 9×/17×/102× (`~21 ms → <0.2 ms` in `batch16_488`). End-to-end `batch16_488` dropped **`157.20 ms → 141.25 ms`** (AVX2 `193.19 ms → 174.32 ms`), `batch2_488` dropped **`14.04 ms → 13.46 ms`**, `batch1_488` dropped **`7.49 ms → 6.51 ms`** (min `4.34 ms`).

### Cumulative Results (`slanet-plus.onnx`, Ryzen 9 9950X3D, warmed-up median latency)

#### AVX-512 (`go` default, `parallelism=16`) vs ORT 1.32.0 CPU

| Case | Baseline (`go`) | After A (Small MatMul) | After A+B (`ArgMax`/`TopK`) | **After A+B+C (`WhileLICM`)** | Total Speedup | ORT 1.32.0 CPU | **`go` vs ORT** |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `batch1_488` (9 steps) | `6.95–9.18 ms` *(seq `11.79 ms`)* | `7.93 ms` *(seq `9.07 ms`)* | `7.49 ms` *(min `5.80 ms`)* | **`6.51 ms`** *(min `4.34 ms`)* | **`1.4–1.8×`** | `8.59 ms` | **`1.32×` faster** |
| `batch2_488` (17 steps) | `22.08 ms` *(seq `27.73 ms`)* | `16.71 ms` *(seq `18.35 ms`)* | `14.04 ms` | **`13.46 ms`** *(min `12.91 ms`)* | **`1.64×`** | `15.45 ms` | **`1.15×` faster** |
| `batch16_488` (102 steps) | `252.43 ms` | `252.22 ms` | `157.20 ms` | **`141.25 ms`** *(min `135.95 ms`)* | **`1.79×`** | `200.11 ms` | **`1.42×` faster** |

#### AVX2 (`GOMLX_GO_SIMD_AVX512=0`) vs ORT 1.32.0 CPU

| Case | Baseline (AVX2) | After A | After A+B | **After A+B+C** | Total Speedup | ORT 1.32.0 CPU | **`go` (AVX2) vs ORT** |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `batch1_488` (9 steps) | `10.67 ms` | `9.48 ms` | `8.92 ms` | **`8.39 ms`** | **`1.27×`** | `8.59 ms` | **`1.02×` faster** |
| `batch2_488` (17 steps) | `24.36 ms` | `18.93 ms` | `16.92 ms` | **`15.47 ms`** | **`1.57×`** | `15.45 ms` | **`1.00×` (parity)** |
| `batch16_488` (102 steps) | `288.44 ms` | `287.62 ms` | `193.19 ms` | **`174.32 ms`** | **`1.65×`** | `200.11 ms` | **`1.15×` faster** |

---

## PP-FormulaNet_plus-M (`opendatalab/MinerU-4_models_onnx`: HGNetV2 Encoder + 6-Layer MBart Autoregressive `Loop` Decoder) (2026-12-20)

### Benchmark Setup
Benchmarking `opendatalab/MinerU-4_models_onnx` (`MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx`, 174-conv HGNetV2 encoder + 1,064-node 6-layer MBart autoregressive `Loop` decoder with 50,000-vocab `lm_head`, 24 decode steps) on **AMD Ryzen 9 9950X3D (16 cores, AVX-512, `parallelism=16`)**, comparing pure warmed-up `exec.Call` (`go` static and dynamic batch modes) vs pure warmed-up `session.Run` (ORT 1.32.0 CPU), with **5 warmup rounds** and **10 timed iterations** per case (`batch1_384`: `[1, 1, 384, 384] -> [1, 24]`; `batch2_384`: `[2, 1, 384, 384] -> [2, 24]`):

- **ORT 1.32.0 CPU reference**: `batch1_384` median **`107.26 ms`** (`min 106.45 ms`), `batch2_384` median **`155.99 ms`** (`min 154.52 ms`), total median **`263.24 ms`**.
- **Baseline (`go` before optimizations)**:
  - `static`: `batch1_384` **`188.34 ms`** (`1.76×` slower), `batch2_384` **`231.55 ms`** (`1.48×` slower), total **`419.89 ms`** (`1.60×` slower).
  - `dynamic`: `batch1_384` **`190.74 ms`** (`1.78×` slower), `batch2_384` **`233.39 ms`** (`1.50×` slower), total **`424.13 ms`** (`1.61×` slower).

### Step 1: Narrow-`M` Column-Parallel Small MatMul + Zero-Pack Narrow-`M` Routing (`avx512`, `avx2`, `neon`)
- **Bottleneck**:
  1. In `small.go` (`avx512`, `avx2`, `neon`), single-batch (`batchSize == 1`) small matmul only parallelized across `lhsCrossSize >= 8`. For autoregressive decode (`M ∈ {1, 2}`), all MBart decoder `fc1` (`[1, 512]×[512, 2048]`), `fc2` (`[1, 2048]×[2048, 512]`), and `q/k/v/out_proj` (`[1, 512]×[512, 512]`) ran strictly single-threaded (`~90 ms/run` on 1 of 16 cores).
  2. `lm_head` (`[1, 512]×[512, 50000]`, 25.6M FLOPs) exceeded `SmallMatMulSizeThreshold` and entered `avx512LargeFloat32` without a pre-packed `RHSConstantData` cache (weights are `model.Variable` parameters), causing `avx512PackRHSFullStripsAsm` to copy and repack the 102 MB weight matrix on all 23 decode steps (**31.3% of total CPU cycles** vs 1.2% in the M=1 compute kernel).
- **Change**:
  - Extracted column-range entrypoints (`*NonTransposedColsAsm` and `*TransposedColsAsm`) in `internal/gobackend/dot/matmul/{avx512,avx2,neon}/small_{nontransposed,transposed}.go` (also upgrading `avx2/small_transposed.go` remainder rows `M % 4 != 0` from scalar to the 4-row ASM tile with stack `tmpOut`).
  - Added single-batch column-parallel (`N`-split) dispatch in `{avx512,avx2,neon}/small.go` aligned to tile widths (`64`/`32` AVX-512, `32`/`16` AVX2, `16`/`8` NEON).
  - Updated `{avx512,avx2,neon}/router.go` (including `smeRouter`) so narrow-`M` single-batch calls (`batchSize == 1 && lhsCrossSize <= 4`) without a pre-packed cache route directly to the zero-pack column-parallel small kernel instead of packing RHS.
  - Verified with `-race` on AVX-512 (`galactica`), native AVX2 (`wallabi`), and Apple M6 ARM64 NEON+SME (`pea`).
- **Results (`PP-FormulaNet_plus-M`, Ryzen 9 9950X3D, AVX-512, 5 warmup / 10 iters)**:
  - `DotGeneral` total wall time (5 runs): **`630.4 ms → 425.0 ms`** (`1.48×` faster); `fc1`/`fc2` **`18.7 ms → 9.4 ms`** (`2.0×`); `k_proj`/`v_proj` **`7.5 ms → 4.4 ms`** (`1.7×`); `lm_head` **`178.2 ms → 166.6 ms`** (saturating ~70.6 GB/s DDR5 read bandwidth with zero RHS packing).
  - End-to-end `static`: `batch1_384` **`188.34 ms → 156.01 ms`** (`-32.3 ms`, `1.21×` faster; `1.45×` vs ORT), `batch2_384` **`231.55 ms → 199.77 ms`** (`-31.8 ms`, `1.16×` faster; `1.28×` vs ORT), total **`419.89 ms → 355.78 ms`** (`1.35×` vs ORT).
  - End-to-end `dynamic`: `batch1_384` **`190.74 ms → 164.16 ms`**, `batch2_384` **`233.39 ms → 210.08 ms`**, total **`424.13 ms → 374.23 ms`** (`1.42×` vs ORT).

### Step 2: 64-Byte-Aligned NCHWc Parameter-Kernel Packing Cache
- **Bottleneck**: `optimizeNCHWc` (`internal/gobackend/conv/nchwc_pass.go`) only pre-packed `data.cachedW` when the kernel node was `OpTypeConstant`. In `onnx-gomlx` and `ml/model.Store`, model weights are passed as `OpTypeParameter` / `OpTypeCapturedValue` buffers (`NewSharedBuffer` or `BufferFromFlatData`), so all 174 HGNetV2 convolution kernels were re-packed from scratch on every inference (`packKernelStandardNCHWc` → `reorderBlockToNCHW16cAVX512` took `0.79s` / `11.6%` of total CPU cycles).
- **Change**:
  - Added monotonic `version atomic.Uint64` and `isShared atomic.Bool` tracking to `gobackend.Buffer` (`buffers.go`, `activation_arena.go`), initialized on creation/pool reuse and bumped on internal mutations (`Fill`, `MutableBytes`, `Data`, `Finalize`, `PutBuffer`).
  - Added lock-free `atomic.Pointer[nchwcPackedCache]` on `nchwcConvData` (`conv/nchwc.go`, `conv/nchwc_pass.go`) enabled when `node.Inputs[1]` is `OpTypeParameter` or `OpTypeCapturedValue`. Non-shared buffers validate in `O(1)` via `(bufPtr, version)`; shared buffers (`NewSharedBuffer`, which may be mutated externally via raw slice) additionally verify a parallelized hardware-accelerated `hash/maphash` content digest so in-place mutations always invalidate cleanly.
  - Allocated cached packed kernels (`cachedW` and `paramWCache`) 64-byte aligned (`allocAlignedFloat32`) to avoid AVX-512 split-cache-line loads (unaligned `make([]float32)` regressed `convNCHW16cRow32AVX512Asm` by ~5 ms; 64B alignment recovered it completely).
  - Added `TestConvNCHWcParamKernelCacheInvalidation` in `gobackend/conv_nchwc_test.go` covering shared-buffer in-place mutation invalidation and non-shared replacement buffers.
- **Results (`PP-FormulaNet_plus-M`, Ryzen 9 9950X3D, AVX-512, 5 warmup / 10 iters)**:
  - `packKernelStandardNCHWc` dropped **`0.79s → 0.00s` CPU** (`memHashAES` verification for shared buffers adds `0.21s` CPU).
  - End-to-end `static`: `batch1_384` **`156.01 ms → 150.82 ms`** (`min 145.43 ms`, `-5.2 ms`), `batch2_384` **`199.77 ms → 194.44 ms`** (`min 184.24 ms`, `-5.3 ms`), total **`355.78 ms → 345.26 ms`** (`1.31×` vs ORT).
  - End-to-end `dynamic`: `batch1_384` **`164.16 ms → 162.85 ms`**, `batch2_384` **`210.08 ms → 209.62 ms`**, total **`374.23 ms → 372.47 ms`** (`1.41×` vs ORT).

### Step 3: ONNX Subgraph Fusion (`ConvertSubGraph`) + `FusedAttentionQKVProjection` Runtime-Weight Fast Path & Tile-Aligned Small MatMul Chunking
- **Bottleneck**:
  1. `onnx-gomlx`'s fusion pass (`detectFusionPatterns`) only ran on the root `GraphProto`, skipping all `Loop` and `If` subgraph bodies (including the entire 6-layer MBart autoregressive decoder loop in `PP-FormulaNet_plus-M`, leaving `q/k/v_proj`, `MatMul+Add` dense layers, and 6-op decomposed `GELU` unfused).
  2. Enabling subgraph fusion immediately exposed three `gobackend` bottlenecks affecting all runtime `Parameter`/`CapturedValue` models:
     - **`FusedAttentionQKVProjection` (`fusedops/attentionqkv.go`)**: when `wQKV` is a runtime parameter/captured variable (`wConstantData == nil`), `qkvExecMatmul` / `qkvExecMatmulHalf` copied the entire `[K, qDim+2*kvDim]` weight matrix (`3 MiB × 690 calls = 2.07 GB` over 5 runs) single-threaded via `qkvSplitWeights` on every call before running 3 separate matmuls — causing an initial **+22 ms regression** (`batch1_384` `150.8 → 173.0 ms`, `FusedAttentionQKVProjection` `132.9 ms` wall / `164.5 ms` CPU).
     - **`*LargeMulti*` (`dot/matmul/{avx512,avx2,neon}/large.go`)**: `ExecuteWithEpilogue` bypassed `router.go` for fused dense layers with bias/activation and lacked Step 1's `narrowMNoPack` bypass, causing unpacked narrow-`M` (`M <= 4`) `FusedDense`/`FusedMultiDense` layers above `SmallMatMulSizeThreshold` to re-pack RHS weights on every call.
     - **Unaligned column chunking (`dot/matmul/{avx512,avx2,neon}/small.go`)**: `ParallelizeChunks(rhsCrossSize, colsPerWorker, ...)` split `N` at arbitrary non-tile boundaries (e.g., `1536 / 16 = 96` on `wQKV`, forcing `64 + 16 + 16` = 3 K-passes per worker instead of 1–2; and `50000 / 16 = 3125` on `lm_head`, shifting 15/16 workers off 64B cache-line alignment).
- **Change**:
  - **`onnx-gomlx`** (`internal/onnxgomlx/{onnxgomlx,fusion,graph,variables}.go`, `fusion/subgraph_test.go`):
    - Added recursive subgraph fusion detection (`Model.SubGraphFusions`) across `Loop`/`If` subgraphs, honoring input/initializer shadowing, marking subgraph outputs as externally consumed, promoting synthesized `__fused_wQKV_*` initializers used by selected candidates to `rootGraph.Initializer` (and retaining them in `FreeUnusedVariables`), capturing fusion external inputs in `PrepareSubGraphCaptures`, and dispatching subgraph fusions in `ConvertSubGraph`.
  - **`compute`** (`internal/gobackend/fusedops/attentionqkv.go`, `fusedops/fusedops_test.go`, `dot/matmul/{avx512,avx2,neon}/{large,small}.go` + generated `bf16`/`f16`/`f64` variants):
    - In `qkvExecMatmul` / `qkvExecMatmulHalf`, when `wConstantData == nil && lhsCrossSize < inFeatures`, execute ONE combined `x @ wQKV` (`[M, K] × [K, qDim+2*kvDim]`) matmul (reusing a stack buffer for small `M*totalOut <= 4096`, or `tmpF32` for half-precision) and split the smaller `[M, totalOut]` output with fused bias addition (`qkvSplitOutputWithBias` / `qkvSplitOutputWithBiasHalf`), eliminating `qkvSplitWeights` completely.
    - Added `narrowMNoPack` to `{avx512,avx2,neon}/large.go` (`*LargeMulti*`) matching `router.go`.
    - Aligned column-parallel small matmul chunking in `{avx512,avx2,neon}/small.go` over `numTiles = ceil(rhsCrossSize / colAlign)` so every worker starts on an exact tile boundary (`64`/`32` AVX-512, `32`/`16` AVX2, `16`/`8` NEON).
    - Verified with `-race` on AVX-512 (`galactica`), native AVX2 (`wallabi`), and Apple M6 ARM64 NEON+SME (`pea`).
- **Results (`PP-FormulaNet_plus-M`, Ryzen 9 9950X3D, AVX-512, 5 warmup / 10 iters)**:
  - `FusedAttentionQKVProjection` dropped **`132.9 ms → 44.9 ms`** (**`2.96×` faster**); total executed ops over 5 runs dropped **`126,515 → 116,430`** (`-10,085` dispatches) and sum-of-ops dropped **`854.7 ms → 786.0 ms`** (`-8.0%`).
  - End-to-end `go` `static`: `batch1_384` **`150.82 ms → 149.76 ms`** (`min 145.12 ms`), `batch2_384` **`194.44 ms → 191.72 ms`** (`min 182.90 ms`), total **`345.26 ms → 341.48 ms`** (`1.30×` vs ORT).
  - End-to-end `go` `dynamic`: `batch1_384` **`162.85 ms → 162.18 ms`** (`min 156.46 ms`), `batch2_384` **`209.62 ms → 208.57 ms`**, total **`372.47 ms → 370.74 ms`** (`1.41×` vs ORT).
  - End-to-end `cuda` `static` (RTX 5090): `batch1_384` **`56.51 ms → 55.65 ms`**, `batch2_384` **`60.49 ms → 59.03 ms`**, total **`117.00 ms → 114.68 ms`**.

### Step 4: Symbolic Shape Preservation in `Reshape`/`Expand`/`ConstantOfShape` + Zero-Copy `BroadcastInDim`
- **Bottleneck**:
  1. Inside `PP-FormulaNet_plus-M`'s 23-step decoder `Loop`, `runtimeReshape` (`onnx-gomlx/internal/onnxgomlx/ops/reshape.go`) failed to trace dynamic shape dimensions produced by `Shape`, `Gather(Shape)`, `Slice(Shape)`, `Unsqueeze`, `Mul(dim, const)`, and `Where(Equal([batch, -1], [-1, -1]), [1, 1], [batch, -1])` (PyTorch's `tensor.expand(batch, -1)` ONNX idiom). As a result:
     - All 36 attention reshapes without `-1` emitted a full runtime `-1`-inference subgraph (`Slice`, `Equal`, `Where`, `Mul`, `DynamicShape`, `ReduceProduct`, `Max`, `Div`) — **60,725+ redundant scalar shape ops** per 5 runs even in `static` mode.
     - `Reshape`, `ConstantOfShape`, and `Expand` minted distinct `#onnx_reshape_*` / `#onnx_const_of_shape_*` / `#onnx_expand_*` axis names instead of preserving `"batch"` / `"seq"` (and deterministic `#onnx_scaled_16_batch` across sibling Q/K/V reshapes), causing downstream `ConvertMatMul` and `ConvertBinaryOp` to emit **9,220 `DynamicBroadcastInDim` calls (`444 MiB` of copies!)**, **38,845 `DynamicDimensionSize`**, and **37,230 `Where`** ops in `dynamic` mode (`221,870` total ops, explaining the ~29 ms `dynamic`-vs-`static` gap).
  2. In `compute/internal/gobackend/ops/broadcastindim.go`, `broadcastToShape` always allocated and copied the full buffer even when a runtime `DynamicBroadcastInDim` (or `BroadcastInDim`) had `targetShape.Size() == operand.RawShape.Size()` with order-preserving `broadcastAxes` (a pure identity or size-1 insertion).
- **Change**:
  - **`onnx-gomlx`** (`internal/onnxgomlx/ops/{reshape,constant,shape_ops}.go`, `ops/dynamic_test.go`):
    - Replaced `reshapeTargetStaticDims` with recursive `analyzeReshapeTarget` classifying each target dim as `Static`, `AxisRef(srcNode, srcAxis)`, `Scaled(srcNode, srcAxis, k)`, `NonNeg`, or `Unknown` across `Shape`, `Gather(Shape)`, `Slice(Shape)`, `Unsqueeze`/`Squeeze`/`Reshape`/`Identity`/`Cast`, `Mul`, `Add`, `Where(Equal(...))`, and `Concat`.
    - Updated `runtimeReshape` to preserve `DimensionSpecFor(srcNode, srcAxis)` and deterministic `#onnx_scaled_<k>_<base>` names across sibling reshapes, skip `allowzero=0` `Equal`/`Where` when `val == 0` provably implies `operand.Dim(axis) == 0`, omit the entire `-1`-inference subgraph when all non-static entries are provably non-negative, infer single remaining operand axes via algebraic cancellation (`resolveInferredDimFromOperand`), and elide identity reshapes (`dynamicReshapeOrIdentity`).
    - Wired `convertConstantOfShape` and `convertExpand` to use `analyzeReshapeTarget` (`runtimeConstantOfShapeWithInfos`, `runtimeExpandWithInfos`), preserving `"batch"` and static `1` through KV-cache initialization and `embed_positions/Expand`.
    - Added `TestSymbolicShapeReshapeExpandConstantOfShape` in `internal/onnxgomlx/ops/dynamic_test.go`.
  - **`compute`** (`internal/gobackend/ops/broadcastindim.go`, `gobackend/dynamic_test.go`):
    - Added zero-copy `reshapeToShape` fast path in `broadcastToShape` when `targetShape.Size() == operand.RawShape.Size() > 0` and non-unit `broadcastAxes` are strictly increasing (buffer ownership reuse or zero-copy `NewView`).
    - Added `TestBroadcastInDimZeroCopyAndTranspose` in `gobackend/dynamic_test.go`.
- **Results (`PP-FormulaNet_plus-M`, Ryzen 9 9950X3D AVX-512 + RTX 5090 CUDA, 5 warmup / 10 iters)**:
  - Executed op dispatches (5 runs): `static` **`116,430 → 55,705` (`-52.2%`)**; `dynamic` **`221,870 → 69,350` (`-68.7%`)** (`DynamicBroadcastInDim` traffic dropped **`444.0 MiB → 5.4 MiB`, `82×` less**).
  - End-to-end `go` `static`: `batch1_384` **`149.76 ms → 146.55 ms`** (`min 144.45 ms`), `batch2_384` **`191.72 ms → 188.96 ms`** (`min 179.97 ms`), total **`341.48 ms → 335.51 ms`** (`1.27×` vs ORT `263.24 ms`).
  - End-to-end `go` `dynamic`: `batch1_384` **`162.18 ms → 151.58 ms`** (`-10.6 ms`), `batch2_384` **`208.57 ms → 188.83 ms`** (`-19.7 ms`, matching `static`!), total **`370.74 ms → 340.41 ms`** (`-30.3 ms`, closing the `dynamic`-vs-`static` gap from `29.3 ms` to **`4.9 ms` / `1.4%`**).
  - End-to-end `cuda` (RTX 5090): `static` **`114.68 ms → 41.14 ms`** (**`2.79×` faster**; `batch1_384 = 19.05 ms`, `batch2_384 = 22.09 ms`), `dynamic` **`43.13 ms`** (`batch1_384 = 20.00 ms`, `batch2_384 = 23.13 ms`).

### Cumulative Results (`PP-FormulaNet_plus-M`, Ryzen 9 9950X3D, AVX-512, 5 warmup / 10 iters)

| Stage | `go` static `batch1` | `go` static `batch2` | `go` static total | `go` dynamic total | `go` static vs ORT CPU (`263.24 ms`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Baseline** | `188.34 ms` | `231.55 ms` | `419.89 ms` | `424.13 ms` | `1.60×` |
| **+ Step 1** (Narrow-`M` col-parallel + zero-pack) | `156.01 ms` | `199.77 ms` | `355.78 ms` | `374.23 ms` | `1.35×` |
| **+ Step 2** (64B-aligned NCHWc param kernel cache) | `150.82 ms` | `194.44 ms` | `345.26 ms` | `372.47 ms` | `1.31×` |
| **+ Step 3** (Subgraph fusion + QKV runtime fast path + tile-aligned cols) | `149.76 ms` | `191.72 ms` | `341.48 ms` | `370.74 ms` | `1.30×` |
| **+ Step 4** (Symbolic `Reshape`/`Expand`/`ConstantOfShape` + zero-copy `BroadcastInDim`) | **`146.55 ms`** | **`188.96 ms`** | **`335.51 ms`** | **`340.41 ms`** | **`1.27×`** *(batch2: `1.21×`)* |
| *Total Improvement* | **`-41.79 ms` (`1.29×`)** | **`-42.59 ms` (`1.23×`)** | **`-84.38 ms` (`1.25×`)** | **`-83.72 ms` (`1.25×`)** | *ORT CPU: `107.26 / 155.99 / 263.24 ms`* |

---

## Muse-Glimmer-1.5-30B-GGUF (`Q4_K`, CPU Inference vs Ollama / `llama.cpp`) (2026-12-23)

### Benchmark Setup
Benchmarking `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: 52 layers, `hidden=6656`, `ffn=19968`, 32 Q heads / 2 KV heads (`headDim=128`, GQA-16), `attn_gate`, 3:1 sliding window 2048, `vocab=202048`, **100% `Q4_K` weight matrices** = `14.91 GB` active weights/token) on **AMD Ryzen 9 9950X3D (16 cores / 2 CCDs, 128 MiB L3, AVX-512 VNNI, dual-channel DDR5 ~58.8 GB/s 4-core DRAM peak)** via `go-huggingface/benchmarks/generate` with `-prompt_tokens=1024 -gen_tokens=128` and teacher-forced comparison against saved CPU Ollama (`0.40.25`, `muse-glimmer-1.5:30b-nodraft`, raw prompt, no draft):

- **Baseline (`-n=4`, 3 warm examples)**:
  - **`dolly`**: GoMLX Prefill **`107.63 tok/s`** (`4.7s`), Decode **`3.74 tok/s`** (`46.0s`, `avg_cores=4.00`), Total **`50.7s`**, Exact match `192/200 (96.0%)` — vs Ollama saved Prefill `71.88 tok/s` (`7.1s`), Decode `3.81 tok/s` (`45.9s`), Wall `53.0s`.
  - **`swebench`**: GoMLX Prefill **`126.04 tok/s`** (`23.0s`), Decode **`3.70 tok/s`** (`1m43s`, `avg_cores=4.02`), Total **`2m6s`** — vs Ollama saved Prefill `75.35 tok/s`, Decode `3.74 tok/s`.
- **Profile Breakdown (`GOMLX_OP_PROFILE` + `pprof`)**:
  - **Decode (`267.5 ms/tok`)**: `FusedQuantizedDense` `262.5 ms` (`98.1%`, `56.80 GB/s`), `FusedScaledDotProductAttention` `3.3 ms` (`1.2%` on dolly; larger on swebench `ctx=1024`), `FusedLayerNorm` `0.66 ms` (`0.2%`), `Reshape` `0.22 ms`, `Mul` `0.17 ms`, `FusedRoPE` `0.16 ms`, unfused `Logistic` (`attn_gate`) `0.15 ms`.
  - **Prefill & Cold Start (`swebench` CPU samples)**: `quantizedPanelKernel1x16Q4KContigAVX512VNNIAsm` `51.4%`, `quantizedPanelKernel6x32Q4KAVX512VNNIAsm` `36.1%`, cold-start `writeStripSuperBlockQ4K` `4.3%` (`15.0%` on shorter dolly), `sdpaDecodeSplitBlockSIMD` `1.13%`, `binaryMidMulFloat32AVX512` `1.03%`, `xsync.CPUPause` `1.02%`.

### Step 1: Q4_K Super-Block Int32 `6x32` Prefill Kernel + Column-Strip (`N`-Split) Partitioning + Decode `PREFETCHNTA +1536 B`
- **Bottlenecks**:
  1. `quantizedPanelKernel6x32Q4KAVX512VNNIAsm` converted and scaled all 12 `int32` accumulators (`VCVTDQ2PS`, `VCVTPH2PS` of `d`/`dmin`, `dx*dot` `VMULPS`, `d*sc` `VMULPS`, `VFMADD231PS`, `VFNMADD231PS`) **8 times per 256-K super-block** instead of accumulating `sum_{s=0..7} sc[s]*dot[s]` in `int32` (`VPMULLD`+`VPADDD`, max `~3.07e7 << 2^31`) and scaling once per super-block (as `1x32`/`1x16` already do).
  2. `DispatchQuantizedPanelGEMM*` (AVX-512, AVX2, NEON) prioritized `M`-splitting whenever `numMBlocks >= numWorkers`. For typical prompt prefill (`M=166..512`, `numMBlocks=28..86` on 16 cores), every worker redundantly streamed the entire 75 MiB weight matrix across only `1–5` M-blocks (`16×` redundant L3/DRAM traffic) with severe load imbalance (`28/16` -> `2` vs `1` M-blocks).
  3. Contiguous `1x16` AVX-512 VNNI decode kernels prefetched only `+512 B` ahead (`~35 ns` at `15 GB/s/core` vs `~80–90 ns` DDR5 latency).
- **Attempted / Discarded Experiments (Recorded)**:
  - **Decode `dram_workers` sweep** (`dolly -n=2 -gen_tokens=25`, `14.91 GB` weights): `w=2 -> 3.44 tok/s`, `w=3 -> 3.68 tok/s`, `w=4 -> 3.66–3.74 tok/s` (optimal, already chosen by `hw_probe`), `w=6 -> 3.63 tok/s`, `w=8 -> 3.67 tok/s`, `w=12 -> 3.54 tok/s`, `w=16 -> 3.57 tok/s`. Kept `hw_probe` default (`w=4`).
  - **Decode `1x16` prefetch strategy sweep** (1.2 GiB rotating Q4_K DRAM ring, `4` workers): `+512 B NTA -> 58.75 GB/s` (baseline), `no prefetch -> 58.14 GB/s` (`-1.0%`, discarded), `PREFETCHT0 +1536 B -> 58.65 GB/s` (`-0.2%`, pollutes L2/L3, discarded), `PREFETCHNTA +2304 B -> 59.34 GB/s` (higher variance), **`PREFETCHNTA +1536 B -> 59.70 GB/s` (`+1.6%`, kept)**.
  - **Decode `1x16` 4-accumulator `VPDPBUSD` unroll (`Z12..Z15`)**: `59.03 GB/s` vs `59.69 GB/s` (`2-acc`) — extra `VPXORD`/`VPADDD` instructions hurt slightly while DRAM-bound; discarded (kept `2-acc` + lane-0 direct `VPMOVZXBD` without redundant `VEXTRACTI32X4 $0`).
- **Changes**:
  - Rewrote `quantizedPanelKernel6x32Q4KAVX512VNNIAsm` (`internal/gobackend/fusedops/avx512/quantizeddense_amd64.s`) to bulk-unpack all 8 scales/mins once per 256-K super-block, accumulate `sumScDot` in `int32` (`Z0..Z11`), and apply `VCVTPH2PS`/`VCVTDQ2PS`/`dx` scaling once per super-block (`1280 B` `NO_LOCAL_POINTERS` L1d frame for `accF` + unpacked scales/mins).
  - Updated `DispatchQuantizedPanelGEMM*` in `avx512/quantizeddense.go`, `avx2/quantizeddense.go`, and `neon/quantizeddense.go` to partition across column strip groups (`N`-split) when `numStripGroups >= 2*numWorkers || (numStripGroups >= numWorkers && numMBlocks < 4*numWorkers)` (keeping `M == 1` `DRAMWorkers` cap intact).
  - Updated `1x16` contiguous AVX-512 decode kernels' `PREFETCHNTA` distance from `+512 B` to `+1536 B` and removed redundant `VEXTRACTI32X4 $0` in `quantizedPanelKernel1x16Q4KContigAVX512VNNIAsm`.
  - Added `BenchmarkQuantizedPanelQ4KAVX512VNNI` in `internal/gobackend/fusedops/avx512/quantizeddense_test.go`.
- **Results**:
  - **Microbenchmarks (`BenchmarkQuantizedPanelQ4KAVX512VNNI`)**:
    - `Prefill_M166_K6656_N19968`: `7.11 ms` (`6,206 GOPS/s`) → **`4.29 ms` (`10,282 GOPS/s`, `1.66×`)**
    - `Prefill_M166_K19968_N6656`: `6.81 ms` (`6,477 GOPS/s`) → **`4.31 ms` (`10,230 GOPS/s`, `1.58×`)**
    - `Prefill_M512_K6656_N19968`: `18.65 ms` (`7,299 GOPS/s`) → **`12.54 ms` (`10,851 GOPS/s`, `1.49×`)**
    - `Decode_M1_DRAM_K6656_N39936` (1.2 GiB ring): `58.75 GB/s` → **`59.69 GB/s` (peak `61.75 GB/s`)**
  - **End-to-End `dolly` (`-n=4`, 3 warm examples)**:
    - Prefill: `107.63 tok/s` (`4.7s`) → **`172.56 tok/s` (`2.9s`, `+60.3%`, `2.40×` faster than Ollama `71.88 tok/s`)**
    - Decode: `3.74 tok/s` (`46.0s`) → **`3.78 tok/s` (`45.5s` vs Ollama `45.9s` / `3.81 tok/s`)**
    - Exact match: `192/200 (96.0%)` → **`195/200 (97.5%)`**

### Step 2: AVX-512/AVX2 Assembly Split-KV SDPA Decode + Unary `Logistic`/`Tanh` Fusion into Dense/QuantizedDense
- **Bottlenecks**:
  1. Profiling `BenchmarkSDPADecodeSplitKV` (`H=32, KV=2, D=128`) revealed that Split-KV FlashDecoding bypassed the handwritten AVX-512/AVX2 SDPA assembly kernels and fell back to `sdpa_decode_split_simd.go`, where `reduceSumFloat32s` stored each ZMM to a stack array and ran a 16-element scalar loop (**34.9% of total CPU / 55% of compute time**!). In addition, `trySDPADecodeSplitFloat32` called `backend.GetBuffer`/`PutBuffer` inside every parallel worker task.
  2. `fuseSingleConsumerDenseActivations` (`executable.go`) only matched `OpTypeFusedActivation` and decomposed SiLU (`Mul(x, Logistic(x))`), leaving standalone `OpTypeLogistic` (`attn_gate` on Muse-Glimmer: 52 calls/step, `150.8 µs` decode, `~5.5 ms` dolly prefill, `~33 ms` swebench prefill) and `OpTypeTanh` unfused.
- **Attempted / Discarded Experiments (Recorded)**:
  - **8-head portable Go `simd` SDPA Split-KV + uncapped 16 workers**: `L=270` improved only slightly (`34.9 → 32.9 µs`), while `L=1024` **regressed `57.4 → 68.5 µs`** (`-19%`) due to `reduceSumFloat32s` scalar overhead + 16-worker cross-CCD barrier spin (`27.4%` `xsync.CPUPause`). Replaced with handwritten 4-row AVX-512/AVX2 assembly dispatch + MAC-scaled worker cap (`512K MACs/worker`).
- **Changes**:
  - Added `SDPADecodeSplitBlockFn` arch-dispatcher hook (`internal/gobackend/sdpa_arch.go`) and registered `DispatchSDPADecodeSplitBlockAVX512` (`fusedops/avx512/sdpa.go`) and `DispatchSDPADecodeSplitBlockAVX2` (`fusedops/avx2/sdpa.go`) reusing `sdpaQKT4Rows*Asm`, `sdpaQKT1Row*Asm`, `sdpaValueAccum4Rows*Asm`, and `sdpaValueAccum1Row*Asm` plus vectorized `archsimd` scale/max/exp/sum.
  - Pre-sliced per-task `scores` from `sharedBuf` in `trySDPADecodeSplitFloat32` (eliminating per-worker buffer pool lock acquisitions) and scaled Split-KV worker count by MACs (`512K MACs/worker`, capping to `DRAMWorkers` only for low-GQA `groupSize < 4` with `>= 4 MiB` KV caches).
  - Extended `fuseSingleConsumerDenseActivations` (`internal/gobackend/executable.go`) to fuse single-consumer `OpTypeLogistic` (`ActivationSigmoid`) and `OpTypeTanh` (`ActivationTanh`) into `FusedDense` and `FusedQuantizedDense` (through `Reshape`/`DynamicReshape`), dead-eliminating the unary node.
  - Added `BenchmarkSDPADecodeSplitKV` + GQA-16 unit tests (`sdpa_decode_split_test.go`) and `LogisticOpThroughReshape`/`TanhOpThroughReshape` tests (`quantizeddense_test.go`).
- **Results**:
  - **Microbenchmarks (`BenchmarkSDPADecodeSplitKV`)**:
    - `H32_KV2_D128_L270_BSHD_F32`: `34.9 µs` → **`16.4 µs`** (**`2.13×`** faster; AVX2: `20.2 µs`)
    - `H32_KV2_D128_L1024_BSHD_F32`: `57.4 µs` → **`31.4 µs`** (**`1.83×`** faster; AVX2: `38.6 µs`)
  - **End-to-End `dolly` (`-n=4`, 3 warm examples)**:
    - Prefill: `172.56 tok/s` → **`174.21 tok/s`** (`2.9s`, **`2.42×` faster than Ollama `71.88 tok/s`**)
    - Decode: `3.78 tok/s` (`45.5s`) → **`3.82 tok/s` (`45.1s`, beating Ollama `3.81 tok/s` / `45.9s`!)**
    - Total: `48.5s` → **`48.0s`** (vs Ollama `53.0s`)
  - **End-to-End `swebench` (`-n=4`, 3 warm examples)**:
    - Prefill: `126.04 tok/s` (`23.0s`) → **`177.92 tok/s` (`16.3s`, `+41.2%`, `2.36×` faster than Ollama `75.35 tok/s`)**
    - Decode: `3.70 tok/s` (`1m43s`) → **`3.81 tok/s` (`1m39s`, beating Ollama `3.74 tok/s` / `1m42s`!)**
    - Total: `2m6s` → **`1m56s`** (`-10s`)

### Step 3: Fused Gated-FFN `Mul(act(gate_proj), up_proj)` into `FusedMultiQuantizedDense` + `TilePostFn` L2-Hot Epilogue
- **Bottleneck**:
  - After Step 2, `binaryMidMulFloat32AVX512` became the #1 non-GEMM hotspot on `swebench` (`10.89s` CPU): SwiGLU/GeGLU FFN layers computed `gate_proj` (with fused `SiLU`), `up_proj`, and then a standalone `Mul(gate, up)` that read both `[M, 19968]` tensors back from DRAM (`12.5 GB` traffic across 52 layers at `M=1024`) plus 52 separate `Mul` op dispatches and 52 pass-through `FusedActivation` dispatches per decode token.
  - Additionally, in `M == 1` decode, `gate_proj` and `up_proj` were split across separate workers (only the `gate_proj` workers ran `SiLU`).
- **Attempted / Discarded Designs (Recorded)**:
  - **Prefill `g`-outer interleaved 96-row slabs (`gate[g]` + `up[g]` per 32-col group)**: Decode jumped to `3.85 tok/s` (`44.6s`), but `dolly` prefill regressed `174.2 → 161.3 tok/s` (`-7.4%`) because alternating between `gate_proj` and `up_proj` every 32 columns broke L2 hardware prefetching and doubled active working set.
  - **Prefill `m0`-outer interleaved slabs (Pass 1 `gate[gStart..gEnd]` + Pass 2 `up[gStart..gEnd]` per 96-row slab)**: `dolly` prefill recovered only to `164.7 tok/s` because streaming both `75 MiB` matrices inside each `m0` slab exceeded the `128 MiB` L3 cache (`150 MiB > 128 MiB`), evicting both weight matrices on every M-slab.
  - **Prefill two-pass per-strip-group `upScratch` (`12 KiB`)**: `dolly` prefill was `163.3 tok/s` due to per-32-col dispatch overhead and `80 KiB`-stride TLB thrashing on `gateF32` writes.
  - **Final kept design (`TilePostFn`)**: Pass 1 runs full `gate_proj` (100% L3-resident across all `M`), Pass 2 runs full `up_proj` via `DispatchQuantizedPanelGEMM` with a generic `TilePostFn` callback multiplying `upRow` into `gateF32` (and converting F16/BF16) right inside the L2-hot `mcBlocks` tile epilogue (1 linear pass per worker, zero extra dispatch/barrier); for `M <= 6` decode, each worker streams its contiguous `gate_proj` strips, then `up_proj` strips, and multiplies in-place in L1d cache in a single wave.
- **Changes**:
  - Rewired non-SwiGLU single-consumer `OpTypeFusedActivation` nodes in `fuseSingleConsumerDenseActivations` (`internal/gobackend/executable.go`) to dead-eliminate pass-through activation nodes when not captured by closures.
  - Added `FusedMultiQuantizedDenseGatedMulTarget` and `fuseGatedMultiQuantizedDenseMul` (`internal/gobackend/executable.go`) folding `Mul(sib0, sib1)` of a 2-sibling `FusedQuantizedDense` into a single-output gated leader node.
  - Added generic `TilePostFn` hook to `QuantizedPanelGEMMConfig` (`quantizeddense_arch.go`, `avx512`, `avx2`, `neon`, `neon_sme`), implemented SIMD `mulFloat32SlicesSIMD` (`quantizeddense_multi_simd.go`), and wired both `M > 6` (`TilePostFn`) and `M <= 6` (single-wave L1d multiply) gated-FFN paths in `quantizeddense_multi.go`.
  - Added `TestFusedMultiQuantizedDenseGatedMul` covering `M ∈ {1, 3, 17, 130}`, non-32-multiple `N`, and `Float32`/`BFloat16`.
- **Results**:
  - **End-to-End `dolly` (`-n=4`, 3 warm examples)**:
    - Decode: `3.82 tok/s` (`45.1s`) → **`3.84 tok/s` (`44.8s` vs Ollama `3.81 tok/s` / `45.9s`, `-1.1s` faster decode!)**
    - Prefill: `168.79 tok/s` (`3.0s`, **`2.35×` faster than Ollama `71.88 tok/s`**), Total: **`47.8s`** (vs Ollama `53.0s`)
  - **End-to-End `swebench` (`-n=4`, 3 warm examples)**:
    - Prefill: `177.92 tok/s` (`16.3s`) → **`179.52 tok/s` (`16.1s`, `2.38×` faster than Ollama `75.35 tok/s`)**
    - Decode: `3.81 tok/s` → **`3.83 tok/s` (`1m39s` vs Ollama `3.74 tok/s` / `1m42s`, `+2.4%` faster!)**
    - Total: `1m56s` → **`1m55s`**

### Step 4: AVX2 Q4_K Super-Block Int32 `3x16` Prefill Kernel + Decode `PREFETCHNTA +1536 B`
- **Bottleneck**: `quantizedPanelKernel3x16Q4KAVX2Asm` (`fusedops/avx2/quantizeddense_amd64.s`) still converted and scaled all 6 YMM accumulators (`48 VCVTDQ2PS + 32 VCVTPH2PS + 80 VMULPS`) 8 times per 256-K super-block, and `AVX2_1x16_U4_PAIR_STEP` prefetched only `+512 B` ahead.
- **Changes**:
  - Rewrote `quantizedPanelKernel3x16Q4KAVX2Asm` with bulk scale/min unpacking, super-block `int32` `VPMULLD`+`VPADDD` accumulation (`448 B` `NO_LOCAL_POINTERS` L1d frame), and once-per-256-K `d`/`dmin`/`dx` float scaling.
  - Increased `AVX2_1x16_U4_PAIR_STEP` `PREFETCHNTA` lookahead from `+512 B` to `+1536 B` and added `BenchmarkQuantizedPanelQ4KAVX2`.
- **Results (`BenchmarkQuantizedPanelQ4KAVX2`, `GOMLX_GO_SIMD_AVX512=0`, Ryzen 9 9950X3D)**:
  - `Prefill_M166_K6656_N19968`: `13.21 ms` (`3,341 GOPS/s`) → **`12.01 ms` (`3,673 GOPS/s`, `+10.0%`)**
  - `Prefill_M512_K6656_N19968`: `40.89 ms` (`3,328 GOPS/s`) → **`36.96 ms` (`3,682 GOPS/s`, `+10.6%`)**
  - Verified on native AVX2 Intel Core i9-12900K (`wallabi`): `Prefill_M166_K6656_N19968` **`1,926 GOPS/s`**, `Prefill_M512_K6656_N19968` **`1,968 GOPS/s`**.

### Step 5: ARM64 NEON Q4_K Super-Block Int32 `3x16` Prefill Kernel (+ AVX2 Header Prefetch Consistency & Weight Unpacking Analysis)
- **Bottleneck**:
  - `quantizedPanelKernel3x16Q4KNEONAsm` (`fusedops/neon/quantizeddense_arm64.s`) still converted all 12 `int32` sub-block dot accumulators (`SCVTF_4S`), loaded FP16 `d`/`dmin` (`LOAD_F16x16_28`), and scaled by `dx` 8 times per 256-K super-block (even though `quantizedPanelKernel1x16Q4KNEONAsm` already used `MLA_4S` super-block `int32` accumulation).
  - Also investigated cold-start `writeStripSuperBlockQ4K` (`24.08s` CPU in `swebench` Example 1): benchmarking `unpackGGMLWeightStrips` on `[19968, 3744]` Q4_K (`74.76 MB`) measured **`41.6–42.4 GB/s`** (`1.77 ms` per matrix, `~0.35–0.75s` one-time cold start across all `14.91 GB` weights including page faults, zero impact on warm examples). Left unchanged as it is already memory-bandwidth bound.
- **Changes**:
  - Rewrote `quantizedPanelKernel3x16Q4KNEONAsm` (`$192-80` `NO_LOCAL_POINTERS` L1d frame for the 3×16 float32 output accumulators): `V4..V15` stay live in registers holding the 3×16 `int32` `sumScDot` accumulators across all 8 sub-blocks via `MLA_4S`, with zero stack traffic inside the 8 sub-blocks. After all 8 sub-blocks, `sumScDot` is converted and scaled by `dx*d` once, then `V4..V15` are reused to accumulate `sumM` (loading 2 `dxPair`s per row at once via `VLD1.P 16`) and subtracted once with `dmin`.
  - Updated `quantizedPanelKernel1x16Q4KAVX2Asm` super-block header `PREFETCHNTA` offsets from `+0/+512..+704 B` to `+1536..+1728 B` for consistency with `AVX2_1x16_U4_PAIR_STEP` and AVX-512.
  - Added `BenchmarkQuantizedPanelQ4KNEON` (`fusedops/neon/quantizeddense_test.go`).
- **Results (`BenchmarkQuantizedPanelQ4KNEON`, `GOMLX_GO_SIMD_SME=0`, Apple M6 Mini `pea`, median of 3×1s sustained runs)**:
  - `Prefill_M166_K6656_N19968`: `40.20 ms` (`1,098 GOPS/s`) → **`33.87 ms` (`1,303 GOPS/s`, `+18.7%`)**
  - `Prefill_M166_K19968_N6656`: `41.21 ms` (`1,071 GOPS/s`) → **`35.54 ms` (`1,241 GOPS/s`, `+15.9%`)**
  - `Prefill_M512_K6656_N19968`: `123.39 ms` (`1,103 GOPS/s`) → **`104.42 ms` (`1,303 GOPS/s`, `+18.1%`)**

### Final Full-Benchmark Results (`-n=11`, 10 warm examples, Ryzen 9 9950X3D AVX-512)

| Benchmark (`Muse-Glimmer-1.5-30B-Q4_K`) | Metric | GoMLX Baseline (`-n=4`) | GoMLX Final (`-n=11`, 10 warm) | Saved Ollama (`llama.cpp`, `-n=11`) | GoMLX vs Ollama |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`dolly`** (`prompt_tokens=1024`, `gen_tokens=128`) | **Prefill** | `107.63 tok/s` | **`177.64 tok/s`** (`16.4s`) | `76.05 tok/s` (`38.2s`) | **`2.34×` faster** (`-21.8s`) |
| **`dolly`** (`2906 prompt`, `823 gen`) | **Decode** | `3.74 tok/s` | **`3.84 tok/s`** (`3m31s`, `avg_cores=4.02`) | `3.81 tok/s` (`3m35s`) | **`+0.8%` faster** (`-4s`) |
| **`dolly`** | **Total Wall** | — | **`3m48s`** (`98.00%` token match) | `4m14s` | **`-26s` (`10.2%` faster)** |
| **`swebench`** (`prompt_tokens=1024`, `gen_tokens=128`) | **Prefill** | `126.04 tok/s` | **`181.06 tok/s`** (`51.9s`) | `75.57 tok/s` *(saved at `8192`)* | **`2.40×` faster** |
| **`swebench`** (`9402 prompt`, `1280 gen`) | **Decode** | `3.70 tok/s` | **`3.83 tok/s`** (`5m31s`, `avg_cores=4.05`) | `3.76 tok/s` (`5m40s`) | **`+1.9%` faster** (`-9s`) |

At `3.83–3.84 tok/s` over `14.91 GB` of active `Q4_K` weights per token, GoMLX sustains **`57.1–57.3 GB/s`** end-to-end effective DRAM bandwidth (~`97.4%` of the host's `58.8 GB/s` dual-channel DDR5 streaming peak), beating Ollama (`llama.cpp`) on both prefill (`2.34×–2.40×` faster) and decode (`+0.8%–+1.9%` faster) across both datasets.

---

## 2026-12-23: Muse-Glimmer-1.5-30B (`Q4_K`) + DFlash-2 Speculative Decoding (`-dtype=f16`, `draft_block=5`)

### Baseline Profiling (`-n=3`, 2 warm examples, AMD Ryzen 9 9950X3D AVX-512, `-dtype=f16`, `draft_block=5`)

Running `benchmarks/generate` against the new DFlash-2 Ollama CPU teacher-forced baselines (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, 52-layer 30B `Q4_K` verifier + 5-layer 1.7 GiB `Q4_K` DFlash-2 drafter, `draft_block=5`, `-dtype=f16`):
- **`dolly -n=3`**: Prefill `163.09 tok/s` (`2.0s` vs Ollama `70.00 tok/s` / `4.7s`), Decode **`6.42 tok/s`** (`26.6s`, `374.6 ms/step`, `CPUTime/tok = 2.2s`, `avg_cores = 14.19`, `2.42 tok/step`) vs Ollama **`6.66 tok/s`** (`26.0s`).
- **`swebench -n=3`**: Prefill `171.91 tok/s` (`10.9s` vs Ollama `74.03 tok/s`), Decode **`7.98 tok/s`** (`31.8s`, `374.1 ms/step`, `CPUTime/tok = 1.8s`, `avg_cores = 14.14`, `3.00 tok/step`) vs Ollama **`7.72 tok/s`** (`33.2s`).

CPU (`-cpuprof`) and `GOMLX_OP_PROFILE=5` profiling exposed six clear bottlenecks across the `~374 ms/step` speculative step:
1. **`FusedQuantizedDense` `M < mr` fallback (`71.95%` of Dolly CPU, `66.27%` of SWE-bench CPU)**: `draft_block=5` has `M=5 < mr (6)` on AVX-512 (and `M=5 = 3+2` remainder `2` on AVX2/NEON), causing `DispatchQuantizedPanelGEMM*` to run `1x32` **5 separate times** per 32-column strip pair (5× weight loads/unpacking + 16-worker DDR5/CCD contention + closure/stack-buffer heap escapes generating `~14s` of `newobject`/`memclr`/`gcDrain` overhead).
2. **`Add((Float16)[1, 1, 416, 16], (Float16)[1, 5, 416, 1])` (`9.1 ms/step`, `226.3 µs × 40` calls!)**: 4D broadcast Float16 `Add` (DFlash-2 grouped conv) falls back to scalar `ZipIterator` + `float16.FromFloat32`, plus contiguous Float16 `Add`/`Mul` (`~4.6 ms/step`).
3. **`FusedScaledDotProductAttention` (`11.1 ms/step` on Dolly, higher on SWE-bench)**: Draft SDPA (`789 µs × 5 = 3.9 ms/step`) concatenates `[ctxKV (len 2048, mostly masked FALSE) | selfKV (len 10)]` so `sdpaBoolMaskActiveKV` scans all `2058` positions instead of skipping all-FALSE chunks; Target SDPA (`139 µs × 52 = 7.2 ms/step`) converts shared GQA `K`/`V` from Float16→Float32 redundantly per Q-head.
4. **`FusedDense` Float16 (`7.1 ms/step`, `711 µs × 10` calls)**: DFlash-2 `[1, 5, 6656] × [1664, 6656]` Float16 matmul running at `~31 GB/s`.
5. **`FusedTopK` Float16 (`1.9–7.1 ms/step`)**: Draft candidate selection `[1, 4, 202048]`, `k=16`.
6. **`FusedRoPE` Float16 (`1.4–3.8 ms/step`) & `FusedLayerNorm` Float16 (`2.0–5.4 ms/step`)**: `ropeRowsF16F32Tables` calls scalar `float16.FromFloat32` / `.Float32()`.

### Step 1: Small/Remainder-M Multi-Row `6x32`/`3x16` Dispatch, Zero-Alloc Helpers, `2×DRAMWorkers` Cap & `6x32` `PREFETCHNTA`
- **Changes**:
  - Refactored `DispatchQuantizedPanelGEMMAVX512VNNI` (`avx512/quantizeddense.go`), `DispatchQuantizedPanelGEMMAVX2` (`avx2/quantizeddense.go`), and `DispatchQuantizedPanelGEMMNEON` (`neon/quantizeddense.go`) to use top-level `//go:noescape`-preserving dispatch helpers (eliminating closure & `outTail`/`biasTail` heap escapes).
  - Routed partial remainder blocks (`2 <= rows < mr`, e.g., `M = 2..5` speculative verify/draft and prefill tails) through the multi-row `6x32` (AVX-512) / `3x16` (AVX2/NEON) kernels using zero-padded extra rows (`mPadded = ((M+5)/6)*6` allocated in `quantizeddense_multi.go` and `quantizeddense_ggml_unpack.go`, with a once-per-dispatch padded fallback for unpadded callers).
  - Capped AVX-512 VNNI single-M-block (`2 <= M <= 6`) worker count to `min(eff, 2*DRAMWorkers)` (`8` on Ryzen 9950X3D) in both single and multi-sibling quantized dense dispatch. *(Negative sub-experiment recorded: capping `M = 6` to `1*DRAMWorkers = 4` without prefetching regressed `Verify_M6_DRAM` from `57.00 → 47.66 GB/s` due to insufficient latency-hiding/ALU headroom on `6x32`; `2*DRAMWorkers = 8` restored full bandwidth at half CPU.)*
  - Added `PREFETCHNTA +1536..+1728 B` to `quantizedPanelKernel6x32Q4KAVX512VNNIAsm` (`avx512/quantizeddense_amd64.s`).
  - Added `Verify_M{2..6}_DRAM_K6656_N39936` microbenchmarks to `BenchmarkQuantizedPanelQ4KAVX512VNNI`.
- **Microbenchmark Results (`BenchmarkQuantizedPanelQ4KAVX512VNNI`, Ryzen 9 9950X3D)**:
  - `Verify_M5_DRAM_K6656_N39936` (1.2 GiB ring): `2.592 ms` (`57.69 GB/s`, 16w `5× 1x32`) → `2.668 ms` (`56.04 GB/s`, 8w `6x32` no-prefetch) → **`2.570 ms` (`58.17 GB/s`, 8w `6x32` + `PREFETCHNTA`)**.
  - `Verify_M6_DRAM_K6656_N39936`: `2.623 ms` (`57.00 GB/s`, 16w) → **`2.563 ms` (`58.34 GB/s`, 8w + `PREFETCHNTA`)**.
  - `Prefill_M512_K6656_N19968`: `10,953 GOPS/s` → **`10,983–11,223 GOPS/s`** (`Prefill_M166_K6656_N19968`: `10,869 → 10,899–11,051 GOPS/s`).
  - AVX2 `BenchmarkQuantizedPanelQ4KAVX2` (`GOMLX_GO_SIMD_AVX512=0`): `Prefill_M166` `3,697 GOPS/s`, `Prefill_M512` `3,723 GOPS/s`.
- **End-to-End `dolly -n=3` Results (2 warm examples, `-dtype=f16`, `draft_block=5`)**:
  - **Decode**: `6.42 tok/s` (`26.6s`, `374.6 ms/step`) → **`7.04 tok/s` (`24.3s`, `342.3 ms/step`, `+9.7%` faster, already `+5.7%` faster than Ollama `6.66 tok/s`)**.
  - **CPU Efficiency**: `CPUTime/tok` dropped **`2.2s → 1.1s` (`2.0×` less CPU)** (`avg_cores: 14.19 → 7.68`), total CPU samples dropped **`526.8s → 292.8s` (`-44.4%`)**, `1x32Q4K` dropped from **`71.95% → 0.00%`**, and `runtime.memclrNoHeapPointers` dropped `3.1×`.

### Step 2: `BroadcastOuterMatchInner` Pattern + Hardware-F16C AVX-512 & AVX2 `Float16` Binary Kernels
- **Bottleneck**:
  1. DFlash-2 grouped conv `Add((Float16)[1, 1, 416, 16], (Float16)[1, 5, 416, 1])` fell through `DetermineBroadcastConfig` to `BroadcastGeneral` (`ZipIterator` + scalar `float16.FromFloat32`), taking **`226.3 µs × 40 = 9.1 ms/step`**.
  2. `DispatchBinaryMidAVX512`/`AVX2` and `DispatchBinaryTrailingAVX512`/`AVX2` had no `Float16` kernels (unlike ARM64 NEON), forcing contiguous and broadcast `Float16` `Add`/`Sub`/`Mul`/`Div` through portable `float16.ToFloat32SIMD` bit-twiddling (`33.9 µs` per `[1, 5, 6656]` Add).
- **Changes**:
  - Added `BroadcastOuterMatchInnerRHS` (`[1, B, C] op [A, B, 1]`) and `BroadcastOuterMatchInnerLHS` (`[A, B, 1] op [1, B, C]`) to `internal/gobackend/broadcast.go`, handled in both `tryBinaryTrailingArch` (reusing existing trailing arch kernels across `A` slices, automatically benefiting AVX-512, AVX2, and ARM64 NEON) and `dispatchBinarySIMD`.
  - Added hardware-F16C (`VCVTPH2PS` / `VCVTPS2PH $0`) AVX-512 (`ops/avx512/binary_f16_amd64.{go,s}`) and AVX2 (`ops/avx2/binary_f16_amd64.{go,s}`) `Mid`/`Contiguous` and `Trailing` (with `B == 16` fast path) kernels for `Float16` `Add`, `Sub`, `Mul`, `Div`.
- **Microbenchmark Results (`BenchmarkBinaryFloat16AVX512`, Ryzen 9 9950X3D)**:
  - `Add_Contig_5x6656` (`Float16`): `33.9 µs` (op profile) → **`1.10 µs`** (`31×` faster, `0 allocs/op`).
  - `Add_DFlashConv_5x416x16` (`Float16`): `226.3 µs` (op profile) → **`1.01 µs`** (`224×` faster, `0 allocs/op`).
- **End-to-End `dolly -n=3` Results (2 warm examples, `-dtype=f16`, `draft_block=5`)**:
  - **Decode**: `7.04 tok/s` (`24.3s`, `342.3 ms/step`) → **`7.17 tok/s` (`23.8s`, `335.2 ms/step`, `-7.1 ms/step`, `+11.7%` cumulative over baseline, `+7.7%` faster than Ollama `6.66 tok/s`)**.

### Step 3: Sparse Boolean-Mask Compaction, GQA Head-Group Splitting & Multi-Query 4-Head GQA Batching in SDPA
- **Bottleneck**:
  1. DFlash-2 Draft SDPA (`[1, 5, 32, 128]` × `[1, 2058, 8, 128]`) concatenates `[ctxKV (len 2048, ~90% masked FALSE) | selfKV (len 10)]`; `sdpaBoolMaskActiveKV` saw active tokens at index `2057`, converting and scoring all `2058` KV positions (`341.6 µs/layer` microbenchmark, `789 µs × 5 = 3.9 ms/step` end-to-end).
  2. Target Verify SDPA (`B=1, KV=2, GQA=16, S=5`) launched only `batch * numKVHeads = 2` parallel tasks on 16 cores (14 cores idle), allocated `262 KB` per-worker score scratch (`32*kvLen`) via per-worker `GetBuffer`/`PutBuffer` locks, and ran `sdpaQKT1Row` for the 5th query row of every head (`2.0` K/V sweeps/head instead of `1.25`).
- **Changes**:
  - Added `sdpaCompactSparseBoolMask` + `sdpaConvertIndexedHeadRowsToF32` in `internal/gobackend/fusedops/sdpa.go` to compact batch=1 head-invariant boolean masks when `>= 25%` of KV slots are FALSE across all query rows (converting and attending only over active KV indices).
  - Added GQA head-group parallel splitting (`gBlockSize`, `numGBlocks` in `computeSDPALayout`/`runSDPATasks`), compact `[0..maxEffKV)` upfront K/V conversion when `numGBlocks > 1`, single pre-allocated shared worker scratch sized to `4*((maxEffKV+31)&^15)` (eliminating per-worker pool lock contention), and raised `sdpaHalfConvMinParallelElems` to `262144` to avoid extra parallel barriers on small KV prefixes.
  - Extended `canBatchGQAHeads` in `avx512/sdpa.go` and `avx2/sdpa.go` to batch 4 Q-heads per query position whenever `groupSize >= 4 && qValidCount%4 != 0` (eliminating all 1-row remainder passes for `S=5`) and tightened `scoresStride` to `kvLenUnmaskedBase`.
  - Added `TestSDPASpeculativeSparseAndGQA` and `BenchmarkSDPASpeculativeF16` in `sdpa_decode_split_test.go`.
- **Microbenchmark Results (`BenchmarkSDPASpeculativeF16`, Ryzen 9 9950X3D)**:
  - `Draft_F16_GQA4_S5_KV2058_Sparse210`: `341.6 µs` → **`35.9 µs` (`9.52×` faster)**.
  - `Verify_F16_GQA16_S5_KV2048_Act1024`: `283.1 µs` → **`170.6 µs` (`1.66×` faster)**.
  - `Verify_F16_GQA16_S5_KV2048_Act250`: `74.6 µs` → **`61.4 µs` (`1.21×` faster)**.
- **End-to-End `dolly -n=3` Results (2 warm examples, `-dtype=f16`, `draft_block=5`)**:
  - **Prefill**: `163.09 tok/s` → **`168.69 tok/s` (`+3.4%`)**.
  - **Decode**: `7.17 tok/s` (`23.8s`) → **`7.29 tok/s` (`23.5s`, `+13.6%` cumulative over baseline, `+9.5%` faster than Ollama `6.66 tok/s`, Total Wall `25.4s` vs Ollama `30.7s`)**.

### Step 4: SIMD Threshold-Pruned + 2-Stage Parallel Axis-Split `FusedTopK` (Float32 / Float16 / BFloat16)
- **Bottleneck**: `execFusedTopKHalf` (`topk.go`) allocated a full `[axisSize]` Float32 slice per slice (`3.25 MB/op` for `[1, 4, 202048]`, `12.2 MB/op` for `[1, 15, 202048]`), converted elements via scalar `.Float32()`, ran scalar insertion sort, and only parallelized across `totalSlices = 4` (leaving 12/16 cores idle), taking `764 µs` in microbenchmark and `0.65–3.1 ms/step` end-to-end (with GC spikes up to `7.1 ms`).
- **Changes**:
  - Added AVX-512 (`4×16 = 64` floats/iter, `Mask32x16.ToBits()`) and AVX2 (`4×8 = 32` floats/iter, `Mask32x8.ToBits()`) threshold-pruned scanning in `internal/gobackend/fusedops/topk_simd_amd64.go` (strict `Greater`/`Less` is exact for NaNs and lower-index tie-breaking in ascending scans).
  - Updated `internal/gobackend/fusedops/topk.go` to convert contiguous `Float16`/`BFloat16` in pooled L1-hot `4096`-float chunks (`sync.Pool`) using `ActiveHalfSliceConverters()`, and added 2-stage parallel axis splitting for `k <= 64`, `axisSize >= 32768`, `totalSlices < numWorkers` (non-overlapping `sp*axisSize/splits` partitions merged with exact `topKBetter` order).
  - Added `TestFusedTopKLargeAndSpecials` (ties, NaNs, `±Inf`, largest/smallest, `k=1,16,32`, `F32`/`F16`/`BF16`) and `BenchmarkFusedTopK` in `topk_test.go`.
- **Microbenchmark Results (`BenchmarkFusedTopK`, Ryzen 9 9950X3D)**:
  - `DFlash2_F16_4x202048_k16`: `764.5 µs` (`3.25 MB/op`) → **`14.0 µs` (`3.6 KB/op`, `54.6×` faster, `900×` less allocation)**.
  - `DFlash2_F16_15x202048_k16`: `1,339.0 µs` (`12.2 MB/op`) → **`24.9 µs` (`10.5 KB/op`, `53.8×` faster)**.
  - `DFlash2_F32_4x202048_k16`: `205.1 µs` → **`14.0 µs` (`14.7×` faster)**.
- **End-to-End `dolly -n=3` Results**: Prefill `174.41 tok/s` (`1.9s`), Decode `7.27 tok/s` (`23.5s`, Total Wall `25.4s`).

### Step 5: SIMD Interleaved `FusedRoPE` (AVX-512 & AVX2), Pooled Half-Precision Scratch & Parallelization Threshold
- **Bottleneck**:
  1. `ropeRowsFloat32`, `ropeRowsF16`, `ropeRowsF16F32Tables`, `ropeRowsBF16`, and `ropeRowsBF16F32Tables` in `internal/gobackend/fusedops/rope.go` guarded their fast `ActiveHalfSliceConverters()` + SIMD rotation path with `if !interleaved`, forcing Muse-Glimmer's interleaved RoPE (`interleaved=true`, `[1, 5, 32, 128]` Float16 with Float32 cos/sin tables) through scalar `.Float32()` / `float16.FromFloat32` loops (`38.0 µs` microbenchmark, `~1.5 ms/step` across 41 calls).
  2. In the existing half-precision fast path (split-half), local `var xBuf [2*512]float32` (and `cosBuf`/`sinBuf`) escaped to the heap on every parallel chunk (`20.9 KB/op` for 5 chunks) because `conv.Float16ToFloat32` and `rotFn` are indirect calls.
  3. Parallelizing `totalRows >= 64` spawned 5 worker chunks even for tiny `40 KB` verify/draft tensors (`1x5x32x128` = `20,480` elements), where single-threaded SIMD takes `< 2.5 µs`.
- **Changes**:
  - Added `ropeInterleavedFloat32AVX512` and `ropeInterleavedFloat32AVX2` in `internal/gobackend/fusedops/rope_simd_amd64.go` using `VPERMPS` pair duplication (`[c0,c0,c1,c1,...]`), single-instruction adjacent pair swap (`VSHUFPS $0xB1` via `ConcatPermuteScalarsGrouped(1, 0, 3, 2, vx)`), sign-bit `VPXORD` mask (`±s` on even/odd lanes — intentionally avoiding Go 1.27 `archsimd`'s `MulAddOddSubEven`/`MulAddEvenSubOdd` whose x86 `VFMSUBADD`/`VFMADDSUB` mapping is inverted), and `VFMADD213PS` with `LoadFloat32x16Array`/`LoadFloat32x8Array` + `unsafe.Add` (zero per-iteration bounds checks).
  - Removed the `!interleaved` restriction across all 5 `ropeRows*` helpers in `internal/gobackend/fusedops/rope.go` (benefiting AVX-512, AVX2, and ARM64 NEON via `ActiveHalfSliceConverters()`), pooled `ropeHalfScratch` in `sync.Pool` (eliminating per-chunk 4–8 KB heap allocations for both interleaved and split-half), and gated parallel dispatch on `totalRows >= 64 && totalElems >= 65536`.
  - Added `TestExecFusedRoPEInterleavedMatchesScalar`, `TestRoPEInterleavedAMD64Kernels` (testing both AVX-512 and AVX2 kernels directly across odd/tail sizes), and `BenchmarkFusedRoPEInterleaved` in `rope_test.go` / `rope_simd_amd64_test.go`.
- **Microbenchmark Results (`BenchmarkFusedRoPEInterleaved`, Ryzen 9 9950X3D)**:
  - `MuseVerify_F16_F32Tab_Interleaved_1x5x32x128`: `37.97 µs` (`10 allocs`) → **`2.36 µs` (`3 allocs`, `16.1×` faster)**.
  - `MuseVerify_F16_F32Tab_SplitHalf_1x5x32x128`: `6.55 µs` (`20.9 KB/op`) → **`3.29 µs` (`248 B/op`, `2.0×` faster, `84×` less alloc)**.
  - `MusePrefill_F16_F32Tab_Interleaved_1x166x32x128`: `140.51 µs` → **`21.16 µs` (`6.6×` faster)**.
  - `MuseVerify_F32_Interleaved_1x5x32x128`: `8.79 µs` → **`1.55 µs` (`5.7×` faster)**.
  - `MuseVerify_BF16_F32Tab_Interleaved_1x5x32x128`: `19.44 µs` → **`4.13 µs` (`4.7×` faster)**.
- **End-to-End `dolly -n=3` Results (2 warm examples, `-dtype=f16`, `draft_block=5`)**:
  - **Decode**: `7.27 tok/s` (`23.5s`) → **`7.43 tok/s` (`23.0s`, `+2.2%` step gain, `+15.7%` cumulative over baseline `6.42 tok/s`, `+11.6%` faster than Ollama `6.66 tok/s`, Total Wall `25.0s` vs Ollama `30.7s`)**.

### Step 6: L1-Hot Streaming Half-Precision → Q8_K/Q8_0 Activation Quantization & In-Tile Half Output Conversion in `FusedQuantizedDense`
- **Bottleneck**:
  - Post-Step-5 profiling of `swebench -n=3` showed `FusedQuantizedDense` (`Float16` in/out) spent **`11.14s` CPU in `float16ToFloat32AVX512Asm`** (`7.85s` in `ParallelConvertSlice[F16→F32]`) and **`4.78s` CPU in `float32ToFloat16AVX512Asm`** (`3.62s` in `ParallelConvertSlice[F32→F16]`).
  - Both `execQuantizedDenseGGMLPanel` and `execFusedMultiQuantizedDense` allocated a full `[M, K]` Float32 buffer (up to `80 MB` for `[1024, 19968]` `down_proj` prefill), ran a separate `ParallelConvertSlice` pass across DRAM, and then ran a second parallel wave reading that Float32 buffer back from DRAM to quantize into `(qx, dxPairs)`.
  - Single `execFusedQuantizedDense` (`down_proj`, `O_proj`, `lm_head`, `fc`) and the `M > 6` prefill branch of `execFusedMultiQuantizedDense` (`QKV+gate`) wrote full `[M, N]` Float32 outputs to DRAM and then ran a separate trailing `ParallelConvertSlice[F32→F16/BF16]` pass instead of converting tiles inline while L1/L2-hot via `QuantizedPanelGEMMConfig.TilePostFn`.
- **Changes**:
  - Added `quantizeGGMLPanelActivationsFromBuffer` + `quantizeGGMLPanelHalfActivations` in `internal/gobackend/fusedops/quantizeddense_ggml_unpack.go` using pooled L1D-resident `4096`-float (`16 KiB`) chunks (`quantActHalfChunkPool`, `sync.Pool`) to convert (`ActiveHalfSliceConverters()`) and quantize (`GetQuantizeGGMLActivationsArchDispatcher()` / scalar) `Float16`/`BFloat16` rows directly into `(qx, dxPairs)` in a single wave (parallelizing for `M*K >= 65536 && M > 1` so tiny decode inputs like `5×6656` avoid worker wakeups). Wired into both `execQuantizedDenseGGMLPanel` and `execFusedMultiQuantizedDense`.
  - Added `makeHalfTilePostFn` in `internal/gobackend/fusedops/quantizeddense.go` and wired `TilePostFn` through `execQuantizedDenseGGMLCore` / `execQuantizedDenseGGMLPanel` and the `M > 6` non-gated prefill branch of `execFusedMultiQuantizedDense` (`quantizeddense_multi.go`), converting each L1/L2-hot Float32 output tile directly to `Float16`/`BFloat16` across AVX-512, AVX2, ARM64 NEON/SME, and scalar fallback without a trailing DRAM pass.
  - Added bit-exact unit tests (`TestFusedQuantizedDenseHalfFusedActAndOut`, covering `F16`/`BF16`, `Q4_K`/`Q8_0`, single/multi, bias/SiLU) and `BenchmarkFusedQuantizedDenseHalfFused` in `quantizeddense_half_test.go`.
- **Microbenchmark Results (`BenchmarkFusedQuantizedDenseHalfFused`, Ryzen 9 9950X3D)**:
  - `Prefill_F16_Q4K_M1024_K19968_N6656`: `34.97 ms` → **`31.36 ms`** (`+11.5%` faster; `29.33–31.36 ms`, `56 → 40 allocs`).
  - `Prefill_F16_Q4K_M1024_K6656_N4096`: `7.67 ms` → **`7.27 ms`** (`+5.5%` faster; `6.85–7.27 ms`, `57 → 42 allocs`).
  - `Decode_F16_Q4K_M5_K6656_N6656`: `158.3 µs` (`36 allocs`) → **`142.8 µs` (`26 allocs`, `+10.8%` faster)**.
- **End-to-End Results (2 warm examples, `-dtype=f16`, `draft_block=5`)**:
  - **`swebench -n=3`**: Prefill `171.87 →` **`179.31 tok/s`** (`10.9s → 10.4s`, `+4.3%`, **`2.42×` faster than Ollama `74.03 tok/s`**), Decode `8.66 →` **`8.78 tok/s`** (`29.3s → 28.9s`, `CPUTime/tok=899.7 ms`, `+10.0%` over baseline `7.98 tok/s`, **`+13.7%` faster than Ollama `7.72 tok/s`**), Total `39.4s`.
  - **`dolly -n=3`**: Prefill `165.33 →` **`176.69 tok/s`** (`1.9s`, **`2.52×` faster than Ollama `70.00 tok/s`**), Decode `7.43 →` **`7.52 tok/s`** (`23.0s → 22.7s`, `+17.1%` over baseline `6.42 tok/s`, **`+12.9%` faster than Ollama `6.66 tok/s`**), Total **`24.6s`** vs Ollama **`30.7s`**.
- **Also Analyzed (No Change Needed)**:
  - `FusedDense((Float16)[1, 5, 6656], (Float16)[1664, 6656])`: Initial `GOMLX_OP_PROFILE=5` showed `552.5 µs` (`40.1 GB/s`), but `pprof` + a 709 MiB cold-DRAM ring benchmark (`32 × 22.15 MB`) showed steady-state cached execution is already **`381 µs` (`58.10 GB/s`, 98% of DDR5 peak)** — the higher `552.5 µs` average was due to the one-time `avx512PrepackRHSFloat16` on the first run of the 5-run window plus inter-op overlap.
  - `go:ops_sequential` vs default `go` (`ops_parallel`): Tested on `dolly -n=3` (`7.35 tok/s` / `23.3s` vs `7.43 tok/s` / `23.0s`), confirming default inter-op parallelism is slightly faster.

### Final End-to-End `-n=11` Results (10 Warm Examples, Ryzen 9 9950X3D, `-dtype=f16`, DFlash-2 `draft_block=5`)

| Benchmark (`-n=11`) | Metric | Ollama CPU (saved) | GoMLX `"go"` (Optimized) | Speedup vs Ollama |
| :--- | :--- | ---: | ---: | ---: |
| **Dolly** (`-prompt_tokens=1024`) | Prefill | `73.90 tok/s` (`39.3s`) | **`179.15 tok/s`** (`16.2s`) | **`2.42×`** |
| **Dolly** (`2.86 tok/step`, `46.6%` acc) | Decode | `7.85 tok/s` (`1m40s`) | **`8.99 tok/s`** (`1m26s`, `885.9 ms` CPU/tok, `7.97` cores) | **`1.15×` (`+14.5%`)** |
| **Dolly** | Total Wall | `2m19s` (`139.6s`) | **`1m42s`** (`102s`) | **`1.37×`** |
| **SWE-bench** (default `-prompt_tokens=1024`; Ollama saved at `8192`) | Prefill | `73.74 tok/s` (`4m20s`) | **`182.21 tok/s`** (`51.6s`) | **`2.47×`** |
| **SWE-bench** (`2.65 tok/step`, `41.3%` acc) | Decode | `7.50 tok/s` (`2m50s`) | **`8.12 tok/s`** (`2m36s`, `984.4 ms` CPU/tok, `7.99` cores) | **`1.08×` (`+8.3%`)** |
| **SWE-bench** | Total Wall | `7m11s` (`8192` prompt) | **`3m28s`** (`1024` prompt) | — |

Verification: `GOEXPERIMENT=simd go test ./...`, `GOEXPERIMENT=none go test ./gobackend ./internal/gobackend/fusedops/... ./internal/gobackend/ops/...`, `GOEXPERIMENT=simd go test -race ./internal/gobackend/fusedops/... ./internal/gobackend/ops/...`, and `GOOS=darwin GOARCH=arm64` / `GOOS=linux GOARCH=arm64` builds all pass.





















---

## 2026-12-25: Gemma 4 E2B (BF16) & Qwen 3.5 4B (Q4_K_M) CPU Optimizations (`ollame` Go Backend)

### Target & Baseline (AMD Ryzen 9 9950X3D 16c/32t, AVX-512 / AVX-512 BF16 / AVX-512 VNNI, Go `1.27.4`, `GOEXPERIMENT=simd`)

Comparing `ollame` (`go` CPU backend, `--kv-max-disk 0`) against Ollama (`llama.cpp` CPU) on GSM8K:
- **`google/gemma-4-E2B-it` (`BF16`, 35 layers, 20 double-wide `FFN=12288` layers, 28 sliding-window `headDim=256` + 7 global `headDim=512` layers)**:
  - Baseline `ollame` (`--limit 20` / `--limit 3`): prefill `1,131.4 / 1,138.9 tok/s` (vs Ollama `2,102.6 tok/s`), decode `11.5 / 11.9 tok/s` (vs Ollama `12.0 tok/s`).
  - Baseline standalone `1000`-token profile (`prof`): prefill `854.6 ms` (`1,170.2 tok/s`: `FusedDense` `707.1 ms`, `SDPA` `88.3–93.2 ms`, `Mul` `29.1 ms`, `FusedLayerNorm` `23.7 ms`), decode `85.3 ms/tok` (`11.7 tok/s`, `63s` CPU for 63 tokens).
- **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K` + `Q8_0`, `2.88 GiB` weights, `Float32` KV cache = `3.15 GiB` `/api/ps` vs Ollama's `2.93 GiB` `Float16` KV cache)**:
  - Baseline `ollame` (`--limit 20` / `--limit 3`): prefill `896.4 / 891.5 tok/s` (already `1.91×` faster than Ollama `470.3 tok/s`), decode `17.4 tok/s` (vs Ollama `18.4 tok/s`).

### Implemented Optimizations

1. **M=1 Decode MatMul `DRAMWorkers` Cap & `PREFETCHNTA` (AVX-512, AVX2, ARM64 NEON)**:
   - Added `PREFETCHNTA` lookahead to M=1 streaming assembly kernels (`internal/gobackend/dot/matmul/{avx512,avx2}/large_m1_amd64_*.s`) and capped `batchSize == 1 && lhsCrossSize == 1` worker count to `backend.DRAMWorkers(streamingBytes)` in both single-RHS and multi-RHS paths across `avx512/large.go`, `avx2/large.go`, and `neon/large.go` (plus regenerated `gen_large_{bf16,f16,f64}.go`).
   - **Result (Gemma 4 E2B decode)**: `11.7 → 12.1 tok/s`, CPU time dropped **`3.1×`** (`63s → 20.1s` for 63 tokens), and decode SDPA dropped **`2.24×`** (`190.2 → 84.9 ms`) because non-temporal weight streaming stopped evicting the KV cache from L3.

2. **AVX-512 N-Tiled Cached-RHS Prefill GEMM (`M >= 8`), `DirectTileStore`, Gated-MLP (`GeGLU`/`SwiGLU`) Fusion, & `Kc=512` Tuning**:
   - Added `Epilogue.DirectTileStore` + `ApplyEpilogueLocalTile` (`matmul/epilogue.go`), `GatedMultiRHSExecFn` (`matmul/matmul.go`), generalized `fuseGatedMultiDenseMul` (`executable.go`) to fuse `Mul(sib0, sib1)` on `OpTypeFusedDense` as well as `OpTypeFusedQuantizedDense`, and implemented `nodeFusedMultiDense.TryFuseGatedMul()` + `execFusedMultiDense*Gated` (`fusedops/dense/{dense,multidense}.go`).
   - Added `avx512LargeNTiledCachedRHS*` and `avx512LargeGatedMulti*` (`matmul/avx512/{avx512,large}.go`, `M >= 8`): packs LHS once in parallel, partitions N into balanced disjoint strip blocks (with M sub-tiling when `len(blocks) < 3*maxWorkers`), accumulates all K-panels into private L2-resident tiles (eliminating 4 KiB stride aliasing and full `[M, N]` Float32 scratch traffic), applies epilogue/gated multiply in L2, and writes directly to BF16/F16 output via `DirectTileStore`. Raised `AVX512ParamsBFloat16.PanelContractingSize` (`Kc`) from `256` to `512` when `AVX512UseBF16` is enabled (32 KiB RHS strip fits in 48 KiB L1d, halving K-panel `accum` round-trips).
   - **Result (Gemma 4 E2B)**: Prefill `Mul` dropped **`9.4×`** (`29.1 → 2.8 ms`), `FusedDense` dropped `707.1 → 572.8–590.5 ms`, `M=42` prefill sped up **`1.55×`** (`152.9 → 98.5 ms`), and decode improved further to **`12.6 tok/s`** (`79.6 ms/tok`).

3. **SDPA Leading+Trailing Boolean Mask Trimming (`uint64` Scan), AVX-512 `4×4` F32 QKT, & Native AVX-512 BFloat16 `VDPBF16PS` SDPA**:
   - Upgraded `sdpaActiveKVRangeForBlock` across AVX-512 (`fusedops/avx512/sdpa.go`), AVX2 (`fusedops/avx2/sdpa.go`), and ARM64 NEON (`dot/matmul/neon/sdpa_arm64.go`) with 8-byte `uint64` `firstTrueBoolIdx`/`lastTrueBoolEnd` to skip both leading sliding-window and trailing causal `false` spans.
   - Added 4-query × 4-key `VFMADD231PS` loop (`16` ZMM accumulators) to `sdpaQKT4RowsAVX512Asm` (`fusedops/avx512/sdpa_amd64.s`), cutting Gemma 4 prefill SDPA from `93.2 → 73.9 ms`.
   - Added native BFloat16 SDPA hook (`sdpa_arch.go`, `fusedops/sdpa.go`) and `DispatchSDPABFloat16AVX512` (`fusedops/avx512/sdpa_bf16{,_amd64.s,_test.go}`) executing `Q@K^T` via `4×4` `VDPBF16PS` and `P@V` via `VPUNPCKLWD`/`VPUNPCKHWD` + `VDPBF16PS` + `VCVTNE2PS2BF16` + `VPERMQ` directly on BFloat16 Q/K/V/output with zero Float32 tensor copies.
   - **Result (Gemma 4 E2B prefill SDPA)**: `93.2 → 73.9 →` **`34.3 ms`** (**`2.72×` faster**).

4. **Fused AVX-512 BFloat16 `RMSNorm` & Hardware `VCVTNE2PS2BF16` Converter**:
   - Added `RMSNormBFloat16RowsArchFn` (`layernorm_arch_trailing.go`, `fusedops/rmsnorm.go`) and `DispatchRMSNormBFloat16RowsAVX512BF16` (`fusedops/avx512/rmsnorm_bf16{,_amd64.s}`): computes Pass 1 sum-of-squares via 4×-unrolled `VDPBF16PS` (`128` BF16s/iter) and Pass 2 normalize+scale+store via `VPMOVZXWD`+`VPSLLD`+`VMULPS`+`VCVTNE2PS2BF16` with zero per-row Float32 scratch (`FusedLayerNorm` `25.2 → 21.0 ms`, now DRAM-bandwidth bound at ~68 GB/s across 1.43 GB read+write).
   - Upgraded `avx512Float32ToBFloat16Slice` (`internal/gobackend/avx512/half_conv_amd64.{go,s}`) to hardware `VCVTNE2PS2BF16` (`128` elements/iter) / `VCVTNEPS2BF16` when `IsAVX512BF16Allowed`.

### Discarded Experiments & Analysis Notes

- **`PREFETCHT0` inside `large_amd64_bfloat16_bf16.s` (`k_pair_loop_vdpbf16`)**: Adding 5 `PREFETCHT0` instructions per 2 K-pairs regressed Gemma 4 prefill `FusedDense` by `+24 ms` (`577 → 601 ms`) because the RHS strip is already L1d-hot across 31/32 passes and extra prefetch uops slowed the tight `VDPBF16PS` loop. Reverted.
- **Raw unpacked `[M,K]@[N,K]^T` `4×4` `VDPBF16PS` (no `PackLHS`)**: Benchmarked `avx512SmallTransposedTile4x4BFloat16BF16Asm` tiled `32×32` on Gemma 4 shapes: achieved only `4.25 TFLOP/s` on `down_proj` (`1000×12288×1536`) and `5.24 TFLOP/s` on `gate_proj` (`1000×1536×12288`) vs `6.4–8.2 TFLOP/s` for K2-interleaved packed `8×32`. Discarded.
- **Single-strip N-blocks for `N=1536` `down_proj`**: Switching `N=1536` (`48` strips) from 16×3-strip blocks to 48×1-strip blocks eliminated M-splitting but tripled `packedLHS` (`24.6 MiB`) sweeps (`48×` vs `16×`), regressing `FusedDense` `577 → 592 ms` (`+14 ms`). Reverted for `totalStrips >= maxWorkers` (kept single-strip blocks only for small `N < maxWorkers`, e.g., `N=256`).
- **Interleaving `rhsSlice0`/`rhsSlice1` inside `mOff += 128` (`+30 ms`) & removing `mOff += 256` (`+35 ms`)**: At `Kc=512`, alternating two 64 KiB RHS strips evicted both from 48 KiB L1d; removing `mOff += 256` caused `1000×512×2B = 1 MiB` `lhsPanel` to spill L2 across strips. Both reverted; keeping `mOff += 256` separate per RHS matrix was optimal.
- **`M-outer` tiling (`mc=64/128/256`) & `targetMSubs=2`**: Regressed prefill (`0.78–1.19×` vs `1.48×` for K-outer, and `+38 ms` for `targetMSubs=2`). Reverted.
- **Qwen 3.5 4B (`Q4_K_M`) decode bandwidth analysis**: `FusedQuantizedDense` streams `3.021 GB` weights (`1.56 GiB` `Q4_K` + `1.32 GiB` `Q8_0`) in `54.0 ms/tok` (`56.0 GB/s`), close to dual-channel DDR5 physical ceiling (`58.8–62.3 GB/s` in `hw_probe_v1.json`). Pinning 4 workers to CCD0 (`taskset -c 0,1,2,3`) reached `18.8 tok/s` (`prompt=200`) / `17.9 tok/s` (`prompt=1000`); the remaining gap vs Ollama's `18.4 tok/s` is largely due to `Float32` vs `Float16` KV cache (`3.15 GiB` vs Ollama's `2.93 GiB` `/api/ps` size; `FusedScaledDotProductAttention` takes `1.55 ms/tok` on 64 MiB Float32 KV).

### Results Summary (AMD Ryzen 9 9950X3D, AVX-512)

| Benchmark | Model | Metric | Baseline | Optimized | Ollama CPU (`ollama-cpu.md`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Standalone `prof`** (`1000` tok) | `gemma-4-E2B-it` (`BF16`) | Prefill | `1,170.2 tok/s` (`854.6 ms`) | **`1,522–1,580 tok/s`** (`633–657 ms`, **`+33%`**) | — |
| **Standalone `prof`** (`64` tok) | `gemma-4-E2B-it` (`BF16`) | Decode | `11.7 tok/s` (`85.3 ms/tok`) | **`12.6 tok/s`** (`79.6 ms/tok`, `3.1×` less CPU) | — |
| **`ollame` GSM8K** (`--limit 3`/`5`, `--kv-max-disk 0`) | `gemma-4-E2B-it` (`BF16`) | Prefill | `1,131.4 / 1,138.9 tok/s` | **`1,355.0 tok/s`** (`--limit 5`, **`+19.8%`**) | `2,102.6 tok/s` |
| **`ollame` GSM8K** (`--limit 3`/`5`, `--kv-max-disk 0`) | `gemma-4-E2B-it` (`BF16`) | Decode | `11.5 / 11.9 tok/s` | **`12.0 tok/s`** (**parity with Ollama**) | `12.0 tok/s` |
| **`ollame` GSM8K** (`--limit 5`, `--kv-max-disk 0`) | `Qwen3.5-4B:Q4_K_M` | Prefill | `896.4 tok/s` | **`872.6 tok/s`** (`1.86×` faster than Ollama) | `470.3 tok/s` |
| **`ollame` GSM8K** (`--limit 5`, `--kv-max-disk 0`) | `Qwen3.5-4B:Q4_K_M` | Decode | `17.4 tok/s` | **`17.1–17.6 tok/s`** (`100%` GSM8K on 5Q) | `18.4 tok/s` |

Verification: `GOEXPERIMENT=simd go test ./...`, `go build ./...` (no-SIMD), `GOEXPERIMENT=simd go test -race ./internal/gobackend/avx512 ./internal/gobackend/dot/matmul/{avx512,avx2} ./internal/gobackend/fusedops/{avx512,avx2,dense}`, `GOMLX_GO_SIMD_AVX512=0` AVX2 fallback tests, native AVX2 tests on `wallabi` (Intel i9-12900K), and ARM64 NEON/SME tests on `pea` (Apple M6) all pass.

---

## 2026-12-25 (Round 2): Gemma 4 E2B (BF16) Prefill — Physical-Core Pinning & Zero-Pack Direct-LHS `6×64` AVX512_BF16

### Root-Cause Diagnosis (Why Gemma 4 E2B Prefill Was `1,458–1,521 tok/s` vs Ollama `2,103 tok/s`)

Verified GGUF tensor metadata of Ollama's `gemma4:e2b-it-bf16` matches `google/gemma-4-E2B-it` 1-to-1 (`35` layers, `1.87B` active BF16 matmul params, `~3,754 GFLOP` for `M=1000`). Deep profiling on AMD Ryzen 9 9950X3D (16 physical cores / 32 threads: CCD0 cores `0..7` w/ 96 MiB 3D V-Cache, CCD1 cores `8..15` w/ 32 MiB L3) revealed four bottlenecks:

1. **OS Scheduler SMT-Sibling Collisions & Cross-CCD Worker Migration (Biggest Bottleneck)**:
   - Probing `SYS_getcpu` across 5 waves of `SaturateUpTo(16)` with unpinned Go workers showed only **`9–15 / 16` distinct physical cores** active per wave (**up to 7 SMT sibling collisions**, 1–3 mid-wave migrations, and uneven CCD0/CCD1 splits like `11/5`).
   - L1-hot 16-core `Packed8x32` dropped from **`9.91 TF/s` (pinned `0..15`)** to **`6.73 TF/s` (unpinned)**.
   - Even after pinning `EnterExecution()`'s main goroutine to core `0`, `executeParallel` handed ~65% of transformer layer execution to an unpinned `interOpWorkerLoop` goroutine (leaving core `0` parked in `wg.Wait()` while the unpinned inter-op worker collided with cores `1..15`), costing **`50.6 ms`** (`593.2 → 542.6 ms` when compared against `go:ops_sequential`).
2. **Redundant `PackLHS` + M-Split Weight Re-Reads in `avx512LargeNTiledCachedRHS`**:
   - For `N=1536` (`down_proj`, `o_proj`), `len(blocks) = 16 < 3*maxWorkers` triggered `targetMSubs = 3`, streaming the `36 MiB` `down_proj` weight matrix from DRAM **3×** (`+1.34 ms/layer = +27 ms`), while Step-1 `PackLHS` cost `~0.85 ms` (`47 MiB` DRAM R+W) and a full-chip barrier per call.
   - `avx512LargeMultiBFloat16` (`Q+K+V`) still fell through to the legacy per-worker `PackLHS` + `8×32` path (`~350 ms` CPU / run).
3. **`8×32` Register Blocking (`16` ZMM accumulators) vs. `6×64` (`24` ZMM accumulators) Direct-LHS**:
   - In row-major `[M, K]` BFloat16 LHS, consecutive K-pairs `(lhs[r, 2p], lhs[r, 2p+1])` are **already contiguous 32-bit dwords** for `VPBROADCASTD` — no K2 transposition is needed on LHS.
   - A `6×64` microkernel (`24` ZMM accumulators, `4` RHS loads + `6` LHS broadcasts per K-pair) raises compute intensity from `1.60` → **`2.40` FMAs/load**, halves LHS L2/L3 traffic, and uses existing `Nr=32` K2-packed cached RHS panels directly (with `subK=256` keeping paired 64-col RHS strips = `32 KiB` inside 48 KiB L1d).
4. **Per-Row Call / `VZEROUPPER` Overhead in `DirectTileStore`**:
   - Calling `avx512Float32ToBFloat16Slice` once per 64-element row across `M=1000` × 192 tiles × 35 layers incurred `6.7M` calls (`1.19s` CPU across 5 runs, `0.67s` flat in Go wrapper).

### Implemented Optimizations

1. **Linux Physical-Core Worker Thread Pinning (`internal/gobackend/scheduler/topology_linux.go`, `scheduler.go`, `GOMLX_GO_PIN_WORKERS=true`)**:
   - `detectPhysicalCoreCPUs()` respects the process's `sched_getaffinity` mask, sorts online allowed CPUs by `(pkg, die, L3/CCD, core, cpuID)`, and emits one logical CPU per unique physical core first (keeping CCD0 `0..7` and CCD1 `8..15` contiguous, and on hybrid Intel CPUs like i9-12900K placing all 8 P-cores + 8 E-cores ahead of P-core SMT siblings).
   - Persistent `workerLoop(workerID)` goroutines lock their OS thread (`runtime.LockOSThread`) and pin to `physCoreCPUs[workerID]` (`1..N-1`), restoring affinity on `Close()`. `EnterExecution()` pins worker 0 to `physCoreCPUs[0]` (leaving SMT siblings free for Go runtime/GC/OS threads), and `fanOutWithID()` pins an active `interOpWorkerLoop` leader to `physCoreCPUs[0]` during waves (fast-path zero-syscall when already on core 0).
2. **Zero-Pack Direct-LHS `6×64` & `6×32` AVX512_BF16 Microkernels (`internal/gobackend/dot/matmul/avx512/large_direct_bf16{,_amd64.s,_test.go}`)**:
   - Implemented `avx512DirectLHS6x64BFloat16BF16Asm` (24 ZMM accumulators, 2×-unrolled K-pair loop, `1..5`-row remainder tail, odd-K `MOVWLZX` zero-extension) and `avx512DirectLHS6x32BFloat16BF16Asm` (12 ZMM accumulators for odd trailing 32-col strips).
   - Wired `avx512LargeNTiledCachedRHSBFloat16Direct`, `avx512LargeGatedMultiBFloat16Direct`, and `avx512LargeMultiBFloat16Direct` (`Q+K+V`) with worker-affine `ParallelizeChunksUpTo`, eliminating `PackLHS` (`0.00%` in pprof) and `packedLHS` allocations.
   - Upgraded `avx512LargeNTiledCachedRHS*` and `avx512LargeGatedMulti*` (`large.go` + generated `bf16`/`f16`/`f64`) to worker-affine `ParallelizeChunksUpTo` and removed redundant M-splitting when `len(blocks) >= maxWorkers`.
3. **2D Tile `Float32→BFloat16` Converter & Fused Final-K `DirectOut` BF16 Store (`matmul/epilogue.go`, `half_conv_arch.go`, `avx512/half_conv_amd64.{go,s}`, `avx512/large_direct_bf16_store_amd64.s`, `fusedops/dense/{dense,multidense}.go`)**:
   - Added `Float32ToBFloat16Tile` (specialized `cols == 64` `VCVTNE2PS2BF16` loop) as a fast fallback for `DirectTileStore`, and added `Epilogue.DirectOut` + `HasValueWork()` so `avx512DirectLHS6x64ToBF16Asm` fuses final-K `VADDPS`, optional gated `VMULPS` (`up_proj * act(gate_proj)`), and `VCVTNE2PS2BF16` direct BFloat16 store straight from ZMM registers into `outBF16` across single-target (`down_proj`, `o_proj`, `q_proj`, `per_layer_proj`, `ple_proj`), multi-target (`Q+K+V`), and gated-MLP (`gate+up`) prefill (`float32ToBFloat16TileAVX512BF16Asm` `1.03s → 0.00%`, `avx512MulInPlaceFloat32` `0.08s → 0.00%`, standalone `1000`-token prefill `539.6 → 535.4 ms` = **`1,867.7 tok/s`**, `5`-run pprof `2.72 → 2.68 s`).

### Discarded Experiments & Notes

- **Direct-LHS `8×32` on 4K-aliased `K=12288` (`stride = 24 KiB`)**: Collapsed from `623.5 → 322.3 GF/s/core` (`-48%`) due to 8 rows aliasing the same 12-way 48 KiB L1d set + DTLB thrashing (`down_proj_12288` `10.59 ms`). Replaced by `6×64` (only 6 rows in 12-way L1d, half the LHS traffic, and `4.5–4.6 ms` in-model!).
- **Row-major `memcpy` `[M, K] → [numKP, M, 512]` / K-chunked 4-panel `rmChunk` copy**: Adding a `0.83 ms` copy wave regressed `down_proj_12288` (`7.93–9.28 ms` vs `5.31 ms` / `4.55 ms` in-model Direct `6×64`). Discarded.
- **`Packed 6×64` vs `Direct 6×64` on `down_proj_12288`**: `Packed 6×64` (`0.82 ms` pack + `4.57 ms` GEMM = `5.39 ms`) did not beat `Direct 6×64` (`5.31 ms` cold, `4.55 ms` in-model with L3-warm `gate+up` output). Discarded.
- **`go:parallelism=32` (SMT) after pinning**: With physical-core pinning + `6×64` saturating all 16 Zen 5 AVX-512 pipes (`9.12 TFLOP/s`), `parallelism=32` regressed Gemma 4 prefill `539.6 → 662.9 ms` (`-18.6%`), confirming default physical-core parallelism (`16`) is strictly optimal.

### Results Summary (AMD Ryzen 9 9950X3D, AVX-512, `--kv-max-disk 0`, `cached_prompt_tokens=0`)

| Benchmark | Model | Metric | Original Baseline | Round 1 (PR #131) | **Round 2 (Pinned + Direct `6×64`)** | Ollama CPU (`ollama-cpu.md`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Standalone `prof`** (`1000` tok) | `gemma-4-E2B-it` (`BF16`) | Prefill | `1,170.2 tok/s` (`854.6 ms`) | `1,521.4 tok/s` (`657.3 ms`) | **`1,867.7 tok/s` (`535.4 ms`, `+59.6%`)** | — |
| **Standalone `prof`** (ablation) | `gemma-4-E2B-it` (`BF16`) | `PIN_WORKERS=0` vs `1` | — | — | `716.0 ms` → **`539.6 ms` (`+32.7%`)** | — |
| **`ollame` GSM8K** (`--limit 5`) | `gemma-4-E2B-it` (`BF16`) | Prefill | `1,131.4 tok/s` | `1,355.0 tok/s` | **`1,804.2 tok/s` (`+59.5%`, `0.86×` Ollama)** | `2,102.6 tok/s` |
| **`ollame` GSM8K** (`--limit 5`) | `gemma-4-E2B-it` (`BF16`) | Decode | `11.5 tok/s` | `12.0 tok/s` | **`12.7 tok/s` (`1.06×` faster than Ollama)** | `12.0 tok/s` |
| **Standalone `prof`** (`1000` tok) | `Qwen3.5-4B:Q4_K_M` | Prefill | — | `902.1 tok/s` (`1,108.5 ms`) | **`1,012.2 tok/s` (`987.9 ms`, `+12.2%`)** | — |
| **`ollame` GSM8K** (`--limit 5`) | `Qwen3.5-4B:Q4_K_M` | Prefill | `896.4 tok/s` | `872.6 tok/s` | **`1,009.9 tok/s` (`2.15×` faster than Ollama)** | `470.3 tok/s` |
| **`ollame` GSM8K** (`--limit 5`) | `Qwen3.5-4B:Q4_K_M` | Decode | `17.4 tok/s` | `17.1–17.6 tok/s` | **`17.5 tok/s`** (`100%` GSM8K on 5Q) | `18.4 tok/s` |

Verification: `GOEXPERIMENT=simd go test ./...`, `go test` (no-SIMD), `GOEXPERIMENT=simd go test -race ./internal/gobackend/{scheduler,avx512,dot/matmul/avx512,fusedops/dense} ./gobackend`, `GOMLX_GO_SIMD_AVX512=0` AVX2 fallback tests, native AVX2 + hybrid P/E Linux pinning tests on `wallabi` (Intel i9-12900K), and ARM64 Darwin tests on `pea` (Apple M6) all pass.

---

## 2026-12-27: NVIDIA Dory2.0 4B (`BF16` GGUF, `K=4` Loops, Gated Delta Product) CPU Optimizations

### Workload & Roofline Characterization

Target model: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (`BF16`, `7.67 GiB` loaded in `ollame`): `hidden_size=3072`, `intermediate_size=12288`, `hidden_act=relu2` (non-gated MLP), 52 physical layers (`14` input + `24` recurrent × `K=4` loops + `14` output = **124 effective layer passes/token**: `56` Gated Delta Product linear-attention passes, `53` `relu2` MLP passes, `15` NoPE full-attention passes), `linear_num_value_heads=96`, `linear_value_head_dim=32`, `linear_num_key_heads=8`, `linear_key_head_dim=64`, `linear_conv_kernel_dim=4`, `linear_num_householder=3` (virtual sequence length `3*S` with `2/3` of `Q` rows identically zero), `loop_conditioning_hidden_size=256`, `loop_adapter_rank=256`.

- **Decode bandwidth roofline**: Because the 24 recurrent layers (`~3.56 GB`) exceed the 96 MiB L3 cache and are traversed 4× per token, each decode step streams **`16.03 GB`** of BF16 weights from DRAM. On the Ryzen 9 9950X3D test host (`~/.cache/gomlx/compute/hw_probe_v1.json`, dual-channel DDR5 read ceiling `58.8 GB/s`), the theoretical hardware floor is **`272.6 ms/tok` (`3.67 tok/s`)**.
- **Baseline profiling** (`ollame` GSM8K `--limit 3`, `--kv-max-disk 0`, `cached_prompt_tokens=0`: prefill `310.2 tok/s`, decode `3.48 tok/s` / `287.3 ms/tok`; standalone `hf-generate` `1000`-token `swebench`: prefill `273.6 tok/s`, `MaxRSS=11.4 GiB`, `GOMLX_OP_PROFILE` op sum `3.3 s`):
  1. **461 un-folded pure-constant `FusedDense` ops per step**: Dory2.0's loop-conditioning network (`mlp_0`, `mlp_2`, `entry_gamma/beta/input_mix/exit_gate`, `gamma_head/beta_head/gate_head/adapter_gate`) depends only on constant sinusoidal loop embeddings, yet `analyzeFoldedConstants` excluded `ConstantCacheNodeData` (`FusedDense`/`DotGeneral`), re-executing 461 constant matmuls on every prefill & decode step (`FusedDense` calls/run: `934` decode, `1401` prefill).
  2. **Decomposed `Relu2` (`Square(Relu(x))`)**: `TypeRelu2` lacked a backend `ActivationType`, leaving 53 `[1, S, 12288]` `Mul` passes (`77.5 ms`) and preventing in-register `avx512DirectLHS6x64ToBF16Asm` BF16 store fusion on `up_proj`.
  3. **`FusedLinearAttention` chunked prefill (`558.1 ms`, `17.45%` of CPU samples)**: Repeated Q/K/G/L work across all `96` V-heads (`12×` K-head repetition), computed full dense `3*S` Q rows even though `2/3` of GDP `m=3` Q rows are identically zero, ran 1-vector forward substitution on `D=32`, and spent `1.26 s` CPU samples in `math.archExp` when `minG < -40`.
  4. **GDP `[v, k, q]` 1D Depthwise `ConvGeneral` (`~11 s` CPU samples)**: `ConvGeneral` converted `[1, S+3, 11264]` `BF16 → F32`, ran `F32` depthwise conv, converted `F32 → BF16`, and ran standalone `SiLU`; meanwhile `gomlx`'s `GatedDeltaProduct` concatenated `[v, k, q]` (`[1, S, 11264]`) before conv and sliced it back after (~2.5 GB memcpy/prefill), and uncached inference materialized a zero-pad `Concatenate`.

### Optimizations Implemented

1. **Pure-Constant `ConstantCacheNodeData` Folding & Multi-Frontier Interior Skipping (`internal/gobackend/folded_constants.go`, `executable.go`, `folded_constants_test.go`)**:
   - Removed the `ConstantCacheNodeData` exclusion in `analyzeFoldedConstants` so pure-constant `FusedDense`/`DotGeneral` subgraphs fold into tiny cached output frontiers (`[1, 1, 3072]` / `[1, 1, 256]`, `~2.7 MiB` total for Dory2.0).
   - Added `foldedSkipAllReady = -2` and `foldedFrontiersTotal` / `foldedFrontiersFilled` atomic counter on `FunctionExecutable` so interior nodes feeding multiple cached frontiers (e.g., `conds[loop]`) are skipped once all frontiers are populated (reset in `Finalize()`).
   - **Impact**: Eliminated all 461 constant `FusedDense` ops/step (`934 → 473` decode, `1401 → 709` prefill; summed op time `334.7 → 282.5 ms` decode, `-100 ms` prefill).

2. **First-Class `compute.ActivationRelu2` (`ActivationSquaredRelu`) + Fused In-Register AVX-512 Direct BF16 Store (`ops_fused.go`, `internal/gobackend/activations/`, `dot/matmul/epilogue.go`, `dot/matmul/avx512/large_direct_bf16*`, `fusedops/dense/{dense,multidense}.go`, `gomlx/ml/layers/activation/activation.go`, `gomlx/ml/nn/quantized_dense.go`)**:
   - Added `ActivationRelu2` (`y = max(x, 0)^2`, alias `ActivationSquaredRelu`, `VJPRequiresInput() == false` with `dy/dx = 2*max(x, 0)` or `2*sqrt(max(y, 0))`) across scalar, portable SIMD forward/VJP/RowPostOp (`Float32`, `Float64`, `BFloat16`, `Float16`), compliance tests (`support/backendtest/fused_activation.go`), and GoMLX `activation.TypeRelu2` / `nn.QuantizedDense` / `autodiff`.
   - Added `Epilogue.ActivationType`, `HasNonActivationWork()`, and `actMode` (`0=none, 1=Relu, 2=Relu2`) to `avx512DirectLHS6x64ToBF16Asm` (`large_direct_bf16_store_amd64.s`), fusing `VMAXPS` + `VMULPS` in ZMM registers immediately before `VCVTNE2PS2BF16` with zero extra L2 tile pass.
   - **Impact**: Eliminated all 53 `[1, S, 12288]` `Mul` passes (`Mul` `77.5 → 39.5 ms`), and `up_proj` `FusedDense` with fused `Relu2` ran slightly faster (`230.3 → 226.7 ms`) than prior `Relu` without direct BF16 store.

3. **`FusedLinearAttention` Chunked Prefill Optimizations (`internal/gobackend/fusedops/linear_attention_{chunked,simd,test}.go`)**:
   - **K-head sub-group sharing (`headRepeat > 1`)**: Partitioned each K-head's V-heads into `subGroups` so `totalKGroups * subGroups >= effPar` while keeping per-subgroup state `<= 128 KiB` (L2-resident). For Dory2.0 (`8` K-heads × `12` V-heads, `effPar=16`), runs `16` tasks of `6` V-heads sharing `Q, K, Q@K^T, K@K^T, K^T` (**6× reduction** in redundant Q/K work), using dynamically sized pooled `extraStates`.
   - **Exact sparse-Q row compaction (`len(qNonZero)*4 <= c*3`)**: Compacts non-zero `Q` rows so `Q@K^T`, `attnA`, `Q_dec@S`, and `A@U` perform **3× fewer FLOPs** for GDP `m=3` with exact output.
   - **4-row × `2*vLen`-col blocked `unitLowerTriSolveF32SIMD`**: Pinned 8 independent FMA accumulators in SIMD registers and resolved each 4×4 diagonal block in registers (fixing `D=32` previously falling back to a 1-vector loop).
   - **Shared `K^T @ (fac * U)` state update & raised `fastExp` threshold**: Transposed `kChunk → kChunkT` once per K-head sub-group via `transposeF32Blocked` + SIMD in-place `uMat` scaling; raised `fastExp` threshold from `minG >= -40` to `-80` with `-88` underflow short-circuit (`math.archExp` `1.26 s → < 0.1 s`).
   - **Impact**: `FusedLinearAttention` prefill dropped **`558.1 → 265.0 ms` (`2.11×` faster)** (`17.45% → 7.69%` of CPU samples).

4. **Native Half-Precision 1D Depthwise `ConvGeneral` + Fused `SiLU` + GDP Per-Stream Prefill Conv1D (`internal/gobackend/conv/{conv,depthwise1d,depthwise1d_simd}.go`, `executable.go`, `gomlx/ml/layers/attention/linear/{gdp,ops,builder}.go`)**:
   - Implemented native `BFloat16` and `Float16` channels-last 1D depthwise `ConvGeneral` with `Float32` accumulation (accepting `Float32` or half-precision kernels pre-deinterleaved into even/odd blocks), in-register fused `SiLU` (`conv1DDepthwiseK4{BF16,F16}SIMD`), and general activation support.
   - Extended `fuseConvPostOps` (`Conv1DDepthwiseFusionTarget`) to fuse `[ConvertDType(half→F32)] → Conv1DDepthwise → [Reshape/DynamicReshape] → [ConvertDType(F32→half)] → [FusedActivation]` into a single native half-precision `ConvGeneral`.
   - In `gomlx`'s `GatedDeltaProduct` (`gdp.go`), ran channel-independent causal depthwise Conv1d + activation separately on `vProj`, `kProj`, and `qProj` for prefill / dynamic `S` (`seqDim != 1`), eliminating `[B, S, 11264]` `Concatenate` + `Slice` (`~2.5 GB` memcpy/prefill), and enabled `PaddingPerDim([][2]int{{padLen, 0}})` in `causalDepthwiseConv1D` (`ops.go`, `builder.go`) when `!IsTraining && convState == nil` (keeping explicit zero-pad concat during training because `autodiff.convVJPWrtX` rejects asymmetric left padding).
   - **Impact**: `Conv1D + ConvertDType + SiLU` dropped from `~11 s → 1.52 s` CPU samples (`4.1×` less CPU), `Slice` `59 → 10 ms`, `ConvertDType` `224 → 110 ms`, `MaxRSS` `11.5 → 10.9 GiB`.

### Discarded / Deferred Analysis Notes

- **CCD-interleaving `DRAMWorkers` for decode**: Checked `hw_probe_v1.json` and L3 topology — dual-channel DDR5 saturates at `58.8 GB/s` at 8 cores on CCD 0 (`58.2 GB/s` at 16 cores), and current decode (`3.60 tok/s` = `278.1 ms/tok`) already sustains **`57.6 GB/s` (`98.0%` of hardware DDR5 ceiling)** across `16.03 GB/tok`. Interleaving CCDs cannot raise the dual-channel DDR5 ceiling.
- **Eliminating stateful `Concatenate([convState, x])` when `convState != nil`**: After per-stream conv1d and native BF16+SiLU fusion, total `runtime.memmove` across the entire model is `2.12%` of CPU samples, while `avx512DirectLHS6x64*` GEMM accounts for **`68.4%`** (running at `~8.8 TFLOP/s` across 16 cores). Left unchanged to avoid unnecessary graph/kernel complexity.

### Results Summary (AMD Ryzen 9 9950X3D, AVX-512, Go `1.27.4`, `GOEXPERIMENT=simd`, `--kv-max-disk 0`, `cached_prompt_tokens=0`)

| Benchmark | Metric | Baseline | **Optimized (Steps 1–4)** | Delta |
| :--- | :--- | ---: | ---: | ---: |
| **Standalone `hf-generate`** (`swebench`, `n=3`, `1000` tok) | Prefill | `273.60 tok/s` (`8.1 s`) | **`340.23 tok/s` (`6.5 s`)** | **`+24.3%`** |
| **Standalone `hf-generate`** (`swebench`, `1000` tok) | `FusedLinearAttention` / `MaxRSS` | `558.1 ms` / `11.4 GiB` | **`265.0 ms` / `10.9 GiB`** | **`2.11×` / `-0.5 GiB`** |
| **`ollame` GSM8K** (`--limit 3`, `3,196` prompt tok) | Prefill | `310.2 tok/s` (`10.30 s`) | **`409.5 tok/s` (`7.81 s`)** | **`+32.0%`** |
| **`ollame` GSM8K** (`--limit 3`) | Decode / GSM8K | `3.48 tok/s` (`287.3 ms/tok`) / `66.7%` | **`3.59 tok/s` (`278.7 ms/tok`) / `66.7%`** | **`+3.1%`** |
| **`ollame` GSM8K** (`--limit 5`, `5,103` prompt tok, `373` eval tok) | Prefill | — | **`409.0 tok/s` (`12.48 s`)** | **`+31.9%` vs limit-3 base** |
| **`ollame` GSM8K** (`--limit 5`) | Decode / E2E / GSM8K | — | **`3.60 tok/s` (`278.1 ms/tok`, `98.0%` DDR5) / `3.21 tok/s` / `80.0%`** | **`+3.3%` / `+8.8%`** |

Verification: `GOEXPERIMENT=simd go test ./...`, no-SIMD `go test`, `GOEXPERIMENT=simd go test -race`, `GOMLX_GO_SIMD_AVX512=0` AVX2 fallback tests, native AVX2 tests on `wallabi` (Intel i9-12900K), ARM64 NEON/SME tests on `pea` (Apple M6), and `gomlx` `ml/layers/activation`, `ml/layers/attention/linear`, `ml/nn`, `ml/zoo/transformer` (`TestDory2`), and `core/autodiff` tests all pass.

---

## 2026-12-28: NVIDIA Dory2.0 4B (`BF16` & `NVFP4`) Speculative Decoding (`loop_draft`) CPU Optimizations

Profiling NVIDIA Dory2.0 4B (`52` layers, `K=4` recurrent loops, `GatedDeltaProduct`) on AMD Ryzen 9 9950X3D (16 cores, AVX-512 BF16, dual-channel DDR5 `58.8 GB/s`, `GOEXPERIMENT=simd`, Go `1.27.4`) with self-speculative `loop_draft` (`hf-generate`, `-dataset dolly -n 2 -warmup 1 -gen_tokens 32`):

- **Baseline**:
  - `BF16 -draft=none`: Prefill `330.7 ms` (`63.50 tok/s`), Decode **`3.54 tok/s`** (`CPUTime/tok=1.1s`, `avg_cores=3.89`, `MaxRSS=10.9 GiB`)
  - `BF16 loop_draft block=4`: Prefill `462.9 ms` (`45.37 tok/s`), Decode **`4.13 tok/s`** (`+16.7%`, `CPUTime/tok=2.2s`, `avg_cores=9.27`, `3.10 tok/step`, `70.0%` acc)
  - `BF16 loop_draft conf=0.50 max=8`: Prefill `495.4 ms` (`42.39 tok/s`), Decode **`4.71 tok/s`** (`+33.1%`, `CPUTime/tok=2.0s`, `avg_cores=9.41`, `3.67 tok/step`, `88.9%` acc)
  - `NVFP4 -draft=none`: Prefill **`2,000 ms`** (`10.48 tok/s`), Decode **`3.65 tok/s`** (`CPUTime/tok=3.2s`, `avg_cores=11.85`, `MaxRSS=6.1 GiB`)
  - `NVFP4 loop_draft block=4`: Prefill **`2,600 ms`** (`8.02 tok/s`), Decode **`2.48 tok/s`** (`-32.1%` regression, `CPUTime/tok=4.9s`, `avg_cores=12.27`)

### Step 1: Small-`M` (`M = 2..8`) Direct-LHS `4×64`/`2×64` AVX512_BF16 Tails & `DRAMWorkers` Scaling

- **Bottleneck**: In BF16 `loop_draft` `pprof`, `avx512LargeKernelBFloat16BF16Asm` consumed **54.2%** of CPU samples (`57.29 s`), because `avx512LargeWithEpilogueBFloat16`, `avx512LargeMultiBFloat16`, and `avx512LargeGatedMultiBFloat16` gated the zero-pack direct-LHS kernel on `lhsCrossSize >= 8`. Bucketed verify steps (`M = 2, 4, 6`) fell back to the padded 8-row packed kernel (`50–75%` wasted FMAs + LHS packing + temp output buffers) and spawned all 16 cores even though `M <= 8` on AVX512_BF16 (`1.8+ TFLOP/s` on 4 cores vs `58.8 GB/s` DDR5) is strictly DRAM-bandwidth-bound. Furthermore, the direct-LHS assembly remainder handled `1..5` rows one row at a time (re-reading RHS 4× for `M = 4` and 2× for `M = 2`).
- **Changes** (`internal/gobackend/dot/matmul/avx512/{large_direct_bf16_amd64.s,large_direct_bf16_store_amd64.s,large_direct_bf16.go,large.go,gen_large_bf16.go,large_direct_bf16_test.go}`):
  - Added single-pass `4×64` (16 ZMM accumulators) and `2×64` (8 ZMM accumulators) remainder loops to both `avx512DirectLHS6x64BFloat16BF16Asm` and `avx512DirectLHS6x64ToBF16Asm`, so every verify bucket (`M = 2, 4, 6`) streams weights from DRAM once with zero LHS packing and fused in-register `Relu`/`Relu2` + `VCVTNE2PS2BF16` store.
  - Lowered the AVX512_BF16 direct-LHS threshold from `M >= 8` to `M >= 2` across single, multi-RHS, and gated-multi paths, and skipped `subK = 256` splitting when `mSubCount <= 6`.
  - Applied `backend.DRAMWorkers(...)` capping for `batchSize == 1 && AVX512UseBF16 && lhsCrossSize <= 8` (verified empirically: `dram_workers=4` beats `dram_workers=8` at `4.88` vs `4.73 tok/s` while cutting CPU time in half).
- **Results** (`dolly`, `-n 2 -warmup 1 -gen_tokens 32`, Ryzen 9 9950X3D):
  - `BF16 loop_draft block=4`: Decode **`4.13 → 4.33 tok/s` (`+4.8%`, `92.7%` of `4.67 tok/s` DDR5 roofline)**, `CPUTime/tok` **`2.2 s → 1.0 s` (`-55%`)**, `avg_cores` `9.27 → 4.38`.
  - `BF16 loop_draft conf=0.50 max=8`: Decode **`4.71 → 4.88 tok/s` (`+3.6%`, `+39.8%` over `draft=none`)**, `CPUTime/tok` **`2.0 s → 889.5 ms` (`-55.5%`)**, `avg_cores` `9.41 → 4.34`.

### Step 2: Keep Small-`M` (`M <= 8`) Multi-Dense Siblings Fused in One Parallel Dispatch

- **Bottleneck**: `shouldExecuteMultiRHSTogether` (`internal/gobackend/fusedops/dense/multidense.go`) only bypassed the `16 MiB` combined weight limit when `lhsCrossSize <= 1`, splitting Dory2.0's 6-way GDP projection (`~90 MiB`) into 6 sequential parallel dispatches during `M = 2..8` verify even though `M <= 8` fits in a single microkernel strip and never re-streams weights across M-blocks.
- **Changes** (`internal/gobackend/fusedops/dense/multidense.go`):
  - Raised the bypass threshold in `shouldExecuteMultiRHSTogether` from `lhsCrossSize <= 1` to `lhsCrossSize <= 8`, routing all 6 GDP siblings into one `avx512LargeMultiBFloat16Direct` wave per layer.
- **Results** (`dolly`, `-n 2 -warmup 1 -gen_tokens 32`, Ryzen 9 9950X3D):
  - `BF16 loop_draft block=4`: Decode **`4.33 → 4.40 tok/s` (`+1.6%`, `94.2%` of `4.67 tok/s` DDR5 roofline)** (Ex#1 `5.01 → 5.05 tok/s`).
  - `BF16 loop_draft conf=0.50 max=8`: Decode **`4.88 → 4.92 tok/s` (`+0.8%`, `+41.0%` over `draft=none`)** (Ex#1 `5.30 → 5.32 tok/s`).

### Step 3: SIMD `QuantFP4` / `QuantNF4` Kernels (AVX-512, AVX2, ARM64 NEON) + L1d-Streaming `AVX512_BF16` Prefill

- **Bottleneck**: Packed 4-bit LUT weights (`QuantFP4` / `QuantNF4`) had no SIMD kernels on CPU:
  - `M == 1` (`execQuantizedDenseLUT4BitM1`) ran a scalar Go nibble loop across all 16 cores (15.85% CPU, `12.8%` `CPUPause` spin-wait).
  - `M >= 2` (both `M = 2..8` verify and `M > 8` prefill) ran scalar Go `dequantLinearOrNF4RowsChunk` (28.8% CPU) into 4 MiB FP32 scratch chunks, repacked FP32 weights via `avx512PackLHSStrided8x16Uint32` (23.3% CPU), and ran FP32 GEMM across 38 chunks/layer — making NVFP4 `loop_draft block=4` regress `-32.1%` (`3.65 → 2.48 tok/s`) and prefill `10.48 tok/s` (`2.0 s` for 21 tokens).
- **Changes** (`internal/gobackend/quantizeddense_arch.go`, `internal/gobackend/fusedops/{quantizeddense.go,quantizeddense_linear.go,quantizeddense_float_matmul.go,quantizeddense_lut4_test.go}`, `internal/gobackend/dot/matmul/avx512/large_direct_bf16.go`, `internal/gobackend/fusedops/{avx512,avx2,neon}/quantizeddense_lut4*.{go,s}`):
  - Added `QuantLUT4ArchOps` (`DequantRows`, `SmallGEMM`, `PrefillBF16GEMM`) covering `QuantFP4` & `QuantNF4`, `F32`/`BF16`/`F16` scales, and any `blkSize >= 16` multiple of `16`.
  - **AVX-512**: 5-instruction `VPERMPS` + `VPSRLVD` 16-nibble LUT unpack (`DequantRows`, 4-row `MatVec`, 2-row `SmallGEMM` for `M = 2..8` reading weights once with `DRAMWorkers` capping and inline L1-hot bias/activation/BF16 conversion) + **L1d-streaming `PrefillBF16GEMM`** (`M > 8`, `QuantFP4`, `BFloat16` activations): streams 32-row × `kTile <= 256` NVFP4 tiles directly into a 48 KiB L1d-resident K2-packed BF16 buffer (`quantLUT4DequantStridedToBF16AVX512Asm` + `PackRHSStripBFloat16K2`) and runs `DirectLHS6x64[ToBF16]` (`VDPBF16PS` + fused `Relu`/`Relu2` + `VCVTNE2PS2BF16`) with zero global dequant buffer and zero FP32 repacking.
  - **AVX2**: 256-bit `VPERMPS` (low/high LUT halves) + `VPSLLD $28` + `VBLENDVPS` (`DequantRows`, 2-row `MatVec`, 1-row × `M <= 8` `SmallGEMM`).
  - **ARM64 NEON**: 4-register 64-byte `TBL` LUT lookup (`DequantRows`, 4-row `MatVec`, 1-row × `M <= 8` `SmallGEMM`).
- **Results** (`Dory2.0-4B-NVFP4`, `dolly`, `-n 2 -warmup 1 -gen_tokens 32`, Ryzen 9 9950X3D):
  - `NVFP4 -draft=none`:
    - Prefill: Ex#2 (21 tok) **`2,000 ms (10.48 tok/s) → 242.4 ms (86.63 tok/s)` (`8.25×` faster; `1.37×` faster than BF16)**; Ex#1 (130 tok) `2.9 s → 783 ms (166.04 tok/s)` (`3.7×` faster; `1.9×` faster than BF16).
    - Decode: **`3.65 → 5.89 tok/s` (`+61.4%`)**, `CPUTime/tok` **`3.2 s → 927 ms` (`3.5×` less CPU)**.
  - `NVFP4 loop_draft block=4`:
    - Prefill: Ex#2 **`2,600 ms (8.02 tok/s) → 348.3 ms (60.29 tok/s)` (`7.5×` faster)**; Ex#1 `3.8 s → 1.0 s (124.15 tok/s)`.
    - Decode: **`2.48 → 6.10–6.22 tok/s` (`2.5×` faster; Ex#1 `7.67–7.84 tok/s`)**, `CPUTime/tok` **`4.9 s → 957 ms` (`5.1×` less CPU)**.
  - `NVFP4 loop_draft conf=0.50 max=8`:
    - Prefill: Ex#2 **`397.1 ms (52.89 tok/s)`**; Ex#1 `1.1 s (122.16 tok/s)`.
    - Decode: **`7.03 tok/s`** (`+19.4%` over NVFP4 `draft=none`, **`2.0×` faster than BF16 `draft=none`**; Ex#1 **`8.31 tok/s`**), `CPUTime/tok` **`817.6 ms`**.

### Step 4: Zero-Copy High-Rank Contiguous `Gather` Sub-Views & `DRAMWorkers` Capping for Large Copies

- **Bottleneck**: During speculative verify, selecting the accepted recurrent state from `[H, 1, 96, 64, 32]` (`Rank 5`, `768 KiB` per layer × 22 GDP layers = `16.9 MiB/step`) missed `gatherContiguousRowOffset` (which only matched `Rank == 2`) and also missed `tryExecGatherSingleAxis` parallelization (`numIndices == 1`), running 22 single-threaded `768 KiB` `runtime.memmove` copies (`~4.5 ms/step`). Meanwhile, outer-axis `Concatenate` (`[1,1,96,64,32] × 4 → 3 MiB`) spawned all 16 cores instead of capping to `DRAMWorkers`.
- **Changes** (`internal/gobackend/ops/{gather.go,gather_axis.go,concatenate.go,gather_test.go}`):
  - Generalized `gatherContiguousRowOffset` to any `Rank >= 2` axis-0 full-slice gather with contiguous in-bounds ascending indices, returning a reference-counted zero-copy `operand.NewSubView(...)` (eliminating all 22 `768 KiB` history-state copies per verify step).
  - Parallelized single-index large `Gather` copies (`outer == 1 && numIndices == 1 && innerBytes >= 256 KiB`) and capped outer-axis `Concatenate` / `Gather` copy workers with `backend.DRAMWorkers(...)`.
- **Results** (`dolly`, `-n 2 -warmup 1 -gen_tokens 32`, Ryzen 9 9950X3D):
  - `BF16 loop_draft block=4`: Decode **`4.40 → 4.50 tok/s` (`+2.3%`, `96.4%` of `4.67 tok/s` DDR5 roofline)**, `CPUTime/tok` `999.3 → 923.5 ms` (`-7.6%`).
  - `BF16 loop_draft conf=0.50 max=8`: Decode **`4.92 → 4.99 tok/s` (`+1.4%`, `+43.0%` over `draft=none`)**, `CPUTime/tok` `894.6 → 857.6 ms` (Ex#1 `5.32 → 5.41 tok/s`).
  - `NVFP4 loop_draft block=4`: Decode **`6.10 → 6.27 tok/s` (`+2.8%`)**, `CPUTime/tok` `957.3 → 883.0 ms` (`-7.8%`), Ex#1 `7.67 → 7.86 tok/s`.
  - `NVFP4 loop_draft conf=0.50 max=8`: Decode **`7.03 → 7.13 tok/s` (`+1.4%`, `2.04×` faster than BF16 `draft=none`)**, `CPUTime/tok` `817.6 → 779.6 ms`, Ex#1 **`8.45 tok/s`**.

### Cumulative Results Summary (Dory2.0 4B, `dolly`, `-n 2 -warmup 1 -gen_tokens 32`, Ryzen 9 9950X3D, AVX-512 BF16, Go `1.27.4`, `GOEXPERIMENT=simd`)

| Model & Mode | Metric | Baseline | **Optimized (Steps 1–4)** | Speedup / Delta |
| :--- | :--- | ---: | ---: | ---: |
| **BF16 `draft=none`** | Prefill (Ex#2, 21 tok) / Decode | `330.7 ms` / `3.54 tok/s` | `332.4 ms` / `3.49 tok/s` | baseline |
| **BF16 `loop_draft block=4`** | Decode / `CPUTime/tok` | `4.13 tok/s` / `2.2 s` (`9.27` cores) | **`4.50 tok/s` / `923.5 ms` (`4.15` cores)** | **`+9.0%` (`96.4%` DDR5) / `-58%` CPU** |
| **BF16 `loop_draft conf=0.50`** | Decode / `CPUTime/tok` | `4.71 tok/s` / `2.0 s` (`9.41` cores) | **`4.99 tok/s` / `857.6 ms` (`4.28` cores)** | **`+5.9%` (`+43%` vs none) / `-57%` CPU** |
| **NVFP4 `draft=none`** | Prefill (Ex#2, 21 tok / Ex#1, 130 tok) | `2,000 ms` (`10.5 tok/s`) / `2.9 s` | **`242.4 ms` (`86.6 tok/s`) / `783 ms` (`166.0 tok/s`)** | **`8.25×` / `3.7×` faster (`1.4–1.9×` > BF16)** |
| **NVFP4 `draft=none`** | Decode / `CPUTime/tok` | `3.65 tok/s` / `3.2 s` | **`5.89 tok/s` / `927.1 ms`** | **`+61.4%` / `-71%` CPU** |
| **NVFP4 `loop_draft block=4`** | Prefill (Ex#2) / Decode | `2,600 ms` / `2.48 tok/s` (`4.9 s` CPU) | **`354.3 ms` / `6.27 tok/s` (`883 ms` CPU; Ex#1 `7.86 tok/s`)** | **`7.3×` prefill / `2.53×` decode / `-82%` CPU** |
| **NVFP4 `loop_draft conf=0.50`** | Prefill (Ex#2) / Decode | — | **`405.2 ms` / `7.13 tok/s` (`779.6 ms` CPU; Ex#1 `8.45 tok/s`)** | **`+21.1%` vs NVFP4 none (`2.04×` > BF16 none)** |

---

## 2026-12-31: Fix `Backend.Finalize()` resource leaks (arena mmap chunks + inter-op workers)

Found while creating and finalizing an OCR inference engine repeatedly on Linux (Xeon Silver 4110, 8C/16T, Go 1.27.5, `GOEXPERIMENT=simd`, compute v0.1.48).

### Symptom

10 rounds of `new backend → one full-resolution page forward pass → Backend.Finalize()` in one process:

| round | goroutines | RssAnon |
| ---: | ---: | ---: |
| 1 | 23 | 0.63 GB |
| 2 | 45 | 1.02 GB |
| 5 | 111 | 2.18 GB |
| 10 | 221 | 4.12 GB |

### Root causes and fixes

1. **Arena/DRAM-probe mmaps were never unmapped** (`internal/gobackend/arena_mmap_unix.go`): `mmapConstantArenaChunk` trimmed the over-allocated `syscall.Mmap` slice and `munmapConstantArenaChunk` passed that trimmed slice to `syscall.Munmap`. Go's syscall mmapper only accepts the exact original `Mmap` slice (`len == cap` and matching registered end address), so every unmap returned `EINVAL` and was ignored. This leaked every activation-arena and constant-arena chunk, the `onExecutionFinished` pruning path, and the DRAM probe buffer in `hw_probe.go`. Fix: return `arenaMmapChunk{data, base}` and unmap `base`; keep the unaligned guard pages mapped (virtual addresses only, released with `base`).
2. **Inter-op workers never exited** (`internal/gobackend/scheduler/scheduler.go`): `Scheduler.Close` closed `intraOpQueue` only, while `interOpWorkerLoop` goroutines ranged forever on `interOpQueue`. Fix: close both queues idempotently via `sync.Once`.

### Result (same probe, patched)

3 rounds: goroutines return to 1 after each `Finalize()`; RssAnon steady at ~0.38 GB; `VmHWM` constant 0.68 GB (no per-round growth). New regression tests: `TestMmapConstantArenaChunkUnmaps`, `TestScheduler_CloseStopsInterOpWorkers`.




