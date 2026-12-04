# Go Backend Optimization Notes

This document logs optimization experiments, benchmark results, and lessons learned (including approaches that were tried and discarded).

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
