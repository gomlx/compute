# Parallelism & Scheduler in the Go Backend (`scheduler.Scheduler`)

This document describes the architecture and design plan for parallelism in the Go backend (`internal/gobackend`) and its runtime execution scheduler (`internal/gobackend/scheduler`).

---

## 1. Concepts & Terminology

Parallelism in the Go compute backend is organized around two work units (**Chunks** and **Tasks**) and three hierarchical levels of execution (**Inter-Call**, **Inter-Op**, and **Intra-Op**).

### Work Units: Chunks and Tasks

- **Chunk**: A contiguous piece of computation and memory within an operation (for example, a range of batch items, outer rows in `Softmax` or `LayerNorm`, or a matrix panel/tile in `MatMul`).
  - Chunks are sized and partitioned so that different workers operate on **well-separated memory regions**, preventing false sharing (cache-line bouncing) and maximizing CPU cache locality.
- **Task** (`func()`): A unit of execution submitted to `scheduler.Scheduler` to be run by a worker goroutine.
  - Depending on the operation and available parallelism, an op implementation may map one chunk per task, multiple chunks per task, or execute all chunks inline without creating tasks at all.

### The Three Levels of Parallelism

1. **Inter-Call Parallelism** ( across concurrent `Executable.Execute()` calls ):
   - Occurs when the user's application invokes `Executable.Execute()` concurrently from multiple goroutines (e.g., serving multiple inference requests in parallel or running multi-stream throughput benchmarks).
   - This is the **coarsest and most efficient** level of parallelism: each call operates on completely independent buffers with zero synchronization barriers between calls.
2. **Inter-Op Parallelism** ( across independent graph nodes within a single `Execute()` call ):
   - Occurs when a computation graph branches into multiple independent operations whose inputs are simultaneously ready.
   - Controlled by the backend's execution mode (`ops_sequential` vs. `ops_parallel`).
   - While inter-op parallelism can exploit wide, branching graphs, in most modern ML architectures (such as Transformers / BERT / LLMs) graphs are predominantly sequential chains. Furthermore, running multiple large ops concurrently can increase peak memory usage and cause L2/L3 cache thrashing (which is why runtimes like ONNX Runtime default to `ExecutionModeSequential`).
3. **Intra-Op Parallelism** ( across chunks within a single operation ):
   - Occurs when a single heavy operation (`MatMul`, `Softmax`, `LayerNorm`, `SDPA`, `ConvGeneral`, element-wise ops on large tensors) splits its work into chunks and fans them out across available workers in `scheduler.Scheduler`.
   - This is the primary driver of multi-core speedup for single-stream inference and sequential graphs.

---

## 2. Background & Motivation for Redesign

Historically, `scheduler.Scheduler` (formerly `workerspool.Pool`) and `FunctionExecutable` suffered from four main limitations:

1. **Goroutine Spawn Overhead**:
   - `Scheduler.lockedRunTaskInGoroutine()` spawned a new `go func()` for every task. For fine-grained intra-op chunks executed hundreds of times per forward pass, goroutine creation and scheduling overhead accumulated.
2. **Parked Executor Starvation (Issue / PR #44)**:
   - To avoid spawning goroutines per node in `executeParallel`, `FunctionExecutable` pre-started up to `DefaultNumExecutors - 1` (7) persistent executors from the shared `backend.Scheduler`.
   - On sequential graphs (such as Transformer layers), 6 of those 7 executors sat blocked on `<-readyQueue` while still counting toward `numRunning` in the scheduler. When a large `MatMul` or `Softmax` tried to fan out intra-op tasks via `Saturate` or `WaitToStart`, the scheduler appeared full, starving execution down to a single core.
3. **Manual Tuning Required for Multi-Call Benchmarks**:
   - Previously, running concurrent `Execute()` calls required manually disabling intra-op and inter-op parallelism to avoid over-subscribing CPU cores and paying unnecessary intra-op synchronization costs.
4. **Oversubscribed Default `maxParallelism` (`2 * GOMAXPROCS`)**:
   - Previously, `scheduler.New()` defaulted `maxParallelism` to `2 * runtime.GOMAXPROCS(0)` to compensate for goroutines that blocked waiting on channels or barriers while holding a slot.
   - For pure CPU/SIMD compute workers that do not block, running $2 \times \text{GOMAXPROCS}$ active goroutines oversubscribes the CPU cores, causing Go scheduler preemptions mid-computation, L1/L2 cache eviction, and straggler delays at `WaitGroup` barriers.

---

## 3. Core Design & Invariants

### Default Parallelism (AVX-512 Physical Cores vs. `GOMAXPROCS`)

- When **AVX-512** (`simdarch.IsAVX512Allowed`) is enabled, `gobackend` defaults `maxParallelism` to **`scheduler.DefaultPhysicalParallelism()` = `min(PhysicalCores(), runtime.GOMAXPROCS(0))`** (detected via Linux `/sys/devices/system/cpu/cpu*/topology/` or macOS `sysctl hw.physicalcpu`). 32-ZMM 512-bit AVX-512 microkernels already saturate each physical core's FMA/VNNI/BF16 pipelines and private L1d/L2 caches with a single thread, so matching physical cores avoids SMT thrashing, cuts CPU usage by ~30–50%, and lowers barrier latency.
- On **AVX2** (256-bit, 16 YMM registers — including Intel hybrid P+E CPUs such as i9-12900K where limiting to physical cores leaves E-cores idle while filling P-core HT threads), **ARM64**, and **scalar (`GOEXPERIMENT=nosimd`)** builds, `gobackend` defaults `maxParallelism` to **`runtime.GOMAXPROCS(0)`** (all logical CPUs), where SMT and/or E-cores yield measurable throughput gains.
- **Note on heterogeneous and high-core-count CPUs (AMD EPYC / Intel Xeon)**: Today's CPUs vary widely in topology and execution behavior (asymmetric Performance/Efficiency/Super core clusters, SMT/Hyper-Threading, multi-CCD/V-Cache L3 hierarchies, NUMA nodes, and different SIMD widths), so the automatic default will not always be optimal for every CPU and workload. In particular, on very large server processors (e.g., 64–192+ core AMD EPYC or Intel Xeon, or multi-socket NUMA systems), while all cores can be used effectively for **inter-call** concurrency, single-stream **intra-op / inter-op** fan-out across 100+ cores can lose performance to cross-CCD/cross-socket barrier latency and memory-bandwidth saturation; lowering `parallelism=<N>` (e.g., `32`–`64` for single-stream workloads) or running one process per NUMA node is often faster. Explicit `GOMLX_BACKEND="go:parallelism=<N>"` always overrides the default and is worth benchmarking for performance-critical deployments.
- Additionally, when `maxParallelism > 0`, `Scheduler.EnterExecution()` throttles concurrent top-level `Executable.Execute()` calls to `maxInterCallParallelism()` (same as `parallelism`), so applications spawning more concurrent requests than available cores do not oversubscribe the CPU.
- **Separate Intra-Call Cap (`intra_call_parallelism=<N>`)**: Optionally caps the maximum workers used inside any *single* `Execute()` call (intra-op + inter-op: `EffectiveParallelism() = min(intraCap, max(1, total / activeCalls))`) without reducing the inter-call concurrency limit in `EnterExecution()`. Currently defaults to `0` (same as `parallelism`), and is expected to be particularly useful on 64–192+ core AMD EPYC and Intel Xeon servers (e.g., `GOMLX_BACKEND="go:parallelism=192,intra_call_parallelism=32"`) so up to 192 concurrent requests saturate the entire machine while any single request avoids 192-core cross-CCD/NUMA synchronization barriers.

### Invariant 1: Priority Hierarchy (`Inter-Call` > `Intra-Op` > `Inter-Op`)

When allocating CPU workers (`maxParallelism`, typically `GOMAXPROCS`), `backend.Scheduler` prioritizes work in the following order:

1. **Priority 1 — Inter-Call**: Concurrent calls to `Executable.Execute()` get first claim on parallelism.
   - If $C$ calls are executing concurrently on a scheduler of size $P$, available parallelism is divided among the active calls:
$$
\text{effectiveParallelismPerCall} = \max\left(1, \left\lfloor \frac{P}{C} \right\rfloor\right)
$$
   - When $C \ge P$ (e.g., 8 concurrent calls on an 8-core CPU), $\text{effectiveParallelismPerCall} = 1$. Every call automatically executes its graph and ops sequentially on its own goroutine with **zero intra-op or inter-op task creation or synchronization overhead**—no manual configuration required.
   - When $1 < C < P$ (e.g., 2 concurrent calls on 8 cores), each call runs concurrently and shares the remaining cores ($\approx 4$ workers per call) for intra-op parallelism.
   - When $C = 1$ (single-stream inference), all $P$ workers are available for intra-op parallelism.
2. **Priority 2 — Intra-Op**: Within a call, finishing the currently executing operation as quickly as possible takes priority over starting other independent graph nodes.
   - Cooperating on a single op keeps its weights and tiles hot in shared L2/L3 caches and allows input buffers to be freed earlier.
3. **Priority 3 — Inter-Op**: When `ops_parallel` or `ops_dynamic` (the default when `NumLiveExecutions <= 1`) is active, ready graph branches are submitted to `interOpQueue` only when idle workers remain and no intra-op tasks are waiting (`len(s.intraOpQueue) == 0`).
   - By default, the Go backend uses **`OpsExecutionDynamic`**:
     - When a single execution is running (`NumLiveExecutions <= 1`), it uses `executeParallel` so independent graph branches (e.g., multi-scale attention branches, Q/K/V projections, RoPE sin/cos branches, gated MLP branches) can overlap single-threaded or partially-parallel ops across idle cores.
     - When multiple `Execute()` calls run concurrently (`NumLiveExecutions > 1`), it automatically switches to `executeSequential`, avoiding inter-op task creation and cross-call contention.
   - Crucially, `SubmitInterOp` refuses to launch a new inter-op branch worker while `len(s.intraOpQueue) > 0`. Allowing inter-op branches to launch while an intra-op fan-out is in progress causes multiple heavy ops (such as `MatMul`) to run simultaneously and contend on shared L2/L3 caches, increasing total CPU time.

### Invariant 2: Persistent Worker Pool with Priority Queues

- `scheduler.Scheduler` maintains a fixed pool of persistent worker goroutines created once and kept alive, eliminating per-task `go func()` creation overhead and removing the need for `WorkerIsAsleep` / `WorkerRestarted`.
- Persistent workers pull tasks from prioritized queues:
  - **Intra-Op Queue (`intraOpQueue`)**: Checked first by idle workers (or per configured priority mode).
  - **Inter-Op Queue (`interOpQueue`)**: Checked when no higher-priority intra-op tasks are waiting.

### Invariant 3: Strict Two-Level Task Nesting

- An **Inter-Op Task** (or the main `Execute()` caller goroutine running a node) may either:
  1. Execute its chunks directly inline (when tensor size is small or $\text{effectiveParallelismPerCall} == 1$), or
  2. Spawn **Intra-Op Tasks** required for its completion and wait for them via `Scheduler.RunIntraOpTasks`, `Scheduler.ParallelizeChunks`, or `Scheduler.SaturateUpTo`.
- An **Intra-Op Task** is strictly a leaf computation: it executes its assigned chunk(s) and returns immediately. It must never spawn nested tasks or block waiting on other tasks.

### Invariant 4: Deadlock-Free Work-Helping & Scoped Helper Cancellation

- When an op spawns intra-op tasks and waits for their completion, **the calling goroutine never blocks passively while unstarted chunks of its op remain**.
- Instead, calling `RunIntraOpTasks`, `ParallelizeChunks`, or `SaturateUpTo` causes the calling goroutine to immediately pull and execute **its own op's chunks** from a shared atomic index (`nextIdx.Add(1)`) until no unstarted chunks for that op remain.
- **Scoped Atomic Cancellation (No Cross-Op Queue Draining)**:
  - Once an op's work is exhausted, any helper closures that were enqueued in `s.intraOpQueue` for this op but have not yet been popped by a persistent worker are cancelled in-place via an op-local atomic counter (`unstarted.Swap(0)`). When a persistent worker later dequeues a cancelled helper, it immediately decrements the op's `WaitGroup` and returns without executing `workerFn`.
  - **Why not drain `s.intraOpQueue` in the caller?** When `OpsExecutionDynamic` / `OpsExecutionParallel` is active, two independent graph branches (Branch A and Branch B) may execute parallel ops concurrently. If Branch A's caller drained the shared `s.intraOpQueue` while waiting for its own last helper to finish, it could pop a helper belonging to Branch B—dragging Branch A's thread into Branch B's computation and delaying Branch A's downstream `localContinuation`. Using op-scoped atomic `unstarted` cancellation avoids touching other ops' tasks while still freeing the caller as soon as its own op completes.
- **Guaranteed Forward Progress (Zero Deadlock)**:
  - Once an op starts executing, it always has at least one worker (the caller itself) actively draining its chunks, even if all persistent workers in `Scheduler` are busy with other calls or ops.
  - Only after all of the op's chunks have been started (and any unstarted helpers atomically cancelled) does the caller wait on the op's `sync.WaitGroup` for in-flight helpers to finish their current leaf chunk.

---

## 4. Memory Locality, Chunk Partitioning & Wave Quantization

To maximize memory bandwidth, cache efficiency, and multi-core utilization when splitting an operation into chunks:

1. **Disjoint Contiguous Memory Regions**:
   - Different workers must write to well-separated, contiguous slices of the output tensor (e.g., partitioning the outer/batch dimension `[0, outerSize)` into contiguous ranges `[start, end)` per worker, or iterating output tiles in contiguous output order) rather than interleaved indices.
   - This prevents false sharing (multiple cores writing to the same 64-byte cache line) and allows each core's hardware prefetcher to stream linearly.
2. **Over-Partitioning by $2 \times W$ to Prevent Wave Quantization**:
   - Splitting work into only $1 \times W$ chunks (where $W = \text{EffectiveParallelism()}$) causes severe **wave quantization** and **core starvation**:
     - *Ceiling-Division Starvation*: If `totalItems = 40` on a 32-core CPU and uniform chunk size `ceil(40 / 32) = 2` is used, only `40 / 2 = 20` chunks are created—leaving **12 of 32 cores completely idle**!
     - *Batched Tail-Wave Stalls*: In batched `MatMul` with `batchSize = 20` on 32 cores, targeting $1 \times W$ (`ceil(32 / 20) = 2` splits per batch) creates `40` work items: Wave 1 runs 32 items on 32 cores, and Wave 2 runs the remaining **8 items on 8 cores while 24 cores sit idle**.
     - *Inter-Op Interference*: When `OpsExecutionDynamic` runs a lightweight branch on 1–2 cores concurrently with a parallel op, having only $W$ uniform chunks forces the remaining chunks into a second full-latency wave.
   - Therefore, both `ParallelizeChunks` and `MatMul.AppendWorkItems` target **$2 \times W$ chunks** (`targetChunks := min(2*numWorkers, totalItems / minChunkSize)`), while recruiting at most $W - 1$ helper workers from the pool:
     - Workers dynamically pull from the $2W$ chunks via an atomic index (`nextChunk.Add(1)`), smoothing out uneven chunk execution times and tail waves with zero extra goroutines or scratch buffer allocations.
3. **Proportional Ceiling-First Boundaries (No Round-Up Starvation)**:
   - Instead of computing a single rounded-up `chunkSize` and stepping by `chunkSize`, chunk boundaries for chunk $c \in [0, K)$ are computed proportionally:
$$
\text{start}(c) = \left\lfloor \frac{c \cdot N + K - 1}{K} \right\rfloor, \quad \text{end}(c) = \left\lfloor \frac{(c + 1) \cdot N + K - 1}{K} \right\rfloor
$$
   - Every chunk differs in size by at most 1 item (or 1 register block `mr`/`nr` in `MatMul`), and the exact target number of chunks $K$ is always produced.
4. **MatMul 1D vs. 2D Split Selection (`Choose2DSplit`)**:
   - In `MatMul`, workers allocate per-worker LHS panel caches (`lhsAllocPanels = 64` panels, holding up to 128 rows in L2 cache).
   - `Choose2DSplit` accounts for this per-worker LHS cache capacity (`maxCachedLHSRows`) and prefers 1D row splits (`candN == 1`) whenever `rowChunk >= LHSPanelCrossSize`. Splitting only along $M$ (`candN == 1`) ensures each worker packs its assigned LHS rows once and writes to completely disjoint output rows, avoiding redundant LHS re-packing across column workers.

---

## 5. On-Demand Inter-Op Execution (`executeParallel`)

When `ops_parallel` is enabled (`FunctionExecutable.executeParallel`):

1. **No Parked Executors**:
   - `executeParallel` does **not** pre-spawn background executors that block on an empty `readyQueue`.
2. **Local Continuation on Linear Chains**:
   - When a node finishes and decrements `remainingDeps` of its consumers, if **one** consumer becomes ready (`remainingDeps == 0`), the current goroutine executes it immediately in its loop (`localContinuation`), avoiding any queue round-trip and preserving L1/L2 cache locality.
3. **On-Demand Branch Tasks**:
   - Only when a node unlocks **more than one** ready consumer simultaneously (a true graph branch) are the extra ready nodes submitted as **inter-op tasks** to `backend.Scheduler`.
   - When an inter-op task finishes a node and unlocks **zero** ready consumers (its branch is waiting for another branch to finish), the task simply **returns**, freeing the worker immediately.

---

## 6. Proposed `scheduler.Scheduler` API

```go
// EnterExecution registers the start of a top-level Executable.Execute() call (inter-call tracking).
// It increments the active call count (and optionally gates entry if limiting concurrent executions),
// returning a function to be deferred when Execute() finishes.
func (s *Scheduler) EnterExecution() (exitExecution func())

// EffectiveParallelism returns the target number of workers an op within the current Execute() call
// should use, dynamically scaled by the number of concurrent active executions:
//   max(1, UnscaledParallelism() / numActiveCalls)
func (s *Scheduler) EffectiveParallelism() int

// UnscaledParallelism returns the full target number of workers for the scheduler without
// dividing by numActiveCalls. Used by large operations that acquire the fair FIFO whole-chip gate.
func (s *Scheduler) UnscaledParallelism() int

// AcquireWholeChip acquires the fair FIFO whole-chip gate for a large operation so that
// concurrent large ops (across inter-op branches or concurrent Execute() calls) queue in
// strict FIFO order without starving or thrashing shared L2/L3 caches and SME units.
func (s *Scheduler) AcquireWholeChip() bool

// ReleaseWholeChip releases the whole-chip gate previously acquired via AcquireWholeChip.
func (s *Scheduler) ReleaseWholeChip(acquired bool)

// IsWholeChipHeld reports whether a large operation currently holds the whole-chip gate.
func (s *Scheduler) IsWholeChipHeld() bool

// RunIntraOpTasks executes the given intra-op tasks for the current operation and waits for all
// of them to finish.
//
// Invariant: The calling goroutine immediately participates in executing these tasks itself,
// while available persistent workers in the scheduler assist concurrently.
func (s *Scheduler) RunIntraOpTasks(tasks []func())

// ParallelizeChunks partitions [0, totalItems) into contiguous, cache-friendly ranges based on
// EffectiveParallelism() and minChunkSize, and executes fn(start, end) across the calling goroutine
// and available intra-op workers. If EffectiveParallelism() == 1 or totalItems < minChunkSize,
// it calls fn(0, totalItems) directly inline with zero allocation.
func (s *Scheduler) ParallelizeChunks(totalItems, minChunkSize int, fn func(start, end int))

// Saturate fans out workerFn across the calling goroutine and up to EffectiveParallelism()-1
// available scheduler workers (used by work-pulling ops like MatMul).
//
// Each workerFn pulls work from a shared queue until no work remains and then returns.
// Once any workerFn returns (indicating the work queue is exhausted), Saturate stops
// spawning/recruiting additional workers and waits for all already-running workerFn
// instances to finish before returning.
func (s *Scheduler) Saturate(workerFn func())

// SaturateUpTo is like Saturate, but caps the total number of participating workers
// (including the calling goroutine) to maxWorkers when maxWorkers > 0.
func (s *Scheduler) SaturateUpTo(maxWorkers int, workerFn func())

// SubmitInterOp enqueues an inter-op task (a ready graph branch when ops_parallel/ops_dynamic is enabled)
// if an idle worker is available and no intra-op tasks are waiting. Returns false if the caller
// should execute the task later via its local ready queue.
func (s *Scheduler) SubmitInterOp(task func()) bool

// IsSpinPoolEnabled / WithSpinPool control whether adaptive spin-waiting is enabled
// on intraOpQueue (xsync.SpinChan) for single-stream intra-op fan-out (GOMLX_GO_SPIN_POOL).
func (s *Scheduler) IsSpinPoolEnabled() bool
func (s *Scheduler) WithSpinPool(enabled bool) *Scheduler

// Close shuts down the persistent intra-op worker goroutines (called by Backend.Finalize).
func (s *Scheduler) Close()
```

---

## 7. Adaptive Spin-Wait Queue (`xsync.SpinChan`)

### Motivation

During autoregressive LLM decode on multi-core CPUs, a single generated token executes 200+ parallel waves (`FusedDense`, `FusedLayerNorm`, `FusedScaledDotProductAttention`, etc.) separated by short 10–40 µs single-threaded or narrow ops (RoPE, LayerNorm, residual adds). With a standard Go `chan func()` + `sync.WaitGroup` worker pool, workers park on OS futexes between waves (~15–25 µs wakeup/dispatch overhead per wave) and Go's FIFO channel wakeup cycles through cold cores on partial-width waves.

### Design (`support/xsync/spinchan.go` & `internal/gobackend/scheduler/scheduler.go`)

`scheduler.Scheduler` uses a single unified `intraOpQueue *xsync.SpinChan[func() bool]` (replacing both the previous `chan func()` and an initial separate `spinPool` prototype). `xsync.SpinChan[T]` is a general-purpose, bounded, lock-free Vyukov MPMC ring buffer with Builder-pattern configuration:

```go
q := xsync.NewSpinChan[func() bool](capacity).
    WithPauseIters(iters).   // defaults to xsync.DefaultSpinPauseIters
    WithYieldIters(iters).   // defaults to xsync.DefaultSpinYieldIters
    WithShouldSpin(pred).    // optional predicate (skip spin when false)
    WithCancel(cancelCh)     // optional external cancellation channel
```

Key design mechanisms:

1. **Lock-Free Vyukov Ring Buffer with `TrySendMany` & Linearizable `Close()`**:
   - Cache-line-isolated `tail`, `head`, and per-slot sequence counters (`paddedAtomicUint64`) eliminate false sharing across concurrently popping workers.
   - `TrySendMany(value, count)` reserves up to `count` contiguous slots in **one** `tail` CAS and performs **one** receiver wake check.
   - `Close()` sets `closedBit` (bit 63 of `tail`) via `tail.Or(closedBit)` — zero extra atomics on `Send`, completely safe against concurrent `Send`/`Close`, and lets receivers drain the exact final tail position before observing EOF.
2. **Three-Phase Adaptive Wait** (per receiver):
   - **Phase 1 — Tight Hardware-Hinted Spin** (`pauseIters` iterations of `xsync.CPUPause()`):
     - Polls only `tail` (a single shared read-only cache line while empty) so hot workers observe new waves in ~100–300 ns with zero mutexes and zero syscalls.
     - `amd64` ([`pause_amd64.s`](../support/xsync/pause_amd64.s)): `PAUSE`, `DefaultSpinPauseIters = 8000` (~40–60 µs on Zen 5).
     - `arm64` ([`pause_arm64.s`](../support/xsync/pause_arm64.s)): `ISB $15` (~15–18 ns on Apple Silicon, matching Go's `runtime.procyieldAsm`, because `YIELD` is a 1-cycle NOP on Apple Silicon), `DefaultSpinPauseIters = 2500` (~40–45 µs).
     - Other architectures ([`pause_other.go`](../support/xsync/pause_other.go)): `DefaultSpinPauseIters = 0` (skips tight spinning, falls through to `runtime.Gosched()`).
     - If a partial wave arrives and is already claimed by other workers (`curTail != initTail && head >= curTail`), spinning workers exit Phase 1 immediately and park so unneeded workers do not burn power/SMT headroom.
   - **Phase 2 — Cooperative Yield** (`yieldIters` iterations of `runtime.Gosched()`): lets Go GC or inter-op branches make progress before parking.
   - **Phase 3 — LIFO Channel-Based Park** (0% CPU):
     - Parks on a pooled 1-buffered channel (`waitChPool`, zero heap allocations) registered in `recvWaiters` with Dekker ordering against `wakeReceivers` (zero missed wakeups; mutex completely skipped when `parkedRecv == 0`).
     - **LIFO wakeup order**: `wakeReceivers(n)` wakes the most-recently-active workers first, keeping the warmest P-cores/L2 caches busy on partial-width waves instead of FIFO-cycling across cold/efficiency cores.
     - Supports both channel-wide (`WithCancel`) and per-call (`ReceiveWithCancel` / `SendWithCancel`) external cancellation channels without spawning helper goroutines, forwarding any racing wakeup to another parked waiter so items are never stranded.
3. **Participation Gating & Dekker Join Barrier (`Scheduler.fanOut`)**:
   - The intra-op pool is sized strictly to `max(maxInterCallParallelism()-1, 1)` helpers (growing dynamically if `SetMaxParallelism` increases the limit), avoiding excess parked SMT goroutines.
   - `workerLoop` tracks `participated := task()`: only workers that actually ran work spin (`Receive()`); workers that received a cancelled helper park immediately (`ReceiveWithSpin(0, 0, nil)`).
   - When spinning is enabled and a single `Execute()` call is active, `fanOut` uses a lock-free Dekker `active`/`cancelled` barrier (`active.Add(1) -> cancelled.Load()` paired with `cancelled.Store(true) -> active.Load()`), avoiding CAS retry loops and coordinator futex sleeps.

### Empirical Findings & Per-Architecture Defaults

#### 1. AMD Ryzen 9 9950X3D (`linux/amd64`, AVX-512, homogeneous 16 physical cores, `par=16`, `PAUSE × 8000`)

**Microbenchmark (`BenchmarkSiblingFusedMultiDense`, `BFloat16`, cached weights)**:

| Workload | Previous `chan func()` (Step 5) | `SpinChan` (`SPIN_POOL=0`) | **`SpinChan` (`SPIN_POOL=1`)** | Speedup vs `chan func()` |
| :--- | :---: | :---: | :---: | :---: |
| `M1_GateUp_6144/Unfused_Seq` | 149.7 µs | 174.7 µs | **110.9 µs** | **1.35×** |
| `M1_GateUp_6144/Fused_Seq` | 105.8 µs | 113.3 µs | **79.4 µs** | **1.33×** |
| `M1_QKV/Unfused_Seq` | 70.5 µs | 81.2 µs | **53.4 µs** | **1.32×** |
| `M1_QKV/Fused_Seq` | 44.8 µs | 48.7 µs | **21.0 µs** | **2.13×** |

**End-to-End LLM Generation (`dolly/benchmark_generate`)**:
- Initial `spinPool` prototype A/B (`SPIN_POOL=0` vs `1`):
  - **Gemma 4 E2B** (Ex #5, 356 tok): Prefill `796.0 → 903.7 tok/s` (`+13.5%`), Decode `11.23 → 11.60 tok/s` (`+3.3%`).
  - **Gemma 4 E2B** (9 warm ex, `gen=64`): Prefill `595.5 → 606.7 tok/s` (`+1.9%`), Decode `11.40 → 11.46 tok/s`.
  - **Gemma 4 E4B** (Ex #5, 356 tok): Prefill `424.3 → 443.6 tok/s` (`+4.5%`), Decode `5.66 → 5.74 tok/s` (`+1.4%`).
  - **Qwen3.5-4B** (Ex #5, 360 tok): Decode `6.00 → 6.15 tok/s` (`+2.5%`).
- Unified **`xsync.SpinChan`** A/B (`SPIN_POOL=0` vs `1`):
  - **Gemma 4 E2B** (warm Ex #5, 356 tok): Prefill `837.9 → 898.4 tok/s` (`+7.2%`), matching the dedicated `spinPool` prototype with zero separate worker pool.
  - **Gemma 4 E2B** (9 warm ex, `gen=64`): Prefill `577.4 → 595.0 tok/s` (`+3.0%`), Decode `10.98 → 11.06 tok/s`.

*Notes on tuning on Zen 5*:
- Without participation gating, partial-width waves caused `-2.4%` to `-6.0%` prefill regressions from unneeded workers spinning.
- Sizing the pool strictly to `maxInterCallParallelism()-1` (15 helpers instead of `GOMAXPROCS=32`) and avoiding a contended `spinningRecv` counter recovered `+4.5%` prefill on `SpinChan` by keeping `parkedRecv == 0` on full-width waves and never waking idle SMT threads.
- `DefaultSpinPauseIters = 1000` (~5 µs) was too short to bridge LayerNorm/RoPE/SDPA gaps; `8000` (~45–60 µs) consistently won across all tested models.

#### 2. Apple M6 Mac Mini (`darwin/arm64`, NEON+SME, heterogeneous 12 cores, `par=12`)

| Model / Workload | Implementation & Mode | Prefill (tok/s) | Decode (tok/s) | Avg Cores | Total Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-0.6B`** (4 warm ex, `gen=64`, `-donate_store=false`) | Previous `chan func()` (`SPIN=0`) | **458.07** | 23.42 | 3.67 | 11.7s |
| | Previous `spinPool` (`YIELD × 8000`) | 429.72 (`-6.2%`) | 23.24 (`-0.8%`) | 4.14 | 11.8s |
| | Previous `spinPool` (`ISB × 2500`) | 426.65 (`-6.9%`) | 22.80 (`-2.6%`) | 4.40 | 12.1s |
| | **`xsync.SpinChan` (`SPIN=0`, M6 default)** | 437.04 | **25.17 (`+7.5%`)** | **3.63** | **11.0s** |
| | `xsync.SpinChan` (`SPIN=1`, `ISB × 2500`) | 444.79 | 24.74 (`+5.6%`) | 4.55 | 11.1s |
| **`google/gemma-2-2b-it`** (Ex #5, 359 tok, `gen=32`) | Previous `chan func()` (`SPIN=0`) | 147.34 | 10.15 | 8.57 | 5.1s |
| | Previous `spinPool` (`ISB × 2500`) | 135.74 (`-7.9%`) | 10.09 (`-0.6%`) | 9.61 | 5.3s |
| | **`xsync.SpinChan` (`SPIN=0`, M6 default)** | 100.80 *(cold)* | **10.66 (`+5.0%`)** | **7.66** | 6.1s *(cold)* |
| | `xsync.SpinChan` (`SPIN=1`, `ISB × 2500`) | 100.15 *(cold)* | 10.18 | 8.45 | 6.2s *(cold)* |

*(Even with spinning disabled (`SPIN=0`), `xsync.SpinChan` beat Go's built-in `chan func()` on Apple M6 decode by **`+5.0%` to `+7.5%`** while using **`-10.6%` fewer cores** on `gemma-2-2b-it`, because LIFO receiver waking keeps partial waves pinned to the hottest P-cores instead of FIFO-cycling through cold E-cores.)*

#### Decision: Per-Architecture Default (`xsync.DefaultSpinEnabled`)
- **Why spinning diverges by architecture**: On homogeneous `amd64` (Zen 5), `PAUSE` spinning bridges inter-op gaps without stealing headroom from active cores (`1.3×–2.1×` on M=1 `FusedDense` microbenchmarks, `+2%–13%` prefill and `+1%–3%` decode). On heterogeneous Apple Silicon (`darwin/arm64`, P-cores + E-cores + 2 shared SME clusters), spinning helpers keep E-cores awake (`avg_cores` rises by `+0.8` to `+0.9`), draw unified SoC power/thermal headroom away from P-cores/SME units, and regress decode compared to LIFO-parked `SpinChan` (`SPIN=0`).
- **Default**: `xsync.DefaultSpinEnabled` is **`true` on `amd64`** and **`false` on `arm64` and other architectures**, always overridable via `GOMLX_GO_SPIN_POOL=0/1` (`envutil.GoBackendSpinPool`) or `Scheduler.WithSpinPool(...)`.

---

## 8. Implementation Summary

### Step 1: `scheduler.Scheduler` (`internal/gobackend/scheduler`)
- Default `maxParallelism` in `scheduler.New()` is `runtime.GOMAXPROCS(0)`.
- Persistent worker goroutines pull from `intraOpQueue` and `interOpQueue` with priority selection (`Intra-Op` > `Inter-Op` by default).
- `EnterExecution()` / `EffectiveParallelism()` tracking automatically scales down intra-op fan-out when multiple `Execute()` calls run concurrently.
- `RunIntraOpTasks`, `ParallelizeChunks`, and `SaturateUpTo` use work-helping with op-scoped atomic `unstarted` helper cancellation and $2 \times W$ proportional chunking.

### Step 2: Graph Execution (`internal/gobackend/executable.go` & `gobackend.go`)
- Uses `backend.Scheduler.EnterExecution()` in `FunctionExecutable.Execute()`.
- Defaults `OpsExecutionType` to `OpsExecutionDynamic` (`ops_dynamic`): uses on-demand inter-op parallelism (`executeParallel`) when a single execution is active (`NumLiveExecutions <= 1`), and automatically switches to `executeSequential` under concurrent `Execute()` calls (`NumLiveExecutions > 1`).
- `executeParallel` uses on-demand `SubmitInterOp` tasks on graph branches (gated on `len(s.intraOpQueue) == 0`) + `localContinuation` on linear chains, with no parked background executors.

### Step 3: Migrate Op Call Sites to Cache-Friendly Chunking
- Update `WaitToStart` loops in `ops/`, `fusedops/`, and `activations/` to use `backend.Scheduler.ParallelizeChunks` (or `RunIntraOpTasks` with contiguous per-worker ranges).
- Update `dot/matmul` to size its workers via `backend.Scheduler.EffectiveParallelism()` and run via the updated `Saturate`.

### Step 4: Verify & Benchmark
- Run compliance tests (`go test ./...`) and benchmarks (`go test -bench=. ./gobackend`).
- Benchmark single-stream latency (e.g., `all-MiniLM-L6-v2` from PR #44) and multi-stream throughput (concurrent `Execute()` calls) without manual flag changes.
