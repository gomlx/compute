# Generic Backend Profiling & Builder Annotations Design (EXPERIMENTAL)

This document captures our current best design for a generic, low-overhead profiling and graph-annotation architecture across `github.com/gomlx/compute` backends, using the pure-Go backend (`gobackend`) as the reference implementation and laying the foundation for contextual/source-code profiling in [GoMLX](https://github.com/gomlx/gomlx) and [GX](https://github.com/gx-org/gx) and their accelerator backends (`cuda`, `xla`, `onnx`, `mps`, `mlx`).

> [!IMPORTANT]
> **EXPERIMENTAL API Policy:** All new APIs introduced by this design—both the annotation methods on `compute.Builder` / `compute.Capabilities` and the entire `github.com/gomlx/compute/profile` package—must be explicitly documented as **`EXPERIMENTAL`** in their Go docstrings, as we expect to iterate on them based on real-world profiling usage.

> **Status:** Implemented (`EXPERIMENTAL`) across `compute`, `compute-cuda`, `compute-onnx`, `go-xla`, `go-darwinml`, `gomlx`, `onnx-gomlx`, and `go-huggingface`. Appendices at the end record choices not taken and the engineering rationale behind each decision.

---

## 1. Plain-English Overview: Two Profiling Types & Two Output Formats

To keep the API intuitive, the design explicitly distinguishes **the two ways execution is measured** (collection types) from **the two primary ways measurements are viewed** (output formats), and specifies **which optional interfaces an annotation implements** to unlock richer views.

### 1.1 The Two Types of Profiling (How We Measure)

#### Type 1 — Deterministic Op Instrumentation (`CollectOps` / `CollectTimeline`)
- **How it works**: The backend wraps each graph operation's execution with a fast nanosecond stopwatch (on CPU, user-space hardware clock `RDTSC` / `CNTVCT_EL0` via `time.Now()`, ~18 ns; on CUDA, GPU stream events via `cuEventRecord`).
- **What it measures**: Exact op execution counts, exact nanosecond wall & worker-CPU durations, concrete tensor shapes, and live temporary buffer byte allocations.
- **When to use it**:
  - Profiling **a single execution** (even sub-millisecond `0.2 ms` runs after warmup) or **many executions**.
  - Profiling **any backend** (works uniformly across CPU `"go"` and GPU/accelerator backends `"cuda"`, `"xla"`, `"onnx"`, `"mps"`, `"mlx"`).
- **What it cannot see**: Internal details *inside* a single op kernel (e.g., whether a `140 µs` `FusedQuantizedDense` op spent its cycles in panel packing, the AVX-512 FMA loop, or Go GC).

#### Type 2 — Go Sampling CPU Profiler with Annotation-Pointer Resolution (`CollectGoCPU`)
- **How it works**: Runs Go's built-in 100 Hz (`10 ms` OS timer interrupt) CPU profiler (`runtime/pprof`). Whenever a backend executor or persistent worker goroutine runs Node #42, it sets a lightweight pre-allocated goroutine label `"gomlx_id": "42"` (~10 ns pointer store—captured by Go's `SIGPROF` handler even inside `NOSPLIT` AVX-512 / NEON / SME assembly!). When profiling stops, `compute/profile` decodes Go's profile, resolves `"42"` back to Node #42's `any` annotation(s) in memory, and **splices the annotation frames directly above the sampled Go and assembly call stacks**.
- **When to use it**:
  - **Multi-second CPU runs** (hundreds of executions) when optimizing `gobackend` kernels, memory packing, synchronization, or host-side Go overhead and you want to see **inside** Go functions and assembly instructions while still grouping by model scope or model `.go` `file:line`.
- **What it cannot do**: Cannot measure a single fast `2 ms` run (a `10 ms` timer gets 0 samples) and cannot measure asynchronous GPU kernel durations.

---

### 1.2 The Two Primary Output Formats (How We View Results)

#### Output Format A — Aggregated Hierarchy / Flame Graph (`pprof` `profile.proto`, `.pb.gz`)
- **What it is**: A binary table of weighted call-paths (`[RootFrame -> ... -> LeafFrame] ==> [calls, nanoseconds, bytes]`), viewable interactively via `go tool pprof -http=:8080 file.pb.gz`.
- **Produced by**:
  - **Type 1 (Op Instrumentation)** via `report.OpsPProf()` (exact op wall/CPU time, call counts, and output tensor bytes).
  - **Type 2 (Go Sampling CPU)** via `report.GoCPUPProf()` (sampled CPU cycles from model scopes/lines all the way down into Go functions & assembly instructions).
- **Best for**: Answering *"Where did total time or bytes go—accumulated by model scope (`model/layer_3/attn`), by model source code (`attention.go:85`), or by op type?"* and comparing before/after runs (`pprof -base=before.pb.gz after.pb.gz`).
- **Trade-off**: Sums over time, so chronological execution order and thread timelines are not shown.

#### Output Format B — Chronological Execution Timeline (Chrome Trace / Perfetto JSON, `.json` / `.json.gz`)
- **What it is**: A chronological log of `{thread_track, op_name, start_us, duration_us, args}` boxes plus continuous counter graphs (live temporary tensor buffer RAM in bytes and active worker concurrency), viewable in `chrome://tracing` or [ui.perfetto.dev](https://ui.perfetto.dev).
- **Produced by**: **Type 1 (Op Instrumentation with `CollectTimeline`)** via `report.ChromeTrace()`.
- **Best for**: Inspecting **1 execution** (or ~5–50 consecutive steps) left-to-right across time—spotting sequential bottlenecks, parallel branch overlap, straggler worker threads, and the exact op where peak temporary memory occurs.

*(A third convenience output, `report.Summary()`, formats Type 1 aggregated op statistics as a human-readable Markdown table for quick CLI/SSH inspection.)*

---

### 1.3 Which Annotation Interfaces Unlock Which Output Features?

Annotations attached to `Builder` are typed as `any` (completely opaque to `compute`). When generating outputs at `Stop()`, `compute/profile` checks which optional interfaces each `any` annotation implements:

| If Annotation Implements... | Signature | Unlocked in Output A: `pprof` (`OpsPProf` & `GoCPUPProf`) | Unlocked in Output B: `ChromeTrace` (Perfetto) & `Summary` |
| :--- | :--- | :--- | :--- |
| *(None / unannotated `nil`)* | — | Flat breakdown by backend `OpType` (plus raw Go/assembly functions in `GoCPUPProf`). | Per-op timeline boxes named by `OpType`, tensor shapes, worker tracks, and live memory graph. |
| **`string`** or **`fmt.Stringer`** | `String() string` | Single annotation frame above the op (or `"/"`-split frames if slash-separated). | Human-readable label shown in timeline box titles, `args.annotations`, and summary rows. |
| **`profile.ScopedAnnotation`** | `Scopes() []string`<br>*(e.g. `["model", "layer_0", "attn"]`)* | **Multi-level collapsible Flame Graph** matching model hierarchy + **Longest Common Scope Prefix** grouping on fused ops. | Structured scope path in box titles/categories, `args.scopes`, and `GroupByScope` summary tables. |
| **`profile.SourceAnnotation`** | `SourceFrames() []SourceFrame`<br>*(with `{Function, File, Line}`)* | **Interactive `pprof` Source View (`list` / Web Source tab)** annotating exact lines of `.go` files with runtime cost + **`SourceOnly` / `SourceThenScopes` re-accumulation**. | Exact `file:line (function)` creation coordinates listed in `args.sources` when clicking any op box, plus `GroupBySource` summaries. |
| **`profile.LabeledAnnotation`** | `ProfileLabels() map[string]string`<br>*(e.g. `{"phase": "vjp"}`)* | **`pprof` tag filtering** (`tagfocus="phase=vjp"`, `tagignore`, Tags UI tab). | Structured key-value entries inside `args.labels` (searchable in Perfetto SQL / UI). |

An annotation type (such as GoMLX's future growing context struct) can implement **all** of these simultaneously.

---

## 2. Roles Across the Stack & Architectural Rules

### 2.1 Four Distinct Programmer Contexts (Who Sees What)

A key reason the opaque `any` stack works cleanly is that responsibilities separate across four distinct coding contexts—and **end-users never touch `any`**:

| Role / Layer | What They Interact With | Needs to Know Concrete Annotation Types? |
| :--- | :--- | :--- |
| **1. Backend Implementer**<br>*(`gobackend`, `compute-cuda`, `go-xla`, `compute-onnx`, `go-darwinml`)* | Implements `Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}` (`any`), stores `[]NodeAnnotation` across CSE/fusion, and records raw timings/IDs for `compute/profile`. | **No.** Treats annotations as opaque `any`. *(If an IR-lowering backend like `go-xla` or `compute-onnx` wants strings for StableHLO `loc(...)` or ONNX node names at compile time, it can call a 1-line `profile.Inspect(ann)` helper.)* |
| **2. `compute/profile` Package** | Defines the optional capability interfaces (`ScopedAnnotation`, `SourceAnnotation`, `LabeledAnnotation`), inspects `any` values at report time, resolves `"gomlx_id"` worker pointers, and renders `pprof` / Chrome Trace / Summary reports. | **Only via its 4 interfaces** (`fmt.Stringer` + the 3 `profile.*Annotation` interfaces). Zero knowledge of `gomlx`. |
| **3. GoMLX Framework & Importers**<br>*(`gomlx`, `onnx-gomlx`, `go-huggingface`)* | Maintains one growing context struct implementing all 4 annotation interfaces (scopes, lazy `runtime.Callers` PCs, VJP/custom labels), pushes/pops it on `compute.Builder` during graph construction, and exposes ergonomic typed scope/label APIs to users. | **Yes** (owns the concrete context struct and bridges `gomlx` $\to$ `compute.Builder`). |
| **4. End-User Application Code** | • Optionally adds domain scopes or labels via **typed GoMLX APIs** (much of it already automatic via `model.Scope`).<br>• Configures & exports profiles at runtime via **`compute/profile` fluent Builders**. | **Never sees `any` or `Builder.PushAnnotation`.** Only uses typed GoMLX and `compute/profile` APIs. |

### 2.2 Core Architectural Rules

1. **Strict Separation (`compute` vs. `compute/profile`)**:
   - **`github.com/gomlx/compute`**: Only adds the annotation stack methods on `Builder` (`PushAnnotation`, `PopAnnotation`, `CurrentAnnotation`) and a `Capabilities.Profiling` capability struct.
   - **`github.com/gomlx/compute/profile`**: Holds all profiling configuration builders, annotation inspection interfaces (`Inspect(any)`), lock-free recording helpers, Go CPU profile string-pointer rewriting, `profile.proto` wire encoding/decoding, Chrome Trace JSON serialization, and Markdown summary formatting.
2. **Annotations Disabled by Default (Explicit Opt-In Before Warmup + Helpful Error on `Start()`)**:
   - Even with shared context links, annotations retain scope/PC metadata in memory for the lifetime of every compiled `Executable`. Therefore, **annotations are disabled by default** in GoMLX so normal production builds pay zero memory or compile-time overhead.
   - Because graph building and `Builder.Compile()` typically run during **Warmup Run #1** (*before* `profile.New(backend).Start()`), users enable annotation generation **before** warmup (e.g., via GoMLX's `Exec.WithAnnotations(true)` / `GOMLX_ANNOTATIONS=1`, or by calling `prof.StartPaused()` before warmup).
   - By default (`RequireAnnotations(true)`), `profile.New(backend).Start()` checks whether executables compiled on `backend` (and any executables subsequently run during the session) carry annotations—and if none were generated, **returns an actionable error explaining how to enable annotations before warmup** (or how to opt out via `.RequireAnnotations(false)` when profiling raw unannotated backend ops).
3. **Fluent Builder Pattern Everywhere**:
   - All optional configurations on `profile.Profiler` and on `*Report` exporters (`OpsPProf()`, `GoCPUPProf()`, `ChromeTrace()`, `Summary()`) use chained Builder methods—never variadic `...Option` functional arguments.
4. **Zero Observer Effect**:
   - Annotations never affect node deduplication (CSE), constant folding, or fusion passes.
   - Disabled/paused profiling adds **$< 0.1\ \mu\text{s}$ per 500-node `Execute()`** (1 atomic pointer load at `Execute` entry) and **$0$ heap allocations**.

---

## 3. Graph Annotation Stack API (`package compute`)

### 3.1 `Builder.PushAnnotation` / `Builder.PopAnnotation` (EXPERIMENTAL)

Placing the annotation stack on **`compute.Builder`** (rather than `Function` or manual per-`Value` calls) solves two practical problems at once:
1. **Cross-Function & Closure Scope**: Graph building on a `Builder` is sequential, and a logical layer or loop in user code frequently spans multiple `Function`s—especially closures created via `fn.Closure()` for `While`, `If`, and `Sort`, or helper `NewFunction`s. Because all of them belong to the same `Builder`, every op created in any `Function` or closure automatically inspects the `Builder`'s stack top.
2. **Natural Nested Go Function Calls**: When caller function `Outer()` pushes `annOuter`, creates ops, and calls `Inner()`, `Inner()` pushes `annInner` (which may wrap or extend `Outer`'s context), creates its ops, and defers `builder.PopAnnotation()`—automatically restoring `annOuter` as the active top of stack for the remainder of `Outer()`.

Each newly created `Value` (backend graph node) simply receives **the single `any` currently at the top of `Builder`'s stack** (if non-nil). Callers (such as GoMLX) that want a growing hierarchical context construct the child context value when pushing, keeping `compute` backends completely simple and agnostic to how contexts grow.

```go
type Builder interface {
    // ... existing methods ...

    // PushAnnotation pushes an opaque caller-defined annotation onto this Builder's
    // annotation stack. Every new operation (Value) created in any Function or closure
    // belonging to this Builder receives the annotation currently at the top of the stack.
    //
    // Passing nil is valid and pushes a nil entry onto the stack: operations created while
    // nil is on top receive no annotation, while the matching PopAnnotation() call still
    // pops in strict 1-to-1 correspondence.
    //
    // Annotations are purely advisory and must never alter compilation semantics, CSE,
    // or numerical results. Backends that do not support annotations treat PushAnnotation
    // and PopAnnotation as no-ops returning nil.
    //
    // EXPERIMENTAL: This API is experimental and may change in future releases.
    PushAnnotation(annotation any) error

    // PopAnnotation removes the most recently pushed annotation from this Builder's
    // annotation stack, restoring the previous entry (if any) to the top of the stack.
    // Returns an error if the annotation stack is empty (on backends that track annotations)
    // or if the backend is finalized.
    //
    // EXPERIMENTAL: This API is experimental and may change in future releases.
    PopAnnotation() error

    // CurrentAnnotation returns the annotation currently at the top of this Builder's
    // annotation stack, or nil if the stack is empty (or if the backend does not track
    // annotations). This allows standalone helper functions that only receive a Builder
    // or Function to inspect and wrap the caller's active annotation before pushing.
    //
    // EXPERIMENTAL: This API is experimental and may change in future releases.
    CurrentAnnotation() any
}
```

`notimplemented.Builder` provides default no-op implementations (`PushAnnotation` $\to$ `nil`, `PopAnnotation` $\to$ `nil`, `CurrentAnnotation` $\to$ `nil`) with value receivers matching `notimplemented.Builder`, so all secondary backend repositories continue compiling without changes until they opt in.

Added to `compute.Capabilities`:

```go
// ProfilingCapabilities describes which experimental profiling features a Backend supports.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ProfilingCapabilities struct {
    // Annotations indicates that Builder.PushAnnotation metadata is retained on compiled ops.
    Annotations bool

    // RuntimeToggle indicates that profiling can be started, paused, resumed, and stopped
    // dynamically on already-compiled Executables without recompiling.
    RuntimeToggle bool

    // OpTimers indicates support for Type 1 deterministic per-operation timing (OpsPProf & Summary).
    OpTimers bool

    // Timeline indicates support for Type 1 chronological event traces (ChromeTrace / Perfetto).
    Timeline bool

    // GoCPUProfileAnnotationRewrite indicates that the backend propagates node ID labels across
    // its worker goroutines to support Type 2 rewritten Go CPU profiles (GoCPUPProf).
    GoCPUProfileAnnotationRewrite bool
}
```

### 3.2 Node Storage & Survival Across CSE and Fusion

Inside `gobackend`:
- `gobackend.Builder` holds `annotationStack []any`. Once warmed to depth ~8, `PushAnnotation` and `PopAnnotation` perform **zero heap allocations**.
- Each `gobackend.Node` holds `Annotations []profile.NodeAnnotation`:
  ```go
  // EXPERIMENTAL: NodeAnnotation records an opaque annotation attached to a compiled node,
  // along with optional fusion provenance if inherited from an absorbed operation.
  type NodeAnnotation struct {
      Value       any            // The top-of-stack annotation active when the op was created.
      FromFusedOp compute.OpType // OpTypeInvalid (0) if direct; otherwise the absorbed OpType.
  }
  ```
- **Normal creation**: `if ann := b.CurrentAnnotation(); ann != nil { node.AddAnnotation(ann, 0) }`. The node holds 1 annotation.
- **CSE (`GetOrCreateNode`) & Graph Fusion**: When CSE matches an existing node or a fusion pass absorbs/merges nodes, `node.Annotations` accumulates the distinct `NodeAnnotation` entries in slice order without affecting compilation!

---

## 4. `compute/profile` Fluent Builder API (EXPERIMENTAL)

### 4.1 `Profiler` Builder & Runtime Controller

```go
// Package profile provides experimental runtime profiling and trace export for compute.Backend.
//
// EXPERIMENTAL: This package and all of its APIs are experimental and subject to change.
package profile

// New returns a new Profiler builder targeting backend.
// By default (if Start is called with no Collect* calls), CollectOps(true) is enabled.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func New(backend compute.Backend) *Profiler

// --- Collection Mode Builders (configure before Start / StartPaused) ---

// CollectOps enables or disables Type 1 deterministic per-op stopwatch aggregation
// (call counts, wall/worker-CPU durations, and output bytes per node).
// Required for: Report.OpsPProf() and Report.Summary().
func (p *Profiler) CollectOps(enabled bool) *Profiler

// CollectTimeline configures Type 1 chronological event recording for Chrome Trace / Perfetto:
//   - TimelineOff (default): no per-event timeline buffer allocated
//   - TimelineExecutions: record top-level Execute() spans and memory counters only
//   - TimelineOps: record every executed op span, parallel branch tracks, and live temp memory
//   - TimelineIntraOp: also record per-worker intra-op chunk spans in scheduler.Scheduler
// Enabling TimelineExecutions/Ops/IntraOp implicitly enables CollectOps(true).
// Required for: Report.ChromeTrace().
func (p *Profiler) CollectTimeline(level TimelineLevel) *Profiler

// CollectGoCPU enables or disables Type 2 Go 100 Hz sampling CPU profiling (runtime/pprof)
// with goroutine string-ID pointer propagation across persistent backend workers and
// post-hoc annotation stack splicing.
// Required for: Report.GoCPUPProf().
func (p *Profiler) CollectGoCPU(enabled bool) *Profiler

// WithOSCPUTime opts into per-node kernel syscalls (support.CPUTime) during sequential
// execution (default: false; zero-syscall user-space worker duration summing is used instead).
func (p *Profiler) WithOSCPUTime(enabled bool) *Profiler

// --- Execution Window Builders ---

// SkipWarmup ignores the first n top-level Executable.Execute() calls after Start() before recording.
func (p *Profiler) SkipWarmup(n int) *Profiler

// MaxExecutions automatically pauses recording after n top-level Executable.Execute() calls
// have been recorded (e.g., MaxExecutions(1) to profile a single execution).
func (p *Profiler) MaxExecutions(n int) *Profiler

// RequireAnnotations controls whether Start() / Stop() fail with an actionable error when
// compiled executables on backend lack annotations (default: true). Set to false when
// profiling raw backend operations without GoMLX/caller annotations.
func (p *Profiler) RequireAnnotations(required bool) *Profiler

// --- Runtime Lifecycle Controls (goroutine-safe) ---

// Start attaches the profiler to the backend and begins active recording (subject to SkipWarmup).
// Returns an error if:
//   - RequireAnnotations is true (default) and existing compiled executables on backend were
//     built without annotations (including instructions on how to enable annotations before warmup),
//   - the backend does not support the requested collection mode(s) (wrapping compute.ErrNotImplemented), or
//   - another Go CPU profile is already active when CollectGoCPU(true).
func (p *Profiler) Start() error

// StartPaused attaches the profiler to the backend in the paused state so callers can
// run arbitrary warmup code and call Resume() / Pause() around target windows.
func (p *Profiler) StartPaused() error

func (p *Profiler) Pause()
func (p *Profiler) Resume()
func (p *Profiler) IsActive() bool

// MarkStep tags subsequent executions with a logical step name (e.g., "decode_step_8")
// visible as a timeline span/marker in ChromeTrace and a step label in OpsPProf.
func (p *Profiler) MarkStep(name string)

// Stop detaches the profiler from the backend (restoring 0-overhead execution), finalizes
// any active Go CPU profile capture, resolves worker ID pointers against node annotations,
// and returns the immutable Report ready for export.
func (p *Profiler) Stop() (*Report, error)
```

### 4.2 `*Report` Output Exporters (Fluent Builder Pattern)

From a single `*Report`, callers can export any enabled output format—and even **re-accumulate `pprof` profiles multiple ways** (by scope vs. by `file:line`, or with different fusion attribution policies) without re-running the computation:

```go
// HierarchyOrder controls how ScopedAnnotation and SourceAnnotation frames are ordered in pprof.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type HierarchyOrder int

const (
    // ScopesThenSource (default): [Scopes: model -> layer_0 -> attn] -> [Source file:line] -> [Op / Kernel].
    // Shows model hierarchy at the top of Flame Graphs while preserving per-line totals in `pprof` Source view.
    ScopesThenSource HierarchyOrder = iota

    // SourceThenScopes: [Go call stack file:line] -> [Scopes: model -> layer_0 -> attn] -> [Op / Kernel].
    SourceThenScopes

    // ScopesOnly: [Scopes: model -> layer_0 -> attn] -> [Op / Kernel].
    ScopesOnly

    // SourceOnly: [Go call stack file:line] -> [Op / Kernel].
    SourceOnly
)

// FusionAttribution controls how a node holding multiple annotations (from fusion or CSE)
// distributes its measured cost across those annotations in pprof exports.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type FusionAttribution int

const (
    // FusionWeighted (default):
    //   - Asymmetric vertical fusion (Primary + absorbed Epilogue/Prologue, e.g. Dense + Silu):
    //     100% attributed to the primary op's direct annotation(s); absorbed ops recorded in Label["fused_ops"].
    //   - Symmetric multi-output sibling fusion (e.g. q_proj + k_proj + v_proj):
    //     split proportionally by each sibling output's Shape.Size() (exact FLOP share).
    //   - CSE-deduplicated direct annotations: split equally (1/K).
    FusionWeighted FusionAttribution = iota

    // FusionCommonScope: Keeps the fused op as a single unsplit sample under the Longest Common
    // Scope Prefix of its annotations (e.g. "model/layer_0/attn/{q_proj+k_proj+v_proj}").
    FusionCommonScope

    // FusionFirstOnly: Attributes 100% to the first direct annotation on the node.
    FusionFirstOnly
)
```

Exporter builders on `*Report`:

```go
// --- Output A1: Type 1 Deterministic Op-Timer pprof (.pb.gz) ---
// Sample columns included in one file: calls (count), wall (ns, default), cpu (ns), output_bytes (bytes).
func (r *Report) OpsPProf() *OpsPProfExporter
func (e *OpsPProfExporter) Hierarchy(order HierarchyOrder) *OpsPProfExporter
func (e *OpsPProfExporter) Fusion(policy FusionAttribution) *OpsPProfExporter
func (e *OpsPProfExporter) Write(w io.Writer) error
func (e *OpsPProfExporter) Save(path string) error

// --- Output A2: Type 2 Rewritten Go Sampling CPU pprof (.pb.gz) ---
// Splices resolved Builder annotations above sampled Go & assembly kernel frames.
func (r *Report) GoCPUPProf() *GoCPUPProfExporter
func (e *GoCPUPProfExporter) Hierarchy(order HierarchyOrder) *GoCPUPProfExporter
func (e *GoCPUPProfExporter) Fusion(policy FusionAttribution) *GoCPUPProfExporter
func (e *GoCPUPProfExporter) KeepSchedulerFrames(keep bool) *GoCPUPProfExporter // default false
func (e *GoCPUPProfExporter) Write(w io.Writer) error
func (e *GoCPUPProfExporter) Save(path string) error

// --- Output B: Type 1 Chrome Trace / Perfetto Timeline (.json / .json.gz) ---
func (r *Report) ChromeTrace() *ChromeTraceExporter
func (e *ChromeTraceExporter) WithMemoryCounter(enabled bool) *ChromeTraceExporter      // default true
func (e *ChromeTraceExporter) WithConcurrencyCounter(enabled bool) *ChromeTraceExporter // default true
func (e *ChromeTraceExporter) Gzip(enabled bool) *ChromeTraceExporter                   // auto-true if Save path ends in ".gz"
func (e *ChromeTraceExporter) Write(w io.Writer) error
func (e *ChromeTraceExporter) Save(path string) error

// --- Convenience Output C: Human-Readable Markdown Summary Table ---
func (r *Report) Summary() *SummaryExporter
func (e *SummaryExporter) GroupBy(mode SummaryGroupMode) *SummaryExporter // GroupByOpType, GroupByScope, GroupBySource
func (e *SummaryExporter) TopN(n int) *SummaryExporter
func (e *SummaryExporter) Write(w io.Writer) error
func (e *SummaryExporter) String() string
```

### 4.3 End-to-End Usage Examples

#### 1. Warmup + Single Execution Timeline & Op `pprof`
```go
// Enable compile-time annotations in GoMLX BEFORE warmup compiles the graph
// (e.g., exec.WithAnnotations(true) or GOMLX_ANNOTATIONS=1):
exec.WithAnnotations(true)
for range 3 {
    _ = exec.MustExec(input) // Warmup (compiles annotated graph on Run #1; 0 runtime timer overhead)
}

prof := profile.New(backend).
    CollectTimeline(profile.TimelineOps).
    MaxExecutions(1)
if err := prof.Start(); err != nil {
    panic(err) // Fails immediately with instructions if WithAnnotations(true) was forgotten!
}

_ = exec.MustExec(input) // Single profiled run

report, err := prof.Stop()
if err != nil {
    panic(err)
}
_ = report.ChromeTrace().Save("/tmp/step_timeline.json.gz")
_ = report.OpsPProf().Hierarchy(profile.ScopesThenSource).Save("/tmp/step_ops.pb.gz")
```

#### 2. Multi-Second CPU Sampling Run Re-Accumulated by Scope AND by `file:line`
```go
exec.WithAnnotations(true)
for range 5 {
    _ = exec.MustExec(input) // Warmup
}

prof := profile.New(backend).
    CollectOps(true).
    CollectGoCPU(true)
if err := prof.Start(); err != nil {
    panic(err)
}
for range 500 {
    _ = exec.MustExec(input)
}
report, _ := prof.Stop()

// Export 1: Sampled assembly/Go CPU profile organized by model scope ("model/layer_0/attn/...")
_ = report.GoCPUPProf().
    Hierarchy(profile.ScopesThenSource).
    Fusion(profile.FusionWeighted).
    Save("/tmp/cpu_by_scope.pb.gz")

// Export 2: Exact same sampled run organized by GoMLX source file:line!
_ = report.GoCPUPProf().
    Hierarchy(profile.SourceOnly).
    Save("/tmp/cpu_by_source.pb.gz")
```

---

## 5. Deep Dive: How Type 2 (`CollectGoCPU`) String-Pointer Resolution Works

1. **String-ID Pointer Assignment**:
   - Each compiled `Node` running under a `CollectGoCPU(true)` session is registered in the `Profiler`'s in-memory metadata table (`idTable[id] = nodeMeta{OpType, Shapes, Annotations, MultiOutputs}`) and caches a pre-built `context.Context` with `pprof.Labels("gomlx_id", "<id>")` ($0$ runtime allocations).
   - `nodeMeta` holds only shapes and `any` annotation values—never `Buffer`s or constant arenas—so `Executable.Finalize()` mid-session remains leak-free and safe.
2. **Worker Label Propagation Across `scheduler.Scheduler`**:
   - Setting `pprof.SetGoroutineLabels(ctx)` writes one pointer (`g.labels`) on the current goroutine (~10 ns), which Go's `SIGPROF` handler records even when interrupting `NOSPLIT` Plan9 SIMD assembly routines.
   - When `cpuLabelsActive` is `true`, `executeNode` sets `node.pprofLabelCtx` on the executor goroutine, and `scheduler.Scheduler` propagates that label pointer to persistent `workerLoop` helpers participating in the op's intra-op waves (clearing on wave completion). When `false`, overhead is $0\text{ ns}$.
3. **Post-Processing Rewrite at Export Time**:
   - `prof.Stop()` stops `runtime/pprof.StartCPUProfile` and parses the raw `profile.proto` into `*Report`.
   - `report.GoCPUPProf()` resolves each sample's `"gomlx_id"` against `idTable`, strips bottom-of-stack worker pool boilerplate (`runtime.goexit -> scheduler.workerLoop`), and **splices synthesized `Location` / `Function` / `Line` parent frames** from `ScopedAnnotation` and `SourceAnnotation` above the real Go and assembly kernel frames!
   - Non-backend host samples (tokenization, data loading, GC) lack `"gomlx_id"` and remain intact.

---

## 6. Annotation Survival Across CSE, Specialization & Fusion (`gobackend`)

Auditing `compute/internal/gobackend` identifies **9 graph and execution paths** to wire so annotations survive cleanly:

1. **All Node Creations (`Function.NewNode` & `Function.NewMultiOutputsNode`)**:
   - Reads `f.RawBuilder.CurrentAnnotation()`. If non-nil, attaches it as a direct `NodeAnnotation` (`FromFusedOp: 0`). For `NewMultiOutputsNode`, both the parent execution node and its `IsNodeSelectOutput` projection nodes are created while the stack top is active, so both receive it automatically.
2. **Closures & Sub-Functions (`Function.Closure`, `Builder.NewFunction`)**:
   - Because the stack lives on `gobackend.Builder`, ops built inside `While`/`If`/`Sort` closures or sub-functions automatically read `f.RawBuilder.CurrentAnnotation()`.
3. **CSE / Node Deduplication (`dedup.go` — `Function.GetOrCreateNode`)**:
   - `Annotations` is excluded from `NodeDedupKey` and `DataEqual`. When CSE returns an existing `candidate *Node`, `candidate.AddAnnotation(b.CurrentAnnotation(), 0)` appends the new call site's annotation if not already present on `candidate`.
4. **`ImplicitBroadcastFusion` (`passes/implicitbroadcast.go`)**:
   - Absorbed `BroadcastInDim` inputs merge their annotations onto the target op with `FromFusedOp: OpTypeBroadcastInDim`.
5. **Dense + Activation / Decomposed SiLU Fusion (`executable.go` — `fuseSingleConsumerDenseActivations`)**:
   - Absorbed `Reshape`, `FusedActivation`, or `Mul(x, Logistic(x))` annotations merge into `FusedDense` / `FusedQuantizedDense` with `FromFusedOp` recording the absorbed `OpType`.
6. **Residual Add + Half-Cast + LayerNorm Fusion (`executable.go` — `fuseSingleConsumerResidualAddIntoLayerNorm`)**:
   - Absorbed `ConvertDType` and residual `Add` annotations merge into `FusedLayerNorm`.
7. **Horizontal Sibling Multi-Dense Fusion (`executable.go` — `fuseSiblingFusedDenseNodes` & `fuseSiblingFusedQuantizedDenseNodes`)**:
   - Merges $K$ sibling projections (`q_proj`, `k_proj`, `v_proj` or `gate_proj`, `up_proj`) into a multi-output `leaderNode`. Each sibling remains in `leaderNode.MultiOutputsNodes[i]` retaining its own `Annotations` and output `Shape`, while `leaderNode.Annotations` holds the union—powering both single-span Perfetto display and `Shape.Size()`-proportional FLOP splitting in `pprof`!
8. **Dynamic Shape Specialization (`specialization.go` — `specializeFunction` & `specializeNode`)**:
   - Copies `Annotations: orig.Annotations` slice header ($0$ allocations) onto specialized node clones alongside resolved concrete dimensions.
9. **Control-Flow Closures (`While`, `If`, `Sort`, `Call`)**:
   - Tracks active parent closure-calling nodes on the execution stack so `OpsPProf` attributes only **self-time** ($\text{wall}_{\text{parent}} - \sum \text{wall}_{\text{children}}$) to `While`/`If`/`Call` while nesting child closure ops beneath them (fixing the double-counting bug in existing `gobackend/profile.go`).

---

## 7. Cost & Overhead Summary (`gobackend`)

| Mode / Operation | Per-Node Hot-Path Cost | Cost per 500-Node `Execute()` | Hot-Path Heap Allocations | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Disabled or Paused** *(default)* | **~0.2 ns** (local `nil` check; 1 atomic load per `Execute()`) | **< 0.1 µs** (< 0.01%) | **0 B / 0 allocs** | Always compiled in; instant runtime toggle after warmup. |
| **Build-Time `Builder.PushAnnotation` / `PopAnnotation`** | **0 ns at runtime** (~5 ns slice push/pop at build time) | **0 µs** | **0 B / 0 allocs** (once stack slice warms) | Zero effect on CSE or compiled schedule. |
| **Type 1: `CollectOps(true)`** *(for `OpsPProf` & `Summary`)* | **~42 ns** ($2 \times$ vDSO `time.Now()` + flat `node.Index` array add) | **~21 µs** | **0 B / 0 allocs** | Default mode; scales to 100,000+ steps in constant RAM. |
| **Type 1: `CollectTimeline(TimelineOps)`** *(adds `ChromeTrace`)* | **~55 ns** ($2 \times$ `time.Now()` + 48 B pointer-free POD event write) | **~28 µs** (~24 KB POD data/step) | **0 B / 0 allocs** (3 MiB chunk per 64K ops) | Pointer-free POD event chunks incur zero Go GC scan cost; JSON serialized at `Stop()`. |
| **User-Space Worker CPU Sum** *(default `cpu` column)* | **~35 ns / parallel wave** (`time.Now()` delta across participating workers) | **~15 µs** | **0 B / 0 allocs** | Zero kernel syscalls; accurate under `OpsExecutionParallel` and concurrent `Execute()`. |
| **Type 2: `CollectGoCPU(true)`** *(for `GoCPUPProf`)* | **~12 ns / worker** (`SetGoroutineLabels` pointer write) + ~1% OS `SIGPROF` | **~40–90 µs** (on 16 cores) | **0 B / 0 allocs** | Splices GoMLX scopes & `file:line` above sampled Go/assembly microkernels. |
| **Type 1: `CollectTimeline(TimelineIntraOp)`** | **~60 ns $\times W$ workers** per parallel op | **~150–350 µs** (on 16 cores) | **0 B / 0 allocs** | Opt-in for debugging worker stragglers, wave quantization, and SME cluster locks. |
| **Opt-in `WithOSCPUTime(true)`** | **~1,200–4,000 ns** (kernel syscall per op) | **~600–2,000 µs** | **0 B / 0 allocs** | Off by default per-node (sampled once per `Execute()` for ~1.2 µs). |

---

## 8. Cross-Backend Mapping, GoMLX Integration & Standard CLI Flags

### 8.1 Cross-Backend Implementation Status (`profile.BackendProfiler`)

All backends plug into `compute/profile` via the optional `profile.BackendProfiler` interface (`AttachProfiler(*Session)`, `DetachProfiler(*Session)`, `HasAnnotatedExecutables() (hasCompiled, hasAnnotations bool)`):

| Backend | `Builder.PushAnnotation` / `PopAnnotation` | Runtime Profiling Collection |
| :--- | :--- | :--- |
| **`go`** (`compute/gobackend`) | `annotationStack []any` on `gobackend.Builder`; survives CSE, closures, dynamic specializations, and all 4 fusion passes. | **Type 1** (`CollectOps` + `CollectTimeline` (`Executions`, `Ops`, `IntraOp`) + user-space worker CPU sum + live temp memory & concurrency counters) and **Type 2** (`CollectGoCPU` with `scheduler.Scheduler` worker label propagation $\to$ `GoCPUPProf`). Full runtime toggle. |
| **`cuda`** (`compute-cuda`) | `annotationStack []any` on `cudabackend.Builder`; merged across `compiledFunc` fusion maps (`FusedElemVM`, `FusedMultiDense`, `FusedGatedDense`, etc.). | **Type 1** with full runtime toggle: while active, dynamically bypasses CUDA Graph replay to record per-op GPU stream `cuEventRecord` / `cuEventElapsedTime` + relative timeline offsets into `compute/profile`, resuming CUDA Graph replay on `Pause()`/`Stop()`. |
| **`xla`** (`go-xla`) | `annotationStack []any` on `xla.Builder`; emits MLIR `loc("...")` on `stablehlo.Statement`s (preserved across XLA HLO fusions). | Execution-level spans, compiled temporary device memory counter (`OnDeviceMemoryUsageStats.Temporary`), and Builder annotations into `profile.Report`. |
| **`onnx`** (`compute-onnx`) | `annotationStack []any` on `graph.Builder`; tags emitted `onnx.NodeProto.Name` with `<annotation>#<node>` and retains annotation side-table. | Execution-level spans and Builder annotations into `profile.Report` (works on both native and WASM/WebGPU). |
| **`mps` / `mlx`** (`go-darwinml`) | `annotationStack []any` on `mps.Builder` and `mlx.Builder`. | Execution-level spans and Builder annotations into `profile.Report`. |

### 8.2 GoMLX Annotation Engine & Ecosystem Instrumentation (`gomlx`, `onnx-gomlx`, `go-huggingface`)
- **Disabled by default**: Enabled explicitly before compilation via `exec.WithAnnotations(true)` (`graph.Exec` / `model.Exec`), `g.WithAnnotations(true)`, `graph.SetDefaultAnnotations(true)`, or `GOMLX_ANNOTATIONS=1`.
- **Growing immutable `*OpContext`** (`gomlx/internal/graphimpl/annotations.go`): implements `fmt.Stringer`, `profile.ScopedAnnotation`, `profile.SourceAnnotation` (lazily symbolizing up to 4 user/layer caller PCs via `runtime.CallersFrames` only at export time), and `profile.LabeledAnnotation`.
- **Automatic source-line capture**: Every generated backend op (`gen_compute_ops.go`) and hand-written fused op (`fused_ops.go`) captures caller `file:line` when `g.AnnotationsEnabled()` is true, with a single `bool` branch (0 allocs) when disabled.
- **Automatic hierarchical scopes**:
  - `core/autodiff`: wraps reverse-mode sweep in `"vjp"` (`phase=vjp`) and nests each node's VJP under its forward scope (`vjp/<forward_scope>`).
  - `ml/train.Trainer`: tags `train_step/{forward,loss,optimizer,metrics}` and `eval_step/{forward,loss,metrics}`.
  - `ml/layers` & `ml/zoo/transformer`: `Dense`, `Embedding`, `Convolution`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MultiHeadAttention`, and transformer `embeddings` / `layer_*` / `lm_head` push their `model.Scope` path via `scope.PushProfileScope(g)`.
  - `onnx-gomlx`: tags converted ONNX nodes and fusion candidates with their ONNX node names and `onnx_op` / `onnx_fusion` labels when `g.AnnotationsEnabled()`.
  - `go-huggingface/models`: `transformer` (via `ml/zoo/transformer` + sentence pooling/normalize), `sam2`, `timestral`, and `tts/vits` push layer scopes when `g.AnnotationsEnabled()`.

### 8.3 Standard CLI Profiling Flags (`github.com/gomlx/gomlx/ui/commandline`)
Programs expose profiling uniformly via `commandline.CreateProfileFlags()`:

| Flag | Default | Values / Description |
| :--- | :--- | :--- |
| `-profile` | `""` | Collection mode: `""` (off), `"ops"` (Type A: deterministic per-op + timeline for 1 step after warm-up; forces `train_steps = global_step + warmup + steps`), `"intra_op"` (Type A + intra-op worker spans), `"cpu"` (Type B: Go 100 Hz CPU sampling with annotation stack rewriting during normal training), `"all"` (both). |
| `-profile_output` | `""` | Output file path or base prefix (defaults to `"gomlx_profile"` when `-profile` is set; writes `<prefix>_ops.pb.gz`, `<prefix>_cpu.pb.gz`, `<prefix>_trace.json.gz`). |
| `-profile_format` | `"auto"` | Comma-separated formats: `"auto"`, `"summary"`, `"pprof"`, `"trace"` (aliases: `"perfetto"`, `"chrome"`, `"markdown"`). |
| `-profile_view` | `"scopes_source"` | Report organization: `"scopes_source"` (scopes $\to$ `file:line`), `"source_scopes"` (`file:line` $\to$ scopes), `"scopes"` (scopes only), `"source"` (source lines only), `"ops"` (flat by `OpType`). |
| `-profile_warmup` | `1` | Warm-up steps/executions skipped before recording begins. |
| `-profile_steps` | `0` | Steps/executions to record (`0` = mode default: `1` for `"ops"`/`"intra_op"`, full run for `"cpu"`/`"all"`). |
| `-profile_serve` | `false` | Serves a local launcher page over stdlib `net/http` (`http://127.0.0.1:9001/`, zero external dependencies) that opens `https://ui.perfetto.dev/` and transfers the generated trace via Perfetto's `postMessage` API (avoiding CORS and Private Network Access blocks). |

Wired into `gomlx/examples/{adult,mnist,FlowMatching}/demo` and `go-huggingface/benchmarks/{embed,generate,tts}` via `ApplyToStore(store)` + `AttachToLoop(loop, backend)` (or `AttachDefaultProfiler`) for training loops, and `Setup()` + `Start(backend)` + `defer session.Finish()` for inference benchmarks.

---

## Appendix A: Choices Considered and Not Taken

### A.1 `Function.StartAnnotation` / `StopAnnotation` (and Backend-Managed `AnnotationChain` Concatenation)
- **Choice not taken**: Putting `StartAnnotation` / `StopAnnotation` on `compute.Function` and having the backend concatenate nested stack entries into an `AnnotationChain`.
- **Reason**:
  1. **Cross-function & closure friction**: Annotations frequently span across `Function` boundaries—especially closures created for `While`, `If`, and `Sort` or sub-functions within the same `Builder`. Hosting `PushAnnotation` / `PopAnnotation` on `Builder` covers all functions and closures automatically.
  2. **Caller-owned growing context**: In Go code where functions call other functions, a LIFO stack on `Builder` where each `Value` simply gets the **top of the stack** (and `PopAnnotation` restores the caller's previous annotation) is simpler and avoids double-prefixing scopes when a higher-level framework like GoMLX pushes a growing context object that already encapsulates its parent scopes. (Standalone helpers can also inspect `Builder.CurrentAnnotation()` if they want to wrap the active annotation.)

### A.2 Manual Per-Value `Annotate(annotation any, values ...Value)`
- **Choice not taken**: Requiring callers to manually annotate returned `Value`s after each op call.
- **Reason**: Excessive coding overhead when annotating multi-op composite functions (like a decomposed `Gelu` activation in GoMLX), and misses internal intermediate statements when a single backend method (e.g. in `go-xla` or `compute-onnx`) decomposes one `compute` op into multiple internal IR nodes.

### A.3 Variadic Functional Options (`opts ...Option`) Instead of Fluent Builder Pattern
- **Choice not taken**: Passing `...Option` varargs to `profile.Start` or `WritePProf`.
- **Reason**: GoMLX and `compute` standardize on fluent Builder methods (`profile.New(backend).CollectOps(true)...Start()`, `report.OpsPProf().Hierarchy(...).Fusion(...).Save(...)`), which provide cleaner IDE discoverability, zero option-closure allocations, and clear separation between collection modes and output exporters.

### A.4 String-Only Annotations (`PushAnnotation(label string)`)
- **Choice not taken**: Restricting annotations to `string` instead of `any`.
- **Reason**: Forces eager string formatting at graph-build time even when profiling is never enabled; conflates logical scope hierarchies (`Scopes()`) with Go source coordinates (`SourceFrames()`, needed for `go tool pprof`'s interactive source-line `list` view); and prevents lazy `runtime.Callers` PC symbolization or typed `autodiff` provenance objects.

### A.5 Baking Formatted Strings Directly Into `runtime/pprof.Labels` Instead of String-ID Pointers
- **Choice not taken**: Attaching static `"scope": "..."` strings directly to Go's `pprof.Labels` without post-processing.
- **Reason**: Standard `go tool pprof` only uses `pprof.Labels` as flat filter tags—it does **not** render them as Flame Graph hierarchy bars or `file:line` source attributions, leaving worker samples detached under `scheduler.(*Scheduler).workerLoop`. Using a compact `"gomlx_id": "<id>"` pointer label and rewriting `profile.proto` stacks at export time splices GoMLX scopes and `.go` lines directly above the sampled Go/assembly kernel stacks and permits re-accumulating the same run multiple ways (`ScopesThenSource`, `SourceOnly`, `ScopesOnly`).

### A.6 Relying *Only* on Go's 10ms Sampling Profiler (Without Deterministic Op Timers)
- **Choice not taken**: Using only Go's 100 Hz `runtime/pprof` sampler.
- **Reason**: Cannot capture a single fast execution (`0.2–5 ms` < `10 ms` sample period), cannot produce chronological Chrome/Perfetto timelines or live temporary buffer memory tracks, and cannot time GPU kernels on `cuda`, `xla`, `onnx`, `mps`, or `mlx`.

### A.7 Threading `context.Context` Through `Function` Ops or `Executable.Execute`
- **Choice not taken**: Adding `ctx context.Context` parameters across `Function` ops or `Executable.Execute`.
- **Reason**: Breaks API compatibility across ~120 methods and 5 backend repositories while mixing compile-time graph construction with execution-time invocation.

### A.8 Importing External `google.golang.org/protobuf` or `github.com/google/pprof` Packages
- **Choice not taken**: Adding external protobuf/pprof module dependencies to `compute`.
- **Reason**: Violates `compute`'s minimal-dependency policy (`compute/GEMINI.md`). `profile.proto` has 7 small, stable message types that can be encoded and decoded in ~250 lines of pure Go + stdlib `compress/gzip` (matching Go's own stdlib `runtime/pprof/protobuf.go`).

### A.9 Including Annotations in CSE Deduplication Keys (`NodeDedupKey`)
- **Choice not taken**: Preventing CSE deduplication when two identical ops carry different annotations.
- **Reason**: Violates the Zero Observer Effect (annotating code would disable CSE and change compiled graph size, memory, and performance). Appending both call sites' annotations onto the deduplicated `*Node` keeps compilation 100% identical while preserving full provenance.

### A.10 Per-Node OS `support.CPUTime()` Syscalls by Default
- **Choice not taken**: Calling `CLOCK_PROCESS_CPUTIME_ID` / `getrusage(RUSAGE_SELF)` around every op by default.
- **Reason**: Kernel syscalls add **1.2–4 µs per node** (vs. ~18 ns for user-space `time.Now()`) and measure *process-wide* CPU time, which breaks under `OpsExecutionParallel` and concurrent `Execute()` calls. Summing user-space `time.Now()` deltas across participating `scheduler.Scheduler` workers costs ~35 ns/wave with zero syscalls and stays accurate under concurrency.

### A.11 Typed `Annotator[T]` Sub-Interfaces on `Builder` (e.g., `SourceCodeAnnotator() Annotator[SourceCode]`)
- **Choice not taken**: Replacing `Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}` (`any`) with a generic `Annotator[T]` interface exposed via typed accessors on `Builder` (such as `SourceCodeAnnotator() Annotator[SourceCode]`, `ScopeAnnotator() Annotator[Scope]`, etc.).
- **Reason**:
  1. **Go 1.27 generic methods do not apply to `interface` types**: While Go 1.27 allows type parameters on concrete struct methods, interface method declarations (`compute.Builder`) still cannot declare their own type parameters (`Annotator[T]() Annotator[T]` is illegal on an interface), so `Builder` would have to hardcode a fixed list of concrete `...Annotator()` methods.
  2. **Combinatorial / Multi-Stack Bloat ($2^K$ variations or $K$ lockstep stacks)**: We already recognize multiple orthogonal annotation facets (`fmt.Stringer`, `ScopedAnnotation`, `SourceAnnotation`, `LabeledAnnotation`), and a single caller context object may implement any subset of them (or none). Typing them at the `Builder` boundary either creates $2^K$ combined interface permutations or forces callers to push/pop $K$ separate stacks in lockstep on every scope transition.
  3. **Zero-Friction Extensibility**: With a single `any` stack and optional Go capability interfaces in `compute/profile`, one pushed context object can implement any combination of facets in a single `PushAnnotation` / `PopAnnotation` pair, and adding a $(K+1)$-th annotation facet later (e.g., `autodiff` VJP provenance or memory-checkpoint groups) requires **zero** changes to `compute.Builder` or across the 5 backend repositories.

### A.12 Generating Compile-Time Annotations by Default in GoMLX
- **Choice not taken**: Having GoMLX unconditionally push scope and `file:line` annotations onto `compute.Builder` on every compilation by default.
- **Reason**: Annotations remain attached to compiled `Executable` nodes for their lifetime, consuming extra memory and compile-time `runtime.Callers` work on production workloads that never profile. Keeping annotations disabled by default and having `profile.New(backend).Start()` fail fast (`RequireAnnotations(true)` by default) with a clear error message instructing the user how to enable annotations before warmup gives zero overhead in production and self-guiding UX when profiling.
