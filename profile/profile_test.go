// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/shapes"
)

type testRichAnnotation struct {
	scopes  []string
	sources []SourceFrame
	labels  map[string]string
}

func (a testRichAnnotation) String() string                  { return strings.Join(a.scopes, "/") }
func (a testRichAnnotation) Scopes() []string                { return a.scopes }
func (a testRichAnnotation) SourceFrames() []SourceFrame     { return a.sources }
func (a testRichAnnotation) ProfileLabels() map[string]string { return a.labels }

func TestInspectAndHelpers(t *testing.T) {
	t.Run("nil", func(t *testing.T) {
		info := Inspect(nil)
		if info.Summary != "" || len(info.Scopes) != 0 || len(info.Sources) != 0 || len(info.Labels) != 0 {
			t.Fatalf("expected empty info for nil, got %+v", info)
		}
	})

	t.Run("string_slash_split", func(t *testing.T) {
		info := Inspect("model/layer_0/attn")
		if info.Summary != "model/layer_0/attn" {
			t.Fatalf("unexpected summary: %q", info.Summary)
		}
		if len(info.Scopes) != 3 || info.Scopes[0] != "model" || info.Scopes[2] != "attn" {
			t.Fatalf("unexpected scopes: %v", info.Scopes)
		}
	})

	t.Run("rich_annotation", func(t *testing.T) {
		ann := testRichAnnotation{
			scopes:  []string{"model", "layer_0", "mlp"},
			sources: []SourceFrame{{Function: "main.MLP", File: "mlp.go", Line: 42}},
			labels:  map[string]string{"phase": "vjp"},
		}
		info := Inspect(ann)
		if info.Summary != "model/layer_0/mlp" {
			t.Fatalf("unexpected summary: %q", info.Summary)
		}
		if len(info.Sources) != 1 || info.Sources[0].Line != 42 {
			t.Fatalf("unexpected sources: %+v", info.Sources)
		}
		if info.Labels["phase"] != "vjp" {
			t.Fatalf("unexpected labels: %+v", info.Labels)
		}
	})

	t.Run("append_and_merge_uncomparable", func(t *testing.T) {
		ann1 := testRichAnnotation{scopes: []string{"a"}, labels: map[string]string{"k": "v"}}
		ann2 := testRichAnnotation{scopes: []string{"b"}}
		var list []NodeAnnotation
		list = AppendAnnotation(list, ann1, 0)
		list = AppendAnnotation(list, ann2, 0)
		list = AppendAnnotation(list, "str_ann", 0)
		list = AppendAnnotation(list, "str_ann", 0) // duplicate string should be skipped
		if len(list) != 3 {
			t.Fatalf("expected 3 annotations, got %d", len(list))
		}
		merged := MergeAnnotations(nil, list, compute.OpTypeAdd)
		if len(merged) != 3 || merged[0].FromFusedOp != compute.OpTypeAdd {
			t.Fatalf("unexpected merged annotations: %+v", merged)
		}
	})

	t.Run("longest_common_scope_prefix", func(t *testing.T) {
		got := LongestCommonScopePrefix([][]string{
			{"model", "layer_0", "attn", "q_proj"},
			{"model", "layer_0", "attn", "k_proj"},
			{"model", "layer_0", "attn", "v_proj"},
		})
		if strings.Join(got, "/") != "model/layer_0/attn" {
			t.Fatalf("unexpected LCP: %v", got)
		}
	})
}

type mockProfiledBackend struct {
	notimplemented.Backend
	caps            compute.Capabilities
	session         *Session
	hasCompiled     bool
	hasAnnotations  bool
}

func (b *mockProfiledBackend) Name() string                   { return "mock" }
func (b *mockProfiledBackend) Capabilities() compute.Capabilities { return b.caps }
func (b *mockProfiledBackend) AttachProfiler(s *Session) error {
	b.session = s
	return nil
}
func (b *mockProfiledBackend) DetachProfiler(s *Session) error {
	if b.session == s {
		b.session = nil
	}
	return nil
}
func (b *mockProfiledBackend) HasAnnotatedExecutables() (bool, bool) {
	return b.hasCompiled, b.hasAnnotations
}

func TestProfilerLifecycleAndExports(t *testing.T) {
	backend := &mockProfiledBackend{
		caps: compute.Capabilities{
			Profiling: compute.ProfilingCapabilities{
				Annotations:                   true,
				RuntimeToggle:                 true,
				OpTimers:                      true,
				Timeline:                      true,
				GoCPUProfileAnnotationRewrite: true,
			},
		},
		hasCompiled:    true,
		hasAnnotations: false,
	}

	// 1. RequireAnnotations default fails fast when compiled executables lack annotations.
	profFail := New(backend).CollectOps(true)
	if err := profFail.Start(); err == nil || !strings.Contains(err.Error(), "GOMLX_ANNOTATIONS=1") {
		t.Fatalf("expected actionable missing annotations error, got: %v", err)
	}

	// 2. Now mark backend as having annotations and run full lifecycle.
	backend.hasAnnotations = true
	prof := New(backend).
		CollectOps(true).
		CollectTimeline(TimelineOps).
		SkipWarmup(1).
		MaxExecutions(1)
	if err := prof.Start(); err != nil {
		t.Fatalf("Start failed: %+v", err)
	}
	sess := backend.session
	if sess == nil {
		t.Fatal("expected session to be attached")
	}

	// Register an executable with a fused sibling op and a normal annotated op.
	annQ := testRichAnnotation{
		scopes:  []string{"model", "layer_0", "attn", "q_proj"},
		sources: []SourceFrame{{Function: "attn.QKV", File: "attn.go", Line: 55}},
		labels:  map[string]string{"phase": "forward"},
	}
	annK := testRichAnnotation{
		scopes:  []string{"model", "layer_0", "attn", "k_proj"},
		sources: []SourceFrame{{Function: "attn.QKV", File: "attn.go", Line: 56}},
		labels:  map[string]string{"phase": "forward"},
	}
	annAct := testRichAnnotation{
		scopes:  []string{"model", "layer_0", "mlp", "dense"},
		sources: []SourceFrame{{Function: "mlp.Forward", File: "mlp.go", Line: 88}},
	}

	handle := sess.RegisterExecutable("exec1", "main", []NodeMeta{
		{
			OpType: compute.OpTypeFusedDense,
			MultiOutputsShapes: []shapes.Shape{
				shapes.Make(dtypes.Float32, 4, 64),
				shapes.Make(dtypes.Float32, 4, 32),
			},
			Annotations: []NodeAnnotation{
				{Value: annQ},
				{Value: annK},
			},
			SiblingAnnotations: [][]NodeAnnotation{
				{{Value: annQ}},
				{{Value: annK}},
			},
			SiblingShapes: []shapes.Shape{
				shapes.Make(dtypes.Float32, 4, 64),
				shapes.Make(dtypes.Float32, 4, 32),
			},
		},
		{
			OpType: compute.OpTypeFusedDense,
			Shape:  shapes.Make(dtypes.Float32, 4, 128),
			Annotations: []NodeAnnotation{
				{Value: annAct},
				{Value: "model/layer_0/mlp/silu", FromFusedOp: compute.OpTypeFusedActivation},
			},
		},
	})

	// Warmup execution #1 should be skipped.
	if _, ok := sess.BeginExecution("main"); ok {
		t.Fatal("expected warmup execution 1 to be skipped")
	}

	// Execution #2 should be recorded.
	prof.MarkStep("step_1")
	tok, ok := sess.BeginExecution("main")
	if !ok {
		t.Fatal("expected execution 2 to be recorded")
	}
	handle.RecordOp(0, 300_000, 600_000, 0, 1536)
	handle.RecordTimelineOp(0, 1, sess.NowNs(), 300_000, 1536)
	sess.RecordMemoryCounter(sess.NowNs(), 65536)
	sess.RecordConcurrencyCounter(sess.NowNs(), 4)
	handle.RecordOp(1, 200_000, 400_000, 0, 2048)
	handle.RecordTimelineOp(1, 1, sess.NowNs(), 200_000, 2048)
	sess.EndExecution(tok, 520_000, 0)

	// Execution #3 should be skipped due to MaxExecutions(1).
	if _, ok := sess.BeginExecution("main"); ok {
		t.Fatal("expected execution 3 to be skipped after MaxExecutions(1)")
	}

	report, err := prof.Stop()
	if err != nil {
		t.Fatalf("Stop failed: %+v", err)
	}
	if report.NumExecutions() != 1 {
		t.Fatalf("expected 1 recorded execution, got %d", report.NumExecutions())
	}

	// Test OpsPProf export & round-trip decode for multiple hierarchies and fusion policies.
	for _, order := range []HierarchyOrder{ScopesThenSource, SourceThenScopes, ScopesOnly, SourceOnly} {
		for _, fusion := range []FusionAttribution{FusionWeighted, FusionCommonScope, FusionFirstOnly} {
			var buf bytes.Buffer
			if err := report.OpsPProf().Hierarchy(order).Fusion(fusion).Write(&buf); err != nil {
				t.Fatalf("OpsPProf(order=%d, fusion=%d) failed: %+v", order, fusion, err)
			}
			decoded, err := decodePProfGzip(buf.Bytes())
			if err != nil {
				t.Fatalf("decodePProfGzip failed: %+v", err)
			}
			if len(decoded.SampleType) != 4 {
				t.Fatalf("expected 4 sample types, got %d", len(decoded.SampleType))
			}
			var sumWall int64
			for _, s := range decoded.Sample {
				sumWall += s.Value[1]
			}
			if sumWall != 500_000 {
				t.Fatalf("order=%d fusion=%d: expected exact wall sum 500000, got %d", order, fusion, sumWall)
			}
		}
	}

	// Verify `go tool pprof` parses our generated OpsPProf file cleanly (if go tool is available).
	tmpDir := t.TempDir()
	opsPath := filepath.Join(tmpDir, "ops.pb.gz")
	if err := report.OpsPProf().Save(opsPath); err != nil {
		t.Fatalf("OpsPProf.Save failed: %+v", err)
	}
	if out, err := exec.Command("go", "tool", "pprof", "-top", opsPath).CombinedOutput(); err != nil {
		t.Fatalf("go tool pprof -top failed on OpsPProf output: %v\n%s", err, string(out))
	} else if !strings.Contains(string(out), "FusedDense") {
		t.Fatalf("expected FusedDense in go tool pprof -top output, got:\n%s", string(out))
	}

	// Test ChromeTrace export (gzipped and plain).
	tracePath := filepath.Join(tmpDir, "trace.json.gz")
	if err := report.ChromeTrace().Save(tracePath); err != nil {
		t.Fatalf("ChromeTrace.Save failed: %+v", err)
	}
	f, err := os.Open(tracePath)
	if err != nil {
		t.Fatalf("open trace: %v", err)
	}
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	var parsed map[string]any
	if err := json.NewDecoder(gz).Decode(&parsed); err != nil {
		t.Fatalf("decode chrome trace JSON: %v", err)
	}
	_ = gz.Close()
	_ = f.Close()
	events, ok := parsed["traceEvents"].([]any)
	if !ok || len(events) < 5 {
		t.Fatalf("expected >= 5 traceEvents, got %d", len(events))
	}

	// Test Summary export for all 3 grouping modes.
	for _, mode := range []SummaryGroupMode{GroupByOpType, GroupByScope, GroupBySource} {
		s := report.Summary().GroupBy(mode).String()
		if !strings.Contains(s, "Total (Sum of Ops)") {
			t.Fatalf("summary(mode=%d) missing total row:\n%s", mode, s)
		}
	}
}

func TestGoCPUPProfRewrite(t *testing.T) {
	// Synthesize a realistic raw Go CPU profile with a "gomlx_id" label and worker boilerplate,
	// and verify GoCPUPProf strips boilerplate and splices annotation frames above kernel frames.
	raw := newPProfProfile()
	raw.SampleType = []*pprofValueType{
		{Type: raw.internString("samples"), Unit: raw.internString("count")},
		{Type: raw.internString("cpu"), Unit: raw.internString("nanoseconds")},
	}
	raw.TimeNanos = time.Now().UnixNano()
	raw.DurationNanos = int64(time.Second)

	fb := newPProfFrameBuilder(raw)
	asmLoc := fb.locationID("matmul.avx512KernelAsm", "matmul_amd64.s", 100)
	workerLoc := fb.locationID("github.com/gomlx/compute/internal/gobackend/scheduler.(*Scheduler).workerLoop", "scheduler.go", 190)
	goexitLoc := fb.locationID("runtime.goexit", "asm_amd64.s", 1600)

	raw.Sample = append(raw.Sample, &pprofSample{
		LocationID: []uint64{asmLoc, workerLoc, goexitLoc},
		Value:      []int64{3, 30_000_000},
		Label: []*pprofLabel{
			{Key: raw.internString("gomlx_id"), Str: raw.internString("7")},
		},
	})

	var rawBuf bytes.Buffer
	if err := raw.writeGzip(&rawBuf); err != nil {
		t.Fatalf("write raw profile: %v", err)
	}

	rep := &Report{
		backendName:     "go",
		rawGoCPUProfile: rawBuf.Bytes(),
		nodeMetas: map[uint64]*NodeMeta{
			7: {
				OpType: compute.OpTypeFusedDense,
				Shape:  shapes.Make(dtypes.Float32, 8, 64),
				Annotations: []NodeAnnotation{{
					Value: testRichAnnotation{
						scopes:  []string{"transformer", "block_0", "mlp"},
						sources: []SourceFrame{{Function: "model.MLP", File: "mlp.go", Line: 77}},
						labels:  map[string]string{"phase": "forward"},
					},
				}},
			},
		},
	}

	tmpDir := t.TempDir()
	outPath := filepath.Join(tmpDir, "gocpu.pb.gz")
	if err := rep.GoCPUPProf().Hierarchy(ScopesThenSource).Save(outPath); err != nil {
		t.Fatalf("GoCPUPProf.Save failed: %+v", err)
	}

	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read gocpu: %v", err)
	}
	rewritten, err := decodePProfGzip(data)
	if err != nil {
		t.Fatalf("decode rewritten profile: %v", err)
	}
	if len(rewritten.Sample) != 1 {
		t.Fatalf("expected 1 sample, got %d", len(rewritten.Sample))
	}
	s := rewritten.Sample[0]
	// Expect leaf=asmLoc, followed by op, model.MLP, scope:mlp, scope:block_0, scope:transformer
	// (workerLoop and runtime.goexit should be stripped).
	if len(s.LocationID) != 6 {
		t.Fatalf("expected 6 frames in rewritten stack, got %d", len(s.LocationID))
	}
	if s.LocationID[0] != asmLoc {
		t.Fatalf("expected leaf frame to remain asmLoc (%d), got %d", asmLoc, s.LocationID[0])
	}

	// Validate with `go tool pprof -tree`.
	if out, err := exec.Command("go", "tool", "pprof", "-tree", outPath).CombinedOutput(); err != nil {
		t.Fatalf("go tool pprof -tree failed: %v\n%s", err, string(out))
	} else {
		txt := string(out)
		for _, want := range []string{"scope:transformer", "model.MLP", "matmul.avx512KernelAsm"} {
			if !strings.Contains(txt, want) {
				t.Errorf("expected %q in go tool pprof -tree output:\n%s", want, txt)
			}
		}
		if strings.Contains(txt, "workerLoop") {
			t.Errorf("expected workerLoop to be stripped:\n%s", txt)
		}
	}
}
