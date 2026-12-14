// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package backendtest

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
)

func mustNoErr(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
}

type testProfileAnnotation struct {
	scopes  []string
	sources []profile.SourceFrame
	labels  map[string]string
}

func (a testProfileAnnotation) String() string                  { return strings.Join(a.scopes, "/") }
func (a testProfileAnnotation) Scopes() []string                { return a.scopes }
func (a testProfileAnnotation) SourceFrames() []profile.SourceFrame { return a.sources }
func (a testProfileAnnotation) ProfileLabels() map[string]string { return a.labels }

// TestProfiling runs compliance tests for Builder annotations and compute/profile runtime profiling.
func TestProfiling(t *testing.T, b compute.Backend) {
	profCaps := b.Capabilities().Profiling

	t.Run("AnnotationStack", func(t *testing.T) {
		builder := b.Builder("test_annotation_stack")
		if err := builder.PushAnnotation("outer"); err != nil {
			t.Fatalf("PushAnnotation(outer) failed: %+v", err)
		}
		if profCaps.Annotations && builder.CurrentAnnotation() != "outer" {
			t.Fatalf("expected CurrentAnnotation() == \"outer\", got %v", builder.CurrentAnnotation())
		}
		// Nil entry must push and pop 1-to-1.
		if err := builder.PushAnnotation(nil); err != nil {
			t.Fatalf("PushAnnotation(nil) failed: %+v", err)
		}
		if builder.CurrentAnnotation() != nil {
			t.Fatalf("expected CurrentAnnotation() == nil, got %v", builder.CurrentAnnotation())
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatalf("PopAnnotation(nil) failed: %+v", err)
		}
		if profCaps.Annotations && builder.CurrentAnnotation() != "outer" {
			t.Fatalf("expected CurrentAnnotation() restored to \"outer\", got %v", builder.CurrentAnnotation())
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatalf("PopAnnotation(outer) failed: %+v", err)
		}
		if builder.CurrentAnnotation() != nil {
			t.Fatalf("expected empty annotation stack, got %v", builder.CurrentAnnotation())
		}
		if profCaps.Annotations {
			if err := builder.PopAnnotation(); err == nil {
				t.Fatalf("expected error popping empty annotation stack")
			}
		}
	})

	if !profCaps.OpTimers && !profCaps.Timeline {
		t.Skipf("backend %q does not support runtime profiling (OpTimers/Timeline)", b.Name())
	}

	t.Run("Type1_OpsAndTimeline", func(t *testing.T) {
		builder := b.Builder("test_profile_ops")
		fn := builder.Main()

		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 8, 16), nil)
		mustNoErr(t, err)
		w, err := fn.Parameter("w", shapes.Make(dtypes.Float32, 16, 8), nil)
		mustNoErr(t, err)

		annMatmul := testProfileAnnotation{
			scopes:  []string{"model", "block_0", "proj"},
			sources: []profile.SourceFrame{{Function: "test.Block", File: "block.go", Line: 101}},
			labels:  map[string]string{"phase": "forward"},
		}
		annAct := testProfileAnnotation{
			scopes:  []string{"model", "block_0", "act"},
			sources: []profile.SourceFrame{{Function: "test.Block", File: "block.go", Line: 105}},
			labels:  map[string]string{"phase": "forward"},
		}

		mustNoErr(t, builder.PushAnnotation(annMatmul))
		mm, err := fn.DotGeneral(x, []int{1}, nil, w, []int{0}, nil, compute.DotGeneralConfig{})
		mustNoErr(t, err)
		mustNoErr(t, builder.PopAnnotation())

		mustNoErr(t, builder.PushAnnotation(annAct))
		y, err := fn.Add(mm, mm)
		mustNoErr(t, err)
		mustNoErr(t, builder.PopAnnotation())

		mustNoErr(t, fn.Return([]compute.Value{y}, nil))
		exec, err := builder.Compile()
		mustNoErr(t, err)
		defer exec.Finalize()

		xData := make([]float32, 8*16)
		wData := make([]float32, 16*8)
		for i := range xData {
			xData[i] = float32(i%5) * 0.25
		}
		for i := range wData {
			wData[i] = 1.0
		}
		xBuf, err := b.BufferFromFlatData(0, xData, shapes.Make(dtypes.Float32, 8, 16))
		mustNoErr(t, err)
		defer xBuf.Finalize()
		wBuf, err := b.BufferFromFlatData(0, wData, shapes.Make(dtypes.Float32, 16, 8))
		mustNoErr(t, err)
		defer wBuf.Finalize()

		// Warmup run (0 profiling overhead).
		outs, err := exec.Execute([]compute.Buffer{xBuf, wBuf}, nil, 0)
		mustNoErr(t, err)
		for _, o := range outs {
			o.Finalize()
		}

		prof := profile.New(b).
			CollectOps(true).
			MaxExecutions(1)
		if profCaps.Timeline {
			prof.CollectTimeline(profile.TimelineOps)
		}
		if !profCaps.Annotations {
			prof.RequireAnnotations(false)
		}
		mustNoErr(t, prof.Start())
		prof.MarkStep("eval_1")

		outs, err = exec.Execute([]compute.Buffer{xBuf, wBuf}, nil, 0)
		mustNoErr(t, err)
		for _, o := range outs {
			o.Finalize()
		}

		// Second execution should be skipped by MaxExecutions(1).
		outs, err = exec.Execute([]compute.Buffer{xBuf, wBuf}, nil, 0)
		mustNoErr(t, err)
		for _, o := range outs {
			o.Finalize()
		}

		report, err := prof.Stop()
		mustNoErr(t, err)

		if report.NumExecutions() != 1 {
			t.Fatalf("expected 1 recorded execution, got %d", report.NumExecutions())
		}
		if len(report.NodeRecords()) == 0 {
			t.Fatalf("expected at least 1 recorded node, got 0")
		}

		// Summary export (by OpType, Scope, Source).
		sumScope := report.Summary().GroupBy(profile.GroupByScope).String()
		if !strings.Contains(sumScope, "Total (Sum of Ops)") {
			t.Fatalf("unexpected scope summary:\n%s", sumScope)
		}
		if profCaps.Annotations && !strings.Contains(sumScope, "model/block_0") {
			t.Fatalf("expected model/block_0 in scope summary:\n%s", sumScope)
		}

		// OpsPProf export.
		var pprofBuf bytes.Buffer
		mustNoErr(t, report.OpsPProf().Hierarchy(profile.ScopesThenSource).Write(&pprofBuf))
		if pprofBuf.Len() == 0 {
			t.Fatal("OpsPProf produced empty output")
		}

		// ChromeTrace export.
		if profCaps.Timeline {
			var traceBuf bytes.Buffer
			mustNoErr(t, report.ChromeTrace().Gzip(false).Write(&traceBuf))
			var parsed map[string]any
			if err := json.Unmarshal(traceBuf.Bytes(), &parsed); err != nil {
				t.Fatalf("invalid ChromeTrace JSON: %v", err)
			}
			evts, _ := parsed["traceEvents"].([]any)
			if len(evts) < 2 {
				t.Fatalf("expected >= 2 ChromeTrace events, got %d", len(evts))
			}
		}
	})

	if profCaps.GoCPUProfileAnnotationRewrite {
		t.Run("Type2_GoCPUSampling", func(t *testing.T) {
			builder := b.Builder("test_profile_gocpu")
			fn := builder.Main()
			x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 64, 64), nil)
			mustNoErr(t, err)
			ann := testProfileAnnotation{
				scopes:  []string{"cpu_bench", "matmul"},
				sources: []profile.SourceFrame{{Function: "test.CPUBench", File: "bench.go", Line: 42}},
			}
			mustNoErr(t, builder.PushAnnotation(ann))
			y, err := fn.DotGeneral(x, []int{1}, nil, x, []int{0}, nil, compute.DotGeneralConfig{})
			mustNoErr(t, err)
			mustNoErr(t, builder.PopAnnotation())
			mustNoErr(t, fn.Return([]compute.Value{y}, nil))
			exec, err := builder.Compile()
			mustNoErr(t, err)
			defer exec.Finalize()

			xBuf, err := b.BufferFromFlatData(0, make([]float32, 64*64), shapes.Make(dtypes.Float32, 64, 64))
			mustNoErr(t, err)
			defer xBuf.Finalize()

			prof := profile.New(b).CollectOps(true).CollectGoCPU(true)
			mustNoErr(t, prof.Start())
			for range 20 {
				outs, err := exec.Execute([]compute.Buffer{xBuf}, nil, 0)
				mustNoErr(t, err)
				for _, o := range outs {
					o.Finalize()
				}
			}
			report, err := prof.Stop()
			mustNoErr(t, err)
			if !report.HasGoCPUProfile() {
				t.Fatal("expected Go CPU profile bytes to be captured")
			}
			var buf bytes.Buffer
			mustNoErr(t, report.GoCPUPProf().Hierarchy(profile.ScopesThenSource).Write(&buf))
			if buf.Len() == 0 {
				t.Fatal("GoCPUPProf produced empty output")
			}
		})
	}
}
