// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
)

type richTestAnn struct {
	scopes  []string
	sources []profile.SourceFrame
	labels  map[string]string
}

func (a richTestAnn) String() string                      { return strings.Join(a.scopes, "/") }
func (a richTestAnn) Scopes() []string                    { return a.scopes }
func (a richTestAnn) SourceFrames() []profile.SourceFrame { return a.sources }
func (a richTestAnn) ProfileLabels() map[string]string    { return a.labels }

func TestGoBackendProfilingAdvanced(t *testing.T) {
	b, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	defer b.Finalize()

	t.Run("RequireAnnotationsFailFast", func(t *testing.T) {
		builder := b.Builder("unannotated")
		fn := builder.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 4), nil)
		if err != nil {
			t.Fatalf("Parameter: %+v", err)
		}
		y, err := fn.Add(x, x)
		if err != nil {
			t.Fatalf("Add: %+v", err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatalf("Return: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		prof := profile.New(b).CollectOps(true)
		if err := prof.Start(); err == nil || !strings.Contains(err.Error(), "GOMLX_ANNOTATIONS=1") {
			t.Fatalf("expected missing annotations error, got: %v", err)
		}
	})

	t.Run("SiblingFusionAndCSEAndIntraOp", func(t *testing.T) {
		builder := b.Builder("sibling_fusion_cse")
		fn := builder.Main()

		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 8, 32), nil)
		if err != nil {
			t.Fatalf("Parameter x: %+v", err)
		}
		wq, err := fn.Parameter("wq", shapes.Make(dtypes.Float32, 32, 32), nil)
		if err != nil {
			t.Fatalf("Parameter wq: %+v", err)
		}
		wk, err := fn.Parameter("wk", shapes.Make(dtypes.Float32, 32, 16), nil)
		if err != nil {
			t.Fatalf("Parameter wk: %+v", err)
		}

		// CSE: two identical Adds under different scopes should preserve both annotations!
		if err := builder.PushAnnotation(richTestAnn{scopes: []string{"cse", "site_a"}}); err != nil {
			t.Fatal(err)
		}
		x2a, err := fn.Add(x, x)
		if err != nil {
			t.Fatal(err)
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatal(err)
		}

		if err := builder.PushAnnotation(richTestAnn{scopes: []string{"cse", "site_b"}}); err != nil {
			t.Fatal(err)
		}
		x2b, err := fn.Add(x, x)
		if err != nil {
			t.Fatal(err)
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatal(err)
		}
		_ = x2b

		// Horizontal sibling FusedDense fusion (q_proj + k_proj sharing x2a).
		if err := builder.PushAnnotation(richTestAnn{
			scopes:  []string{"attn", "q_proj"},
			sources: []profile.SourceFrame{{Function: "attn.Forward", File: "attn.go", Line: 10}},
		}); err != nil {
			t.Fatal(err)
		}
		q, err := fn.FusedDense(x2a, wq, nil, compute.DenseConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatal(err)
		}

		if err := builder.PushAnnotation(richTestAnn{
			scopes:  []string{"attn", "k_proj"},
			sources: []profile.SourceFrame{{Function: "attn.Forward", File: "attn.go", Line: 11}},
		}); err != nil {
			t.Fatal(err)
		}
		k, err := fn.FusedDense(x2a, wk, nil, compute.DenseConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if err := builder.PopAnnotation(); err != nil {
			t.Fatal(err)
		}

		if err := fn.Return([]compute.Value{q, k}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile: %+v", err)
		}
		defer exec.Finalize()

		xBuf, _ := b.BufferFromFlatData(0, make([]float32, 8*32), shapes.Make(dtypes.Float32, 8, 32))
		wqBuf, _ := b.BufferFromFlatData(0, make([]float32, 32*32), shapes.Make(dtypes.Float32, 32, 32))
		wkBuf, _ := b.BufferFromFlatData(0, make([]float32, 32*16), shapes.Make(dtypes.Float32, 32, 16))
		defer xBuf.Finalize()
		defer wqBuf.Finalize()
		defer wkBuf.Finalize()

		prof := profile.New(b).
			CollectOps(true).
			CollectTimeline(profile.TimelineIntraOp).
			SkipWarmup(1).
			MaxExecutions(1)
		if err := prof.Start(); err != nil {
			t.Fatalf("prof.Start: %+v", err)
		}

		for range 2 {
			outs, err := exec.Execute([]compute.Buffer{xBuf, wqBuf, wkBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			for _, o := range outs {
				o.Finalize()
			}
		}

		report, err := prof.Stop()
		if err != nil {
			t.Fatalf("prof.Stop: %+v", err)
		}

		scopeSum := report.Summary().GroupBy(profile.GroupByScope).String()
		for _, want := range []string{"cse/site_a", "cse/site_b", "attn/q_proj", "attn/k_proj"} {
			if !strings.Contains(scopeSum, want) {
				t.Errorf("expected %q in scope summary:\n%s", want, scopeSum)
			}
		}

		commonScopeSum := report.Summary().GroupBy(profile.GroupByScope).Fusion(profile.FusionCommonScope).String()
		if !strings.Contains(commonScopeSum, "attn/{q_proj+k_proj}") && !strings.Contains(commonScopeSum, "attn/q_proj") {
			t.Errorf("expected fused common scope or sibling scopes in summary:\n%s", commonScopeSum)
		}

		var traceBuf bytes.Buffer
		if err := report.ChromeTrace().Gzip(false).Write(&traceBuf); err != nil {
			t.Fatalf("ChromeTrace: %+v", err)
		}
		if !strings.Contains(traceBuf.String(), "Live Temp Memory") {
			t.Errorf("expected memory counter in ChromeTrace")
		}
	})
}
