// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package profile provides experimental runtime profiling, annotation inspection,
// and trace/pprof export for compute.Backend implementations.
//
// EXPERIMENTAL: This package and all of its APIs are experimental and subject to change.
package profile

import (
	"fmt"
	"maps"
	"reflect"
	"strings"

	"github.com/gomlx/compute"
)

// ScopedAnnotation is an optional interface that a Builder annotation value can implement
// to expose a logical hierarchy of scopes (e.g., ["model", "layer_0", "attn"]).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ScopedAnnotation interface {
	Scopes() []string
}

// SourceFrame represents a single Go source-code frame associated with graph construction.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type SourceFrame struct {
	Function string
	File     string
	Line     int
}

// String formats the frame as "file:line (function)" or "file:line".
func (f SourceFrame) String() string {
	if f.Function != "" {
		return fmt.Sprintf("%s:%d (%s)", f.File, f.Line, f.Function)
	}
	return fmt.Sprintf("%s:%d", f.File, f.Line)
}

// SourceAnnotation is an optional interface that a Builder annotation value can implement
// to expose Go source-code coordinates where the operation was constructed.
// Frames should be ordered from innermost (nearest to op creation) to outermost caller,
// or in call-stack order; exporters normalize them cleanly into pprof/ChromeTrace stacks.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type SourceAnnotation interface {
	SourceFrames() []SourceFrame
}

// LabeledAnnotation is an optional interface that a Builder annotation value can implement
// to expose structured key-value metadata (e.g., {"phase": "vjp"}).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type LabeledAnnotation interface {
	ProfileLabels() map[string]string
}

// NodeAnnotation records an opaque annotation attached to a compiled backend node,
// along with optional fusion provenance if inherited from an absorbed operation.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type NodeAnnotation struct {
	// Value is the top-of-stack annotation active when the op was created.
	Value any

	// FromFusedOp is compute.OpTypeInvalid (0) if attached directly; otherwise
	// it records the absorbed operation's OpType when merged during graph fusion.
	FromFusedOp compute.OpType
}

// AnnotationInfo holds normalized metadata extracted from an opaque annotation value
// by [Inspect].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type AnnotationInfo struct {
	// Summary is a concise human-readable label (e.g., "model/layer_0/attn").
	Summary string

	// Scopes is the hierarchical scope path from outermost to innermost.
	Scopes []string

	// Sources contains source-code frames from innermost to outermost.
	Sources []SourceFrame

	// Labels holds optional key-value tags.
	Labels map[string]string
}

// Inspect extracts normalized profiling metadata from an arbitrary annotation value.
// Backends that lower to external IRs (such as StableHLO MLIR locations or ONNX node names)
// can call Inspect(ann) to obtain clean strings without knowing concrete caller types.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func Inspect(ann any) AnnotationInfo {
	var info AnnotationInfo
	if ann == nil {
		return info
	}

	if sa, ok := ann.(ScopedAnnotation); ok {
		raw := sa.Scopes()
		if len(raw) > 0 {
			info.Scopes = make([]string, 0, len(raw))
			for _, s := range raw {
				s = strings.TrimSpace(s)
				if s != "" {
					info.Scopes = append(info.Scopes, s)
				}
			}
		}
	}

	if src, ok := ann.(SourceAnnotation); ok {
		frames := src.SourceFrames()
		if len(frames) > 0 {
			info.Sources = make([]SourceFrame, len(frames))
			copy(info.Sources, frames)
		}
	}

	if la, ok := ann.(LabeledAnnotation); ok {
		raw := la.ProfileLabels()
		if len(raw) > 0 {
			info.Labels = make(map[string]string, len(raw))
			maps.Copy(info.Labels, raw)
		}
	}

	switch v := ann.(type) {
	case string:
		info.Summary = strings.TrimSpace(v)
	case fmt.Stringer:
		info.Summary = strings.TrimSpace(v.String())
	}

	// If no ScopedAnnotation was implemented, derive scopes from slash-separated Summary.
	_, isScoped := ann.(ScopedAnnotation)
	if !isScoped && len(info.Scopes) == 0 && info.Summary != "" {
		parts := strings.Split(info.Summary, "/")
		scopes := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p != "" {
				scopes = append(scopes, p)
			}
		}
		if len(scopes) > 0 {
			info.Scopes = scopes
		}
	}

	// If Summary is still empty, synthesize one from scopes or primary source frame.
	if info.Summary == "" {
		if len(info.Scopes) > 0 {
			info.Summary = strings.Join(info.Scopes, "/")
		} else if len(info.Sources) > 0 {
			info.Summary = info.Sources[0].String()
		}
	}
	return info
}

// sameAnnotationValue checks whether two opaque annotation values are identical
// without panicking on uncomparable Go types (e.g. slices, maps, funcs).
func sameAnnotationValue(a, b any) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	ta, tb := reflect.TypeOf(a), reflect.TypeOf(b)
	if ta != tb {
		return false
	}
	if ta.Comparable() {
		return a == b
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	switch ta.Kind() {
	case reflect.Slice, reflect.Map, reflect.Func:
		return va.Pointer() == vb.Pointer()
	}
	return false
}

// AppendAnnotation appends (ann, fromFused) to existing if ann is non-nil and not
// already present with the same FromFusedOp provenance.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func AppendAnnotation(existing []NodeAnnotation, ann any, fromFused compute.OpType) []NodeAnnotation {
	if ann == nil {
		return existing
	}
	for _, cur := range existing {
		if cur.FromFusedOp == fromFused && sameAnnotationValue(cur.Value, ann) {
			return existing
		}
	}
	return append(existing, NodeAnnotation{
		Value:       ann,
		FromFusedOp: fromFused,
	})
}

// MergeAnnotations merges annotations from an absorbed node into dst.
// If an entry in src already has a non-zero FromFusedOp, it is preserved; otherwise
// absorbedOp is recorded as its FromFusedOp provenance.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func MergeAnnotations(dst, src []NodeAnnotation, absorbedOp compute.OpType) []NodeAnnotation {
	for _, entry := range src {
		fused := entry.FromFusedOp
		if fused == compute.OpTypeInvalid {
			fused = absorbedOp
		}
		dst = AppendAnnotation(dst, entry.Value, fused)
	}
	return dst
}

// LongestCommonScopePrefix returns the longest common prefix across a set of scope paths.
func LongestCommonScopePrefix(scopeSlices [][]string) []string {
	if len(scopeSlices) == 0 {
		return nil
	}
	prefix := scopeSlices[0]
	for _, s := range scopeSlices[1:] {
		limit := min(len(prefix), len(s))
		i := 0
		for i < limit && prefix[i] == s[i] {
			i++
		}
		prefix = prefix[:i]
		if len(prefix) == 0 {
			return nil
		}
	}
	out := make([]string, len(prefix))
	copy(out, prefix)
	return out
}
