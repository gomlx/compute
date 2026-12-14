// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/pkg/errors"
)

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

// SummaryGroupMode controls how [SummaryExporter] aggregates rows in the Markdown table.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type SummaryGroupMode int

const (
	// GroupByOpType groups summary rows by compute.OpType (default).
	GroupByOpType SummaryGroupMode = iota

	// GroupByScope groups summary rows by the primary scope path.
	GroupByScope

	// GroupBySource groups summary rows by the primary Go source file:line (function).
	GroupBySource
)

// NodeRecord holds the finalized aggregated measurements for a single compiled node.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type NodeRecord struct {
	NodeID      uint64
	Meta        *NodeMeta
	Calls       int64
	WallNs      int64 // self wall time (excluding nested closure children)
	TotalWallNs int64 // inclusive wall time
	CPUNs       int64 // self CPU time (worker-summed or OS CPU time)
	OutputBytes int64
}

// Report is an immutable snapshot produced by [Profiler.Stop], ready to be exported
// in multiple formats and hierarchies without re-running the computation.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type Report struct {
	backendName     string
	config          SessionConfig
	startTime       time.Time
	duration        time.Duration
	numExecutions   int64
	totalExecNs     int64
	totalExecCPUNs  int64
	nodeMetas       map[uint64]*NodeMeta
	records         []NodeRecord
	timelineEvents  []TimelineEvent
	stringTable     []string
	rawGoCPUProfile []byte
	hasAnnotated    bool
}

// BackendName returns the name of the profiled backend.
func (r *Report) BackendName() string { return r.backendName }

// NumExecutions returns the number of top-level Executable.Execute() calls recorded.
func (r *Report) NumExecutions() int64 { return r.numExecutions }

// Duration returns the wall-clock duration between Start and Stop.
func (r *Report) Duration() time.Duration { return r.duration }

// TotalExecTime returns the summed wall-clock duration of recorded top-level executions.
func (r *Report) TotalExecTime() time.Duration { return time.Duration(r.totalExecNs) }

// NodeRecords returns a slice of finalized per-node aggregated records.
func (r *Report) NodeRecords() []NodeRecord { return r.records }

// HasGoCPUProfile reports whether Type 2 Go sampling CPU data was captured.
func (r *Report) HasGoCPUProfile() bool { return len(r.rawGoCPUProfile) > 0 }

// HasTimeline reports whether Type 1 chronological timeline events were captured.
func (r *Report) HasTimeline() bool { return len(r.timelineEvents) > 0 }

// HasAnnotations reports whether any recorded node carried Builder annotations.
func (r *Report) HasAnnotations() bool { return r.hasAnnotated }

func (r *Report) str(idx uint64) string {
	if int(idx) >= len(r.stringTable) {
		return ""
	}
	return r.stringTable[idx]
}

// attributionBranch is one resolved attribution target for a node under a FusionAttribution policy.
type attributionBranch struct {
	info     AnnotationInfo
	weight   float64
	fusedOps []string
}

// resolveAttribution resolves a node's annotations into one or more weighted branches
// according to policy.
func resolveAttribution(meta *NodeMeta, policy FusionAttribution) []attributionBranch {
	if meta == nil {
		return []attributionBranch{{weight: 1}}
	}

	// Collect absorbed op names for metadata labels.
	var fusedOps []string
	seenFused := make(map[string]bool)
	for _, ann := range meta.Annotations {
		if ann.FromFusedOp != compute.OpTypeInvalid {
			name := ann.FromFusedOp.String()
			if !seenFused[name] {
				seenFused[name] = true
				fusedOps = append(fusedOps, name)
			}
		}
	}

	// Horizontal sibling fusion (e.g. Q+K+V or Gate+Up).
	if len(meta.SiblingAnnotations) > 1 {
		switch policy {
		case FusionFirstOnly:
			info := firstAnnotationInfo(meta.SiblingAnnotations[0])
			return []attributionBranch{{info: info, weight: 1, fusedOps: fusedOps}}
		case FusionCommonScope:
			var scopeSlices [][]string
			var leafNames []string
			var mergedLabels map[string]string
			var firstSources []SourceFrame
			for _, sibAnns := range meta.SiblingAnnotations {
				info := firstAnnotationInfo(sibAnns)
				if len(info.Scopes) > 0 {
					scopeSlices = append(scopeSlices, info.Scopes)
					leafNames = append(leafNames, info.Scopes[len(info.Scopes)-1])
				} else if info.Summary != "" {
					leafNames = append(leafNames, info.Summary)
				}
				if len(firstSources) == 0 && len(info.Sources) > 0 {
					firstSources = info.Sources
				}
				if len(info.Labels) > 0 {
					if mergedLabels == nil {
						mergedLabels = make(map[string]string)
					}
					maps.Copy(mergedLabels, info.Labels)
				}
			}
			prefix := LongestCommonScopePrefix(scopeSlices)
			var scopes []string
			scopes = append(scopes, prefix...)
			if len(leafNames) > 0 {
				// Avoid repeating a suffix if all siblings shared the exact same leaf.
				uniqueLeaves := uniqueStrings(leafNames)
				if len(uniqueLeaves) > 1 {
					scopes = append(scopes, "{"+strings.Join(uniqueLeaves, "+")+"}")
				}
			}
			return []attributionBranch{{
				info: AnnotationInfo{
					Summary: strings.Join(scopes, "/"),
					Scopes:  scopes,
					Sources: firstSources,
					Labels:  mergedLabels,
				},
				weight:   1,
				fusedOps: fusedOps,
			}}
		default: // FusionWeighted
			branches := make([]attributionBranch, 0, len(meta.SiblingAnnotations))
			for i, sibAnns := range meta.SiblingAnnotations {
				info := firstAnnotationInfo(sibAnns)
				w := 1.0
				if i < len(meta.SiblingShapes) && meta.SiblingShapes[i].Ok() && !meta.SiblingShapes[i].IsDynamic() {
					if sz := meta.SiblingShapes[i].Size(); sz > 0 {
						w = float64(sz)
					}
				}
				branches = append(branches, attributionBranch{
					info:     info,
					weight:   w,
					fusedOps: fusedOps,
				})
			}
			return branches
		}
	}

	if len(meta.Annotations) == 0 {
		return []attributionBranch{{weight: 1, fusedOps: fusedOps}}
	}

	// Separate direct annotations from absorbed annotations.
	var direct []NodeAnnotation
	for _, ann := range meta.Annotations {
		if ann.FromFusedOp == compute.OpTypeInvalid {
			direct = append(direct, ann)
		}
	}
	candidates := direct
	if len(candidates) == 0 {
		candidates = meta.Annotations
	}

	switch policy {
	case FusionFirstOnly:
		return []attributionBranch{{
			info:     Inspect(candidates[0].Value),
			weight:   1,
			fusedOps: fusedOps,
		}}
	case FusionCommonScope:
		if len(candidates) == 1 {
			return []attributionBranch{{
				info:     Inspect(candidates[0].Value),
				weight:   1,
				fusedOps: fusedOps,
			}}
		}
		var scopeSlices [][]string
		var leaves []string
		var firstSources []SourceFrame
		var mergedLabels map[string]string
		for _, c := range candidates {
			info := Inspect(c.Value)
			if len(info.Scopes) > 0 {
				scopeSlices = append(scopeSlices, info.Scopes)
				leaves = append(leaves, info.Scopes[len(info.Scopes)-1])
			}
			if len(firstSources) == 0 && len(info.Sources) > 0 {
				firstSources = info.Sources
			}
			if len(info.Labels) > 0 {
				if mergedLabels == nil {
					mergedLabels = make(map[string]string)
				}
				maps.Copy(mergedLabels, info.Labels)
			}
		}
		prefix := LongestCommonScopePrefix(scopeSlices)
		var scopes []string
		scopes = append(scopes, prefix...)
		uniqueLeaves := uniqueStrings(leaves)
		if len(uniqueLeaves) > 1 {
			scopes = append(scopes, "{"+strings.Join(uniqueLeaves, "+")+"}")
		}
		return []attributionBranch{{
			info: AnnotationInfo{
				Summary: strings.Join(scopes, "/"),
				Scopes:  scopes,
				Sources: firstSources,
				Labels:  mergedLabels,
			},
			weight:   1,
			fusedOps: fusedOps,
		}}
	default: // FusionWeighted (equal 1/K across direct CSE annotations)
		branches := make([]attributionBranch, 0, len(candidates))
		for _, c := range candidates {
			branches = append(branches, attributionBranch{
				info:     Inspect(c.Value),
				weight:   1,
				fusedOps: fusedOps,
			})
		}
		return branches
	}
}

func firstAnnotationInfo(anns []NodeAnnotation) AnnotationInfo {
	for _, a := range anns {
		if a.FromFusedOp == compute.OpTypeInvalid {
			return Inspect(a.Value)
		}
	}
	if len(anns) > 0 {
		return Inspect(anns[0].Value)
	}
	return AnnotationInfo{}
}

func uniqueStrings(in []string) []string {
	out := make([]string, 0, len(in))
	for _, s := range in {
		if s != "" && !slices.Contains(out, s) {
			out = append(out, s)
		}
	}
	return out
}

// opDisplayName builds a concise op identifier like "FusedDense([128,64] float32)".
func opDisplayName(meta *NodeMeta) string {
	if meta == nil {
		return "unknown"
	}
	name := meta.Label
	if name == "" {
		if meta.OpType != compute.OpTypeInvalid {
			name = meta.OpType.String()
		} else if meta.ExecName != "" {
			name = meta.ExecName
		} else {
			name = "Op"
		}
	}
	if len(meta.MultiOutputsShapes) > 0 {
		parts := make([]string, len(meta.MultiOutputsShapes))
		for i, s := range meta.MultiOutputsShapes {
			parts[i] = s.String()
		}
		return fmt.Sprintf("%s -> (%s)", name, strings.Join(parts, ", "))
	}
	if meta.Shape.Ok() {
		return fmt.Sprintf("%s -> %s", name, meta.Shape.String())
	}
	return name
}

// saveToFile atomically creates parent dirs and writes via fn.
func saveToFile(path string, fn func(f *os.File) error) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return errors.Wrapf(err, "failed to create directory %q", dir)
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return errors.Wrapf(err, "failed to create profile file %q", path)
	}
	if err := fn(f); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return errors.Wrapf(err, "failed to close profile file %q", path)
	}
	return nil
}
