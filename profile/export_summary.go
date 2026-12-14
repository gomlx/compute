// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/support/humanize"
)

// SummaryExporter formats Type 1 aggregated op statistics as a human-readable Markdown table.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type SummaryExporter struct {
	report  *Report
	groupBy SummaryGroupMode
	topN    int
	fusion  FusionAttribution
}

// Summary returns a fluent builder to format Type 1 op statistics as a Markdown table.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (r *Report) Summary() *SummaryExporter {
	return &SummaryExporter{
		report:  r,
		groupBy: GroupByOpType,
		topN:    30,
		fusion:  FusionWeighted,
	}
}

// GroupBy selects how rows are grouped (GroupByOpType, GroupByScope, or GroupBySource).
func (e *SummaryExporter) GroupBy(mode SummaryGroupMode) *SummaryExporter {
	e.groupBy = mode
	return e
}

// TopN limits the number of rows displayed (<= 0 shows all rows). Default is 30.
func (e *SummaryExporter) TopN(n int) *SummaryExporter {
	e.topN = n
	return e
}

// Fusion sets how multi-annotation nodes are attributed when grouping by Scope or Source.
func (e *SummaryExporter) Fusion(policy FusionAttribution) *SummaryExporter {
	e.fusion = policy
	return e
}

// Write renders the Markdown summary table to w.
func (e *SummaryExporter) Write(w io.Writer) error {
	_, err := io.WriteString(w, e.String())
	return err
}

// String renders the Markdown summary table as a string.
func (e *SummaryExporter) String() string {
	if e.report == nil {
		return ""
	}
	r := e.report

	type aggRow struct {
		key         string
		calls       int64
		wallNs      int64
		cpuNs       int64
		outputBytes int64
	}
	byKey := make(map[string]*aggRow, len(r.records))
	addRow := func(key string, calls, wallNs, cpuNs, outBytes int64) {
		row := byKey[key]
		if row == nil {
			row = &aggRow{key: key}
			byKey[key] = row
		}
		row.calls += calls
		row.wallNs += wallNs
		row.cpuNs += cpuNs
		row.outputBytes += outBytes
	}

	var totalWallNs, totalCPUNs, totalBytes, totalCalls int64
	for _, rec := range r.records {
		totalWallNs += rec.WallNs
		totalCPUNs += rec.CPUNs
		totalBytes += rec.OutputBytes
		totalCalls += rec.Calls

		switch e.groupBy {
		case GroupByOpType:
			key := "unknown"
			if rec.Meta != nil {
				if rec.Meta.Label != "" {
					key = rec.Meta.Label
				} else if rec.Meta.OpType != compute.OpTypeInvalid {
					key = rec.Meta.OpType.String()
				}
			}
			addRow(key, rec.Calls, rec.WallNs, rec.CPUNs, rec.OutputBytes)

		case GroupByScope, GroupBySource:
			branches := resolveAttribution(rec.Meta, e.fusion)
			weights := make([]float64, len(branches))
			for i, br := range branches {
				weights[i] = br.weight
			}
			callsSplit := roundSplit(rec.Calls, weights)
			wallSplit := roundSplit(rec.WallNs, weights)
			cpuSplit := roundSplit(rec.CPUNs, weights)
			bytesSplit := roundSplit(rec.OutputBytes, weights)

			for i, br := range branches {
				var key string
				if e.groupBy == GroupByScope {
					if len(br.info.Scopes) > 0 {
						key = strings.Join(br.info.Scopes, "/")
					} else if br.info.Summary != "" {
						key = br.info.Summary
					} else {
						key = "<unannotated>/" + opShortName(rec.Meta)
					}
				} else { // GroupBySource
					if len(br.info.Sources) > 0 {
						key = br.info.Sources[0].String()
					} else if br.info.Summary != "" {
						key = br.info.Summary
					} else {
						key = "<unannotated>/" + opShortName(rec.Meta)
					}
				}
				addRow(key, callsSplit[i], wallSplit[i], cpuSplit[i], bytesSplit[i])
			}
		}
	}

	rows := make([]*aggRow, 0, len(byKey))
	for _, row := range byKey {
		rows = append(rows, row)
	}
	slices.SortFunc(rows, func(a, b *aggRow) int {
		if a.wallNs > b.wallNs {
			return -1
		}
		if a.wallNs < b.wallNs {
			return 1
		}
		return strings.Compare(a.key, b.key)
	})

	colHeader := "OpType"
	switch e.groupBy {
	case GroupByScope:
		colHeader = "Scope"
	case GroupBySource:
		colHeader = "Source"
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "### GoMLX Profile Summary (backend=%s, executions=%d, total_exec=%s)\n\n",
		r.backendName, r.numExecutions, humanize.Duration(time.Duration(r.totalExecNs)))
	fmt.Fprintf(&sb, "| %s | Calls | Wall Time | Wall %% | CPU Time | Output Bytes |\n", colHeader)
	sb.WriteString("| :--- | ---: | ---: | ---: | ---: | ---: |\n")

	limit := len(rows)
	if e.topN > 0 && e.topN < limit {
		limit = e.topN
	}
	for _, row := range rows[:limit] {
		pct := 0.0
		if totalWallNs > 0 {
			pct = 100.0 * float64(row.wallNs) / float64(totalWallNs)
		}
		fmt.Fprintf(&sb, "| `%s` | %d | %s | %.1f%% | %s | %s |\n",
			row.key,
			row.calls,
			humanize.Duration(time.Duration(row.wallNs)),
			pct,
			humanize.Duration(time.Duration(row.cpuNs)),
			humanize.Bytes(row.outputBytes))
	}
	if limit < len(rows) {
		fmt.Fprintf(&sb, "| *(%d more rows omitted)* | | | | | |\n", len(rows)-limit)
	}
	fmt.Fprintf(&sb, "| **Total (Sum of Ops)** | **%d** | **%s** | **100.0%%** | **%s** | **%s** |\n",
		totalCalls,
		humanize.Duration(time.Duration(totalWallNs)),
		humanize.Duration(time.Duration(totalCPUNs)),
		humanize.Bytes(totalBytes))
	return sb.String()
}

func opShortName(meta *NodeMeta) string {
	if meta == nil {
		return "unknown"
	}
	if meta.Label != "" {
		return meta.Label
	}
	if meta.OpType != compute.OpTypeInvalid {
		return meta.OpType.String()
	}
	return "Op"
}
