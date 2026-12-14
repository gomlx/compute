// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"strings"

	"github.com/gomlx/compute"
	"github.com/pkg/errors"
)

// ChromeTraceExporter exports Type 1 chronological timeline events in Chrome Trace Event
// Format (JSON, optionally gzipped), directly viewable in https://ui.perfetto.dev/ or
// chrome://tracing.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ChromeTraceExporter struct {
	report                 *Report
	withMemoryCounter      bool
	withConcurrencyCounter bool
	gzipEnabled            bool
	gzipSet                bool
}

// ChromeTrace returns a fluent builder to export chronological traces for Perfetto / Chrome Tracing.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (r *Report) ChromeTrace() *ChromeTraceExporter {
	return &ChromeTraceExporter{
		report:                 r,
		withMemoryCounter:      true,
		withConcurrencyCounter: true,
	}
}

// WithMemoryCounter enables or disables live temporary buffer RAM counter tracks (default true).
func (e *ChromeTraceExporter) WithMemoryCounter(enabled bool) *ChromeTraceExporter {
	e.withMemoryCounter = enabled
	return e
}

// WithConcurrencyCounter enables or disables active worker concurrency counter tracks (default true).
func (e *ChromeTraceExporter) WithConcurrencyCounter(enabled bool) *ChromeTraceExporter {
	e.withConcurrencyCounter = enabled
	return e
}

// Gzip enables or disables gzip compression of the output JSON.
// When calling Save(path), Gzip defaults to true if path ends with ".gz".
func (e *ChromeTraceExporter) Gzip(enabled bool) *ChromeTraceExporter {
	e.gzipEnabled = enabled
	e.gzipSet = true
	return e
}

// Write serializes the Chrome Trace JSON (optionally gzipped) to w.
func (e *ChromeTraceExporter) Write(w io.Writer) error {
	if e.report == nil {
		return errors.New("profile.ChromeTraceExporter: report is nil")
	}
	var dst io.Writer = w
	var gz *gzip.Writer
	if e.gzipEnabled {
		gz = gzip.NewWriter(w)
		dst = gz
	}
	bw := bufio.NewWriterSize(dst, 64*1024)
	if err := e.writeJSON(bw); err != nil {
		if gz != nil {
			_ = gz.Close()
		}
		return err
	}
	if err := bw.Flush(); err != nil {
		if gz != nil {
			_ = gz.Close()
		}
		return errors.Wrap(err, "failed to flush ChromeTrace buffer")
	}
	if gz != nil {
		if err := gz.Close(); err != nil {
			return errors.Wrap(err, "failed to close ChromeTrace gzip stream")
		}
	}
	return nil
}

// Save writes the Chrome Trace file to path (automatically enabling gzip if path ends with ".gz"
// unless Gzip() was explicitly configured).
func (e *ChromeTraceExporter) Save(path string) error {
	if !e.gzipSet && strings.HasSuffix(strings.ToLower(path), ".gz") {
		e.gzipEnabled = true
	}
	return saveToFile(path, func(f *os.File) error {
		return e.Write(f)
	})
}

type chromeEvent struct {
	Name  string         `json:"name"`
	Cat   string         `json:"cat,omitempty"`
	Ph    string         `json:"ph"`
	Ts    float64        `json:"ts"`
	Dur   float64        `json:"dur,omitempty"`
	Pid   int            `json:"pid"`
	Tid   int32          `json:"tid"`
	Scope string         `json:"s,omitempty"`
	Args  map[string]any `json:"args,omitempty"`
}

func (e *ChromeTraceExporter) writeJSON(w *bufio.Writer) error {
	r := e.report

	if _, err := w.WriteString(`{"displayTimeUnit":"ns","otherData":{"backend":`); err != nil {
		return err
	}
	bName, _ := json.Marshal(r.backendName)
	if _, err := w.Write(bName); err != nil {
		return err
	}
	if _, err := w.WriteString(`},"traceEvents":[`); err != nil {
		return err
	}

	first := true
	writeEv := func(ev chromeEvent) error {
		if !first {
			if err := w.WriteByte(','); err != nil {
				return err
			}
		}
		first = false
		data, err := json.Marshal(ev)
		if err != nil {
			return err
		}
		_, err = w.Write(data)
		return err
	}

	// Process metadata event.
	if err := writeEv(chromeEvent{
		Name: "process_name",
		Ph:   "M",
		Pid:  1,
		Args: map[string]any{"name": "GoMLX (" + r.backendName + ")"},
	}); err != nil {
		return err
	}

	// Track which thread IDs we saw so we can name and order them cleanly.
	namedTracks := make(map[int32]bool)
	ensureTrackName := func(tid int32, label string) error {
		if namedTracks[tid] {
			return nil
		}
		namedTracks[tid] = true
		if err := writeEv(chromeEvent{
			Name: "thread_name",
			Ph:   "M",
			Pid:  1,
			Tid:  tid,
			Args: map[string]any{"name": label},
		}); err != nil {
			return err
		}
		return writeEv(chromeEvent{
			Name: "thread_sort_index",
			Ph:   "M",
			Pid:  1,
			Tid:  tid,
			Args: map[string]any{"sort_index": tid},
		})
	}

	// Cache inspected NodeMeta args per NodeID.
	type cachedMeta struct {
		title string
		cat   string
		args  map[string]any
	}
	metaCache := make(map[uint64]cachedMeta, len(r.nodeMetas))
	getMeta := func(nodeID uint64) cachedMeta {
		if cm, ok := metaCache[nodeID]; ok {
			return cm
		}
		meta := r.nodeMetas[nodeID]
		cm := buildChromeNodeMeta(meta)
		metaCache[nodeID] = cm
		return cm
	}

	// Anchor timestamps to the earliest recorded event so Perfetto opens at t=0
	// without leading empty space from paused warm-up steps.
	var baseNs int64
	if len(r.timelineEvents) > 0 {
		baseNs = r.timelineEvents[0].StartNs
		for _, ev := range r.timelineEvents[1:] {
			if ev.StartNs < baseNs {
				baseNs = ev.StartNs
			}
		}
	}

	for _, ev := range r.timelineEvents {
		tsUs := float64(ev.StartNs-baseNs) / 1000.0
		durUs := float64(ev.DurationNs) / 1000.0

		switch ev.Kind {
		case EventExec:
			if err := ensureTrackName(0, "Executions"); err != nil {
				return err
			}
			execName := r.str(ev.NodeID)
			if execName == "" {
				execName = "Execute"
			}
			args := map[string]any{}
			if ev.Value > 0 {
				args["os_cpu_us"] = float64(ev.Value) / 1000.0
			}
			if step := r.str(uint64(ev.StepIdx)); step != "" {
				args["step"] = step
			}
			if err := writeEv(chromeEvent{
				Name: "Execute: " + execName,
				Cat:  "execution",
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  0,
				Args: args,
			}); err != nil {
				return err
			}

		case EventOp:
			tid := ev.TrackID
			if tid == 0 {
				tid = 1
			}
			trackLabel := fmt.Sprintf("Executor %d", tid)
			if tid == 1 {
				trackLabel = "Main Executor"
			}
			if err := ensureTrackName(tid, trackLabel); err != nil {
				return err
			}
			cm := getMeta(ev.NodeID)
			args := cm.args
			step := r.str(uint64(ev.StepIdx))
			if ev.Value > 0 || step != "" {
				args = maps.Clone(cm.args)
				if ev.Value > 0 {
					args["output_bytes"] = ev.Value
				}
				if step != "" {
					args["step"] = step
				}
			}
			if err := writeEv(chromeEvent{
				Name: cm.title,
				Cat:  cm.cat,
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  tid,
				Args: args,
			}); err != nil {
				return err
			}

		case EventIntraOp:
			tid := 1000 + ev.TrackID
			if err := ensureTrackName(tid, fmt.Sprintf("Worker %d", ev.TrackID)); err != nil {
				return err
			}
			cm := getMeta(ev.NodeID)
			if err := writeEv(chromeEvent{
				Name: cm.title + " [chunk]",
				Cat:  "intra_op",
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  tid,
				Args: cm.args,
			}); err != nil {
				return err
			}

		case EventMemoryCounter:
			if !e.withMemoryCounter {
				continue
			}
			if err := writeEv(chromeEvent{
				Name: "Live Temp Memory (Bytes)",
				Cat:  "memory",
				Ph:   "C",
				Ts:   tsUs,
				Pid:  1,
				Args: map[string]any{"bytes": ev.Value},
			}); err != nil {
				return err
			}

		case EventConcurrencyCounter:
			if !e.withConcurrencyCounter {
				continue
			}
			if err := writeEv(chromeEvent{
				Name: "Active Workers",
				Cat:  "concurrency",
				Ph:   "C",
				Ts:   tsUs,
				Pid:  1,
				Args: map[string]any{"workers": ev.Value},
			}); err != nil {
				return err
			}

		case EventStepMarker:
			step := r.str(ev.NodeID)
			if step == "" {
				continue
			}
			if err := writeEv(chromeEvent{
				Name:  "step: " + step,
				Cat:   "step",
				Ph:    "i",
				Ts:    tsUs,
				Pid:   1,
				Scope: "g",
			}); err != nil {
				return err
			}

		case EventHost:
			tid := ev.TrackID
			var trackLabel string
			switch {
			case tid <= 0:
				tid = HostTrackID
				trackLabel = "GoMLX Host"
			case tid == 1:
				trackLabel = "Main Executor"
			default:
				trackLabel = fmt.Sprintf("Executor %d", tid)
			}
			if err := ensureTrackName(tid, trackLabel); err != nil {
				return err
			}
			name := r.str(ev.NodeID)
			cat := r.str(uint64(ev.Value))
			if cat == "" {
				cat = "host"
			}
			var args map[string]any
			if step := r.str(uint64(ev.StepIdx)); step != "" {
				args = map[string]any{"step": step}
			}
			if err := writeEv(chromeEvent{
				Name: name,
				Cat:  cat,
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  tid,
				Args: args,
			}); err != nil {
				return err
			}
		}
	}

	_, err := w.WriteString("]}\n")
	return err
}

func buildChromeNodeMeta(meta *NodeMeta) struct {
	title string
	cat   string
	args  map[string]any
} {
	res := struct {
		title string
		cat   string
		args  map[string]any
	}{
		title: "Op",
		cat:   "op",
		args:  make(map[string]any, 6),
	}
	if meta == nil {
		return res
	}
	opName := meta.Label
	if opName == "" {
		if meta.OpType != compute.OpTypeInvalid {
			opName = meta.OpType.String()
		} else {
			opName = "Op"
		}
	}
	res.cat = opName
	res.args["op_type"] = opName
	if meta.ExecName != "" {
		res.args["exec"] = meta.ExecName
	}
	if len(meta.MultiOutputsShapes) > 0 {
		shapesStr := make([]string, len(meta.MultiOutputsShapes))
		for i, s := range meta.MultiOutputsShapes {
			shapesStr[i] = s.String()
		}
		res.args["shapes"] = shapesStr
	} else if meta.Shape.Ok() {
		res.args["shape"] = meta.Shape.String()
	}

	var annSummaries []string
	var scopesList []string
	var sourcesList []string
	var fusedOps []string
	labels := make(map[string]string)

	for _, a := range meta.Annotations {
		if a.FromFusedOp != compute.OpTypeInvalid {
			fusedOps = append(fusedOps, a.FromFusedOp.String())
		}
		info := Inspect(a.Value)
		if info.Summary != "" {
			annSummaries = append(annSummaries, info.Summary)
		}
		if len(info.Scopes) > 0 && len(scopesList) == 0 {
			scopesList = info.Scopes
		}
		for _, sf := range info.Sources {
			sourcesList = append(sourcesList, sf.String())
		}
		maps.Copy(labels, info.Labels)
	}
	if len(meta.SiblingAnnotations) > 0 && len(annSummaries) == 0 {
		for _, sib := range meta.SiblingAnnotations {
			info := firstAnnotationInfo(sib)
			if info.Summary != "" {
				annSummaries = append(annSummaries, info.Summary)
			}
			for _, sf := range info.Sources {
				sourcesList = append(sourcesList, sf.String())
			}
			maps.Copy(labels, info.Labels)
		}
	}

	annSummaries = uniqueStrings(annSummaries)
	sourcesList = uniqueStrings(sourcesList)
	fusedOps = uniqueStrings(fusedOps)

	if len(scopesList) > 0 {
		res.title = fmt.Sprintf("%s (%s)", opName, strings.Join(scopesList, "/"))
		res.cat = scopesList[0]
		res.args["scopes"] = scopesList
	} else if len(annSummaries) > 0 {
		res.title = fmt.Sprintf("%s (%s)", opName, annSummaries[0])
	} else {
		res.title = opName
	}
	if len(annSummaries) > 0 {
		res.args["annotations"] = annSummaries
	}
	if len(sourcesList) > 0 {
		res.args["sources"] = sourcesList
	}
	if len(labels) > 0 {
		res.args["labels"] = labels
	}
	if len(fusedOps) > 0 {
		res.args["fused_ops"] = fusedOps
	}
	return res
}
