// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"io"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/gomlx/compute/support/xslices"
	"github.com/pkg/errors"
)

// OpsPProfExporter exports Type 1 deterministic op-timer data as a standard pprof (.pb.gz) file.
// Sample columns included: calls (count), wall (nanoseconds, default), cpu (nanoseconds),
// output_bytes (bytes).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type OpsPProfExporter struct {
	report    *Report
	hierarchy HierarchyOrder
	fusion    FusionAttribution
}

// OpsPProf returns a fluent builder to export Type 1 op timing statistics as pprof (.pb.gz).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (r *Report) OpsPProf() *OpsPProfExporter {
	return &OpsPProfExporter{
		report:    r,
		hierarchy: ScopesThenSource,
		fusion:    FusionWeighted,
	}
}

// Hierarchy sets how ScopedAnnotation and SourceAnnotation frames are ordered.
func (e *OpsPProfExporter) Hierarchy(order HierarchyOrder) *OpsPProfExporter {
	e.hierarchy = order
	return e
}

// Fusion sets how multi-annotation (fused or CSE-deduplicated) ops distribute cost.
func (e *OpsPProfExporter) Fusion(policy FusionAttribution) *OpsPProfExporter {
	e.fusion = policy
	return e
}

// Write encodes and writes the gzipped pprof profile to w.
func (e *OpsPProfExporter) Write(w io.Writer) error {
	if e.report == nil {
		return errors.New("profile.OpsPProfExporter: report is nil")
	}
	prof := e.buildProfile()
	return prof.writeGzip(w)
}

// Save writes the gzipped pprof profile to path.
func (e *OpsPProfExporter) Save(path string) error {
	return saveToFile(path, func(f *os.File) error {
		return e.Write(f)
	})
}

type frameKey struct {
	name string
	file string
	line int64
}

type pprofFrameBuilder struct {
	prof      *pprofProfile
	nextFnID  uint64
	nextLocID uint64
	fnCache   map[frameKey]uint64
	locCache  map[frameKey]uint64
}

func newPProfFrameBuilder(prof *pprofProfile) *pprofFrameBuilder {
	var maxFn, maxLoc uint64
	for _, fn := range prof.Function {
		if fn.ID > maxFn {
			maxFn = fn.ID
		}
	}
	for _, loc := range prof.Location {
		if loc.ID > maxLoc {
			maxLoc = loc.ID
		}
	}
	return &pprofFrameBuilder{
		prof:      prof,
		nextFnID:  maxFn + 1,
		nextLocID: maxLoc + 1,
		fnCache:   make(map[frameKey]uint64, 128),
		locCache:  make(map[frameKey]uint64, 128),
	}
}

func (b *pprofFrameBuilder) locationID(name, file string, line int64) uint64 {
	key := frameKey{name: name, file: file, line: line}
	if id, ok := b.locCache[key]; ok {
		return id
	}
	fnKey := frameKey{name: name, file: file}
	fnID, ok := b.fnCache[fnKey]
	if !ok {
		fnID = b.nextFnID
		b.nextFnID++
		nameIdx := b.prof.internString(name)
		fileIdx := b.prof.internString(file)
		b.prof.Function = append(b.prof.Function, &pprofFunction{
			ID:         fnID,
			Name:       nameIdx,
			SystemName: nameIdx,
			Filename:   fileIdx,
			StartLine:  line,
		})
		b.fnCache[fnKey] = fnID
	}
	locID := b.nextLocID
	b.nextLocID++
	b.prof.Location = append(b.prof.Location, &pprofLocation{
		ID: locID,
		Line: []pprofLine{{
			FunctionID: fnID,
			Line:       line,
		}},
	})
	b.locCache[key] = locID
	return locID
}

// buildAnnotationLocations returns location IDs ordered from LEAF-most to ROOT-most
// for the given AnnotationInfo and HierarchyOrder (excluding the op/kernel frame itself).
func (b *pprofFrameBuilder) buildAnnotationLocations(info AnnotationInfo, order HierarchyOrder) []uint64 {
	// Root-to-leaf scopes: info.Scopes[0] is outermost, info.Scopes[len-1] is innermost.
	// Leaf-to-root scopes: reverse of info.Scopes.
	var scopeLocs []uint64
	if order != SourceOnly && len(info.Scopes) > 0 {
		scopeLocs = make([]uint64, 0, len(info.Scopes))
		for i := len(info.Scopes) - 1; i >= 0; i-- {
			scopeLocs = append(scopeLocs, b.locationID("scope:"+info.Scopes[i], "", 0))
		}
	}

	// SourceFrames are ordered innermost (index 0) to outermost (index len-1),
	// which is already leaf-to-root order!
	var sourceLocs []uint64
	if order != ScopesOnly && len(info.Sources) > 0 {
		sourceLocs = make([]uint64, 0, len(info.Sources))
		for _, sf := range info.Sources {
			fnName := sf.Function
			if fnName == "" {
				fnName = sf.File
			}
			sourceLocs = append(sourceLocs, b.locationID(fnName, sf.File, int64(sf.Line)))
		}
	}

	var locs []uint64
	switch order {
	case ScopesThenSource:
		// Root-to-leaf: [Scopes...] -> [Source...] -> [Op]
		// Leaf-to-root: [Source...] then [Scopes...]
		locs = append(locs, sourceLocs...)
		locs = append(locs, scopeLocs...)
	case SourceThenScopes:
		// Root-to-leaf: [Source...] -> [Scopes...] -> [Op]
		// Leaf-to-root: [Scopes...] then [Source...]
		locs = append(locs, scopeLocs...)
		locs = append(locs, sourceLocs...)
	case ScopesOnly:
		locs = append(locs, scopeLocs...)
	case SourceOnly:
		locs = append(locs, sourceLocs...)
	}
	return locs
}

func (e *OpsPProfExporter) buildProfile() *pprofProfile {
	r := e.report
	prof := newPProfProfile()
	prof.TimeNanos = r.startTime.UnixNano()
	prof.DurationNanos = r.duration.Nanoseconds()

	// Sample types: calls, wall (default), cpu, output_bytes.
	prof.SampleType = []*pprofValueType{
		{Type: prof.internString("calls"), Unit: prof.internString("count")},
		{Type: prof.internString("wall"), Unit: prof.internString("nanoseconds")},
		{Type: prof.internString("cpu"), Unit: prof.internString("nanoseconds")},
		{Type: prof.internString("output_bytes"), Unit: prof.internString("bytes")},
	}
	prof.DefaultSampleType = prof.internString("wall")
	prof.PeriodType = &pprofValueType{
		Type: prof.internString("wall"),
		Unit: prof.internString("nanoseconds"),
	}
	prof.Period = 1
	prof.Comment = append(prof.Comment, prof.internString("backend="+r.backendName))

	fb := newPProfFrameBuilder(prof)

	for _, rec := range r.records {
		branches := resolveAttribution(rec.Meta, e.fusion)
		weights := make([]float64, len(branches))
		for i, br := range branches {
			weights[i] = br.weight
		}
		callsSplit := roundSplit(rec.Calls, weights)
		wallSplit := roundSplit(rec.WallNs, weights)
		cpuSplit := roundSplit(rec.CPUNs, weights)
		bytesSplit := roundSplit(rec.OutputBytes, weights)

		opName := opDisplayName(rec.Meta)
		opLocID := fb.locationID(opName, "", 0)

		for i, br := range branches {
			locs := make([]uint64, 0, 8)
			locs = append(locs, opLocID)
			locs = append(locs, fb.buildAnnotationLocations(br.info, e.hierarchy)...)
			if rec.Meta != nil && rec.Meta.ExecName != "" && len(locs) == 1 {
				// Unannotated op: group under ExecName as root frame.
				locs = append(locs, fb.locationID("exec:"+rec.Meta.ExecName, "", 0))
			}

			var labels []*pprofLabel
			if rec.Meta != nil && rec.Meta.OpType != 0 {
				labels = append(labels, &pprofLabel{
					Key: prof.internString("op_type"),
					Str: prof.internString(rec.Meta.OpType.String()),
				})
			}
			if len(br.fusedOps) > 0 {
				labels = append(labels, &pprofLabel{
					Key: prof.internString("fused_ops"),
					Str: prof.internString(strings.Join(br.fusedOps, ",")),
				})
			}
			for _, k := range xslices.SortedKeys(br.info.Labels) {
				labels = append(labels, &pprofLabel{
					Key: prof.internString(k),
					Str: prof.internString(br.info.Labels[k]),
				})
			}

			prof.Sample = append(prof.Sample, &pprofSample{
				LocationID: locs,
				Value:      []int64{callsSplit[i], wallSplit[i], cpuSplit[i], bytesSplit[i]},
				Label:      labels,
			})
		}
	}

	return prof
}

// GoCPUPProfExporter exports Type 2 Go 100 Hz sampling CPU profiles with resolved
// Builder annotations spliced above the sampled Go and assembly kernel call stacks.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type GoCPUPProfExporter struct {
	report              *Report
	hierarchy           HierarchyOrder
	fusion              FusionAttribution
	keepSchedulerFrames bool
}

// GoCPUPProf returns a fluent builder to export Type 2 rewritten Go CPU profiles (.pb.gz).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (r *Report) GoCPUPProf() *GoCPUPProfExporter {
	return &GoCPUPProfExporter{
		report:    r,
		hierarchy: ScopesThenSource,
		fusion:    FusionWeighted,
	}
}

// Hierarchy sets how ScopedAnnotation and SourceAnnotation frames are ordered above sampled frames.
func (e *GoCPUPProfExporter) Hierarchy(order HierarchyOrder) *GoCPUPProfExporter {
	e.hierarchy = order
	return e
}

// Fusion sets how multi-annotation (fused or CSE-deduplicated) nodes distribute samples.
func (e *GoCPUPProfExporter) Fusion(policy FusionAttribution) *GoCPUPProfExporter {
	e.fusion = policy
	return e
}

// KeepSchedulerFrames controls whether bottom-of-stack worker pool boilerplate frames
// (such as runtime.goexit and scheduler.(*Scheduler).workerLoop) are retained (default false).
func (e *GoCPUPProfExporter) KeepSchedulerFrames(keep bool) *GoCPUPProfExporter {
	e.keepSchedulerFrames = keep
	return e
}

// Write rewrites and writes the gzipped Go CPU pprof profile to w.
func (e *GoCPUPProfExporter) Write(w io.Writer) error {
	if e.report == nil {
		return errors.New("profile.GoCPUPProfExporter: report is nil")
	}
	if len(e.report.rawGoCPUProfile) == 0 {
		return errors.New("profile.GoCPUPProfExporter: no Go CPU profile was collected (enable CollectGoCPU(true))")
	}
	prof, err := e.rewriteProfile()
	if err != nil {
		return err
	}
	return prof.writeGzip(w)
}

// Save rewrites and writes the gzipped Go CPU pprof profile to path.
func (e *GoCPUPProfExporter) Save(path string) error {
	return saveToFile(path, func(f *os.File) error {
		return e.Write(f)
	})
}

func (e *GoCPUPProfExporter) rewriteProfile() (*pprofProfile, error) {
	prof, err := decodePProfGzip(e.report.rawGoCPUProfile)
	if err != nil {
		return nil, errors.WithMessage(err, "failed to decode raw Go CPU profile")
	}

	// Build fast lookup tables for existing functions and locations so we can strip
	// scheduler boilerplate from bottom of stacks.
	fnByID := make(map[uint64]*pprofFunction, len(prof.Function))
	for _, fn := range prof.Function {
		fnByID[fn.ID] = fn
	}
	locByID := make(map[uint64]*pprofLocation, len(prof.Location))
	for _, loc := range prof.Location {
		locByID[loc.ID] = loc
	}

	isBoilerplateLoc := func(locID uint64) bool {
		loc := locByID[locID]
		if loc == nil || len(loc.Line) == 0 {
			return false
		}
		fn := fnByID[loc.Line[len(loc.Line)-1].FunctionID]
		if fn == nil {
			return false
		}
		name := prof.str(fn.Name)
		return name == "runtime.goexit" ||
			strings.Contains(name, "scheduler.(*Scheduler).workerLoop") ||
			strings.Contains(name, "scheduler.(*Scheduler).interOpWorkerLoop") ||
			strings.Contains(name, "scheduler.(*Scheduler).fanOut") ||
			strings.Contains(name, "gobackend.(*FunctionExecutable).runExecutor") ||
			strings.Contains(name, "gobackend.(*FunctionExecutable).executeNode") ||
			strings.Contains(name, "gobackend.(*FunctionExecutable).executeSequentially") ||
			strings.Contains(name, "gobackend.(*FunctionExecutable).executeParallel")
	}

	fb := newPProfFrameBuilder(prof)
	newSamples := make([]*pprofSample, 0, len(prof.Sample))

	for _, sample := range prof.Sample {
		var nodeID uint64
		var keptLabels []*pprofLabel
		for _, lbl := range sample.Label {
			if prof.str(lbl.Key) == "gomlx_id" {
				if parsed, parseErr := strconv.ParseUint(prof.str(lbl.Str), 10, 64); parseErr == nil {
					nodeID = parsed
				}
				continue // Strip internal pointer label from exported profile.
			}
			keptLabels = append(keptLabels, lbl)
		}

		if nodeID == 0 {
			// Non-backend host sample (data loading, tokenization, GC): keep intact.
			newSamples = append(newSamples, sample)
			continue
		}

		meta := e.report.nodeMetas[nodeID]
		if meta == nil {
			sample.Label = keptLabels
			newSamples = append(newSamples, sample)
			continue
		}

		// Optionally trim bottom-of-stack (outermost) worker/scheduler boilerplate frames.
		baseLocs := slices.Clone(sample.LocationID)
		if !e.keepSchedulerFrames && len(baseLocs) > 1 {
			end := len(baseLocs)
			for end > 1 && isBoilerplateLoc(baseLocs[end-1]) {
				end--
			}
			baseLocs = baseLocs[:end]
		}

		opLocID := fb.locationID(opDisplayName(meta), "", 0)
		branches := resolveAttribution(meta, e.fusion)
		weights := make([]float64, len(branches))
		for i, br := range branches {
			weights[i] = br.weight
		}

		// Split each sample value column across branches.
		splitCols := make([][]int64, len(sample.Value))
		for colIdx, val := range sample.Value {
			splitCols[colIdx] = roundSplit(val, weights)
		}

		for i, br := range branches {
			vals := make([]int64, len(sample.Value))
			nonZero := false
			for colIdx := range sample.Value {
				vals[colIdx] = splitCols[colIdx][i]
				if vals[colIdx] != 0 {
					nonZero = true
				}
			}
			if !nonZero && len(branches) > 1 {
				continue
			}

			// Splice annotation frames ABOVE sampled Go/assembly frames (append to leaf-to-root slice).
			locs := make([]uint64, 0, len(baseLocs)+8)
			locs = append(locs, baseLocs...)
			locs = append(locs, opLocID)
			locs = append(locs, fb.buildAnnotationLocations(br.info, e.hierarchy)...)

			labels := slices.Clone(keptLabels)
			if meta.OpType != 0 {
				labels = append(labels, &pprofLabel{
					Key: prof.internString("op_type"),
					Str: prof.internString(meta.OpType.String()),
				})
			}
			if len(br.fusedOps) > 0 {
				labels = append(labels, &pprofLabel{
					Key: prof.internString("fused_ops"),
					Str: prof.internString(strings.Join(br.fusedOps, ",")),
				})
			}
			for _, k := range xslices.SortedKeys(br.info.Labels) {
				labels = append(labels, &pprofLabel{
					Key: prof.internString(k),
					Str: prof.internString(br.info.Labels[k]),
				})
			}

			newSamples = append(newSamples, &pprofSample{
				LocationID: locs,
				Value:      vals,
				Label:      labels,
			})
		}
	}

	prof.Sample = newSamples
	return prof, nil
}
