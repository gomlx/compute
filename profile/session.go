// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"context"
	"runtime/pprof"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

// TimelineLevel controls chronological event recording for Chrome Trace / Perfetto exports.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type TimelineLevel int

const (
	// TimelineOff (default): no per-event timeline buffer is allocated.
	TimelineOff TimelineLevel = iota

	// TimelineExecutions records top-level Executable.Execute() spans and memory counters only.
	TimelineExecutions

	// TimelineOps records every executed op span, parallel branch tracks, and live temp memory.
	TimelineOps

	// TimelineIntraOp additionally records per-worker intra-op chunk spans in backend worker pools.
	TimelineIntraOp
)

// BackendProfiler is an optional interface implemented by compute.Backend implementations
// that support runtime profiling via [Profiler].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type BackendProfiler interface {
	// AttachProfiler attaches an active profiling session to the backend.
	// Backends should return an error wrapping compute.ErrNotImplemented if the session
	// requests features unsupported by this backend.
	AttachProfiler(session *Session) error

	// DetachProfiler detaches the session from the backend, restoring zero-overhead execution.
	DetachProfiler(session *Session) error

	// HasAnnotatedExecutables reports whether the backend has already compiled executables
	// and whether any of them carry Builder annotations.
	// If hasCompiled is false, Start() defers annotation verification to Stop().
	HasAnnotatedExecutables() (hasCompiled bool, hasAnnotations bool)
}

// SessionConfig is the immutable configuration snapshot shared with an attached backend.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type SessionConfig struct {
	CollectOps         bool
	TimelineLevel      TimelineLevel
	CollectGoCPU       bool
	WithOSCPUTime      bool
	SkipWarmup         int
	MaxExecutions      int
	RequireAnnotations bool
}

// NodeMeta describes the static metadata of a compiled backend node (never holding Buffers
// or constant arenas, so Executable.Finalize() mid-session remains leak-free and safe).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type NodeMeta struct {
	ExecName           string
	OpType             compute.OpType
	Shape              shapes.Shape
	MultiOutputsShapes []shapes.Shape
	Annotations        []NodeAnnotation

	// Optional sibling metadata for horizontally fused multi-output ops
	// (e.g., fused Q/K/V or Gate/Up projections).
	SiblingAnnotations [][]NodeAnnotation
	SiblingShapes      []shapes.Shape

	// Optional free-form display label override (e.g., fused cluster name).
	Label string
}

// HasAnnotations reports whether this node carries any non-nil annotation.
func (m *NodeMeta) HasAnnotations() bool {
	if len(m.Annotations) > 0 {
		return true
	}
	for _, sib := range m.SiblingAnnotations {
		if len(sib) > 0 {
			return true
		}
	}
	return false
}

// OutputBytes returns the byte size of the node's output tensor(s), or 0 if unknown/dynamic.
func (m *NodeMeta) OutputBytes() int64 {
	if len(m.MultiOutputsShapes) > 0 {
		var total int64
		for _, s := range m.MultiOutputsShapes {
			if s.Ok() && !s.IsDynamic() {
				total += s.ByteSize()
			}
		}
		return total
	}
	if m.Shape.Ok() && !m.Shape.IsDynamic() {
		return m.Shape.ByteSize()
	}
	return 0
}

// TimelineEventKind identifies the type of a recorded timeline event.
type TimelineEventKind uint8

const (
	EventExec TimelineEventKind = iota + 1
	EventOp
	EventIntraOp
	EventMemoryCounter
	EventConcurrencyCounter
	EventStepMarker
	EventHost
)

// HostTrackID is the default timeline track ID used for GoMLX host-side spans
// (dataset iteration, training loop phases, etc.) in Perfetto / Chrome Trace exports.
const HostTrackID int32 = -1

// TimelineEvent is a fixed-size, pointer-free POD event record stored in chunked arrays
// to avoid Go GC scan overhead during hot execution paths.
type TimelineEvent struct {
	Kind       TimelineEventKind
	TrackID    int32
	NodeID     uint64 // NodeID for EventOp/EventIntraOp, or string-table index for EventExec/EventStepMarker
	StartNs    int64
	DurationNs int64
	Value      int64 // output bytes for EventOp, live bytes for EventMemoryCounter, active workers for EventConcurrencyCounter
	StepIdx    uint32
}

const timelineChunkSize = 4096

type timelineChunk struct {
	events [timelineChunkSize]TimelineEvent
	count  int
}

// nodeStats holds lock-free atomic counters for one compiled node in an ExecHandle.
type nodeStats struct {
	calls             atomic.Int64
	wallNs            atomic.Int64
	workerCPUNs       atomic.Int64
	osCPUNs           atomic.Int64
	outputBytes       atomic.Int64
	closureChildWall  atomic.Int64
	closureChildCPU   atomic.Int64
}

// ExecHandle is a per-executable registration handle within a [Session], providing
// O(1) slice-indexed zero-allocation recording during execution.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ExecHandle struct {
	session   *Session
	execName  string
	nodeIDs   []uint64
	labelCtxs []context.Context
	stats     []nodeStats
}

// NodeID returns the global session node ID for localIdx, or 0 if out of range.
func (h *ExecHandle) NodeID(localIdx int) uint64 {
	if h == nil || localIdx < 0 || localIdx >= len(h.nodeIDs) {
		return 0
	}
	return h.nodeIDs[localIdx]
}

// LabelContext returns the pre-built pprof.Labels context for localIdx (zero allocations),
// or nil if Go CPU profiling labels are not enabled or localIdx is out of range.
func (h *ExecHandle) LabelContext(localIdx int) context.Context {
	if h == nil || localIdx < 0 || localIdx >= len(h.labelCtxs) {
		return nil
	}
	return h.labelCtxs[localIdx]
}

// RecordOp adds exact op measurements for localIdx using lock-free atomic counters (0 allocs).
func (h *ExecHandle) RecordOp(localIdx int, wallNs, workerCPUNs, osCPUNs, outputBytes int64) {
	if h == nil || localIdx < 0 || localIdx >= len(h.stats) {
		return
	}
	st := &h.stats[localIdx]
	st.calls.Add(1)
	st.wallNs.Add(wallNs)
	st.workerCPUNs.Add(workerCPUNs)
	st.osCPUNs.Add(osCPUNs)
	st.outputBytes.Add(outputBytes)
}

// RecordClosureChildTime records wall and CPU time spent in nested closure calls
// invoked by the parent control-flow node at localIdx so OpsPProf reports self-time
// without double-counting child ops.
func (h *ExecHandle) RecordClosureChildTime(localIdx int, childWallNs, childCPUNs int64) {
	if h == nil || localIdx < 0 || localIdx >= len(h.stats) {
		return
	}
	st := &h.stats[localIdx]
	st.closureChildWall.Add(childWallNs)
	st.closureChildCPU.Add(childCPUNs)
}

// RecordTimelineOp appends an op span to the session's timeline buffer when TimelineOps+ is active.
func (h *ExecHandle) RecordTimelineOp(localIdx int, trackID int32, startNs, durNs, outputBytes int64) {
	if h == nil || h.session == nil || h.session.config.TimelineLevel < TimelineOps {
		return
	}
	h.session.appendTimelineEvent(TimelineEvent{
		Kind:       EventOp,
		TrackID:    trackID,
		NodeID:     h.NodeID(localIdx),
		StartNs:    startNs,
		DurationNs: durNs,
		Value:      outputBytes,
		StepIdx:    h.session.currentStepIdx.Load(),
	})
}

// RecordTimelineIntraOp appends an intra-op worker chunk span when TimelineIntraOp is active.
func (h *ExecHandle) RecordTimelineIntraOp(localIdx int, workerID int32, startNs, durNs int64) {
	if h == nil || h.session == nil || h.session.config.TimelineLevel < TimelineIntraOp {
		return
	}
	h.session.appendTimelineEvent(TimelineEvent{
		Kind:       EventIntraOp,
		TrackID:    workerID,
		NodeID:     h.NodeID(localIdx),
		StartNs:    startNs,
		DurationNs: durNs,
		StepIdx:    h.session.currentStepIdx.Load(),
	})
}

// ExecToken identifies a top-level execution bracketed by [Session.BeginExecution]
// and [Session.EndExecution].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type ExecToken struct {
	execNameIdx uint64
	startNs     int64
	recording   bool
}

// Session is the runtime recording state shared between [Profiler] and an attached [compute.Backend].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type Session struct {
	config      SessionConfig
	backendName string
	baseTime    time.Time

	// Fast atomic runtime state.
	paused         atomic.Bool
	stopped        atomic.Bool
	seenExecs      atomic.Int64
	recordedExecs  atomic.Int64
	totalExecNs    atomic.Int64
	totalExecCPUNs atomic.Int64
	currentStepIdx atomic.Uint32
	hasAnnotated   atomic.Bool

	// Node & executable registry.
	mu          sync.Mutex
	nextNodeID  uint64
	nodeMetas   map[uint64]*NodeMeta
	execHandles map[any]*ExecHandle
	adHocHandles map[adHocKey]*adHocEntry

	// String table for execution names and step markers (referenced by uint64 index in POD events).
	strMu    sync.Mutex
	strings  []string
	strIndex map[string]uint64

	// Pointer-free POD timeline chunks.
	tlMu     sync.Mutex
	tlChunks []*timelineChunk
}

type adHocKey struct {
	execName string
	opType   compute.OpType
	label    string
	shapeStr string
}

type adHocEntry struct {
	nodeID uint64
	stats  nodeStats
}

func newSession(cfg SessionConfig, backendName string, startPaused bool) *Session {
	s := &Session{
		config:       cfg,
		backendName:  backendName,
		baseTime:     time.Now(),
		nextNodeID:   1, // 0 reserved as invalid/none
		nodeMetas:    make(map[uint64]*NodeMeta, 256),
		execHandles:  make(map[any]*ExecHandle, 16),
		adHocHandles: make(map[adHocKey]*adHocEntry, 64),
		strings:      []string{""}, // index 0 = ""
		strIndex:     map[string]uint64{"": 0},
	}
	if cfg.TimelineLevel >= TimelineExecutions {
		// Pre-allocate the first timeline chunk outside the hot path so the first
		// recorded event does not trigger a multi-page allocation/zeroing pause.
		s.tlChunks = []*timelineChunk{{}}
	}
	s.paused.Store(startPaused)
	return s
}

// Config returns the immutable configuration of this session.
func (s *Session) Config() SessionConfig {
	return s.config
}

// IsActive reports whether the session is currently active (not paused, not stopped,
// and not yet exhausted by MaxExecutions).
func (s *Session) IsActive() bool {
	if s == nil || s.stopped.Load() || s.paused.Load() {
		return false
	}
	if s.config.MaxExecutions > 0 && s.recordedExecs.Load() >= int64(s.config.MaxExecutions) {
		return false
	}
	return true
}

// CollectGoCPULabels reports whether backends should propagate goroutine pprof labels.
func (s *Session) CollectGoCPULabels() bool {
	return s != nil && s.config.CollectGoCPU && s.IsActive()
}

// NowNs returns nanoseconds elapsed since session creation using monotonic time.
func (s *Session) NowNs() int64 {
	return time.Since(s.baseTime).Nanoseconds()
}

func (s *Session) internString(str string) uint64 {
	if str == "" {
		return 0
	}
	s.strMu.Lock()
	defer s.strMu.Unlock()
	if idx, ok := s.strIndex[str]; ok {
		return idx
	}
	idx := uint64(len(s.strings))
	s.strings = append(s.strings, str)
	s.strIndex[str] = idx
	return idx
}

func (s *Session) setStep(name string) {
	idx := s.internString(name)
	s.currentStepIdx.Store(uint32(idx))
	if s.config.TimelineLevel >= TimelineExecutions && s.IsActive() {
		s.appendTimelineEvent(TimelineEvent{
			Kind:    EventStepMarker,
			NodeID:  idx,
			StartNs: s.NowNs(),
			StepIdx: uint32(idx),
		})
	}
}

// BeginExecution checks whether the upcoming top-level Executable.Execute() call should
// be recorded (respecting Pause/Resume, SkipWarmup, and MaxExecutions).
func (s *Session) BeginExecution(execName string) (ExecToken, bool) {
	if s == nil || s.stopped.Load() || s.paused.Load() {
		return ExecToken{}, false
	}
	seen := s.seenExecs.Add(1)
	if seen <= int64(s.config.SkipWarmup) {
		return ExecToken{}, false
	}
	if s.config.MaxExecutions > 0 {
		// Reserve a recording slot atomically so concurrent executions respect MaxExecutions.
		for {
			cur := s.recordedExecs.Load()
			if cur >= int64(s.config.MaxExecutions) {
				s.paused.Store(true)
				return ExecToken{}, false
			}
			if s.recordedExecs.CompareAndSwap(cur, cur+1) {
				break
			}
		}
	} else {
		s.recordedExecs.Add(1)
	}
	tok := ExecToken{
		execNameIdx: s.internString(execName),
		startNs:     s.NowNs(),
		recording:   true,
	}
	return tok, true
}

// EndExecution finishes a recorded top-level execution and emits an EventExec timeline span
// when TimelineExecutions or higher is enabled.
func (s *Session) EndExecution(tok ExecToken, durNs, osCPUNs int64) {
	if s == nil || !tok.recording {
		return
	}
	s.totalExecNs.Add(durNs)
	s.totalExecCPUNs.Add(osCPUNs)
	if s.config.TimelineLevel >= TimelineExecutions {
		s.appendTimelineEvent(TimelineEvent{
			Kind:       EventExec,
			TrackID:    0,
			NodeID:     tok.execNameIdx,
			StartNs:    tok.startNs,
			DurationNs: durNs,
			Value:      osCPUNs,
			StepIdx:    s.currentStepIdx.Load(),
		})
	}
	if s.config.MaxExecutions > 0 && s.recordedExecs.Load() >= int64(s.config.MaxExecutions) {
		s.paused.Store(true)
	}
}

// RegisterExecutable registers (or retrieves the existing) [ExecHandle] for a compiled
// executable keyed by execKey (typically the executable pointer).
func (s *Session) RegisterExecutable(execKey any, execName string, nodes []NodeMeta) *ExecHandle {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if h, ok := s.execHandles[execKey]; ok {
		return h
	}
	n := len(nodes)
	h := &ExecHandle{
		session:  s,
		execName: execName,
		nodeIDs:  make([]uint64, n),
		stats:    make([]nodeStats, n),
	}
	if s.config.CollectGoCPU {
		h.labelCtxs = make([]context.Context, n)
	}
	baseCtx := context.Background()
	for i := range nodes {
		metaCopy := nodes[i]
		if metaCopy.ExecName == "" {
			metaCopy.ExecName = execName
		}
		if metaCopy.HasAnnotations() {
			s.hasAnnotated.Store(true)
		}
		id := s.nextNodeID
		s.nextNodeID++
		h.nodeIDs[i] = id
		s.nodeMetas[id] = &metaCopy
		if s.config.CollectGoCPU {
			h.labelCtxs[i] = pprof.WithLabels(baseCtx, pprof.Labels("gomlx_id", strconv.FormatUint(id, 10)))
		}
	}
	s.execHandles[execKey] = h
	return h
}

// RecordAdHocOp records a single op measurement without pre-registering an ExecHandle.
// Useful for accelerator backends (e.g., CUDA, ONNX, XLA, MPS/MLX) that report ops dynamically.
func (s *Session) RecordAdHocOp(meta NodeMeta, wallNs, cpuNs, outputBytes int64, startNs int64, trackID int32) {
	if s == nil {
		return
	}
	if meta.HasAnnotations() {
		s.hasAnnotated.Store(true)
	}
	key := adHocKey{
		execName: meta.ExecName,
		opType:   meta.OpType,
		label:    meta.Label,
		shapeStr: meta.Shape.String(),
	}
	// If annotations exist, also include primary summary in key so distinct scopes don't collide.
	if len(meta.Annotations) > 0 {
		info := Inspect(meta.Annotations[0].Value)
		if info.Summary != "" {
			key.label = key.label + "|" + info.Summary
		}
	}
	s.mu.Lock()
	entry, ok := s.adHocHandles[key]
	if !ok {
		id := s.nextNodeID
		s.nextNodeID++
		metaCopy := meta
		s.nodeMetas[id] = &metaCopy
		entry = &adHocEntry{nodeID: id}
		s.adHocHandles[key] = entry
	}
	s.mu.Unlock()

	entry.stats.calls.Add(1)
	entry.stats.wallNs.Add(wallNs)
	entry.stats.workerCPUNs.Add(cpuNs)
	entry.stats.outputBytes.Add(outputBytes)

	if s.config.TimelineLevel >= TimelineOps {
		s.appendTimelineEvent(TimelineEvent{
			Kind:       EventOp,
			TrackID:    trackID,
			NodeID:     entry.nodeID,
			StartNs:    startNs,
			DurationNs: wallNs,
			Value:      outputBytes,
			StepIdx:    s.currentStepIdx.Load(),
		})
	}
}

// RecordMemoryCounter appends a live temporary memory counter sample (in bytes).
func (s *Session) RecordMemoryCounter(tsNs, liveBytes int64) {
	if s == nil || s.config.TimelineLevel < TimelineExecutions {
		return
	}
	s.appendTimelineEvent(TimelineEvent{
		Kind:    EventMemoryCounter,
		StartNs: tsNs,
		Value:   liveBytes,
	})
}

// RecordConcurrencyCounter appends an active worker concurrency counter sample.
func (s *Session) RecordConcurrencyCounter(tsNs int64, activeWorkers int32) {
	if s == nil || s.config.TimelineLevel < TimelineOps {
		return
	}
	s.appendTimelineEvent(TimelineEvent{
		Kind:    EventConcurrencyCounter,
		StartNs: tsNs,
		Value:   int64(activeWorkers),
	})
}

// RecordHostSpan appends a host-side or runtime-phase timeline span (e.g., dataset batch
// loading, Trainer.TrainStep, or backend setup/output collection) when timeline collection
// is active. Use [HostTrackID] for GoMLX host spans, or a specific track ID (such as 1 for
// Main Executor) for backend runtime phases.
func (s *Session) RecordHostSpan(trackID int32, name, cat string, startNs, durNs int64) {
	if s == nil || !s.IsActive() || s.config.TimelineLevel < TimelineExecutions {
		return
	}
	if durNs < 0 {
		durNs = 0
	}
	s.appendTimelineEvent(TimelineEvent{
		Kind:       EventHost,
		TrackID:    trackID,
		NodeID:     s.internString(name),
		StartNs:    startNs,
		DurationNs: durNs,
		Value:      int64(s.internString(cat)),
		StepIdx:    s.currentStepIdx.Load(),
	})
}

// BeginHostSpan starts a host-side timeline span on [HostTrackID] if the session is actively
// recording a timeline; otherwise it returns nil with zero allocations.
func (s *Session) BeginHostSpan(name, cat string) func() {
	if s == nil || !s.IsActive() || s.config.TimelineLevel < TimelineExecutions {
		return nil
	}
	startNs := s.NowNs()
	return func() {
		endNs := s.NowNs()
		s.RecordHostSpan(HostTrackID, name, cat, startNs, endNs-startNs)
	}
}

var (
	activeSessionCount atomic.Int32
	activeSessions     sync.Map // compute.Backend -> *Session
)

func registerActiveSession(b compute.Backend, s *Session) {
	if b == nil || s == nil {
		return
	}
	activeSessions.Store(b, s)
	activeSessionCount.Add(1)
}

func unregisterActiveSession(b compute.Backend, s *Session) {
	if b == nil || s == nil {
		return
	}
	if activeSessions.CompareAndDelete(b, s) {
		activeSessionCount.Add(-1)
	}
}

// ActiveSession returns the profiling session currently attached to backend, or nil if none.
// When no profiler is running in the process, this performs a single atomic load (zero allocs).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func ActiveSession(backend compute.Backend) *Session {
	if activeSessionCount.Load() == 0 || backend == nil {
		return nil
	}
	v, ok := activeSessions.Load(backend)
	if !ok {
		return nil
	}
	return v.(*Session)
}

// BeginHostSpan starts a host-side timeline span on backend's active profiling session
// (visible on the "GoMLX Host" track in Perfetto), or returns nil with zero allocations
// when profiling or timeline recording is inactive.
//
// Usage:
//
//	if end := profile.BeginHostSpan(backend, "dataset.NextBatch", "dataset"); end != nil {
//		defer end()
//	}
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func BeginHostSpan(backend compute.Backend, name, cat string) func() {
	sess := ActiveSession(backend)
	if sess == nil {
		return nil
	}
	return sess.BeginHostSpan(name, cat)
}

func (s *Session) appendTimelineEvent(ev TimelineEvent) {
	s.tlMu.Lock()
	var chunk *timelineChunk
	if len(s.tlChunks) == 0 || s.tlChunks[len(s.tlChunks)-1].count >= timelineChunkSize {
		chunk = &timelineChunk{}
		s.tlChunks = append(s.tlChunks, chunk)
	} else {
		chunk = s.tlChunks[len(s.tlChunks)-1]
	}
	chunk.events[chunk.count] = ev
	chunk.count++
	s.tlMu.Unlock()
}

// snapshot freezes all recorded counters, node metadata, and timeline events into an immutable Report.
func (s *Session) snapshot(rawGoCPU []byte, duration time.Duration) *Report {
	s.mu.Lock()
	nodeMetas := make(map[uint64]*NodeMeta, len(s.nodeMetas))
	for id, m := range s.nodeMetas {
		cp := *m
		nodeMetas[id] = &cp
	}

	var records []NodeRecord
	for _, h := range s.execHandles {
		for i, id := range h.nodeIDs {
			st := &h.stats[i]
			calls := st.calls.Load()
			if calls == 0 {
				continue
			}
			wallNs := st.wallNs.Load()
			childWall := st.closureChildWall.Load()
			selfWall := wallNs - childWall
			if selfWall < 0 {
				selfWall = 0
			}
			cpuNs := st.workerCPUNs.Load()
			if s.config.WithOSCPUTime && st.osCPUNs.Load() > 0 {
				cpuNs = st.osCPUNs.Load()
			}
			childCPU := st.closureChildCPU.Load()
			selfCPU := cpuNs - childCPU
			if selfCPU < 0 {
				selfCPU = 0
			}
			records = append(records, NodeRecord{
				NodeID:      id,
				Meta:        nodeMetas[id],
				Calls:       calls,
				WallNs:      selfWall,
				TotalWallNs: wallNs,
				CPUNs:       selfCPU,
				OutputBytes: st.outputBytes.Load(),
			})
		}
	}
	for _, entry := range s.adHocHandles {
		calls := entry.stats.calls.Load()
		if calls == 0 {
			continue
		}
		wallNs := entry.stats.wallNs.Load()
		cpuNs := entry.stats.workerCPUNs.Load()
		records = append(records, NodeRecord{
			NodeID:      entry.nodeID,
			Meta:        nodeMetas[entry.nodeID],
			Calls:       calls,
			WallNs:      wallNs,
			TotalWallNs: wallNs,
			CPUNs:       cpuNs,
			OutputBytes: entry.stats.outputBytes.Load(),
		})
	}
	s.mu.Unlock()

	s.strMu.Lock()
	strTable := make([]string, len(s.strings))
	copy(strTable, s.strings)
	s.strMu.Unlock()

	s.tlMu.Lock()
	var totalEvents int
	for _, c := range s.tlChunks {
		totalEvents += c.count
	}
	events := make([]TimelineEvent, 0, totalEvents)
	for _, c := range s.tlChunks {
		events = append(events, c.events[:c.count]...)
	}
	s.tlMu.Unlock()

	return &Report{
		backendName:    s.backendName,
		config:         s.config,
		startTime:      s.baseTime,
		duration:       duration,
		numExecutions:  s.recordedExecs.Load(),
		totalExecNs:    s.totalExecNs.Load(),
		totalExecCPUNs: s.totalExecCPUNs.Load(),
		nodeMetas:      nodeMetas,
		records:        records,
		timelineEvents: events,
		stringTable:    strTable,
		rawGoCPUProfile: rawGoCPU,
		hasAnnotated:   s.hasAnnotated.Load(),
	}
}
