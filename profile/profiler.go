// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"bytes"
	"runtime/pprof"
	"sync"
	"time"

	"github.com/gomlx/compute"
	"github.com/pkg/errors"
)

const missingAnnotationsMessage = `no Builder annotations were found on compiled executables for backend %q; ` +
	`annotations are disabled by default to avoid production overhead. ` +
	`Enable annotations BEFORE warmup/compilation (e.g., exec.WithAnnotations(true), ` +
	`graph.SetDefaultAnnotations(true), or GOMLX_ANNOTATIONS=1), ` +
	`or call profile.New(backend).RequireAnnotations(false) to profile raw unannotated backend ops`

// Profiler configures and controls a runtime profiling session on a [compute.Backend].
// All configuration methods follow the fluent Builder pattern and must be called before
// [Profiler.Start] or [Profiler.StartPaused].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
type Profiler struct {
	backend compute.Backend

	config            SessionConfig
	collectOpsSet     bool
	collectGoCPUSet   bool
	collectTimelineSet bool

	mu             sync.Mutex
	session        *Session
	started        bool
	stopped        bool
	startTime      time.Time
	goCPUActive    bool
	goCPUBuf       bytes.Buffer
}

// New returns a new Profiler builder targeting backend.
// By default (if Start is called with no Collect* calls), CollectOps(true) and
// RequireAnnotations(true) are enabled.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func New(backend compute.Backend) *Profiler {
	return &Profiler{
		backend: backend,
		config: SessionConfig{
			CollectOps:         true,
			RequireAnnotations: true,
		},
	}
}

// CollectOps enables or disables Type 1 deterministic per-op stopwatch aggregation
// (call counts, wall/worker-CPU durations, and output bytes per node).
// Required for: Report.OpsPProf() and Report.Summary().
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) CollectOps(enabled bool) *Profiler {
	p.config.CollectOps = enabled
	p.collectOpsSet = true
	return p
}

// CollectTimeline configures Type 1 chronological event recording for Chrome Trace / Perfetto:
//   - TimelineOff (default): no per-event timeline buffer allocated
//   - TimelineExecutions: record top-level Execute() spans and memory counters only
//   - TimelineOps: record every executed op span, parallel branch tracks, and live temp memory
//   - TimelineIntraOp: also record per-worker intra-op chunk spans
//
// Enabling TimelineExecutions/Ops/IntraOp implicitly enables CollectOps(true).
// Required for: Report.ChromeTrace().
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) CollectTimeline(level TimelineLevel) *Profiler {
	p.config.TimelineLevel = level
	p.collectTimelineSet = true
	if level > TimelineOff {
		p.config.CollectOps = true
	}
	return p
}

// CollectGoCPU enables or disables Type 2 Go 100 Hz sampling CPU profiling (runtime/pprof)
// with goroutine string-ID pointer propagation across persistent backend workers and
// post-hoc annotation stack splicing.
// Required for: Report.GoCPUPProf().
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) CollectGoCPU(enabled bool) *Profiler {
	p.config.CollectGoCPU = enabled
	p.collectGoCPUSet = true
	// If the caller explicitly asked only for GoCPU without CollectOps or CollectTimeline,
	// keep CollectOps as-is (default true unless explicitly disabled).
	return p
}

// WithOSCPUTime opts into per-node kernel syscalls (support.CPUTime) during sequential
// execution (default: false; zero-syscall user-space worker duration summing is used instead).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) WithOSCPUTime(enabled bool) *Profiler {
	p.config.WithOSCPUTime = enabled
	return p
}

// SkipWarmup ignores the first n top-level Executable.Execute() calls after Start() before recording.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) SkipWarmup(n int) *Profiler {
	if n < 0 {
		n = 0
	}
	p.config.SkipWarmup = n
	return p
}

// MaxExecutions automatically pauses recording after n top-level Executable.Execute() calls
// have been recorded (e.g., MaxExecutions(1) to profile a single execution).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) MaxExecutions(n int) *Profiler {
	if n < 0 {
		n = 0
	}
	p.config.MaxExecutions = n
	return p
}

// RequireAnnotations controls whether Start() / Stop() fail with an actionable error when
// compiled executables on backend lack annotations (default: true). Set to false when
// profiling raw backend operations without GoMLX/caller annotations.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) RequireAnnotations(required bool) *Profiler {
	p.config.RequireAnnotations = required
	return p
}

// Start attaches the profiler to the backend and begins active recording (subject to SkipWarmup).
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) Start() error {
	return p.start(false)
}

// StartPaused attaches the profiler to the backend in the paused state so callers can
// run arbitrary warmup code and call Resume() / Pause() around target windows.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) StartPaused() error {
	return p.start(true)
}

func (p *Profiler) start(paused bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.started {
		return errors.New("profile.Profiler: already started")
	}
	if p.backend == nil {
		return errors.New("profile.Profiler: backend is nil")
	}
	if p.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "profile.Profiler.Start on backend %q", p.backend.Name())
	}

	bp, ok := p.backend.(BackendProfiler)
	if !ok {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q does not implement runtime profiling (profile.BackendProfiler)", p.backend.Name())
	}

	// Verify capabilities for requested modes.
	caps := p.backend.Capabilities().Profiling
	if p.config.CollectOps && !caps.OpTimers && !caps.Timeline {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q does not support CollectOps (OpTimers)", p.backend.Name())
	}
	if p.config.TimelineLevel > TimelineOff && !caps.Timeline {
		return errors.Wrapf(compute.ErrNotImplemented, "backend %q does not support CollectTimeline", p.backend.Name())
	}

	// Check existing compiled executables when RequireAnnotations is enabled and not starting paused.
	if p.config.RequireAnnotations && !paused {
		if hasCompiled, hasAnnotations := bp.HasAnnotatedExecutables(); hasCompiled && !hasAnnotations {
			return errors.Errorf(missingAnnotationsMessage, p.backend.Name())
		}
	}

	sess := newSession(p.config, p.backend.Name(), paused)
	if err := bp.AttachProfiler(sess); err != nil {
		return errors.WithMessagef(err, "profile.Profiler.Start: failed to attach to backend %q", p.backend.Name())
	}

	if p.config.CollectGoCPU && !paused {
		p.goCPUBuf.Reset()
		if err := pprof.StartCPUProfile(&p.goCPUBuf); err != nil {
			_ = bp.DetachProfiler(sess)
			return errors.Wrap(err, "profile.Profiler.Start: failed to start Go CPU profile")
		}
		p.goCPUActive = true
	}

	p.session = sess
	registerActiveSession(p.backend, sess)
	p.started = true
	p.startTime = time.Now()
	return nil
}

// Pause temporarily suspends recording without detaching the profiler.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) Pause() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.session != nil && !p.stopped {
		p.session.paused.Store(true)
	}
}

// Resume resumes a paused profiler session.
// If the session was started with StartPaused() and CollectGoCPU(true) was configured,
// Resume() starts the Go CPU profile if it has not been started yet.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) Resume() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.session == nil || p.stopped {
		return
	}
	if p.config.CollectGoCPU && !p.goCPUActive {
		p.goCPUBuf.Reset()
		if err := pprof.StartCPUProfile(&p.goCPUBuf); err == nil {
			p.goCPUActive = true
		}
	}
	p.session.paused.Store(false)
}

// IsActive reports whether the profiler is currently actively recording.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) IsActive() bool {
	p.mu.Lock()
	sess := p.session
	p.mu.Unlock()
	return sess != nil && sess.IsActive()
}

// MarkStep tags subsequent executions with a logical step name (e.g., "decode_step_8")
// visible as a timeline marker in ChromeTrace.
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) MarkStep(name string) {
	p.mu.Lock()
	sess := p.session
	p.mu.Unlock()
	if sess != nil {
		sess.setStep(name)
	}
}

// Stop detaches the profiler from the backend (restoring zero-overhead execution),
// finalizes any active Go CPU profile capture, and returns the immutable [Report].
//
// EXPERIMENTAL: This API is experimental and may change in future releases.
func (p *Profiler) Stop() (*Report, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if !p.started {
		return nil, errors.New("profile.Profiler.Stop: profiler was not started")
	}
	if p.stopped {
		return nil, errors.New("profile.Profiler.Stop: profiler was already stopped")
	}
	p.stopped = true

	var rawGoCPU []byte
	if p.goCPUActive {
		pprof.StopCPUProfile()
		p.goCPUActive = false
		rawGoCPU = make([]byte, p.goCPUBuf.Len())
		copy(rawGoCPU, p.goCPUBuf.Bytes())
		p.goCPUBuf.Reset()
	}

	p.session.stopped.Store(true)
	unregisterActiveSession(p.backend, p.session)
	if bp, ok := p.backend.(BackendProfiler); ok {
		_ = bp.DetachProfiler(p.session)
	}

	dur := time.Since(p.startTime)
	report := p.session.snapshot(rawGoCPU, dur)

	// Post-run check for RequireAnnotations: if ops were recorded but none carried annotations,
	// fail with the actionable instructions.
	if p.config.RequireAnnotations && len(report.records) > 0 && !report.hasAnnotated {
		return report, errors.Errorf(missingAnnotationsMessage, p.backend.Name())
	}

	return report, nil
}
