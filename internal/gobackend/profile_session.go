// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// Compile-time check that *Backend implements profile.BackendProfiler.
var _ profile.BackendProfiler = (*Backend)(nil)

// AttachProfiler implements profile.BackendProfiler.
func (b *Backend) AttachProfiler(session *profile.Session) error {
	if b == nil {
		return errors.New("gobackend.AttachProfiler: backend is nil")
	}
	if b.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "gobackend.AttachProfiler")
	}
	if !b.profileSession.CompareAndSwap(nil, session) {
		return errors.New("gobackend.AttachProfiler: another profiling session is already attached")
	}
	return nil
}

// DetachProfiler implements profile.BackendProfiler.
func (b *Backend) DetachProfiler(session *profile.Session) error {
	if b == nil {
		return nil
	}
	b.profileSession.CompareAndSwap(session, nil)
	return nil
}

// HasAnnotatedExecutables implements profile.BackendProfiler.
func (b *Backend) HasAnnotatedExecutables() (hasCompiled bool, hasAnnotations bool) {
	if b == nil {
		return false, false
	}
	return b.compiledExecCount.Load() > 0, b.annotatedExecCount.Load() > 0
}

// ActiveProfileSession returns the currently attached profile session, or nil if none.
func (b *Backend) ActiveProfileSession() *profile.Session {
	if b == nil {
		return nil
	}
	return b.profileSession.Load()
}

// hasAnyAnnotations reports whether any live node in this compiled function (or any function
// in its builder) carries a Builder annotation.
func (b *Builder) hasAnyAnnotations() bool {
	if b == nil {
		return false
	}
	for _, fn := range b.Functions {
		if fn == nil {
			continue
		}
		for _, node := range fn.Nodes {
			if node != nil && len(node.Annotations) > 0 {
				return true
			}
		}
	}
	return false
}

// getOrRegisterProfileHandle returns the cached profile.ExecHandle for sess on this
// FunctionExecutable, registering its nodes once per session.
func (fe *FunctionExecutable) getOrRegisterProfileHandle(sess *profile.Session) *profile.ExecHandle {
	if sess == nil {
		return nil
	}
	// Fast path without mutex when session hasn't changed.
	if cached := fe.profCache.Load(); cached != nil && cached.session == sess {
		return cached.handle
	}

	fe.profCacheMu.Lock()
	defer fe.profCacheMu.Unlock()
	if cached := fe.profCache.Load(); cached != nil && cached.session == sess {
		return cached.handle
	}

	execName := ""
	if fe.Builder != nil {
		execName = fe.Builder.name
	}
	if fe.Function != nil && fe.Function.name != "" && fe.Function.name != compute.MainName {
		if execName != "" {
			execName += ":" + fe.Function.name
		} else {
			execName = fe.Function.name
		}
	}

	n := len(fe.Function.Nodes)
	metas := make([]profile.NodeMeta, n)
	for i, node := range fe.Function.Nodes {
		if node == nil {
			continue
		}
		m := profile.NodeMeta{
			ExecName:           execName,
			OpType:             node.OpType,
			Shape:              node.Shape,
			MultiOutputsShapes: node.MultiOutputsShapes,
			Annotations:        slices.Clone(node.Annotations),
		}
		if len(node.MultiOutputsNodes) > 1 {
			m.SiblingAnnotations = make([][]profile.NodeAnnotation, len(node.MultiOutputsNodes))
			m.SiblingShapes = make([]shapes.Shape, len(node.MultiOutputsNodes))
			for j, sib := range node.MultiOutputsNodes {
				if sib != nil {
					m.SiblingAnnotations[j] = slices.Clone(sib.Annotations)
					m.SiblingShapes[j] = sib.Shape
				}
			}
		}
		metas[i] = m
	}

	handle := sess.RegisterExecutable(fe, execName, metas)
	fe.profCache.Store(&feProfileCache{
		session: sess,
		handle:  handle,
	})
	return handle
}

type feProfileCache struct {
	session *profile.Session
	handle  *profile.ExecHandle
}
