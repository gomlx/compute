// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build !linux && !darwin && !freebsd && !openbsd && !netbsd

package gobackend

import (
	"math"

	"github.com/pkg/errors"
)

const arenaMmapAlign = 2 * 1024 * 1024 // Matches Unix 2 MiB alignment bound.

// mmapConstantArenaChunk falls back to a Go-managed byte slice on platforms without Unix mmap.
func mmapConstantArenaChunk(size int) (arenaMmapChunk, error) {
	if size <= 0 || size > math.MaxInt-2*arenaMmapAlign+1 {
		return arenaMmapChunk{}, errors.Errorf("invalid arena chunk size %d", size)
	}
	return arenaMmapChunk{data: allocAlignedBytes(size)}, nil
}

// munmapConstantArenaChunk is a no-op when backed by Go-managed slices.
func munmapConstantArenaChunk(_ arenaMmapChunk) error { return nil }
