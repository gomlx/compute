// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux || darwin || freebsd || openbsd || netbsd

package gobackend

import (
	"syscall"
	"testing"
	"unsafe"
)

func TestMmapConstantArenaChunkUnmaps(t *testing.T) {
	m, err := mmapConstantArenaChunk(1 << 20)
	if err != nil {
		t.Fatal(err)
	}
	unmapped := false
	defer func() {
		if !unmapped {
			_ = munmapConstantArenaChunk(m)
		}
	}()
	if len(m.data) < 1<<20 || len(m.base) == 0 {
		t.Fatalf("unexpected mapping sizes: data=%d base=%d", len(m.data), len(m.base))
	}
	if addr := uintptr(unsafe.Pointer(unsafe.SliceData(m.data))); addr%arenaMmapAlign != 0 {
		t.Fatalf("data address %#x is not %d-aligned", addr, arenaMmapAlign)
	}
	m.data[0] = 0x5a
	m.data[len(m.data)-1] = 0xa5
	if m.data[0] != 0x5a || m.data[len(m.data)-1] != 0xa5 {
		t.Fatal("mapped chunk did not retain written sentinel bytes")
	}
	if err := munmapConstantArenaChunk(m); err != nil {
		t.Fatalf("munmapConstantArenaChunk failed: %v", err)
	}
	unmapped = true
	// Go's syscall.Munmap tracks active mappings; a second Munmap on the same base must fail.
	if err := syscall.Munmap(m.base); err == nil {
		t.Fatal("expected second syscall.Munmap on base to fail after munmapConstantArenaChunk")
	}
}
