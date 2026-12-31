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
	if len(m.data) < 1<<20 || len(m.base) == 0 {
		t.Fatalf("unexpected mapping sizes: data=%d base=%d", len(m.data), len(m.base))
	}
	if addr := uintptr(unsafe.Pointer(unsafe.SliceData(m.data))); addr%arenaMmapAlign != 0 {
		t.Fatalf("data address %#x is not %d-aligned", addr, arenaMmapAlign)
	}
	if err := syscall.Mprotect(m.data[:4096], syscall.PROT_NONE); err != nil {
		t.Fatalf("mprotect mapped chunk: %v", err)
	}
	munmapConstantArenaChunk(m)
	if err := syscall.Mprotect(m.data[:4096], syscall.PROT_NONE); err == nil {
		t.Fatal("arena mmap chunk is still mapped after munmapConstantArenaChunk")
	}
}
