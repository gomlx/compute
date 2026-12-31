// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build linux || darwin || freebsd || openbsd || netbsd

package gobackend

import (
	"math"
	"syscall"
	"unsafe"

	"github.com/pkg/errors"
	"k8s.io/klog/v2"
)

const arenaMmapAlign = 2 * 1024 * 1024 // 2 MiB alignment for Linux Transparent Huge Pages.

// mmapConstantArenaChunk allocates an off-heap anonymous virtual memory mapping of at least size
// bytes, rounded up to a 2 MiB boundary and aligned to a 2 MiB starting address by over-allocating
// and using the aligned interior slice.
// On Linux, AdviseHugePages immediately advises MADV_HUGEPAGE on the entire aligned region before
// first touch so the kernel promotes ~100% of the chunk synchronously to 2 MiB huge pages.
func mmapConstantArenaChunk(size int) (arenaMmapChunk, error) {
	if size <= 0 || size > math.MaxInt-2*arenaMmapAlign+1 {
		return arenaMmapChunk{}, errors.Errorf("invalid arena mmap size %d", size)
	}
	usable := (size + arenaMmapAlign - 1) &^ (arenaMmapAlign - 1)

	// Over-allocate virtual address space by arenaMmapAlign so we can guarantee a 2 MiB-aligned base.
	// The unaligned prefix/suffix cannot be individually unmapped: Go's syscall.Munmap rejects
	// sub-slices of an Mmap allocation (len != cap or different base). Keep the whole allocation
	// mapped; the untouched guard pages cost virtual address space only and are released with base.
	allocSize := usable + arenaMmapAlign
	raw, err := syscall.Mmap(-1, 0, allocSize, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return arenaMmapChunk{}, err
	}

	base := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
	alignedAddr := (base + arenaMmapAlign - 1) &^ (arenaMmapAlign - 1)
	headPad := int(alignedAddr - base)

	aligned := raw[headPad : headPad+usable : headPad+usable]
	AdviseHugePages(aligned)
	return arenaMmapChunk{data: aligned, base: raw}, nil
}

// munmapConstantArenaChunk immediately returns an off-heap mmap chunk to the OS.
func munmapConstantArenaChunk(m arenaMmapChunk) error {
	if len(m.base) == 0 {
		return nil
	}
	if err := syscall.Munmap(m.base); err != nil {
		klog.Warningf("go backend: munmapConstantArenaChunk(%d bytes) failed: %v", len(m.base), err)
		return err
	}
	return nil
}
