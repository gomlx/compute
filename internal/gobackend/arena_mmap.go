// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

// arenaMmapChunk is one off-heap arena allocation: data is the 2 MiB-aligned
// usable slice and base is the original mapping returned by syscall.Mmap.
// Go's syscall.Munmap only accepts that original slice (len == cap and matching
// end address), so the base must be retained for unmapping.
type arenaMmapChunk struct {
	data []byte
	base []byte
}
