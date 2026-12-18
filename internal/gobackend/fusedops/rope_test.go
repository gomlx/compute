// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapes"
)

func TestExecFusedRoPEValidationErrorDoesNotLeakBuffer(t *testing.T) {
	beAny, err := gobackend.New("activation_arena=true")
	if err != nil {
		t.Fatalf("New failed: %+v", err)
	}
	b := beAny.(*gobackend.Backend)
	defer b.Finalize()

	// Large shape (>= 64 KiB) so backend.GetBuffer allocates from activationArena.
	xShape := shapes.Make(dtypes.Float32, 4, 256, 64) // 256 KiB
	xBuf, err := b.GetBuffer(xShape)
	if err != nil {
		t.Fatalf("GetBuffer(x): %+v", err)
	}
	defer b.PutBuffer(xBuf)

	// Probe the next lowest-address arena slot (after xBuf) before triggering errors.
	probe, err := b.GetBuffer(xShape)
	if err != nil {
		t.Fatalf("GetBuffer(probe): %+v", err)
	}
	wantAddr := unsafe.SliceData(probe.RawBytes)
	b.PutBuffer(probe)

	t.Run("DimStartPlusRotaryDimExceedsHeadDim", func(t *testing.T) {
		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 16}, // 16 + 2*32 = 80 > 64
		}
		for _, owned := range []bool{false, true} {
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			out, err := execFusedRoPE(b, node, inputs, []bool{owned, false, false})
			if err == nil {
				t.Fatalf("owned=%v: expected error when dimStart+rotaryDim > headDim", owned)
			}
			if out != nil {
				t.Fatalf("owned=%v: expected nil output buffer on error", owned)
			}
			if inputs[0] != xBuf || !xBuf.InUse {
				t.Fatalf("owned=%v: input buffer must remain intact and in-use on error", owned)
			}
		}

		check, err := b.GetBuffer(xShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantAddr {
			t.Fatalf("activationArena leaked a buffer: next allocation landed at %p, want %p", gotAddr, wantAddr)
		}
	})

	t.Run("MismatchedCosSeqDim", func(t *testing.T) {
		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 128, 32)) // seq=128 != 256
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Float32, 128, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 0},
		}
		for _, owned := range []bool{false, true} {
			inputs := []*gobackend.Buffer{xBuf, cosBuf, sinBuf}
			out, err := execFusedRoPE(b, node, inputs, []bool{owned, false, false})
			if err == nil {
				t.Fatalf("owned=%v: expected error on mismatched cos seq dim", owned)
			}
			if out != nil {
				t.Fatalf("owned=%v: expected nil output buffer on error", owned)
			}
			if inputs[0] != xBuf || !xBuf.InUse {
				t.Fatalf("owned=%v: input buffer must remain intact and in-use on error", owned)
			}
		}

		check, err := b.GetBuffer(xShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantAddr {
			t.Fatalf("activationArena leaked a buffer: next allocation landed at %p, want %p", gotAddr, wantAddr)
		}
	})

	t.Run("UnsupportedDType", func(t *testing.T) {
		intXShape := shapes.Make(dtypes.Int32, 4, 256, 64) // 256 KiB
		intXBuf, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(intX): %+v", err)
		}
		defer b.PutBuffer(intXBuf)

		// Probe the slot right after intXBuf.
		probeInt, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(probeInt): %+v", err)
		}
		wantIntAddr := unsafe.SliceData(probeInt.RawBytes)
		b.PutBuffer(probeInt)

		cosBuf, err := b.GetBuffer(shapes.Make(dtypes.Int32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(cos): %+v", err)
		}
		defer b.PutBuffer(cosBuf)
		sinBuf, err := b.GetBuffer(shapes.Make(dtypes.Int32, 256, 32))
		if err != nil {
			t.Fatalf("GetBuffer(sin): %+v", err)
		}
		defer b.PutBuffer(sinBuf)

		node := &gobackend.Node{
			Data: &nodeFusedRoPE{seqAxis: 1, dimStart: 0},
		}
		inputs := []*gobackend.Buffer{intXBuf, cosBuf, sinBuf}
		out, err := execFusedRoPE(b, node, inputs, []bool{false, false, false})
		if !compute.IsNotImplemented(err) {
			t.Fatalf("expected ErrNotImplemented for unsupported dtype, got: %v", err)
		}
		if out != nil {
			t.Fatalf("expected nil output buffer on error")
		}

		check, err := b.GetBuffer(intXShape)
		if err != nil {
			t.Fatalf("GetBuffer(check): %+v", err)
		}
		gotAddr := unsafe.SliceData(check.RawBytes)
		b.PutBuffer(check)
		if gotAddr != wantIntAddr {
			t.Fatalf("activationArena leaked a buffer on unsupported dtype: next allocation landed at %p, want %p", gotAddr, wantIntAddr)
		}
	})
}
