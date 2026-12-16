// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"testing"
	"unsafe"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
	"github.com/gomlx/compute/internal/gobackend/simdarch"
	"github.com/gomlx/compute/shapes"
)

func checkConvBuffers(label string, gotBuf, wantBuf *gobackend.Buffer, tol float64) error {
	got := gotBuf.Flat.([]float32)
	want := wantBuf.Flat.([]float32)
	if len(got) != len(want) {
		return fmt.Errorf("%s: length mismatch got %d, want %d", label, len(got), len(want))
	}
	for i := range got {
		diff := math.Abs(float64(got[i] - want[i]))
		relTol := tol * math.Max(1.0, math.Abs(float64(want[i])))
		if diff > relTol || math.IsNaN(float64(got[i])) {
			return fmt.Errorf("%s: mismatch at flat idx %d: got %v, want %v (diff %v > %v)",
				label, i, got[i], want[i], diff, relTol)
		}
	}
	return nil
}

func compareConvBuffers(t *testing.T, label string, gotBuf, wantBuf *gobackend.Buffer, tol float64) {
	t.Helper()
	if err := checkConvBuffers(label, gotBuf, wantBuf, tol); err != nil {
		t.Fatal(err)
	}
}

func makeDeterministicBuffer(t *testing.T, backend *gobackend.Backend, shape shapes.Shape, seed float32) *gobackend.Buffer {
	buf, err := backend.GetBuffer(shape)
	if err != nil {
		t.Fatalf("GetBuffer failed: %+v", err)
	}
	flat := buf.Flat.([]float32)
	for i := range flat {
		// Values in [-0.5, 0.5] to avoid large accumulation error.
		v := float32(((i*73+19)%101)-50) * 0.01
		flat[i] = v + seed*0.001
	}
	return buf
}

func TestConvGeneralNEONAndSME(t *testing.T) {
	if !gobackend.IsNEONAllowed {
		t.Skip("ARM64 NEON is not supported or allowed on this host")
	}

	bIntf, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	backend := bIntf.(*gobackend.Backend)
	defer backend.Finalize()

	type convCase struct {
		name             string
		inputDims        []int
		kernelDims       []int
		axes             compute.ConvolveAxesConfig
		strides          []int
		paddings         [][2]int
		inputDilations   []int
		kernelDilations  []int
		expectedKind     conv.Conv2DKind
		expectIs1x1Unit  bool
		expectTransposed bool
	}

	axes2DFwd := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  2,
		KernelOutputChannels: 3,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}
	axes2DVJPInput := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  3,
		KernelOutputChannels: 2,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}
	axes2DVJPKernel := compute.ConvolveAxesConfig{
		InputBatch:           3,
		InputSpatial:         []int{1, 2},
		InputChannels:        0,
		KernelSpatial:        []int{1, 2},
		KernelInputChannels:  0,
		KernelOutputChannels: 3,
		OutputBatch:          2,
		OutputSpatial:        []int{0, 1},
		OutputChannels:       3,
	}

	axes1DFwd := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1},
		InputChannels:        2,
		KernelSpatial:        []int{0},
		KernelInputChannels:  1,
		KernelOutputChannels: 2,
		OutputBatch:          0,
		OutputSpatial:        []int{1},
		OutputChannels:       2,
	}
	axes1DVJPInput := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1},
		InputChannels:        2,
		KernelSpatial:        []int{0},
		KernelInputChannels:  2,
		KernelOutputChannels: 1,
		OutputBatch:          0,
		OutputSpatial:        []int{1},
		OutputChannels:       2,
	}
	axes1DVJPKernel := compute.ConvolveAxesConfig{
		InputBatch:           2,
		InputSpatial:         []int{1},
		InputChannels:        0,
		KernelSpatial:        []int{1},
		KernelInputChannels:  0,
		KernelOutputChannels: 2,
		OutputBatch:          1,
		OutputSpatial:        []int{0},
		OutputChannels:       2,
	}

	cases := []convCase{
		// 2D Forward
		{
			name:         "2D_Fwd_MNIST_Conv1",
			inputDims:    []int{4, 28, 28, 1},
			kernelDims:   []int{3, 3, 1, 32},
			axes:         axes2DFwd,
			strides:      []int{1, 1},
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:         "2D_Fwd_MNIST_Conv2",
			inputDims:    []int{4, 14, 14, 32},
			kernelDims:   []int{3, 3, 32, 64},
			axes:         axes2DFwd,
			strides:      []int{1, 1},
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:            "2D_Fwd_1x1_Unit",
			inputDims:       []int{2, 9, 9, 19},
			kernelDims:      []int{1, 1, 19, 37},
			axes:            axes2DFwd,
			expectedKind:    conv.Conv2DStandard,
			expectIs1x1Unit: true,
		},
		{
			name:         "2D_Fwd_Small16x16",
			inputDims:    []int{1, 3, 4, 7},
			kernelDims:   []int{3, 3, 7, 13},
			axes:         axes2DFwd,
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:            "2D_Fwd_StridedDilatedOddChannels",
			inputDims:       []int{2, 11, 13, 5},
			kernelDims:      []int{3, 3, 5, 19},
			axes:            axes2DFwd,
			strides:         []int{2, 2},
			paddings:        [][2]int{{1, 2}, {2, 1}},
			kernelDilations: []int{2, 2},
			expectedKind:    conv.Conv2DStandard,
		},

		// 2D VJP wrt Input (Transposed Kernel + Input Dilation)
		{
			name:             "2D_VJPInput_MNIST_Conv2",
			inputDims:        []int{4, 14, 14, 64},
			kernelDims:       []int{3, 3, 32, 64},
			axes:             axes2DVJPInput,
			paddings:         [][2]int{{1, 1}, {1, 1}},
			expectedKind:     conv.Conv2DStandard,
			expectTransposed: true,
		},
		{
			name:             "2D_VJPInput_StridedInputDilation",
			inputDims:        []int{2, 6, 7, 19},
			kernelDims:       []int{3, 3, 7, 19},
			axes:             axes2DVJPInput,
			paddings:         [][2]int{{2, 1}, {1, 2}},
			inputDilations:   []int{2, 2},
			expectedKind:     conv.Conv2DStandard,
			expectTransposed: true,
		},

		// 2D VJP wrt Kernel (Outer-Product Kernel Gradient)
		{
			name:            "2D_VJPKernel_MNIST_Conv1_Cin1",
			inputDims:       []int{4, 28, 28, 1},
			kernelDims:      []int{4, 28, 28, 32},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{1, 1},
			expectedKind:    conv.Conv2DKernelGrad,
		},
		{
			name:            "2D_VJPKernel_MNIST_Conv2_Cin32_Cout64",
			inputDims:       []int{4, 14, 14, 32},
			kernelDims:      []int{4, 14, 14, 64},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{1, 1},
			expectedKind:    conv.Conv2DKernelGrad,
		},
		{
			name:            "2D_VJPKernel_OddChannels_Strided",
			inputDims:       []int{3, 15, 17, 11},
			kernelDims:      []int{3, 8, 9, 27},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{2, 2},
			expectedKind:    conv.Conv2DKernelGrad,
		},
		{
			name:            "2D_VJPKernel_LargeChannels35x50",
			inputDims:       []int{2, 8, 8, 35},
			kernelDims:      []int{2, 8, 8, 50},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{1, 1},
			expectedKind:    conv.Conv2DKernelGrad,
		},
		{
			name:         "2D_Fwd_LargeSpatial64x64_Direct2D",
			inputDims:    []int{4, 64, 64, 16},
			kernelDims:   []int{3, 3, 16, 32},
			axes:         axes2DFwd,
			strides:      []int{1, 1},
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:         "2D_Fwd_Direct2D_OddWidth13x13_OddCols37",
			inputDims:    []int{4, 13, 13, 11},
			kernelDims:   []int{3, 3, 11, 37},
			axes:         axes2DFwd,
			strides:      []int{1, 1},
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:         "2D_Fwd_Direct2D_Spatial16x16_Cols64",
			inputDims:    []int{8, 16, 16, 32},
			kernelDims:   []int{3, 3, 32, 64},
			axes:         axes2DFwd,
			strides:      []int{1, 1},
			paddings:     [][2]int{{1, 1}, {1, 1}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:            "2D_VJPKernel_LargeBatchSpatial_SlicedReduction",
			inputDims:       []int{16, 64, 64, 16},
			kernelDims:      []int{16, 64, 64, 32},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{1, 1},
			expectedKind:    conv.Conv2DKernelGrad,
		},
		{
			name:            "2D_VJPKernel_SmallBatchLargeSpatial128x128_SlicedReduction",
			inputDims:       []int{2, 128, 128, 16},
			kernelDims:      []int{2, 128, 128, 32},
			axes:            axes2DVJPKernel,
			strides:         []int{1, 1},
			paddings:        [][2]int{{1, 1}, {1, 1}},
			kernelDilations: []int{1, 1},
			expectedKind:    conv.Conv2DKernelGrad,
		},

		// 1D Convolutions (Forward, VJP wrt Input, VJP wrt Kernel)
		{
			name:         "1D_Fwd_Standard",
			inputDims:    []int{4, 33, 12},
			kernelDims:   []int{5, 12, 28},
			axes:         axes1DFwd,
			strides:      []int{2},
			paddings:     [][2]int{{2, 2}},
			expectedKind: conv.Conv2DStandard,
		},
		{
			name:             "1D_VJPInput",
			inputDims:        []int{3, 17, 25},
			kernelDims:       []int{3, 9, 25},
			axes:             axes1DVJPInput,
			paddings:         [][2]int{{1, 1}},
			inputDilations:   []int{2},
			expectedKind:     conv.Conv2DStandard,
			expectTransposed: true,
		},
		{
			name:            "1D_VJPKernel",
			inputDims:       []int{3, 25, 14},
			kernelDims:      []int{3, 25, 22},
			axes:            axes1DVJPKernel,
			strides:         []int{1},
			paddings:        [][2]int{{2, 2}},
			kernelDilations: []int{1},
			expectedKind:    conv.Conv2DKernelGrad,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			builder := backend.Builder(tc.name)
			fn := builder.Main()
			inShape := shapes.Make(dtypes.Float32, tc.inputDims...)
			kerShape := shapes.Make(dtypes.Float32, tc.kernelDims...)
			inOp, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatalf("Parameter x failed: %+v", err)
			}
			kerOp, err := fn.Parameter("k", kerShape, nil)
			if err != nil {
				t.Fatalf("Parameter k failed: %+v", err)
			}
			outOp, err := fn.ConvGeneral(
				inOp, kerOp, tc.axes,
				tc.strides, tc.paddings,
				tc.inputDilations, tc.kernelDilations,
				1, 1,
			)
			if err != nil {
				t.Fatalf("ConvGeneral build failed: %+v", err)
			}
			convNode := outOp.(*gobackend.Node)
			p := conv.GetConv2DParams(convNode)
			if p.Kind != tc.expectedKind {
				t.Fatalf("expected Conv2DKind %v, got %v", tc.expectedKind, p.Kind)
			}
			if p.Is1x1Unit != tc.expectIs1x1Unit {
				t.Fatalf("expected Is1x1Unit=%v, got %v", tc.expectIs1x1Unit, p.Is1x1Unit)
			}
			if p.IsKernelTransposed != tc.expectTransposed {
				t.Fatalf("expected IsKernelTransposed=%v, got %v", tc.expectTransposed, p.IsKernelTransposed)
			}

			inBuf := makeDeterministicBuffer(t, backend, inShape, 1.0)
			defer backend.PutBuffer(inBuf)
			kerBuf := makeDeterministicBuffer(t, backend, kerShape, 2.0)
			defer backend.PutBuffer(kerBuf)

			inputs := []*gobackend.Buffer{inBuf, kerBuf}
			owned := []bool{false, false}

			wantBuf, err := conv.ExecConvGeneral(backend, convNode, inputs, owned)
			if err != nil {
				t.Fatalf("ExecConvGeneral failed: %+v", err)
			}
			defer backend.PutBuffer(wantBuf)

			neonBuf, err := execConvGeneralNEON(backend, convNode, inputs, owned)
			if err != nil {
				t.Fatalf("execConvGeneralNEON failed: %+v", err)
			}
			defer backend.PutBuffer(neonBuf)
			compareConvBuffers(t, "NEON", neonBuf, wantBuf, 2e-4)

			if gobackend.IsSMEAllowed {
				smeBuf, err := execConvGeneralSME(backend, convNode, inputs, owned)
				if err != nil {
					t.Fatalf("execConvGeneralSME failed: %+v", err)
				}
				defer backend.PutBuffer(smeBuf)
				compareConvBuffers(t, "SME", smeBuf, wantBuf, 2e-4)
				compareConvBuffers(t, "SME_vs_NEON", smeBuf, neonBuf, 1e-5)
			}
		})
	}
}

func TestConvKernelGradSME32x32DirectEdgeSizes(t *testing.T) {
	if !gobackend.IsSMEAllowed {
		t.Skip("ARM64 SME is not supported or allowed on this host")
	}

	const (
		batchSize = 2
		numY      = 3
		numX      = 5
		inC       = 35
		outC      = 37
	)
	x := make([]float32, batchSize*numY*numX*inC)
	v := make([]float32, batchSize*numY*numX*outC)
	for i := range x {
		x[i] = float32((i%41)-20) * 0.05
	}
	for i := range v {
		v[i] = float32((i%37)-18) * 0.05
	}

	xStep := inC
	vStep := outC
	xYStride := numX * inC
	vYStride := numX * outC
	xBatchStride := numY * xYStride
	vBatchStride := numY * vYStride

	for _, validRows := range []int{1, 3, 15, 16, 17, 31, 32} {
		for _, validCols := range []int{1, 5, 15, 16, 17, 31, 32} {
			t.Run(fmt.Sprintf("r%d_c%d", validRows, validCols), func(t *testing.T) {
				got := make([]float32, inC*outC)
				want := make([]float32, inC*outC)
				for i := range got {
					got[i] = -999.0
					want[i] = -999.0
				}

				for r := range validRows {
					for c := range validCols {
						var sum float32
						for b := range batchSize {
							for y := range numY {
								for ix := range numX {
									xv := x[b*xBatchStride+y*xYStride+ix*xStep+r]
									vv := v[b*vBatchStride+y*vYStride+ix*vStep+c]
									sum += xv * vv
								}
							}
						}
						want[r*outC+c] = sum
					}
				}

				ConvKernelGradSME32x32Float32Asm(
					unsafe.Pointer(&x[0]),
					unsafe.Pointer(&v[0]),
					unsafe.Pointer(&got[0]),
					1, numY, numX,
					xBatchStride*4, vBatchStride*4,
					xYStride*4, vYStride*4,
					xStep*4, vStep*4,
					outC*4,
					validRows, validCols, 0,
				)
				ConvKernelGradSME32x32Float32Asm(
					unsafe.Pointer(&x[xBatchStride]),
					unsafe.Pointer(&v[vBatchStride]),
					unsafe.Pointer(&got[0]),
					batchSize-1, numY, numX,
					xBatchStride*4, vBatchStride*4,
					xYStride*4, vYStride*4,
					xStep*4, vStep*4,
					outC*4,
					validRows, validCols, 1,
				)

				for i := range got {
					diff := math.Abs(float64(got[i] - want[i]))
					if diff > 1e-4 {
						t.Fatalf("idx (%d, %d): got %v, want %v (diff %v)",
							i/outC, i%outC, got[i], want[i], diff)
					}
				}
			})
		}
	}
}

// TestConvSMEConcurrencyAndContention is a regression test for issue #108:
// concurrent Conv ops (inter-op parallel or concurrent Execute calls) under SME
// cluster contention must never drop all workers and return unwritten or zero buffers.
func TestConvSMEConcurrencyAndContention(t *testing.T) {
	if !gobackend.IsSMEAllowed {
		t.Skip("ARM64 SME is not supported or allowed on this host")
	}

	bIntf, err := gobackend.New("")
	if err != nil {
		t.Fatalf("gobackend.New failed: %+v", err)
	}
	backend := bIntf.(*gobackend.Backend)
	defer backend.Finalize()

	axesFwd := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  2,
		KernelOutputChannels: 3,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}

	// 1. Concurrent Conv2DStandard (both 3x3 and 1x1) across goroutines while holding
	// cluster SME locks on background workers to simulate heavy SME contention.
	for _, tc := range []struct {
		name  string
		inC   int
		outC  int
		kSize int
		pad   [][2]int
	}{
		{"3x3_Direct2D", 32, 64, 3, [][2]int{{1, 1}, {1, 1}}},
		{"1x1_Unit", 64, 64, 1, nil},
	} {
		t.Run("Standard_"+tc.name, func(t *testing.T) {
			inShape := shapes.Make(dtypes.Float32, 1, 64, 128, tc.inC)
			kerShape := shapes.Make(dtypes.Float32, tc.kSize, tc.kSize, tc.inC, tc.outC)

			builder := backend.Builder("conv_std_concurrent_" + tc.name)
			fn := builder.Main()
			inOp, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			kerOp, err := fn.Parameter("k", kerShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			outOp, err := fn.ConvGeneral(inOp, kerOp, axesFwd, []int{1, 1}, tc.pad, nil, nil, 1, 1)
			if err != nil {
				t.Fatal(err)
			}
			convNode := outOp.(*gobackend.Node)

			inBuf := makeDeterministicBuffer(t, backend, inShape, 1.0)
			defer backend.PutBuffer(inBuf)
			kerBuf := makeDeterministicBuffer(t, backend, kerShape, 2.0)
			defer backend.PutBuffer(kerBuf)

			inputs := []*gobackend.Buffer{inBuf, kerBuf}
			owned := []bool{false, false}

			wantBuf, err := execConvGeneralNEON(backend, convNode, inputs, owned)
			if err != nil {
				t.Fatalf("execConvGeneralNEON failed: %+v", err)
			}
			defer backend.PutBuffer(wantBuf)

			// Run concurrently across 6 goroutines for several rounds.
			const numGoroutines = 6
			const numRounds = 5
			var wg sync.WaitGroup
			for g := range numGoroutines {
				wg.Add(1)
				go func(gid int) {
					defer wg.Done()
					for r := range numRounds {
						gotBuf, err := execConvGeneralSME(backend, convNode, inputs, owned)
						if err != nil {
							t.Errorf("goroutine %d round %d: execConvGeneralSME failed: %+v", gid, r, err)
							return
						}
						if err := checkConvBuffers(fmt.Sprintf("g%d_r%d", gid, r), gotBuf, wantBuf, 1e-4); err != nil {
							t.Error(err)
							backend.PutBuffer(gotBuf)
							return
						}
						backend.PutBuffer(gotBuf)
					}
				}(g)
			}
			wg.Wait()
		})
	}

	// 2. Conv2DKernelGrad under SME cluster contention (previously risked dropping all workers
	// via remainingWorkers when SaturateUpTo ran fewer helpers than maxWorkers or SME was busy).
	t.Run("KernelGrad_Contention", func(t *testing.T) {
		axesVJP := compute.ConvolveAxesConfig{
			InputBatch:           3,
			InputSpatial:         []int{1, 2},
			InputChannels:        0,
			KernelSpatial:        []int{1, 2},
			KernelInputChannels:  0,
			KernelOutputChannels: 3,
			OutputBatch:          2,
			OutputSpatial:        []int{0, 1},
			OutputChannels:       3,
		}
		inShape := shapes.Make(dtypes.Float32, 4, 32, 32, 32)
		kerShape := shapes.Make(dtypes.Float32, 4, 32, 32, 64)
		builder := backend.Builder("conv_kgrad_concurrent")
		fn := builder.Main()
		inOp, err := fn.Parameter("x", inShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		kerOp, err := fn.Parameter("k", kerShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		outOp, err := fn.ConvGeneral(inOp, kerOp, axesVJP, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, nil, nil, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		convNode := outOp.(*gobackend.Node)

		inBuf := makeDeterministicBuffer(t, backend, inShape, 0.5)
		defer backend.PutBuffer(inBuf)
		kerBuf := makeDeterministicBuffer(t, backend, kerShape, 1.5)
		defer backend.PutBuffer(kerBuf)

		inputs := []*gobackend.Buffer{inBuf, kerBuf}
		owned := []bool{false, false}

		wantBuf, err := execConvGeneralNEON(backend, convNode, inputs, owned)
		if err != nil {
			t.Fatalf("execConvGeneralNEON failed: %+v", err)
		}
		defer backend.PutBuffer(wantBuf)

		// Occupy SME locks from helper goroutines while executing ConvKernelGradSME.
		stopCh := make(chan struct{})
		var lockWg sync.WaitGroup
		for range runtime.GOMAXPROCS(0) {
			lockWg.Add(1)
			go func() {
				defer lockWg.Done()
				runtime.LockOSThread()
				defer runtime.UnlockOSThread()
				cl, ok, _ := simdarch.AcquireSME()
				if ok {
					defer simdarch.ReleaseSME(cl)
				}
				<-stopCh
			}()
		}

		// Yield briefly so lock holders acquire SME before we run concurrent rounds.
		for range 8 {
			runtime.Gosched()
		}
		var execWg sync.WaitGroup
		for g := range 4 {
			execWg.Add(1)
			go func(gid int) {
				defer execWg.Done()
				for r := range 4 {
					gotBuf, err := execConvGeneralSME(backend, convNode, inputs, owned)
					if err != nil {
						t.Errorf("goroutine %d round %d: execConvGeneralSME failed: %+v", gid, r, err)
						return
					}
					if err := checkConvBuffers(fmt.Sprintf("kgrad_g%d_r%d", gid, r), gotBuf, wantBuf, 2e-4); err != nil {
						t.Error(err)
						backend.PutBuffer(gotBuf)
						return
					}
					backend.PutBuffer(gotBuf)
				}
			}(g)
		}
		execWg.Wait()
		close(stopCh)
		lockWg.Wait()
	})
}
