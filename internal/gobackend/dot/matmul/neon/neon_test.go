// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build arm64 && goexperiment.simd && go1.27

package neon_test

import (
	"fmt"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	_ "github.com/gomlx/compute/internal/gobackend/defaultpkgs"
	"github.com/gomlx/compute/internal/gobackend/dot"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul"
	"github.com/gomlx/compute/internal/gobackend/dot/matmul/neon"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/backendtest"
	"github.com/gomlx/compute/support/testutil"
)

func TestNEON(t *testing.T) {
	if !gobackend.IsNEONAllowed {
		t.Skip("ARM64 NEON is not supported or allowed on this host")
	}

	origUseAsm := neon.NEONUseAsm
	origF32 := neon.NEONParamsFloat32
	origF16 := neon.NEONParamsFloat16
	origBF16 := neon.NEONParamsBFloat16
	origF64 := neon.NEONParamsFloat64
	defer func() {
		neon.NEONUseAsm = origUseAsm
		neon.NEONParamsFloat32 = origF32
		neon.NEONParamsFloat16 = origF16
		neon.NEONParamsBFloat16 = origBF16
		neon.NEONParamsFloat64 = origF64
		dot.ResetTestRegistrations()
		matmul.ForceSmallVariant = false
		matmul.ForceLargeVariant = false
	}()
	dot.ResetTestRegistrations()
	neon.RegisterNEONForTests()

	backend := compute.MustNew()
	defer backend.Finalize()

	t.Run("Small", func(t *testing.T) {
		matmul.ForceSmallVariant = true
		matmul.ForceLargeVariant = false
		backendtest.TestDotGeneral(t, backend)
	})

	t.Run("Large/Asm_8x8", func(t *testing.T) {
		neon.NEONUseAsm = true
		neon.NEONParamsFloat32.LHSL1KernelRows, neon.NEONParamsFloat32.RHSL1KernelCols = 8, 8
		neon.NEONParamsFloat16.LHSL1KernelRows, neon.NEONParamsFloat16.RHSL1KernelCols = 8, 8
		neon.NEONParamsBFloat16.LHSL1KernelRows, neon.NEONParamsBFloat16.RHSL1KernelCols = 8, 8
		neon.NEONParamsFloat64.LHSL1KernelRows, neon.NEONParamsFloat64.RHSL1KernelCols = 8, 4
		matmul.ForceSmallVariant = false
		matmul.ForceLargeVariant = true
		backendtest.TestDotGeneral(t, backend)
	})

	t.Run("Large/Asm_4x16", func(t *testing.T) {
		neon.NEONUseAsm = true
		neon.NEONParamsFloat32.LHSL1KernelRows, neon.NEONParamsFloat32.RHSL1KernelCols = 4, 16
		neon.NEONParamsFloat16.LHSL1KernelRows, neon.NEONParamsFloat16.RHSL1KernelCols = 4, 16
		neon.NEONParamsBFloat16.LHSL1KernelRows, neon.NEONParamsBFloat16.RHSL1KernelCols = 4, 16
		neon.NEONParamsFloat64.LHSL1KernelRows, neon.NEONParamsFloat64.RHSL1KernelCols = 4, 8
		matmul.ForceSmallVariant = false
		matmul.ForceLargeVariant = true
		backendtest.TestDotGeneral(t, backend)
	})

	t.Run("Large/GoSIMD_4x16", func(t *testing.T) {
		neon.NEONUseAsm = false
		neon.NEONParamsFloat32.LHSL1KernelRows, neon.NEONParamsFloat32.RHSL1KernelCols = 4, 16
		neon.NEONParamsFloat16.LHSL1KernelRows, neon.NEONParamsFloat16.RHSL1KernelCols = 4, 16
		neon.NEONParamsBFloat16.LHSL1KernelRows, neon.NEONParamsBFloat16.RHSL1KernelCols = 4, 16
		neon.NEONParamsFloat64.LHSL1KernelRows, neon.NEONParamsFloat64.RHSL1KernelCols = 4, 8
		matmul.ForceSmallVariant = false
		matmul.ForceLargeVariant = true
		backendtest.TestDotGeneral(t, backend)
	})

	t.Run("Large/GoSIMD_8x8", func(t *testing.T) {
		neon.NEONUseAsm = false
		neon.NEONParamsFloat32.LHSL1KernelRows, neon.NEONParamsFloat32.RHSL1KernelCols = 8, 8
		neon.NEONParamsFloat16.LHSL1KernelRows, neon.NEONParamsFloat16.RHSL1KernelCols = 8, 8
		neon.NEONParamsBFloat16.LHSL1KernelRows, neon.NEONParamsBFloat16.RHSL1KernelCols = 8, 8
		neon.NEONParamsFloat64.LHSL1KernelRows, neon.NEONParamsFloat64.RHSL1KernelCols = 8, 4
		matmul.ForceSmallVariant = false
		matmul.ForceLargeVariant = true
		backendtest.TestDotGeneral(t, backend)
	})

	if gobackend.IsSMEAllowed {
		t.Run("SME", func(t *testing.T) {
			origSMEF32 := neon.SMEParamsFloat32
			origSMEF16 := neon.SMEParamsFloat16
			origSMEBF16 := neon.SMEParamsBFloat16
			origSMEF64 := neon.SMEParamsFloat64
			defer func() {
				neon.SMEParamsFloat32 = origSMEF32
				neon.SMEParamsFloat16 = origSMEF16
				neon.SMEParamsBFloat16 = origSMEBF16
				neon.SMEParamsFloat64 = origSMEF64
			}()
			dot.ResetTestRegistrations()
			neon.RegisterSMEForTests()
			neon.NEONUseAsm = true

			t.Run("DefaultRouter", func(t *testing.T) {
				matmul.ForceSmallVariant = false
				matmul.ForceLargeVariant = false
				backendtest.TestDotGeneral(t, backend)
			})

			t.Run("Large_32x32", func(t *testing.T) {
				neon.SMEParamsFloat32.LHSL1KernelRows, neon.SMEParamsFloat32.RHSL1KernelCols = 32, 32
				neon.SMEParamsFloat16.LHSL1KernelRows, neon.SMEParamsFloat16.RHSL1KernelCols = 32, 32
				neon.SMEParamsBFloat16.LHSL1KernelRows, neon.SMEParamsBFloat16.RHSL1KernelCols = 32, 32
				neon.SMEParamsFloat64.LHSL1KernelRows, neon.SMEParamsFloat64.RHSL1KernelCols = 16, 16
				matmul.ForceSmallVariant = false
				matmul.ForceLargeVariant = true
				backendtest.TestDotGeneral(t, backend)
			})

			t.Run("Large_16x16", func(t *testing.T) {
				neon.SMEParamsFloat32.LHSL1KernelRows, neon.SMEParamsFloat32.RHSL1KernelCols = 16, 16
				neon.SMEParamsFloat16.LHSL1KernelRows, neon.SMEParamsFloat16.RHSL1KernelCols = 16, 16
				neon.SMEParamsBFloat16.LHSL1KernelRows, neon.SMEParamsBFloat16.RHSL1KernelCols = 16, 16
				neon.SMEParamsFloat64.LHSL1KernelRows, neon.SMEParamsFloat64.RHSL1KernelCols = 8, 8
				matmul.ForceSmallVariant = false
				matmul.ForceLargeVariant = true
				backendtest.TestDotGeneral(t, backend)
			})
		})
	}
}

// TestSMELargeM1TailRemainder is a regression test for the issue #108 comment panic:
// when M > 1 has M % LHSL1KernelRows == 1 (producing a 1-row tail work item) and
// N % RHSL1KernelCols != 0 on the SME large kernel path, temp output buffers must be
// allocated (or useM1Direct safely guarded) instead of slicing capacity-0 packedOutput.
func TestSMELargeM1TailRemainder(t *testing.T) {
	if !gobackend.IsSMEAllowed {
		t.Skip("ARM64 SME is not supported or allowed on this host")
	}

	origForceSmall := matmul.ForceSmallVariant
	origForceLarge := matmul.ForceLargeVariant
	origUseAsm := neon.NEONUseAsm
	defer func() {
		matmul.ForceSmallVariant = origForceSmall
		matmul.ForceLargeVariant = origForceLarge
		neon.NEONUseAsm = origUseAsm
		dot.ResetTestRegistrations()
	}()
	dot.ResetTestRegistrations()
	neon.RegisterSMEForTests()
	neon.NEONUseAsm = true
	matmul.ForceSmallVariant = false
	matmul.ForceLargeVariant = true

	backend := compute.MustNew()
	defer backend.Finalize()

	runCase := func(t *testing.T, dtype dtypes.DType, m, k, n int, tol float64) {
		t.Helper()
		lhsF32 := make([]float32, m*k)
		rhsF32 := make([]float32, k*n)
		for i := range lhsF32 {
			lhsF32[i] = float32((i%23)-11) * 0.05
		}
		for i := range rhsF32 {
			rhsF32[i] = float32((i%19)-9) * 0.05
		}

		var lhsAny, rhsAny any
		switch dtype {
		case dtypes.Float32:
			lhsAny, rhsAny = lhsF32, rhsF32
		case dtypes.Float64:
			lhs64 := make([]float64, len(lhsF32))
			for i, v := range lhsF32 {
				lhs64[i] = float64(v)
			}
			rhs64 := make([]float64, len(rhsF32))
			for i, v := range rhsF32 {
				rhs64[i] = float64(v)
			}
			lhsAny, rhsAny = lhs64, rhs64
		case dtypes.BFloat16:
			lhsBF := make([]bfloat16.BFloat16, len(lhsF32))
			for i, v := range lhsF32 {
				lhsBF[i] = bfloat16.FromFloat32(v)
				lhsF32[i] = lhsBF[i].Float32()
			}
			rhsBF := make([]bfloat16.BFloat16, len(rhsF32))
			for i, v := range rhsF32 {
				rhsBF[i] = bfloat16.FromFloat32(v)
				rhsF32[i] = rhsBF[i].Float32()
			}
			lhsAny, rhsAny = lhsBF, rhsBF
		case dtypes.Float16:
			lhsF16 := make([]float16.Float16, len(lhsF32))
			for i, v := range lhsF32 {
				lhsF16[i] = float16.FromFloat32(v)
				lhsF32[i] = lhsF16[i].Float32()
			}
			rhsF16 := make([]float16.Float16, len(rhsF32))
			for i, v := range rhsF32 {
				rhsF16[i] = float16.FromFloat32(v)
				rhsF32[i] = rhsF16[i].Float32()
			}
			lhsAny, rhsAny = lhsF16, rhsF16
		default:
			t.Fatalf("unsupported dtype %s", dtype)
		}

		want := make([]float64, m*n)
		for row := range m {
			for col := range n {
				var sum float64
				for kk := range k {
					sum += float64(lhsF32[row*k+kk]) * float64(rhsF32[kk*n+col])
				}
				want[row*n+col] = sum
			}
		}

		lhsShape := shapes.Make(dtype, m, k)
		rhsShape := shapes.Make(dtype, k, n)
		builder := backend.Builder("sme_m1_tail")
		fn := builder.Main()
		lhsOp, err := fn.Parameter("lhs", lhsShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		rhsOp, err := fn.Parameter("rhs", rhsShape, nil)
		if err != nil {
			t.Fatal(err)
		}
		outOp, err := fn.DotGeneral(lhsOp, []int{1}, nil, rhsOp, []int{0}, nil, compute.DotGeneralConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{outOp}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		lhsBuf, err := backend.BufferFromFlatData(0, lhsAny, lhsShape)
		if err != nil {
			t.Fatal(err)
		}
		defer lhsBuf.Finalize()
		rhsBuf, err := backend.BufferFromFlatData(0, rhsAny, rhsShape)
		if err != nil {
			t.Fatal(err)
		}
		defer rhsBuf.Finalize()

		for round := range 5 {
			outs, err := exec.Execute([]compute.Buffer{lhsBuf, rhsBuf}, []bool{false, false}, 0)
			if err != nil {
				t.Fatalf("round %d Execute failed: %+v", round, err)
			}
			got64 := make([]float64, m*n)
			switch dtype {
			case dtypes.Float64:
				if err := outs[0].ToFlatData(got64); err != nil {
					t.Fatal(err)
				}
			case dtypes.Float32:
				got32 := make([]float32, m*n)
				if err := outs[0].ToFlatData(got32); err != nil {
					t.Fatal(err)
				}
				for i, v := range got32 {
					got64[i] = float64(v)
				}
			case dtypes.BFloat16:
				gotBF := make([]bfloat16.BFloat16, m*n)
				if err := outs[0].ToFlatData(gotBF); err != nil {
					t.Fatal(err)
				}
				for i, v := range gotBF {
					got64[i] = float64(v.Float32())
				}
			case dtypes.Float16:
				gotF16 := make([]float16.Float16, m*n)
				if err := outs[0].ToFlatData(gotF16); err != nil {
					t.Fatal(err)
				}
				for i, v := range gotF16 {
					got64[i] = float64(v.Float32())
				}
			}
			outs[0].Finalize()
			if ok, diff := testutil.IsInDelta(want, got64, tol); !ok {
				t.Fatalf("round %d mismatch: %s", round, diff)
			}
		}
	}

	for _, tc := range []struct {
		dtype   dtypes.DType
		m, k, n int
		tol     float64
	}{
		{dtypes.Float32, 33, 128, 48, 1e-4},
		{dtypes.Float32, 65, 128, 48, 1e-4},
		{dtypes.Float32, 65, 512, 48, 1e-4},
		{dtypes.Float32, 97, 256, 17, 1e-4},
		{dtypes.BFloat16, 65, 128, 48, 2e-2},
		{dtypes.BFloat16, 65, 512, 48, 2e-2},
		{dtypes.Float16, 65, 128, 48, 1e-2},
		{dtypes.Float64, 65, 128, 24, 1e-10},
		{dtypes.Float64, 65, 512, 24, 1e-10},
	} {
		t.Run(fmt.Sprintf("%s_%dx%dx%d", tc.dtype, tc.m, tc.k, tc.n), func(t *testing.T) {
			runCase(t, tc.dtype, tc.m, tc.k, tc.n, tc.tol)
		})
	}
}
