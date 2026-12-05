// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package shapeinference

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
)

func TestFusedActivation(t *testing.T) {
	t.Run("StandardActivations", func(t *testing.T) {
		x := S(F32, 2, 3, 4)
		acts := []compute.ActivationType{
			compute.ActivationNone,
			compute.ActivationRelu,
			compute.ActivationSigmoid,
			compute.ActivationHardSigmoid,
			compute.ActivationLeakyRelu,
			compute.ActivationSelu,
			compute.ActivationSilu,
			compute.ActivationHardSwish,
			compute.ActivationTanh,
			compute.ActivationGelu,
			compute.ActivationGeluApproximate,
			compute.ActivationSoftplus,
		}
		for _, act := range acts {
			cfg := compute.ActivationConfig{Type: act}
			out, err := FusedActivation(x, cfg)
			if err != nil {
				t.Fatalf("unexpected error for %s: %+v", act, err)
			}
			if !out.Equal(x) {
				t.Fatalf("expected %s, got %s", x, out)
			}
		}
	})

	t.Run("SwiGLU", func(t *testing.T) {
		x := S(F32, 2, 3, 8)
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}
		out, err := FusedActivation(x, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		expected := S(F32, 2, 3, 4)
		if !out.Equal(expected) {
			t.Fatalf("expected %s, got %s", expected, out)
		}
	})

	t.Run("SwiGLUOddLastDim", func(t *testing.T) {
		x := S(F32, 2, 3, 7)
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}
		_, err := FusedActivation(x, cfg)
		if err == nil {
			t.Fatalf("expected error for odd last dim, got nil")
		}
	})

	t.Run("SwiGLUScalar", func(t *testing.T) {
		x := S(F32)
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}
		_, err := FusedActivation(x, cfg)
		if err == nil {
			t.Fatalf("expected error for scalar SwiGLU, got nil")
		}
	})
	t.Run("SwiGLUStaticLastDimDynamicBatch", func(t *testing.T) {
		x := SD(F32, []int{-1, 8}, []string{"batch", ""})
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}
		out, err := FusedActivation(x, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		expected := SD(F32, []int{-1, 4}, []string{"batch", ""})
		if !out.Equal(expected) {
			t.Fatalf("expected %s, got %s", expected, out)
		}
	})

	t.Run("SwiGLUDynamicLastDimRejected", func(t *testing.T) {
		x := SD(F32, []int{2, -1}, []string{"", "features"})
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}
		_, err := FusedActivation(x, cfg)
		if err == nil {
			t.Fatalf("expected error when SwiGLU last dim is dynamic, got nil")
		}
	})

	t.Run("SoftplusBetaValidation", func(t *testing.T) {
		x := S(F32, 2, 3)
		for _, validBeta := range []float64{0, 0.5, 1.0, 2.5} {
			out, err := FusedActivation(x, compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: validBeta})
			if err != nil {
				t.Fatalf("unexpected error for beta=%v: %+v", validBeta, err)
			}
			if !out.Equal(x) {
				t.Fatalf("expected %s, got %s", x, out)
			}
		}
		for _, badBeta := range []float64{-0.1, math.NaN(), math.Inf(1), math.Inf(-1)} {
			if _, err := FusedActivation(x, compute.ActivationConfig{Type: compute.ActivationSoftplus, Beta: badBeta}); err == nil {
				t.Fatalf("expected error for invalid Softplus beta=%v, got nil", badBeta)
			}
		}
	})
}

func TestFusedActivationVJP(t *testing.T) {
	t.Run("StandardWithoutX", func(t *testing.T) {
		y := S(F32, 2, 4)
		dOutput := S(F32, 2, 4)
		cfg := compute.ActivationConfig{Type: compute.ActivationRelu}

		out, err := FusedActivationVJP(y, shapes.Invalid(), dOutput, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		if !out.Equal(dOutput) {
			t.Fatalf("expected %s, got %s", dOutput, out)
		}
	})

	t.Run("DynamicStandardVJP", func(t *testing.T) {
		x := SD(F32, []int{-1, 4}, []string{"batch", ""})
		dOutput := SD(F32, []int{-1, 4}, []string{"batch", ""})
		cfg := compute.ActivationConfig{Type: compute.ActivationRelu}

		out, err := FusedActivationVJP(shapes.Invalid(), x, dOutput, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		if !out.Equal(x) {
			t.Fatalf("expected %s, got %s", x, out)
		}
	})

	t.Run("RequiresInputRequiresX", func(t *testing.T) {
		y := S(F32, 2, 4)
		x := S(F32, 2, 4)
		dOutput := S(F32, 2, 4)
		for _, act := range []compute.ActivationType{compute.ActivationGelu, compute.ActivationSilu, compute.ActivationSoftplus} {
			cfg := compute.ActivationConfig{Type: act}

			_, err := FusedActivationVJP(y, shapes.Invalid(), dOutput, cfg)
			if err == nil {
				t.Fatalf("expected error when x is missing for %s, got nil", act)
			}

			out, err := FusedActivationVJP(y, x, dOutput, cfg)
			if err != nil {
				t.Fatalf("unexpected error for %s: %+v", act, err)
			}
			if !out.Equal(x) {
				t.Fatalf("expected %s, got %s", x, out)
			}
		}

		// Softplus VJP rejects invalid beta.
		if _, err := FusedActivationVJP(y, x, dOutput, compute.ActivationConfig{
			Type: compute.ActivationSoftplus,
			Beta: -1.0,
		}); err == nil {
			t.Fatalf("expected error for negative Softplus beta in VJP, got nil")
		}
	})

	t.Run("SwiGLUVJP", func(t *testing.T) {
		x := S(F32, 2, 8)
		y := S(F32, 2, 4)
		dOutput := S(F32, 2, 4)
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}

		out, err := FusedActivationVJP(y, x, dOutput, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		if !out.Equal(x) {
			t.Fatalf("expected %s, got %s", x, out)
		}
	})

	t.Run("SwiGLUVJPDynamicBatch", func(t *testing.T) {
		x := SD(F32, []int{-1, 8}, []string{"batch", ""})
		dOutput := SD(F32, []int{-1, 4}, []string{"batch", ""})
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}

		out, err := FusedActivationVJP(shapes.Invalid(), x, dOutput, cfg)
		if err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
		if !out.Equal(x) {
			t.Fatalf("expected %s, got %s", x, out)
		}
	})

	t.Run("SwiGLUVJPDynamicLastDimRejected", func(t *testing.T) {
		x := SD(F32, []int{2, -1}, []string{"", "features"})
		dOutput := SD(F32, []int{2, 4}, []string{"", "features"})
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}

		_, err := FusedActivationVJP(shapes.Invalid(), x, dOutput, cfg)
		if err == nil {
			t.Fatalf("expected error when SwiGLU VJP x has dynamic last dim, got nil")
		}
	})

	t.Run("SwiGLUVJPMismatch", func(t *testing.T) {
		x := S(F32, 2, 8)
		dOutput := S(F32, 2, 5) // incompatible (should be 4)
		cfg := compute.ActivationConfig{Type: compute.ActivationSwiGLU}

		_, err := FusedActivationVJP(shapes.Invalid(), x, dOutput, cfg)
		if err == nil {
			t.Fatalf("expected error for SwiGLU VJP dim mismatch, got nil")
		}
	})
}
