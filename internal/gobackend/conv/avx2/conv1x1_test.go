// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build amd64 && goexperiment.simd && go1.27

package avx2

import (
	"math"
	"math/rand/v2"
	"testing"
	"unsafe"

	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/conv"
)

func TestConv1x1DirectFloat32AVX2(t *testing.T) {
	if !gobackend.IsAVX2Allowed {
		t.Skip("AVX2 is not supported or allowed on this host")
	}

	rng := rand.New(rand.NewPCG(2026, 256))
	nColsCases := []int{8, 16, 24, 32, 48, 64, 72}
	kLenCases := []int{1, 2, 3, 4, 5, 16, 33, 64}

	type postMode struct {
		name         string
		withBias     bool
		scalarBias   bool
		withResidual bool
		actKind      int
	}
	postModes := []postMode{
		{"None", false, false, false, conv.Conv1x1DirectActNone},
		{"Bias_Relu", true, false, false, conv.Conv1x1DirectActRelu},
		{"ScalarBias_Clamp", true, true, false, conv.Conv1x1DirectActClamp},
		{"Bias_Res_Clamp", true, false, true, conv.Conv1x1DirectActClamp},
	}

	for _, pm := range postModes {
		t.Run(pm.name, func(t *testing.T) {
			for mRows := 1; mRows <= 4; mRows++ {
				for _, nCols := range nColsCases {
					for _, kLen := range kLenCases {
						rhsStride := nCols + 5
						outStride := nCols + 9

						packedW := make([]float32, kLen*4)
						for k := range kLen {
							for r := range mRows {
								packedW[k*4+r] = (rng.Float32() - 0.5) * 2
							}
						}
						rhs := make([]float32, kLen*rhsStride)
						for i := range rhs {
							rhs[i] = (rng.Float32() - 0.5) * 2
						}
						var bias []float32
						if pm.withBias {
							if pm.scalarBias {
								bias = []float32{(rng.Float32() - 0.5) * 2}
							} else {
								bias = make([]float32, mRows)
								for r := range mRows {
									bias[r] = (rng.Float32() - 0.5) * 2
								}
							}
						}
						var residual []float32
						if pm.withResidual {
							residual = make([]float32, mRows*outStride)
							for i := range residual {
								residual[i] = (rng.Float32() - 0.5) * 2
							}
						}

						var dp conv.Conv1x1DirectPostOp
						var dpPtr unsafe.Pointer
						if pm.withBias || pm.withResidual || pm.actKind != conv.Conv1x1DirectActNone {
							if pm.withBias {
								dp.BiasPtr = unsafe.Pointer(unsafe.SliceData(bias))
								if pm.scalarBias {
									dp.BiasIsScalar = 1
								}
							}
							if pm.withResidual {
								dp.ResidualPtr = unsafe.Pointer(unsafe.SliceData(residual))
							}
							dp.ActKind = pm.actKind
							dp.ClampMin = -0.5
							dp.ClampMax = 6.0
							dpPtr = unsafe.Pointer(&dp)
						}

						for _, accum := range []int{0, 1} {
							const sentinel = float32(-12345.5)
							out := make([]float32, (mRows+1)*outStride)
							want := make([]float32, (mRows+1)*outStride)
							for i := range out {
								out[i] = sentinel
								want[i] = sentinel
							}
							for r := range mRows {
								for c := range nCols {
									initVal := (rng.Float32() - 0.5) * 3
									out[r*outStride+c] = initVal
									var v float64
									if accum == 1 {
										v = float64(initVal)
									}
									for k := range kLen {
										v += float64(packedW[k*4+r]) * float64(rhs[k*rhsStride+c])
									}
									vf := float32(v)
									if pm.withBias {
										if pm.scalarBias {
											vf += bias[0]
										} else {
											vf += bias[r]
										}
									}
									if pm.withResidual {
										vf += residual[r*outStride+c]
									}
									if pm.actKind == conv.Conv1x1DirectActRelu {
										if vf < 0 {
											vf = 0
										}
									} else if pm.actKind == conv.Conv1x1DirectActClamp {
										if vf < dp.ClampMin {
											vf = dp.ClampMin
										}
										if vf > dp.ClampMax {
											vf = dp.ClampMax
										}
									}
									want[r*outStride+c] = vf
								}
							}

							conv1x1DirectFloat32AVX2Asm(
								unsafe.Pointer(unsafe.SliceData(packedW)),
								unsafe.Pointer(unsafe.SliceData(rhs)),
								unsafe.Pointer(unsafe.SliceData(out)),
								mRows, nCols, kLen, rhsStride, outStride, accum,
								dpPtr,
							)

							for i := range out {
								diff := math.Abs(float64(out[i] - want[i]))
								tol := 2e-4 + 1e-5*math.Abs(float64(want[i]))
								if diff > tol || math.IsNaN(float64(out[i])) {
									t.Fatalf("mRows=%d nCols=%d kLen=%d accum=%d idx=%d (r=%d,c=%d): got=%v want=%v (diff=%v)",
										mRows, nCols, kLen, accum, i, i/outStride, i%outStride, out[i], want[i], diff)
								}
							}
						}
					}
				}
			}
		})
	}
}
