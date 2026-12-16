// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package matmul

import (
	"math"
	"testing"
)

func TestAddBiasFloat32(t *testing.T) {
	for _, size := range []int{0, 1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 1536} {
		row := make([]float32, size)
		bias := make([]float32, size)
		expected := make([]float32, size)
		for i := 0; i < size; i++ {
			row[i] = float32(i) * 1.5
			bias[i] = float32(i) * 2.5
			expected[i] = row[i] + bias[i]
		}
		addBias(row, bias)
		for i := 0; i < size; i++ {
			if row[i] != expected[i] {
				t.Fatalf("size=%d, idx=%d: got %f, want %f", size, i, row[i], expected[i])
			}
		}
	}
}

func BenchmarkAddBiasFloat32(b *testing.B) {
	rowSize := 1536
	row := make([]float32, rowSize)
	bias := make([]float32, rowSize)
	for i := range bias {
		bias[i] = float32(i)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		addBias(row, bias)
	}
}

func TestApplyEpilogueRowBiasResidualActClamp(t *testing.T) {
	rows, cols := 5, 37
	makeBase := func() ([]float32, []float32, []float32) {
		out := make([]float32, rows*cols)
		res := make([]float32, rows*cols)
		rb := make([]float32, rows)
		for r := range rows {
			rb[r] = float32(r-2) * 0.75
			for c := range cols {
				out[r*cols+c] = float32((r*cols+c)%19-9) * 0.6
				res[r*cols+c] = float32((r*cols+c)%7-3) * 0.5
			}
		}
		return out, res, rb
	}

	t.Run("RowBias_Residual_RowPostOp", func(t *testing.T) {
		out, res, rb := makeBase()
		want := make([]float32, len(out))
		for r := range rows {
			for c := range cols {
				v := out[r*cols+c] + rb[r] + res[r*cols+c]
				if v < 0 {
					v = 0
				}
				want[r*cols+c] = v
			}
		}
		reluRowPostOp := func(dst, src, resRow []float32, hasBias bool, bias float32) {
			for i := range dst {
				v := src[i]
				if hasBias {
					v += bias
				}
				if len(resRow) >= len(dst) {
					v += resRow[i]
				}
				if v < 0 {
					v = 0
				}
				dst[i] = v
			}
		}
		ApplyEpilogueTile(out, cols, 0, rows, 0, cols, Epilogue[float32]{
			RowBias:   rb,
			Residual:  res,
			RowPostOp: reluRowPostOp,
		})
		for i := range out {
			if math.Abs(float64(out[i]-want[i])) > 1e-5 {
				t.Fatalf("idx %d: got %v, want %v", i, out[i], want[i])
			}
		}
	})

	t.Run("ColBias_RowPostOp", func(t *testing.T) {
		out, _, _ := makeBase()
		colBias := make([]float32, cols)
		for c := range cols {
			colBias[c] = float32(c-cols/2) * 0.25
		}
		want := make([]float32, len(out))
		for r := range rows {
			for c := range cols {
				v := out[r*cols+c] + colBias[c]
				if v < 0 {
					v = 0
				}
				want[r*cols+c] = v
			}
		}
		reluRowPostOp := func(dst, src, resRow []float32, hasBias bool, bias float32) {
			for i := range dst {
				v := src[i]
				if hasBias {
					v += bias
				}
				if len(resRow) >= len(dst) {
					v += resRow[i]
				}
				if v < 0 {
					v = 0
				}
				dst[i] = v
			}
		}
		ApplyEpilogueTile(out, cols, 0, rows, 0, cols, Epilogue[float32]{
			Bias:      colBias,
			RowPostOp: reluRowPostOp,
		})
		for i := range out {
			if math.Abs(float64(out[i]-want[i])) > 1e-5 {
				t.Fatalf("idx %d: got %v, want %v", i, out[i], want[i])
			}
		}
	})

	t.Run("RowBias_Clamp_ReLU6", func(t *testing.T) {
		out, _, rb := makeBase()
		want := make([]float32, len(out))
		for r := range rows {
			for c := range cols {
				v := out[r*cols+c] + rb[r]
				if v < 0 {
					v = 0
				}
				if v > 6 {
					v = 6
				}
				want[r*cols+c] = v
			}
		}
		ApplyEpilogueTile(out, cols, 0, rows, 0, cols, Epilogue[float32]{
			RowBias:  rb,
			HasClamp: true,
			ClampMin: 0,
			ClampMax: 6,
		})
		for i := range out {
			if math.Abs(float64(out[i]-want[i])) > 1e-5 {
				t.Fatalf("idx %d: got %v, want %v", i, out[i], want[i])
			}
		}
	})

	t.Run("OutOfPlace_CopyWithRowBias_Res_CustomRowPostOp", func(t *testing.T) {
		src, res, rb := makeBase()
		dst := make([]float32, cols)
		customRowPostOp := func(d, s, r []float32, hasBias bool, b float32) {
			for i := range d {
				v := s[i]
				if hasBias {
					v += b
				}
				if len(r) >= len(d) {
					v += r[i]
				}
				d[i] = v * 2
			}
		}
		ApplyRowPostOpFloat32(dst, src[:cols], res[:cols], true, rb[0], customRowPostOp, false, 0, 0)
		for c := range cols {
			want := (src[c] + rb[0] + res[c]) * 2
			if math.Abs(float64(dst[c]-want)) > 1e-5 {
				t.Fatalf("col %d: got %v, want %v", c, dst[c], want)
			}
		}
	})
}


