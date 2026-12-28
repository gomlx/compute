package ops

import (
	"slices"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestExecSpecialOps_gatherIterator(t *testing.T) {
	operandShape := shapes.Make(dtypes.F32, 4, 3, 2, 2)
	startIndicesShape := shapes.Make(dtypes.Int8, 3, 3, 2)
	startVectorAxis := 1
	offsetOutputAxes := []int{1, 3}
	collapsedSliceAxes := []int{0, 2}
	startIndexMap := []int{0, 2, 3}
	sliceSizes := []int{1, 3, 1, 1}
	outputShape, err := shapeinference.Gather(operandShape, startIndicesShape, startVectorAxis,
		offsetOutputAxes, collapsedSliceAxes, startIndexMap, sliceSizes, false)
	if err != nil {
		t.Fatalf("shapeinference.Gather failed: %+v", err)
	}
	// fmt.Printf("\toutputShape=%s\n", outputShape)
	if err := outputShape.Check(dtypes.F32, 3, 3, 2, 1); err != nil {
		t.Fatalf("outputShape check failed: %+v", err)
	}
	it := newGatherIterator(startIndicesShape, startVectorAxis, outputShape, offsetOutputAxes)
	var gotStartIndices [][]int
	var gotOutputIndices []int
	indices := make([]int, 3)
	var outputBytesIdx int
	for it.Next(indices, &outputBytesIdx) {
		gotStartIndices = append(gotStartIndices, slices.Clone(indices))
		gotOutputIndices = append(gotOutputIndices, outputBytesIdx)
	}
	// fmt.Printf("\tgatherStartIndicesIterator got startIndices=%#v\n", gotStartIndices)
	// fmt.Printf("\tgatherStartIndicesIterator got outputBytesIndices=%#v\n", gotOutputIndices)
	wantStartIndirectIndices := [][]int{{0, 2, 4}, {1, 3, 5}, {6, 8, 10}, {7, 9, 11}, {12, 14, 16}, {13, 15, 17}}
	if ok, diff := testutil.IsEqual(wantStartIndirectIndices, gotStartIndices); !ok {
		t.Errorf("gotStartIndices mismatch:\n%s", diff)
	}
	dataSize := operandShape.DType.Size() // == 4 for Float32
	wantOutputFlatIndices := []int{0, 1, 6, 7, 12, 13}
	for ii := range wantOutputFlatIndices {
		wantOutputFlatIndices[ii] *= dataSize
	}
	if ok, diff := testutil.IsEqual(wantOutputFlatIndices, gotOutputIndices); !ok {
		t.Errorf("gotOutputIndices mismatch:\n%s", diff)
	}
}

func TestGatherSubByteNotImplemented(t *testing.T) {
	backend, err := gobackend.NewBackend()
	if err != nil {
		t.Fatalf("NewBackend failed: %+v", err)
	}
	defer backend.Finalize()

	for _, dt := range []dtypes.DType{dtypes.Int2, dtypes.Uint2, dtypes.Int4, dtypes.Uint4} {
		t.Run(dt.String(), func(t *testing.T) {
			builder := backend.Builder("gather_subbyte")
			fn := builder.Main().(*gobackend.Function)
			x, err := fn.Parameter("x", shapes.Make(dt, 2, 8), nil)
			if err != nil {
				t.Fatalf("Parameter(x) failed: %+v", err)
			}
			idx, err := fn.Parameter("idx", shapes.Make(dtypes.Int32, 1, 1), nil)
			if err != nil {
				t.Fatalf("Parameter(idx) failed: %+v", err)
			}
			_, err = Gather(fn, x, idx, 1, []int{1}, []int{0}, []int{0}, []int{1, 8}, false)
			if !compute.IsNotImplemented(err) {
				t.Fatalf("Gather(%s) expected ErrNotImplemented, got %v", dt, err)
			}

			buf, err := backend.GetBuffer(shapes.Make(dt, 2, 8))
			if err != nil {
				t.Fatalf("GetBuffer failed: %+v", err)
			}
			defer backend.PutBuffer(buf)
			idxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Int32, 1, 1))
			if err != nil {
				t.Fatalf("GetBuffer(idx) failed: %+v", err)
			}
			defer backend.PutBuffer(idxBuf)
			_, err = execGather(backend, &gobackend.Node{Shape: shapes.Make(dt, 1, 8)}, []*gobackend.Buffer{buf, idxBuf}, []bool{false, false})
			if !compute.IsNotImplemented(err) {
				t.Fatalf("execGather(%s) expected ErrNotImplemented, got %v", dt, err)
			}
		})
	}
}

func TestGatherHighRankContiguousSubView(t *testing.T) {
	backend, err := gobackend.NewBackend()
	if err != nil {
		t.Fatalf("NewBackend failed: %+v", err)
	}
	defer backend.Finalize()

	// Rank-5 history-state shape [4, 1, 8, 4, 4] gathered at a single index along axis 0.
	opShape := shapes.Make(dtypes.Float32, 4, 1, 8, 4, 4)
	rowLen := 1 * 8 * 4 * 4
	opData := make([]float32, 4*rowLen)
	for i := range opData {
		opData[i] = float32(i)
	}
	opBuf, err := backend.BufferFromFlatData(0, opData, opShape)
	if err != nil {
		t.Fatalf("BufferFromFlatData(op): %+v", err)
	}
	defer opBuf.Finalize()

	builder := backend.Builder("gather_rank5")
	fn := builder.Main().(*gobackend.Function)
	x, err := fn.Parameter("x", opShape, nil)
	if err != nil {
		t.Fatalf("Parameter(x): %+v", err)
	}
	idx, err := fn.Parameter("idx", shapes.Make(dtypes.Int32, 1), nil)
	if err != nil {
		t.Fatalf("Parameter(idx): %+v", err)
	}
	outVal, err := Gather(fn, x, idx, 0, []int{0, 1, 2, 3}, []int{0}, []int{0}, []int{1, 1, 8, 4, 4}, true)
	if err != nil {
		t.Fatalf("Gather: %+v", err)
	}
	if err := fn.Return([]compute.Value{outVal}, nil); err != nil {
		t.Fatalf("Return: %+v", err)
	}
	exec, err := builder.Compile()
	if err != nil {
		t.Fatalf("Compile: %+v", err)
	}
	defer exec.Finalize()

	for _, tc := range []struct {
		name     string
		idxVal   int32
		wantRow  int
		wantView bool
	}{
		{name: "in_bounds_2", idxVal: 2, wantRow: 2, wantView: true},
		{name: "in_bounds_0", idxVal: 0, wantRow: 0, wantView: true},
		{name: "clamped_high", idxVal: 99, wantRow: 3, wantView: false},
		{name: "clamped_low", idxVal: -5, wantRow: 0, wantView: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			idxBuf, err := backend.BufferFromFlatData(0, []int32{tc.idxVal}, shapes.Make(dtypes.Int32, 1))
			if err != nil {
				t.Fatalf("idxBuf: %+v", err)
			}
			defer idxBuf.Finalize()

			// 1. Direct execGather check: in-bounds axis-0 high-rank gathers return zero-copy sub-views.
			directOut, err := execGather(
				backend,
				outVal.(*gobackend.Node),
				[]*gobackend.Buffer{opBuf.(*gobackend.Buffer), idxBuf.(*gobackend.Buffer)},
				[]bool{false, false},
			)
			if err != nil {
				t.Fatalf("execGather: %+v", err)
			}
			defer backend.PutBuffer(directOut)
			if directOut.IsView() != tc.wantView {
				t.Errorf("execGather IsView() = %v, want %v", directOut.IsView(), tc.wantView)
			}

			// 2. Compiled Execute check: verifies end-to-end values and safe output detachment.
			outs, err := exec.Execute([]compute.Buffer{opBuf, idxBuf}, nil, 0)
			if err != nil {
				t.Fatalf("Execute: %+v", err)
			}
			defer outs[0].Finalize()
			got := make([]float32, rowLen)
			if err := outs[0].ToFlatData(got); err != nil {
				t.Fatalf("ToFlatData: %+v", err)
			}
			want := opData[tc.wantRow*rowLen : (tc.wantRow+1)*rowLen]
			if ok, diff := testutil.IsEqual(want, got); !ok {
				t.Fatalf("data mismatch:\n%s", diff)
			}
		})
	}
}
