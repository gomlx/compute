// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"fmt"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/internal/gobackend/activations"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func init() {
	gobackend.BuildFusedMultiQuantizedDenseDataFn = buildFusedMultiQuantizedDenseData
	gobackend.MultiOutputsNodeExecutors[compute.OpTypeFusedQuantizedDense] = execFusedMultiQuantizedDense
}

var _ gobackend.FusedQuantizedDenseMultiSibling = (*nodeFusedQuantizedDense)(nil)

// MultiQuantizedDenseShareKey returns a grouping key for sibling GGML or QuantLinear
// FusedQuantizedDense projections sharing the same float activation input x and identical
// activation quantization parameters (scheme, float compute dtype, K, subBlockSize/kBlock).
func (d *nodeFusedQuantizedDense) MultiQuantizedDenseShareKey() (string, bool) {
	if d == nil ||
		!d.quantizedMatmul ||
		d.hasXQuant ||
		d.hasOutputQuant ||
		d.info.K <= 0 ||
		d.info.N <= 0 ||
		d.xScaleIdx >= 0 ||
		d.xZPIdx >= 0 ||
		d.outScaleIdx >= 0 ||
		d.outZPIdx >= 0 {
		return "", false
	}
	switch d.info.FloatComputeDType {
	case dtypes.Float32, dtypes.Float16, dtypes.BFloat16:
	default:
		return "", false
	}
	switch d.weightScheme {
	case compute.QuantGGML:
		if d.wScaleIdx >= 0 || d.wZPIdx >= 0 {
			return "", false
		}
		subBlockSize, _, _, _, ok := ggmlPanelSpec(d.weightGGMLType, d.info.K)
		if !ok || d.info.K%subBlockSize != 0 {
			return "", false
		}
		q8K := d.weightGGMLType.ValuesPerBlock() == 256
		return fmt.Sprintf("GGML:%d:K=%d:sub=%d:q8k=%t", d.info.FloatComputeDType, d.info.K, subBlockSize, q8K), true
	case compute.QuantLinear:
		kBlock, _, _, ok := linearPanelSpec(d)
		if !ok {
			return "", false
		}
		return fmt.Sprintf("Linear:%d:K=%d:kBlock=%d", d.info.FloatComputeDType, d.info.K, kBlock), true
	default:
		return "", false
	}
}

type multiQDSlotTarget struct {
	sibIdx   int
	origSlot int
}

type multiQDSibling struct {
	origData     *nodeFusedQuantizedDense
	N            int
	wType        compute.GGMLQuantType
	panelFmt     gobackend.QuantizedPanelFormat
	symOffset    float32
	wideUnsigned bool
	stripBytes   int
	numStrips    int
	numGroups    int // ceil(numStrips / 2): 32-column strip groups for AVX-512 alignment
	weightSlot   int
	biasSlot     int
	wScaleSlot   int
	wZPSlot      int
	activation   compute.ActivationConfig
}

// nodeFusedMultiQuantizedDense stores metadata for a compile-time fused group of sibling
// GGML or QuantLinear FusedQuantizedDense projections sharing the same activation input x
// (node.Inputs[0]).
type nodeFusedMultiQuantizedDense struct {
	scheme         compute.QuantizationScheme
	K              int
	kPadded        int
	subBlockSize   int
	numSubBlocks   int
	quadsPerSubBlk int
	q8KSuperBlocks bool
	floatDType     dtypes.DType
	gatedMul       bool // true when fused with Mul(sib0, sib1) -> single output
	siblings       []multiQDSibling
	slotToTarget   map[int]multiQDSlotTarget
}

var (
	_ gobackend.ConditionalConstantCacheNodeData        = (*nodeFusedMultiQuantizedDense)(nil)
	_ gobackend.RecomputableNodeData                    = (*nodeFusedMultiQuantizedDense)(nil)
	_ gobackend.FusedMultiQuantizedDenseGatedMulTarget  = (*nodeFusedMultiQuantizedDense)(nil)
)

// TryFuseGatedMul implements gobackend.FusedMultiQuantizedDenseGatedMulTarget to fold
// Mul(sib0, sib1) (e.g. SwiGLU/GeGLU) into a 2-sibling FusedMultiQuantizedDense node.
func (d *nodeFusedMultiQuantizedDense) TryFuseGatedMul() bool {
	if d == nil || d.gatedMul || len(d.siblings) != 2 {
		return false
	}
	if d.siblings[0].N != d.siblings[1].N || d.siblings[0].N <= 0 {
		return false
	}
	switch d.floatDType {
	case dtypes.Float32, dtypes.Float16, dtypes.BFloat16:
	default:
		return false
	}
	d.gatedMul = true
	return true
}

var mulFloat32SlicesFn = mulFloat32SlicesScalar

func mulFloat32SlicesScalar(dst, a, b []float32) {
	for i := range dst {
		dst[i] = a[i] * b[i]
	}
}

func buildFusedMultiQuantizedDenseData(siblings []*gobackend.Node, sibInputBases []int) any {
	if len(siblings) < 2 || len(sibInputBases) != len(siblings) {
		return nil
	}
	first, ok := siblings[0].Data.(*nodeFusedQuantizedDense)
	if !ok || first == nil {
		return nil
	}
	var subBlockSize, numSubBlocks, quadsPerSubBlk, kPadded int
	var q8KSuperBlocks bool
	switch first.weightScheme {
	case compute.QuantGGML:
		var specOK bool
		subBlockSize, _, _, _, specOK = ggmlPanelSpec(first.weightGGMLType, first.info.K)
		if !specOK || first.info.K%subBlockSize != 0 {
			return nil
		}
		numSubBlocks = first.info.K / subBlockSize
		quadsPerSubBlk = subBlockSize / 4
		kPadded = first.info.K
		q8KSuperBlocks = first.weightGGMLType.ValuesPerBlock() == 256
	case compute.QuantLinear:
		var specOK bool
		subBlockSize, _, _, specOK = linearPanelSpec(first)
		if !specOK {
			return nil
		}
		numSubBlocks = (first.info.K + subBlockSize - 1) / subBlockSize
		bPad := (subBlockSize + 3) &^ 3
		quadsPerSubBlk = bPad / 4
		kPadded = numSubBlocks * bPad
	default:
		return nil
	}

	md := &nodeFusedMultiQuantizedDense{
		scheme:         first.weightScheme,
		K:              first.info.K,
		kPadded:        kPadded,
		subBlockSize:   subBlockSize,
		numSubBlocks:   numSubBlocks,
		quadsPerSubBlk: quadsPerSubBlk,
		q8KSuperBlocks: q8KSuperBlocks,
		floatDType:     first.info.FloatComputeDType,
		siblings:       make([]multiQDSibling, len(siblings)),
		slotToTarget:   make(map[int]multiQDSlotTarget, 4*len(siblings)),
	}
	for i, sibNode := range siblings {
		sibData, ok := sibNode.Data.(*nodeFusedQuantizedDense)
		if !ok || sibData == nil || sibData.weightScheme != md.scheme || sibData.info.K != md.K {
			return nil
		}
		var panelFmt gobackend.QuantizedPanelFormat
		var symOff float32
		var wideUnsigned bool
		switch md.scheme {
		case compute.QuantGGML:
			var sb int
			var specOK bool
			sb, panelFmt, symOff, wideUnsigned, specOK = ggmlPanelSpec(sibData.weightGGMLType, sibData.info.K)
			if !specOK || sb != subBlockSize {
				return nil
			}
		case compute.QuantLinear:
			var kb int
			var specOK bool
			kb, panelFmt, symOff, specOK = linearPanelSpec(sibData)
			if !specOK || kb != subBlockSize {
				return nil
			}
			wideUnsigned = sibData.weightDType == dtypes.Int8 || sibData.weightDType == dtypes.Uint8
		}

		base := sibInputBases[i]
		slotOf := func(origSlot int) int {
			if origSlot < 1 {
				return -1
			}
			return base + origSlot - 1
		}
		numStrips := (sibData.info.N + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
		stripBytes := gobackend.QuantizedPanelStripBytes(panelFmt, numSubBlocks, quadsPerSubBlk)
		md.siblings[i] = multiQDSibling{
			origData:     sibData,
			N:            sibData.info.N,
			wType:        sibData.weightGGMLType,
			panelFmt:     panelFmt,
			symOffset:    symOff,
			wideUnsigned: wideUnsigned,
			stripBytes:   stripBytes,
			numStrips:    numStrips,
			numGroups:    (numStrips + 1) / 2,
			weightSlot:   slotOf(1),
			biasSlot:     slotOf(sibData.biasIdx),
			wScaleSlot:   slotOf(sibData.wScaleIdx),
			wZPSlot:      slotOf(sibData.wZPIdx),
			activation:   sibData.activation,
		}
		for origSlot := 1; origSlot < len(sibNode.Inputs); origSlot++ {
			md.slotToTarget[base+origSlot-1] = multiQDSlotTarget{sibIdx: i, origSlot: origSlot}
		}
	}
	return md
}

func (d *nodeFusedMultiQuantizedDense) ConstantCachePriority(inputIdx int) int {
	if d == nil {
		return 0
	}
	if t, ok := d.slotToTarget[inputIdx]; ok {
		return d.siblings[t.sibIdx].origData.ConstantCachePriority(t.origSlot)
	}
	return 0
}

func (d *nodeFusedMultiQuantizedDense) CacheSignature(inputIdx int) string {
	if d == nil {
		return ""
	}
	t, ok := d.slotToTarget[inputIdx]
	if !ok {
		return ""
	}
	return d.siblings[t.sibIdx].origData.CacheSignature(t.origSlot)
}

func (d *nodeFusedMultiQuantizedDense) ShouldCacheInput(inputIdx int, cd *gobackend.ConstantData, willFreeRaw bool) bool {
	if d == nil {
		return false
	}
	t, ok := d.slotToTarget[inputIdx]
	if !ok {
		return false
	}
	return d.siblings[t.sibIdx].origData.ShouldCacheInput(t.origSlot, cd, willFreeRaw)
}

func (d *nodeFusedMultiQuantizedDense) BindConstantData(inputIdx int, cd *gobackend.ConstantData) {
	if d == nil {
		return
	}
	if t, ok := d.slotToTarget[inputIdx]; ok {
		d.siblings[t.sibIdx].origData.BindConstantData(t.origSlot, cd)
	}
}

func (d *nodeFusedMultiQuantizedDense) IsInputCached(inputIdx int) bool {
	if d == nil {
		return false
	}
	if t, ok := d.slotToTarget[inputIdx]; ok {
		return d.siblings[t.sibIdx].origData.IsInputCached(t.origSlot)
	}
	return false
}

func (d *nodeFusedMultiQuantizedDense) Recompute(_ *gobackend.Backend, _ []*gobackend.Node, _ *gobackend.Node) (any, error) {
	return d, nil
}

// execFusedMultiQuantizedDense executes a compile-time fused group of sibling GGML
// FusedQuantizedDense projections sharing x = inputs[0]:
//   - Quantizes x once into (qx, dxPairs) with zero cross-node locking.
//   - When M <= 6 (including M == 1 decode) and all sibling panels are cached, dispatches
//     all siblings' 32-column strip groups in ONE ParallelizeChunks wave (1 barrier instead of S).
//   - Otherwise (prefill M > 6 or uncached siblings), runs siblings sequentially reusing (qx, dxPairs)
//     to keep one weight matrix L3-resident at a time.
func execFusedMultiQuantizedDense(
	backend *gobackend.Backend,
	node *gobackend.Node,
	inputs []*gobackend.Buffer,
	_ []bool,
) ([]*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedMultiQuantizedDense)
	xBuf := inputs[0]
	numSibs := len(data.siblings)
	numOuts := numSibs
	if data.gatedMul {
		numOuts = 1
	}
	outputs := make([]*gobackend.Buffer, numOuts)

	releaseOutputs := func(count int) {
		for i := range count {
			if outputs[i] != nil {
				backend.PutBuffer(outputs[i])
			}
		}
	}

	allEmpty := true
	xShape := xBuf.RawShape
	for i := range numOuts {
		sib := data.siblings[i]
		outShape := node.MultiOutputsShapes[i]
		if outShape.IsDynamic() {
			dims := make([]int, len(xShape.Dimensions))
			copy(dims, xShape.Dimensions)
			dims[len(dims)-1] = sib.N
			outShape = shapes.Make(xShape.DType, dims...)
		}
		buf, err := backend.GetBuffer(outShape)
		if err != nil {
			releaseOutputs(i)
			return nil, err
		}
		outputs[i] = buf
		if buf.RawShape.Size() > 0 {
			allEmpty = false
		}
	}

	if backend.NoOps || allEmpty {
		return outputs, nil
	}

	K := data.K
	M := xShape.Size() / K
	subBlockSize := data.subBlockSize
	kPadded := data.kPadded
	numSubBlocks := data.numSubBlocks
	quadsPerSubBlk := data.quadsPerSubBlk

	// Pad Qx/DxPairs rows to a multiple of 6 when M > 1 so AVX-512 6x32 and AVX2/NEON 3x16
	// can execute remainder rows (e.g. M=5 speculative verify) zero-copy in a single pass.
	mPadded := M
	if M > 1 && M%6 != 0 {
		mPadded = ((M + 5) / 6) * 6
	}

	// Quantize shared activation input x ONCE into canonical (qx, dxPairs).
	qxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Int8, mPadded, kPadded))
	if err != nil {
		releaseOutputs(numOuts)
		return nil, err
	}
	defer backend.PutBuffer(qxBuf)
	dxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, mPadded, numSubBlocks*2))
	if err != nil {
		releaseOutputs(numOuts)
		return nil, err
	}
	defer backend.PutBuffer(dxBuf)

	qx := qxBuf.Flat.([]int8)
	dxPairs := dxBuf.Flat.([]float32)

	if data.scheme == compute.QuantGGML {
		if err := quantizeGGMLPanelActivationsFromBuffer(backend, xBuf, qx, dxPairs, M, K, subBlockSize, data.q8KSuperBlocks); err != nil {
			releaseOutputs(numOuts)
			return nil, err
		}
	} else {
		xF32, releaseX, err := bufferToFloat32Slice(backend, xBuf)
		if err != nil {
			releaseOutputs(numOuts)
			return nil, err
		}
		quantizeSymmetricInt8PanelRows(backend, xF32, qx, dxPairs, M, K, subBlockSize, kPadded, numSubBlocks)
		releaseX()
	}
	if mPadded > M {
		clear(qx[M*kPadded : mPadded*kPadded])
		clear(dxPairs[M*numSubBlocks*2 : mPadded*numSubBlocks*2])
	}

	// Prepare per-sibling Float32 outputs, biases, activations, and cached panels.
	var (
		outF32Stack      [8][]float32
		tmpOutStack      [8]*gobackend.Buffer
		biasF32Stack     [8][]float32
		releaseBiasStack [8]func()
		actFnStack       [8]activations.KernelFn[float32]
		panelStack       [8][]uint8
		groupOffStack    [9]int
	)
	var (
		outF32s      [][]float32
		tmpOutBufs   []*gobackend.Buffer
		biasF32s     [][]float32
		releaseBiass []func()
		actFns       []activations.KernelFn[float32]
		cachedPanels [][]uint8
		groupOffsets []int
	)
	if numSibs <= len(outF32Stack) {
		outF32s = outF32Stack[:numSibs]
		tmpOutBufs = tmpOutStack[:numSibs]
		biasF32s = biasF32Stack[:numSibs]
		releaseBiass = releaseBiasStack[:numSibs]
		actFns = actFnStack[:numSibs]
		cachedPanels = panelStack[:numSibs]
		groupOffsets = groupOffStack[:numSibs+1]
	} else {
		outF32s = make([][]float32, numSibs)
		tmpOutBufs = make([]*gobackend.Buffer, numSibs)
		biasF32s = make([][]float32, numSibs)
		releaseBiass = make([]func(), numSibs)
		actFns = make([]activations.KernelFn[float32], numSibs)
		cachedPanels = make([][]uint8, numSibs)
		groupOffsets = make([]int, numSibs+1)
	}

	defer func() {
		for _, b := range tmpOutBufs {
			if b != nil {
				backend.PutBuffer(b)
			}
		}
		for _, fn := range releaseBiass {
			if fn != nil {
				fn()
			}
		}
	}()

	allCached := true
	groupOffsets[0] = 0
	for i := range numSibs {
		sib := &data.siblings[i]
		if !data.gatedMul {
			if outputs[i].RawShape.DType == dtypes.Float32 {
				outF32s[i] = outputs[i].Flat.([]float32)
			} else {
				tmpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, sib.N))
				if bErr != nil {
					releaseOutputs(numOuts)
					return nil, bErr
				}
				tmpOutBufs[i] = tmpBuf
				outF32s[i] = tmpBuf.Flat.([]float32)
			}
		}

		var bBuf *gobackend.Buffer
		if sib.biasSlot >= 0 {
			bBuf = inputs[sib.biasSlot]
		}
		if bBuf != nil || sib.origData.biasConstantData != nil {
			bf, rel, bErr := resolveCachedFloat32Slice(backend, bBuf, sib.origData.biasConstantData)
			if bErr != nil {
				releaseOutputs(numOuts)
				return nil, bErr
			}
			biasF32s[i] = bf
			releaseBiass[i] = rel
		}

		if sib.activation.Type != compute.ActivationNone {
			actFns[i], _ = activations.GetKernelForConfig[float32](sib.activation)
		}

		if wCD := sib.origData.wConstantData; wCD != nil {
			wBuf := inputs[sib.weightSlot]
			if data.scheme == compute.QuantGGML {
				cachedPanels[i] = gobackend.GetOrSetCachedForm(wCD, func() []uint8 {
					weights := wBuf.Flat.([]uint8)
					bytesPerRowW := wBuf.RawShape.Dimensions[1]
					p := backend.AllocConstantBytes(wCD, sib.numStrips*sib.stripBytes)
					unpackGGMLWeightStrips(
						backend, weights, bytesPerRowW, sib.wType, sib.panelFmt,
						0, sib.N, sib.stripBytes, p,
					)
					return p
				})
			} else {
				var buildErr error
				cachedPanels[i] = gobackend.GetOrSetCachedForm(wCD, func() []uint8 {
					wScales, releaseWScale, sErr := bufferToFloat32Slice(backend, inputs[sib.wScaleSlot])
					if sErr != nil {
						buildErr = sErr
						return nil
					}
					defer releaseWScale()
					var wZPF32 []float32
					if sib.wZPSlot >= 0 && inputs[sib.wZPSlot] != nil {
						var releaseZP func()
						wZPF32, releaseZP, buildErr = bufferToZeroPointFloat32Slice(backend, inputs[sib.wZPSlot])
						if buildErr != nil {
							return nil
						}
						defer releaseZP()
					}
					p := backend.AllocConstantBytes(wCD, sib.numStrips*sib.stripBytes)
					isIO := sib.origData.weightLayout == compute.DenseLayoutInputOutputs
					unpackQuantLinearStrips(
						backend, wBuf, sib.origData.weightDType, isIO, wScales, wZPF32,
						sib.origData.info.WeightScaleLayout, sib.origData.info.WeightZeroPointLayout,
						K, sib.N, 0, sib.N, subBlockSize, quadsPerSubBlk, numSubBlocks, sib.panelFmt, p,
					)
					return p
				})
				if buildErr != nil {
					releaseOutputs(numOuts)
					return nil, buildErr
				}
				if cachedPanels[i] != nil {
					sib.origData.markBakedWeightSupportConstants()
				}
			}
		} else {
			allCached = false
		}
		groupOffsets[i+1] = groupOffsets[i] + sib.numGroups
	}

	halfConv := gobackend.ActiveHalfSliceConverters()

	// Fused gated-FFN path: Mul(sib0, sib1) -> single output outputs[0].
	// Eliminates intermediate [M, N] allocation and DRAM round-trips for SwiGLU/GeGLU.
	if data.gatedMul {
		sib0 := &data.siblings[0]
		sib1 := &data.siblings[1]
		N := sib0.N
		numGroups := sib0.numGroups
		outDType := outputs[0].RawShape.DType
		canFuseInWave := (actFns[0] != nil || sib0.activation.Type == compute.ActivationNone) &&
			(actFns[1] != nil || sib1.activation.Type == compute.ActivationNone)

		// Fast L3-friendly fused path for cached prefill (M > 6):
		//   1. Compute ALL M rows of gate_proj (with fused activation) first so its entire weight
		//      matrix stays L3-resident across all M-slabs without colliding with up_proj.
		//   2. Compute ALL M rows of up_proj via full DispatchQuantizedPanelGEMM with TilePostFn
		//      multiplying upRow into gateF32 (and converting to F16/BF16) right inside the L2-hot
		//      mcBlocks tile epilogue — zero standalone Mul op, zero extra barrier, zero TLB thrash.
		if allCached && canFuseInWave && M > 6 && numGroups > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			var gateF32 []float32
			if outDType == dtypes.Float32 {
				gateF32 = outputs[0].Flat.([]float32)
			} else {
				tmpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, N))
				if bErr != nil {
					releaseOutputs(numOuts)
					return nil, bErr
				}
				tmpOutBufs[0] = tmpBuf
				gateF32 = tmpBuf.Flat.([]float32)
			}
			tmpUpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, N))
			if bErr != nil {
				releaseOutputs(numOuts)
				return nil, bErr
			}
			tmpOutBufs[1] = tmpUpBuf
			upF32 := tmpUpBuf.Flat.([]float32)

			// Pass 1: full gate_proj with fused activation (100% L3-resident).
			var bias0, bias1 []float32
			if biasF32s[0] != nil {
				bias0 = biasF32s[0][:N]
			}
			if biasF32s[1] != nil {
				bias1 = biasF32s[1][:N]
			}
			cfg0 := QuantizedPanelGEMMConfig{
				Backend:        backend,
				Qx:             qx,
				DxPairs:        dxPairs,
				Panel:          cachedPanels[0],
				Bias:           bias0,
				Out:            gateF32,
				M:              M,
				N:              N,
				NStart:         0,
				ChunkCols:      N,
				KPadded:        kPadded,
				NumSubBlocks:   numSubBlocks,
				QuadsPerSubBlk: quadsPerSubBlk,
				Format:         sib0.panelFmt,
				SymOffset:      sib0.symOffset,
				WideUnsigned:   sib0.wideUnsigned,
				ActFn:          actFns[0],
			}
			dispatchQuantizedPanelGEMM(&cfg0)

			// Pass 2: full up_proj with L2-hot TilePostFn multiplying into gateF32.
			var postFn func(upRow []float32, m, colStart int)
			switch outDType {
			case dtypes.Float32:
				postFn = func(upRow []float32, m, colStart int) {
					off := m*N + colStart
					gRow := gateF32[off : off+len(upRow)]
					mulFloat32SlicesFn(gRow, gRow, upRow)
				}
			case dtypes.Float16:
				outF16 := outputs[0].Flat.([]float16.Float16)
				postFn = func(upRow []float32, m, colStart int) {
					off := m*N + colStart
					gRow := gateF32[off : off+len(upRow)]
					mulFloat32SlicesFn(gRow, gRow, upRow)
					halfConv.Float32ToFloat16(outF16[off:off+len(upRow)], gRow)
				}
			case dtypes.BFloat16:
				outBF16 := outputs[0].Flat.([]bfloat16.BFloat16)
				postFn = func(upRow []float32, m, colStart int) {
					off := m*N + colStart
					gRow := gateF32[off : off+len(upRow)]
					mulFloat32SlicesFn(gRow, gRow, upRow)
					halfConv.Float32ToBFloat16(outBF16[off:off+len(upRow)], gRow)
				}
			default:
				releaseOutputs(numOuts)
				return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedMultiQuantizedDense: unsupported output DType %s", outDType)
			}

			cfg1 := QuantizedPanelGEMMConfig{
				Backend:        backend,
				Qx:             qx,
				DxPairs:        dxPairs,
				Panel:          cachedPanels[1],
				Bias:           bias1,
				Out:            upF32,
				M:              M,
				N:              N,
				NStart:         0,
				ChunkCols:      N,
				KPadded:        kPadded,
				NumSubBlocks:   numSubBlocks,
				QuadsPerSubBlk: quadsPerSubBlk,
				Format:         sib1.panelFmt,
				SymOffset:      sib1.symOffset,
				WideUnsigned:   sib1.wideUnsigned,
				ActFn:          actFns[1],
				TilePostFn:     postFn,
			}
			dispatchQuantizedPanelGEMM(&cfg1)
			return outputs, nil
		}

		// Allocate Float32 staging buffers for decode (M <= 6) or fallback paths.
		if outDType == dtypes.Float32 {
			outF32s[0] = outputs[0].Flat.([]float32)
		} else {
			tmpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, N))
			if bErr != nil {
				releaseOutputs(numOuts)
				return nil, bErr
			}
			tmpOutBufs[0] = tmpBuf
			outF32s[0] = tmpBuf.Flat.([]float32)
		}
		tmpUpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, N))
		if bErr != nil {
			releaseOutputs(numOuts)
			return nil, bErr
		}
		tmpOutBufs[1] = tmpUpBuf
		outF32s[1] = tmpUpBuf.Flat.([]float32)

		// Decode M <= 6 fast path: single unified parallel wave where each worker streams
		// its contiguous [strip0, strip1) range of gate_proj, then up_proj, then multiplies
		// in-place while L1d-hot (zero extra barrier, zero worker asymmetry).
		if allCached && canFuseInWave && M <= 6 && numGroups > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			maxWorkers := 0
			if M == 1 {
				maxWorkers = backend.DRAMWorkers(len(cachedPanels[0]) + len(cachedPanels[1]))
			} else if gobackend.IsAVX512VNNIAllowed {
				maxWorkers = min(backend.Scheduler.EffectiveParallelism(), backend.DRAMWorkers(len(cachedPanels[0])+len(cachedPanels[1]))*2)
			}
			backend.Scheduler.ParallelizeChunksUpTo(numGroups, 1, maxWorkers, func(gStart, gEnd int) {
				strip0 := gStart * 2
				strip1 := min(gEnd*2, sib0.numStrips)
				colStart := strip0 * QuantizedPanelStripCols
				cols := min(strip1*QuantizedPanelStripCols, N) - colStart

				var bias0, bias1 []float32
				if biasF32s[0] != nil {
					bias0 = biasF32s[0][colStart : colStart+cols]
				}
				if biasF32s[1] != nil {
					bias1 = biasF32s[1][colStart : colStart+cols]
				}
				cfg0 := QuantizedPanelGEMMConfig{
					Backend:        nil,
					Qx:             qx,
					DxPairs:        dxPairs,
					Panel:          cachedPanels[0][strip0*sib0.stripBytes : strip1*sib0.stripBytes],
					Bias:           bias0,
					Out:            outF32s[0],
					M:              M,
					N:              N,
					NStart:         colStart,
					ChunkCols:      cols,
					KPadded:        kPadded,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib0.panelFmt,
					SymOffset:      sib0.symOffset,
					WideUnsigned:   sib0.wideUnsigned,
					ActFn:          actFns[0],
				}
				dispatchQuantizedPanelGEMM(&cfg0)

				cfg1 := QuantizedPanelGEMMConfig{
					Backend:        nil,
					Qx:             qx,
					DxPairs:        dxPairs,
					Panel:          cachedPanels[1][strip0*sib1.stripBytes : strip1*sib1.stripBytes],
					Bias:           bias1,
					Out:            outF32s[1],
					M:              M,
					N:              N,
					NStart:         colStart,
					ChunkCols:      cols,
					KPadded:        kPadded,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib1.panelFmt,
					SymOffset:      sib1.symOffset,
					WideUnsigned:   sib1.wideUnsigned,
					ActFn:          actFns[1],
				}
				dispatchQuantizedPanelGEMM(&cfg1)

				for m := range M {
					off := m*N + colStart
					mulFloat32SlicesFn(outF32s[0][off:off+cols], outF32s[0][off:off+cols], outF32s[1][off:off+cols])
				}
				switch outDType {
				case dtypes.Float16:
					dst := outputs[0].Flat.([]float16.Float16)
					for m := range M {
						off := m*N + colStart
						halfConv.Float32ToFloat16(dst[off:off+cols], outF32s[0][off:off+cols])
					}
				case dtypes.BFloat16:
					dst := outputs[0].Flat.([]bfloat16.BFloat16)
					for m := range M {
						off := m*N + colStart
						halfConv.Float32ToBFloat16(dst[off:off+cols], outF32s[0][off:off+cols])
					}
				}
			})
			return outputs, nil
		}
	}

	totalGroups := groupOffsets[numSibs]
	convertedInWave := false
	if !data.gatedMul && allCached && M <= 6 && totalGroups > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		// Single unified parallel wave across all siblings' 32-column strip groups (1 barrier total!).
		// For M == 1 (purely DRAM-bound decode), cap workers to DRAMWorkers so extra cores do not
		// add barrier/CCD contention past memory saturation.
		maxWorkers := 0
		if M == 1 || gobackend.IsAVX512VNNIAllowed {
			totalPanelBytes := 0
			for i := range numSibs {
				totalPanelBytes += len(cachedPanels[i])
			}
			maxWorkers = backend.DRAMWorkers(totalPanelBytes)
			if M > 1 {
				maxWorkers = min(backend.Scheduler.EffectiveParallelism(), maxWorkers*2)
			}
		}
		canConvertInWave := true
		for i := range numSibs {
			if actFns[i] == nil && data.siblings[i].activation.Type != compute.ActivationNone {
				canConvertInWave = false
				break
			}
		}
		convertedInWave = canConvertInWave
		backend.Scheduler.ParallelizeChunksUpTo(totalGroups, 1, maxWorkers, func(gStart, gEnd int) {
			sibIdx := 0
			for g := gStart; g < gEnd; {
				for sibIdx+1 < numSibs && g >= groupOffsets[sibIdx+1] {
					sibIdx++
				}
				sib := &data.siblings[sibIdx]
				gHi := min(gEnd, groupOffsets[sibIdx+1])
				localG0 := g - groupOffsets[sibIdx]
				localG1 := gHi - groupOffsets[sibIdx]
				strip0 := localG0 * 2
				strip1 := min(localG1*2, sib.numStrips)
				colStart := strip0 * QuantizedPanelStripCols
				cols := min(strip1*QuantizedPanelStripCols, sib.N) - colStart

				var chunkBias []float32
				if biasF32s[sibIdx] != nil {
					chunkBias = biasF32s[sibIdx][colStart : colStart+cols]
				}
				cfg := QuantizedPanelGEMMConfig{
					Backend:        nil, // run synchronously on this worker's slice of strips
					Qx:             qx,
					DxPairs:        dxPairs,
					Panel:          cachedPanels[sibIdx][strip0*sib.stripBytes : strip1*sib.stripBytes],
					Bias:           chunkBias,
					Out:            outF32s[sibIdx],
					M:              M,
					N:              sib.N,
					NStart:         colStart,
					ChunkCols:      cols,
					KPadded:        kPadded,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib.panelFmt,
					SymOffset:      sib.symOffset,
					WideUnsigned:   sib.wideUnsigned,
					ActFn:          actFns[sibIdx],
				}
				dispatchQuantizedPanelGEMM(&cfg)
				if canConvertInWave {
					switch outputs[sibIdx].RawShape.DType {
					case dtypes.Float16:
						dst := outputs[sibIdx].Flat.([]float16.Float16)
						src := outF32s[sibIdx]
						for m := range M {
							off := m*sib.N + colStart
							halfConv.Float32ToFloat16(dst[off:off+cols], src[off:off+cols])
						}
					case dtypes.BFloat16:
						dst := outputs[sibIdx].Flat.([]bfloat16.BFloat16)
						src := outF32s[sibIdx]
						for m := range M {
							off := m*sib.N + colStart
							halfConv.Float32ToBFloat16(dst[off:off+cols], src[off:off+cols])
						}
					}
				}
				g = gHi
			}
		})
	} else {
		// Prefill (M > 6), uncached weights, or single-threaded mode: execute siblings sequentially
		// while reusing the already-quantized (qx, dxPairs) and keeping one weight matrix L3-hot.
		canFuseHalfAll := !data.gatedMul
		for i := range numSibs {
			sib := &data.siblings[i]
			var tilePostFn func(tileRow []float32, m, colStart int)
			if !data.gatedMul {
				if actFns[i] != nil || sib.activation.Type == compute.ActivationNone {
					tilePostFn = makeHalfTilePostFn(outputs[i], sib.N)
				}
				if tilePostFn == nil && outputs[i].RawShape.DType != dtypes.Float32 {
					canFuseHalfAll = false
				}
			}
			if cachedPanels[i] != nil {
				var chunkBias []float32
				if biasF32s[i] != nil {
					chunkBias = biasF32s[i][:sib.N]
				}
				cfg := QuantizedPanelGEMMConfig{
					Backend:        backend,
					Qx:             qx,
					DxPairs:        dxPairs,
					Panel:          cachedPanels[i],
					Bias:           chunkBias,
					Out:            outF32s[i],
					M:              M,
					N:              sib.N,
					NStart:         0,
					ChunkCols:      sib.N,
					KPadded:        kPadded,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib.panelFmt,
					SymOffset:      sib.symOffset,
					WideUnsigned:   sib.wideUnsigned,
					ActFn:          actFns[i],
					TilePostFn:     tilePostFn,
				}
				dispatchQuantizedPanelGEMM(&cfg)
				continue
			}

			wBuf := inputs[sib.weightSlot]
			colChunk := selectQuantizedPanelColChunk(sib.N, sib.stripBytes)
			maxStrips := (colChunk + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
			panelBuf, pErr := backend.GetBuffer(shapes.Make(dtypes.Uint8, maxStrips*sib.stripBytes))
			if pErr != nil {
				releaseOutputs(numOuts)
				return nil, pErr
			}
			panel := panelBuf.Flat.([]uint8)
			if data.scheme == compute.QuantGGML {
				weights := wBuf.Flat.([]uint8)
				bytesPerRowW := wBuf.RawShape.Dimensions[1]
				for nStart := 0; nStart < sib.N; nStart += colChunk {
					chunkCols := min(colChunk, sib.N-nStart)
					numStrips := (chunkCols + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
					unpackGGMLWeightStrips(
						backend, weights, bytesPerRowW, sib.wType, sib.panelFmt,
						nStart, chunkCols, sib.stripBytes, panel[:numStrips*sib.stripBytes],
					)
					var chunkBias []float32
					if biasF32s[i] != nil {
						chunkBias = biasF32s[i][nStart : nStart+chunkCols]
					}
					cfg := QuantizedPanelGEMMConfig{
						Backend:        backend,
						Qx:             qx,
						DxPairs:        dxPairs,
						Panel:          panel[:numStrips*sib.stripBytes],
						Bias:           chunkBias,
						Out:            outF32s[i],
						M:              M,
						N:              sib.N,
						NStart:         nStart,
						ChunkCols:      chunkCols,
						KPadded:        kPadded,
						NumSubBlocks:   numSubBlocks,
						QuadsPerSubBlk: quadsPerSubBlk,
						Format:         sib.panelFmt,
						SymOffset:      sib.symOffset,
						WideUnsigned:   sib.wideUnsigned,
						ActFn:          actFns[i],
						TilePostFn:     tilePostFn,
					}
					dispatchQuantizedPanelGEMM(&cfg)
				}
			} else {
				var wScaleBuf *gobackend.Buffer
				if sib.wScaleSlot >= 0 {
					wScaleBuf = inputs[sib.wScaleSlot]
				}
				wScales, releaseWScale, sErr := resolveCachedFloat32Slice(backend, wScaleBuf, sib.origData.wScaleConstantData)
				if sErr != nil {
					backend.PutBuffer(panelBuf)
					releaseOutputs(numOuts)
					return nil, sErr
				}
				var wZPF32 []float32
				var releaseZP func()
				var wZPBuf *gobackend.Buffer
				if sib.wZPSlot >= 0 {
					wZPBuf = inputs[sib.wZPSlot]
				}
				if wZPBuf != nil || sib.origData.wZPConstantData != nil {
					var zErr error
					wZPF32, releaseZP, zErr = resolveCachedZeroPointFloat32Slice(backend, wZPBuf, sib.origData.wZPConstantData)
					if zErr != nil {
						releaseWScale()
						backend.PutBuffer(panelBuf)
						releaseOutputs(numOuts)
						return nil, zErr
					}
				}
				isIO := sib.origData.weightLayout == compute.DenseLayoutInputOutputs
				for nStart := 0; nStart < sib.N; nStart += colChunk {
					chunkCols := min(colChunk, sib.N-nStart)
					numStrips := (chunkCols + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
					unpackQuantLinearStrips(
						backend, wBuf, sib.origData.weightDType, isIO, wScales, wZPF32,
						sib.origData.info.WeightScaleLayout, sib.origData.info.WeightZeroPointLayout,
						K, sib.N, nStart, chunkCols, subBlockSize, quadsPerSubBlk, numSubBlocks, sib.panelFmt,
						panel[:numStrips*sib.stripBytes],
					)
					var chunkBias []float32
					if biasF32s[i] != nil {
						chunkBias = biasF32s[i][nStart : nStart+chunkCols]
					}
					cfg := QuantizedPanelGEMMConfig{
						Backend:        backend,
						Qx:             qx,
						DxPairs:        dxPairs,
						Panel:          panel[:numStrips*sib.stripBytes],
						Bias:           chunkBias,
						Out:            outF32s[i],
						M:              M,
						N:              sib.N,
						NStart:         nStart,
						ChunkCols:      chunkCols,
						KPadded:        kPadded,
						NumSubBlocks:   numSubBlocks,
						QuadsPerSubBlk: quadsPerSubBlk,
						Format:         sib.panelFmt,
						SymOffset:      sib.symOffset,
						WideUnsigned:   sib.wideUnsigned,
						ActFn:          actFns[i],
						TilePostFn:     tilePostFn,
					}
					dispatchQuantizedPanelGEMM(&cfg)
				}
				if releaseZP != nil {
					releaseZP()
				}
				releaseWScale()
			}
			backend.PutBuffer(panelBuf)
		}
		if canFuseHalfAll {
			convertedInWave = true
		}
	}

	// Post-process any non-tile-fused activations, fallback gated multiply, and half-precision conversions.
	for i := range numSibs {
		sib := &data.siblings[i]
		if actFns[i] == nil && sib.activation.Type != compute.ActivationNone {
			applyActivationConfigFloat32(backend, sib.activation, outF32s[i])
		}
	}
	if data.gatedMul {
		mulFloat32SlicesFn(outF32s[0], outF32s[0], outF32s[1])
	}
	for i := range numOuts {
		if convertedInWave {
			continue
		}
		switch outputs[i].RawShape.DType {
		case dtypes.Float32:
		case dtypes.Float16:
			convertFloat32SliceToFloat16(backend, outF32s[i], outputs[i].Flat.([]float16.Float16))
		case dtypes.BFloat16:
			convertFloat32SliceToBFloat16(backend, outF32s[i], outputs[i].Flat.([]bfloat16.BFloat16))
		default:
			releaseOutputs(numOuts)
			return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedMultiQuantizedDense: unsupported output DType %s", outputs[i].RawShape.DType)
		}
	}

	return outputs, nil
}
