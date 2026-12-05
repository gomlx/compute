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

// MultiQuantizedDenseShareKey returns a grouping key for sibling GGML FusedQuantizedDense
// projections sharing the same float activation input x and identical activation quantization
// parameters (K, subBlockSize, q8KSuperBlocks, float compute dtype).
func (d *nodeFusedQuantizedDense) MultiQuantizedDenseShareKey() (string, bool) {
	if d == nil ||
		d.weightScheme != compute.QuantGGML ||
		!d.quantizedMatmul ||
		d.hasXQuant ||
		d.hasOutputQuant ||
		d.info.K <= 0 ||
		d.info.N <= 0 ||
		d.wScaleIdx >= 0 ||
		d.wZPIdx >= 0 ||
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
	subBlockSize, _, _, _, ok := ggmlPanelSpec(d.weightGGMLType, d.info.K)
	if !ok || d.info.K%subBlockSize != 0 {
		return "", false
	}
	q8K := d.weightGGMLType.ValuesPerBlock() == 256
	return fmt.Sprintf("GGML:%d:K=%d:sub=%d:q8k=%t", d.info.FloatComputeDType, d.info.K, subBlockSize, q8K), true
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
	activation   compute.ActivationConfig
}

// nodeFusedMultiQuantizedDense stores metadata for a compile-time fused group of sibling
// GGML FusedQuantizedDense projections sharing the same activation input x (node.Inputs[0]).
type nodeFusedMultiQuantizedDense struct {
	K              int
	subBlockSize   int
	q8KSuperBlocks bool
	floatDType     dtypes.DType
	siblings       []multiQDSibling
	slotToTarget   map[int]multiQDSlotTarget
}

var (
	_ gobackend.ConditionalConstantCacheNodeData = (*nodeFusedMultiQuantizedDense)(nil)
	_ gobackend.RecomputableNodeData             = (*nodeFusedMultiQuantizedDense)(nil)
)

func buildFusedMultiQuantizedDenseData(siblings []*gobackend.Node, weightInputSlots, biasInputSlots []int) any {
	if len(siblings) < 2 || len(weightInputSlots) != len(siblings) || len(biasInputSlots) != len(siblings) {
		return nil
	}
	first, ok := siblings[0].Data.(*nodeFusedQuantizedDense)
	if !ok || first == nil {
		return nil
	}
	subBlockSize, _, _, _, ok := ggmlPanelSpec(first.weightGGMLType, first.info.K)
	if !ok || first.info.K%subBlockSize != 0 {
		return nil
	}
	numSubBlocks := first.info.K / subBlockSize
	quadsPerSubBlk := subBlockSize / 4
	md := &nodeFusedMultiQuantizedDense{
		K:              first.info.K,
		subBlockSize:   subBlockSize,
		q8KSuperBlocks: first.weightGGMLType.ValuesPerBlock() == 256,
		floatDType:     first.info.FloatComputeDType,
		siblings:       make([]multiQDSibling, len(siblings)),
		slotToTarget:   make(map[int]multiQDSlotTarget, 2*len(siblings)),
	}
	for i, sibNode := range siblings {
		sibData, ok := sibNode.Data.(*nodeFusedQuantizedDense)
		if !ok || sibData == nil {
			return nil
		}
		sb, panelFmt, symOff, wideUnsigned, ok := ggmlPanelSpec(sibData.weightGGMLType, sibData.info.K)
		if !ok || sb != subBlockSize || sibData.info.K != md.K {
			return nil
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
			weightSlot:   weightInputSlots[i],
			biasSlot:     biasInputSlots[i],
			activation:   sibData.activation,
		}
		md.slotToTarget[weightInputSlots[i]] = multiQDSlotTarget{sibIdx: i, origSlot: 1}
		if biasInputSlots[i] >= 0 && sibData.biasIdx >= 0 {
			md.slotToTarget[biasInputSlots[i]] = multiQDSlotTarget{sibIdx: i, origSlot: sibData.biasIdx}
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
	outputs := make([]*gobackend.Buffer, numSibs)

	releaseOutputs := func(count int) {
		for i := range count {
			if outputs[i] != nil {
				backend.PutBuffer(outputs[i])
			}
		}
	}

	allEmpty := true
	xShape := xBuf.RawShape
	for i, sib := range data.siblings {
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
	numSubBlocks := K / subBlockSize
	quadsPerSubBlk := subBlockSize / 4

	// Quantize shared activation input x ONCE into canonical (qx, dxPairs).
	qxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Int8, M, K))
	if err != nil {
		releaseOutputs(numSibs)
		return nil, err
	}
	defer backend.PutBuffer(qxBuf)
	dxBuf, err := backend.GetBuffer(shapes.Make(dtypes.Float32, M, numSubBlocks*2))
	if err != nil {
		releaseOutputs(numSibs)
		return nil, err
	}
	defer backend.PutBuffer(dxBuf)

	qx := qxBuf.Flat.([]int8)
	dxPairs := dxBuf.Flat.([]float32)

	xF32, releaseX, err := bufferToFloat32Slice(backend, xBuf)
	if err != nil {
		releaseOutputs(numSibs)
		return nil, err
	}
	quantizeGGMLPanelActivations(backend, xF32, qx, dxPairs, M, K, subBlockSize, data.q8KSuperBlocks)
	releaseX()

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
		if outputs[i].RawShape.DType == dtypes.Float32 {
			outF32s[i] = outputs[i].Flat.([]float32)
		} else {
			tmpBuf, bErr := backend.GetBuffer(shapes.Make(dtypes.Float32, M, sib.N))
			if bErr != nil {
				releaseOutputs(numSibs)
				return nil, bErr
			}
			tmpOutBufs[i] = tmpBuf
			outF32s[i] = tmpBuf.Flat.([]float32)
		}

		var bBuf *gobackend.Buffer
		if sib.biasSlot >= 0 {
			bBuf = inputs[sib.biasSlot]
		}
		if bBuf != nil || sib.origData.biasConstantData != nil {
			bf, rel, bErr := resolveCachedFloat32Slice(backend, bBuf, sib.origData.biasConstantData)
			if bErr != nil {
				releaseOutputs(numSibs)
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
			allCached = false
		}
		groupOffsets[i+1] = groupOffsets[i] + sib.numGroups
	}

	totalGroups := groupOffsets[numSibs]
	if allCached && M <= 6 && totalGroups > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
		// Single unified parallel wave across all siblings' 32-column strip groups (1 barrier total!).
		// For M == 1 (purely DRAM-bound decode), cap workers to DRAMWorkers so extra cores do not
		// add barrier/CCD contention past memory saturation.
		maxWorkers := 0
		if M == 1 {
			totalPanelBytes := 0
			for i := range numSibs {
				totalPanelBytes += len(cachedPanels[i])
			}
			maxWorkers = backend.DRAMWorkers(totalPanelBytes)
		}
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
					KPadded:        K,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib.panelFmt,
					SymOffset:      sib.symOffset,
					WideUnsigned:   sib.wideUnsigned,
					ActFn:          actFns[sibIdx],
				}
				dispatchQuantizedPanelGEMM(&cfg)
				g = gHi
			}
		})
	} else {
		// Prefill (M > 6), uncached weights, or single-threaded mode: execute siblings sequentially
		// while reusing the already-quantized (qx, dxPairs) and keeping one weight matrix L3-hot.
		for i := range numSibs {
			sib := &data.siblings[i]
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
					KPadded:        K,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib.panelFmt,
					SymOffset:      sib.symOffset,
					WideUnsigned:   sib.wideUnsigned,
					ActFn:          actFns[i],
				}
				dispatchQuantizedPanelGEMM(&cfg)
				continue
			}

			wBuf := inputs[sib.weightSlot]
			colChunk := selectQuantizedPanelColChunk(sib.N, sib.stripBytes)
			maxStrips := (colChunk + QuantizedPanelStripCols - 1) / QuantizedPanelStripCols
			panelBuf, pErr := backend.GetBuffer(shapes.Make(dtypes.Uint8, maxStrips*sib.stripBytes))
			if pErr != nil {
				releaseOutputs(numSibs)
				return nil, pErr
			}
			panel := panelBuf.Flat.([]uint8)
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
					KPadded:        K,
					NumSubBlocks:   numSubBlocks,
					QuadsPerSubBlk: quadsPerSubBlk,
					Format:         sib.panelFmt,
					SymOffset:      sib.symOffset,
					WideUnsigned:   sib.wideUnsigned,
					ActFn:          actFns[i],
				}
				dispatchQuantizedPanelGEMM(&cfg)
			}
			backend.PutBuffer(panelBuf)
		}
	}

	// Post-process any non-tile-fused activations and half-precision output conversions.
	for i := range numSibs {
		sib := &data.siblings[i]
		if actFns[i] == nil && sib.activation.Type != compute.ActivationNone {
			applyActivationConfigFloat32(backend, sib.activation, outF32s[i])
		}
		switch outputs[i].RawShape.DType {
		case dtypes.Float32:
		case dtypes.Float16:
			convertFloat32SliceToFloat16(backend, outF32s[i], outputs[i].Flat.([]float16.Float16))
		case dtypes.BFloat16:
			convertFloat32SliceToBFloat16(backend, outF32s[i], outputs[i].Flat.([]bfloat16.BFloat16))
		default:
			releaseOutputs(numSibs)
			return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedMultiQuantizedDense: unsupported output DType %s", outputs[i].RawShape.DType)
		}
	}

	return outputs, nil
}
