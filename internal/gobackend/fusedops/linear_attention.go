// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package fusedops

import (
	"math"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/internal/gobackend"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func init() {
	gobackend.RegisterFusedLinearAttention.Register(FusedLinearAttention, gobackend.PriorityGeneric)
	gobackend.MultiOutputsNodeExecutors[compute.OpTypeFusedLinearAttention] = execFusedLinearAttention
}

type nodeFusedLinearAttention struct {
	axesLayout       compute.AttentionAxesLayout
	logDecayIdx      int // -1 if nil
	betaIdx          int // -1 if nil
	initStateIdx     int // -1 if nil
	channelDecay     bool
	useQKL2Norm      bool
	queryScale       float64
	tiledKVHeads     bool
	returnFinalState bool
	quantizedMatmuls bool
}

func (d *nodeFusedLinearAttention) EqualNodeData(other gobackend.NodeDataComparable) bool {
	o := other.(*nodeFusedLinearAttention)
	return d.axesLayout == o.axesLayout &&
		d.logDecayIdx == o.logDecayIdx &&
		d.betaIdx == o.betaIdx &&
		d.initStateIdx == o.initStateIdx &&
		d.channelDecay == o.channelDecay &&
		d.useQKL2Norm == o.useQKL2Norm &&
		d.queryScale == o.queryScale &&
		d.tiledKVHeads == o.tiledKVHeads &&
		d.returnFinalState == o.returnFinalState &&
		d.quantizedMatmuls == o.quantizedMatmuls
}

// FusedLinearAttention builds a fused linear-attention / gated delta-rule node in gobackend.
func FusedLinearAttention(
	f *gobackend.Function,
	query, key, value compute.Value,
	axesLayout compute.AttentionAxesLayout,
	options *compute.FusedLinearAttentionConfig,
) (output, finalState compute.Value, err error) {
	var cfg compute.FusedLinearAttentionConfig
	if options != nil {
		cfg = *options
	}

	values := []compute.Value{query, key, value}
	data := &nodeFusedLinearAttention{
		axesLayout:       axesLayout,
		logDecayIdx:      -1,
		betaIdx:          -1,
		initStateIdx:     -1,
		useQKL2Norm:      cfg.UseQKL2Norm,
		queryScale:       cfg.QueryScale,
		tiledKVHeads:     cfg.TiledKVHeads,
		returnFinalState: cfg.ReturnFinalState,
		quantizedMatmuls: cfg.QuantizedMatmuls,
	}
	if cfg.LogDecay != nil {
		data.logDecayIdx = len(values)
		values = append(values, cfg.LogDecay)
	}
	if cfg.Beta != nil {
		data.betaIdx = len(values)
		values = append(values, cfg.Beta)
	}
	if cfg.InitialState != nil {
		data.initStateIdx = len(values)
		values = append(values, cfg.InitialState)
	}

	inputs, err := f.VerifyAndCastValues("FusedLinearAttention", values...)
	if err != nil {
		return nil, nil, err
	}

	var logDecayShape, betaShape, initStateShape shapes.Shape
	if data.logDecayIdx >= 0 {
		logDecayShape = inputs[data.logDecayIdx].Shape
		data.channelDecay = logDecayShape.Rank() == 4
	}
	if data.betaIdx >= 0 {
		betaShape = inputs[data.betaIdx].Shape
	}
	if data.initStateIdx >= 0 {
		initStateShape = inputs[data.initStateIdx].Shape
	}

	outShape, finalStateShape, err := shapeinference.FusedLinearAttention(
		inputs[0].Shape, inputs[1].Shape, inputs[2].Shape,
		axesLayout, logDecayShape, betaShape, initStateShape, cfg.ReturnFinalState,
	)
	if err != nil {
		return nil, nil, err
	}

	outShapes := []shapes.Shape{outShape}
	if cfg.ReturnFinalState {
		outShapes = append(outShapes, finalStateShape)
	}
	node := f.NewMultiOutputsNode(compute.OpTypeFusedLinearAttention, outShapes, inputs...)
	node.Data = data
	output = node.MultiOutputsNodes[0]
	if cfg.ReturnFinalState {
		finalState = node.MultiOutputsNodes[1]
	}
	return output, finalState, nil
}

func readFloatAt(buf *gobackend.Buffer, idx int) float64 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return float64(buf.Flat.([]float32)[idx])
	case dtypes.Float64:
		return buf.Flat.([]float64)[idx]
	case dtypes.Float16:
		return float64(buf.Flat.([]float16.Float16)[idx].Float32())
	case dtypes.BFloat16:
		return float64(buf.Flat.([]bfloat16.BFloat16)[idx].Float32())
	default:
		return 0
	}
}

func readFloat32At(buf *gobackend.Buffer, idx int) float32 {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		return buf.Flat.([]float32)[idx]
	case dtypes.Float64:
		return float32(buf.Flat.([]float64)[idx])
	case dtypes.Float16:
		return buf.Flat.([]float16.Float16)[idx].Float32()
	case dtypes.BFloat16:
		return buf.Flat.([]bfloat16.BFloat16)[idx].Float32()
	default:
		return 0
	}
}

func writeFloat32At(buf *gobackend.Buffer, idx int, v float32) {
	switch buf.RawShape.DType {
	case dtypes.Float32:
		buf.Flat.([]float32)[idx] = v
	case dtypes.Float16:
		buf.Flat.([]float16.Float16)[idx] = float16.FromFloat32(v)
	case dtypes.BFloat16:
		buf.Flat.([]bfloat16.BFloat16)[idx] = bfloat16.FromFloat32(v)
	}
}

func execFusedLinearAttention(backend *gobackend.Backend, node *gobackend.Node, inputs []*gobackend.Buffer, _ []bool) ([]*gobackend.Buffer, error) {
	data := node.Data.(*nodeFusedLinearAttention)
	qBuf, kBuf, vBuf := inputs[0], inputs[1], inputs[2]
	dt := qBuf.RawShape.DType
	if dt != dtypes.Float32 && dt != dtypes.Float64 && dt != dtypes.Float16 && dt != dtypes.BFloat16 {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedLinearAttention: unsupported dtype %s", dt)
	}

	seqAxis := data.axesLayout.SeqAxis()
	headsAxis := data.axesLayout.HeadsAxis()

	batchSize := qBuf.RawShape.Dimensions[0]
	seqLen := qBuf.RawShape.Dimensions[seqAxis]
	numKHeads := qBuf.RawShape.Dimensions[headsAxis]
	headKDim := qBuf.RawShape.Dimensions[3]
	numVHeads := vBuf.RawShape.Dimensions[headsAxis]
	headVDim := vBuf.RawShape.Dimensions[3]

	outShape := vBuf.RawShape.Clone()
	outBuf, err := backend.GetBuffer(outShape)
	if err != nil {
		return nil, err
	}

	var stateBuf *gobackend.Buffer
	if data.returnFinalState {
		stateDType := dtypes.Float32
		if dt == dtypes.Float64 {
			stateDType = dtypes.Float64
		}
		stateBuf, err = backend.GetBuffer(shapes.Make(stateDType, batchSize, numVHeads, headKDim, headVDim))
		if err != nil {
			backend.PutBuffer(outBuf)
			return nil, err
		}
	}

	var gBuf, betaBuf, initStateBuf *gobackend.Buffer
	if data.logDecayIdx >= 0 {
		gBuf = inputs[data.logDecayIdx]
	}
	if data.betaIdx >= 0 {
		betaBuf = inputs[data.betaIdx]
	}
	if data.initStateIdx >= 0 {
		initStateBuf = inputs[data.initStateIdx]
	}

	scale := data.queryScale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headKDim))
	} else if scale < 0 {
		scale = 1.0
	}

	isBSHD := data.axesLayout == compute.AttentionAxesLayoutBSHD
	headRepeat := numVHeads / numKHeads
	totalHeads := batchSize * numVHeads

	if dt == dtypes.Float64 {
		runHead := func(bh int) {
			b := bh / numVHeads
			h := bh % numVHeads
			hk := h / headRepeat
			if data.tiledKVHeads {
				hk = h % numKHeads
			}
			state := make([]float64, headKDim*headVDim)
			if initStateBuf != nil {
				base := ((b*numVHeads + h) * headKDim) * headVDim
				for i := range state {
					state[i] = readFloatAt(initStateBuf, base+i)
				}
			}
			qVec := make([]float64, headKDim)
			kVec := make([]float64, headKDim)
			kvMem := make([]float64, headVDim)
			qFlat := qBuf.Flat.([]float64)
			kFlat := kBuf.Flat.([]float64)
			vFlat := vBuf.Flat.([]float64)
			outFlat := outBuf.Flat.([]float64)

			for t := range seqLen {
				var qOff, vOff, gbOff int
				if isBSHD {
					qOff = ((b*seqLen+t)*numKHeads + hk) * headKDim
					vOff = ((b*seqLen+t)*numVHeads + h) * headVDim
					gbOff = (b*seqLen+t)*numVHeads + h
				} else {
					qOff = ((b*numKHeads+hk)*seqLen + t) * headKDim
					vOff = ((b*numVHeads+h)*seqLen + t) * headVDim
					gbOff = (b*numVHeads+h)*seqLen + t
				}

				copy(qVec, qFlat[qOff:qOff+headKDim])
				copy(kVec, kFlat[qOff:qOff+headKDim])
				if data.useQKL2Norm {
					var qSq, kSq float64
					for i := range headKDim {
						qSq += qVec[i] * qVec[i]
						kSq += kVec[i] * kVec[i]
					}
					invQ := 1.0 / math.Sqrt(qSq+1e-6)
					invK := 1.0 / math.Sqrt(kSq+1e-6)
					for i := range headKDim {
						qVec[i] *= invQ
						kVec[i] *= invK
					}
				}
				if scale != 1.0 {
					for i := range headKDim {
						qVec[i] *= scale
					}
				}

				// 1. Decay state.
				if gBuf != nil {
					if data.channelDecay {
						gOff := gbOff * headKDim
						for i := range headKDim {
							dec := math.Exp(readFloatAt(gBuf, gOff+i))
							row := state[i*headVDim : (i+1)*headVDim]
							for j := range headVDim {
								row[j] *= dec
							}
						}
					} else {
						dec := math.Exp(readFloatAt(gBuf, gbOff))
						for i := range state {
							state[i] *= dec
						}
					}
				}

				// 2. Update state.
				vRow := vFlat[vOff : vOff+headVDim]
				if betaBuf != nil {
					betaVal := readFloatAt(betaBuf, gbOff)
					clear(kvMem)
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							kvMem[j] += ki * row[j]
						}
					}
					for j := range headVDim {
						kvMem[j] = (vRow[j] - kvMem[j]) * betaVal
					}
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							row[j] += ki * kvMem[j]
						}
					}
				} else {
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							row[j] += ki * vRow[j]
						}
					}
				}

				// 3. Output o_t = q_t^T S.
				oRow := outFlat[vOff : vOff+headVDim]
				clear(oRow)
				for i := range headKDim {
					qi := qVec[i]
					row := state[i*headVDim : (i+1)*headVDim]
					for j := range headVDim {
						oRow[j] += qi * row[j]
					}
				}
			}

			if stateBuf != nil {
				base := ((b*numVHeads + h) * headKDim) * headVDim
				copy(stateBuf.Flat.([]float64)[base:base+len(state)], state)
			}
		}

		if totalHeads > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			backend.Scheduler.ParallelizeChunks(totalHeads, 1, func(start, end int) {
				for bh := start; bh < end; bh++ {
					runHead(bh)
				}
			})
		} else {
			for bh := range totalHeads {
				runHead(bh)
			}
		}
	} else {
		// Float32, Float16, BFloat16: accumulate in Float32 for numerical stability.
		scaleF32 := float32(scale)
		runHead := func(bh int) {
			b := bh / numVHeads
			h := bh % numVHeads
			hk := h / headRepeat
			if data.tiledKVHeads {
				hk = h % numKHeads
			}
			state := make([]float32, headKDim*headVDim)
			if initStateBuf != nil {
				base := ((b*numVHeads + h) * headKDim) * headVDim
				for i := range state {
					state[i] = readFloat32At(initStateBuf, base+i)
				}
			}
			qVec := make([]float32, headKDim)
			kVec := make([]float32, headKDim)
			vVec := make([]float32, headVDim)
			kvMem := make([]float32, headVDim)
			oVec := make([]float32, headVDim)

			for t := range seqLen {
				var qOff, vOff, gbOff int
				if isBSHD {
					qOff = ((b*seqLen+t)*numKHeads + hk) * headKDim
					vOff = ((b*seqLen+t)*numVHeads + h) * headVDim
					gbOff = (b*seqLen+t)*numVHeads + h
				} else {
					qOff = ((b*numKHeads+hk)*seqLen + t) * headKDim
					vOff = ((b*numVHeads+h)*seqLen + t) * headVDim
					gbOff = (b*numVHeads+h)*seqLen + t
				}

				for i := range headKDim {
					qVec[i] = readFloat32At(qBuf, qOff+i)
					kVec[i] = readFloat32At(kBuf, qOff+i)
				}
				if data.useQKL2Norm {
					var qSq, kSq float32
					for i := range headKDim {
						qSq += qVec[i] * qVec[i]
						kSq += kVec[i] * kVec[i]
					}
					invQ := float32(1.0 / math.Sqrt(float64(qSq)+1e-6))
					invK := float32(1.0 / math.Sqrt(float64(kSq)+1e-6))
					for i := range headKDim {
						qVec[i] *= invQ
						kVec[i] *= invK
					}
				}
				if scaleF32 != 1.0 {
					for i := range headKDim {
						qVec[i] *= scaleF32
					}
				}

				// 1. Decay state.
				if gBuf != nil {
					if data.channelDecay {
						gOff := gbOff * headKDim
						for i := range headKDim {
							dec := float32(math.Exp(float64(readFloat32At(gBuf, gOff+i))))
							row := state[i*headVDim : (i+1)*headVDim]
							for j := range headVDim {
								row[j] *= dec
							}
						}
					} else {
						dec := float32(math.Exp(float64(readFloat32At(gBuf, gbOff))))
						for i := range state {
							state[i] *= dec
						}
					}
				}

				// 2. Update state.
				for j := range headVDim {
					vVec[j] = readFloat32At(vBuf, vOff+j)
				}
				if betaBuf != nil {
					betaVal := readFloat32At(betaBuf, gbOff)
					clear(kvMem)
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							kvMem[j] += ki * row[j]
						}
					}
					for j := range headVDim {
						kvMem[j] = (vVec[j] - kvMem[j]) * betaVal
					}
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							row[j] += ki * kvMem[j]
						}
					}
				} else {
					for i := range headKDim {
						ki := kVec[i]
						row := state[i*headVDim : (i+1)*headVDim]
						for j := range headVDim {
							row[j] += ki * vVec[j]
						}
					}
				}

				// 3. Output o_t = q_t^T S.
				clear(oVec)
				for i := range headKDim {
					qi := qVec[i]
					row := state[i*headVDim : (i+1)*headVDim]
					for j := range headVDim {
						oVec[j] += qi * row[j]
					}
				}
				for j := range headVDim {
					writeFloat32At(outBuf, vOff+j, oVec[j])
				}
			}

			if stateBuf != nil {
				base := ((b*numVHeads + h) * headKDim) * headVDim
				copy(stateBuf.Flat.([]float32)[base:base+len(state)], state)
			}
		}

		if totalHeads > 1 && backend.Scheduler != nil && backend.Scheduler.IsEnabled() {
			backend.Scheduler.ParallelizeChunks(totalHeads, 1, func(start, end int) {
				for bh := start; bh < end; bh++ {
					runHead(bh)
				}
			})
		} else {
			for bh := range totalHeads {
				runHead(bh)
			}
		}
	}

	if stateBuf != nil {
		return []*gobackend.Buffer{outBuf, stateBuf}, nil
	}
	return []*gobackend.Buffer{outBuf}, nil
}
