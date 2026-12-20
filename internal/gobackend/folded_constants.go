// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"sync/atomic"

	"github.com/gomlx/compute"
)

const (
	// maxFoldedConstantBytes caps the byte size of any single cached constant-subgraph frontier.
	maxFoldedConstantBytes = 4 * 1024 * 1024 // 4 MiB

	// maxTotalFoldedConstantBytes caps the aggregate cached constant-subgraph bytes per FunctionExecutable.
	maxTotalFoldedConstantBytes = 64 * 1024 * 1024 // 64 MiB
)

// setupFoldedConstants identifies pure-constant subgraphs that are not already handled by
// setupConstantSubgraphCaching (e.g., ConvertDType/Transpose of conv1d weights, Exp of A_log,
// ConvertDType of norm weights) and marks their frontier nodes for lazy caching on first execution.
// Interior nodes whose sole frontier is cached are skipped on subsequent executions.
func (fe *FunctionExecutable) setupFoldedConstants() {
	n := fe.NumNodesToProcess
	if n == 0 || len(fe.Schedule) == 0 {
		return
	}

	isOutput := make([]bool, n)
	for _, out := range fe.OutputNodes {
		if out != nil && out.Index < n {
			isOutput[out.Index] = true
		}
	}

	eligible := make([]bool, n)
	hasNonTrivial := make([]bool, n)
	anyEligible := false
	for _, nodeIdx := range fe.Schedule {
		if fe.NumUses[nodeIdx] == 0 {
			continue
		}
		node := fe.Function.Nodes[nodeIdx]
		if node == nil || !node.IsConstant() || node.OpType == compute.OpTypeConstant {
			continue
		}
		switch node.OpType {
		case compute.OpTypeReshape, compute.OpTypeIdentity, compute.OpTypeBitcast:
			for _, in := range node.Inputs {
				if in.Index < n && hasNonTrivial[in.Index] {
					hasNonTrivial[nodeIdx] = true
					break
				}
			}
		default:
			hasNonTrivial[nodeIdx] = true
		}
		if node.OpType == compute.OpTypeAllReduce ||
			node.OpType == compute.OpTypeOptimizationBarrier ||
			node.OpType == compute.OpTypeSchedulingBarrier ||
			node.Shape.IsDynamic() || node.Shape.IsZeroSize() ||
			node.IsMultiOutputs() || node.IsNodeSelectOutput ||
			node.IsZeroSizeShapeOnly ||
			len(node.CapturedInputs) > 0 ||
			NodeClosureExecutors[node.OpType] != nil {
			continue
		}
		if _, isCacher := node.Data.(ConstantCacheNodeData); isCacher {
			continue
		}
		if fe.skipIfCachedConstant != nil && fe.skipIfCachedConstant[nodeIdx] != nil {
			continue
		}
		if node.Shape.ByteSize() > maxFoldedConstantBytes {
			continue
		}
		eligible[nodeIdx] = true
		anyEligible = true
	}
	if !anyEligible {
		return
	}

	// Mark frontier nodes: eligible constant nodes consumed by an output or by any non-eligible
	// live node, provided the constant subgraph contains at least one non-trivial op.
	isFrontier := make([]bool, n)
	var totalBytes int64
	numFrontiers := 0
	for _, nodeIdx := range fe.Schedule {
		if !eligible[nodeIdx] || !hasNonTrivial[nodeIdx] {
			continue
		}
		frontier := isOutput[nodeIdx]
		if !frontier {
			for _, depIdx := range fe.Dependents[nodeIdx] {
				if depIdx < n && fe.NumUses[depIdx] > 0 && !eligible[depIdx] {
					frontier = true
					break
				}
			}
		}
		if !frontier {
			continue
		}
		sz := fe.Function.Nodes[nodeIdx].Shape.ByteSize()
		if totalBytes+sz > maxTotalFoldedConstantBytes {
			continue
		}
		isFrontier[nodeIdx] = true
		totalBytes += sz
		numFrontiers++
	}
	if numFrontiers == 0 {
		return
	}

	// Reverse topological pass: mark interior eligible nodes whose every live dependent
	// flows exclusively to a single frontier node f.
	skipFrontier := make([]int32, n)
	for i := range skipFrontier {
		skipFrontier[i] = -1
	}
	for i := len(fe.Schedule) - 1; i >= 0; i-- {
		u := fe.Schedule[i]
		if !eligible[u] || isFrontier[u] || isOutput[u] {
			continue
		}
		target := int32(-1)
		valid := false
		for _, d := range fe.Dependents[u] {
			if d >= n || fe.NumUses[d] == 0 {
				continue
			}
			var dt int32
			if isFrontier[d] {
				dt = int32(d)
			} else {
				dt = skipFrontier[d]
			}
			if dt < 0 {
				valid = false
				break
			}
			if target < 0 {
				target = dt
				valid = true
			} else if target != dt {
				valid = false
				break
			}
		}
		if valid {
			skipFrontier[u] = target
		}
	}

	fe.isFoldedFrontier = isFrontier
	fe.skipIfFoldedFrontier = skipFrontier
	fe.foldedConstants = make([]atomic.Pointer[Buffer], n)
}

// releaseSkippedNodeInputs updates usage counts and releases any owned input buffers for a node
// skipped via the folded-constant cache (e.g., if a concurrent execution populated the frontier
// after this execution had already computed an interior node).
func (fe *FunctionExecutable) releaseSkippedNodeInputs(backend *Backend, node *Node, execBuf *funcExecBuffers) {
	for _, input := range node.Inputs {
		inputIdx := input.Index
		buf := execBuf.results[inputIdx]
		newCount := execBuf.numUsed[inputIdx].Add(1)
		if int(newCount) == fe.NumUses[inputIdx] {
			if execBuf.owned[inputIdx] && buf != nil {
				backend.PutBuffer(buf)
			}
			execBuf.results[inputIdx] = nil
		}
	}
}

// Finalize releases cached folded-constant buffers and specializations owned by this FunctionExecutable.
// Must only be called after all in-flight executions of this executable have completed.
func (fe *FunctionExecutable) Finalize() {
	if fe == nil {
		return
	}
	fe.specializations.Clear()
	for i := range fe.foldedConstants {
		if buf := fe.foldedConstants[i].Swap(nil); buf != nil {
			fe.Backend.PutBuffer(buf)
		}
	}
}
