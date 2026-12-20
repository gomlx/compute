// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package passes implements the compile-time gobackend.GraphTransformation passes
// registered via gobackend.RegisterTransformation and executed in descending priority
// order during Builder.Optimize() (before FunctionExecutable compilation).
//
// Registered passes (in execution order):
//   - Priority 110: WhileLoopInvariantMotion (while_licm.go) — eliminates pass-through While state slots and hoists pure loop-invariant subgraphs out of While bodies.
//   - Priority 100: ImplicitBroadcastFusion (implicitbroadcast.go) — folds redundant BroadcastInDim into binary/unary/Where ops.
//   - Priority  90: RMSNormFusion (rmsnorm.go) — fuses decomposed RMSNorm subgraphs into OpTypeFusedLayerNorm (executors in internal/gobackend/fusedops/rmsnorm*.go).
//   - Priority  80: QuantizeFusion (fuse_quantize.go) — fuses quantization/dequantization chains into CustomExecutor nodes (executors in internal/gobackend/ops/fuse_quantize*.go).
//   - Priority  70: WhileCondOptimization (while_cond.go) — detects counted-loop While conditions and populates ops.WhileNode.FastCond (executor in internal/gobackend/ops/while.go).
package passes
