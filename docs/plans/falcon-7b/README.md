# Falcon-7B Support

## Scope and baseline

Add the original bias-free, parallel-attention MQA `tiiuae/falcon-7b`
checkpoint to the existing SGLang/CUDA deployment boundary. The source declares
32 layers, hidden width 4544, 71 query heads, one KV head and BF16 weights.
The baseline already provides ungated Dense projections and exact GELU.
Reuse those contracts without changing native execution or resource accounting.

## Integration

Register a repository-owned Falcon model through the pinned SGLang registry.
Preserve original QKV ordering, unscaled RoPE, shared LayerNorm and parallel
residual order. Keep attention TP1/DP1 and omit FFN tensors from attention-side
loading. Compile checkpoint FFNs as ungated up/down projections with exact
GELU. Reject unsupported decoder variants, biases, quantization and ALiBi.
Set the attention FlashInfer workspace minimum to 512 MiB before construction
because the original 71-head MQA Decode plan exceeds its 384 MiB default.

## Qualification

Portable scenes cover FFN TP1 and TP2. Compare layers 0 and 31 with independent
Transformers FalconMLP using BF16 inputs of 1, 32 and 4096 rows. Retain the
reference identity in numerical evidence. Compare Eager, Decode Full and
Decode Full plus Prefill Breakable using the baseline's same-prefix distribution
qualification, including the matching-Prefill Eager-Decode reference.
Compare terminal-Prefill distributions with an independent Transformers full
model using the existing Prefill KL limit. Each process retires before the next
model load. This full-model comparison uses normalized distributions; raw-logit
comparison is not claimed.

Before claiming support, complete required strict repository regression and
invalidated qualifications on one source/native-module identity, align current
design documents, and update the exact support-table row. Until then retain
unsupported status. Falcon 40B/11B/180B, quantization and attention TP greater
than one remain outside this task.
