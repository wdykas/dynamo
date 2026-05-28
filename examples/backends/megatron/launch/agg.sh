#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Aggregated serving with Megatron-LM behind the Dynamo frontend.
#
# Brings up:
#   * dynamo.frontend on $DYN_HTTP_PORT (default 8000) — OpenAI-compatible HTTP.
#   * dynamo.megatron.unified_main under torchrun across $TP * $PP GPUs.
#
# Required env vars:
#   MODEL              Free-form name the model is registered as (served name).
#   CKPT               Path to the Megatron-LM checkpoint directory.
#   TOKENIZER_MODEL    Path to the tokenizer model file (e.g. SentencePiece).
#   MEGATRON_PATH      Path to the Megatron-LM repo root (added to PYTHONPATH).
#
# Optional env vars (with defaults):
#   TP                 Tensor model parallel size (default 1).
#   PP                 Pipeline model parallel size (default 1).
#   NNODES             Number of nodes for torchrun (default 1).
#   NODE_RANK          This node's rank (default 0).
#   MASTER_ADDR        Master address (default 127.0.0.1).
#   MASTER_PORT        Master port (default 29500).
#   DYN_HTTP_PORT      Dynamo frontend port (default 8000).
#   MAX_NUM_SEQS       Capacity hint published to the Dynamo router (default 256).
#   MAX_NUM_BATCHED    Capacity hint (default 8192).
#   KV_BLOCK_SIZE      KV block size in tokens for routing hint (default 64).

set -euo pipefail
trap 'echo "Cleaning up..."; kill 0' EXIT

: "${MODEL:?MODEL must be set}"
: "${CKPT:?CKPT must be set}"
: "${TOKENIZER_MODEL:?TOKENIZER_MODEL must be set}"
: "${MEGATRON_PATH:?MEGATRON_PATH must be set to the Megatron-LM repo root}"

TP="${TP:-1}"
PP="${PP:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
DYN_HTTP_PORT="${DYN_HTTP_PORT:-8000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_NUM_BATCHED="${MAX_NUM_BATCHED:-8192}"
KV_BLOCK_SIZE="${KV_BLOCK_SIZE:-64}"

NPROC_PER_NODE=$(( TP * PP ))

export PYTHONPATH="$MEGATRON_PATH:${PYTHONPATH:-}"

echo "Starting dynamo.frontend on port $DYN_HTTP_PORT ..."
python -m dynamo.frontend --http-port "$DYN_HTTP_PORT" &
FRONTEND_PID=$!

echo "Starting Megatron worker with TP=$TP PP=$PP across $NPROC_PER_NODE GPUs ..."
torchrun \
    --nproc_per_node="$NPROC_PER_NODE" \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    -m dynamo.megatron.unified_main \
        --model "$MODEL" \
        --served-model-name "$MODEL" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_NUM_BATCHED" \
        --kv-cache-block-size "$KV_BLOCK_SIZE" \
        -- \
        --tensor-model-parallel-size "$TP" \
        --pipeline-model-parallel-size "$PP" \
        --load "$CKPT" \
        --tokenizer-model "$TOKENIZER_MODEL" \
        --inference-dynamic-batching-block-size "$KV_BLOCK_SIZE" \
        --inference-dynamic-batching-max-requests "$MAX_NUM_SEQS" \
        --inference-dynamic-batching-max-tokens "$MAX_NUM_BATCHED" \
        "$@" &
WORKER_PID=$!

wait -n "$FRONTEND_PID" "$WORKER_PID"
