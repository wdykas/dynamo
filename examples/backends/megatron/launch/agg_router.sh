#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Aggregated serving with KV-aware routing across N Megatron-LM workers.
#
# Each worker publishes its prefix-cache block events to Dynamo's
# KvEventPublisher so the frontend's KV router can target the worker that
# already has a prompt's prefix cached. Requires Megatron's prefix caching
# to be enabled on the engine.
#
# Required env vars:
#   MODEL              Served model name.
#   CKPT               Megatron-LM checkpoint path.
#   TOKENIZER_MODEL    Tokenizer file path.
#   MEGATRON_PATH      Megatron-LM repo root (added to PYTHONPATH).
#
# Optional env vars (with defaults):
#   NUM_WORKERS        How many backend workers to start (default 2).
#   TP                 Tensor model parallel size per worker (default 1).
#   PP                 Pipeline model parallel size per worker (default 1).
#   DYN_HTTP_PORT      Frontend HTTP port (default 8000).
#   MASTER_PORT_BASE   Starting port for per-worker MASTER_PORT (default 29500).

set -euo pipefail
trap 'echo "Cleaning up..."; kill 0' EXIT

: "${MODEL:?MODEL must be set}"
: "${CKPT:?CKPT must be set}"
: "${TOKENIZER_MODEL:?TOKENIZER_MODEL must be set}"
: "${MEGATRON_PATH:?MEGATRON_PATH must be set}"

NUM_WORKERS="${NUM_WORKERS:-2}"
TP="${TP:-1}"
PP="${PP:-1}"
DYN_HTTP_PORT="${DYN_HTTP_PORT:-8000}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29500}"
NPROC_PER_NODE=$(( TP * PP ))
KV_BLOCK_SIZE="${KV_BLOCK_SIZE:-64}"

export PYTHONPATH="$MEGATRON_PATH:${PYTHONPATH:-}"

echo "Starting dynamo.frontend with KV-aware router on port $DYN_HTTP_PORT ..."
python -m dynamo.frontend --http-port "$DYN_HTTP_PORT" --router-mode kv &

for ((i=0; i<NUM_WORKERS; i++)); do
    master_port=$(( MASTER_PORT_BASE + i ))
    echo "Starting worker $i (MASTER_PORT=$master_port) ..."
    torchrun \
        --nproc_per_node="$NPROC_PER_NODE" \
        --master_port="$master_port" \
        -m dynamo.megatron.unified_main \
            --model "$MODEL" \
            --served-model-name "$MODEL" \
            --kv-cache-block-size "$KV_BLOCK_SIZE" \
            --publish-kv-events \
            -- \
            --tensor-model-parallel-size "$TP" \
            --pipeline-model-parallel-size "$PP" \
            --load "$CKPT" \
            --tokenizer-model "$TOKENIZER_MODEL" \
            --inference-dynamic-batching-block-size "$KV_BLOCK_SIZE" \
            --inference-dynamic-batching-enable-prefix-caching \
            "$@" &
done

wait -n
