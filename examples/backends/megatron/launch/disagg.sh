#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Disaggregated prefill / decode serving with Megatron-LM, real KV transport.
#
# Brings up:
#   * dynamo.frontend with the PrefillRouter enabled.
#   * One PREFILL worker that caps generation at one token, exports its KV
#     blocks over RDMA via NIXL, and emits the handoff payload on its
#     terminal chunk.
#   * One DECODE worker that pulls KV from the prefill peer over NIXL,
#     imports it into the local context, and continues generation.
#
# Real KV transport is enabled via ``--kv-transport nixl`` and requires
# NIXL bindings (``pip install nixl``) plus the Megatron-LM patches in
# ``megatron/core/inference/contexts/dynamic_context.py`` that add the
# ``export_request_kv`` / ``import_request_kv`` hooks. If NIXL is
# unavailable the backend falls back to a tokens-only handoff and the
# decode worker re-prefills locally.
#
# Required env vars:
#   MODEL              Served model name.
#   CKPT               Checkpoint path (both workers load it).
#   TOKENIZER_MODEL    Tokenizer file path.
#   MEGATRON_PATH      Megatron-LM repo root.

set -euo pipefail
trap 'echo "Cleaning up..."; kill 0' EXIT

: "${MODEL:?MODEL must be set}"
: "${CKPT:?CKPT must be set}"
: "${TOKENIZER_MODEL:?TOKENIZER_MODEL must be set}"
: "${MEGATRON_PATH:?MEGATRON_PATH must be set}"

TP="${TP:-1}"
PP="${PP:-1}"
NPROC_PER_NODE=$(( TP * PP ))
DYN_HTTP_PORT="${DYN_HTTP_PORT:-8000}"
PREFILL_PORT="${PREFILL_PORT:-29500}"
DECODE_PORT="${DECODE_PORT:-29501}"
KV_BLOCK_SIZE="${KV_BLOCK_SIZE:-64}"

export PYTHONPATH="$MEGATRON_PATH:${PYTHONPATH:-}"

common_megatron_args=(
    --tensor-model-parallel-size "$TP"
    --pipeline-model-parallel-size "$PP"
    --load "$CKPT"
    --tokenizer-model "$TOKENIZER_MODEL"
    --inference-dynamic-batching-block-size "$KV_BLOCK_SIZE"
    --inference-dynamic-batching-enable-prefix-caching
)

echo "Starting dynamo.frontend (PrefillRouter) on port $DYN_HTTP_PORT ..."
python -m dynamo.frontend --http-port "$DYN_HTTP_PORT" --router-mode kv &

echo "Starting PREFILL worker on master_port $PREFILL_PORT ..."
torchrun \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_port="$PREFILL_PORT" \
    -m dynamo.megatron.unified_main \
        --model "$MODEL" \
        --served-model-name "$MODEL" \
        --component prefill \
        --kv-cache-block-size "$KV_BLOCK_SIZE" \
        --publish-kv-events \
        --disaggregation-mode prefill \
        --kv-transport nixl \
        -- \
        "${common_megatron_args[@]}" \
        "$@" &

echo "Starting DECODE worker on master_port $DECODE_PORT ..."
torchrun \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_port="$DECODE_PORT" \
    -m dynamo.megatron.unified_main \
        --model "$MODEL" \
        --served-model-name "$MODEL" \
        --component decode \
        --kv-cache-block-size "$KV_BLOCK_SIZE" \
        --publish-kv-events \
        --disaggregation-mode decode \
        --kv-transport nixl \
        -- \
        "${common_megatron_args[@]}" \
        "$@" &

wait -n
