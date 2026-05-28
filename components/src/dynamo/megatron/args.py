# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Argparse wiring for the Megatron Dynamo backend.

Two argument planes coexist:

* **Dynamo flags** (model name, endpoint, discovery backend, capacity hints).
  Parsed here.
* **Megatron flags** (tensor-model-parallel-size, load checkpoint, tokenizer
  model, etc.). Parsed inside ``MegatronEngine.from_args`` by Megatron's
  ``parse_and_validate_args(extra_args_provider=add_inference_args, ...)``.

To avoid the two parsers clashing, the user separates them on the command
line with ``--`` :

    python -m dynamo.megatron.unified_main \
        --model gpt-7b --served-model-name gpt-7b \
        -- \
        --tensor-model-parallel-size 2 --load /ckpt --tokenizer-model /tok ...
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class DynamoArgs:
    """Dynamo-side configuration for the Megatron backend worker."""

    model: str
    served_model_name: str
    namespace: str
    component: str
    endpoint: str
    endpoint_types: str
    discovery_backend: str
    request_plane: str
    event_plane: Optional[str]
    max_num_seqs: int
    max_num_batched_tokens: int
    kv_cache_block_size: int
    disaggregation_mode: str  # "agg" | "prefill" | "decode"
    publish_kv_events: bool
    kv_transport: str  # "none" | "nixl"


def add_dynamo_args(parser: argparse.ArgumentParser) -> None:
    """Register the Dynamo-side flags on ``parser``."""
    parser.add_argument(
        "--model",
        required=True,
        help="Model name registered with Dynamo (free-form; need not match a path).",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Public name exposed to clients via the OpenAI API. "
        "Defaults to --model.",
    )
    parser.add_argument("--namespace", default="dynamo")
    parser.add_argument("--component", default="backend")
    parser.add_argument("--endpoint", default="generate")
    parser.add_argument(
        "--endpoint-types",
        default="chat,completions",
        help="Comma-separated list of endpoint types this worker serves.",
    )
    parser.add_argument("--discovery-backend", default="etcd")
    parser.add_argument("--request-plane", default="tcp")
    parser.add_argument("--event-plane", default=None)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=256,
        help="Capacity hint published to the router; advisory only.",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=8192,
        help="Capacity hint published to the router; advisory only.",
    )
    parser.add_argument(
        "--kv-cache-block-size",
        type=int,
        default=64,
        help="KV block size in tokens, published for prefix-cache-aware routing. "
        "Should match Megatron's --inference-dynamic-batching-block-size.",
    )
    parser.add_argument(
        "--disaggregation-mode",
        choices=["agg", "prefill", "decode"],
        default="agg",
        help="Disaggregation role for this worker. 'agg' (default) does full "
        "prefill+decode. 'prefill' caps generation at one token and emits a "
        "handoff payload on the terminal chunk. 'decode' requires the "
        "frontend's prefill router to forward a prefill_result and "
        "continues generation from there.",
    )
    parser.add_argument(
        "--publish-kv-events",
        action="store_true",
        default=False,
        help="Forward Megatron's prefix-cache block-allocator events to "
        "Dynamo's KvEventPublisher so the frontend router can route "
        "follow-up requests to whichever worker already has the prefix "
        "cached. Requires Megatron to be configured with "
        "--inference-dynamic-batching-enable-prefix-caching.",
    )
    parser.add_argument(
        "--kv-transport",
        choices=["none", "nixl"],
        default="none",
        help="Disaggregated KV transport between prefill and decode workers. "
        "'nixl' (default for --disaggregation-mode != agg if NIXL is "
        "available) ships KV blocks over RDMA so the decode peer skips "
        "re-prefill. 'none' falls back to tokens-only handoff with the "
        "decode worker re-prefilling locally.",
    )


def split_argv(argv: Optional[list[str]]) -> tuple[list[str], list[str]]:
    """Split ``argv`` on the first ``--`` separator.

    Returns ``(dynamo_argv, megatron_argv)``. If the separator is missing,
    everything is treated as Dynamo args and megatron_argv is empty.
    """
    if argv is None:
        argv = sys.argv[1:]
    try:
        idx = argv.index("--")
    except ValueError:
        return list(argv), []
    return list(argv[:idx]), list(argv[idx + 1 :])


def parse_dynamo_args(argv: Optional[list[str]] = None) -> tuple[DynamoArgs, list[str]]:
    """Parse the Dynamo half of the command line.

    Returns the parsed :class:`DynamoArgs` and the residual list of
    Megatron flags (everything after ``--``).
    """
    dynamo_argv, megatron_argv = split_argv(argv)

    parser = argparse.ArgumentParser(
        prog="python -m dynamo.megatron.unified_main",
        description="Dynamo backend that wraps Megatron-LM's DynamicInferenceEngine.",
    )
    add_dynamo_args(parser)
    ns = parser.parse_args(dynamo_argv)

    args = DynamoArgs(
        model=ns.model,
        served_model_name=ns.served_model_name or ns.model,
        namespace=ns.namespace,
        component=ns.component,
        endpoint=ns.endpoint,
        endpoint_types=ns.endpoint_types,
        discovery_backend=ns.discovery_backend,
        request_plane=ns.request_plane,
        event_plane=ns.event_plane,
        max_num_seqs=ns.max_num_seqs,
        max_num_batched_tokens=ns.max_num_batched_tokens,
        kv_cache_block_size=ns.kv_cache_block_size,
        disaggregation_mode=ns.disaggregation_mode,
        publish_kv_events=ns.publish_kv_events,
        kv_transport=ns.kv_transport,
    )
    return args, megatron_argv
