# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed-rank helpers for the Megatron backend.

Megatron-LM's ``step_modern()`` is a collective across all model-parallel
ranks. Only the *result rank* (last pipeline stage, tensor rank 0) holds
final tokens and is the one that serves Dynamo requests. The other ranks
run a lockstep step loop and exit on a shutdown broadcast from rank 0.
"""

from __future__ import annotations

import os
from typing import Optional


def _torchrun_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _torchrun_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def is_result_rank() -> bool:
    """Return True if this rank should serve Dynamo endpoints.

    The result rank is the last pipeline stage AND tensor rank 0. Before
    ``initialize_megatron()`` runs the parallel groups don't exist yet —
    fall back to the torchrun env vars so callers can branch in
    ``unified_main`` *before* heavy init.

    Once Megatron is initialized we ask ``parallel_state`` directly so the
    answer is correct for arbitrary TP/PP layouts.
    """
    try:
        from megatron.core import parallel_state  # type: ignore[import-not-found]
    except Exception:
        parallel_state = None  # type: ignore[assignment]

    if parallel_state is not None and parallel_state.model_parallel_is_initialized():
        return (
            parallel_state.is_pipeline_last_stage(ignore_virtual=True)
            and parallel_state.get_tensor_model_parallel_rank() == 0
        )

    # Pre-init fallback: single-rank → result rank; multi-rank → last rank.
    world = _torchrun_world_size()
    if world <= 1:
        return True
    return _torchrun_rank() == world - 1


def broadcast_shutdown_flag(stop: bool) -> bool:
    """Broadcast a 0/1 stop flag from rank 0 to all ranks.

    Called once per step by the driver loop on every rank. Returns the
    broadcasted value (``True`` means "shut down now"). On a single rank
    (no torch.distributed) the input is echoed unchanged.
    """
    try:
        import torch
        import torch.distributed as dist
    except Exception:
        return stop

    if not dist.is_available() or not dist.is_initialized():
        return stop

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = torch.tensor([1 if stop else 0], dtype=torch.int32, device=device)
    dist.broadcast(tensor, src=0)
    return bool(tensor.item())


def get_result_rank_world_index() -> Optional[int]:
    """Global rank index that holds inference results, or ``None`` pre-init."""
    try:
        from megatron.core import parallel_state  # type: ignore[import-not-found]
    except Exception:
        return None

    if not parallel_state.model_parallel_is_initialized():
        return None

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return None

    # Walk the pipeline-model-parallel group: last entry is the last PP stage.
    pp_group_ranks = parallel_state.get_pipeline_model_parallel_group_ranks()
    if not pp_group_ranks:
        return None
    return pp_group_ranks[-1]
