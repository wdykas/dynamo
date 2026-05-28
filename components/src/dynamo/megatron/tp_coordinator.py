# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-rank coordination for disaggregated KV transport.

Megatron splits the model across two orthogonal axes:

* **Tensor parallelism (TP)** shards the attention heads of every
  layer across ranks within the same pipeline stage.
* **Pipeline parallelism (PP)** assigns disjoint sets of layers to
  different stages.

For a request's KV cache, that means each ``(pp_rank, tp_rank)`` pair
holds a unique 2D slice — its stage's layers × its rank's heads. To
transfer the full KV between disaggregated workers every peer rank
has to participate: each rank on the prefill side exports its slice,
and each matching rank on the decode side imports its slice. The
Dynamo control plane lives only on the **result rank** (TP rank 0 of
the last PP stage), so somebody has to fan the work out across the
combined model-parallel group.

This module provides ``MegatronMpCoordinator``, a small state machine
that piggy-backs on the step driver's collective tick:

* The result rank's :class:`MegatronKvTransport` enqueues an export
  request via :meth:`schedule_export` and awaits the returned
  :class:`asyncio.Future`. The future resolves with the per-MP-rank
  metadata list once every rank in the model-parallel group has
  staged its slice.
* The result rank's transport similarly enqueues an import via
  :meth:`schedule_import` with the per-MP-rank handoff list; the
  future resolves when every rank has finished its read.
* Every rank's step driver calls :meth:`tick` at a known point in
  the loop. The coordinator runs whatever collective is currently
  needed (broadcast the request id, all-gather slices, broadcast the
  per-rank handoff, etc.).

Collectives target the **combined** model-parallel group
(``parallel_state.get_model_parallel_group()``), so a single
broadcast / all-gather pair covers both axes. For MP=1 deployments
the coordinator detects ``mp_world_size == 1`` and degenerates every
operation to a no-op pass-through — the single rank does the whole
thing locally.

The actual NIXL register / read / scatter operations stay in
:class:`~dynamo.megatron.kv_transport.MegatronKvTransport`. This
class only owns the **scheduling** — when each rank does what.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class _Op(IntEnum):
    NONE = 0
    EXPORT = 1
    IMPORT = 2
    SHUTDOWN = 3


@dataclass
class _ExportTicket:
    """Result-rank-side bookkeeping for one in-flight export.

    Created by :meth:`MegatronMpCoordinator.schedule_export`. The
    coordinator fills ``future`` with the per-MP-rank handoff list
    once every rank in the model-parallel group has run its slice
    through NIXL.
    """

    request_id: int
    future: asyncio.Future
    handoffs: list = field(default_factory=list)
    pending_ranks: int = 0


@dataclass
class _ImportTicket:
    """Result-rank-side bookkeeping for one in-flight import.

    Mirrors :class:`_ExportTicket` for the decode side. Each MP rank
    consumes its element of ``handoffs`` (indexed by linear MP rank).
    The future resolves once every rank reports completion.
    """

    request_id: int
    handoffs: list
    future: asyncio.Future
    results: dict = field(default_factory=dict)
    pending_ranks: int = 0


# Hook callbacks installed by MegatronKvTransport on every rank.
# Local-export: called on every rank to stage its slice; returns the
# handoff dict for this rank (or None on failure).
LocalExportFn = Callable[[int], Optional[dict]]
# Local-import: called on every rank with its rank's handoff; returns
# the import result dict from the underlying context (or None).
LocalImportFn = Callable[[dict], Optional[dict]]


class MegatronMpCoordinator:
    """Per-rank coordinator that drives disagg KV transport across MP.

    "MP" = the combined tensor + pipeline model-parallel group. With
    TP=2 PP=4 there are 8 MP ranks per worker; with TP=PP=1 there's
    just one and the coordinator degenerates to inline pass-through.

    Non-result ranks instantiate the same class but never call
    :meth:`schedule_*`; they just run :meth:`tick` from the step
    driver and let the result rank's broadcasts drive them.
    """

    def __init__(
        self,
        *,
        mp_world_size: int,
        mp_rank: int,
        is_result_rank: bool,
        tp_world_size: int = 1,
        pp_world_size: int = 1,
        tp_rank: int = 0,
        pp_rank: int = 0,
        broadcaster: Optional[Callable[[dict], dict]] = None,
        gatherer: Optional[Callable[[Optional[dict]], Optional[list]]] = None,
    ) -> None:
        """
        Args:
            mp_world_size: size of the combined TP × PP group
                (``parallel_state.get_model_parallel_group().size()``).
            mp_rank: this rank's position within that group.
            is_result_rank: True iff Dynamo lives on this rank
                (last PP stage AND TP rank 0).
            tp_world_size / pp_world_size / tp_rank / pp_rank:
                informational only — useful for debugging and for
                tests that want to verify the right ranks are
                participating; collectives use the MP group.
            broadcaster: small-dict broadcast from result rank to all
                MP peers. Default uses ``torch.distributed.broadcast_object_list``
                on the MP group; tests inject a lambda that routes
                through an in-memory bus.
            gatherer: all-gather of optional per-rank dicts across
                the MP group.
        """
        self.mp_world_size = mp_world_size
        self.mp_rank = mp_rank
        self.tp_world_size = tp_world_size
        self.tp_rank = tp_rank
        self.pp_world_size = pp_world_size
        self.pp_rank = pp_rank
        self.is_result_rank = is_result_rank
        self._broadcast = broadcaster or _default_broadcaster
        self._gather = gatherer or _default_gatherer

        # Hooks the transport installs.
        self._local_export: Optional[LocalExportFn] = None
        self._local_import: Optional[LocalImportFn] = None

        # Result-rank-only state.
        self._pending_exports: dict[int, _ExportTicket] = {}
        self._pending_imports: dict[int, _ImportTicket] = {}
        # FIFO of operations the result rank wants to run on the NEXT tick.
        # Holds tuples (op, payload).
        self._op_queue: list[tuple[_Op, Any]] = []

    # ------------------------------------------------------------------
    # Hook installation by MegatronKvTransport
    # ------------------------------------------------------------------

    def bind_local_export(self, fn: LocalExportFn) -> None:
        self._local_export = fn

    def bind_local_import(self, fn: LocalImportFn) -> None:
        self._local_import = fn

    # ------------------------------------------------------------------
    # Public API used by the result-rank transport
    # ------------------------------------------------------------------

    def schedule_export(self, request_id: int) -> asyncio.Future:
        """Queue an export. Future resolves with the per-MP-rank handoff list."""
        if not self.is_result_rank:
            raise RuntimeError(
                "schedule_export should only be called from the result rank"
            )
        loop = asyncio.get_event_loop()
        ticket = _ExportTicket(
            request_id=request_id,
            future=loop.create_future(),
            pending_ranks=self.mp_world_size,
        )
        self._pending_exports[request_id] = ticket
        self._op_queue.append((_Op.EXPORT, request_id))
        return ticket.future

    def schedule_import(self, request_id: int, handoffs: list) -> asyncio.Future:
        """Queue an import. Future resolves once every rank finishes."""
        if not self.is_result_rank:
            raise RuntimeError(
                "schedule_import should only be called from the result rank"
            )
        if len(handoffs) != self.mp_world_size:
            raise ValueError(
                f"expected {self.mp_world_size} per-MP-rank handoffs, "
                f"got {len(handoffs)}"
            )
        loop = asyncio.get_event_loop()
        ticket = _ImportTicket(
            request_id=request_id,
            handoffs=list(handoffs),
            future=loop.create_future(),
            pending_ranks=self.mp_world_size,
        )
        self._pending_imports[request_id] = ticket
        self._op_queue.append((_Op.IMPORT, (request_id, handoffs)))
        return ticket.future

    # ------------------------------------------------------------------
    # Tick: called on every rank from the step driver between steps.
    # ------------------------------------------------------------------

    def tick(self) -> None:
        """Run any pending MP-coordinated work, on every rank in lockstep.

        The result rank pops one op from its queue per tick (or
        broadcasts ``NONE`` when idle). The other ranks just observe
        the broadcast and join the resulting collective.

        Safe to call when ``mp_world_size == 1`` — degenerates to
        executing the queued op inline without any collectives.
        """
        if self.mp_world_size <= 1:
            self._tick_single_rank()
            return

        # Result rank picks the next op (or NONE) and broadcasts it.
        op_msg: dict
        if self.is_result_rank:
            if self._op_queue:
                op, payload = self._op_queue.pop(0)
            else:
                op, payload = _Op.NONE, None
            op_msg = {"op": int(op), "payload": payload}
        else:
            op_msg = {"op": int(_Op.NONE), "payload": None}

        op_msg = self._broadcast(op_msg)
        op = _Op(op_msg["op"])

        if op is _Op.NONE:
            return
        if op is _Op.EXPORT:
            self._handle_export_tick(op_msg["payload"])
        elif op is _Op.IMPORT:
            self._handle_import_tick(op_msg["payload"])
        elif op is _Op.SHUTDOWN:
            # Reserved for future use; coordinator currently relies on
            # the step driver's own shutdown broadcast.
            pass

    # ------------------------------------------------------------------
    # Per-tick handlers
    # ------------------------------------------------------------------

    def _tick_single_rank(self) -> None:
        # Drain whatever op the result rank queued, inline.
        if not self._op_queue:
            return
        op, payload = self._op_queue.pop(0)
        if op is _Op.EXPORT:
            request_id = payload
            ticket = self._pending_exports.get(request_id)
            if ticket is None:
                return
            handoff = self._local_export(request_id) if self._local_export else None
            ticket.handoffs = [handoff]
            ticket.future.set_result(ticket.handoffs)
            self._pending_exports.pop(request_id, None)
        elif op is _Op.IMPORT:
            request_id, handoffs = payload
            ticket = self._pending_imports.get(request_id)
            if ticket is None:
                return
            handoff = handoffs[0] if handoffs else None
            result = self._local_import(handoff) if (self._local_import and handoff) else None
            ticket.results[0] = result
            ticket.future.set_result(ticket.results)
            self._pending_imports.pop(request_id, None)

    def _handle_export_tick(self, request_id: int) -> None:
        local_handoff = (
            self._local_export(request_id) if self._local_export else None
        )
        gathered = self._gather(local_handoff)
        if not self.is_result_rank:
            return
        ticket = self._pending_exports.get(request_id)
        if ticket is None:  # pragma: no cover - defensive
            logger.warning(
                "TP coordinator: gather completed for unknown export id %d",
                request_id,
            )
            return
        ticket.handoffs = list(gathered or [])
        ticket.future.set_result(ticket.handoffs)
        self._pending_exports.pop(request_id, None)

    def _handle_import_tick(self, payload: tuple) -> None:
        request_id, handoffs = payload
        # Each rank takes its own element of the broadcast handoff list,
        # indexed by linear MP rank.
        my_handoff = handoffs[self.mp_rank] if self.mp_rank < len(handoffs) else None
        local_result = None
        if my_handoff is not None and self._local_import is not None:
            local_result = self._local_import(my_handoff)

        gathered = self._gather(local_result)
        if not self.is_result_rank:
            return
        ticket = self._pending_imports.get(request_id)
        if ticket is None:  # pragma: no cover - defensive
            return
        for r, res in enumerate(gathered or []):
            ticket.results[r] = res
        ticket.future.set_result(ticket.results)
        self._pending_imports.pop(request_id, None)


# ---------------------------------------------------------------------------
# Default broadcast / gather implementations (torch.distributed).
#
# Tests inject lambdas that simulate a multi-rank bus in a single process.
# ---------------------------------------------------------------------------


def _default_broadcaster(message: dict) -> dict:
    """Broadcast ``message`` from the result rank to every MP peer.

    Uses ``parallel_state.get_model_parallel_group()`` so a single
    broadcast reaches every ``(pp_rank, tp_rank)`` pair in one shot.
    The source rank is the result rank — the global rank of the last
    PP stage's TP rank 0 — translated into the group's local index.
    """
    try:
        import torch.distributed as dist  # type: ignore[import-not-found]
        from megatron.core import parallel_state  # type: ignore[import-not-found]
    except Exception:
        return message

    if not dist.is_available() or not dist.is_initialized():
        return message

    group = parallel_state.get_model_parallel_group()
    src = _resolve_result_rank_global_index(parallel_state)
    obj_list = [message]
    dist.broadcast_object_list(obj_list, src=src, group=group)
    return obj_list[0]


def _default_gatherer(local: Optional[dict]) -> Optional[list]:
    """All-gather ``local`` across the combined MP group.

    Returns the gathered list on every rank (result rank uses it;
    non-result ranks discard). Indexed by the rank's position within
    the MP group, which is what :attr:`MegatronMpCoordinator.mp_rank`
    reports.
    """
    try:
        import torch.distributed as dist  # type: ignore[import-not-found]
        from megatron.core import parallel_state  # type: ignore[import-not-found]
    except Exception:
        return [local] if local is not None else []

    if not dist.is_available() or not dist.is_initialized():
        return [local] if local is not None else []

    group = parallel_state.get_model_parallel_group()
    world = group.size()
    gathered: list = [None] * world
    dist.all_gather_object(gathered, local, group=group)
    return gathered


def _resolve_result_rank_global_index(parallel_state: Any) -> int:
    """Global rank index of the result rank (last PP stage, TP rank 0).

    Returns 0 as a safe fallback when the topology lookup isn't
    available; in practice ``parallel_state`` is initialised by the
    time the coordinator runs collectives.
    """
    try:
        pp_ranks = parallel_state.get_pipeline_model_parallel_group_ranks()
        if not pp_ranks:
            return 0
        last_pp_rank = pp_ranks[-1]
        # Within that PP stage, find TP rank 0. The TP group ranks
        # accessor returns the global ranks of every TP peer of the
        # current rank; we want the TP-rank-0 entry of the last PP
        # stage, which we approximate via the result rank's global id.
        # On the result rank itself this is simply our own torch rank.
        import torch.distributed as dist  # type: ignore[import-not-found]

        # If we're already the result rank, our own global rank IS
        # the source; otherwise walk via the global topology.
        if (
            parallel_state.is_pipeline_last_stage(ignore_virtual=True)
            and parallel_state.get_tensor_model_parallel_rank() == 0
        ):
            return dist.get_rank()
        # Fall back to last_pp_rank — correct for TP=1 layouts.
        return int(last_pp_rank)
    except Exception:
        return 0
