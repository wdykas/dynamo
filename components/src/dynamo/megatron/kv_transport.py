# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real KV-blob transport between Megatron-LM workers, over NIXL.

Wires Megatron's :meth:`DynamicInferenceContext.export_request_kv` and
``import_request_kv`` hooks (added in ``Megatron-LM/megatron/core/inference/
contexts/dynamic_context.py``) to Dynamo's RDMA helper at
``dynamo.nixl_connect``.

The flow on each side:

* **Prefill worker** finishes the engine's prefill step for one token,
  then calls :meth:`MegatronKvTransport.prepare_prefill_handoff`:
    1. ``context.export_request_kv(request_id)`` stages the request's KV
       blocks into a contiguous GPU tensor.
    2. We wrap that tensor in a :class:`nixl_connect.Descriptor` and
       create a :class:`nixl_connect.ReadableOperation`.
    3. We serialise the operation's :class:`RdmaMetadata` plus the
       layout descriptors into a dict, suitable for inclusion in the
       Dynamo terminal chunk's ``disaggregated_params``.
    4. The :class:`ReadableOperation`, the staging tensor, and any
       block_ref bookkeeping are stashed under the request id so they
       stay alive until the decode peer finishes its RDMA pull. The
       caller invokes :meth:`release_after_decode_completes` once the
       handoff is acknowledged (today: best-effort, after the engine
       releases the request).

* **Decode worker** sees an inbound request whose ``prefill_result``
  carries the metadata above and calls
  :meth:`MegatronKvTransport.consume_prefill_handoff`:
    1. Decode the metadata back into an :class:`RdmaMetadata` instance
       and the layout fields.
    2. Allocate a matching local staging tensor and wrap it in a
       :class:`Descriptor`.
    3. ``await connector.begin_read(remote, [local])`` then
       ``await op.wait_for_completion()`` pulls the KV bytes over RDMA.
    4. ``context.import_request_kv({...})`` scatters the staging tensor
       back into the local KV buffer, allocates fresh block IDs, and
       registers the block hashes so the engine's prefix-cache match
       sees them as already populated. The decode worker then submits
       the request with normal sampling and the engine skips re-prefill.

Failure modes the caller must handle (see ``llm_engine.py``):

* NIXL isn't installed → :func:`is_available` returns ``False`` and the
  engine falls back to the tokens-only handoff.
* The remote metadata has a layout we don't support → ``consume_*``
  returns ``None`` and the caller re-prefills locally.
* Allocation of local blocks fails → same fallback.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover
    from megatron.core.inference.contexts.dynamic_context import (
        DynamicInferenceContext,
    )
    from megatron.core.inference.engines import DynamicInferenceEngine

logger = logging.getLogger(__name__)


def is_available() -> bool:
    """Whether ``dynamo.nixl_connect`` (and NIXL/torch under it) can be imported.

    The whole transport is opt-in via the ``--kv-transport nixl`` flag on
    the Megatron backend; callers should still gate on this check so a
    misconfigured deployment falls back gracefully instead of crashing
    the engine.
    """
    try:
        import torch  # noqa: F401
        import dynamo.nixl_connect  # noqa: F401
    except Exception:
        return False
    return True


@dataclass
class _PendingHandoff:
    """State the prefill side holds while waiting for the decode pull.

    Keeping a reference to each staging tensor pins its memory; without
    that the NIXL registration would be dangling once Python GCs the
    tensor. The :class:`ReadableOperation`s have to stay alive too,
    since destroying them deregisters memory.

    For pure attention models only ``attn_*`` are populated. For hybrid
    Mamba + attention models the ``mamba_conv_*`` and ``mamba_ssm_*``
    fields carry the additional per-state operations.
    """

    attn_operation: Any
    attn_staging_tensor: Any
    attn_descriptor: Any
    mamba_conv_operation: Any = None
    mamba_conv_staging: Any = None
    mamba_conv_descriptor: Any = None
    mamba_ssm_operation: Any = None
    mamba_ssm_staging: Any = None
    mamba_ssm_descriptor: Any = None
    # Per-block snapshot tensors (one entry per cached block boundary
    # the prefill peer captured). Populated only for hybrid models
    # whose slot allocator had snapshots when the request was exported.
    mamba_snap_conv_operation: Any = None
    mamba_snap_conv_staging: Any = None
    mamba_snap_conv_descriptor: Any = None
    mamba_snap_ssm_operation: Any = None
    mamba_snap_ssm_staging: Any = None
    mamba_snap_ssm_descriptor: Any = None

    def iter_operations(self):
        for op in (
            self.attn_operation,
            self.mamba_conv_operation,
            self.mamba_ssm_operation,
            self.mamba_snap_conv_operation,
            self.mamba_snap_ssm_operation,
        ):
            if op is not None:
                yield op


@dataclass
class _SingleRankPending:
    """Per-rank in-flight read state, used inside the transport.

    Holds the :class:`ReadOperation`s plus the staging tensors. The
    transport awaits the operations and then hands the staging tensors
    to ``import_request_kv``.
    """

    context: Any
    attn_operation: Any
    attn_staging: Any
    attn_descriptor: Any
    rank_handoff: dict
    mamba_conv_operation: Any = None
    mamba_conv_staging: Any = None
    mamba_conv_descriptor: Any = None
    mamba_ssm_operation: Any = None
    mamba_ssm_staging: Any = None
    mamba_ssm_descriptor: Any = None
    # Per-block snapshot mirrors of the conv + SSM fields above.
    mamba_snap_conv_operation: Any = None
    mamba_snap_conv_staging: Any = None
    mamba_snap_conv_descriptor: Any = None
    mamba_snap_ssm_operation: Any = None
    mamba_snap_ssm_staging: Any = None
    mamba_snap_ssm_descriptor: Any = None


@dataclass
class _DecodePull:
    """Handle returned by :meth:`kickoff_decode_pull` to be passed to finalize.

    Exactly one of the two fields is populated:

    * ``single_rank_pending`` — TP=1 path. The transport drove the
      read inline; finalize awaits + imports.
    * ``future`` — TP>1 path. The coordinator is driving the
      per-rank reads via the step driver; finalize awaits the
      coordinator's resolution and returns the result-rank's import
      result.
    """

    future: Any
    single_rank_pending: Optional[_SingleRankPending]


class MegatronKvTransport:
    """NIXL-backed KV transport for the Megatron Dynamo backend.

    One instance per worker. Construct after the engine has been built
    so ``engine.context.memory_buffer`` (and the allocator) exist; call
    :meth:`close` from ``MegatronEngine.cleanup``.
    """

    def __init__(
        self,
        engine: "DynamicInferenceEngine",
        *,
        worker_id: Optional[str] = None,
        tp_coordinator: Any = None,
    ) -> None:
        self._engine = engine
        self._worker_id = worker_id
        # Lazy: connector construction touches NIXL and torch, so defer
        # until :meth:`start` runs on the event-loop thread.
        self._connector: Any = None
        self._pending: dict[int, _PendingHandoff] = {}
        # Background tasks that await NIXL ack notifications for each
        # in-flight prefill handoff. They release the staging tensor
        # the moment the decode peer's RDMA read completes — without
        # this the prefill side could free the buffer before decode
        # has pulled. We track them here so :meth:`close` can cancel
        # any still in flight.
        self._ack_tasks: set[asyncio.Task] = set()
        # Optional TP coordinator: when present, multi-rank exports
        # fan out through it. When None, single-rank behavior is
        # preserved (the result rank does the whole transfer itself).
        self._tp_coordinator = tp_coordinator
        if self._tp_coordinator is not None:
            self._tp_coordinator.bind_local_export(self._do_local_export)
            self._tp_coordinator.bind_local_import(self._do_local_import)

    # --- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        """Create the NIXL connector and its shared connection.

        Idempotent — calling twice is a no-op so callers can plug this
        into ``MegatronEngine.start`` without tracking state themselves.
        """
        if self._connector is not None:
            return
        from dynamo.nixl_connect import Connector  # type: ignore[import-not-found]

        self._connector = Connector(worker_id=self._worker_id)
        # Connector lazily builds its Connection on first
        # create_readable / begin_read; nothing else to do here.

    async def close(self) -> None:
        """Cancel any in-flight operations and drop the connector.

        We don't keep persistent descriptors registered at startup —
        each transfer allocates a fresh staging tensor and registers
        per-request — so close just walks the pending dict and cancels.
        """
        # Cancel ack watchers first so they don't double-cancel ops.
        for task in list(self._ack_tasks):
            task.cancel()
        if self._ack_tasks:
            await asyncio.gather(*self._ack_tasks, return_exceptions=True)
        self._ack_tasks.clear()

        for handoff in list(self._pending.values()):
            for op in handoff.iter_operations():
                try:
                    op.cancel()
                except Exception:  # pragma: no cover - defensive
                    logger.exception("Failed to cancel pending handoff op")
        self._pending.clear()
        # The shared Connection is destroyed when the Connector is GC'd.
        self._connector = None

    # --- prefill side ------------------------------------------------------

    async def prepare_prefill_handoff(self, request_id: int) -> Optional[dict[str, Any]]:
        """Stage ``request_id``'s KV across the MP group and return a handoff.

        With MP=1 (no TP, no PP) this is identical to the single-rank
        flow: stage the local KV, register with NIXL, return the
        handoff dict. With MP>1 the coordinator collects
        per-MP-rank handoffs and the returned dict carries them as
        ``per_rank_handoffs``; the decode peer's coordinator fans the
        elements back out to its peers.
        """
        coordinator = self._tp_coordinator
        if coordinator is not None and coordinator.mp_world_size > 1:
            return await self._prepare_prefill_handoff_multi_rank(
                request_id, coordinator
            )
        # Single-rank fast path — calls the same local-export helper so
        # the wire format is identical (one-element per_rank_handoffs).
        local = await self._do_local_export_async(request_id)
        if local is None:
            return None
        return {
            "transport": "nixl",
            "mp_world_size": 1,
            "tp_world_size": 1,
            "pp_world_size": 1,
            "per_rank_handoffs": [local],
        }

    async def _prepare_prefill_handoff_multi_rank(
        self,
        request_id: int,
        coordinator: Any,
    ) -> Optional[dict[str, Any]]:
        future = coordinator.schedule_export(request_id)
        handoffs = await future
        if not handoffs or any(h is None for h in handoffs):
            return None
        return {
            "transport": "nixl",
            "mp_world_size": coordinator.mp_world_size,
            "tp_world_size": coordinator.tp_world_size,
            "pp_world_size": coordinator.pp_world_size,
            "per_rank_handoffs": handoffs,
        }

    def _do_local_export(self, request_id: int) -> Optional[dict]:
        """Synchronous local-slice export (called from the coordinator).

        The coordinator runs on the step-driver tick which is a
        synchronous code path on each rank. NIXL's
        :meth:`Connector.create_readable` is async, so we drive it on
        the local event loop here. This is safe because each rank has
        a dedicated event loop (the Dynamo Worker loop on the result
        rank; a private loop the step driver spins up on the others).
        """
        try:
            return asyncio.get_event_loop().run_until_complete(
                self._do_local_export_async(request_id)
            )
        except Exception:
            logger.exception("Local export failed for request %d", request_id)
            return None

    async def _do_local_export_async(
        self, request_id: int
    ) -> Optional[dict[str, Any]]:
        if self._connector is None:
            return None

        context = self._context()
        if context is None or not hasattr(context, "export_request_kv"):
            logger.warning(
                "MegatronKvTransport: engine has no export_request_kv; "
                "is Megatron-LM patched with the disagg hooks?"
            )
            return None

        payload = context.export_request_kv(request_id)
        if payload is None:
            return None

        staging = payload["staging_tensor"]
        from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]

        descriptor = Descriptor(staging)
        operation = await self._connector.create_readable(descriptor)
        rdma_metadata = operation.metadata()

        handoff: dict[str, Any] = {
            "layout": payload["layout"],
            "block_count": payload["block_count"],
            "block_size_tokens": payload["block_size_tokens"],
            "num_layers": payload["num_layers"],
            "num_heads_per_partition": payload["num_heads_per_partition"],
            "hidden_per_head": payload["hidden_per_head"],
            "dtype": str(staging.dtype),
            "block_hashes": list(payload.get("block_hashes") or []),
            "rdma_metadata": _serialize_rdma_metadata(rdma_metadata),
        }

        pending = _PendingHandoff(
            attn_operation=operation,
            attn_staging_tensor=staging,
            attn_descriptor=descriptor,
        )

        mamba_payload = payload.get("mamba_payload")
        if mamba_payload is not None:
            mamba_handoff = await self._stage_mamba_for_prefill(mamba_payload, pending)
            if mamba_handoff is not None:
                handoff["mamba"] = mamba_handoff

        self._pending[request_id] = pending
        # Spawn an ack-waiter that drops the pending entry the moment
        # the remote peer finishes reading. Runs on every rank — each
        # owns its own slice's lifetime.
        self._spawn_ack_waiter(request_id, pending)
        return handoff

    def _spawn_ack_waiter(
        self, request_id: int, handoff: _PendingHandoff, timeout_seconds: float = 30.0
    ) -> None:
        loop = asyncio.get_event_loop()
        task = loop.create_task(
            self._wait_and_release(request_id, handoff, timeout_seconds)
        )
        self._ack_tasks.add(task)
        task.add_done_callback(self._ack_tasks.discard)

    async def _stage_mamba_for_prefill(
        self,
        mamba_payload: dict[str, Any],
        pending: _PendingHandoff,
    ) -> Optional[dict[str, Any]]:
        """Build two ReadableOperations for the conv + SSM tensors.

        Mounts the operations on ``pending`` so their lifetime tracks
        the attention handoff. Returns the serialised metadata + shape
        descriptors the decode side needs to reconstruct matching
        staging tensors.
        """
        try:
            from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]
        except Exception:
            logger.exception("dynamo.nixl_connect import failed mid-handoff")
            return None

        conv_tensor = mamba_payload["conv_states_tensor"]
        ssm_tensor = mamba_payload["ssm_states_tensor"]

        conv_descriptor = Descriptor(conv_tensor)
        ssm_descriptor = Descriptor(ssm_tensor)

        conv_op = await self._connector.create_readable(conv_descriptor)
        ssm_op = await self._connector.create_readable(ssm_descriptor)

        pending.mamba_conv_operation = conv_op
        pending.mamba_conv_staging = conv_tensor
        pending.mamba_conv_descriptor = conv_descriptor
        pending.mamba_ssm_operation = ssm_op
        pending.mamba_ssm_staging = ssm_tensor
        pending.mamba_ssm_descriptor = ssm_descriptor

        handoff_meta: dict[str, Any] = {
            "num_mamba_layers": int(mamba_payload["num_mamba_layers"]),
            "conv_states_shape": list(mamba_payload["conv_states_shape"]),
            "ssm_states_shape": list(mamba_payload["ssm_states_shape"]),
            "conv_states_dtype": str(mamba_payload["conv_states_dtype"]),
            "ssm_states_dtype": str(mamba_payload["ssm_states_dtype"]),
            "conv_rdma_metadata": _serialize_rdma_metadata(conv_op.metadata()),
            "ssm_rdma_metadata": _serialize_rdma_metadata(ssm_op.metadata()),
        }

        snapshots = mamba_payload.get("snapshots")
        if snapshots is not None:
            snap_meta = await self._stage_mamba_snapshots(snapshots, pending)
            if snap_meta is not None:
                handoff_meta["snapshots"] = snap_meta

        return handoff_meta

    async def _stage_mamba_snapshots(
        self,
        snapshots: dict[str, Any],
        pending: _PendingHandoff,
    ) -> Optional[dict[str, Any]]:
        """Register the per-block snapshot tensors with NIXL.

        Two more ``ReadableOperation``s (conv + ssm) mounted on the same
        pending entry so they share its lifetime. The decode side rebuilds
        matching staging tensors and reads them in parallel with the
        end-state.
        """
        try:
            from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]
        except Exception:
            logger.exception("dynamo.nixl_connect import failed mid-snapshot-stage")
            return None

        conv_tensor = snapshots["conv_states_tensor"]
        ssm_tensor = snapshots["ssm_states_tensor"]
        conv_descriptor = Descriptor(conv_tensor)
        ssm_descriptor = Descriptor(ssm_tensor)
        conv_op = await self._connector.create_readable(conv_descriptor)
        ssm_op = await self._connector.create_readable(ssm_descriptor)

        pending.mamba_snap_conv_operation = conv_op
        pending.mamba_snap_conv_staging = conv_tensor
        pending.mamba_snap_conv_descriptor = conv_descriptor
        pending.mamba_snap_ssm_operation = ssm_op
        pending.mamba_snap_ssm_staging = ssm_tensor
        pending.mamba_snap_ssm_descriptor = ssm_descriptor

        return {
            "block_hashes": list(snapshots.get("block_hashes") or []),
            "conv_states_shape": list(snapshots["conv_states_shape"]),
            "ssm_states_shape": list(snapshots["ssm_states_shape"]),
            "conv_states_dtype": str(snapshots["conv_states_dtype"]),
            "ssm_states_dtype": str(snapshots["ssm_states_dtype"]),
            "conv_rdma_metadata": _serialize_rdma_metadata(conv_op.metadata()),
            "ssm_rdma_metadata": _serialize_rdma_metadata(ssm_op.metadata()),
        }

    def release_after_decode_completes(
        self, request_id: int, *, timeout_seconds: float = 30.0
    ) -> None:
        """No-op stub kept for backward compatibility.

        Ack-driven cleanup is now wired in :meth:`_do_local_export_async`
        — it spawns a per-request waiter on the rank that owns the
        slice. Calling this method is harmless but unnecessary.
        """
        del request_id, timeout_seconds

    async def _wait_and_release(
        self,
        request_id: int,
        handoff: _PendingHandoff,
        timeout_seconds: float,
    ) -> None:
        async def _await_all() -> None:
            for op in handoff.iter_operations():
                await op.wait_for_completion()

        try:
            await asyncio.wait_for(_await_all(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            logger.warning(
                "MegatronKvTransport: decode ack timeout for request %d "
                "after %.1fs; releasing staging tensor",
                request_id,
                timeout_seconds,
            )
            for op in handoff.iter_operations():
                try:
                    op.cancel()
                except Exception:  # pragma: no cover - defensive
                    logger.exception("op.cancel() failed during ack timeout")
        except asyncio.CancelledError:
            # Engine shutting down — no need to log.
            raise
        except Exception:
            logger.exception(
                "MegatronKvTransport: ack-wait failed for request %d",
                request_id,
            )
        finally:
            self._pending.pop(request_id, None)

    # --- decode side -------------------------------------------------------

    async def consume_prefill_handoff(
        self, handoff: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Convenience wrapper: kickoff + finalize back-to-back.

        Kept for callers that don't care about pipelining. The async
        engine path in :class:`MegatronEngine` uses the split API
        (:meth:`kickoff_decode_pull` / :meth:`finalize_decode_pull`) so
        the RDMA reads race with sampling-param construction and other
        per-request prep.
        """
        pull = await self.kickoff_decode_pull(handoff)
        if pull is None:
            return None
        return await self.finalize_decode_pull(pull)

    async def kickoff_decode_pull(
        self, handoff: dict[str, Any]
    ) -> Optional["_DecodePull"]:
        """Start the RDMA read(s) on every MP rank and return a handle.

        With MP=1 (no TP, no PP, or no coordinator) runs the read
        locally. With MP>1 the coordinator dispatches per-MP-rank
        handoffs across ranks and each rank issues its own NIXL read.
        The returned handle is a thin wrapper the caller passes to
        :meth:`finalize_decode_pull`.
        """
        if self._connector is None and (
            self._tp_coordinator is None or self._tp_coordinator.mp_world_size == 1
        ):
            return None
        if handoff.get("transport") != "nixl":
            return None

        coordinator = self._tp_coordinator
        per_rank = handoff.get("per_rank_handoffs")
        if per_rank is None:
            return None

        if coordinator is not None and coordinator.mp_world_size > 1:
            if len(per_rank) != coordinator.mp_world_size:
                logger.warning(
                    "MegatronKvTransport: per_rank_handoffs length %d does not "
                    "match local mp_world_size %d",
                    len(per_rank),
                    coordinator.mp_world_size,
                )
                return None
            # Schedule the import. The future resolves once every rank
            # has finished its read + import.
            future = coordinator.schedule_import(
                _coerce_request_id(handoff), per_rank
            )
            return _DecodePull(future=future, single_rank_pending=None)

        # Single-rank path: do the kickoff inline.
        rank_handoff = per_rank[0]
        pending = await self._kickoff_single_rank_pull(rank_handoff)
        if pending is None:
            return None
        return _DecodePull(future=None, single_rank_pending=pending)

    async def _kickoff_single_rank_pull(
        self, rank_handoff: dict[str, Any]
    ) -> Optional["_SingleRankPending"]:
        context = self._context()
        if context is None or not hasattr(context, "import_request_kv"):
            return None

        rdma_metadata = _deserialize_rdma_metadata(rank_handoff["rdma_metadata"])
        if rdma_metadata is None:
            return None

        import torch  # type: ignore[import-not-found]
        from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]

        dtype = _resolve_dtype(rank_handoff["dtype"])
        if dtype is None:
            return None
        memory_buffer = getattr(context, "memory_buffer", None)
        if memory_buffer is None:
            return None
        if dtype != memory_buffer.dtype:
            logger.warning(
                "MegatronKvTransport: dtype mismatch (remote=%s, local=%s); "
                "falling back to local prefill",
                rank_handoff["dtype"],
                memory_buffer.dtype,
            )
            return None

        block_count = int(rank_handoff["block_count"])
        shape = (
            block_count,
            2,
            int(rank_handoff["num_layers"]),
            int(rank_handoff["block_size_tokens"]),
            int(rank_handoff["num_heads_per_partition"]),
            int(rank_handoff["hidden_per_head"]),
        )
        staging = torch.empty(shape, dtype=dtype, device=memory_buffer.device)
        descriptor = Descriptor(staging)
        try:
            attn_op = await self._connector.begin_read(rdma_metadata, descriptor)
        except Exception:
            logger.exception("MegatronKvTransport: NIXL begin_read failed")
            return None

        pending = _SingleRankPending(
            context=context,
            attn_operation=attn_op,
            attn_staging=staging,
            attn_descriptor=descriptor,
            rank_handoff=rank_handoff,
        )

        mamba_handoff = rank_handoff.get("mamba")
        if mamba_handoff is not None:
            ok = await self._kickoff_mamba_reads(
                mamba_handoff, memory_buffer.device, pending
            )
            if not ok:
                try:
                    attn_op.cancel()
                except Exception:  # pragma: no cover
                    logger.exception("attn_op.cancel during mamba kickoff failure")
                return None

        return pending

    def _do_local_import(self, rank_handoff: dict[str, Any]) -> Optional[dict]:
        """Synchronous local import for the coordinator's tick path."""
        try:
            return asyncio.get_event_loop().run_until_complete(
                self._do_local_import_async(rank_handoff)
            )
        except Exception:
            logger.exception("Local import failed")
            return None

    async def _do_local_import_async(
        self, rank_handoff: dict[str, Any]
    ) -> Optional[dict]:
        pending = await self._kickoff_single_rank_pull(rank_handoff)
        if pending is None:
            return None
        return await self._finalize_single_rank_pending(pending)

    async def _finalize_single_rank_pending(
        self, pending: "_SingleRankPending"
    ) -> Optional[dict[str, Any]]:
        try:
            await pending.attn_operation.wait_for_completion()
            if pending.mamba_conv_operation is not None:
                await pending.mamba_conv_operation.wait_for_completion()
            if pending.mamba_ssm_operation is not None:
                await pending.mamba_ssm_operation.wait_for_completion()
            if pending.mamba_snap_conv_operation is not None:
                await pending.mamba_snap_conv_operation.wait_for_completion()
            if pending.mamba_snap_ssm_operation is not None:
                await pending.mamba_snap_ssm_operation.wait_for_completion()
        except Exception:
            logger.exception("MegatronKvTransport: NIXL wait_for_completion failed")
            return None

        rank_handoff = pending.rank_handoff
        payload: dict[str, Any] = {
            "layout": rank_handoff.get("layout", "std_attn_v1"),
            "block_count": int(rank_handoff["block_count"]),
            "block_size_tokens": int(rank_handoff["block_size_tokens"]),
            "num_layers": int(rank_handoff["num_layers"]),
            "num_heads_per_partition": int(rank_handoff["num_heads_per_partition"]),
            "hidden_per_head": int(rank_handoff["hidden_per_head"]),
            "staging_tensor": pending.attn_staging,
            "block_hashes": list(rank_handoff.get("block_hashes") or []),
        }

        if pending.mamba_conv_staging is not None:
            mamba_meta = rank_handoff.get("mamba") or {}
            mamba_payload: dict[str, Any] = {
                "num_mamba_layers": int(mamba_meta.get("num_mamba_layers", 0)),
                "conv_states_shape": list(mamba_meta.get("conv_states_shape") or []),
                "ssm_states_shape": list(mamba_meta.get("ssm_states_shape") or []),
                "conv_states_dtype": str(mamba_meta.get("conv_states_dtype", "")),
                "ssm_states_dtype": str(mamba_meta.get("ssm_states_dtype", "")),
                "conv_states_tensor": pending.mamba_conv_staging,
                "ssm_states_tensor": pending.mamba_ssm_staging,
            }
            if pending.mamba_snap_conv_staging is not None:
                snap_meta = mamba_meta.get("snapshots") or {}
                mamba_payload["snapshots"] = {
                    "block_hashes": list(snap_meta.get("block_hashes") or []),
                    "conv_states_shape": list(snap_meta.get("conv_states_shape") or []),
                    "ssm_states_shape": list(snap_meta.get("ssm_states_shape") or []),
                    "conv_states_dtype": str(snap_meta.get("conv_states_dtype", "")),
                    "ssm_states_dtype": str(snap_meta.get("ssm_states_dtype", "")),
                    "conv_states_tensor": pending.mamba_snap_conv_staging,
                    "ssm_states_tensor": pending.mamba_snap_ssm_staging,
                }
            payload["mamba_payload"] = mamba_payload

        return pending.context.import_request_kv(payload)

    async def finalize_decode_pull(
        self, pending: "_DecodePull"
    ) -> Optional[dict[str, Any]]:
        """Await every rank's read + import and return the result-rank's view."""
        if pending.single_rank_pending is not None:
            return await self._finalize_single_rank_pending(pending.single_rank_pending)
        if pending.future is not None:
            results = await pending.future
            # ``results`` maps tp_rank → import result dict. We surface
            # the result-rank's view to the caller; non-result ranks'
            # results are diagnostic only.
            return results.get(0) if results else None
        return None

    async def _kickoff_mamba_reads(
        self,
        mamba_handoff: dict[str, Any],
        device: Any,
        pending: "_PendingPull",
    ) -> bool:
        """Issue the conv + SSM reads. Returns True on success."""
        import torch  # type: ignore[import-not-found]
        from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]

        conv_dtype = _resolve_dtype(mamba_handoff["conv_states_dtype"])
        ssm_dtype = _resolve_dtype(mamba_handoff["ssm_states_dtype"])
        if conv_dtype is None or ssm_dtype is None:
            return False

        conv_meta = _deserialize_rdma_metadata(mamba_handoff["conv_rdma_metadata"])
        ssm_meta = _deserialize_rdma_metadata(mamba_handoff["ssm_rdma_metadata"])
        if conv_meta is None or ssm_meta is None:
            return False

        conv_staging = torch.empty(
            tuple(mamba_handoff["conv_states_shape"]), dtype=conv_dtype, device=device
        )
        ssm_staging = torch.empty(
            tuple(mamba_handoff["ssm_states_shape"]), dtype=ssm_dtype, device=device
        )
        conv_desc = Descriptor(conv_staging)
        ssm_desc = Descriptor(ssm_staging)
        try:
            conv_op = await self._connector.begin_read(conv_meta, conv_desc)
            ssm_op = await self._connector.begin_read(ssm_meta, ssm_desc)
        except Exception:
            logger.exception("MegatronKvTransport: NIXL begin_read failed (mamba)")
            return False

        pending.mamba_conv_operation = conv_op
        pending.mamba_conv_staging = conv_staging
        pending.mamba_conv_descriptor = conv_desc
        pending.mamba_ssm_operation = ssm_op
        pending.mamba_ssm_staging = ssm_staging
        pending.mamba_ssm_descriptor = ssm_desc

        snap_handoff = mamba_handoff.get("snapshots")
        if snap_handoff is not None:
            if not await self._kickoff_mamba_snapshot_reads(
                snap_handoff, device, pending
            ):
                # Cancel the conv/ssm end-state reads so we don't leave
                # them dangling. The caller will see a False from us and
                # also cancel the attention read.
                for op in (conv_op, ssm_op):
                    try:
                        op.cancel()
                    except Exception:  # pragma: no cover
                        logger.exception("op.cancel during snapshot kickoff failure")
                return False
        return True

    async def _kickoff_mamba_snapshot_reads(
        self,
        snap_handoff: dict[str, Any],
        device: Any,
        pending: "_SingleRankPending",
    ) -> bool:
        """Issue the snapshot conv + SSM reads. Returns True on success."""
        import torch  # type: ignore[import-not-found]
        from dynamo.nixl_connect import Descriptor  # type: ignore[import-not-found]

        conv_dtype = _resolve_dtype(snap_handoff["conv_states_dtype"])
        ssm_dtype = _resolve_dtype(snap_handoff["ssm_states_dtype"])
        if conv_dtype is None or ssm_dtype is None:
            return False

        conv_meta = _deserialize_rdma_metadata(snap_handoff["conv_rdma_metadata"])
        ssm_meta = _deserialize_rdma_metadata(snap_handoff["ssm_rdma_metadata"])
        if conv_meta is None or ssm_meta is None:
            return False

        conv_staging = torch.empty(
            tuple(snap_handoff["conv_states_shape"]), dtype=conv_dtype, device=device
        )
        ssm_staging = torch.empty(
            tuple(snap_handoff["ssm_states_shape"]), dtype=ssm_dtype, device=device
        )
        conv_desc = Descriptor(conv_staging)
        ssm_desc = Descriptor(ssm_staging)
        try:
            conv_op = await self._connector.begin_read(conv_meta, conv_desc)
            ssm_op = await self._connector.begin_read(ssm_meta, ssm_desc)
        except Exception:
            logger.exception("MegatronKvTransport: NIXL begin_read failed (snapshots)")
            return False

        pending.mamba_snap_conv_operation = conv_op
        pending.mamba_snap_conv_staging = conv_staging
        pending.mamba_snap_conv_descriptor = conv_desc
        pending.mamba_snap_ssm_operation = ssm_op
        pending.mamba_snap_ssm_staging = ssm_staging
        pending.mamba_snap_ssm_descriptor = ssm_desc
        return True

    # --- internal ----------------------------------------------------------

    def _context(self) -> Optional["DynamicInferenceContext"]:
        engine = self._engine
        if engine is None:
            return None
        return getattr(engine, "context", None)


# ---------------------------------------------------------------------------
# RdmaMetadata serialization helpers.
#
# ``dynamo.nixl_connect.RdmaMetadata`` is a Pydantic model; we encode it
# through pydantic's ``model_dump`` plus zlib+base64 to keep the carrying
# JSON payload compact. Pydantic will round-trip cleanly on the decoder.
# ---------------------------------------------------------------------------


def _serialize_rdma_metadata(metadata: Any) -> str:
    blob = metadata.model_dump_json().encode("utf-8")
    return "zb64:" + base64.b64encode(zlib.compress(blob, level=6)).decode("ascii")


def _deserialize_rdma_metadata(encoded: str) -> Optional[Any]:
    if not isinstance(encoded, str) or not encoded.startswith("zb64:"):
        return None
    try:
        raw = zlib.decompress(base64.b64decode(encoded[len("zb64:") :]))
        from dynamo.nixl_connect import (  # type: ignore[import-not-found]
            RdmaMetadata,
        )

        return RdmaMetadata.model_validate_json(raw.decode("utf-8"))
    except Exception:
        logger.exception("Failed to decode RdmaMetadata from handoff")
        return None


def _coerce_request_id(handoff: dict[str, Any]) -> int:
    """Best-effort numeric id for coordinator bookkeeping.

    The handoff dict doesn't currently carry an explicit id — the
    coordinator only needs uniqueness within a worker, so we hash the
    rdma_metadata of rank 0. Stable across runs and unique because the
    metadata bakes in a per-operation uuid.
    """
    per_rank = handoff.get("per_rank_handoffs") or []
    if per_rank:
        meta = per_rank[0].get("rdma_metadata", "")
        return hash(meta) & 0x7FFFFFFF
    return 0


_DTYPE_NAMES = (
    "bfloat16",
    "float16",
    "float32",
    "float64",
    "float8_e4m3fn",
    "float8_e5m2",
    "int8",
)


def _resolve_dtype(name: str) -> Optional[Any]:
    """Map a stringified torch dtype back to the dtype object.

    Accepts ``"torch.bfloat16"`` (what ``str(t.dtype)`` returns) and
    plain names like ``"bfloat16"``.
    """
    import torch  # type: ignore[import-not-found]

    if name.startswith("torch."):
        name = name[len("torch.") :]
    if name not in _DTYPE_NAMES and not hasattr(torch, name):
        return None
    return getattr(torch, name, None)


# Re-export :func:`asyncio` to keep the module self-contained even if
# the caller hasn't imported it; mostly cosmetic.
__all__ = ["MegatronKvTransport", "is_available"]

_ = asyncio  # silence unused-import linter; asyncio is required at runtime
