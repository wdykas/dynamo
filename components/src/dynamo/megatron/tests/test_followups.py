# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the disagg KV-transport follow-ups.

Covers:

* Decode→prefill ack via NIXL notifications — the prefill staging
  tensor lives until ``ReadableOperation.wait_for_completion``
  resolves, not until ``release_after_decode_completes`` is called.
* Pipelined decode — the new kickoff / finalize split returns control
  to the caller between issuing the RDMA read and awaiting it.
* Multi-rank TP transport — the coordinator routes per-rank slices
  through a simulated TP-group bus.
"""

from __future__ import annotations as _annotations  # noqa: F401

import asyncio
from dataclasses import dataclass, field
from typing import Any, List, Optional

import pytest

torch = pytest.importorskip("torch")

from dynamo.megatron.kv_transport import MegatronKvTransport
from dynamo.megatron.tp_coordinator import MegatronMpCoordinator


# ---------------------------------------------------------------------------
# Shared fakes — mirror the production surface MegatronKvTransport touches.
# ---------------------------------------------------------------------------


@dataclass
class _FakeAllocator:
    enable_prefix_caching: bool = False
    available_blocks: int = 16
    next_block: int = 0

    def allocate_memory_blocks(self, num_blocks: int):
        if self.available_blocks < num_blocks:
            return None
        ids = list(range(self.next_block, self.next_block + num_blocks))
        self.next_block += num_blocks
        self.available_blocks -= num_blocks
        return torch.tensor(ids, dtype=torch.int32)


class _FakeContext:
    def __init__(
        self,
        *,
        num_blocks: int = 16,
        num_layers: int = 2,
        block_size: int = 4,
        heads: int = 1,
        hidden: int = 8,
    ) -> None:
        self.cache_mla_latent = False
        self.is_hybrid_model = False
        self._pending_disagg_mamba_slot = None
        self.block_size_tokens = block_size
        self.memory_buffer = torch.zeros(
            (2, num_layers, num_blocks, block_size, heads, hidden), dtype=torch.float32
        )
        self.kv_block_allocator = _FakeAllocator()
        self.request_kv_block_counts = torch.zeros(8, dtype=torch.int32)
        self.request_to_kv_block_ids = torch.full((8, 8), -1, dtype=torch.int32)
        self.request_ids = torch.full((8,), -1, dtype=torch.int32)
        self.total_request_count = 0
        self._dims = (num_layers, block_size, heads, hidden)

    def install_request(self, request_id: int, block_ids: List[int]) -> None:
        slot = self.total_request_count
        self.request_ids[slot] = request_id
        self.total_request_count += 1
        self.request_kv_block_counts[slot] = len(block_ids)
        for i, bid in enumerate(block_ids):
            self.request_to_kv_block_ids[slot, i] = bid
            self.memory_buffer[:, :, bid, :, :, :] = (request_id * 100) + i + 1

    def export_request_kv(self, request_id: int):
        slot = int((self.request_ids == request_id).nonzero(as_tuple=False)[0, 0].item())
        block_count = int(self.request_kv_block_counts[slot].item())
        if block_count <= 0:
            return None
        block_ids = self.request_to_kv_block_ids[slot, :block_count].tolist()
        num_layers, block_size, heads, hidden = self._dims
        staging = torch.empty(
            (block_count, 2, num_layers, block_size, heads, hidden),
            dtype=self.memory_buffer.dtype,
        )
        for i, bid in enumerate(block_ids):
            staging[i] = self.memory_buffer[:, :, bid, :, :, :]
        return {
            "layout": "std_attn_v1",
            "block_count": block_count,
            "block_size_tokens": block_size,
            "num_layers": num_layers,
            "num_heads_per_partition": heads,
            "hidden_per_head": hidden,
            "staging_tensor": staging,
            "block_hashes": [-1] * block_count,
        }

    def import_request_kv(self, payload):
        if payload.get("layout") not in ("std_attn_v1", "hybrid_v1"):
            return None
        block_count = int(payload["block_count"])
        ids_tensor = self.kv_block_allocator.allocate_memory_blocks(block_count)
        if ids_tensor is None:
            return None
        ids = ids_tensor.tolist()
        staging = payload["staging_tensor"]
        for i, bid in enumerate(ids):
            self.memory_buffer[:, :, bid, :, :, :] = staging[i]
        return {"block_ids": ids, "block_hashes": payload.get("block_hashes") or []}


@dataclass
class _FakeEngine:
    context: _FakeContext


# ---------------------------------------------------------------------------
# Follow-up #1: decode→prefill ack via NIXL notifications.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_handoff_released_after_decode_ack():
    """Prefill staging tensor is released exactly when the decode pull completes,
    not when the prefill request leaves the engine."""
    prefill_ctx = _FakeContext()
    decode_ctx = _FakeContext()
    prefill_ctx.install_request(request_id=1, block_ids=[0])

    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await prefill_xport.start()
    await decode_xport.start()
    try:
        handoff = await prefill_xport.prepare_prefill_handoff(1)
        assert handoff is not None
        # Before the decode pull runs, the prefill side still holds the
        # pending entry — the staging tensor is alive.
        assert 1 in prefill_xport._pending

        # The decode pull triggers the fake NIXL ReadOperation, which
        # in our fake harness immediately copies bytes; the
        # ReadableOperation's wait_for_completion then resolves.
        result = await decode_xport.consume_prefill_handoff(handoff)
        assert result is not None

        # Let the ack waiter task on the prefill side observe completion
        # and drop the pending entry. The fake nixl_connect's
        # wait_for_completion resolves immediately on a fully-read op.
        for _ in range(50):
            if 1 not in prefill_xport._pending:
                break
            await asyncio.sleep(0.01)
        assert 1 not in prefill_xport._pending, (
            "ack-waiter should have released the pending entry"
        )
    finally:
        await prefill_xport.close()
        await decode_xport.close()


# ---------------------------------------------------------------------------
# Follow-up #2: pipelined decode (kickoff + finalize).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kickoff_returns_handle_finalize_imports():
    """Decode kickoff issues the read and returns; finalize waits + imports."""
    prefill_ctx = _FakeContext()
    decode_ctx = _FakeContext()
    prefill_ctx.install_request(request_id=4, block_ids=[1, 2])

    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await prefill_xport.start()
    await decode_xport.start()
    try:
        handoff = await prefill_xport.prepare_prefill_handoff(4)
        assert handoff is not None

        pending = await decode_xport.kickoff_decode_pull(handoff)
        assert pending is not None
        # Single-rank path holds an in-process pending object.
        assert pending.single_rank_pending is not None
        # Before finalize the decode buffer is still empty.
        assert torch.all(decode_ctx.memory_buffer == 0)

        result = await decode_xport.finalize_decode_pull(pending)
        assert result is not None
        # After finalize the bytes have landed.
        for i, bid in enumerate(result["block_ids"]):
            expected = (4 * 100) + i + 1
            assert torch.all(decode_ctx.memory_buffer[:, :, bid, :, :, :] == expected)
    finally:
        await prefill_xport.close()
        await decode_xport.close()


# ---------------------------------------------------------------------------
# Follow-up #3: multi-rank TP transport via simulated collective bus.
# ---------------------------------------------------------------------------


class _SimulatedTpBus:
    """In-process bus that emulates broadcast / all_gather across TP ranks.

    Tests construct one bus and a coordinator per rank. The bus
    pre-supplies the broadcaster and gatherer hooks the coordinator
    uses, joining the per-rank calls into the same logical collective.
    """

    def __init__(self, tp_world_size: int) -> None:
        self.tp_world_size = tp_world_size
        # Each call point uses a queue keyed by (op, generation) so
        # ranks can rendezvous without explicit step coordination.
        self._broadcasts: List[Any] = []
        self._gather_buffers: dict[int, List[Any]] = {}
        self._gather_done: dict[int, asyncio.Event] = {}
        self._broadcast_lock = asyncio.Lock()
        self._gather_gen = 0

    def make_broadcaster(self, is_result_rank: bool):
        def _broadcaster(message: dict) -> dict:
            if is_result_rank:
                self._broadcasts.append(message)
                return message
            # Non-result ranks block on the most recent broadcast.
            while not self._broadcasts:
                pass  # pragma: no cover - tests serialize
            return self._broadcasts[-1]

        return _broadcaster

    def make_gatherer(self):
        def _gatherer(local: Optional[dict]) -> List[Any]:
            # Single shared list filled per call site; assumes one
            # outstanding gather at a time (true for these tests).
            if not hasattr(self, "_current_gather"):
                self._current_gather = [None] * self.tp_world_size
                self._gather_count = 0
            # We don't actually know which rank we are here — the
            # coordinator passes the correct local payload, and the
            # test sequences calls so each rank's payload lands in
            # order. Simulate by appending.
            self._current_gather[self._gather_count] = local
            self._gather_count += 1
            if self._gather_count == self.tp_world_size:
                result = list(self._current_gather)
                del self._current_gather
                del self._gather_count
                return result
            # Wait for other ranks to fill the slot — in this
            # serialized test we just return the in-progress list and
            # rely on the test driving ticks in order.
            return list(self._current_gather)

        return _gatherer


@pytest.mark.asyncio
async def test_tp_coordinator_single_rank_passthrough():
    """With tp_world_size=1 schedule_export resolves inline on tick."""
    coord = MegatronMpCoordinator(
        mp_world_size=1, mp_rank=0, is_result_rank=True
    )

    def local_export(request_id: int):
        return {"request_id": request_id, "rank": 0, "payload": "kv-bytes"}

    coord.bind_local_export(local_export)

    future = coord.schedule_export(request_id=42)
    # Future resolves after a single tick.
    coord.tick()
    handoffs = await asyncio.wait_for(future, timeout=1.0)
    assert len(handoffs) == 1
    assert handoffs[0]["request_id"] == 42
    assert handoffs[0]["rank"] == 0


@pytest.mark.asyncio
async def test_tp_coordinator_multi_rank_gather():
    """Two-rank coordinator: result rank gathers a per-rank handoff list."""
    # Result rank's gatherer returns [rank0_payload, rank1_payload].
    captured = []

    def broadcaster(msg):
        captured.append(msg)
        return msg

    def gatherer(local):
        # Simulate the other rank's contribution being already
        # registered; in production this is torch.distributed.all_gather.
        return [local, {"rank": 1, "kv": "from-rank-1"}]

    coord = MegatronMpCoordinator(
        mp_world_size=2,
        mp_rank=0,
        is_result_rank=True,
        tp_world_size=2,
        pp_world_size=1,
        broadcaster=broadcaster,
        gatherer=gatherer,
    )
    coord.bind_local_export(
        lambda rid: {"rank": 0, "request_id": rid, "kv": "from-rank-0"}
    )

    future = coord.schedule_export(request_id=7)
    coord.tick()
    handoffs = await asyncio.wait_for(future, timeout=1.0)
    assert len(handoffs) == 2
    assert handoffs[0]["rank"] == 0
    assert handoffs[1]["rank"] == 1
    # The broadcast carried the EXPORT op + request id payload.
    assert captured[-1]["op"] == 1
    assert captured[-1]["payload"] == 7


@pytest.mark.asyncio
async def test_mp_coordinator_spans_tp_times_pp():
    """A 2x2 (TP=2, PP=2) coordinator collects four per-MP-rank handoffs."""
    captured_msgs = []

    def broadcaster(msg):
        captured_msgs.append(msg)
        return msg

    def gatherer(local):
        # Result rank's local is one of the four; pretend the other
        # three slots are pre-filled with rank-tagged payloads.
        return [
            local,
            {"mp_rank": 1, "pp_rank": 0, "tp_rank": 1},
            {"mp_rank": 2, "pp_rank": 1, "tp_rank": 0},
            {"mp_rank": 3, "pp_rank": 1, "tp_rank": 1},
        ]

    coord = MegatronMpCoordinator(
        mp_world_size=4,
        mp_rank=0,
        is_result_rank=True,
        tp_world_size=2,
        pp_world_size=2,
        tp_rank=0,
        pp_rank=0,
        broadcaster=broadcaster,
        gatherer=gatherer,
    )
    coord.bind_local_export(
        lambda rid: {"mp_rank": 0, "pp_rank": 0, "tp_rank": 0, "request_id": rid}
    )

    future = coord.schedule_export(request_id=33)
    coord.tick()
    handoffs = await asyncio.wait_for(future, timeout=1.0)

    assert len(handoffs) == 4, "expected one entry per MP rank (TP * PP)"
    assert handoffs[0]["mp_rank"] == 0
    assert handoffs[0]["pp_rank"] == 0 and handoffs[0]["tp_rank"] == 0
    assert handoffs[1]["pp_rank"] == 0 and handoffs[1]["tp_rank"] == 1
    assert handoffs[2]["pp_rank"] == 1 and handoffs[2]["tp_rank"] == 0
    assert handoffs[3]["pp_rank"] == 1 and handoffs[3]["tp_rank"] == 1
    # The broadcast carried the EXPORT op + request_id.
    assert captured_msgs[-1]["op"] == 1
    assert captured_msgs[-1]["payload"] == 33


@pytest.mark.asyncio
async def test_tp_coordinator_non_result_rank_receives_broadcast():
    """A non-result rank tick consults the broadcast and runs local_export."""

    delivered_msg = {"op": 1, "payload": 99}  # EXPORT request_id=99

    def broadcaster(msg):
        return delivered_msg

    def gatherer(local):
        # We're rank 1; the result rank does the gather collection,
        # but the gather collective still runs on every rank — we
        # return the gathered list which the non-result rank discards.
        return [None, local]

    coord = MegatronMpCoordinator(
        mp_world_size=2,
        mp_rank=1,
        is_result_rank=False,
        tp_world_size=2,
        pp_world_size=1,
        tp_rank=1,
        broadcaster=broadcaster,
        gatherer=gatherer,
    )
    seen = []
    coord.bind_local_export(lambda rid: seen.append(rid) or {"rank": 1, "kv": rid})

    coord.tick()
    assert seen == [99], "non-result rank should have run local_export for the broadcast id"
