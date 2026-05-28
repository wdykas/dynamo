# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end exercise of ``MegatronKvTransport``.

These tests use the fake ``dynamo.nixl_connect`` from ``conftest.py``,
which simulates the RDMA pull by copying the prefill staging tensor
into the decode staging tensor in-place. The Megatron context is also
faked — only the surface the transport touches
(``memory_buffer``, ``export_request_kv``, ``import_request_kv``,
``kv_block_allocator``) is implemented.

Requires PyTorch for the staging tensor.
"""

from __future__ import annotations

from __future__ import annotations as _annotations  # noqa: F401
from dataclasses import dataclass, field

import pytest

torch = pytest.importorskip("torch")

from dynamo.megatron.kv_transport import MegatronKvTransport, is_available


@dataclass
class _FakeAllocator:
    enable_prefix_caching: bool = False
    available_blocks: int = 16
    block_hashes: torch.Tensor = field(
        default_factory=lambda: torch.full((16,), -1, dtype=torch.int64)
    )
    kv_hash_to_block_id: dict = field(default_factory=dict)
    next_block: int = 0
    last_registered_hashes: list = field(default_factory=list)

    def allocate_memory_blocks(self, num_blocks: int):
        if self.available_blocks < num_blocks:
            return None
        ids = list(range(self.next_block, self.next_block + num_blocks))
        self.next_block += num_blocks
        self.available_blocks -= num_blocks
        return torch.tensor(ids, dtype=torch.int32)

    def register_kv_block_hashes(self, block_ids, hashes):
        self.last_registered_hashes = list(zip(block_ids, hashes))
        for bid, h in zip(block_ids, hashes):
            if 0 <= bid < self.block_hashes.shape[0]:
                self.block_hashes[bid] = h
            if h != -1:
                self.kv_hash_to_block_id[int(h)] = int(bid)

    def release_memory_blocks(self, blocks):
        # No-op for tests; we don't exercise the free-pool churn here.
        pass


@dataclass
class _FakeLiveRequestSlot:
    """Bookkeeping for the test's "dummy follow-up request" used to
    exercise the slot allocator's ``restore_to_live`` path."""

    request_idx: int = 0
    mamba_idx: int = 0


@dataclass
class _FakeMambaSlotAllocator:
    """Lightweight stand-in for :class:`MambaSlotAllocator`.

    Only models the surface the disagg import touches: per-slot
    conv/ssm tensors keyed by an internal slot pool, plus the
    ``block_to_slot`` and ``hash_to_block_id`` maps and a
    ``restore_to_live`` helper used by the sub-prefix test.
    """

    context: Any
    num_mamba_layers: int
    state_dim: int
    max_slots: int = 8

    def __post_init__(self) -> None:
        self.conv_states = torch.zeros(
            (self.num_mamba_layers, self.max_slots, self.state_dim), dtype=torch.float32
        )
        self.ssm_states = torch.zeros(
            (self.num_mamba_layers, self.max_slots, self.state_dim), dtype=torch.float32
        )
        # block_id → slot
        self.block_to_slot = torch.full((16,), -1, dtype=torch.int64)
        self.hash_to_block_id: dict = {}
        self._free_slots = list(range(self.max_slots))
        # Pre-allocate a "dummy follow-up request" slot so tests can
        # call ``restore_to_live`` without spinning up the engine.
        self.dummy_live_request_slot = _FakeLiveRequestSlot(
            request_idx=7,
            mamba_idx=self.max_slots - 1,
        )

    def allocate_slots_batch(self, block_ids: list) -> list:
        slots = []
        for bid in block_ids:
            existing = int(self.block_to_slot[bid].item())
            if existing >= 0:
                slots.append(existing)
                continue
            if not self._free_slots:
                slots.append(-1)
                continue
            s = self._free_slots.pop(0)
            self.block_to_slot[bid] = s
            slots.append(s)
        return slots

    def register_block_hashes_batch(self, block_ids: list, hashes: list) -> None:
        for bid, h in zip(block_ids, hashes):
            if h > 0:
                self.hash_to_block_id[int(h)] = int(bid)

    def restore_to_live(self, request_idx: int, block_id: int) -> bool:
        slot = int(self.block_to_slot[block_id].item())
        if slot < 0:
            return False
        # Mirror the real allocator: copy snapshot state into the
        # request's live mamba slot in the parent context.
        live = self.dummy_live_request_slot
        assert request_idx == live.request_idx
        self.context.mamba_conv_states[:, live.mamba_idx, :] = self.conv_states[
            :, slot, :
        ]
        self.context.mamba_ssm_states[:, live.mamba_idx, :] = self.ssm_states[
            :, slot, :
        ]
        return True


@dataclass
class _FakeMambaMetadata:
    request_to_mamba_state_idx: torch.Tensor = field(
        default_factory=lambda: torch.full((8,), -1, dtype=torch.int32)
    )
    free_slots: list = field(default_factory=lambda: list(range(8)))

    def allocate_slot(self):
        if not self.free_slots:
            return None
        return self.free_slots.pop(0)


class _FakeContext:
    """Stand-in for :class:`DynamicInferenceContext`."""

    def __init__(
        self,
        *,
        num_blocks: int = 16,
        num_layers: int = 2,
        block_size: int = 4,
        heads: int = 1,
        hidden: int = 8,
        dtype=torch.float32,
        hybrid: bool = False,
        mamba_layers: int = 0,
        mamba_state_dim: int = 0,
    ) -> None:
        self.cache_mla_latent = False
        self.block_size_tokens = block_size
        self.memory_buffer = torch.zeros(
            (2, num_layers, num_blocks, block_size, heads, hidden), dtype=dtype
        )
        self.kv_block_allocator = _FakeAllocator()
        # Mirror Megatron's bookkeeping just enough for export.
        self.request_kv_block_counts = torch.zeros(8, dtype=torch.int32)
        self.request_to_kv_block_ids = torch.full((8, 8), -1, dtype=torch.int32)
        self._dims = (num_layers, block_size, heads, hidden)

        self.is_hybrid_model = hybrid
        self._pending_disagg_mamba_slot = None
        if hybrid:
            assert mamba_layers > 0 and mamba_state_dim > 0
            self.mamba_metadata = _FakeMambaMetadata()
            self.mamba_conv_states = torch.zeros(
                (mamba_layers, 8, mamba_state_dim), dtype=dtype
            )
            self.mamba_ssm_states = torch.zeros(
                (mamba_layers, 8, mamba_state_dim), dtype=dtype
            )
            self.mamba_slot_allocator = _FakeMambaSlotAllocator(
                context=self,
                num_mamba_layers=mamba_layers,
                state_dim=mamba_state_dim,
            )
            self._mamba_dims = (mamba_layers, mamba_state_dim)
        else:
            self.mamba_metadata = None
            self.mamba_conv_states = None
            self.mamba_ssm_states = None
            self.mamba_slot_allocator = None
            self._mamba_dims = (0, 0)

    # --- helpers -----------------------------------------------------------

    def install_request(
        self,
        request_id: int,
        block_ids: list[int],
        *,
        mamba_slot: int | None = None,
    ) -> None:
        """Place a request's KV blocks into the buffer with known content.

        On a hybrid model also populates the mamba slot with a
        recognisable pattern.
        """
        # Plug request_id into the internal slot mapping that
        # ``_resolve_internal_request_slot`` walks.
        self.request_ids = getattr(self, "request_ids", torch.full((8,), -1, dtype=torch.int32))
        self.total_request_count = getattr(self, "total_request_count", 0)
        slot = self.total_request_count
        self.request_ids[slot] = request_id
        self.total_request_count += 1

        self.request_kv_block_counts[slot] = len(block_ids)
        for i, bid in enumerate(block_ids):
            self.request_to_kv_block_ids[slot, i] = bid
            self.memory_buffer[:, :, bid, :, :, :] = (request_id * 100) + i + 1

        if self.is_hybrid_model and mamba_slot is not None:
            self.mamba_metadata.request_to_mamba_state_idx[slot] = mamba_slot
            mamba_layers, mamba_state_dim = self._mamba_dims
            # Distinct conv + ssm patterns so we can verify each landed
            # in the right buffer.
            self.mamba_conv_states[:, mamba_slot, :] = float(request_id) * 10.0 + 1.0
            self.mamba_ssm_states[:, mamba_slot, :] = float(request_id) * 10.0 + 2.0

    def install_snapshots(
        self,
        block_to_hash: dict,
        block_to_state: dict,
    ) -> None:
        """Populate the prefill-side slot allocator with per-block snapshots.

        ``block_to_hash`` maps attention block_id → hash (registered on
        the attention allocator). ``block_to_state`` maps block_id →
        scalar value used to fill conv_states (and ssm_states gets
        ``value + 0.1`` so the two tensors are distinguishable).
        """
        assert self.is_hybrid_model
        slot_allocator = self.mamba_slot_allocator
        # Register hashes on the attention allocator so the export sees
        # non-(-1) values and can pair (block_id, hash).
        block_ids = list(block_to_hash.keys())
        hashes = [block_to_hash[b] for b in block_ids]
        self.kv_block_allocator.register_kv_block_hashes(block_ids, hashes)

        # Assign a slot per block and fill the snapshot tensors.
        slots = slot_allocator.allocate_slots_batch(block_ids)
        for bid, slot in zip(block_ids, slots):
            v = float(block_to_state[bid])
            slot_allocator.conv_states[:, slot, :] = v
            slot_allocator.ssm_states[:, slot, :] = v + 0.1
        slot_allocator.register_block_hashes_batch(block_ids, hashes)

    # --- the two methods the transport calls ------------------------------

    def _resolve_slot(self, request_id: int):
        request_ids = getattr(self, "request_ids", None)
        if request_ids is None:
            return None
        upper = int(getattr(self, "total_request_count", 0))
        if upper <= 0:
            return None
        matches = (request_ids[:upper] == request_id).nonzero(as_tuple=False)
        if matches.numel() == 0:
            return None
        return int(matches[0, 0].item())

    def export_request_kv(self, request_id: int):
        slot = self._resolve_slot(request_id)
        if slot is None:
            return None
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
        # Real hashes when prefix caching has been primed via
        # install_snapshots (or otherwise); -1 sentinels for unregistered
        # blocks. Mirrors what _export_attention_std does on the real
        # context.
        block_hashes = [
            int(self.kv_block_allocator.block_hashes[bid].item()) for bid in block_ids
        ]
        result = {
            "layout": "std_attn_v1",
            "block_count": block_count,
            "block_size_tokens": block_size,
            "num_layers": num_layers,
            "num_heads_per_partition": heads,
            "hidden_per_head": hidden,
            "staging_tensor": staging,
            "block_hashes": block_hashes,
        }
        if self.is_hybrid_model:
            mamba_idx = int(self.mamba_metadata.request_to_mamba_state_idx[slot].item())
            if mamba_idx >= 0:
                conv = self.mamba_conv_states[:, mamba_idx].contiguous().clone()
                ssm = self.mamba_ssm_states[:, mamba_idx].contiguous().clone()
                mamba_payload = {
                    "num_mamba_layers": int(conv.shape[0]),
                    "conv_states_shape": list(conv.shape),
                    "ssm_states_shape": list(ssm.shape),
                    "conv_states_dtype": str(conv.dtype),
                    "ssm_states_dtype": str(ssm.dtype),
                    "conv_states_tensor": conv,
                    "ssm_states_tensor": ssm,
                }
                # Snapshots: walk the request's block_ids and collect
                # every (hash, conv, ssm) triple the slot allocator has.
                snapshot_pairs = []
                allocator = self.mamba_slot_allocator
                if allocator is not None:
                    for bid in block_ids:
                        s = int(allocator.block_to_slot[bid].item())
                        if s < 0:
                            continue
                        h = int(self.kv_block_allocator.block_hashes[bid].item())
                        if h == -1:
                            continue
                        snapshot_pairs.append((bid, s, h))
                if snapshot_pairs:
                    slot_ids = [s for _, s, _ in snapshot_pairs]
                    hashes = [h for _, _, h in snapshot_pairs]
                    slot_tensor = torch.tensor(slot_ids, dtype=torch.int64)
                    snap_conv = (
                        allocator.conv_states[:, slot_tensor]
                        .contiguous()
                        .clone()
                        .transpose(0, 1)
                        .contiguous()
                    )
                    snap_ssm = (
                        allocator.ssm_states[:, slot_tensor]
                        .contiguous()
                        .clone()
                        .transpose(0, 1)
                        .contiguous()
                    )
                    mamba_payload["snapshots"] = {
                        "block_hashes": hashes,
                        "conv_states_shape": list(snap_conv.shape),
                        "ssm_states_shape": list(snap_ssm.shape),
                        "conv_states_dtype": str(snap_conv.dtype),
                        "ssm_states_dtype": str(snap_ssm.dtype),
                        "conv_states_tensor": snap_conv,
                        "ssm_states_tensor": snap_ssm,
                    }
                result["mamba_payload"] = mamba_payload
                result["layout"] = "hybrid_v1"
        return result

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
        # Register any non-(-1) hashes so the slot allocator can look up
        # blocks by hash during snapshot import.
        block_hashes_in = list(payload.get("block_hashes") or [])
        if len(block_hashes_in) == len(ids):
            pairs = [(b, h) for b, h in zip(ids, block_hashes_in) if h != -1]
            if pairs:
                self.kv_block_allocator.register_kv_block_hashes(
                    [b for b, _ in pairs], [h for _, h in pairs]
                )
        result = {"block_ids": ids, "block_hashes": block_hashes_in}

        mamba_payload = payload.get("mamba_payload")
        if mamba_payload is not None and self.is_hybrid_model:
            slot = self.mamba_metadata.allocate_slot()
            if slot is not None:
                self.mamba_conv_states[:, slot] = mamba_payload["conv_states_tensor"]
                self.mamba_ssm_states[:, slot] = mamba_payload["ssm_states_tensor"]
                self._pending_disagg_mamba_slot = slot
                result["mamba_slot"] = slot
            # Rehydrate per-block snapshots into the local slot allocator.
            snapshots = mamba_payload.get("snapshots")
            allocator = self.mamba_slot_allocator
            if snapshots and allocator is not None:
                hashes = list(snapshots.get("block_hashes") or [])
                conv = snapshots["conv_states_tensor"]
                ssm = snapshots["ssm_states_tensor"]
                target_block_ids = []
                keep = []
                for i, h in enumerate(hashes):
                    bid = self.kv_block_allocator.kv_hash_to_block_id.get(int(h))
                    if bid is None:
                        continue
                    target_block_ids.append(int(bid))
                    keep.append(i)
                if target_block_ids:
                    slots = allocator.allocate_slots_batch(target_block_ids)
                    keep_tensor = torch.tensor(keep, dtype=torch.int64)
                    slot_tensor = torch.tensor(slots, dtype=torch.int64)
                    conv_slice = (
                        conv.index_select(0, keep_tensor).transpose(0, 1).contiguous()
                    )
                    ssm_slice = (
                        ssm.index_select(0, keep_tensor).transpose(0, 1).contiguous()
                    )
                    allocator.conv_states[:, slot_tensor] = conv_slice
                    allocator.ssm_states[:, slot_tensor] = ssm_slice
                    allocator.register_block_hashes_batch(
                        target_block_ids, [hashes[i] for i in keep]
                    )
        return result


class _FakeEngine:
    def __init__(self, context: _FakeContext) -> None:
        self.context = context


def test_is_available_with_fake_module_loaded():
    # conftest.py installed a fake dynamo.nixl_connect, so the
    # availability probe should return True (the gate is "importable",
    # not "real NIXL hardware present").
    assert is_available() is True


@pytest.mark.asyncio
async def test_prefill_to_decode_round_trips_kv_bytes():
    prefill_ctx = _FakeContext()
    decode_ctx = _FakeContext()

    # Stage a request on the prefill worker.
    prefill_ctx.install_request(request_id=7, block_ids=[3, 5])

    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await prefill_xport.start()
    await decode_xport.start()
    try:
        handoff = await prefill_xport.prepare_prefill_handoff(7)
        assert handoff is not None
        assert handoff["transport"] == "nixl"
        assert handoff["tp_world_size"] == 1
        assert len(handoff["per_rank_handoffs"]) == 1
        rank0 = handoff["per_rank_handoffs"][0]
        assert rank0["block_count"] == 2
        assert rank0["num_layers"] == 2

        result = await decode_xport.consume_prefill_handoff(handoff)
        assert result is not None
        local_ids = result["block_ids"]
        assert len(local_ids) == 2

        # The decode buffer should now contain the same per-block
        # patterns the prefill worker wrote — proving the bytes
        # actually moved across via the (fake) NIXL transport.
        for i, bid in enumerate(local_ids):
            expected = (7 * 100) + i + 1
            assert torch.all(decode_ctx.memory_buffer[:, :, bid, :, :, :] == expected)
    finally:
        await prefill_xport.close()
        await decode_xport.close()


@pytest.mark.asyncio
async def test_consume_returns_none_for_unknown_transport():
    decode_ctx = _FakeContext()
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await decode_xport.start()
    try:
        result = await decode_xport.consume_prefill_handoff(
            {"transport": "some-other", "rdma_metadata": "garbage"}
        )
        assert result is None
    finally:
        await decode_xport.close()


@pytest.mark.asyncio
async def test_prefill_handoff_none_when_request_has_no_blocks():
    prefill_ctx = _FakeContext()
    # request_id 0 was never installed; export should return None.
    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    await prefill_xport.start()
    try:
        assert await prefill_xport.prepare_prefill_handoff(0) is None
    finally:
        await prefill_xport.close()


@pytest.mark.asyncio
async def test_close_cancels_pending_handoffs():
    prefill_ctx = _FakeContext()
    prefill_ctx.install_request(request_id=2, block_ids=[0])
    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    await prefill_xport.start()
    handoff = await prefill_xport.prepare_prefill_handoff(2)
    assert handoff is not None
    # Each pending handoff should expose at least one operation; ``close``
    # walks all of them.
    pending_ops = [
        op for p in prefill_xport._pending.values() for op in p.iter_operations()
    ]
    assert pending_ops, "expected at least one operation registered"
    await prefill_xport.close()
    for op in pending_ops:
        assert op.cancelled is True


@pytest.mark.asyncio
async def test_hybrid_mamba_state_round_trips():
    """End-to-end hybrid: attention KV + Mamba conv/SSM survive the trip."""
    prefill_ctx = _FakeContext(hybrid=True, mamba_layers=3, mamba_state_dim=5)
    decode_ctx = _FakeContext(hybrid=True, mamba_layers=3, mamba_state_dim=5)

    prefill_ctx.install_request(request_id=9, block_ids=[2, 4], mamba_slot=1)

    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await prefill_xport.start()
    await decode_xport.start()
    try:
        handoff = await prefill_xport.prepare_prefill_handoff(9)
        assert handoff is not None
        rank0 = handoff["per_rank_handoffs"][0]
        assert rank0["layout"] == "hybrid_v1"
        assert "mamba" in rank0
        assert rank0["mamba"]["num_mamba_layers"] == 3

        result = await decode_xport.consume_prefill_handoff(handoff)
        assert result is not None
        assert "mamba_slot" in result

        # Attention bytes landed.
        for i, bid in enumerate(result["block_ids"]):
            expected = (9 * 100) + i + 1
            assert torch.all(decode_ctx.memory_buffer[:, :, bid, :, :, :] == expected)

        # Mamba conv + ssm bytes landed in the local slot — verify the
        # exact patterns the prefill side wrote.
        slot = result["mamba_slot"]
        assert torch.all(decode_ctx.mamba_conv_states[:, slot, :] == 91.0)
        assert torch.all(decode_ctx.mamba_ssm_states[:, slot, :] == 92.0)

        # The pre-bind hook should be set so the engine's _add_request
        # path picks up this slot instead of allocating a fresh one.
        assert decode_ctx._pending_disagg_mamba_slot == slot
    finally:
        await prefill_xport.close()
        await decode_xport.close()


@pytest.mark.asyncio
async def test_hybrid_mamba_snapshots_round_trip_and_restore_sub_prefix():
    """Snapshots for each block boundary survive the disagg trip and a
    sub-prefix lookup on the decode side returns the correct one.

    Set-up:
    * Prefill worker has three attention blocks for the request, each
      with a *distinct* Mamba snapshot captured by the slot allocator.
    * After import, the decode worker's slot allocator must hold all
      three (hash → block → snapshot) entries, and ``restore_to_live``
      for the middle block must read back the middle snapshot — not
      the end-state.
    """
    prefill_ctx = _FakeContext(hybrid=True, mamba_layers=2, mamba_state_dim=3)
    decode_ctx = _FakeContext(hybrid=True, mamba_layers=2, mamba_state_dim=3)

    # Install the request with three attention blocks; each gets a
    # distinct Mamba snapshot keyed to a known hash. The end-state
    # binds to mamba_slot=4 (a separate slot).
    prefill_ctx.install_request(request_id=12, block_ids=[2, 5, 7], mamba_slot=4)
    prefill_ctx.install_snapshots(
        block_to_hash={2: 1001, 5: 1002, 7: 1003},
        block_to_state={2: 1.0, 5: 2.0, 7: 3.0},
    )

    prefill_xport = MegatronKvTransport(_FakeEngine(prefill_ctx))
    decode_xport = MegatronKvTransport(_FakeEngine(decode_ctx))
    await prefill_xport.start()
    await decode_xport.start()
    try:
        handoff = await prefill_xport.prepare_prefill_handoff(12)
        assert handoff is not None
        rank0 = handoff["per_rank_handoffs"][0]
        # The mamba section now carries snapshots metadata.
        assert "snapshots" in rank0["mamba"]
        snap_meta = rank0["mamba"]["snapshots"]
        assert snap_meta["block_hashes"] == [1001, 1002, 1003]

        result = await decode_xport.consume_prefill_handoff(handoff)
        assert result is not None

        # Decode allocator's hash→block table now resolves each remote
        # hash to a local block_id, and the slot allocator carries the
        # matching per-block snapshot under that local block.
        slot_allocator = decode_ctx.mamba_slot_allocator
        for h, expected in [(1001, 1.0), (1002, 2.0), (1003, 3.0)]:
            local_bid = decode_ctx.kv_block_allocator.kv_hash_to_block_id[h]
            slot = slot_allocator.block_to_slot[local_bid]
            assert slot >= 0
            assert torch.all(slot_allocator.conv_states[:, slot, :] == expected)
            assert torch.all(slot_allocator.ssm_states[:, slot, :] == expected + 0.1)

        # Sub-prefix probe: pretend a follow-up request matched the
        # middle prefix boundary (hash 1002). The slot allocator's
        # restore_to_live(request_idx, local_bid) should pull the
        # middle snapshot (2.0/2.1) into the request's live slot.
        live_slot = slot_allocator.dummy_live_request_slot
        local_mid_bid = decode_ctx.kv_block_allocator.kv_hash_to_block_id[1002]
        ok = slot_allocator.restore_to_live(
            request_idx=live_slot.request_idx, block_id=local_mid_bid
        )
        assert ok
        assert torch.all(
            decode_ctx.mamba_conv_states[:, live_slot.mamba_idx, :] == 2.0
        )
        assert torch.all(
            decode_ctx.mamba_ssm_states[:, live_slot.mamba_idx, :] == 2.1
        )
    finally:
        await prefill_xport.close()
        await decode_xport.close()


@pytest.mark.asyncio
async def test_hybrid_export_skips_when_mamba_slot_unassigned():
    """If a hybrid request has KV blocks but no Mamba slot yet, fall back to attention-only."""
    ctx = _FakeContext(hybrid=True, mamba_layers=2, mamba_state_dim=4)
    # Install without mamba_slot — the request has KV but no allocated
    # Mamba slot. Export should still succeed with the attention layout.
    ctx.install_request(request_id=3, block_ids=[1], mamba_slot=None)
    xport = MegatronKvTransport(_FakeEngine(ctx))
    await xport.start()
    try:
        handoff = await xport.prepare_prefill_handoff(3)
        assert handoff is not None
        rank0 = handoff["per_rank_handoffs"][0]
        assert rank0["layout"] == "std_attn_v1"
        assert "mamba" not in rank0
    finally:
        await xport.close()
