# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise ``KvEventForwarder`` against a fake Megatron allocator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

from dynamo.megatron.kv_publisher import KvEventForwarder


@dataclass
class _FakeAllocator:
    enable_prefix_caching: bool = True
    register_calls: List[tuple] = field(default_factory=list)
    on_blocks_deregistered: Optional[Any] = None
    block_hashes_store: dict = field(default_factory=dict)

    def register_kv_block_hashes(
        self, block_ids: list[int], block_hashes: list[int]
    ) -> None:
        # Mirror the real allocator's bookkeeping so we can simulate
        # follow-up deregistrations.
        self.register_calls.append((list(block_ids), list(block_hashes)))
        for bid, h in zip(block_ids, block_hashes):
            self.block_hashes_store[bid] = h

    def deregister(self, block_ids: list[int]) -> None:
        """Helper for tests — fire the deregister callback."""
        hashes = {self.block_hashes_store.pop(b) for b in block_ids}
        if self.on_blocks_deregistered is not None:
            self.on_blocks_deregistered(block_ids, hashes)


@dataclass
class _FakeContext:
    kv_block_allocator: _FakeAllocator


@dataclass
class _FakeEngine:
    context: _FakeContext


class _RecordingPublisher:
    def __init__(self) -> None:
        self.stored: list[dict] = []
        self.removed: list[dict] = []

    def publish_stored(self, **kwargs: Any) -> None:
        self.stored.append(kwargs)

    def publish_removed(self, **kwargs: Any) -> None:
        self.removed.append(kwargs)


def _build_engine() -> tuple[_FakeEngine, _FakeAllocator]:
    allocator = _FakeAllocator()
    engine = _FakeEngine(context=_FakeContext(kv_block_allocator=allocator))
    return engine, allocator


def _wait_until(predicate, *, timeout: float = 1.0, period: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(period)
    raise AssertionError("Condition not met within timeout")


def test_install_skipped_when_prefix_caching_disabled():
    engine, allocator = _build_engine()
    allocator.enable_prefix_caching = False
    forwarder = KvEventForwarder(engine, block_size_tokens=16)
    forwarder.install()
    assert not forwarder._installed
    # And the allocator method is left alone (no wrapping).
    original_register = _FakeAllocator.register_kv_block_hashes
    assert allocator.register_kv_block_hashes.__func__ is original_register


def test_stored_and_removed_events_round_trip_through_publisher():
    engine, allocator = _build_engine()
    forwarder = KvEventForwarder(engine, block_size_tokens=16)
    forwarder.install()
    publisher = _RecordingPublisher()
    forwarder.start_publisher_thread(publisher)
    try:
        # Simulate Megatron registering two blocks with hashes.
        allocator.register_kv_block_hashes([10, 11], [1234, 5678])

        _wait_until(lambda: len(publisher.stored) == 1)
        event = publisher.stored[0]
        assert event["block_hashes"] == [1234, 5678]
        assert event["num_block_tokens"] == [16, 16]
        assert len(event["token_ids"]) == 32

        # Eviction path.
        allocator.deregister([10, 11])
        _wait_until(lambda: len(publisher.removed) == 1)
        assert sorted(publisher.removed[0]["block_hashes"]) == [1234, 5678]
    finally:
        forwarder.stop()


def test_stop_restores_original_allocator_methods():
    engine, allocator = _build_engine()
    # Capturing the bound method once and comparing by `__func__` because
    # Python creates a fresh bound-method object on each attribute access.
    original_func = allocator.register_kv_block_hashes.__func__
    forwarder = KvEventForwarder(engine, block_size_tokens=16)
    forwarder.install()
    # After install the instance attribute shadows the class method.
    assert "register_kv_block_hashes" in allocator.__dict__
    forwarder.stop()
    # After stop the shadow goes away (or, if a bound method was saved,
    # the restored callable's underlying function matches the original).
    restored = allocator.register_kv_block_hashes
    if hasattr(restored, "__func__"):
        assert restored.__func__ is original_func
    else:
        assert restored is original_func
    assert allocator.on_blocks_deregistered is None
