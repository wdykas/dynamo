# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive ``StepDriver`` against an in-memory fake of ``DynamicInferenceEngine``.

The fake mirrors only the surface ``StepDriver`` touches:

* ``has_unfinished_requests()``,
* ``step_modern()`` -> ``{"active_request_ids", "finished_request_records"}``,
* ``requests`` dict keyed by ``request_id`` whose entries expose a
  ``.record[-1]`` with a ``generated_tokens`` list that grows over steps.

Each ``step_modern`` call appends one synthetic token to every active
request. When a request reaches its ``num_tokens_to_generate`` budget it
moves into ``finished_request_records`` and is popped from ``requests``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import List

import pytest

from dynamo.megatron.request_state import RequestState
from dynamo.megatron.step_driver import StepDriver


@dataclass
class _FakeSamplingParams:
    num_tokens_to_generate: int


@dataclass
class _FakeRequest:
    request_id: int
    generated_tokens: List[int] = field(default_factory=list)
    sampling_params: _FakeSamplingParams = field(
        default_factory=lambda: _FakeSamplingParams(num_tokens_to_generate=3)
    )


@dataclass
class _FakeRecord:
    """Stand-in for ``DynamicInferenceRequestRecord``."""

    request: _FakeRequest

    def __getitem__(self, idx):
        return self.request

    def merge(self):
        return self.request


@dataclass
class _FakeEntry:
    """Stand-in for ``RequestEntry``: record + future."""

    record: _FakeRecord


class _FakeEngine:
    def __init__(self):
        self.requests: dict[int, _FakeEntry] = {}
        self._finished: list[_FakeRecord] = []

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def add(self, request_id: int, num_tokens_to_generate: int = 3) -> None:
        req = _FakeRequest(
            request_id=request_id,
            sampling_params=_FakeSamplingParams(
                num_tokens_to_generate=num_tokens_to_generate
            ),
        )
        self.requests[request_id] = _FakeEntry(record=_FakeRecord(request=req))

    def step_modern(self) -> dict:
        active: list[int] = []
        finished: list[_FakeRecord] = []
        # Mutate while iterating: snapshot first.
        for rid, entry in list(self.requests.items()):
            req = entry.record.request
            req.generated_tokens.append(100 + len(req.generated_tokens))
            if len(req.generated_tokens) >= req.sampling_params.num_tokens_to_generate:
                finished.append(entry.record)
                del self.requests[rid]
            else:
                active.append(rid)
        return {
            "active_request_ids": active,
            "finished_request_records": finished,
            "step_time": 0.0,
            "cuda_graph_request_count": None,
        }


async def _drain_until_terminal(queue: asyncio.Queue, *, timeout: float = 1.0):
    """Pull chunks until one with ``finish_reason`` arrives."""
    chunks = []
    deadline = asyncio.get_event_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_event_loop().time()
        if remaining <= 0:
            raise AssertionError("Timed out waiting for terminal chunk")
        chunk = await asyncio.wait_for(queue.get(), timeout=remaining)
        chunks.append(chunk)
        if "finish_reason" in chunk:
            return chunks


@pytest.mark.asyncio
async def test_driver_streams_per_step_deltas():
    engine = _FakeEngine()
    requests: dict[int, RequestState] = {}
    driver = StepDriver(engine, requests)

    state = RequestState(queue=asyncio.Queue(), prompt_len=5)
    requests[42] = state
    engine.add(42, num_tokens_to_generate=3)

    driver.start_async()
    try:
        chunks = await _drain_until_terminal(state.queue)
    finally:
        await driver.stop()

    # Every chunk yields exactly one token (one per step) and there are
    # exactly three of them — the final chunk carries the full terminal
    # metadata.
    assert len(chunks) == 3
    assert all(len(c["token_ids"]) == 1 for c in chunks)
    assert all("finish_reason" not in c for c in chunks[:-1])
    terminal = chunks[-1]
    assert terminal["finish_reason"] == "length"
    assert terminal["completion_usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "total_tokens": 8,
    }


@pytest.mark.asyncio
async def test_driver_handles_two_concurrent_requests():
    engine = _FakeEngine()
    requests: dict[int, RequestState] = {}
    driver = StepDriver(engine, requests)

    s1 = RequestState(queue=asyncio.Queue(), prompt_len=4)
    s2 = RequestState(queue=asyncio.Queue(), prompt_len=6)
    requests[1] = s1
    requests[2] = s2
    engine.add(1, num_tokens_to_generate=2)
    engine.add(2, num_tokens_to_generate=4)

    driver.start_async()
    try:
        c1 = await _drain_until_terminal(s1.queue)
        c2 = await _drain_until_terminal(s2.queue)
    finally:
        await driver.stop()

    assert sum(len(c["token_ids"]) for c in c1) == 2
    assert sum(len(c["token_ids"]) for c in c2) == 4
    assert c1[-1]["completion_usage"]["completion_tokens"] == 2
    assert c2[-1]["completion_usage"]["completion_tokens"] == 4
