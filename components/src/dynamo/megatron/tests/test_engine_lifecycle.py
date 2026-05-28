# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end exercise of ``MegatronEngine`` with a fake inner engine.

We skip the real ``initialize_megatron()`` by constructing the engine
directly with an injected ``DynamicInferenceEngine`` stand-in. Then we
walk through ``start → generate → cleanup`` and verify per-token chunks,
final usage, and cancellation behaviour.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import List

import pytest

from dynamo.megatron.args import DynamoArgs
from dynamo.megatron.llm_engine import MegatronEngine


@dataclass
class _FakeSamplingParams:
    num_tokens_to_generate: int = 4
    termination_id: int = 2


@dataclass
class _FakeRequest:
    request_id: int
    generated_tokens: List[int] = field(default_factory=list)
    sampling_params: _FakeSamplingParams = field(default_factory=_FakeSamplingParams)


@dataclass
class _FakeRecord:
    request: _FakeRequest

    def __getitem__(self, idx):
        return self.request

    def merge(self):
        return self.request


@dataclass
class _FakeEntry:
    record: _FakeRecord


class _FakeTokenizer:
    eod = 2


class _FakeContextObj:
    """Stand-in for Megatron's DynamicInferenceContext (the ``engine.context``)."""

    max_sequence_length = 1024

    class _Allocator:
        total_count = 512

    kv_block_allocator = _Allocator()


class _FakeController:
    tokenizer = _FakeTokenizer()


class _FakeEngine:
    def __init__(self):
        self.requests: dict[int, _FakeEntry] = {}
        self.controller = _FakeController()
        self.context = _FakeContextObj()

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def add_request(self, request_id, tokens, sampling_params):
        req = _FakeRequest(request_id=request_id, sampling_params=sampling_params)
        self.requests[request_id] = _FakeEntry(record=_FakeRecord(request=req))

        # Return a Future to mirror the real API; we don't await it.
        loop = asyncio.get_running_loop()
        return loop.create_future()

    def step_modern(self) -> dict:
        active: list[int] = []
        finished: list[_FakeRecord] = []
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


class _FakeDynamoContext:
    """Stand-in for ``dynamo._core.Context`` exposing only what we use."""

    def __init__(self, cid: str = "ctx-1"):
        self._id = cid
        self._stopped = False

    def id(self) -> str:
        return self._id

    def is_stopped(self) -> bool:
        return self._stopped

    def stop(self) -> None:
        self._stopped = True


def _dynamo_args() -> DynamoArgs:
    return DynamoArgs(
        model="gpt-test",
        served_model_name="gpt-test",
        namespace="dynamo",
        component="backend",
        endpoint="generate",
        endpoint_types="chat,completions",
        discovery_backend="etcd",
        request_plane="tcp",
        event_plane=None,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        kv_cache_block_size=16,
        disaggregation_mode="agg",
        publish_kv_events=False,
        kv_transport="none",
    )


def _build_engine() -> MegatronEngine:
    return MegatronEngine(
        dynamo_args=_dynamo_args(),
        megatron_argv=[],
        engine=_FakeEngine(),
    )


@pytest.mark.asyncio
async def test_start_returns_engine_config():
    engine = _build_engine()
    cfg = await engine.start(worker_id=0)
    try:
        assert cfg.model == "gpt-test"
        assert cfg.served_model_name == "gpt-test"
        assert cfg.kv_cache_block_size == 16
        assert cfg.total_kv_blocks == 512
        assert cfg.context_length == 1024
        assert cfg.max_num_seqs == 32
        assert cfg.max_num_batched_tokens == 2048
    finally:
        await engine.cleanup()


@pytest.mark.asyncio
async def test_generate_streams_chunks_to_terminal():
    engine = _build_engine()
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        request = {
            "token_ids": [10, 11, 12],
            "sampling_options": {"temperature": 0.7},
            "stop_conditions": {"max_tokens": 4},
            "output_options": {},
        }
        chunks = []
        async for chunk in engine.generate(request, ctx):
            chunks.append(chunk)
            if "finish_reason" in chunk:
                break

        assert len(chunks) == 4  # one chunk per generated token
        terminal = chunks[-1]
        assert terminal["finish_reason"] == "length"
        assert terminal["completion_usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        }
    finally:
        await engine.cleanup()


@pytest.mark.asyncio
async def test_cancellation_yields_cancelled_terminal():
    engine = _build_engine()
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        request = {"token_ids": [1, 2], "stop_conditions": {"max_tokens": 100}}

        async def consume():
            seen = []
            async for chunk in engine.generate(request, ctx):
                seen.append(chunk)
                # Cancel after the first non-terminal chunk lands.
                if "finish_reason" not in chunk:
                    ctx.stop()
                if "finish_reason" in chunk:
                    return seen

        chunks = await asyncio.wait_for(consume(), timeout=2.0)
        assert chunks[-1]["finish_reason"] == "cancelled"
    finally:
        await engine.cleanup()
