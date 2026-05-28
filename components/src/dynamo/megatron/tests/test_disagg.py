# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end exercise of disaggregated prefill and decode modes.

We reuse the same fake engine from ``test_engine_lifecycle``; here the
focus is on the dispatch logic in ``MegatronEngine.generate``:

* PREFILL mode clamps generation to one token and stamps the terminal
  chunk with a ``disaggregated_params`` payload.
* DECODE mode refuses requests with no ``prefill_result`` and pulls
  prompt tokens out of the handoff for normal continuation.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import List

import pytest

from dynamo.megatron.args import DynamoArgs
from dynamo.megatron.disagg import pack_prefill_handoff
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
    max_sequence_length = 1024
    block_size_tokens = 16

    class _Allocator:
        total_count = 256
        total_avail = 200
        enable_prefix_caching = False

    kv_block_allocator = _Allocator()


class _FakeController:
    tokenizer = _FakeTokenizer()


class _FakeEngine:
    def __init__(self):
        self.requests: dict[int, _FakeEntry] = {}
        self.controller = _FakeController()
        self.context = _FakeContextObj()
        self.last_sampling_params: _FakeSamplingParams | None = None
        self.last_prompt_tokens: List[int] | None = None

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def add_request(self, request_id, tokens, sampling_params):
        self.last_sampling_params = sampling_params
        self.last_prompt_tokens = list(tokens)
        req = _FakeRequest(request_id=request_id, sampling_params=sampling_params)
        self.requests[request_id] = _FakeEntry(record=_FakeRecord(request=req))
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
    def __init__(self, cid="ctx-1"):
        self._id = cid
        self._stopped = False

    def id(self):
        return self._id

    def is_stopped(self):
        return self._stopped


def _args(mode: str) -> DynamoArgs:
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
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        kv_cache_block_size=16,
        disaggregation_mode=mode,
        publish_kv_events=False,
        kv_transport="none",
    )


def _build(mode: str) -> MegatronEngine:
    return MegatronEngine(_args(mode), megatron_argv=[], engine=_FakeEngine())


@pytest.mark.asyncio
async def test_prefill_clamps_max_tokens_to_one_and_emits_handoff():
    engine = _build("prefill")
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        request = {
            "token_ids": [10, 11, 12, 13],
            "stop_conditions": {"max_tokens": 64},
        }
        chunks = []
        async for chunk in engine.generate(request, ctx):
            chunks.append(chunk)
            if "finish_reason" in chunk:
                break

        terminal = chunks[-1]
        # Prefill produces exactly one token (max_tokens clamped to 1).
        assert sum(len(c["token_ids"]) for c in chunks) == 1
        # And the underlying engine received a SamplingParams with
        # num_tokens_to_generate=1.
        assert engine._engine.last_sampling_params.num_tokens_to_generate == 1
        # Terminal chunk carries the disagg handoff.
        params = terminal["disaggregated_params"]
        assert params["protocol"] == "megatron-prefix-cache"
        assert params["version"] == 1
        assert params["prompt_token_ids"] == [10, 11, 12, 13]
        assert len(params["generated_token_ids"]) == 1
    finally:
        await engine.cleanup()


@pytest.mark.asyncio
async def test_decode_requires_prefill_result():
    engine = _build("decode")
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        request = {"token_ids": [1, 2, 3]}  # no prefill_result

        with pytest.raises(ValueError, match="prefill_result"):
            async for _ in engine.generate(request, ctx):
                pass
    finally:
        await engine.cleanup()


@pytest.mark.asyncio
async def test_decode_consumes_handoff_and_continues():
    engine = _build("decode")
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        handoff = pack_prefill_handoff(
            prompt_token_ids=[20, 21, 22],
            generated_token_ids=[99],
        )
        request = {
            "token_ids": [],  # decode worker reads tokens from handoff
            "prefill_result": {"disaggregated_params": handoff},
            "stop_conditions": {"max_tokens": 3},
        }
        chunks = []
        async for chunk in engine.generate(request, ctx):
            chunks.append(chunk)
            if "finish_reason" in chunk:
                break

        # The engine should have been handed the concatenated handoff
        # tokens (prompt + first generated).
        assert engine._engine.last_prompt_tokens == [20, 21, 22, 99]
        # And produced max_tokens=3 normal tokens.
        assert sum(len(c["token_ids"]) for c in chunks) == 3
        # No disaggregated_params on decode terminals — that's a prefill
        # responsibility only.
        assert "disaggregated_params" not in chunks[-1]
    finally:
        await engine.cleanup()


@pytest.mark.asyncio
async def test_decode_rejects_unknown_handoff_protocol():
    engine = _build("decode")
    await engine.start(worker_id=0)
    try:
        ctx = _FakeDynamoContext()
        request = {
            "token_ids": [],
            "prefill_result": {
                "disaggregated_params": {
                    "protocol": "some-other-engine",
                    "version": 7,
                }
            },
        }
        with pytest.raises(ValueError, match="unknown protocol"):
            async for _ in engine.generate(request, ctx):
                pass
    finally:
        await engine.cleanup()
