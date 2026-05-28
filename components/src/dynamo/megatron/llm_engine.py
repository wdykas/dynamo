# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo :class:`LLMEngine` subclass that wraps Megatron-LM.

The class follows the same shape as the reference implementations in
``dynamo/common/backend/sample_engine.py`` and ``dynamo/vllm/llm_engine.py``.
Heavy lifting is delegated:

* construction of the Megatron stack lives in
  ``megatron.inference.utils.get_dynamic_inference_engine``,
* per-step pumping and per-token chunk emission live in
  :class:`~dynamo.megatron.step_driver.StepDriver`,
* sampling-parameter translation lives in
  :mod:`dynamo.megatron.sampling`.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import sys
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, Optional

from dynamo._core import Context
from dynamo.common.backend.engine import (
    EngineConfig,
    GenerateChunk,
    GenerateRequest,
    LLMEngine,
)
from dynamo.common.backend.worker import WorkerConfig
from dynamo.common.constants import DisaggregationMode
from dynamo.llm import ModelInput

from dynamo.common.backend.publisher import (
    ComponentSnapshot,
    KvEventSource,
    PushSource,
)

from .args import DynamoArgs, parse_dynamo_args
from .disagg import pack_prefill_handoff, unpack_prefill_handoff
from .kv_publisher import KvEventForwarder
from .kv_transport import MegatronKvTransport, is_available as kv_transport_available
from .request_state import RequestState
from .tp_coordinator import MegatronMpCoordinator
from .sampling import to_megatron_sampling_params
from .step_driver import StepDriver

if TYPE_CHECKING:  # pragma: no cover
    from megatron.core.inference.engines import (
        DynamicInferenceEngine,  # type: ignore[import-not-found]
    )

logger = logging.getLogger(__name__)


def _initialize_megatron(megatron_argv: list[str]) -> "DynamicInferenceEngine":
    """Drive Megatron's argparse + init flow and return a ready engine.

    Imported lazily because Megatron pulls in CUDA, torch.distributed, and
    a fair amount of NumPy at module-import time — we don't want any of
    that loaded on a CPU-only test host.
    """
    # Megatron's parse_and_validate_args reads sys.argv directly. Stash
    # whatever was there (our Dynamo half) and put the megatron half in
    # place for the duration of the call.
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], *megatron_argv]
    try:
        from megatron.inference.utils import (  # type: ignore[import-not-found]
            add_inference_args,
            get_dynamic_inference_engine,
        )
        from megatron.training import initialize_megatron  # type: ignore[import-not-found]
        from megatron.training.arguments import (  # type: ignore[import-not-found]
            parse_and_validate_args,
        )

        parse_and_validate_args(
            extra_args_provider=add_inference_args,
            args_defaults={"no_load_rng": True, "no_load_optim": True},
        )
        initialize_megatron()
        return get_dynamic_inference_engine()
    finally:
        sys.argv = saved_argv


class MegatronEngine(LLMEngine):
    """Dynamo backend for Megatron-LM's :class:`DynamicInferenceEngine`."""

    def __init__(
        self,
        dynamo_args: DynamoArgs,
        megatron_argv: list[str],
        *,
        engine: Optional["DynamicInferenceEngine"] = None,
    ) -> None:
        self._dynamo_args = dynamo_args
        self._megatron_argv = megatron_argv
        # In production ``engine`` is built inside ``start()`` after the
        # event loop is up, but the unit tests inject a pre-built fake here.
        self._engine: Optional["DynamicInferenceEngine"] = engine
        self._driver: Optional[StepDriver] = None
        self._requests: dict[int, RequestState] = {}
        self._id_counter = itertools.count(1)
        self._tokenizer: Any = None
        # Active-context tracking so ``abort`` can find the right queue.
        self._context_to_request: dict[str, int] = {}
        # Optional KV-event forwarder (constructed in ``start`` when the
        # user passed ``--publish-kv-events``).
        self._kv_forwarder: Optional[KvEventForwarder] = None
        # Optional NIXL-backed KV transport (constructed in ``start``
        # when ``--kv-transport nixl`` is set and the engine is in a
        # disaggregated role).
        self._kv_transport: Optional[MegatronKvTransport] = None
        # Snapshot publisher handed back by the framework after
        # ``component_metrics_dp_ranks`` is consulted. Driven by the
        # background thread the StepDriver already runs.
        self._snapshot_publisher: Any = None
        self._snapshot_thread: Optional[Any] = None
        self._snapshot_stop = None  # type: ignore[assignment]

    # --- LLMEngine API ------------------------------------------------------

    @classmethod
    async def from_args(
        cls, argv: list[str] | None = None
    ) -> tuple["MegatronEngine", WorkerConfig]:
        dynamo_args, megatron_argv = parse_dynamo_args(argv)
        engine = cls(dynamo_args, megatron_argv)
        disagg_mode = {
            "agg": DisaggregationMode.AGGREGATED,
            "prefill": DisaggregationMode.PREFILL,
            "decode": DisaggregationMode.DECODE,
        }[dynamo_args.disaggregation_mode]
        worker_config = WorkerConfig(
            namespace=dynamo_args.namespace,
            component=dynamo_args.component,
            endpoint=dynamo_args.endpoint,
            model_name=dynamo_args.model,
            served_model_name=dynamo_args.served_model_name,
            model_input=ModelInput.Tokens,
            endpoint_types=dynamo_args.endpoint_types,
            discovery_backend=dynamo_args.discovery_backend,
            request_plane=dynamo_args.request_plane,
            event_plane=dynamo_args.event_plane,
            disaggregation_mode=disagg_mode,
            metrics_labels=[("model", dynamo_args.served_model_name)],
        )
        return engine, worker_config

    async def start(self, worker_id: int) -> EngineConfig:
        del worker_id  # not used today
        if self._engine is None:
            # initialize_megatron does heavy GPU work; run it in a thread to
            # keep the event loop responsive (Worker uses this rank for the
            # control plane too).
            loop = asyncio.get_running_loop()
            self._engine = await loop.run_in_executor(
                None, _initialize_megatron, self._megatron_argv
            )

        assert self._engine is not None
        self._tokenizer = self._engine.controller.tokenizer

        self._driver = StepDriver(self._engine, self._requests)
        self._driver.start_async()

        if self._dynamo_args.publish_kv_events:
            self._kv_forwarder = KvEventForwarder(
                self._engine,
                block_size_tokens=self._kv_block_size_tokens(),
            )
            self._kv_forwarder.install()

        if (
            self._dynamo_args.kv_transport == "nixl"
            and self._dynamo_args.disaggregation_mode in ("prefill", "decode")
        ):
            if not kv_transport_available():
                logger.warning(
                    "--kv-transport nixl requested but dynamo.nixl_connect is "
                    "not importable; falling back to tokens-only handoff"
                )
            else:
                coordinator = self._build_tp_coordinator()
                self._kv_transport = MegatronKvTransport(
                    self._engine, tp_coordinator=coordinator
                )
                await self._kv_transport.start()
                # The step driver ticks the coordinator each step on
                # every rank so cross-rank collectives stay in lockstep.
                if self._driver is not None and coordinator is not None:
                    self._driver.attach_tp_coordinator(coordinator)

        return EngineConfig(
            model=self._dynamo_args.model,
            served_model_name=self._dynamo_args.served_model_name,
            context_length=self._infer_context_length(),
            kv_cache_block_size=self._dynamo_args.kv_cache_block_size,
            total_kv_blocks=self._infer_total_kv_blocks(),
            max_num_seqs=self._dynamo_args.max_num_seqs,
            max_num_batched_tokens=self._dynamo_args.max_num_batched_tokens,
        )

    async def generate(
        self, request: GenerateRequest, context: Context
    ) -> AsyncGenerator[GenerateChunk, None]:
        assert self._engine is not None, "generate() called before start()"
        assert self._driver is not None

        mode = self._dynamo_args.disaggregation_mode
        decode_kv_handoff: Optional[dict[str, Any]] = None
        if mode == "decode":
            # Frontend's PrefillRouter must have forwarded a handoff. We
            # raise loudly if it didn't — silently accepting would mean
            # serving a request without its prefill.
            prefill_result = request.get("prefill_result")
            if not prefill_result:
                raise ValueError(
                    "decode worker received request with no prefill_result; "
                    "expected the frontend's PrefillRouter to forward "
                    "disaggregated_params from a prefill peer"
                )
            handoff = unpack_prefill_handoff(prefill_result)
            decode_kv_handoff = handoff.get("kv_transport")
            # Decode-side token reconstruction. When the kv_transport pull
            # succeeds the engine sees these tokens as already cached and
            # skips re-prefill; when it fails (or wasn't carried) the
            # engine re-prefills from scratch.
            request = dict(request)
            request["token_ids"] = list(handoff["prompt_token_ids"]) + list(
                handoff.get("generated_token_ids") or []
            )

        token_ids = list(request.get("token_ids") or [])
        prompt_len = len(token_ids)

        # Decode side: issue the RDMA reads BEFORE building sampling
        # params so the wire is busy while the CPU does the prep work.
        # We finalize (await + import) just before submitting.
        pending_pull = None
        if mode == "decode" and decode_kv_handoff and self._kv_transport is not None:
            try:
                pending_pull = await self._kv_transport.kickoff_decode_pull(
                    decode_kv_handoff
                )
            except Exception:
                logger.exception(
                    "MegatronKvTransport.kickoff_decode_pull raised; "
                    "falling back to local re-prefill"
                )
                pending_pull = None

        stop_conditions = dict(request.get("stop_conditions") or {})
        if mode == "prefill":
            # Prefill workers only need to populate the KV cache for the
            # prompt and produce one token; anything more is wasted compute
            # and would skew the prefill→decode contract.
            stop_conditions["max_tokens"] = 1

        sampling_params = to_megatron_sampling_params(
            request.get("sampling_options"),
            stop_conditions,
            request.get("output_options"),
            default_max_tokens=max(1, self._infer_context_length() - prompt_len),
            termination_id=self._termination_id(),
        )

        # Now await the pull we kicked off above and import.
        if pending_pull is not None:
            try:
                imported = await self._kv_transport.finalize_decode_pull(pending_pull)
            except Exception:
                logger.exception(
                    "MegatronKvTransport.finalize_decode_pull raised; "
                    "falling back to local re-prefill"
                )
                imported = None
            if imported is not None:
                # We don't drive Megatron's _find_kv_match_count by hand;
                # the registered block hashes do that for us. Log a hint
                # so operators can confirm the fast path is engaged.
                logger.info(
                    "decode worker imported %d KV blocks via NIXL",
                    len(imported.get("block_ids") or []),
                )

        request_id = next(self._id_counter)
        state = RequestState(queue=asyncio.Queue(), prompt_len=prompt_len)
        state.extra["token_ids_for_handoff"] = list(token_ids)
        state.extra["generated_token_ids"] = []
        self._requests[request_id] = state
        ctx_id: Optional[str] = None
        try:
            ctx_id = self._context_id(context)
            if ctx_id is not None:
                self._context_to_request[ctx_id] = request_id

            self._submit_request(request_id, token_ids, sampling_params)

            while True:
                chunk = await state.queue.get()
                if context.is_stopped():
                    yield self._cancelled_chunk(state)
                    return
                # Remember generated tokens so we can include them in the
                # prefill handoff payload.
                if chunk.get("token_ids"):
                    state.extra["generated_token_ids"].extend(chunk["token_ids"])
                if "finish_reason" in chunk and mode == "prefill":
                    chunk = dict(chunk)
                    kv_transport_meta: Optional[dict[str, Any]] = None
                    if self._kv_transport is not None:
                        try:
                            kv_transport_meta = (
                                await self._kv_transport.prepare_prefill_handoff(
                                    request_id
                                )
                            )
                        except Exception:
                            logger.exception(
                                "MegatronKvTransport.prepare_prefill_handoff raised; "
                                "decode peer will re-prefill locally"
                            )
                    chunk["disaggregated_params"] = pack_prefill_handoff(
                        prompt_token_ids=state.extra["token_ids_for_handoff"],
                        generated_token_ids=state.extra["generated_token_ids"],
                        block_hashes=None,
                        kv_transport=kv_transport_meta,
                    )
                yield chunk
                if "finish_reason" in chunk:
                    return
        finally:
            self._requests.pop(request_id, None)
            if ctx_id is not None:
                self._context_to_request.pop(ctx_id, None)
            if mode == "prefill" and self._kv_transport is not None:
                self._kv_transport.release_after_decode_completes(request_id)

    async def abort(self, context: Context) -> None:
        ctx_id = self._context_id(context)
        if ctx_id is None:
            return
        request_id = self._context_to_request.get(ctx_id)
        if request_id is None:
            return
        state = self._requests.get(request_id)
        if state is None:
            return
        # Megatron's DynamicInferenceEngine has no public per-request abort
        # hook yet — the controller stops the request only on EOS/stop-word/
        # max-tokens. Push a cancelled terminal so the generate() coroutine
        # exits immediately; the engine will continue producing tokens for
        # this slot until natural completion but we drop them.
        state.queue.put_nowait(self._cancelled_chunk(state))

    async def kv_event_sources(self) -> list[KvEventSource]:
        if self._kv_forwarder is None:
            return []
        # PushSource: framework hands a live KvEventPublisher to
        # ``on_ready`` once it has registered the worker. The forwarder
        # owns the publisher thereafter; we stop it in ``cleanup``.
        return [
            PushSource(
                on_ready=self._kv_forwarder.start_publisher_thread,
                dp_rank=0,
            )
        ]

    def component_metrics_dp_ranks(self) -> list[int]:
        # Single-rank-per-worker layout for now. Megatron multi-DP would
        # require enumerating ranks per pipeline stage; out of scope here.
        return [0]

    def attach_snapshot_publisher(self, publisher: Any) -> None:
        self._snapshot_publisher = publisher
        # Start a lightweight pusher thread that snapshots block usage
        # at ~10 Hz. The data feeds the router's load signal and the
        # ``dynamo_component_*`` Prometheus gauges.
        import threading

        self._snapshot_stop = threading.Event()
        thread = threading.Thread(
            target=self._snapshot_loop,
            name="megatron-snapshot",
            daemon=True,
        )
        self._snapshot_thread = thread
        thread.start()

    async def cleanup(self) -> None:
        if self._kv_transport is not None:
            try:
                await self._kv_transport.close()
            except Exception:
                logger.exception("Failed to close KV transport during cleanup")
            finally:
                self._kv_transport = None

        if self._kv_forwarder is not None:
            try:
                self._kv_forwarder.stop()
            finally:
                self._kv_forwarder = None

        if self._snapshot_stop is not None:
            self._snapshot_stop.set()
        if self._snapshot_thread is not None:
            self._snapshot_thread.join(timeout=1.0)
            self._snapshot_thread = None

        if self._driver is not None:
            try:
                await self._driver.stop()
            finally:
                self._driver = None

        engine = self._engine
        self._engine = None
        if engine is None:
            return

        try:
            import torch.distributed as dist  # type: ignore[import-not-found]

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            logger.exception("destroy_process_group failed during cleanup")

    # --- helpers ------------------------------------------------------------

    def _submit_request(
        self,
        request_id: int,
        token_ids: list[int],
        sampling_params: Any,
    ) -> None:
        assert self._engine is not None
        assert self._driver is not None
        # Megatron's add_request returns an asyncio.Future that resolves on
        # completion; we intentionally drop it because the StepDriver
        # streams chunks via the per-request asyncio.Queue.
        with self._driver.add_lock:
            self._engine.add_request(request_id, token_ids, sampling_params)

    def _cancelled_chunk(self, state: RequestState) -> dict[str, Any]:
        return {
            "token_ids": [],
            "index": 0,
            "finish_reason": "cancelled",
            "completion_usage": {
                "prompt_tokens": state.prompt_len,
                "completion_tokens": state.last_len,
                "total_tokens": state.prompt_len + state.last_len,
            },
        }

    def _context_id(self, context: Context) -> Optional[str]:
        try:
            cid = context.id()
        except Exception:
            return None
        if cid is None:
            return None
        return str(cid)

    def _termination_id(self) -> int:
        tokenizer = self._tokenizer
        for attr in ("eod", "eod_id", "eos_token_id", "eos_id"):
            value = getattr(tokenizer, attr, None)
            if value is not None:
                return int(value)
        # Fallback that matches the dynamic inference example: 0.
        return 0

    def _infer_context_length(self) -> int:
        engine = self._engine
        if engine is None:
            return 0
        context = getattr(engine, "context", None)
        if context is None:
            return 0
        return int(
            getattr(context, "max_sequence_length", None)
            or getattr(context, "max_tokens", 0)
            or 0
        )

    def _infer_total_kv_blocks(self) -> Optional[int]:
        engine = self._engine
        if engine is None:
            return None
        context = getattr(engine, "context", None)
        if context is None:
            return None
        allocator = getattr(context, "kv_block_allocator", None)
        if allocator is None:
            return None
        return int(getattr(allocator, "total_count", 0) or 0) or None

    def _build_tp_coordinator(self) -> Optional[MegatronMpCoordinator]:
        """Construct an MP coordinator from megatron.core.parallel_state.

        Returns ``None`` when Megatron isn't initialised (e.g. unit
        tests with a fake engine) — the transport then runs in pure
        single-rank mode.

        The coordinator spans the combined model-parallel group
        (``tp_size * pp_size`` ranks) so a single broadcast / gather
        round-trip covers both axes.
        """
        try:
            from megatron.core import parallel_state  # type: ignore[import-not-found]
            import torch.distributed as dist  # type: ignore[import-not-found]
        except Exception:
            return None
        try:
            if not parallel_state.model_parallel_is_initialized():
                return None
            tp_size = parallel_state.get_tensor_model_parallel_world_size()
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            pp_size = parallel_state.get_pipeline_model_parallel_world_size()
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            mp_group = parallel_state.get_model_parallel_group()
            mp_world_size = mp_group.size()
            mp_rank = dist.get_rank(group=mp_group) if dist.is_initialized() else 0
        except Exception:
            return None
        from .distributed import is_result_rank

        return MegatronMpCoordinator(
            mp_world_size=int(mp_world_size),
            mp_rank=int(mp_rank),
            is_result_rank=is_result_rank(),
            tp_world_size=int(tp_size),
            pp_world_size=int(pp_size),
            tp_rank=int(tp_rank),
            pp_rank=int(pp_rank),
        )

    def _kv_block_size_tokens(self) -> int:
        """Block size in tokens, as Megatron sees it.

        Falls back to the Dynamo-side CLI value if the engine doesn't
        carry one — they should agree, but the CLI default is harmless
        for fake engines in tests.
        """
        engine = self._engine
        if engine is not None:
            context = getattr(engine, "context", None)
            if context is not None:
                value = getattr(context, "block_size_tokens", None)
                if value:
                    return int(value)
        return int(self._dynamo_args.kv_cache_block_size)

    def _snapshot_loop(self) -> None:
        """Push a ``ComponentSnapshot`` at ~10 Hz so the router has fresh data.

        Reads block-usage counters off the allocator with no GPU work, so
        even a tight cadence stays cheap. Stops when ``_snapshot_stop`` is
        set (driven from :meth:`cleanup`).
        """
        import time

        stop = self._snapshot_stop
        publisher = self._snapshot_publisher
        if publisher is None or stop is None:  # pragma: no cover - defensive
            return
        period = 0.1  # 10 Hz; cheap because it's pure-Python ints
        while not stop.is_set():
            engine = self._engine
            if engine is None:
                time.sleep(period)
                continue
            context = getattr(engine, "context", None)
            allocator = getattr(context, "kv_block_allocator", None) if context else None
            if allocator is None:
                time.sleep(period)
                continue
            try:
                total = int(getattr(allocator, "total_count", 0) or 0)
                avail = int(getattr(allocator, "total_avail", total) or total)
                used = max(0, total - avail - 1)  # -1 for the dummy block
                usage = (used / total) if total > 0 else 0.0
                publisher.publish(
                    0,
                    ComponentSnapshot(
                        kv_used_blocks=used,
                        kv_total_blocks=total,
                        gpu_cache_usage=usage,
                        kv_cache_hit_rate=None,
                        dp_rank=0,
                    ),
                )
            except Exception:
                logger.exception("snapshot publish failed; continuing")
            stop.wait(period)
