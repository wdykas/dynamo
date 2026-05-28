# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background driver that pumps ``DynamicInferenceEngine.step_modern()``.

Megatron's :class:`DynamicInferenceEngine` exposes a future-per-request that
resolves only at completion — Dynamo's :meth:`LLMEngine.generate` needs a
per-token async stream. ``StepDriver`` bridges the two:

* runs a single loop that calls ``engine.step_modern()`` in lockstep across
  ranks,
* on the result rank, diffs each active request's ``generated_tokens``
  against the previously emitted length and pushes a new
  ``GenerateChunk``-shaped dict onto that request's :class:`asyncio.Queue`,
* on non-result ranks (which do not host Dynamo endpoints) it just keeps
  the collective ticking until rank 0 broadcasts a shutdown flag.

Concurrency model:

* The result-rank driver runs as an asyncio task on the Dynamo event loop.
  Each step call is dispatched to a thread executor (``step_modern`` is a
  blocking GPU/collective call) so other coroutines can keep accepting
  requests while the GPU is busy.
* The non-result-rank driver runs synchronously in the main thread of
  ``unified_main`` — there is no asyncio loop and no Dynamo Worker on
  those ranks.

Concurrent ``add_request`` from generate() coroutines and ``step_modern``
on the executor thread is protected by a ``threading.Lock``: adds are
serialized with steps. Megatron's ``add_request`` itself is fast (no
forward pass) so the lock is rarely contended.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import TYPE_CHECKING, Any, Optional

from .distributed import broadcast_shutdown_flag, is_result_rank
from .request_state import RequestState
from .sampling import derive_finish_reason

if TYPE_CHECKING:  # pragma: no cover
    from megatron.core.inference.engines import (
        DynamicInferenceEngine,  # type: ignore[import-not-found]
    )

logger = logging.getLogger(__name__)


class StepDriver:
    """Drive ``engine.step_modern()`` and stream chunks into per-request queues.

    Owned by :class:`~dynamo.megatron.llm_engine.MegatronEngine`. The engine
    constructs one ``StepDriver`` in ``start()`` and signals it to stop in
    ``cleanup()``.
    """

    # Idle pause when there are no in-flight requests. Long enough to not
    # hot-spin the CPU; short enough that a freshly submitted request hits
    # the next step promptly.
    _IDLE_SLEEP_SECONDS = 0.005

    def __init__(
        self,
        engine: "DynamicInferenceEngine",
        requests: dict[int, RequestState],
        *,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        add_lock: Optional[threading.Lock] = None,
    ) -> None:
        self._engine = engine
        self._requests = requests
        self._loop = loop
        self._add_lock = add_lock or threading.Lock()
        self._stop = threading.Event()
        self._async_task: Optional[asyncio.Task] = None
        self._sync_thread: Optional[threading.Thread] = None
        # Optional TP coordinator. When attached, it gets ticked once
        # per step so the result rank can broadcast pending KV-transport
        # operations to its TP peers in lockstep with the forward pass.
        self._tp_coordinator: Any = None

    def attach_tp_coordinator(self, coordinator: Any) -> None:
        """Wire a :class:`MegatronTpCoordinator` to be ticked each step.

        Idempotent — replacing the coordinator is allowed and useful
        when the transport is rebuilt across reconnects.
        """
        self._tp_coordinator = coordinator

    # --- public API ---------------------------------------------------------

    @property
    def add_lock(self) -> threading.Lock:
        """Shared lock callers must hold while invoking ``engine.add_request``."""
        return self._add_lock

    def start_async(self) -> None:
        """Schedule ``_run_async`` on the current event loop. Result rank only."""
        if self._async_task is not None:
            return
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        self._async_task = self._loop.create_task(self._run_async())

    def run_sync_until_shutdown(self) -> None:
        """Drive ``step_modern`` synchronously until rank 0 broadcasts stop.

        Used by non-result ranks (and as a fallback in CPU tests).
        """
        while True:
            stop = broadcast_shutdown_flag(self._stop.is_set())
            if stop:
                return
            # Non-result ranks tick the coordinator too so they
            # participate in any cross-TP collective the result rank
            # initiates this step.
            if self._tp_coordinator is not None:
                try:
                    self._tp_coordinator.tick()
                except Exception:
                    logger.exception("TP coordinator tick raised on worker rank")
            if not self._engine.has_unfinished_requests():
                # Nothing to do this tick; sleep a hair so we don't peg a core.
                # Note: collective ranks must still call broadcast on every
                # tick so rank 0 controls the cadence.
                import time

                time.sleep(self._IDLE_SLEEP_SECONDS)
                continue
            with self._add_lock:
                try:
                    self._engine.step_modern()
                except Exception:  # pragma: no cover - defensive
                    logger.exception("step_modern() failed on non-result rank")
                    return

    async def stop(self) -> None:
        """Ask the driver loop to exit and wait for it to finish."""
        self._stop.set()
        if self._async_task is not None:
            try:
                await self._async_task
            except asyncio.CancelledError:
                pass
            finally:
                self._async_task = None

    # --- internal -----------------------------------------------------------

    async def _run_async(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            # Broadcast the stop flag at the top of every step so non-result
            # ranks stay in lockstep and observe shutdown promptly.
            broadcast_shutdown_flag(False)

            # Drive the TP coordinator if one is attached. This runs
            # on every rank in lockstep so per-request KV exports /
            # imports can fan out across TP without an extra dedicated
            # thread.
            if self._tp_coordinator is not None:
                try:
                    self._tp_coordinator.tick()
                except Exception:
                    logger.exception("TP coordinator tick raised; continuing")

            if not self._engine.has_unfinished_requests():
                await asyncio.sleep(self._IDLE_SLEEP_SECONDS)
                continue

            try:
                step_result = await loop.run_in_executor(None, self._step_locked)
            except Exception:
                logger.exception("step_modern() raised; failing all in-flight requests")
                self._fail_all_in_flight()
                return

            if step_result is None:
                # Engine was suspended (e.g. paused via control path); skip.
                continue

            self._emit_chunks(step_result)

        # Final broadcast tells the other ranks to stop too.
        broadcast_shutdown_flag(True)

    def _step_locked(self) -> Optional[dict[str, Any]]:
        """Call ``step_modern`` while holding the add lock.

        Returns ``None`` when the engine is suspended (caller continues).
        """
        from megatron.core.inference.engines.dynamic_engine import (  # type: ignore[import-not-found]
            EngineSuspendedError,
        )

        with self._add_lock:
            try:
                return self._engine.step_modern()
            except EngineSuspendedError:
                return None

    # --- chunk emission -----------------------------------------------------

    def _emit_chunks(self, step_result: dict[str, Any]) -> None:
        active_ids = step_result.get("active_request_ids") or []
        finished_records = step_result.get("finished_request_records") or []

        for request_id in active_ids:
            state = self._requests.get(request_id)
            if state is None:
                continue
            current = self._current_generated_tokens(request_id)
            if current is None:
                continue
            self._push_delta(state, current, terminal=False)

        for record in finished_records:
            try:
                merged = record.merge()
            except Exception:  # pragma: no cover - defensive
                logger.exception("Failed to merge finished record; skipping")
                continue
            request_id = merged.request_id
            state = self._requests.get(request_id)
            if state is None:
                continue
            tokens = list(merged.generated_tokens or [])
            self._push_terminal(state, tokens, merged.sampling_params)

    def _current_generated_tokens(self, request_id: int) -> Optional[list[int]]:
        """Return the in-flight ``generated_tokens`` list for ``request_id``.

        Returns ``None`` if the engine no longer tracks the request (it may
        have just finished and been popped — the finished record path will
        emit the terminal chunk).
        """
        try:
            record = self._engine.requests[request_id].record
        except (KeyError, AttributeError):
            return None
        try:
            current = record[-1].generated_tokens
        except Exception:
            return None
        if current is None:
            return []
        # Megatron exposes generated_tokens as a list[int] on the in-flight
        # request. Defensively coerce a tensor → list if a future refactor
        # changes the type.
        try:
            return list(current)
        except TypeError:
            return [int(current)]

    def _push_delta(
        self, state: RequestState, current_tokens: list[int], *, terminal: bool
    ) -> None:
        if state.last_len >= len(current_tokens):
            return
        delta = current_tokens[state.last_len :]
        state.last_len = len(current_tokens)
        chunk: dict[str, Any] = {"token_ids": list(map(int, delta)), "index": 0}
        if terminal:
            chunk["finish_reason"] = "stop"
            chunk["completion_usage"] = {
                "prompt_tokens": state.prompt_len,
                "completion_tokens": state.last_len,
                "total_tokens": state.prompt_len + state.last_len,
            }
        self._enqueue(state.queue, chunk)

    def _push_terminal(
        self,
        state: RequestState,
        full_tokens: list[int],
        sampling_params: Any,
    ) -> None:
        if state.last_len < len(full_tokens):
            delta = full_tokens[state.last_len :]
        else:
            delta = []
        state.last_len = len(full_tokens)
        num_requested = int(getattr(sampling_params, "num_tokens_to_generate", 0) or 0)
        finish_reason = derive_finish_reason(
            generated_token_count=state.last_len,
            num_tokens_to_generate=num_requested or state.last_len,
        )
        chunk = {
            "token_ids": list(map(int, delta)),
            "index": 0,
            "finish_reason": finish_reason,
            "completion_usage": {
                "prompt_tokens": state.prompt_len,
                "completion_tokens": state.last_len,
                "total_tokens": state.prompt_len + state.last_len,
            },
        }
        self._enqueue(state.queue, chunk)

    def _enqueue(self, queue: asyncio.Queue, chunk: dict[str, Any]) -> None:
        """Schedule ``queue.put_nowait`` on the owning event loop thread."""
        loop = self._loop or asyncio.get_event_loop()
        loop.call_soon_threadsafe(queue.put_nowait, chunk)

    def _fail_all_in_flight(self) -> None:
        """On a fatal step error, emit a terminal error chunk to every consumer."""
        for state in list(self._requests.values()):
            chunk = {
                "token_ids": [],
                "index": 0,
                "finish_reason": "error",
                "completion_usage": {
                    "prompt_tokens": state.prompt_len,
                    "completion_tokens": state.last_len,
                    "total_tokens": state.prompt_len + state.last_len,
                },
            }
            self._enqueue(state.queue, chunk)
