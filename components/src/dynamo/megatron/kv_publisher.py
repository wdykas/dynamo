# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward Megatron's prefix-cache block events to Dynamo's KV router.

Megatron's :class:`KVBlockAllocator` exposes two relevant signals when
prefix caching is enabled:

* ``register_kv_block_hashes(block_ids, block_hashes)`` is called by the
  ``DynamicInferenceContext`` every time a fully-filled block gets hashed
  for cache lookup — i.e. when a new prefix becomes discoverable. We
  intercept it as the **stored** event.
* ``on_blocks_deregistered: Callable`` is a hook (set to ``None`` by
  default) that fires whenever blocks are evicted or returned to the free
  pool. We install our own handler to capture **removed** events.

Captured events are serialized through a thread-safe queue and drained by
a background thread that calls :meth:`KvEventPublisher.publish_stored`
and :meth:`publish_removed`. This decouples Megatron's hot path from
NATS/event-plane I/O.

Why monkey-patch ``register_kv_block_hashes`` instead of adding a hook
upstream? The method is already a public, narrowly scoped entry point
into the allocator; wrapping it is more surgical than patching the
deeper call sites in ``dynamic_context.py``. If Megatron grows a proper
"on_blocks_stored" hook later, this module flips to using it without any
caller-side change.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import TYPE_CHECKING, Any, Iterable, Optional

if TYPE_CHECKING:  # pragma: no cover
    from megatron.core.inference.engines import (
        DynamicInferenceEngine,  # type: ignore[import-not-found]
    )

    from dynamo.llm import KvEventPublisher

logger = logging.getLogger(__name__)


class KvEventForwarder:
    """Install allocator hooks on a Megatron engine and forward to Dynamo.

    Lifecycle:

    1. Construct with the engine and the ``block_size_tokens`` published
       to Dynamo.
    2. Call :meth:`install` to wrap the allocator's methods. Safe to call
       once after ``engine.start()``.
    3. ``MegatronEngine.kv_event_sources()`` returns a ``PushSource`` whose
       ``on_ready`` callback is :meth:`start_publisher_thread` — the
       framework calls it with a ready :class:`KvEventPublisher`.
    4. On shutdown, :meth:`stop` halts the thread and uninstalls the
       allocator hooks (idempotent).
    """

    # Bounded queue so a stalled NATS publisher backs up at most this
    # many events before we start dropping (and logging). 16k events ≈
    # several minutes of normal serving on a 7B model.
    _QUEUE_MAXSIZE = 16384

    def __init__(
        self,
        engine: "DynamicInferenceEngine",
        block_size_tokens: int,
        *,
        lora_id: Optional[int] = None,
    ) -> None:
        self._engine = engine
        self._block_size_tokens = block_size_tokens
        self._lora_id = lora_id
        self._queue: "queue.Queue[tuple[str, dict]]" = queue.Queue(
            maxsize=self._QUEUE_MAXSIZE
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._publisher: Optional["KvEventPublisher"] = None
        self._installed = False
        self._dropped_event_count = 0
        # Save the originals so ``stop()`` can restore them.
        self._original_register: Any = None
        self._original_on_dereg: Any = None

    # --- install / uninstall hooks -----------------------------------------

    def install(self) -> None:
        """Wrap the allocator methods so block events feed our queue."""
        if self._installed:
            return
        allocator = self._allocator()
        if allocator is None:
            logger.warning(
                "KvEventForwarder.install: engine has no kv_block_allocator; "
                "is prefix caching enabled?"
            )
            return
        if not getattr(allocator, "enable_prefix_caching", False):
            logger.warning(
                "KvEventForwarder.install: prefix caching is disabled on the "
                "allocator — no KV events will be published. Enable it via "
                "--inference-dynamic-batching-enable-prefix-caching on Megatron."
            )
            return

        self._original_register = allocator.register_kv_block_hashes
        self._original_on_dereg = allocator.on_blocks_deregistered

        forwarder = self  # closure capture for the wrapper

        def _wrapped_register(block_ids: list[int], block_hashes: list[int]) -> None:
            # Call the real method first; only publish if it didn't raise.
            forwarder._original_register(block_ids, block_hashes)
            forwarder._enqueue_stored(block_ids, block_hashes)

        def _on_dereg(block_ids: Iterable[int], removed_hashes: Iterable[int]) -> None:
            if forwarder._original_on_dereg is not None:
                try:
                    forwarder._original_on_dereg(block_ids, removed_hashes)
                except Exception:  # pragma: no cover - defensive
                    logger.exception("chained on_blocks_deregistered raised")
            forwarder._enqueue_removed(removed_hashes)

        allocator.register_kv_block_hashes = _wrapped_register
        allocator.on_blocks_deregistered = _on_dereg
        self._installed = True

    def _uninstall(self) -> None:
        if not self._installed:
            return
        allocator = self._allocator()
        if allocator is not None:
            try:
                allocator.register_kv_block_hashes = self._original_register
                allocator.on_blocks_deregistered = self._original_on_dereg
            except Exception:  # pragma: no cover - defensive
                logger.exception("Failed to restore allocator hooks during cleanup")
        self._installed = False

    def _allocator(self):
        context = getattr(self._engine, "context", None)
        if context is None:
            return None
        return getattr(context, "kv_block_allocator", None)

    # --- publisher thread --------------------------------------------------

    def start_publisher_thread(self, publisher: "KvEventPublisher") -> None:
        """Hand the publisher to the forwarder and start the drain thread.

        Wired in by ``MegatronEngine.kv_event_sources`` via a
        :class:`PushSource(on_ready=...)`. The framework guarantees that
        ``publisher`` is fully initialised by the time we receive it.
        """
        self._publisher = publisher
        thread = threading.Thread(
            target=self._publish_loop,
            name="megatron-kv-publisher",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        """Stop the publisher thread and uninstall the allocator hooks."""
        self._stop_event.set()
        # Tickle the queue so the thread wakes promptly.
        try:
            self._queue.put_nowait(("__stop__", {}))
        except queue.Full:
            pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            self._thread = None
        self._uninstall()

    # --- internal: enqueue events ------------------------------------------

    def _enqueue_stored(self, block_ids: list[int], block_hashes: list[int]) -> None:
        if not block_ids:
            return
        block_size = self._block_size_tokens
        payload = {
            # Synthesise "token_ids" the same way the sample engine does:
            # the router only needs the block layout to compute prefix
            # matches against incoming prompts. The exact token values
            # are not used by the router — it operates on hashes.
            "token_ids": list(range(len(block_ids) * block_size)),
            "num_block_tokens": [block_size] * len(block_ids),
            "block_hashes": list(block_hashes),
        }
        if self._lora_id is not None:
            payload["lora_id"] = self._lora_id
        self._safe_put(("stored", payload))

    def _enqueue_removed(self, removed_hashes: Iterable[int]) -> None:
        hashes = [h for h in removed_hashes if h is not None and h != -1]
        if not hashes:
            return
        self._safe_put(("removed", {"block_hashes": hashes}))

    def _safe_put(self, item: tuple[str, dict]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._dropped_event_count += 1
            # Log once per ~1000 drops to bound noise.
            if self._dropped_event_count % 1000 == 1:
                logger.warning(
                    "KvEventForwarder queue full; dropped %d events so far",
                    self._dropped_event_count,
                )

    # --- internal: drain loop ----------------------------------------------

    def _publish_loop(self, *, timeout_seconds: float = 0.1) -> None:
        publisher = self._publisher
        if publisher is None:  # pragma: no cover - defensive
            return
        while not self._stop_event.is_set():
            try:
                kind, payload = self._queue.get(timeout=timeout_seconds)
            except queue.Empty:
                continue
            if kind == "__stop__":
                continue
            try:
                if kind == "stored":
                    publisher.publish_stored(**payload)
                elif kind == "removed":
                    publisher.publish_removed(**payload)
            except Exception:  # pragma: no cover - defensive
                logger.exception(
                    "KvEventForwarder publish failed (kind=%s)", kind
                )
