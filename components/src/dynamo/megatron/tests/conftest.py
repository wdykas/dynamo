# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures for the Megatron backend tests.

These tests run on a CPU host with no Megatron-LM install, no CUDA, and no
Dynamo Rust bindings. We pre-populate ``sys.modules`` with lightweight
stand-ins for every module the backend imports so the integration code
paths can be exercised end-to-end without building Rust or installing the
upstream stack.
"""

from __future__ import annotations

import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncGenerator, List, Optional


# ---------------------------------------------------------------------------
# Fake Megatron-LM symbols our code lazy-imports.
# ---------------------------------------------------------------------------


@dataclass
class _FakeSamplingParams:
    """Mirror of ``megatron.core.inference.sampling_params.SamplingParams``."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    num_tokens_to_generate: Optional[int] = None
    termination_id: Optional[int] = None
    stop_words: Optional[List[str]] = None
    return_log_probs: bool = False
    skip_prompt_log_probs: bool = False
    add_BOS: bool = False
    return_segments: bool = False
    top_n_logprobs: int = 0
    return_prompt_top_n_logprobs: bool = False
    num_tokens_total: Optional[int] = None
    detokenize_stop_sequence: bool = False


class _FakeEngineSuspendedError(Exception):
    pass


def _install_fake_megatron() -> None:
    for name in (
        "megatron",
        "megatron.core",
        "megatron.core.inference",
        "megatron.core.inference.sampling_params",
        "megatron.core.inference.engines",
        "megatron.core.inference.engines.dynamic_engine",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))

    sys.modules[
        "megatron.core.inference.sampling_params"
    ].SamplingParams = _FakeSamplingParams
    sys.modules[
        "megatron.core.inference.engines.dynamic_engine"
    ].EngineSuspendedError = _FakeEngineSuspendedError


# ---------------------------------------------------------------------------
# Fake Dynamo runtime modules. We replace the real ``dynamo.common.backend.*``
# and ``dynamo.llm`` / ``dynamo._core`` imports with the minimal surface our
# code touches — the production modules require the Rust bindings, which
# aren't built on a CPU-only CI host.
# ---------------------------------------------------------------------------


class _FakeContext:
    def id(self) -> str:  # pragma: no cover
        return ""

    def is_stopped(self) -> bool:  # pragma: no cover
        return False


class _FakeModelInput(Enum):
    Text = "text"
    Tokens = "tokens"


class _FakeDisaggregationMode(Enum):
    AGGREGATED = "agg"
    PREFILL = "prefill"
    DECODE = "decode"
    ENCODE = "encode"


@dataclass
class _FakeEngineConfig:
    model: str
    served_model_name: Optional[str] = None
    context_length: Optional[int] = None
    kv_cache_block_size: Optional[int] = None
    total_kv_blocks: Optional[int] = None
    max_num_seqs: Optional[int] = None
    max_num_batched_tokens: Optional[int] = None
    data_parallel_size: Optional[int] = None
    data_parallel_start_rank: Optional[int] = None
    bootstrap_host: Optional[str] = None
    bootstrap_port: Optional[int] = None
    runtime_data: Optional[dict] = None


@dataclass
class _FakeWorkerConfig:
    namespace: str
    component: str = "backend"
    endpoint: str = "generate"
    model_name: str = ""
    served_model_name: Optional[str] = None
    model_input: Any = None
    endpoint_types: str = "chat,completions"
    discovery_backend: str = "etcd"
    request_plane: str = "tcp"
    event_plane: Optional[str] = None
    disaggregation_mode: Any = None
    metrics_labels: list = field(default_factory=list)


class _FakeLLMEngine(ABC):
    @classmethod
    @abstractmethod
    async def from_args(cls, argv=None):
        ...

    @abstractmethod
    async def start(self, worker_id: int):
        ...

    @abstractmethod
    async def generate(
        self, request: dict, context: _FakeContext
    ) -> AsyncGenerator[dict, None]:
        ...
        yield  # type: ignore[misc]

    async def abort(self, context: _FakeContext) -> None:
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        ...


def _install_fake_dynamo_runtime() -> None:
    # dynamo._core
    core_pkg = types.ModuleType("dynamo._core")
    core_pkg.Context = _FakeContext
    backend_subpkg = types.ModuleType("dynamo._core.backend")
    backend_subpkg.EngineMetrics = object
    core_pkg.backend = backend_subpkg
    sys.modules["dynamo._core"] = core_pkg
    sys.modules["dynamo._core.backend"] = backend_subpkg

    # dynamo.llm
    llm_pkg = types.ModuleType("dynamo.llm")
    llm_pkg.ModelInput = _FakeModelInput
    llm_pkg.ModelType = _FakeModelInput
    llm_pkg.KvEventPublisher = object
    sys.modules["dynamo.llm"] = llm_pkg

    # dynamo.common — minimal package shell (we shadow the real one to keep
    # the import chain from pulling in pydantic / prometheus / Rust bindings).
    common_pkg = types.ModuleType("dynamo.common")
    common_pkg.__path__ = []  # mark as package
    sys.modules["dynamo.common"] = common_pkg

    constants_mod = types.ModuleType("dynamo.common.constants")
    constants_mod.DisaggregationMode = _FakeDisaggregationMode
    sys.modules["dynamo.common.constants"] = constants_mod

    backend_pkg = types.ModuleType("dynamo.common.backend")
    backend_pkg.__path__ = []
    sys.modules["dynamo.common.backend"] = backend_pkg

    engine_mod = types.ModuleType("dynamo.common.backend.engine")
    engine_mod.LLMEngine = _FakeLLMEngine
    engine_mod.EngineConfig = _FakeEngineConfig
    engine_mod.GenerateChunk = dict
    engine_mod.GenerateRequest = dict
    sys.modules["dynamo.common.backend.engine"] = engine_mod

    worker_mod = types.ModuleType("dynamo.common.backend.worker")
    worker_mod.WorkerConfig = _FakeWorkerConfig
    sys.modules["dynamo.common.backend.worker"] = worker_mod

    run_mod = types.ModuleType("dynamo.common.backend.run")

    def _run(engine_cls, argv=None):  # pragma: no cover - not exercised in unit tests
        raise NotImplementedError("dynamo.common.backend.run.run not stubbed in tests")

    run_mod.run = _run
    sys.modules["dynamo.common.backend.run"] = run_mod

    publisher_mod = types.ModuleType("dynamo.common.backend.publisher")

    @dataclass(frozen=True)
    class _PushSource:
        on_ready: Any
        dp_rank: int = 0

    @dataclass(frozen=True)
    class _ZmqSource:
        endpoint: str
        topic: str = ""
        dp_rank: int = 0

    @dataclass
    class _ComponentSnapshot:
        kv_used_blocks: int
        kv_total_blocks: int
        gpu_cache_usage: float
        dp_rank: int
        kv_cache_hit_rate: Optional[float] = None

    publisher_mod.PushSource = _PushSource
    publisher_mod.ZmqSource = _ZmqSource
    publisher_mod.ComponentSnapshot = _ComponentSnapshot
    publisher_mod.KvEventSource = Any  # type alias placeholder
    sys.modules["dynamo.common.backend.publisher"] = publisher_mod


def _install_fake_nixl_connect() -> None:
    """Stub ``dynamo.nixl_connect`` for tests that don't have NIXL or torch.

    The KV transport opens NIXL by name; we replace the module with a
    pure-Python double that captures the descriptors prefill registers
    and the read operations decode triggers. The test harness then
    "delivers" the data by copying it directly from the prefill staging
    tensor to the decode staging tensor, simulating an RDMA pull.
    """
    pkg = types.ModuleType("dynamo.nixl_connect")

    class _FakeDescriptor:
        def __init__(self, data: Any) -> None:
            self.data = data

    class _FakeReadableOperation:
        _registry: dict = {}

        def __init__(self, descriptor: Any) -> None:
            self.descriptor = descriptor
            self.cancelled = False
            self._key = f"readable-{id(self)}"
            _FakeReadableOperation._registry[self._key] = self

        def metadata(self) -> Any:
            # Minimal stand-in for RdmaMetadata. We carry just enough to
            # let the decode side look up the original descriptor.
            class _RdmaMeta:
                def __init__(self, key: str) -> None:
                    self.key = key
                    self.operation_kind = 0  # READ

                def model_dump_json(self) -> str:
                    import json

                    return json.dumps({"key": self.key})

                @classmethod
                def model_validate_json(cls, raw: str) -> "_RdmaMeta":
                    import json

                    obj = json.loads(raw)
                    return cls(obj["key"])

            return _RdmaMeta(self._key)

        def cancel(self) -> None:
            self.cancelled = True

    class _FakeReadOperation:
        def __init__(self, remote_meta: Any, local_descriptor: Any) -> None:
            self.remote_meta = remote_meta
            self.local_descriptor = local_descriptor

        async def wait_for_completion(self) -> None:
            # Simulate RDMA by copying remote → local in-place.
            remote_op = _FakeReadableOperation._registry.get(self.remote_meta.key)
            if remote_op is None:
                raise RuntimeError("fake NIXL: unknown remote operation")
            src = remote_op.descriptor.data
            dst = self.local_descriptor.data
            # Both are torch tensors in the real flow; the fake context
            # in our tests uses list-of-list payloads so we copy by
            # assignment.
            try:
                dst.copy_(src)
            except AttributeError:
                # list-style fallback for tests with plain Python data.
                for i in range(len(src)):
                    dst[i] = src[i]

    class _FakeConnector:
        def __init__(self, worker_id: Any = None) -> None:
            self.worker_id = worker_id

        async def create_readable(self, descriptor: Any) -> Any:
            return _FakeReadableOperation(descriptor)

        async def begin_read(self, remote_meta: Any, local_desc: Any) -> Any:
            return _FakeReadOperation(remote_meta, local_desc)

    pkg.Connector = _FakeConnector
    pkg.Descriptor = _FakeDescriptor
    pkg.ReadableOperation = _FakeReadableOperation

    # The real module exposes a Pydantic RdmaMetadata; our metadata
    # objects above ship their own ``model_dump_json``/``model_validate_json``,
    # so we just hand the class back as the importable name.
    class _RdmaMetadata:
        @classmethod
        def model_validate_json(cls, raw: str) -> Any:
            return _FakeReadableOperation(_FakeDescriptor(None)).metadata().__class__.model_validate_json(raw)

    pkg.RdmaMetadata = _RdmaMetadata
    sys.modules["dynamo.nixl_connect"] = pkg


_install_fake_megatron()
_install_fake_dynamo_runtime()
_install_fake_nixl_connect()


# Pre-warm so any import-time error surfaces during collection.
import dynamo.megatron  # noqa: E402,F401
