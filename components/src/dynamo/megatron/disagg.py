# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron-specific disaggregation helpers.

Megatron-LM does not (yet) expose a public KV-blob transport between
workers — there is no NIXL connector, no paged-attention export. What it
*does* have is prefix caching keyed by block hashes: when two workers
share a model topology and the same prompt prefix, both will compute the
same block hashes, so the second worker's allocator can locate already
cached blocks and skip recomputation.

We use that to implement the Dynamo wire contract for disaggregated
prefill/decode honestly but partially:

* **Prefill worker.** Caps generation at one token, runs the engine
  normally, then emits a terminal chunk whose ``disaggregated_params``
  carries the prompt tokens and any block hashes Megatron computed on
  the prompt's behalf. No NIXL bootstrap address — there is no remote
  KV pull.

* **Decode worker.** Requires ``prefill_result.disaggregated_params``
  on the inbound request and uses the carried prompt tokens. The
  engine's prefix cache, warmed independently, may eliminate
  re-prefill work; if not the decode worker pays the prefill cost
  itself.

The format is forward-compatible: when Megatron grows real KV transport
(NIXL / RDMA), the prefill side will populate
``bootstrap_host``/``bootstrap_port`` and a transport handle, and the
decode side will consume them — without changing this module's call
sites.
"""

from __future__ import annotations

from typing import Any, Optional


PREFILL_PROTOCOL_VERSION = 1


def pack_prefill_handoff(
    *,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    block_hashes: Optional[list[int]] = None,
    kv_transport: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the ``disaggregated_params`` payload for a prefill terminal chunk.

    The decode worker reads this exact dict via
    ``request.prefill_result.disaggregated_params``.

    ``kv_transport`` carries the RDMA metadata produced by
    :class:`~dynamo.megatron.kv_transport.MegatronKvTransport`. When
    present, the decode worker can pull KV bytes from the prefill peer
    instead of recomputing prefill locally. When ``None`` the decode
    worker re-prefills from ``prompt_token_ids``.
    """
    handoff: dict[str, Any] = {
        "protocol": "megatron-prefix-cache",
        "version": PREFILL_PROTOCOL_VERSION,
        "prompt_token_ids": list(prompt_token_ids),
        "generated_token_ids": list(generated_token_ids),
        "block_hashes": list(block_hashes) if block_hashes else [],
    }
    if kv_transport is not None:
        handoff["kv_transport"] = kv_transport
    return handoff


def unpack_prefill_handoff(prefill_result: dict[str, Any]) -> dict[str, Any]:
    """Pull the handoff dict out of a decode-bound request.

    Raises ``ValueError`` if the payload is missing or carries an
    unrecognised protocol — refusing to silently accept stale data the
    decode engine can't act on.
    """
    params = prefill_result.get("disaggregated_params") if prefill_result else None
    if not params:
        raise ValueError(
            "decode worker received a prefill_result with no disaggregated_params"
        )
    protocol = params.get("protocol")
    if protocol != "megatron-prefix-cache":
        raise ValueError(
            f"decode worker received prefill handoff with unknown protocol {protocol!r}; "
            "expected 'megatron-prefix-cache'"
        )
    version = params.get("version")
    if version != PREFILL_PROTOCOL_VERSION:
        raise ValueError(
            f"prefill handoff version mismatch: got {version}, "
            f"expected {PREFILL_PROTOCOL_VERSION}"
        )
    return params
