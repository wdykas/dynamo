# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate Dynamo's :class:`GenerateRequest` fields into Megatron
:class:`SamplingParams`, and derive a Dynamo finish reason from the engine
output.

Dynamo's preprocessor splits sampling controls across three top-level keys
on the request: ``sampling_options`` (temperature/top_k/top_p), ``stop_conditions``
(max_tokens, stop strings), and ``output_options`` (logprobs flags). The
keys may be absent or partial; defaults follow Megatron's own defaults from
``megatron.core.inference.sampling_params.SamplingParams``.
"""

from __future__ import annotations

from typing import Any, Optional


def _coerce_stop_words(stop: Any) -> Optional[list[str]]:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, (list, tuple)):
        words = [s for s in stop if isinstance(s, str) and s]
        return words or None
    return None


def to_megatron_sampling_params(
    sampling_options: Optional[dict[str, Any]],
    stop_conditions: Optional[dict[str, Any]],
    output_options: Optional[dict[str, Any]] = None,
    *,
    default_max_tokens: int,
    termination_id: int,
):
    """Build a :class:`SamplingParams` from the three Dynamo option dicts.

    ``default_max_tokens`` is what we fall back to when the client does not
    set ``stop_conditions.max_tokens`` — pass the engine's
    ``inference_config.max_sequence_length`` minus the prompt length, or a
    conservative cap.

    ``termination_id`` should come from the tokenizer (``tokenizer.eod``).
    Imported lazily so this module is importable on a machine without
    Megatron installed (the unit tests do exactly that).
    """
    from megatron.core.inference.sampling_params import (  # type: ignore[import-not-found]
        SamplingParams,
    )

    sampling_options = sampling_options or {}
    stop_conditions = stop_conditions or {}
    output_options = output_options or {}

    temperature = float(sampling_options.get("temperature", 1.0))
    # OpenAI semantics: temperature=0 means greedy. Megatron uses
    # ``top_k=1`` for greedy and treats ``temperature=0`` as a divide-by-zero
    # hazard, so normalise here.
    top_k = int(sampling_options.get("top_k") or 0)
    top_p = float(sampling_options.get("top_p") or 0.0)
    if temperature == 0.0:
        temperature = 1.0
        top_k = 1
        top_p = 0.0

    max_tokens = stop_conditions.get("max_tokens")
    num_tokens_to_generate = int(max_tokens) if max_tokens else int(default_max_tokens)

    stop_words = _coerce_stop_words(stop_conditions.get("stop"))

    return_log_probs = bool(output_options.get("return_logprobs", False))

    return SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_tokens_to_generate=num_tokens_to_generate,
        termination_id=termination_id,
        stop_words=stop_words,
        return_log_probs=return_log_probs,
        skip_prompt_log_probs=True,
        add_BOS=False,
    )


def derive_finish_reason(
    *,
    generated_token_count: int,
    num_tokens_to_generate: int,
    cancelled: bool = False,
) -> str:
    """Map Megatron completion state to a Dynamo finish_reason string.

    Megatron's :class:`DynamicInferenceRequest` exits the engine either
    because it produced ``num_tokens_to_generate`` tokens, because it hit
    the termination id / a stop word, or because we aborted it. We don't
    have a dedicated EOS flag on the request, but we can disambiguate
    "length" from "stop" by comparing the produced count against the
    requested budget.
    """
    if cancelled:
        return "cancelled"
    if generated_token_count >= num_tokens_to_generate:
        return "length"
    return "stop"
