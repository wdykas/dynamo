# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dynamo.megatron.sampling import derive_finish_reason, to_megatron_sampling_params


def test_defaults_when_options_absent():
    sp = to_megatron_sampling_params(
        None,
        None,
        None,
        default_max_tokens=128,
        termination_id=2,
    )
    assert sp.temperature == 1.0
    assert sp.top_k == 0
    assert sp.top_p == 0.0
    assert sp.num_tokens_to_generate == 128
    assert sp.termination_id == 2
    assert sp.stop_words is None
    assert sp.return_log_probs is False
    assert sp.add_BOS is False
    assert sp.skip_prompt_log_probs is True


def test_max_tokens_pulled_from_stop_conditions():
    sp = to_megatron_sampling_params(
        {},
        {"max_tokens": 32},
        {},
        default_max_tokens=128,
        termination_id=2,
    )
    assert sp.num_tokens_to_generate == 32


def test_temperature_zero_becomes_greedy_top_k1():
    sp = to_megatron_sampling_params(
        {"temperature": 0.0, "top_p": 0.9, "top_k": 50},
        {},
        {},
        default_max_tokens=64,
        termination_id=2,
    )
    assert sp.temperature == 1.0
    assert sp.top_k == 1
    assert sp.top_p == 0.0


def test_stop_strings_normalised():
    sp = to_megatron_sampling_params(
        {},
        {"stop": "END"},
        {},
        default_max_tokens=64,
        termination_id=2,
    )
    assert sp.stop_words == ["END"]

    sp = to_megatron_sampling_params(
        {},
        {"stop": ["END", "", "###"]},
        {},
        default_max_tokens=64,
        termination_id=2,
    )
    assert sp.stop_words == ["END", "###"]

    sp = to_megatron_sampling_params(
        {},
        {"stop": []},
        {},
        default_max_tokens=64,
        termination_id=2,
    )
    assert sp.stop_words is None


def test_logprobs_flag_from_output_options():
    sp = to_megatron_sampling_params(
        {},
        {},
        {"return_logprobs": True},
        default_max_tokens=64,
        termination_id=2,
    )
    assert sp.return_log_probs is True


def test_derive_finish_reason_length():
    assert (
        derive_finish_reason(generated_token_count=32, num_tokens_to_generate=32)
        == "length"
    )


def test_derive_finish_reason_stop():
    assert (
        derive_finish_reason(generated_token_count=5, num_tokens_to_generate=32)
        == "stop"
    )


def test_derive_finish_reason_cancelled():
    assert (
        derive_finish_reason(
            generated_token_count=5, num_tokens_to_generate=32, cancelled=True
        )
        == "cancelled"
    )
