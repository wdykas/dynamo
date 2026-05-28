# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron-LM backend for Dynamo.

Wraps ``megatron.core.inference.engines.DynamicInferenceEngine`` in
Dynamo's unified :class:`~dynamo.common.backend.engine.LLMEngine` ABC so a
Megatron-LM checkpoint can be served behind ``dynamo.frontend`` alongside
vLLM, TRT-LLM, and SGLang.
"""
