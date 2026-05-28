# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-request state shared between ``MegatronEngine.generate`` and ``StepDriver``."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestState:
    """State that ``StepDriver`` mutates between engine steps.

    ``queue`` carries :class:`~dynamo.common.backend.engine.GenerateChunk`-shaped
    dicts. ``last_len`` is the number of tokens already emitted to the queue;
    the driver diffs ``request.generated_tokens[last_len:]`` after every
    ``step_modern()`` to compute the next chunk.
    """

    queue: asyncio.Queue
    prompt_len: int
    last_len: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
