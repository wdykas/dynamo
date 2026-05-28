# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entry point for the Megatron-LM Dynamo backend.

Usage::

    torchrun --nproc_per_node=$TP -m dynamo.megatron.unified_main \
        --model gpt-7b --served-model-name gpt-7b \
        -- \
        --tensor-model-parallel-size $TP --load /ckpt --tokenizer-model /tok ...

Behaviour by rank:

* The *result rank* (last pipeline stage, tensor rank 0) hands off to
  ``dynamo.common.backend.run.run`` which builds the Dynamo Rust ``Worker``,
  registers the model, and serves OpenAI-shaped requests forever.
* All other ranks build the same engine and call
  :meth:`StepDriver.run_sync_until_shutdown` so they participate in the
  collective ``step_modern`` calls and exit cleanly when rank 0 broadcasts
  shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Optional

from .distributed import is_result_rank
from .llm_engine import MegatronEngine, _initialize_megatron
from .step_driver import StepDriver

logger = logging.getLogger(__name__)


async def _run_worker_only(argv: list[str]) -> None:
    """Engine driver for non-result ranks.

    Builds the same engine the result rank builds, then sits in the
    synchronous step loop until rank 0 broadcasts ``stop=1``.
    """
    from .args import parse_dynamo_args

    dynamo_args, megatron_argv = parse_dynamo_args(argv)
    del dynamo_args  # Dynamo-side metadata is irrelevant on non-result ranks.

    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(None, _initialize_megatron, megatron_argv)
    driver = StepDriver(engine, requests={})
    try:
        await loop.run_in_executor(None, driver.run_sync_until_shutdown)
    finally:
        try:
            import torch.distributed as dist  # type: ignore[import-not-found]

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            logger.exception("destroy_process_group failed on non-result rank")


def main(argv: Optional[list[str]] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    if is_result_rank():
        # Defer to the shared backend driver so this rank gets the full
        # Dynamo Worker lifecycle (discovery, signal handling, etc.).
        from dynamo.common.backend.run import run

        run(MegatronEngine, argv)
    else:
        import uvloop

        uvloop.run(_run_worker_only(argv))


if __name__ == "__main__":
    main()
