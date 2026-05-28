# Megatron-LM backend for Dynamo

Serves a Megatron-LM checkpoint through the Dynamo frontend by wrapping
`megatron.core.inference.engines.DynamicInferenceEngine` in Dynamo's
unified `LLMEngine` ABC. Backend source lives at
`components/src/dynamo/megatron/`.

## Prerequisites

- A built Megatron-LM checkpoint and its tokenizer model.
- The Megatron-LM repository on disk (the backend imports it from
  `$MEGATRON_PATH` rather than via pip).
- The Dynamo Python package installed in the active environment.
- One or more CUDA-capable GPUs visible via `nvidia-smi`.

## Launch scripts

| Script | What it brings up |
|--------|-------------------|
| `agg.sh` | One worker, default round-robin routing. |
| `agg_router.sh` | N workers + KV-aware router (`--publish-kv-events`). |
| `disagg.sh` | Frontend's PrefillRouter + one prefill worker + one decode worker. |

### Common env vars

```bash
export MODEL=gpt-357m
export CKPT=/path/to/megatron/checkpoint
export TOKENIZER_MODEL=/path/to/tokenizer.model
export MEGATRON_PATH=/path/to/Megatron-LM
export TP=1
```

### Smoke test

```bash
curl -s localhost:8000/v1/chat/completions -d '{
  "model": "gpt-357m",
  "messages": [{"role":"user","content":"Hello"}],
  "max_tokens": 16,
  "stream": true
}'
```

Expect incremental SSE chunks ending with the standard `[DONE]` marker.

## KV-aware routing (`agg_router.sh`)

When started with `--publish-kv-events` and Megatron's prefix caching
enabled (`--inference-dynamic-batching-enable-prefix-caching`), each
worker forwards its prefix-cache `stored` / `removed` block events into
Dynamo's `KvEventPublisher`. The frontend's KV router uses those events
to send follow-up requests to whichever worker already holds the prompt's
prefix.

The forwarder wraps `KVBlockAllocator.register_kv_block_hashes` and the
`on_blocks_deregistered` callback; it does not modify Megatron itself.

## Disaggregated prefill / decode (`disagg.sh`)

Each worker accepts `--disaggregation-mode {agg,prefill,decode}`:

- **Prefill workers** clamp generation to one token, export their KV
  blocks via the NIXL transport, and attach the resulting handoff
  payload to the terminal chunk so the frontend's PrefillRouter can
  forward it to a decode worker.
- **Decode workers** require an incoming `prefill_result`, pull the
  remote KV over RDMA, inject it into the local Megatron context, and
  continue generation — skipping re-prefill entirely.

### KV transport (`--kv-transport nixl`)

The Megatron backend ships a real KV-blob transport built on
`dynamo.nixl_connect`. The end-to-end flow:

1. **Megatron-LM additions.** `Megatron-LM/megatron/core/inference/
   contexts/dynamic_context.py` defines two methods on
   `DynamicInferenceContext`:
   - `export_request_kv(request_id)` — stages a request's KV blocks
     from the GPU `memory_buffer` into a contiguous tensor.
   - `import_request_kv(payload)` — allocates fresh blocks on the
     decode worker, scatters the incoming tensor back into the buffer,
     and registers block hashes so the engine's prefix-cache match
     path treats them as already populated.
2. **`MegatronKvTransport`** in
   `components/src/dynamo/megatron/kv_transport.py` wraps NIXL:
   prefill calls `prepare_prefill_handoff(request_id)` (which builds
   a `nixl_connect.ReadableOperation`), and the serialized
   `RdmaMetadata` rides along inside `disaggregated_params`. Decode
   calls `consume_prefill_handoff(handoff)` which constructs a
   `ReadOperation`, awaits the RDMA pull, then hands the staging
   tensor to `import_request_kv`.
3. **Lifetime.** The prefill worker holds the `ReadableOperation` and
   its staging tensor until the request leaves the engine, so the
   memory region stays NIXL-registered for the entire window the
   decode peer might pull it. Today's lifetime is best-effort (no
   explicit ack); see "v1 scope limits" below.

### Hybrid (Mamba + attention) support

When the model is hybrid, the transport carries the request's Mamba
state alongside attention KV. The handoff `mamba` section ships **two
tiers** of state:

1. **End-state** (`conv_states_tensor`, `ssm_states_tensor`) — the
   live per-request Mamba state after the prefill phase. Binds to the
   decode worker's request slot via
   `context._pending_disagg_mamba_slot`; the engine's `_add_request`
   path picks it up and skips its usual restoration / zeroing.
2. **Per-block snapshots** (`snapshots.conv_states_tensor`,
   `snapshots.ssm_states_tensor`, `snapshots.block_hashes`) — the
   slot allocator's cached states for each attention block boundary
   in the prefill. Decode imports them into its own
   `MambaSlotAllocator`, registering `hash → block_id` so the engine's
   prefix-cache restoration path finds the right snapshot when a
   follow-up request shares only part of the prompt.

Both tiers ride NIXL as their own `ReadableOperation` and travel in
parallel with the attention payload; the decode side starts all five
RDMA reads (attention + conv + ssm + snap-conv + snap-ssm) under
`kickoff_decode_pull` and awaits them in `finalize_decode_pull`.

Without (2) the disagg request itself works but Mamba prefix-cache
hits on the decode worker would silently restore the wrong state at
intermediate prefix boundaries. With (2), follow-up requests behave
identically to natively-prefilled requests.

### Lifetime: ack-driven via NIXL notifications

The prefill worker holds its staging tensor + `ReadableOperation`
until the decode peer's RDMA read completes. We register a per-request
ack waiter that awaits `ReadableOperation.wait_for_completion` (which
resolves on the NIXL notification the decode `ReadOperation` sends) and
drops the pending entry the moment the pull finishes. A 30-second
guard timeout cancels the operation and releases the buffer if the
decode peer never picks it up. No more use-after-free window.

### Decode-side pipelining

`MegatronKvTransport` exposes a `kickoff_decode_pull` / `finalize_decode_pull`
split. The engine's `generate()` issues `kickoff_decode_pull` *before*
constructing sampling parameters and `finalize_decode_pull` right
before `add_request`. The RDMA wire is busy during the prep work,
shaving the latency that would otherwise serialize them.
`consume_prefill_handoff` is kept as a convenience wrapper for callers
that don't need the pipelining.

### Multi-rank transport across TP × PP

Megatron splits the model on two orthogonal axes: TP shards heads
within a stage, PP shards layers across stages. Each
`(pp_rank, tp_rank)` pair holds a unique 2D slice of any request's
KV. The `MegatronMpCoordinator` fans transport across the combined
model-parallel group (`parallel_state.get_model_parallel_group()`),
so a single broadcast / all-gather pair covers both axes at once.

Flow:

1. The result rank's transport calls
   `MegatronMpCoordinator.schedule_export(request_id)` which returns
   an `asyncio.Future`. The coordinator queues an `EXPORT` op.
2. On the next step driver tick (every step, every rank), the
   coordinator broadcasts the op on the MP group. Every
   `(pp_rank, tp_rank)` peer runs `transport._do_local_export(request_id)`
   to stage its own slice, then an `all_gather_object` across the MP
   group collects per-MP-rank handoffs in linear-rank order.
3. The result rank's future resolves with the per-MP-rank handoff
   list, which the prefill terminal chunk packages as
   `per_rank_handoffs`. The wire format carries `mp_world_size`,
   `tp_world_size`, and `pp_world_size` for the decode peer to
   validate against its own topology.
4. Symmetrically on decode: the result rank calls
   `schedule_import(request_id, handoffs)`; the coordinator broadcasts
   the `IMPORT` op + per-MP-rank list; every rank pulls its own slice
   via NIXL and imports locally.

For MP=1 (TP=PP=1) the coordinator degenerates to an inline
pass-through with zero collectives — the transport behaves exactly
like the single-rank path. The default
`torch.distributed.broadcast_object_list` source is the result rank
(last PP stage, TP rank 0), translated to its position within the MP
group; tests inject lambdas that simulate the bus in-process.

### v1 scope limits

* **MLA latent cache** not yet supported; the export hook returns
  `None` for `cache_mla_latent=True` models and the decode worker
  re-prefills.

If NIXL or `dynamo.nixl_connect` isn't importable at startup the
backend logs a warning and falls back to the tokens-only handoff —
the decode worker re-prefills locally.

## CLI summary

```
--model NAME              Served model name (free-form).
--served-model-name NAME  Public name (defaults to --model).
--namespace               Dynamo namespace (default "dynamo").
--component               Dynamo component (default "backend"; use
                          "prefill"/"decode" for disagg roles).
--endpoint                Endpoint name (default "generate").
--endpoint-types          Comma-separated (default "chat,completions").
--discovery-backend       etcd | consul (default etcd).
--request-plane           Default "tcp".
--event-plane             Optional NATS URL.
--max-num-seqs            Capacity hint published to the router.
--max-num-batched-tokens  Capacity hint published to the router.
--kv-cache-block-size     Block size in tokens for router prefix matching.
--disaggregation-mode     agg | prefill | decode (default agg).
--publish-kv-events       Enable KV-event forwarding to the router.
--kv-transport            none | nixl. Real RDMA KV transfer when "nixl".
```

All flags after `--` are forwarded to Megatron's `parse_and_validate_args`.

## Implementation status

| Feature | Status |
|---------|--------|
| Aggregated serving (TP/PP > 1 via torchrun) | Implemented |
| Per-token streaming via background step driver | Implemented |
| Disaggregated prefill / decode wire contract | Implemented |
| Real KV-blob transport (NIXL/RDMA) | Implemented (std attention + hybrid Mamba) |
| Multi-rank transport across TP × PP | Implemented |
| Decode→prefill ack via NIXL notifications | Implemented |
| Decode-side pipelined RDMA | Implemented |
| KV-aware routing via prefix-cache events | Implemented |
| Component metrics (`dynamo_component_*` gauges) | Implemented (block usage) |
| Prometheus engine-side bridge | Not implemented |
| Per-request abort hook in Megatron | Not yet exposed upstream |
| MLA latent KV transport | Not implemented (falls back to local re-prefill) |
