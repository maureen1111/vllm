# DeepSeek V4 PCP with data and expert parallelism

This branch contains experimental support for combining prefill context
parallelism (PCP) with data parallelism (DP) and expert parallelism (EP) for
DeepSeek V4 prefill workloads. It also provides an optimized DeepEP v2 and
DeepGEMM path for the validated PCIe-only eight-GPU deployment.

## Scope

The implementation adds the following capabilities:

- PCP-aware process-group and rank construction when DP and EP are enabled.
- PCP token routing and variable split handling for all-gather/reduce-scatter
  and DeepEP communication paths.
- PCP sharding for DeepSeek V4 sparse attention, KV-cache allocation, cache
  insertion, warmup, and compressor metadata.
- Optional FP8 E4M3 transport for the PCP compressor state.
- Native MXFP8 activation dispatch through DeepEP v2, including packed UE8M0
  scale handling for the DeepGEMM MXFP4 expert runner.
- Asynchronous DeepEP v2 combine so shared-expert compute can overlap with the
  routed-expert combine operation (SBO).
- A configurable DP completion-check interval for deployments where a dummy
  forward is expensive because expert weights are offloaded.
- Avoiding the DeepSeek V4 MTP target-hidden-state buffer when speculative
  decoding is disabled.

The local world-size relationship remains:

```text
TP * PCP * PP * DP = local world size
```

When PCP and DP are both greater than one, this implementation currently
requires `PP=1` and `DCP=1`.

## DeepEP v2 and DeepGEMM data flow

With `VLLM_DEEPEP_V2_MXFP8_DISPATCH=1`, the DeepGEMM MXFP4 runner advertises
an MXFP8 activation contract. The adapter then uses the following path:

```text
BF16 MoE activation [M, H]
  -> MXFP8 E4M3 values [M, H]
     + UE8M0 scales [M, H / 32] (uint8)
  -> scales packed four bytes per int32 for DeepEP v2 dispatch
  -> DeepEP v2 received values + packed scales
  -> scales restored to uint8 without changing their bits
  -> DeepGEMM permutation packs scales into its MN-major layout
  -> DeepGEMM MXFP8 x MXFP4 expert computation
  -> BF16 routed-expert output
  -> asynchronous DeepEP v2 combine
  -> wait on the DeepEP event before publishing the final output
```

The dispatcher chooses MXFP8 from the runner's actual quantization contract,
not solely from the environment variable. Other MoE runners therefore retain
their existing activation format.

DeepEP v2 combine is launched with `async_with_compute_stream=True` and
`allocate_on_comm_stream=True` when the modular MoE runner requests asynchronous
finalization. The returned receiver waits for the DeepEP event and copies the
combined BF16 result only after shared-expert compute has had an opportunity to
run.

## Example configuration

The following topology was used for an eight-GPU validation run:

```text
TP=1, PCP=4, PP=1, DP=2, EP=8
```

DeepEP v2 and PCP runtime settings:

```bash
export VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=0
export VLLM_DEEPEP_V2_PREFER_OVERLAP=0
export VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION=1
export VLLM_DEEPEP_V2_MXFP8_DISPATCH=1
export VLLM_DEEPEP_V2_COMBINE_NUM_SMS=20
export VLLM_DP_FINISH_SYNC_INTERVAL=1
export DSV4_PCP_COMPRESSOR_COMM_DTYPE=fp8
```

Relevant server arguments:

```bash
vllm serve /models/DeepSeek-V4-Pro \
  --served-model-name DeepSeek-V4-Pro \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 2 \
  --enable-expert-parallel \
  --all2all-backend deepep_v2 \
  --moe-backend deep_gemm \
  --max-model-len 92288 \
  --max-num-seqs 7 \
  --max-num-batched-tokens 10240 \
  --max-num-scheduled-tokens 40960 \
  --long-prefill-token-threshold 10240 \
  --kv-cache-dtype fp8_e4m3 \
  --kv-cache-memory-bytes 15032385536 \
  --enable-prefix-caching \
  --enforce-eager \
  --offload-backend prefetch \
  --offload-group-size 16 \
  --offload-num-in-group 14 \
  --offload-prefetch-step 2 \
  --offload-params w13_weight w2_weight w13_weight_scale w2_weight_scale
```

`VLLM_DEEPEP_V2_COMBINE_NUM_SMS=20` and the scheduler/offload values above are
workload-specific tuning results, not universal defaults. The code default is
0, which preserves DeepEP v2's behavior of reusing the dispatch handle's SM
count.

## Runtime controls

| Variable | Default | Effect |
| --- | ---: | --- |
| `VLLM_DEEPEP_V2_MXFP8_DISPATCH` | `0` | Select the MXFP8 activation contract for DeepGEMM MXFP4 experts. |
| `VLLM_DEEPEP_V2_COMBINE_NUM_SMS` | `0` | Set the DeepEP v2 combine SM count; `0` reuses the dispatch handle value. |
| `VLLM_DP_FINISH_SYNC_INTERVAL` | `32` | Set the number of engine steps between global DP completion checks. |
| `DSV4_PCP_COMPRESSOR_COMM_DTYPE` | `fp32` | Select `fp32`, `bf16`, or dynamically scaled `fp8` PCP compressor transport. |

All DP ranks must use the same finish-sync interval. Setting it to 1 performs a
global completion check after every engine step. This avoids repeated tail dummy
forwards in profiles where each dummy reloads offloaded expert weights, but adds
one small DP collective per step. The default remains 32 for conventional
workloads with inexpensive model steps.

The PCP FP8 compressor path uses one FP32 scale per token and transports the
E4M3 values as raw bytes. This approximately halves the state payload relative
to BF16. It is opt-in because quantization can affect model accuracy.

## Validation

The optimized profile was validated on one PCIe-only node with eight GPUs, a
350 W power limit per GPU, DeepEP v2 direct mode, DeepGEMM, eager execution, and
the configuration above.

| Workload | Result |
| --- | ---: |
| Explicit-answer smoke test | `北京、东京` (PASS) |
| 50 Ki input, 80% prefix hit, single-request mean TTFT | 3.4486 s |
| Same workload, effective single prefill rate | 2969.30 token/s |
| Same workload, 70-request aggregate throughput | 7903.48 token/s |
| 90 Ki input boundary, single request | PASS |
| GSM8K, 5-shot, OSL=1024 | 1267/1319 = 96.0576% |

For the 50 Ki workload, each request contains 51,200 input tokens and reuses a
40,960-token cached prefix. The reported prefill rates count the 10,240 tokens
that are actually recomputed. These measurements characterize this specific
hardware, model, power cap, and offload profile; they are not generic vLLM
performance claims.

## Limitations

- The combined PCP+DP path is limited to `PP=1` and `DCP=1`.
- The changes target DeepSeek V4 sparse MLA prefill behavior and are
  experimental rather than general PCP support for every model.
- The MXFP8 dispatch adapter has been validated with DeepGEMM MXFP4 experts.
  Other MoE runners retain their existing activation contracts.
- The validated DeepEP v2 path requires a compatible DeepEP/NCCL build and the
  target topology's required GIN or PCIe fallback configuration.
- The validated profile uses `--enforce-eager`; this branch makes no CUDA graph
  performance claim for the PCP4DP2 workload.
- KV-cache capacity, `max_model_len`, scheduler limits, and offload residency
  must be resized together for different context lengths or concurrency.
- The 90 Ki validation has limited free GPU memory and should be treated as a
  boundary case rather than a production-capacity guarantee.
