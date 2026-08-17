# DeepSeek V4 PCP with data and expert parallelism

This branch contains experimental support for combining prefill context
parallelism (PCP) with data parallelism (DP) and expert parallelism (EP) for
DeepSeek V4 prefill workloads.

## Scope

The implementation adds the following capabilities:

- PCP-aware process-group and rank construction when DP and EP are enabled.
- PCP token routing and variable split handling for all-gather/reduce-scatter
  and DeepEP communication paths.
- PCP sharding for DeepSeek V4 sparse attention, KV-cache allocation, cache
  insertion, warmup, and compressor metadata.
- Optional PCP trace logging through `DSV4_PCP_TRACE=1`.

The local world-size relationship remains:

```text
TP * PCP * PP * DP = local world size
```

When PCP and DP are both greater than one, this implementation currently
requires `PP=1` and `DCP=1`.

## Example configuration

The following topology was used for an eight-GPU validation run:

```text
TP=1, PCP=4, PP=1, DP=2, EP=8
```

Relevant server arguments:

```bash
--tensor-parallel-size 1 \
--prefill-context-parallel-size 4 \
--pipeline-parallel-size 1 \
--data-parallel-size 2 \
--enable-expert-parallel \
--all2all-backend deepep_v2
```

The DeepEP v2 path can additionally use these runtime switches when the
installed DeepEP build supports them:

```bash
export VLLM_DEEPEP_V2_MXFP8_DISPATCH=1
export VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION=1
```

The compressor state exchanged between PCP ranks uses FP32 by default. It can
be transported as BF16, or as dynamically scaled FP8 E4M3, to reduce the PCP
collective payload:

```bash
export DSV4_PCP_COMPRESSOR_COMM_DTYPE=fp8
```

The FP8 path uses one FP32 scale per token and transports the E4M3 values as
raw bytes. This approximately halves the state payload relative to BF16. It is
opt-in because the quantization can affect model accuracy; deployments should
run their normal accuracy evaluation before enabling it.

The implementation has also been exercised with `TP=1, PCP=8, DP=1, EP=8`.

## Limitations

- The combined PCP+DP path is limited to `PP=1` and `DCP=1`.
- The changes target DeepSeek V4 sparse MLA prefill behavior and are
  experimental rather than general PCP support for every model.
- KV-cache capacity, `max_model_len`, and scheduler limits must be sized for
  the target context length and concurrency.
- Separate MTP memory-allocation changes and benchmark-specific settings are
  not part of this branch.

The branch is based on commit
`26638aef96a8567b1d4a17d36098f296ad3fd38f` from the experimental weight
offloading branch used during validation.
