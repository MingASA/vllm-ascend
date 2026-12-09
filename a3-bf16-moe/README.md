# A3 BF16 MoE benchmark evidence

PR preview base `cccd7e7fc6b33d043213679be8b239e3f7a0d047`, head `0a42edf40fb73347eabe4e0c739f30c0539ef94c`. The operator and serving runs use the runtimes listed below. [Draft PR](https://github.com/MingASA/vllm-ascend/pull/1)

## Operator profiling

One 910C die, CANN 9.2.1 and torch_npu 2.10.0.post7. Each pair uses the same seeded BF16 activations, weights, routes, and weight layout. Each sample follows an ArgMax warmup. The device chain includes routing, both GMMs, SwiGLU, a score cast, and unpermute. Chain medians are calculated after summing each sample's kernel durations.

- [ND medians and chain ranges](data/nd-stages.csv) and [NZ medians and chain ranges](data/nz-stages.csv).
- [Single-token NZ msprof samples](data/qwen35-tp4-nz-1-msprof.csv) and [Profiling figure](profile.png) for the Qwen3.5-35B-A3B TP4 geometry. Block counts stayed at 8 for GMM1 and 24 for GMM2. Median AIC MAC time was approximately 2.13 µs and 0.36 µs, respectively, in both modes.

In the CANN 9.2.1 environment, expose one 910C die and run from this directory. The case files list the full ND and NZ matrices in collection order.

```bash
msprof --aic-mode=task-based --aic-metrics=PipeUtilization --output=prof-nz \
  --application="python3 scripts/profile_cases.py scripts/cases-nz.csv qwen35-tp4-1-random-1 qwen35-tp4-1-random-2 qwen35-tp4-4-random-2 qwen35-tp4-4-random-1"
```

Use the six target rows after each ArgMax pair from the exported `op_summary_*.csv`. In this export, `Task Duration(us)` is the device-kernel duration and `aic_scalar_time(us)` is scalar time. Rebuild the figure with `python3 scripts/render_profile.py` and Matplotlib.

## Serving

Colocated prefill and decode, four 910C dies, Qwen3.5-35B-A3B text-only, TP4, BF16 NZ (`weight_nz_mode=2`), full ACL Graph for uniform decode, 512 input and 128 output tokens. The random benchmark uses seed 419 and greedy sampling. The run order is count, quarter-threshold key-value, wider-threshold key-value, count. Comparisons use the midpoint of the two count runs as the baseline.

- [Run-by-run metrics](data/service-runs.csv), [quarter-threshold comparison](data/service-qwen35-quarter-retest.csv), [wider-threshold comparison](data/service-qwen35-wide-retest.csv), and [greedy text agreement counts](data/service-qwen35-quarter-retest-text-parity.csv).
- The concurrency-32 output-throughput baseline range was 1336.70–1401.94 tokens/s. At concurrency 1, median request latency fell from 1253.07 to 1122.66 ms and mean TTFT rose from 108.06 to 117.45 ms. At concurrency 16, median TPOT was flat while output throughput fell from 905.74 to 871.07 tokens/s and mean TTFT rose from 283.01 to 376.61 ms.

The test used `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` with CANN 9.3.0.P253, torch_npu 2.10.0.post7, vLLM Ascend `cd01a021ee96abd89e06bfe58bddcbef0c535049`, and vLLM `65ada0c40e18d1100deee9c3deb351326a309e82`. Use a copy of the Ascend source included in that image and verify both revisions before benchmarking. Run inside that image with four idle 910C dies exposed. Set `ASCEND_SOURCE` to the bundled source and `MODEL_DIR` to the checkpoint. The patches below reproduce the historical source overlays.

```bash
mkdir -p serving
cp -a "$ASCEND_SOURCE" serving/baseline-legacy
cp -a serving/baseline-legacy serving/candidate
patch --batch --fuzz=0 -d serving/candidate -p1 < scripts/cached-candidate.patch
cp -a serving/candidate serving/candidate-quarter
patch --batch --fuzz=0 -d serving/candidate-quarter -p1 < scripts/cached-quarter.patch

BENCH_TP=4 BENCH_CONCURRENCY="1 4 16 32" \
  bash scripts/service_ab.sh "$PWD/serving" "$MODEL_DIR" 2 \
    "baseline-legacy candidate-quarter candidate baseline-legacy"
python3 scripts/summarize_service.py serving/results quarter.csv --candidate-arm candidate-quarter
```

The rebased PR has focused CPU coverage on pinned vLLM `5799338f2`. A matched-main serving run and model-level task accuracy remain pending. The earlier assembled runtime stalled during baseline warmup. The official A3 nightly image pull timed out.

## Correctness

Both grouping modes matched bitwise across 48 eager cases and 192 ACL Graph replays on 910C with torch_npu 2.10.0.post7. A separate integration test passed on the reviewed source with CANN 9.3.0.P253 and torch_npu 2.13.0.post1. It captures the AllGather path and replays with a different active expert set.

```bash
python3 scripts/moe_chain.py qwen3-tp2 nd --tokens 1 4 15 16 32 128 --graph
python3 scripts/moe_chain.py qwen35-tp4 nz --tokens 1 4 16 31 32 64 --graph

# From the vLLM Ascend checkout in an installed 910C runtime:
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_bf16_moe_key_value_groups.py

# From the PR checkout with the pinned vLLM source importable:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c '
import sys
import pytest
from vllm import platforms
platforms.current_platform.device_type = "cpu"
raise SystemExit(pytest.main(sys.argv[1:]))
' -q tests/ut/device/test_hardware_profile.py tests/ut/ops/test_fused_moe.py \
  tests/ut/ops/test_moe_runtime_args.py tests/ut/ops/test_moe_mlp.py
PRE_COMMIT_NO_CONCURRENCY=1 RAYON_NUM_THREADS=1 bash format.sh ci
```
