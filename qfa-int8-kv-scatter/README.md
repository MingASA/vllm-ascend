# A3 QFA INT8 KV write benchmark

The paired samples use one Ascend 910C die, CANN 9.2.1, PyTorch 2.10, torch_npu 2.10.0.post7 and Triton Ascend 3.6.0.post2. Both arms use the same seeded BF16 inputs, static V scales, page/slot indices and PA_NZ packet views. The Qwen3.8-27B-shaped cases use 256-wide heads, 128-token pages and 2 or 4 local KV heads.

- [Paired medians for 14 shapes](data/paired.csv)
- [Per-kernel durations for all 280 measured write chains](data/samples.csv)
- [Case definitions and arm order](data/cases.csv)

Each pair contains ten measured write chains per arm. An ArgMax warmup preceded each measured chain. Sum each sample's target kernel durations before taking the median. The write chain includes dynamic K quantization, static per-head V quantization and scatter. The device timings exclude index preparation, serving and the QFA read.

The merged split-scatter source at `aef1029c2` is byte-identical to the measured baseline. The fused device kernel on the rebased PR matches the kernel in the measured draft. [QFA base PR](https://github.com/vllm-project/vllm-ascend/pull/21570) · [Reviewed draft commits](https://github.com/MingASA/vllm-ascend/pull/2)

## Reproduce the paired writes

Use the CANN 9.2.1 runtime above with one idle 910C die visible. In a vLLM Ascend checkout containing both revisions, set `ASCEND_REPO` to its path. Then generate the two modules beside `profile_cases.py`.

```bash
scatter=vllm_ascend/ops/triton/qfa_kv_scatter.py
git -C "$ASCEND_REPO" show "aef1029c272b563392b00758aed8725dbd85a7bb:$scatter" > qfa_baseline.py
git -C "$ASCEND_REPO" show "659426b681b600d86e6778e61e280cb22719fdff:$scatter" > qfa_source.py

msprof --aic-mode=task-based --output=qfa-write-profile \
  --application="python3 profile_cases.py t16h2d256p128f-base t16h2d256p128f-fused t16384h4d256p128c-base t16384h4d256p128c-fused"
```

The runner primes each arm once, then emits ten warmup and target sequences. In the exported `op_summary_*.csv`, sum the five baseline or three fused target rows after each ArgMax pair. Run the full case list in small groups to bound profiler session size. The same torch seed fixes activations and slot generation.

In the rebased vLLM Ascend checkout, the nightly test checks the full packet allocation against the strided reference, including padding, changing slots under ACL Graph replay, the grid-stride case and JIT reuse.

```bash
python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qfa_kv_scatter.py
```
