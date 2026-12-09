# QFA INT8 KV packet scatter

`scatter_qfa_kv` in `vllm_ascend/ops/triton/qfa_kv_scatter.py` writes the quantized K and V payloads and the FP32 K descale into the three views of each QFA cache packet. The QFA attention backend calls it after CANN quantizes K and V. It mutates only the destination rows and returns `None`.

## Inputs

| Argument | Shape and type | Layout |
| --- | --- | --- |
| `key`, `value` | `[T, H, D]`, INT8 | ND. The wrapper makes strided sources contiguous. |
| `key_descale` | `[T, H]`, FP32 | ND. The wrapper makes strided sources contiguous. |
| `kv_cache` | `(K, K descale, V)` | K and V are PA_NZ with shape `[blocks, H, D / 32, page, 32]` and matching strides. K descale is FP32 with shape `[blocks, H, page, 1]` or `[blocks, H, page]`. The first-axis stride includes the packet pitch. |
| `slot_index` | `(block_ids, pos_ids)`, each `[T]` | The caller derives these indices once per step. Index strides are supported. |

The head and fragment counts must be powers of two. The last payload axis holds 32 contiguous bytes. Page pitch padding and a nonzero cache storage offset are supported. Padded tokens go to the caller's reserved null slot. Each slot owned by a request must appear at most once within a launch.

## Program mapping

One Triton program loads the page and position of a token/head pair. It uses the same fragment offsets for both payloads, then writes the matching descale. For fragment `f` and byte lane `l`, the writes are

```text
K_cache[block, head, f, pos, l] = key[token, head, f * 32 + l]
V_cache[block, head, f, pos, l] = value[token, head, f * 32 + l]
K_descale_cache[block, head, pos] = key_descale[token, head]
```

The kernel promotes packet address calculations to 64-bit offsets. The launch grid is capped at 65,535 programs on A2/A3 and loops over remaining pairs by grid stride. A launch with no tokens returns immediately. Shape checks use tensor metadata, so the wrapper can run in eager mode and ACL Graph capture. Token count is a runtime argument excluded from specialization. That lets subsequent token counts reuse the same kernel when the page geometry, strides and pointer alignment permit it.

## Validation

The NPU test compares the complete raw packet allocation with a CPU indexed reference at zero tolerance. It covers fragmented slot indices, replay after changing slot indices and payloads, noncontiguous sources, page padding, cache storage offsets and the launch grid cap. The target backend uses the same code on A2 and A3.

```bash
pytest -q tests/ut/ops/test_qfa_kv_scatter.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qfa_kv_scatter.py
```
