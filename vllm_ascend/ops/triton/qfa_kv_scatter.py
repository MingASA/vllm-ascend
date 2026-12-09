# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Scatter INT8-GQA K/V payloads and K descale into the paged packet views."""

import torch
from vllm.triton_utils import tl, triton

# The Python wrapper and the Triton kernel share the PA_NZ lane width.
LANE_BYTES = 32
_LANE_BYTES = tl.constexpr(LANE_BYTES)
# A2/A3 Triton caps a 1D launch grid at 65535 programs.
_MAX_GRID_0 = 65535


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_qfa_kv_kernel(
    key_ptr,
    value_ptr,
    key_descale_ptr,
    k_cache_ptr,
    v_cache_ptr,
    descale_cache_ptr,
    block_ids_ptr,
    pos_ids_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    num_frags: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    frag_stride: tl.constexpr,
    pos_stride: tl.constexpr,
    descale_block_stride: tl.constexpr,
    descale_head_stride: tl.constexpr,
    descale_pos_stride: tl.constexpr,
    block_index_stride: tl.constexpr,
    pos_index_stride: tl.constexpr,
):
    # One program owns a token/head pair. The cache allocator gives K and V
    # the same strides, so their fragment offsets are identical.
    pid = tl.program_id(0)
    grid_stride = tl.num_programs(0)
    frag = tl.arange(0, num_frags)[:, None]
    lane = tl.arange(0, _LANE_BYTES)[None, :]
    for work in range(pid, num_tokens * num_heads, grid_stride):
        token = work // num_heads
        head = (work % num_heads).to(tl.int64)
        block = tl.load(block_ids_ptr + token * block_index_stride).to(tl.int64)
        pos = tl.load(pos_ids_ptr + token * pos_index_stride).to(tl.int64)
        src = work * num_frags * _LANE_BYTES + frag * _LANE_BYTES + lane
        dst = block * block_stride + head * head_stride + pos * pos_stride + frag * frag_stride + lane
        descale_dst = block * descale_block_stride + head * descale_head_stride + pos * descale_pos_stride
        tl.store(k_cache_ptr + dst, tl.load(key_ptr + src))
        tl.store(v_cache_ptr + dst, tl.load(value_ptr + src))
        tl.store(descale_cache_ptr + descale_dst, tl.load(key_descale_ptr + work))


def scatter_qfa_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_descale: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...],
    slot_index: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Write quantized K, V and the FP32 K descale into a QFA packet cache.

    ``kv_cache`` holds the K and V PA_NZ payload views and the FP32 descale
    in physical packet order (K, K descale, V). The payload views share one
    shape and stride tuple, with a 32-byte contiguous innermost lane.

    The caller shares ``slot_index`` (page, position) across layers and routes
    padded rows to the reserved null slot. The kernel only touches the
    addressed packet rows and supports ACL Graph capture and replay.
    """
    block_ids, pos_ids = slot_index
    num_tokens = block_ids.numel()
    if num_tokens == 0:
        return
    k_cache, descale_cache, v_cache = kv_cache
    num_blocks, num_heads, num_frags, block_size, lanes = k_cache.shape
    if not (_is_pow2(num_heads) and _is_pow2(num_frags)):
        raise ValueError(f"QFA scatter requires power-of-two head and fragment counts, got {num_heads}, {num_frags}.")
    if lanes != LANE_BYTES or k_cache.stride(-1) != 1:
        raise ValueError(f"QFA scatter requires {LANE_BYTES} contiguous bytes in the last payload axis.")
    if v_cache.shape != k_cache.shape or v_cache.stride() != k_cache.stride():
        raise ValueError("QFA K and V packet views must have matching shapes and strides.")
    if descale_cache.shape not in ((num_blocks, num_heads, block_size), (num_blocks, num_heads, block_size, 1)):
        raise ValueError("QFA K descale cache must match the payload block, head and position axes.")
    if pos_ids.numel() != num_tokens:
        raise ValueError("QFA page and position indices must have the same length.")

    key = key.contiguous().view(torch.int8)
    value = value.contiguous().view(torch.int8)
    key_descale = key_descale.contiguous()
    expected_descales = num_tokens * num_heads
    expected_payload = expected_descales * num_frags * LANE_BYTES
    if key.numel() != expected_payload or value.numel() != expected_payload:
        raise ValueError(f"QFA K and V payloads must each contain {expected_payload} bytes.")
    if key_descale.numel() != expected_descales:
        raise ValueError(f"QFA K descale must contain {expected_descales} elements.")

    _scatter_qfa_kv_kernel[(min(expected_descales, _MAX_GRID_0),)](
        key,
        value,
        key_descale,
        k_cache,
        v_cache,
        descale_cache,
        block_ids,
        pos_ids,
        num_tokens,
        num_heads,
        num_frags,
        *k_cache.stride()[:4],
        *descale_cache.stride()[:3],
        block_ids.stride(0),
        pos_ids.stride(0),
        num_warps=4,
    )
