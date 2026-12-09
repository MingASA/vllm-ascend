# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.qfa_kv_scatter import scatter_qfa_kv

MODULE = "vllm_ascend.ops.triton.qfa_kv_scatter"
HEADS, BLOCKS, DIM, BLOCK_SIZE = 2, 4, 256, 128
LANE_BYTES = 32


def _cache(heads=HEADS):
    fragments = DIM // LANE_BYTES
    payload_bytes = heads * BLOCK_SIZE * DIM
    descale_bytes = 4 * heads * BLOCK_SIZE
    pitch = 2 * payload_bytes + descale_bytes
    raw = torch.empty(BLOCKS * pitch, dtype=torch.int8)
    shape = (BLOCKS, heads, fragments, BLOCK_SIZE, LANE_BYTES)
    strides = (pitch, BLOCK_SIZE * DIM, BLOCK_SIZE * LANE_BYTES, LANE_BYTES, 1)
    return (
        torch.as_strided(raw, shape, strides),
        torch.as_strided(
            raw.view(torch.float32),
            (BLOCKS, heads, BLOCK_SIZE, 1),
            (pitch // 4, BLOCK_SIZE, 1, 1),
            storage_offset=payload_bytes // 4,
        ),
        torch.as_strided(raw, shape, strides, storage_offset=payload_bytes + descale_bytes),
    )


def _inputs(tokens, heads=HEADS):
    return (
        torch.empty(tokens, heads, DIM, dtype=torch.int8),
        torch.empty(tokens, heads, DIM, dtype=torch.int8),
        torch.empty(tokens, heads, dtype=torch.float32),
    )


def _indices(tokens):
    return (torch.arange(tokens) // BLOCK_SIZE, torch.arange(tokens) % BLOCK_SIZE)


@pytest.fixture
def kernel(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(f"{MODULE}._scatter_qfa_kv_kernel", mock)
    return mock


class TestQfaScatterDispatch:
    @pytest.mark.parametrize("tokens,grid", [(3, 6), (40000, 65535)])
    def test_launches_once_with_token_head_grid(self, tokens, grid, kernel):
        sources = _inputs(tokens)
        cache = _cache()
        indices = _indices(tokens)
        scatter_qfa_kv(*sources, cache, indices)

        kernel.__getitem__.assert_called_once_with((grid,))
        launch = kernel.__getitem__.return_value
        launch.assert_called_once()
        expected_tensors = (*sources, cache[0], cache[2], cache[1], *indices)
        assert [tensor.data_ptr() for tensor in launch.call_args.args[:8]] == [
            tensor.data_ptr() for tensor in expected_tensors
        ]
        assert launch.call_args.args[8:] == (
            tokens,
            HEADS,
            DIM // LANE_BYTES,
            *cache[0].stride()[:4],
            *cache[1].stride()[:3],
            1,
            1,
        )

    def test_empty_batch_returns_without_launch(self, kernel):
        scatter_qfa_kv(*_inputs(0), _cache(), _indices(0))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("bad_input", [0, 1, 2])
    def test_mismatched_source_size_is_rejected_before_launch(self, bad_input, kernel):
        sources = list(_inputs(2))
        sources[bad_input] = _inputs(3)[bad_input]
        expected_error = "K descale" if bad_input == 2 else "K and V payloads"
        with pytest.raises(ValueError, match=expected_error):
            scatter_qfa_kv(*sources, _cache(), _indices(2))
        kernel.__getitem__.assert_not_called()

    def test_non_pow2_heads_are_rejected(self, kernel):
        with pytest.raises(ValueError, match="power-of-two"):
            scatter_qfa_kv(*_inputs(1, 3), _cache(3), _indices(1))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("bad_lane", ["short", "wide_stride"])
    def test_bad_cache_lane_rejected(self, bad_lane, kernel):
        k, kd, v = _cache()
        k = k[..., :16] if bad_lane == "short" else torch.as_strided(k, k.shape, (*k.stride()[:-1], 2))
        with pytest.raises(ValueError, match="contiguous bytes"):
            scatter_qfa_kv(*_inputs(1), (k, kd, v), _indices(1))
        kernel.__getitem__.assert_not_called()

    def test_mismatched_cache_views_rejected(self, kernel):
        k, kd, v = _cache()
        v = v.contiguous()
        with pytest.raises(ValueError, match="matching shapes and strides"):
            scatter_qfa_kv(*_inputs(1), (k, kd, v), _indices(1))
        kernel.__getitem__.assert_not_called()
