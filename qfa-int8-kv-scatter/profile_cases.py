"""Reproducible single-device experiment for the pinned QFA packet write path."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_npu

from qfa_baseline import scatter_k_descale, scatter_kv_payload
from qfa_source import scatter_qfa_kv

LANE_BYTES = 32
CACHE_DTYPE = torch.int8
DESCALE_DTYPE = torch.float32
DESCALE_BYTES = 4


def packet_views(raw, heads, head_dim, page, blocks, padding):
    """Same PA_NZ views and packet pitch as the #21570 cache allocator."""
    payload_bytes = heads * head_dim * page
    descale_elements = heads * page
    pitch = 2 * payload_bytes + DESCALE_BYTES * descale_elements + padding
    offset = raw.storage_offset()
    fragments = head_dim // LANE_BYTES
    payload_shape = (blocks, heads, fragments, page, LANE_BYTES)
    payload_stride = (pitch, head_dim * page, page * LANE_BYTES, LANE_BYTES, 1)
    descale = raw.view(DESCALE_DTYPE).as_strided(
        (blocks, heads, page, 1),
        (pitch // DESCALE_BYTES, page, 1, 1),
        (offset + payload_bytes) // DESCALE_BYTES,
    )
    return (
        raw.as_strided(payload_shape, payload_stride, offset),
        descale,
        raw.as_strided(payload_shape, payload_stride, offset + payload_bytes + DESCALE_BYTES * descale_elements),
    )


@dataclass
class Inputs:
    key: torch.Tensor
    value: torch.Tensor
    scale: torch.Tensor
    slots: torch.Tensor
    index: tuple[torch.Tensor, torch.Tensor]
    raw: torch.Tensor
    views: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    page: int

    def quantize(self):
        key, descale = torch_npu.npu_dynamic_quant(self.key, dst_type=CACHE_DTYPE)
        value = torch_npu.npu_quantize(self.value, self.scale, None, CACHE_DTYPE, axis=1, div_mode=True)
        return key, value, descale


def inputs(tokens, heads, head_dim=256, page=128, fragmented=False, padding=0, offset=0, noncontiguous=False, seed=51):
    generator = torch.Generator().manual_seed(seed)
    hidden = head_dim * (2 if noncontiguous else 1)
    key, value = (
        torch.randn((tokens, heads, hidden), generator=generator, dtype=torch.bfloat16).npu()[..., :head_dim]
        for _ in range(2)
    )
    scale = torch.linspace(0.009, 0.045, heads, dtype=DESCALE_DTYPE).npu()
    blocks = max(32, 1 << ((tokens + page - 1) // page - 1).bit_length()) * 2
    slots = (
        torch.randperm(blocks * page - page, generator=generator)[:tokens] + page
        if fragmented
        else torch.arange(page, page + tokens)
    )
    index = ((slots // page).npu(), (slots % page).npu())
    numel = offset + blocks * (heads * page * (2 * head_dim + DESCALE_BYTES) + padding)
    raw = torch.full((numel,), 13, dtype=CACHE_DTYPE).npu()
    views = packet_views(raw[offset:], heads, head_dim, page, blocks, padding)
    return Inputs(key, value, scale, slots.npu(), index, raw, views, page)


def baseline(views, kv, index):
    key, value, descale = kv
    scatter_kv_payload(key, views[0], index)
    scatter_kv_payload(value, views[2], index)
    scatter_k_descale(descale, views[1], index)


def fused(views, kv, index):
    scatter_qfa_kv(*kv, views, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_ids", nargs="*")
    args = parser.parse_args()
    with (Path(__file__).parent / "data/cases.csv").open(newline="") as stream:
        cases = {
            row["case_id"]: dict(item.split("=") for item in row["attrs"].split(";"))
            for row in csv.DictReader(stream)
        }

    torch_npu.npu.set_device(0)
    warmup = torch.empty((128, 1024, 1024), device="npu", dtype=torch.float16)
    for case_id in args.case_ids or cases:
        case = cases[case_id]
        shape = [int(case[key]) for key in ("t", "h", "d", "p", "frag")]
        fixture = inputs(*shape)
        write = baseline if case["mode"] == "base" else fused
        write(fixture.views, fixture.quantize(), fixture.index)
        torch.npu.synchronize()
        print(case_id, flush=True)
        for _ in range(10):
            torch.argmax(warmup)
            torch.npu.synchronize()
            write(fixture.views, fixture.quantize(), fixture.index)
            torch.npu.synchronize()


if __name__ == "__main__":
    main()
