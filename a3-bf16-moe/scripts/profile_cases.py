"""Run selected MoE cases under msprof on one 910C."""

import argparse
import csv
from pathlib import Path

import torch
import torch_npu

from moe_chain import chain, inputs, weight_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("case_ids", nargs="*")
    args = parser.parse_args()
    with args.cases.open(newline="") as stream:
        cases = {row["case_id"]: row["attrs"].split(":") for row in csv.DictReader(stream)}

    torch_npu.npu.set_device(0)
    warmup = torch.empty((128, 1024, 1024), dtype=torch.float16, device="npu")
    weight_key = None
    for case_id in args.case_ids or cases:
        layout, shape, tokens, pattern, mode = cases[case_id]
        if (shape, layout) != weight_key:
            weights = weight_pair(shape, layout)
            weight_key = (shape, layout)
        batch = inputs(shape, int(tokens), pattern)
        torch.npu.synchronize()
        print(case_id, flush=True)
        for _ in range(10):
            torch.argmax(warmup)
            torch.npu.synchronize()
            chain(batch, weights, int(mode))
            torch.npu.synchronize()


if __name__ == "__main__":
    main()
