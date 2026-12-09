"""Reproduce Ascend AllGather's unquantized expert chain with fixed BF16 weights."""

import argparse
import math

import torch
import torch_npu

# (expert count, hidden width, per-TP-rank intermediate width, routing top-k)
SHAPES = {
    "qwen3-tp1": (128, 2048, 768, 8),
    "qwen3-tp2": (128, 2048, 384, 8),
    "qwen35-tp2": (256, 2048, 256, 8),
    "qwen35-tp4": (256, 2048, 128, 8),
    "qwen35-tp4-k4": (256, 2048, 128, 4),
    "qwen397-tp8": (512, 4096, 128, 10),
    "limit-5120": (5120, 128, 64, 2),
    "limit-1024": (1024, 128, 64, 2),
}


def weight_pair(shape, layout):
    experts, hidden, intermediate, _ = SHAPES[shape]
    torch.npu.config.allow_internal_format = layout == "nz"
    torch.manual_seed(703)
    weights = tuple(
        torch.randn(experts, k, n, device="npu", dtype=torch.bfloat16).mul_(1 / math.sqrt(k))
        for k, n in ((hidden, 2 * intermediate), (intermediate, hidden))
    )
    if layout == "nz":
        weights = tuple(torch_npu.npu_format_cast(weight, 29) for weight in weights)
    return weights


def inputs(shape, tokens, pattern, seed=419):
    experts, hidden, _, top_k = SHAPES[shape]
    generator = torch.Generator().manual_seed(seed)
    if pattern == "random":
        ids = torch.rand(tokens, experts, generator=generator).topk(top_k).indices
    elif pattern == "balanced":
        ids = (torch.arange(tokens * top_k).reshape(tokens, top_k) + seed) % experts
    elif pattern == "hot":
        # Always include the highest-numbered expert. Replay uses a different set.
        ids = (torch.arange(top_k).expand(tokens, -1) + experts - top_k - seed % 5) % experts
    elif pattern == "skewed":
        ids = torch.rand(tokens, experts, generator=generator)
        ids[:, experts - top_k * 2 :] += 0.75
        ids = ids.topk(top_k).indices
    else:
        raise ValueError(pattern)
    scores = torch.rand(tokens, top_k, generator=generator).softmax(dim=-1)
    x = torch.randn(tokens, hidden, generator=generator, dtype=torch.bfloat16)
    return x.npu(), ids.to(torch.int32).npu(), scores.npu()


def route(x, ids, experts, mode):
    return torch_npu.npu_moe_init_routing_v2(
        x,
        ids,
        active_num=ids.numel(),
        expert_num=experts,
        expert_tokens_num_type=mode,
        expert_tokens_num_flag=True,
        active_expert_range=[0, experts],
        quant_mode=-1,
    )


def gmm(x, weight, groups, mode, hint=None):
    return torch_npu.npu_grouped_matmul(
        [x], [weight], group_list=groups, split_item=2, group_list_type=mode, group_type=0, tuning_config=hint
    )[0]


def chain(case_inputs, weights, mode, hint=None):
    x, ids, scores = case_inputs
    sorted_x, rows, groups, _ = route(x, ids, weights[0].shape[0], mode)
    groups = groups.to(torch.int64)
    up = gmm(sorted_x, weights[0], groups, mode, hint)
    activated = torch_npu.npu_swiglu(up, dim=-1)
    down = gmm(activated, weights[1], groups, mode, hint)
    out = torch_npu.npu_moe_token_unpermute(down, rows, probs=scores.to(down.dtype))
    return sorted_x, rows, groups, up, down, out


def compare(count, sparse, ids, experts):
    expected = torch.bincount(ids.cpu().flatten().long(), minlength=experts)
    torch.testing.assert_close(count[2].cpu(), expected, atol=0, rtol=0)
    active = expected.nonzero().flatten()
    values = sparse[2].cpu()
    torch.testing.assert_close(values[:len(active)], torch.stack((active, expected[active]), dim=1), atol=0, rtol=0)
    if len(active) < len(values):
        assert values[len(active), 1].item() == 0
    distances = []
    for index in (0, 1, 3, 4, 5):
        x = count[index].cpu()
        y = sparse[index].cpu()
        torch.testing.assert_close(x, y, atol=0, rtol=0)
        distances.append((x.float() - y.float()).abs().max().item())
    return len(active), distances


def validate(args):
    weights = weight_pair(args.shape, args.layout)
    print("runtime", torch.__version__, torch_npu.__version__, torch.npu.get_device_name(), flush=True)
    print("layout", [torch_npu.get_npu_format(weight) for weight in weights], flush=True)
    for tokens in args.tokens:
        for pattern in args.patterns:
            original = inputs(args.shape, tokens, pattern)
            expected = chain(original, weights, 1)
            candidate = chain(original, weights, 2)
            print("eager", tokens, pattern, compare(expected, candidate, original[1], weights[0].shape[0]), flush=True)
            if not args.graph:
                continue

            count_graph = torch.npu.NPUGraph()
            sparse_graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(count_graph):
                count_buffers = chain(original, weights, 1)
            with torch.npu.graph(sparse_graph):
                sparse_buffers = chain(original, weights, 2)
            for seed, replay_pattern in ((11, "balanced"), (25, "hot"), (91, "random"), (991, "skewed")):
                fresh = inputs(args.shape, tokens, replay_pattern, seed)
                eager = chain(fresh, weights, 1)
                for target, source in zip(original, fresh):
                    target.copy_(source)
                count_graph.replay()
                sparse_graph.replay()
                print("replay", tokens, replay_pattern,
                      compare(count_buffers, sparse_buffers, original[1], weights[0].shape[0]), flush=True)
                torch.testing.assert_close(eager[-1].cpu(), sparse_buffers[-1].cpu(), atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("layout", choices=("nd", "nz"))
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 15, 16, 32, 64])
    parser.add_argument("--patterns", nargs="+", default=["random", "balanced", "hot", "skewed"])
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--profile-probe", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    if args.profile_probe:
        weights = weight_pair(args.shape, args.layout)
        case_inputs = inputs(args.shape, args.tokens[0], args.patterns[0])
        warmup = torch.empty((128, 1024, 1024), dtype=torch.float16, device="npu")
        for mode in (1, 2):
            torch.argmax(warmup)
            torch.npu.synchronize()
            chain(case_inputs, weights, mode)
            torch.npu.synchronize()
    else:
        validate(args)


if __name__ == "__main__":
    main()
