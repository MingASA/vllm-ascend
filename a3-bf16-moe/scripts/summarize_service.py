"""Summarize vLLM bench serve outputs and compare completed request lengths."""
import argparse
import csv
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path, nargs="+")
parser.add_argument("output", type=Path)
parser.add_argument("--candidate-arm", help="Select one candidate when a run compares multiple variants")
args = parser.parse_args()
metrics = ("median_tpot_ms", "p95_tpot_ms", "output_throughput", "mean_ttft_ms")
grouped = {}
paths = [path for root in args.results for path in sorted(root.glob("*-nz*/c*.json"))]
for path in paths:
    _, _, name = path.parent.name.partition("-")
    repo, _, layout = name.rpartition("-")
    arm = "baseline" if repo.startswith("baseline") else "candidate"
    if arm == "candidate" and args.candidate_arm is not None and repo != args.candidate_arm:
        continue
    concurrency = int(path.stem[1:])
    result = json.loads(path.read_text())
    assert result["completed"] == len(result["output_lens"]) == max(12, concurrency * 4), path
    assert all(length == 128 for length in result["output_lens"]), path
    grouped.setdefault((layout, concurrency, arm), []).append(result)
with args.output.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["layout", "concurrency", "metric", "baseline", "candidate", "change_pct", "baseline_runs", "candidate_runs"])
    for layout, concurrency in sorted({key[:2] for key in grouped}):
        base = grouped[layout, concurrency, "baseline"]
        candidate = grouped[layout, concurrency, "candidate"]
        for metric in metrics:
            before = statistics.median(item[metric] for item in base)
            after = statistics.median(item[metric] for item in candidate)
            writer.writerow([layout, concurrency, metric, before, after, 100 * (after / before - 1), len(base), len(candidate)])
