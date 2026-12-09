"""Render the paired MoE kernel and AIC scalar medians from the msprof export."""

import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "data/qwen35-tp4-nz-1-msprof.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.labelcolor": "#344358",
    "axes.titlecolor": "#182838",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#B7C1CE",
    "xtick.color": "#52677E",
    "ytick.color": "#182838",
})
figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.65), sharex=True, sharey=True)
modes = [("count", "Count", "#536CF1"), ("key-value", "Key-value", "#007D75")]
for axis, title, metric, stages in zip(
    axes,
    ["Device kernel time", "AIC scalar time"],
    ["duration_us", "aic_scalar_us"],
    [("routing", "gmm1", "gmm2"), ("gmm1", "gmm2")],
    strict=True,
):
    axis.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=10)
    for (mode, label, color), offset in zip(modes, (-0.17, 0.17), strict=True):
        for stage in stages:
            value = median(
                float(row[metric]) for row in rows if row["stage"] == stage and row["mode"] == mode
            )
            y = ("routing", "gmm1", "gmm2").index(stage) + offset
            axis.barh(y, value, height=0.29, label=label, color=color)
            axis.text(value + 0.55, y, f"{value:.2f}", va="center", color="#25374A", fontsize=9)
    axis.set_xlim(0, 34)
    axis.set_ylim(2.55, -0.58)
    axis.set_xticks([0, 10, 20, 30])
    axis.set_yticks([0, 1, 2], labels=["Routing", "GMM1", "GMM2"])
    axis.set_xlabel("Median per sample (µs)", fontsize=9)
    axis.tick_params(axis="y", length=0, pad=7)
    axis.set_axisbelow(True)
    axis.xaxis.grid(color="#DDE5EC")

handles, names = axes[0].get_legend_handles_labels()
legend = dict(zip(names, handles))
figure.legend(legend.values(), legend.keys(), ncol=2, frameon=False, fontsize=9,
              loc="upper right", bbox_to_anchor=(0.969, 0.838))
figure.subplots_adjust(left=0.115, right=0.968, top=0.683, bottom=0.204, wspace=0.14)
figure.text(0.115, 0.918, "Key-value groups reduce both MoE projections", fontsize=16,
            fontweight="bold", color="#182838")
figure.text(0.115, 0.856, "Qwen3.5-35B-A3B TP4 shape · 1 token · BF16 NZ · Ascend 910C",
            fontsize=10, color="#344358")
figure.text(0.115, 0.053, "Ten samples per mode · Scalar time is part of kernel time",
            fontsize=8.5, color="#52677E")
figure.savefig(root / "profile.png", dpi=180, facecolor="white")
