"""Comparison figures across the experiments of one ablation sweep (scripts/run_ablations.py).

    python scripts/compare_runs.py --sweep runs/driving_dil_acdc/ablations_20261217-130000

Reads <sweep>/<experiment>/results.json and writes <sweep>/figures/:
  compare_avg_miou.png        final average mIoU per experiment (sorted)
  compare_forgetting_bwt.png  average forgetting and BWT per experiment
  compare_per_domain.png      final mIoU per domain, grouped by experiment
  compare_final_miou_heatmap.png  experiment x domain heatmap of final mIoU
  compare_miou_over_stages.png    average mIoU on seen domains after every stage
  comparison.csv              the numbers behind the figures
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FULL = "goated_full"


def load(sweep):
    runs = {}
    for f in sorted(Path(sweep).glob("*/results.json")):
        runs[f.parent.name] = json.loads(f.read_text())
    return runs


def colors(names):
    return ["#d62728" if n == FULL else "#2ca02c" if n.startswith("goated_lean") else "#1f77b4" if n.startswith("no_")
            else "#7f7f7f" for n in names]


def stage_order(run):
    """Domains in the order the student learned them (results.json may list them in config order)."""
    learned, st = run.get("first_learned_stage") or {}, [r["stage"] for r in run.get("R") or []]
    doms = list(run["final_miou"])
    return sorted(doms, key=lambda d: st.index(learned[d]) if learned.get(d) in st else len(st))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", required=True)
    a = p.parse_args()
    runs = load(a.sweep)
    if not runs:
        raise SystemExit(f"no results.json under {a.sweep}")
    out = Path(a.sweep) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(runs, key=lambda n: -runs[n]["final_avg_miou"])
    doms = stage_order(runs[names[0]])
    val = lambda n, k: runs[n].get(k) if runs[n].get(k) is not None else np.nan

    # avg mIoU
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(names) + 1.5))
    y = [runs[n]["final_avg_miou"] for n in names]
    ax.barh(names[::-1], y[::-1], color=colors(names)[::-1])
    for i, v in enumerate(y[::-1]):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("final average mIoU over all domains (%)")
    ax.set_title("Full GOATED (red), lean GOATED (green), leave-one-out (blue), baselines (grey)")
    ax.set_xlim(0, max(y) * 1.12)
    save(fig, out, "compare_avg_miou.png")

    # forgetting / BWT
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.4 * len(names) + 1.5), sharey=True)
    for ax, key, title in ((axes[0], "avg_forgetting", "average forgetting (lower is better)"),
                           (axes[1], "avg_bwt", "average BWT (higher is better)")):
        v = [val(n, key) for n in names]
        ax.barh(names[::-1], v[::-1], color=colors(names)[::-1])
        ax.set_title(title)
        ax.axvline(0, color="k", lw=0.5)
    save(fig, out, "compare_forgetting_bwt.png")

    # per-domain grouped bars
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(names)), 5))
    w = 0.8 / len(doms)
    x = np.arange(len(names))
    for i, d in enumerate(doms):
        ax.bar(x + i * w - 0.4 + w / 2, [runs[n]["final_miou"].get(d, np.nan) for n in names], w, label=d)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("final mIoU (%)")
    ax.legend(ncol=len(doms), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_title("Final mIoU per domain after the last stage", pad=26)
    save(fig, out, "compare_per_domain.png")

    # heatmap
    M = np.array([[runs[n]["final_miou"].get(d, np.nan) for d in doms] for n in names])
    fig, ax = plt.subplots(figsize=(1.3 * len(doms) + 3, 0.4 * len(names) + 1.5))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(doms)))
    ax.set_xticklabels(doms, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="w" if M[i, j] < np.nanmean(M) else "k")
    fig.colorbar(im, ax=ax, label="mIoU (%)")
    save(fig, out, "compare_final_miou_heatmap.png")

    # seen-domain average after each stage (from the R matrix)
    fig, ax = plt.subplots(figsize=(8, 5))
    others = itertools.cycle([c for c in plt.get_cmap("tab10").colors if c != plt.get_cmap("tab10").colors[3]])  # red = full model
    for n in names:
        R = runs[n].get("R") or []
        stages = [r["stage"] for r in R]
        learned = runs[n].get("first_learned_stage") or {}
        seen = [np.mean([r[d] for d in doms if d in r and learned.get(d) in stages[: k + 1]]) for k, r in enumerate(R)]
        if seen:
            ax.plot(stages, seen, marker="o", lw=2.5 if n == FULL else 1, color="#d62728" if n == FULL else next(others),
                    label=n, alpha=1 if n == FULL else 0.7)
    ax.set_ylabel("average test mIoU on domains seen so far (%)")
    ax.set_title("Accuracy on seen domains after every stage")
    ax.legend(fontsize=7, ncol=2)
    save(fig, out, "compare_miou_over_stages.png")

    with (out / "comparison.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["experiment", "avg_miou", "avg_forgetting", "avg_bwt", *doms])
        for n in names:
            wr.writerow([n, runs[n]["final_avg_miou"], runs[n].get("avg_forgetting"), runs[n].get("avg_bwt"),
                         *[runs[n]["final_miou"].get(d) for d in doms]])
    print(f"[compare] {len(names)} experiments -> {out}")


if __name__ == "__main__":
    main()
