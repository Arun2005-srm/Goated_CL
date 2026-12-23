"""Plot cos(g_KD, g_replay) over training, per stage and block, from a run's guard_log.csv.

    python scripts/guard_plots.py --run runs/<sweep>/<stamp>/goated_lean_guard

Writes RG1_guard_over_training.png to <run>/figures: one column per stage (the new dataset);
top row the mean cosine per logging window, bottom row the share of steps in conflict."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    a = p.parse_args()
    run = Path(a.run)
    with (run / "guard_log.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("guard_log.csv is empty: no stage after the first one has run yet")
    D = defaultdict(list)
    for r in rows:
        D[(r["stage"], r["block"])].append((int(r["step"]), float(r["cos_mean"]), 100 * float(r["conflict_rate"])))
    stages, blocks = list(dict.fromkeys(r["stage"] for r in rows)), list(dict.fromkeys(r["block"] for r in rows))
    fig, axes = plt.subplots(2, len(stages), figsize=(1.5 + 3.6 * len(stages), 5.2), squeeze=False, sharey="row",
                             sharex="col", layout="constrained")
    for j, s in enumerate(stages):
        for k, b in enumerate(blocks):
            step, cos, conf = zip(*D[(s, b)])
            for ax, y in ((axes[0, j], cos), (axes[1, j], conf)):
                ax.plot(step, y, color=PAL[k % len(PAL)], lw=2, label=b)
        axes[0, j].axhline(0, color="#666666", lw=1)
        axes[1, j].axhline(50, color="#666666", lw=1, ls=":")
        axes[0, j].set_title(f"learning {s}", fontsize=10)
        axes[1, j].set_xlabel("training step in this stage")
        axes[1, j].set_ylim(0, 100)
        for ax in axes[:, j]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("cos(g_KD, g_replay)\nbelow 0 = conflict")
    axes[1, 0].set_ylabel("steps in conflict (%)\ndotted: chance level")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=len(blocks), frameon=False)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "RG1_guard_over_training.png", dpi=200)
    print(out / "RG1_guard_over_training.png")


if __name__ == "__main__":
    main()
