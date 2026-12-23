"""Do distillation and replay gradients conflict at all? Measured on saved students, no training.

For every stage change of a finished sweep (e.g. cityscapes -> idd) the next stage's teacher and
new-domain images give g_KD (and g_PL, the pseudo-label CE gradient), and images of each earlier
domain with that domain's own teacher as pseudo-label give the replay gradient g_R, exactly as in
the training step (same crops, same concatenated batch, same losses). Nothing is updated.

  start  the student saved before the new stage: what the guard would see at its first steps
  end    the student saved after the new stage

  python scripts/guard_check.py --sweep runs/cs_idd_bdd_rain_hr/<stamp>

Reading it. Two unrelated gradients in a space this large have a cosine near 0 and a random sign,
so a conflict rate near 50% alone means nothing. Look at removed_frac = mean(max(0, -cos)), the
share of |g_KD| the guard would remove, and at cos_mean against its standard error cos_se.
replay_self_cos is the cosine between the replay gradients of two disjoint halves of the replay
images: if it is low, g_R is noisy and hparams.guard.ref_momentum or a larger replay batch is needed.

Writes <sweep>/guard_check_<method>/: guard_check.csv (every batch), guard_check_summary.json,
GC1_conflict.png."""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from goated.components.losses import multi_source_kd, pseudo_label_ce, supervised_ce  # noqa: E402
from goated.components.replay_guard import dots, grads, param_blocks  # noqa: E402
from goated.config import build_stages  # noqa: E402
from goated.data.dataset import make_loader, maybe_cache  # noqa: E402
from goated.data.discovery import discover_all  # noqa: E402
from goated.engine.common import amp_ctx, configure_runtime, get_device, seed_all  # noqa: E402
from goated.engine.teachers import load_teacher, teacher_path  # noqa: E402
from goated.models.segmenter import Segmenter  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SCALE = 4096.0   # keeps fp16 gradients from underflowing; cancels in every ratio


def cosine(a, b, groups):
    return dots(a, b, groups) / (dots(a, a, groups) * dots(b, b, groups)).sqrt().clamp_min(1e-300)


def endless(loader):
    while True:
        yield from loader


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", required=True)
    p.add_argument("--method", default="goated_full", help="sweep subfolder holding student_stage_XX.pt")
    p.add_argument("--batches", type=int, default=40, help="batches per (stage change, old domain, student)")
    p.add_argument("--replay-images", type=int, nargs="+", default=[2, 4])
    p.add_argument("--points", nargs="+", default=["start", "end"], choices=["start", "end"])
    p.add_argument("--gpu", type=int, help="GPU index (default: the run's own setting)")
    p.add_argument("--set", action="append", default=[], help="key.path=value on the run's saved config")
    p.add_argument("--out")
    a = p.parse_args()
    t0 = time.time()
    sw = Path(a.sweep)
    run = sw / a.method
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
    for item in a.set:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        cur = cfg
        for k in path:
            cur = cur.setdefault(k, {})
        cur[last] = yaml.safe_load(value)
    if a.gpu is not None:
        cfg.setdefault("gpu", {})["id"] = a.gpu
    if (sw / "teachers").is_dir():
        cfg["teachers"]["dir"] = str(sw / "teachers")
    dev = get_device(cfg)              # pins one GPU before CUDA starts
    configure_runtime(cfg)
    seed_all(cfg["seed"])
    stages = build_stages(cfg)
    ckpt = {i: run / f"student_stage_{i + 1:02d}.pt" for i in range(len(stages))}
    missing = [str(f) for f in ckpt.values() if not f.exists()] + \
              [str(teacher_path(cfg, s["teacher"])) for s in stages if not teacher_path(cfg, s["teacher"]).exists()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    out = Path(a.out) if a.out else sw / f"guard_check_{a.method}"
    out.mkdir(parents=True, exist_ok=True)
    splits = maybe_cache(cfg, discover_all(cfg))
    T, ign = cfg["distill"]["temperature"], cfg["ignore_index"]
    h, W = cfg["hparams"], cfg["hparams"]["weights"]
    nmax = max(a.replay_images)
    teachers = [load_teacher(cfg, s["teacher"], dev) for s in stages]
    amp = cfg["distill"]["amp"]

    def loader(si, bs):
        rows = [r for d in stages[si]["distill_on"] for r in splits[d]["train"]]
        return endless(make_loader(cfg, rows, "distill", shuffle=True, drop_last=True, batch_size=bs))

    rows = []
    for si in range(1, len(stages)):
        for point in a.points:
            student = Segmenter({**cfg["models"]["student"], "pretrained": False}, len(cfg["classes"])).to(dev)
            student.load_state_dict(torch.load(ckpt[si - 1 if point == "start" else si], map_location="cpu", weights_only=True))
            student.train()
            params, blocks, groups = param_blocks(student)
            for so in range(si):
                news, olds = loader(si, cfg["loader"]["batch_size"]), loader(so, nmax)
                for i in range(a.batches):
                    x, xo = next(news)["image"].to(dev), next(olds)["image"].to(dev)
                    with torch.no_grad(), amp_ctx(amp, dev):
                        t_p = torch.softmax(teachers[si](x).float(), 1)
                        t_fl = torch.softmax(teachers[si](x.flip(-1)).float(), 1).flip(-1)
                        conf, tgt = torch.softmax(teachers[so](xo).float(), 1).max(1)
                    tgt = tgt.masked_fill(conf < h["replay"]["confidence"], ign)
                    for n in a.replay_images:
                        with amp_ctx(amp, dev):
                            lg = student(torch.cat([x, xo[:n]]))
                        s_new, s_old = lg[: len(x)], lg[len(x):]
                        kd = multi_source_kd(s_new, [(t_p, W["teacher_kd"])], T, False, h["fusion"]["tau"])
                        pl = W["aug_pseudo"] * pseudo_label_ce(s_new, 0.5 * (t_p + t_fl), h["aug_pseudo"]["threshold"], ign)
                        rep = W["replay_ce"] * supervised_ce(s_old, tgt[:n], ign)
                        if not (pl.requires_grad and rep.requires_grad):
                            continue
                        halves = n == nmax and n >= 2
                        g_kd = grads(kd * SCALE, params)
                        g_pl = grads(pl * SCALE, params)
                        self_cos = None
                        if halves:
                            la, lb = supervised_ce(s_old[: n // 2], tgt[: n // 2], ign), supervised_ce(s_old[n // 2:], tgt[n // 2: n], ign)
                            if la.requires_grad and lb.requires_grad:
                                self_cos = cosine(grads(la * SCALE, params), grads(lb * SCALE, params), groups)
                        g_r = grads(rep * SCALE, params, keep_graph=False)
                        c = torch.stack([cosine(g_kd, g_r, groups), cosine(g_pl, g_r, groups), cosine(g_kd, g_pl, groups),
                                         dots(g_kd, g_kd, groups).sqrt() / SCALE, dots(g_r, g_r, groups).sqrt() / SCALE])
                        if not torch.isfinite(c).all():
                            continue
                        c = c.cpu().tolist()
                        sc = self_cos.cpu().tolist() if self_cos is not None else [None] * len(blocks)
                        for j, b in enumerate(blocks):
                            rows.append({"new": stages[si]["name"], "old": stages[so]["name"], "student": point,
                                         "replay_images": n, "batch": i, "block": b, "cos_kd_replay": c[0][j],
                                         "cos_pseudo_replay": c[1][j], "cos_kd_pseudo": c[2][j], "kd_norm": c[3][j],
                                         "replay_norm": c[4][j], "replay_self_cos": sc[j]})
                print(f"[guard-check] {stages[si]['name']} <- {stages[so]['name']} ({point} student) done, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if not rows:
        raise SystemExit("no usable batch (every pixel below the confidence thresholds?)")
    with (out / "guard_check.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cells = defaultdict(list)
    for r in rows:
        cells[(r["student"], r["new"], r["old"], r["replay_images"], r["block"])].append(r)
    summary = []
    for (pt, new, old, n, b), rs in cells.items():
        v = np.array([r["cos_kd_replay"] for r in rs])
        q = np.array([r["cos_pseudo_replay"] for r in rs])
        s = [r["replay_self_cos"] for r in rs if r["replay_self_cos"] is not None]
        summary.append({"student": pt, "new": new, "old": old, "replay_images": n, "block": b, "batches": len(v),
                        "cos_mean": float(v.mean()), "cos_se": float(v.std(ddof=1) / len(v) ** 0.5) if len(v) > 1 else None,
                        "conflict_rate": float((v < 0).mean()), "removed_frac": float(np.maximum(0, -v).mean()),
                        "pseudo_cos_mean": float(q.mean()), "pseudo_conflict_rate": float((q < 0).mean()),
                        "kd_pseudo_cos_mean": float(np.mean([r["cos_kd_pseudo"] for r in rs])),
                        "kd_over_replay_norm": float(np.median([r["kd_norm"] / max(r["replay_norm"], 1e-30) for r in rs])),
                        "replay_self_cos": float(np.mean(s)) if s else None})
    (out / "guard_check_summary.json").write_text(json.dumps(
        {"method": a.method, "sweep": str(sw), "gradient_steps_taken": 0, "cells": summary}, indent=2))
    print(f"\n{'student':7} {'new <- old':26} {'n':>2} {'block':11} {'cos':>7} {'±se':>6} {'conflict':>8} {'removed':>8} {'replay-self':>11}")
    for r in summary:
        se = f"{r['cos_se']:.3f}" if r["cos_se"] is not None else "n/a"
        sc = f"{r['replay_self_cos']:+.3f}" if r["replay_self_cos"] is not None else ""
        print(f"{r['student']:7} {r['new'] + ' <- ' + r['old']:26} {r['replay_images']:>2} {r['block']:11} {r['cos_mean']:+7.3f} "
              f"{se:>6} {100 * r['conflict_rate']:7.0f}% {100 * r['removed_frac']:7.1f}% {sc:>11}")
    figure(summary, out, a.points, a.replay_images[0])
    print(f"[guard-check] {out} ({(time.time() - t0) / 60:.1f} min)")


def figure(summary, out, points, n):
    """Mean cosine per block (columns) and new <- old pair (rows), one panel per student."""
    S = [r for r in summary if r["replay_images"] == n]
    pairs = list(dict.fromkeys((r["new"], r["old"]) for r in S))
    blocks = list(dict.fromkeys(r["block"] for r in S))
    points = [q for q in points if any(r["student"] == q for r in S)]
    lim = max(0.05, max(abs(r["cos_mean"]) for r in S))
    cmap = LinearSegmentedColormap.from_list("rb", ["#ec4647", "#f0f0f0", "#257de0"])   # red = conflict
    fig, axes = plt.subplots(1, len(points), figsize=(1 + 1.15 * len(blocks) * len(points) + 1.6, 1.6 + 0.55 * len(pairs)),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, pt in zip(axes[0], points):
        M = np.full((len(pairs), len(blocks)), np.nan)
        for r in S:
            if r["student"] == pt:
                i, j = pairs.index((r["new"], r["old"])), blocks.index(r["block"])
                M[i, j] = r["cos_mean"]
                ax.text(j, i, f"{r['cos_mean']:+.2f}\n{100 * r['removed_frac']:.0f}% cut", ha="center", va="center",
                        fontsize=7.5, color="#191919")
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(blocks)), blocks)
        ax.set_yticks(range(len(pairs)), [f"{x} ← {y}" for x, y in pairs])
        ax.set_title("Student before the new stage" if pt == "start" else "Student after the new stage", fontsize=10)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), label="mean cos(g_KD, g_replay)")
    fig.suptitle(f"New ← old dataset, {n} replay images. \"cut\" = share of the KD gradient the guard would remove", fontsize=9)
    fig.savefig(out / "GC1_conflict.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
