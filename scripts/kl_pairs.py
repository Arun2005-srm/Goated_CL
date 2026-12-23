"""KL divergence between every ordered pair of models: all teachers and every saved student (each
method, after each stage). Inference only, no training.

    python scripts/kl_pairs.py --sweep runs/cs_idd_bdd_rain_hr15/<stamp> --max-images 100
    python scripts/kl_pairs.py --sweep <sweep> --config <resolved_config.yaml> --methods      # teachers only

KL(p || q) = mean over labelled pixels of sum_c p(c) (log p(c) - log q(c)), at temperature 1, in
nats, measured at the models' output resolution (stride 4). In every matrix p is the row and q the
column. KL is not symmetric: M[a, b] and M[b, a] are two different numbers. The diagonal is 0.

Writes <sweep>/kl_pairs/: kl_pairs.csv (every domain and ordered pair) and
  P1_kl_all_pairs_<domain|mean>   every model against every model
  P2_kl_teachers                  teachers only, one panel per test domain
  P3_kl_stages_<method>           one method's students after each stage + teachers, per domain
  P4_kl_final_models              final student of every method + teachers, per domain"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from goated.config import build_stages, eval_domains, method_label, method_order  # noqa: E402
from goated.data.dataset import make_loader, maybe_cache  # noqa: E402
from goated.data.discovery import discover_all  # noqa: E402
from goated.engine.common import amp_ctx, get_device  # noqa: E402
from goated.engine.teachers import load_teacher, teacher_path  # noqa: E402
from goated.models.segmenter import Segmenter  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402


def pair_sums(logp):
    """logp [M, C, N] -> [M, M] sum over pixels of KL(row || column)."""
    p = logp.exp()
    ent = (p * logp).sum((1, 2))
    return ent[:, None] - p.flatten(1) @ logp.flatten(1).T


def heat(ax, M, rows, cols, norm, fs):
    im = ax.imshow(np.ma.masked_less_equal(M, 0), cmap="Blues", norm=norm)
    mid = np.sqrt(norm.vmin * norm.vmax) * 1.8
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "0" if rows[i] == cols[j] else "<.01" if M[i, j] < 0.01 else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=fs,
                    color="white" if M[i, j] > mid else "#191919")
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=fs + 1)
    ax.set_yticks(range(len(rows)), rows, fontsize=fs + 1)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", required=True)
    p.add_argument("--methods", nargs="*", help="default: every folder with student_stage_01.pt; empty = teachers only")
    p.add_argument("--config", help="resolved_config.yaml to use (default: the first method's)")
    p.add_argument("--max-images", type=int, default=100, help="test images per domain (evenly spaced)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--out")
    a = p.parse_args()
    t0 = time.time()
    sw = Path(a.sweep)
    methods = a.methods if a.methods is not None else \
        method_order(d.name for d in sw.iterdir() if (d / "student_stage_01.pt").exists())
    cpath = Path(a.config) if a.config else (sw / methods[0] / "resolved_config.yaml" if methods else None)
    if cpath is None:
        raise SystemExit("no trained students in the sweep: pass --config for a teachers-only run")
    cfg = yaml.safe_load(cpath.read_text())
    if (sw / "teachers").is_dir():
        cfg["teachers"]["dir"] = str(sw / "teachers")
    device = get_device(cfg)
    stages, doms, C = build_stages(cfg), eval_domains(cfg), len(cfg["classes"])
    nets, names, kind = [], [], []          # kind: ("teacher", name) or (method, stage index)
    for t in dict.fromkeys(s["teacher"] for s in stages):
        if teacher_path(cfg, t).exists():
            nets.append(load_teacher(cfg, t, device)); names.append(f"T {t}"); kind.append(("teacher", t))
    for m in methods:
        for i, s in enumerate(stages):
            f = sw / m / f"student_stage_{i + 1:02d}.pt"
            if f.exists():
                net = Segmenter({**cfg["models"]["student"], "pretrained": False}, C)
                net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                nets.append(net.to(device).eval()); names.append(f"{method_label(m)} @{s['name']}"); kind.append((m, i))
    n = len(nets)
    if n < 2:
        raise SystemExit("fewer than two models found")
    print(f"[kl-pairs] {n} models, {n * (n - 1)} ordered pairs, domains {doms}")
    out = Path(a.out) if a.out else sw / "kl_pairs"
    out.mkdir(parents=True, exist_ok=True)

    splits = maybe_cache(cfg, discover_all(cfg))
    K, npx = {}, {}
    with torch.no_grad():
        for d in doms:
            rows = [r for r in splits[d].get("test", []) if r.mask]
            if a.max_images and len(rows) > a.max_images:
                rows = [rows[i] for i in np.linspace(0, len(rows) - 1, a.max_images).round().astype(int)]
            if not rows:
                print(f"[kl-pairs] {d}: no labelled test images, skipped")
                continue
            tot, px = torch.zeros(n, n, dtype=torch.float64), 0
            for b in make_loader(cfg, rows, "eval", shuffle=False, batch_size=a.batch_size):
                x = b["image"].to(device, non_blocking=True)
                with amp_ctx(True, device):
                    lg = [net(x) for net in nets]
                logp = torch.stack([F.log_softmax(v.float(), 1) for v in lg])          # [M,B,C,h,w]
                y = F.interpolate(b["mask"][:, None].float(), size=logp.shape[-2:], mode="nearest")[:, 0].to(device)
                for i in range(x.shape[0]):
                    v = y[i] != cfg["ignore_index"]
                    if v.any():
                        tot += pair_sums(logp[:, i][:, :, v]).double().cpu()
                        px += int(v.sum())
            K[d], npx[d] = (tot / max(px, 1)).numpy(), px
            np.fill_diagonal(K[d], 0.0)
            print(f"[kl-pairs] {d}: {len(rows)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not K:
        raise SystemExit("no labelled test images in any domain")
    doms = list(K)
    if min(M[~np.eye(n, dtype=bool)].min() for M in K.values()) < -1e-3 or not all(np.isfinite(M).all() for M in K.values()):
        raise SystemExit("[kl-pairs] negative or non-finite KL: numerical problem, no figures written")
    for M in K.values():
        np.maximum(M, 0, out=M)
    mean = np.mean([K[d] for d in doms], 0)
    with (out / "kl_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "p_row", "q_column", "kl_p_q_nats", "pixels"])
        for d, M in [*K.items(), ("mean", mean)]:
            for i in range(n):
                for j in range(n):
                    w.writerow([d, names[i], names[j], f"{M[i, j]:.6f}", npx.get(d, sum(npx.values()))])

    off = np.concatenate([M[~np.eye(n, dtype=bool)] for M in K.values()])
    norm = LogNorm(max(off.min(), 1e-3), max(off.max(), 2e-3))      # one scale for every figure
    note = "KL(row || column), nats per pixel, T=1. Lower = more alike."

    def save(fig, name):
        for e in a.formats:
            fig.savefig(out / f"{name}.{e}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[kl-pairs] {name}")

    for d, M in [*K.items(), ("mean", mean)]:
        s = max(6.0, 0.42 * n + 2.5)
        fig, ax = plt.subplots(figsize=(s, s * 0.95), layout="constrained")
        im = heat(ax, M, names, names, norm, 5.5 if n > 12 else 7)
        for k in range(1, n):                                       # separators between model families
            if kind[k][0] != kind[k - 1][0]:
                ax.axhline(k - 0.5, color="#191919", lw=0.8)
                ax.axvline(k - 0.5, color="#191919", lw=0.8)
        ax.set_title(("Mean over the test domains" if d == "mean" else f"Test images of {d}") + f"\n{note}", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.6, label="KL (log colour scale)")
        save(fig, f"P1_kl_all_pairs_{d}")

    def panels(idx, title, name):
        if len(idx) < 2:
            return
        lab = [names[i] for i in idx]
        w = 0.5 * len(idx) + 1.8
        fig, axes = plt.subplots(1, len(doms), figsize=(w * len(doms) + 1, w + 0.8), squeeze=False, sharey=True,
                                 layout="constrained")
        for ax, d in zip(axes[0], doms):
            im = heat(ax, K[d][np.ix_(idx, idx)], lab, lab, norm, 6.5)
            ax.set_title(f"tested on {d}", fontsize=9)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, label="KL (log colour scale)")
        fig.suptitle(f"{title}. {note}", fontsize=10)
        save(fig, name)

    T = [i for i, k in enumerate(kind) if k[0] == "teacher"]
    panels(T, "Teachers against teachers", "P2_kl_teachers")
    for m in methods:
        panels(T + [i for i, k in enumerate(kind) if k[0] == m], f"{method_label(m)}: student after each stage, and the teachers",
               f"P3_kl_stages_{m}")
    if methods:
        last = [max((i for i, k in enumerate(kind) if k[0] == m), default=None) for m in methods]
        panels(T + [i for i in last if i is not None], "Final students and teachers", "P4_kl_final_models")
    print(f"[kl-pairs] done: {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
