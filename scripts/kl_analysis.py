"""KL divergence between the students and the teachers, for every method of a sweep.

For every method folder in --sweep (holding student_stage_XX.pt), every saved student (after
each stage) and every domain's test split, measures per pixel
    KL(teacher_d || student) = sum_c p_t(c) * (log p_t(c) - log p_s(c))
where teacher_d is the domain's own teacher (the one the student learned that domain from),
at temperature 1 and at the distillation temperature. Inference only: no training.

    python scripts/kl_analysis.py --sweep runs/cs_idd_bdd_rain_hr/<stamp> --max-images 100

Writes <sweep>/kl_analysis/: kl_results.csv, kl_per_class.csv and the figures
  K1_kl_heatmap_<method>     stage x domain KL for each method
  K2_kl_over_stages          KL per domain across stages, methods compared
  K3_kl_final                final student vs own-domain teacher, per domain and method
  K4_kl_per_class            final student, per class (all domains pooled), methods compared
  K5_kl_vs_miou              every (method, stage, domain): KL against test mIoU
  K6_kl_maps_<domain>        pixel KL maps of the final students on one test image
  K7_kl_student_vs_all_teachers  final student vs every teacher on every domain
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from goated.config import build_stages, teacher_domains  # noqa: E402
from goated.data.dataset import make_loader, maybe_cache  # noqa: E402
from goated.data.discovery import discover_all  # noqa: E402
from goated.data.eda import colorize  # noqa: E402
from goated.engine.common import amp_ctx, get_device  # noqa: E402
from goated.engine.teachers import load_teacher, teacher_path  # noqa: E402
from goated.models.segmenter import Segmenter  # noqa: E402
from visualize import denorm  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "savefig.bbox": "tight"})
LABEL = {"goated_full": "GOATED", "dose_style": "DoSe", "se2d": "SE2D", "finetune_supervised": "Fine-tune",
         "kl_only": "KL only", "self_distillation": "Self-distillation"}


def save(fig, out, name, formats):
    for ext in formats:
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"[kl] {name}")


def own_teacher(cfg, d):
    for s in build_stages(cfg):
        if d in teacher_domains(cfg, s["teacher"]):
            return s["teacher"]
    return None


def kl_map(t_logits, s_logits, T):
    lt, ls = F.log_softmax(t_logits / T, 1), F.log_softmax(s_logits / T, 1)
    return (lt.exp() * (lt - ls)).sum(1) * (T * T)   # T^2 scaling, as in the distillation loss


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", required=True)
    p.add_argument("--methods", nargs="+", help="default: every folder with student_stage_01.pt")
    p.add_argument("--max-images", type=int, default=100, help="test images per domain (evenly spaced)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    a = p.parse_args()

    sw = Path(a.sweep)
    order = ["goated_full", "dose_style", "se2d", "finetune_supervised", "kl_only", "self_distillation"]
    found = sorted([d.name for d in sw.iterdir() if (d / "student_stage_01.pt").exists()],
                   key=lambda n: (order.index(n) if n in order else 99, n))
    methods = a.methods or found
    cfg = yaml.safe_load((sw / methods[0] / "resolved_config.yaml").read_text())
    stages = [s["name"] for s in build_stages(cfg)]
    doms = cfg["protocol"].get("eval_on") or list(cfg["domains"])
    C, ign = len(cfg["classes"]), cfg["ignore_index"]
    Td = float(cfg["distill"].get("temperature", 2.0))
    device = get_device(cfg)
    out = sw / "kl_analysis"
    out.mkdir(exist_ok=True)

    teachers = {t: load_teacher(cfg, t, device) for t in dict.fromkeys(own_teacher(cfg, d) for d in doms)
                if t and teacher_path(cfg, t).exists()}
    students = {}
    for m in methods:
        for i, st in enumerate(stages):
            pth = sw / m / f"student_stage_{i + 1:02d}.pt"
            if pth.exists():
                net = Segmenter({**cfg["models"]["student"], "pretrained": False}, C)
                net.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
                students[(m, st)] = net.to(device).eval()
    print(f"[kl] methods {methods}; {len(students)} students, teachers {list(teachers)}; T={Td}")

    splits = maybe_cache(cfg, discover_all(cfg))
    # sums: (method, stage, domain, teacher) -> [kl_T1, kl_Td, pixels]; per class for own teacher
    tot = {}
    cls = {}
    maps = {}
    for d in doms:
        rows = [r for r in splits[d].get("test", []) if r.mask]
        if a.max_images and len(rows) > a.max_images:
            rows = [rows[i] for i in np.linspace(0, len(rows) - 1, a.max_images).round().astype(int)]
        ld = make_loader(cfg, rows, "eval", shuffle=False, batch_size=a.batch_size)
        print(f"[kl] {d}: {len(rows)} images")
        first = True
        for b in ld:
            x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            valid = y != ign
            yv = y[valid]
            t_out = {}
            for t, net in teachers.items():
                with amp_ctx(True, device):
                    lg = net(x)
                t_out[t] = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            for key, net in students.items():
                with amp_ctx(True, device):
                    lg = net(x)
                s_lg = F.interpolate(lg.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
                for t, t_lg in t_out.items():
                    k1, kd = kl_map(t_lg, s_lg, 1.0), kl_map(t_lg, s_lg, Td)
                    acc = tot.setdefault((*key, d, t), [0.0, 0.0, 0])
                    acc[0] += float(k1[valid].sum()); acc[1] += float(kd[valid].sum()); acc[2] += int(valid.sum())
                    if t == own_teacher(cfg, d):
                        c = cls.setdefault((*key, d), [torch.zeros(C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64)])
                        c[0] += torch.bincount(yv, k1[valid].double(), minlength=C).cpu()
                        c[1] += torch.bincount(yv, minlength=C).double().cpu()
                        if first and key[1] == stages[-1]:
                            maps.setdefault(d, {"image": denorm(b["image"][0]), "gt": b["mask"][0].numpy(),
                                                "teacher": t_lg[0].argmax(0).cpu().numpy(), "kl": {}})
                            maps[d]["kl"][key[0]] = k1[0].cpu().numpy()
            first = False

    # ---------------- tables ----------------
    rows = []
    for (m, st, d, t), (k1, kd, n) in tot.items():
        rows.append({"method": m, "stage": st, "domain": d, "teacher": t, "own_teacher": t == own_teacher(cfg, d),
                     "kl_T1": k1 / max(n, 1), f"kl_T{Td:g}": kd / max(n, 1), "pixels": n})
    with open(out / "kl_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    crow = []
    for (m, st, d), (s, n) in cls.items():
        for c in range(C):
            crow.append({"method": m, "stage": st, "domain": d, "class": cfg["classes"][c],
                         "kl_T1": float(s[c] / n[c]) if n[c] else "", "pixels": int(n[c])})
    with open(out / "kl_per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0]))
        w.writeheader(); w.writerows(crow)

    own = lambda m, st, d: next((r["kl_T1"] for r in rows if r["method"] == m and r["stage"] == st
                                 and r["domain"] == d and r["own_teacher"]), np.nan)
    lab = lambda m: LABEL.get(m, m)

    # K1 heatmaps
    vmax = max(r["kl_T1"] for r in rows if r["own_teacher"])
    for m in methods:
        M = np.array([[own(m, st, d) for d in doms] for st in stages])
        fig, ax = plt.subplots(figsize=(1.4 * len(doms) + 2, 0.8 * len(stages) + 1.5))
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(len(stages)):
            for j in range(len(doms)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                            color="white" if M[i, j] > 0.55 * vmax else "#191919")
        ax.set_xticks(range(len(doms)), doms); ax.set_yticks(range(len(stages)), [f"after {s}" for s in stages])
        ax.set_xlabel("test domain (vs its own teacher)"); ax.grid(False)
        ax.set_title(f"{lab(m)}: KL(teacher || student), T=1  (lower = closer to teacher)")
        fig.colorbar(im, ax=ax, label="mean KL per pixel")
        save(fig, out, f"K1_kl_heatmap_{m}", a.formats)

    # K2 over stages
    fig, axes = plt.subplots(1, len(doms), figsize=(4 * len(doms), 3.4), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), doms):
        for i, m in enumerate(methods):
            ax.plot(range(1, len(stages) + 1), [own(m, st, d) for st in stages], marker="o", color=PAL[i], label=lab(m))
        ax.set_xticks(range(1, len(stages) + 1), stages, rotation=20); ax.set_title(f"tested on {d}")
    np.atleast_1d(axes)[0].set_ylabel("KL(teacher || student)"); np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("KL to each domain's own teacher across the sequence (rising = forgetting the teacher)", y=1.03)
    save(fig, out, "K2_kl_over_stages", a.formats)

    # K3 final
    fig, ax = plt.subplots(figsize=(1.8 * len(doms) + 2, 3.6))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        v = [own(m, stages[-1], d) for d in doms]
        bars = ax.bar(np.arange(len(doms)) + (i - (len(methods) - 1) / 2) * w, v, w * 0.95, color=PAL[i], label=lab(m))
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(range(len(doms)), doms); ax.set_ylabel("KL(teacher || student)")
    ax.set_title("Final student vs each domain's own teacher"); ax.legend(fontsize=8)
    save(fig, out, "K3_kl_final", a.formats)

    # K4 per class (final student, domains pooled)
    fig, ax = plt.subplots(figsize=(14, 3.8))
    for i, m in enumerate(methods):
        s = sum((cls[(m, stages[-1], d)][0] for d in doms if (m, stages[-1], d) in cls), torch.zeros(C, dtype=torch.float64))
        n = sum((cls[(m, stages[-1], d)][1] for d in doms if (m, stages[-1], d) in cls), torch.zeros(C, dtype=torch.float64))
        v = (s / n.clamp_min(1)).numpy()
        v[n.numpy() == 0] = np.nan
        ax.bar(np.arange(C) + (i - (len(methods) - 1) / 2) * w, v, w * 0.95, color=PAL[i], label=lab(m))
    ax.set_xticks(range(C), cfg["classes"], rotation=45, ha="right"); ax.set_ylabel("KL(teacher || student)")
    ax.set_title("Final student, per class (all test domains pooled, own-domain teacher)"); ax.legend(fontsize=8)
    save(fig, out, "K4_kl_per_class", a.formats)

    # K5 KL vs mIoU
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, m in enumerate(methods):
        rp = sw / m / "results.json"
        if not rp.exists():
            continue
        R = json.loads(rp.read_text())["R"]
        xs, ys = [], []
        for row in R:
            for d in doms:
                k = own(m, row["stage"], d)
                if np.isfinite(k) and d in row:
                    xs.append(k); ys.append(row[d])
        ax.scatter(xs, ys, s=28, color=PAL[i], label=lab(m), edgecolor="white", linewidth=0.8)
    ax.set_xlabel("KL(teacher || student)"); ax.set_ylabel("test mIoU (%)")
    ax.set_title("Every method / stage / domain: KL against mIoU"); ax.legend(fontsize=8)
    save(fig, out, "K5_kl_vs_miou", a.formats)

    # K6 maps
    colors = np.array(cfg["colors"], dtype=np.uint8)
    for d, g in maps.items():
        ms = [m for m in methods if m in g["kl"]]
        vm = max(float(np.percentile(g["kl"][m], 99)) for m in ms)
        fig, axes = plt.subplots(1, 3 + len(ms), figsize=(3.4 * (3 + len(ms)), 2.4))
        axes[0].imshow(g["image"]); axes[0].set_title("image")
        axes[1].imshow(colorize(g["gt"], colors, cfg["ignore_index"])); axes[1].set_title("ground truth")
        axes[2].imshow(colorize(g["teacher"], colors, cfg["ignore_index"])); axes[2].set_title("teacher")
        for ax, m in zip(axes[3:], ms):
            im = ax.imshow(g["kl"][m], cmap="magma", vmin=0, vmax=vm); ax.set_title(f"KL: {lab(m)}")
        for ax in axes:
            ax.axis("off")
        fig.colorbar(im, ax=axes[-1], fraction=0.046)
        fig.suptitle(f"{d}: where the final students disagree with the teacher (brighter = higher KL)", y=1.05)
        save(fig, out, f"K6_kl_maps_{d}", a.formats)

    # K7 final student vs every teacher
    tl = list(teachers)
    fig, axes = plt.subplots(1, len(methods), figsize=(3.6 * len(methods), 3.4))
    for ax, m in zip(np.atleast_1d(axes), methods):
        M = np.array([[next((r["kl_T1"] for r in rows if r["method"] == m and r["stage"] == stages[-1]
                             and r["domain"] == d and r["teacher"] == t), np.nan) for d in doms] for t in tl])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=np.nanmax(M)); ax.grid(False)
        for i in range(len(tl)):
            for j in range(len(doms)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 * np.nanmax(M) else "#191919")
        ax.set_xticks(range(len(doms)), doms, rotation=30); ax.set_yticks(range(len(tl)), [f"T:{t}" for t in tl])
        ax.set_title(lab(m))
    fig.suptitle("Final student vs every teacher, on every test domain: KL(teacher || student)", y=1.04)
    save(fig, out, "K7_kl_student_vs_all_teachers", a.formats)
    print(f"[kl] done: {out}")


if __name__ == "__main__":
    main()
