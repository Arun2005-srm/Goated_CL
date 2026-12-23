"""Check that an experiment's output files and figures exist, open, and agree with each other.

    python scripts/check_outputs.py --run <sweep>/goated_lean_guard_measure     # one experiment
    python scripts/check_outputs.py --sweep <sweep>                             # sweep-level figures and KL
    python scripts/check_outputs.py --run <run> --records-only                  # before the figures exist

Exits with 1 and lists every problem if something is missing, empty, blank, non-finite or
inconsistent. It checks files and numbers; whether a figure is easy to read is for a person."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from goated.config import build_stages, eval_domains  # noqa: E402

BAD = []


def ok(cond, msg):
    if not cond:
        BAD.append(msg)
    return cond


def rows(path):
    if not ok(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}"):
        return []
    with path.open(newline="") as f:
        r = list(csv.DictReader(f))
    ok(r, f"no rows: {path}")
    return r


def image(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    if not ok(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}"):
        return
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            im.thumbnail((400, 400))
            a = np.asarray(im)
        ok(a.std() > 1, f"blank image: {path}")
    except Exception as e:  # noqa: BLE001 - any decoding error is the finding
        ok(False, f"unreadable image: {path} ({e})")


def same(a, b, tol, msg):
    ok(abs(float(a) - float(b)) <= tol, f"{msg}: {float(a):.4f} vs {float(b):.4f}")


def check_run(run, records_only):
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
    stages, doms, classes = build_stages(cfg), eval_domains(cfg), cfg["classes"]
    if not ok((run / "results.json").is_file(), f"missing: {run / 'results.json'}"):
        return
    res = json.loads((run / "results.json").read_text())
    R = res["R"]
    ok([r["stage"] for r in R] == [s["name"] for s in stages], f"{run.name}: R has stages {[r['stage'] for r in R]}")
    ok(all(math.isfinite(r[d]) and 0 <= r[d] <= 100 for r in R for d in doms if d in r), f"{run.name}: R has bad values")
    doms = [d for d in doms if d in R[0]]
    same(res["final_avg_miou"], np.mean([R[-1][d] for d in doms]), 0.01, f"{run.name}: final average mIoU")
    # forgetting recomputed from R: best earlier value since the domain was learned minus the final one
    first = {}
    for i, s in enumerate(stages):
        for d in s["distill_on"]:
            first.setdefault(d, i)
    for d, v in res["forgetting"].items():
        same(v, max(r[d] for r in R[first[d]:-1]) - R[-1][d], 0.01, f"{run.name}: forgetting on {d}")
    for i, r in enumerate(rows(run / "miou_matrix.csv")):
        for d in doms:
            same(r[d], R[i][d], 0.01, f"{run.name}: miou_matrix.csv row {i + 1} {d}")
    h = rows(run / "history.csv")
    want = [(s["name"], str(e + 1)) for s in stages for e in range(s["epochs"])]
    ok([(r["stage"], r["epoch"]) for r in h] == want, f"{run.name}: history.csv has {len(h)} epochs, expected {len(want)}")
    ok(all(math.isfinite(float(r["train_loss"])) for r in h), f"{run.name}: non-finite training loss")
    for s in stages:
        last = [r for r in h if r["stage"] == s["name"]][-1:]
        ok(last and last[0].get("val_miou"), f"{run.name}: no validation in the last epoch of {s['name']}")
    pc = rows(run / "per_class_val_history.csv")
    ok({r["stage"] for r in pc} == {s["name"] for s in stages}, f"{run.name}: per_class_val_history.csv lacks stages")
    ok({r["class"] for r in pc} == set(classes), f"{run.name}: per_class_val_history.csv classes differ from the config")
    for i in range(len(stages)):
        f = run / f"student_stage_{i + 1:02d}.pt"
        ok(f.is_file() and f.stat().st_size > 10_000, f"missing or empty: {f}")
    diag = json.loads((run / "diagnostics.json").read_text())
    ok([d["stage"] for d in diag] == [s["name"] for s in stages], f"{run.name}: diagnostics.json lacks stages")
    audit = json.loads((run / "teacher_access_audit.json").read_text())
    ok(len(audit["stages"]) == len(stages), f"{run.name}: teacher_access_audit.json lacks stages")
    ok(audit["summary"]["gt_labels_used_in_any_loss"] == cfg["components"]["supervised_ce"], f"{run.name}: label audit differs from config")
    for n in ("miou_matrix.png", "forgetting_curve.png", "loss_curves.png", "training_curves.png", *(f"predictions_{d}.png" for d in doms)):
        image(run / n)
    guard = cfg["components"].get("replay_guard", False)
    if guard:
        g = rows(run / "guard_log.csv")
        ok({r["stage"] for r in g} == {s["name"] for s in stages[1:]}, f"{run.name}: guard_log.csv must cover every stage but the first")
        ok(all(-1.0001 <= float(r["cos_mean"]) <= 1.0001 for r in g), f"{run.name}: cosine outside [-1, 1]")
        if cfg["hparams"]["guard"]["when"] == "never":
            ok(all(float(r["act_rate"]) == 0 for r in g), f"{run.name}: the measuring run changed gradients")
    if records_only:
        return
    fig = run / "figures"
    names = ["A1_teacher_training_overview", *(f"A2_teacher_{s['teacher']}_curves" for s in stages),
             "B0_student_training_overview", "B1_student_loss", "B2_student_accuracy", "B3_student_val_metrics",
             "B4_student_seen_domains", "B5_student_forgetting_bwt", "B6_student_loss_terms", "B7_student_lr",
             "B8_per_class_val_iou_heatmap", "C1_test_miou_matrix", "C2_forgetting_curve", "C3_student_vs_teacher_and_forgetting",
             *(f"D1_confusion_{d}" for d in doms), *(f"D2_per_class_iou_across_stages_{d}" for d in doms),
             *(f"D3_class_forgetting_{d}" for d in doms if first.get(d, len(stages) - 1) < len(stages) - 1),
             "D4_per_class_iou_student_vs_teacher", "E1_reliability_diagrams", "E2_entropy_correct_vs_wrong", "E3_model_agreement",
             "F2_tsne_pixels_student_across_stages", "F3_tsne_images_by_domain", "G0_class_colour_legend",
             *(f"G1_predictions_{d}" for d in doms), *(["RG1_guard_over_training"] if guard else [])]
    for n in names:
        image(fig / f"{n}.png")
    # The figures' own inference must reproduce the test matrix (exact only if they used every test image).
    m = {(r["model"], r["domain"]): float(r["miou"]) for r in rows(fig / "tables" / "test_metrics_all_models.csv")}
    full = (fig / "tables" / "inference_images.json")
    info = json.loads(full.read_text()) if full.is_file() else {}
    for i, s in enumerate(stages):
        for d in doms:
            if not ok((f"student@{s['name']}", d) in m, f"{run.name}: figures lack student@{s['name']} on {d}"):
                continue
            if info.get(d, {}).get("used") == info.get(d, {}).get("available"):
                same(m[(f"student@{s['name']}", d)], R[i][d], 0.3, f"{run.name}: figure mIoU of student@{s['name']} on {d} vs results.json")


def check_sweep(sw):
    runs = sorted(f.parent for f in sw.glob("*/results.json"))
    ok(runs, f"no finished experiment in {sw}")
    c = {r["experiment"]: r for r in rows(sw / "figures" / "comparison.csv")}
    for r in runs:
        res = json.loads((r / "results.json").read_text())
        if ok(r.name in c, f"comparison.csv lacks {r.name}"):
            same(c[r.name]["avg_miou"], res["final_avg_miou"], 0.01, f"comparison.csv {r.name}")
    for n in ("compare_avg_miou", "compare_forgetting_bwt", "compare_per_domain", "compare_final_miou_heatmap", "compare_miou_over_stages"):
        image(sw / "figures" / f"{n}.png")
    cfg = yaml.safe_load((runs[0] / "resolved_config.yaml").read_text())
    doms, S = eval_domains(cfg), len(build_stages(cfg))
    for n in ("K2_kl_over_stages", "K3_kl_final", "K4_kl_per_class", "K5_kl_vs_miou", "K7_kl_student_vs_all_teachers",
              *(f"K1_kl_heatmap_{r.name}" for r in runs), *(f"K6_kl_maps_{d}" for d in doms)):
        image(sw / "kl_analysis" / f"{n}.png")
    for n in ("P2_kl_teachers", "P4_kl_final_models", "P1_kl_all_pairs_mean", *(f"P1_kl_all_pairs_{d}" for d in doms),
              *(f"P3_kl_stages_{r.name}" for r in runs)):
        image(sw / "kl_pairs" / f"{n}.png")
    p = rows(sw / "kl_pairs" / "kl_pairs.csv")
    n = len({r["p_row"] for r in p})
    ok(n == len({s["teacher"] for s in build_stages(cfg)}) + S * len(runs), f"kl_pairs.csv has {n} models")
    ok(len(p) == n * n * (len(doms) + 1), f"kl_pairs.csv has {len(p)} rows, expected {n * n * (len(doms) + 1)}")
    ok(all(math.isfinite(float(r["kl_p_q_nats"])) and float(r["kl_p_q_nats"]) >= 0 for r in p), "kl_pairs.csv has bad values")
    ok(all(float(r["kl_p_q_nats"]) == 0 for r in p if r["p_row"] == r["q_column"]), "KL of a model with itself is not 0")


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--run")
    a.add_argument("--sweep")
    a.add_argument("--records-only", action="store_true")
    a = a.parse_args()
    if not (a.run or a.sweep):
        raise SystemExit("give --run or --sweep")
    if a.run:
        check_run(Path(a.run), a.records_only)
    if a.sweep:
        check_sweep(Path(a.sweep))
    if BAD:
        print(f"[check] {len(BAD)} problem(s):\n  " + "\n  ".join(BAD))
        raise SystemExit(1)
    print("[check] all outputs present, readable and consistent")


if __name__ == "__main__":
    main()
