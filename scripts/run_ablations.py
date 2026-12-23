"""Run baselines and a leave-one-out sweep over GOATED components, then tabulate results.

    python scripts/run_ablations.py --config configs/driving_dil.yaml                 # everything
    python scripts/run_ablations.py --config configs/driving_dil.yaml --only se2d goated_full
    python scripts/run_ablations.py --config configs/smoke.yaml --set eda.enabled=false

Teachers are shared (teachers.dir), so they are trained once and reused by every run.
"""
import argparse
import json
import subprocess
from datetime import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from goated.config import COMPONENTS, load_config  # noqa: E402

OFF = {k: False for k in COMPONENTS}

LEAN = {**OFF, "teacher_kd": True, "aug_pseudo_label": True, "exemplar_replay": True}

PRESETS = {
    # --- baselines -------------------------------------------------------------------------
    "kl_only":          {**OFF, "teacher_kd": True},
    "self_distillation": {**OFF, "teacher_kd": True, "old_student_kd": True, "_old_student_on": "all"},
    "se2d":             {**OFF, "teacher_kd": True, "old_student_kd": True, "_old_student_on": "external"},
    "dose_style":       {**OFF, "aug_pseudo_label": True, "old_student_kd": True, "exemplar_buffer": True,
                         "bn_layer_distill": True, "bn_domain_prototypes": True, "stochastic_restore": True,
                         "_old_student_on": "all"},
    "finetune_supervised": {**OFF, "supervised_ce": True},
    # --- full model --------------------------------------------------------------------------
    "goated_full": {},
    # --- lean model: only the parts the leave-one-out sweep supports -------------------------
    "goated_lean":       {**OFF, "teacher_kd": True, "aug_pseudo_label": True, "exemplar_replay": True},
    "goated_lean_trust": {**OFF, "teacher_kd": True, "aug_pseudo_label": True, "exemplar_replay": True,
                          "class_trust_kd": True},
    # --- replay-guarded distillation: lean + one gradient rule (component 15) ------------------
    # measure trains exactly like goated_lean and only logs cos(g_KD, g_R).
    "goated_lean_guard_measure": {**LEAN, "replay_guard": True, "_guard": {"when": "never"}},
    "goated_lean_guard":         {**LEAN, "replay_guard": True, "_guard": {"when": "conflict", "action": "project"}},
    "goated_lean_guard_drop":    {**LEAN, "replay_guard": True, "_guard": {"when": "conflict", "action": "drop"}},
    # control: same projection, at the rate of the finished goated_lean_guard run but at random steps
    "goated_lean_guard_random":  {**LEAN, "replay_guard": True, "_guard": {"when": "random", "action": "project"},
                                  "_rate_from": "goated_lean_guard"},
}
# Leave-one-out from the full model (dependencies switched off together).
LOO = {
    "teacher_echo": ["teacher_echo"],
    "exemplar_buffer": ["exemplar_buffer", "teacher_echo"],
    "old_student_kd": ["old_student_kd", "auto_domain_routing"],
    "stats_aware_prototypes": ["stats_aware_prototypes"],
    "bn_prototypes": ["bn_layer_distill", "bn_domain_prototypes", "stats_aware_prototypes"],
    "auto_domain_routing": ["auto_domain_routing"],
    "entropy_gated_fusion": ["entropy_gated_fusion"],
    "exemplar_replay": ["exemplar_replay"],
}
for name, comps in LOO.items():
    PRESETS[f"no_{name}"] = {c: False for c in comps}


def overrides(preset, root=None):
    out = []
    for k, v in preset.items():
        if k == "_old_student_on":
            out.append(f"hparams.old_student_on={v}")
        elif k == "_guard":
            out += [f"hparams.guard.{g}={x}" for g, x in v.items()]
        elif k == "_rate_from":
            if root is not None:
                out.append(f"hparams.guard.random_rate={(root / v / 'guard_summary.json').resolve().as_posix()}")
        else:
            out.append(f"components.{k}={str(v).lower()}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--into", help="existing sweep folder to resume (skips presets that already have results)")
    a = p.parse_args()
    base = load_config(a.config, a.set)
    # Each ablation sweep gets its own folder; pass --into <folder> to resume/extend a sweep.
    root = Path(a.into) if a.into else         Path(base["output_dir"]).parent / f"ablations_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    print(f"[ablations] output folder: {root.as_posix()}")
    names = a.only or list(PRESETS)
    failed = []
    for n in names:
        out_dir = root / n
        if (out_dir / "results.json").exists():
            print(f"[skip] {n}: results exist")
            continue
        src = PRESETS[n].get("_rate_from")
        if src and not (root / src / "results.json").exists():
            print(f"[skip] {n}: needs the finished {src} run of this sweep (it copies its on-rate)")
            continue
        # A run that stopped after a finished stage continues from its last.pt.
        last = out_dir / "last.pt"
        resume = ["--resume", str(last)] if last.exists() else []
        cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--config", a.config, *sum([["--set", s] for s in a.set], []),
               "--set", f"output_dir={out_dir.as_posix()}", "--exact-output-dir", *sum([["--set", s] for s in overrides(PRESETS[n], root)], []), *resume]
        print(f"\n######## {n} ########\n" + " ".join(cmd))
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode:
            print(f"[fail] {n} exited with {r.returncode}")
            failed.append(n)
    rows = []
    for n in names:
        f = root / n / "results.json"
        if f.exists():
            res = json.loads(f.read_text())
            rows.append((n, res["final_avg_miou"], res.get("avg_forgetting"), res.get("avg_bwt"), res["final_miou"]))
    if rows:
        doms = list(rows[0][4])
        lines = ["| run | " + " | ".join(doms) + " | avg mIoU | forgetting | BWT |",
                 "|---|" + "---|" * (len(doms) + 3)]
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
        for n, avg, fg, bwt, per in sorted(rows, key=lambda r: -r[1]):
            lines.append(f"| {n} | " + " | ".join(fmt(per[d]) for d in doms) + f" | {fmt(avg)} | {fmt(fg)} | {fmt(bwt)} |")
        (root / "ablation_table.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
