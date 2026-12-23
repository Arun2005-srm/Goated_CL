"""Figures and reports: domain order, KL between model pairs, job queue bookkeeping."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from goated.config import build_stages, eval_domains, load_config  # noqa: E402


def test_domains_are_reported_in_the_order_they_are_learned():
    c = load_config(ROOT / "configs" / "cs_idd_bdd_rain_hr15.yaml")
    assert list(c["domains"]) == ["cityscapes", "bdd100k", "idd", "acdc_rain"]      # config order differs
    assert eval_domains(c) == [s["name"] for s in build_stages(c)] == ["cityscapes", "idd", "bdd100k", "acdc_rain"]


def test_compare_runs_orders_domains_of_old_results_by_stage():
    from compare_runs import stage_order
    run = {"final_miou": {"cityscapes": 1, "bdd100k": 2, "idd": 3}, "R": [{"stage": "cityscapes"}, {"stage": "idd"}, {"stage": "bdd100k"}],
           "first_learned_stage": {"cityscapes": "cityscapes", "bdd100k": "bdd100k", "idd": "idd"}}
    assert stage_order(run) == ["cityscapes", "idd", "bdd100k"]


def test_pairwise_kl_matches_torch_and_is_directed():
    from kl_pairs import pair_sums
    torch.manual_seed(0)
    lp = F.log_softmax(torch.randn(3, 5, 40) * 2, 1)
    K = pair_sums(lp)
    for i in range(3):
        for j in range(3):
            want = F.kl_div(lp[j], lp[i], log_target=True, reduction="sum")          # KL(i || j)
            assert K[i, j] == pytest.approx(float(want), abs=1e-3)
    assert abs(float(K[0, 1] - K[1, 0])) > 1e-2


def test_queue_states_and_claims(tmp_path):
    import queue_runs as qr
    assert qr.state(tmp_path, "j") == "waiting"
    assert qr.claim(tmp_path, "j") and qr.state(tmp_path, "j") == "running"
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()
    (tmp_path / "j.running").write_text(f"{dead.pid} x")
    assert qr.state(tmp_path, "j") == "waiting" and qr.claim(tmp_path, "j")          # its worker died: free again
    (tmp_path / "j.done").touch()
    assert qr.state(tmp_path, "j") == "done"
    assert qr.alive(os.getpid())


def test_queue_plan_covers_every_method_and_never_retrains_teachers(tmp_path):
    from argparse import Namespace
    import queue_runs as qr
    jobs = qr.build_jobs(Namespace(sweep=str(tmp_path), config=str(ROOT / "configs" / "cs_idd_bdd_rain_hr15.yaml"),
                                   methods=qr.MAIN, set=[]))
    train = [c for j in jobs for c in j["cmds"] if any(x.endswith("run_ablations.py") for x in c)]
    assert train and all("teachers.train=false" in c for c in train)
    names = [j["name"] for j in jobs]
    assert len(names) == len(set(names)) == 2 + 2 * len(qr.MAIN)
    assert all(n in names for j in jobs for n in j["needs"])
    json.dumps(jobs)
