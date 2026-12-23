"""Job queue for the main experiments. Runs detached on the server: it keeps going when SSH, VS Code
or the laptop disconnects.

    .venv/bin/python scripts/queue_runs.py list   --sweep <sweep> [options]   # print every command, run nothing
    .venv/bin/python scripts/queue_runs.py start  --sweep <sweep> [options]   # start the queue in the background
    .venv/bin/python scripts/queue_runs.py status --sweep <sweep>
    .venv/bin/python scripts/queue_runs.py stop   --sweep <sweep>             # start no further job; running ones finish
    .venv/bin/python scripts/queue_runs.py cancel --sweep <sweep> --job NAME  # skip a job that has not started

Options of list/start: --gpus 5 6, --methods ..., --config, --min-free-gb, --set KEY=VALUE.

One worker per GPU takes the next job whose requirements are done. It first waits until its GPU has
--min-free-gb free in three checks one minute apart, and never touches other processes. After a
server reboot, or to retry failed jobs, run `start` again: finished jobs are kept and an interrupted
training continues from its last finished stage.

State and logs: <sweep>/queue/ (jobs.json, <job>.done / .failed / .running, logs/<job>.log)."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ["goated_lean_guard_measure", "goated_full", "finetune_supervised", "se2d", "dose_style"]
TRIES, POLL = 3, float(os.environ.get("QUEUE_POLL", 60))


def now():
    return datetime.now().strftime("%F %T")


def build_jobs(a):
    """[{name, cmds: [[...]], needs: [...], expect: file, gpu: bool}]. {GPU} is filled in by the worker."""
    sw, py = Path(a.sweep).resolve(), sys.executable
    s = lambda n: str(ROOT / "scripts" / n)
    sets = sum([["--set", x] for x in [f"teachers.dir={sw / 'teachers'}", "teachers.train=false", *a.set]], [])
    ab = lambda out, names, extra=(): [py, "-u", s("run_ablations.py"), "--config", str(Path(a.config).resolve()), *sets,
                                       "--set", "gpu.id={GPU}", *sum([["--set", x] for x in extra], []),
                                       "--into", str(out), "--only", *names]
    viz = lambda run, *x: [py, "-u", s("visualize.py"), "--run", str(run), *x]
    kl = lambda out, n: [[py, "-u", s("kl_analysis.py"), "--sweep", str(out), "--max-images", str(n)],
                         [py, "-u", s("kl_pairs.py"), "--sweep", str(out), "--max-images", str(n)]]
    guard = lambda out, m: [[py, s("guard_plots.py"), "--run", str(out / m)]] if "guard" in m else []
    jobs = []
    # 1. Rehearsal: the whole chain on a few real images, one epoch per stage. Nothing else starts if it fails.
    from goated.config import build_stages, load_config
    cfg = load_config(a.config, a.set)
    st = ", ".join(f"{{name: {x['name']}, teacher: {x['teacher']}, distill_on: [{', '.join(x['distill_on'])}], epochs: 1}}"
                   for x in build_stages(cfg))
    reh = sw / "queue" / "rehearsal"
    small = [f"protocol.stages=[{st}]", "data.max_images_per_split=16", "distill.eval_every=1", "distill.warmup_steps=0",
             "hparams.guard.log_every=2", "eda.enabled=false"]
    jobs.append({"name": "00_rehearsal", "needs": [], "gpu": True, "expect": None, "cmds": [
        ["ln", "-sfn", str(sw / "teachers"), str(reh / "teachers")],
        ab(reh, a.methods, small),
        *[c for m in a.methods for c in (viz(reh / m, "--max-images", "4", "--tsne-points", "300"), *guard(reh, m),
                                         [py, s("check_outputs.py"), "--run", str(reh / m)])],
        [py, s("compare_runs.py"), "--sweep", str(reh)], *kl(reh, 4),
        [py, s("check_outputs.py"), "--sweep", str(reh)]]})
    # 2. One training per method, then its figures and its output check.
    for i, m in enumerate(a.methods, 1):
        jobs.append({"name": f"{i:02d}_train_{m}", "needs": ["00_rehearsal"], "gpu": True, "expect": str(sw / m / "results.json"),
                     "cmds": [ab(sw, [m]), [py, s("check_outputs.py"), "--run", str(sw / m), "--records-only"]]})
    k = len(a.methods)
    for i, m in enumerate(a.methods, 1):
        jobs.append({"name": f"{k + i:02d}_figures_{m}", "needs": [f"{i:02d}_train_{m}"], "gpu": True, "expect": None,
                     "cmds": [viz(sw / m), *guard(sw, m), [py, s("check_outputs.py"), "--run", str(sw / m)]]})
    # 3. Comparison across methods.
    jobs.append({"name": f"{2 * k + 1:02d}_compare_and_kl", "needs": [j["name"] for j in jobs if "_figures_" in j["name"]],
                 "gpu": True, "expect": None, "cmds": [
                     ab(sw, a.methods), [py, s("compare_runs.py"), "--sweep", str(sw)], *kl(sw, 100),
                     [py, s("check_outputs.py"), "--sweep", str(sw)]]})
    return jobs


# ---------------------------------------------------------------------------------- state files
def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (ValueError, OSError):
        return False


def state(q, name):
    if (q / f"{name}.done").exists():
        return "done"
    if (q / f"{name}.cancelled").exists():
        return "cancelled"
    f = q / f"{name}.running"
    try:
        if f.exists() and alive(f.read_text().split()[0]):
            return "running"
    except (IndexError, FileNotFoundError):
        return "running"            # being written or removed right now
    return "failed" if (q / f"{name}.failed").exists() else "waiting"


def claim(q, name):
    f = q / f"{name}.running"
    if f.exists():
        f.unlink()                  # state() found its owner dead
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {now()}".encode())
    os.close(fd)
    return True


# ---------------------------------------------------------------------------------- worker
def free_gb(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out) / 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def wait_gpu(gpu, need, q):
    good, told = 0, 0.0
    while good < 3:
        if (q / "STOP").exists():
            return False
        free = free_gb(gpu)
        good = good + 1 if free >= need else 0
        if good == 0 and time.time() - told > 3600:
            print(f"[{now()}] GPU {gpu}: {free:.1f} GB free, waiting for {need:g} GB", flush=True)
            told = time.time()
        if good < 3:
            time.sleep(POLL)
    return True


def run_job(job, gpu, q):
    log = q / "logs" / f"{job['name']}.log"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    if job["name"] == "00_rehearsal":
        (q / "rehearsal").mkdir(exist_ok=True)
    with log.open("a") as f:
        for c in job["cmds"]:
            c = [x.replace("{GPU}", str(gpu)) for x in c]
            f.write(f"\n[{now()}] GPU {gpu}: {' '.join(c)}\n")
            f.flush()
            r = subprocess.run(c, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode:
                f.write(f"[{now()}] exit code {r.returncode}\n")
                # a failed output check is deterministic: repeating hours of work would not change it
                return "check" if any(x.endswith("check_outputs.py") for x in c) else "error"
        if job["expect"] and not Path(job["expect"]).exists():
            f.write(f"[{now()}] {job['expect']} was not written\n")
            return "error"
    return ""


def worker(a):
    q = Path(a.sweep).resolve() / "queue"
    jobs = json.loads((q / "jobs.json").read_text())
    print(f"[{now()}] worker for GPU {a.gpu} started (pid {os.getpid()})", flush=True)
    while not (q / "STOP").exists():
        st = {j["name"]: state(q, j["name"]) for j in jobs}
        for j in jobs:              # a job whose requirement failed or was cancelled can never run
            if st[j["name"]] == "waiting" and any(st[n] in ("failed", "cancelled") for n in j["needs"]):
                if j["name"].endswith("_compare_and_kl") and all(st[n] in ("done", "failed", "cancelled") for n in j["needs"]) \
                        and any(st[n] == "done" for n in j["needs"]):
                    continue        # compare whatever finished
                if not j["name"].endswith("_compare_and_kl") or all(st[n] in ("failed", "cancelled") for n in j["needs"]):
                    (q / f"{j['name']}.failed").write_text(f"{now()} a required job failed or was cancelled\n")
                    st[j["name"]] = "failed"
        over = lambda j: all(st[n] == "done" or (j["name"].endswith("_compare_and_kl") and st[n] in ("failed", "cancelled"))
                             for n in j["needs"])
        ready = [j for j in jobs if st[j["name"]] == "waiting" and over(j)]
        if not ready:
            if not any(s in ("waiting", "running") for s in st.values()):
                break
            time.sleep(POLL)
            continue
        if not wait_gpu(a.gpu, a.min_free_gb, q):
            break
        job = next((j for j in ready if state(q, j["name"]) == "waiting" and claim(q, j["name"])), None)
        if job is None:
            continue
        done = False
        for t in range(1, TRIES + 1):
            print(f"[{now()}] GPU {a.gpu}: {job['name']} (try {t}/{TRIES})", flush=True)
            err = run_job(job, a.gpu, q)
            if not err:
                done = True
                break
            print(f"[{now()}] {job['name']} failed, see queue/logs/{job['name']}.log", flush=True)
            if err == "check" or t < TRIES and not wait_gpu(a.gpu, a.min_free_gb, q):
                break
        (q / f"{job['name']}.{'done' if done else 'failed'}").write_text(now() + "\n")
        (q / f"{job['name']}.running").unlink(missing_ok=True)
        print(f"[{now()}] {job['name']}: {'done' if done else 'FAILED'}", flush=True)
    print(f"[{now()}] worker for GPU {a.gpu} ended", flush=True)


# ---------------------------------------------------------------------------------- commands
def workers(q):
    out = {}
    for f in q.glob("worker_gpu*.pid"):
        if alive(f.read_text().strip()):
            out[f.stem.removeprefix("worker_gpu")] = f.read_text().strip()
    return out


def show(jobs, q=None):
    for j in jobs:
        print(f"{state(q, j['name']) if q else 'planned':10} {j['name']}" + (f"   (after {', '.join(j['needs'])})" if j["needs"] else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["list", "start", "status", "stop", "cancel", "worker"])
    p.add_argument("--sweep", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "cs_idd_bdd_rain_hr15.yaml"))
    p.add_argument("--methods", nargs="+", default=MAIN)
    p.add_argument("--gpus", type=int, nargs="+", default=[5, 6])
    p.add_argument("--min-free-gb", type=float, default=24)
    p.add_argument("--set", action="append", default=[], help="config override for every training")
    p.add_argument("--job")
    p.add_argument("--gpu", type=int)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    q = Path(a.sweep).resolve() / "queue"
    if a.cmd == "worker":
        return worker(a)
    if a.cmd == "list":
        for j in build_jobs(a):
            print(f"\n{j['name']}" + (f"   (after {', '.join(j['needs'])})" if j["needs"] else ""))
            for c in j["cmds"]:
                print("  " + " ".join(c))
        return
    if a.cmd == "start":
        if workers(q):
            raise SystemExit(f"this queue is already running: {workers(q)} (GPU: pid)")
        from goated.config import build_stages, load_config, validate
        cfg = validate(load_config(a.config, a.set))
        miss = [s["teacher"] for s in build_stages(cfg) if not (Path(a.sweep) / "teachers" / f"{s['teacher']}.pt").exists()]
        if miss:
            raise SystemExit(f"missing teachers {miss} in {a.sweep}/teachers")
        (q / "logs").mkdir(parents=True, exist_ok=True)
        for f in [q / "STOP", *q.glob("*.failed")]:
            f.unlink(missing_ok=True)
        jobs = build_jobs(a)
        (q / "jobs.json").write_text(json.dumps(jobs, indent=2))
        for g in a.gpus:
            with (q / "logs" / f"worker_gpu{g}.log").open("a") as f:
                w = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--sweep", str(Path(a.sweep).resolve()),
                                      "--gpu", str(g), "--min-free-gb", str(a.min_free_gb)], cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)   # no terminal: SSH can close
            (q / f"worker_gpu{g}.pid").write_text(str(w.pid))
            print(f"worker for GPU {g}: pid {w.pid}, log {q / 'logs' / f'worker_gpu{g}.log'}")
        show(jobs, q)
    elif a.cmd == "status":
        print("workers (GPU: pid):", workers(q) or "none running")
        show(json.loads((q / "jobs.json").read_text()), q)
    elif a.cmd == "stop":
        (q / "STOP").touch()
        print("no further job will start; running jobs finish")
    elif a.cmd == "cancel":
        if a.job not in [j["name"] for j in json.loads((q / "jobs.json").read_text())]:
            raise SystemExit(f"unknown job {a.job}")
        if state(q, a.job) not in ("waiting", "failed"):
            raise SystemExit(f"{a.job} is {state(q, a.job)}")
        (q / f"{a.job}.cancelled").touch()
        print(f"{a.job} will be skipped")


if __name__ == "__main__":
    main()
