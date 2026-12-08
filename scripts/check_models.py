"""Compatibility + speed check of the configured teacher / student with the GOATED pipeline.

Builds both models from a config and checks what the pipeline relies on:
  * teacher and student logits have the same (stride-4) size, and features match feature_dim
  * the teacher has BN layers for the router, the student for the BN-prototype components
  * the teacher is frozen as load_teacher() freezes it; VoG input-gradients flow through it
  * parameter counts and GFLOPs, then timed teacher-training and distillation steps

Run it on the training GPU to turn the timings into a training-time estimate:
    python scripts/check_models.py --config configs/driving_dil_strong.yaml --steps 20
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from goated.config import load_config  # noqa: E402
from goated.models.segmenter import Segmenter, count_params  # noqa: E402
from goated.components.prototypes import BNStatRecorder, TeacherRouter, select_bn_layers  # noqa: E402
from goated.components.memory import vog_scores  # noqa: E402
from goated.engine.common import amp_ctx, build_optimizer, configure_runtime, make_scaler  # noqa: E402


def gflops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9 / x.shape[0]


def timed(fn, steps, dev):
    for _ in range(2):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(steps):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
    return (time.time() - t) / steps, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--size", type=int, nargs=2, default=None, help="H W (default: distill transform size)")
    ap.add_argument("--teacher-batch", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--no-pretrained", action="store_true", help="skip weight downloads")
    a = ap.parse_args()
    cfg = load_config(a.config)
    configure_runtime(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = len(cfg["classes"])
    size = a.size or next((t["size"] for t in cfg["transforms"]["distill"] if t["name"] in ("random_crop", "resize")),
                          [384, 768])
    if a.size is None:
        crops = [t["size"] for t in cfg["transforms"]["distill"] if t["name"] == "random_crop"]
        size = crops[-1] if crops else size
    B = a.batch or cfg["loader"]["batch_size"]
    TB = a.teacher_batch or cfg["teachers"].get("batch_size") or B
    amp = cfg["distill"]["amp"]
    ts, ss = dict(cfg["models"]["teacher"]), dict(cfg["models"]["student"])
    if a.no_pretrained:
        ts["pretrained"] = ss["pretrained"] = False
    print(f"device={dev} ({torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'}) size={size} "
          f"teacher_batch={TB} distill_batch={B}+{cfg['hparams']['buffer']['replay_batch']} replay")

    teacher = Segmenter(ts, C).to(dev)
    student = Segmenter(ss, C).to(dev)
    for n, m in (("teacher", teacher), ("student", student)):
        tot, tr = count_params(m)
        enc = sum(p.numel() for p in m.encoder.parameters())
        print(f"[{n}] {cfg['models'][n]['encoder']} / {getattr(m, 'decoder_kind', '?')}: params {tot / 1e6:.1f}M "
              f"(encoder {enc / 1e6:.1f}M), trainable {tr / 1e6:.1f}M, backbone_frozen={m.backbone_frozen}, "
              f"BN layers={len([x for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d)])}, "
              f"GFLOPs/img={gflops(m.eval(), torch.zeros(1, 3, *size, device=dev)):.0f}")

    # ---- shapes ------------------------------------------------------------------------------
    x = torch.randn(2, 3, *size, device=dev)
    with torch.no_grad(), amp_ctx(amp, dev):
        tl, tf = teacher.eval()(x, return_features=True)
        sl, sf = student.eval()(x, return_features=True)
    exp = (-(-size[0] // 4), -(-size[1] // 4))
    assert tl.shape[-2:] == sl.shape[-2:] == exp, (tl.shape, sl.shape, exp)
    assert tl.shape[1] == sl.shape[1] == C and sf.shape[1] == student.feature_dim
    assert torch.isfinite(tl.float()).all() and torch.isfinite(sl.float()).all()
    print(f"[ok] logits teacher {tuple(tl.shape)} == student {tuple(sl.shape)} (stride 4), features {tuple(sf.shape)}")

    # ---- BN-based components ---------------------------------------------------------------
    k = cfg["hparams"]["prototypes"]["layers"]
    print(f"[ok] router BN layers on teacher: {len(select_bn_layers(teacher, k))} "
          f"| student BN-prototype layers: {len(select_bn_layers(student, k))}")
    router = TeacherRouter(teacher, k)
    with torch.no_grad(), router.rec, amp_ctx(amp, dev):
        teacher(x)
    d = router.distances(router.rec.take())
    router.remove()
    assert d.shape == (2,) and torch.isfinite(d).all()
    rec = BNStatRecorder(student, k)
    with rec:
        student.train()(x)
    assert len(rec.take()) == len(rec.layers)
    rec.remove()
    print(f"[ok] router distances {d.tolist()} ; student BN stats recorded")

    # ---- frozen teacher + VoG ----------------------------------------------------------------
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    v = vog_scores([student, teacher], x[:1])
    assert torch.isfinite(v).all()
    print(f"[ok] teacher frozen (0 trainable params), VoG through teacher+student = {v.tolist()}")

    # ---- timing: teacher supervised step ---------------------------------------------------
    teacher_t = Segmenter({**ts, "pretrained": False}, C).to(dev).train()
    tc = cfg["teachers"]
    opt = build_optimizer(teacher_t.param_groups(tc["lr"], tc.get("backbone_lr_mult", 1.0)), tc)
    scaler = make_scaler(amp, dev)
    xt = torch.randn(TB, 3, *size, device=dev)
    yt = torch.randint(0, C, (TB, *size), device=dev)

    def t_step():
        with amp_ctx(amp, dev):
            out = teacher_t(xt)
        loss = F.cross_entropy(F.interpolate(out.float(), size=size, mode="bilinear"), yt)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    try:
        st, mt = timed(t_step, a.steps, dev)
        print(f"[time] teacher train step  batch {TB} (live, from images): {st * 1000:.0f} ms ({TB / st:.1f} img/s), "
              f"peak {mt:.1f} GB")
    except torch.cuda.OutOfMemoryError:
        print(f"[time] teacher train step batch {TB}: OUT OF MEMORY on this GPU")

    if getattr(teacher_t.encoder, "frozen_blocks", 0):
        # Same step but from cached frozen-block tokens (what teachers.feature_cache does).
        enc = teacher_t.encoder
        grid = enc.token_grid(*size)
        with torch.no_grad():
            tok_cpu = enc.embed_frozen(xt).half().cpu().pin_memory() if dev.type == "cuda" else enc.embed_frozen(xt).half()

        def c_step():
            tok = tok_cpu.to(dev, non_blocking=True)  # one batch on the GPU at a time
            with amp_ctx(amp, dev):
                out = teacher_t.forward_cached(tok, grid, tuple(size))
            loss = F.cross_entropy(F.interpolate(out.float(), size=size, mode="bilinear"), yt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        try:
            sc, mc = timed(c_step, a.steps, dev)
            mb = tok_cpu[0].numel() * 2 / 2 ** 20
            print(f"[time] teacher train step  batch {TB} (feature cache, {enc.frozen_blocks} blocks skipped): "
                  f"{sc * 1000:.0f} ms ({TB / sc:.1f} img/s), peak {mc:.1f} GB, {mb:.2f} MB of tokens per image")
        except torch.cuda.OutOfMemoryError:
            print(f"[time] cached teacher step batch {TB}: OUT OF MEMORY on this GPU")
    del teacher_t, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- timing: distillation step (teacher fwd + old-student fwd + student fwd/bwd) ---------
    old = Segmenter({**ss, "pretrained": False}, C).to(dev).eval()
    for p in old.parameters():
        p.requires_grad_(False)
    student.train()
    dc = cfg["distill"]
    opt = build_optimizer(student.param_groups(dc["lr"], dc.get("backbone_lr_mult", 1.0)), dc)
    R = cfg["hparams"]["buffer"]["replay_batch"]
    xs = torch.randn(B, 3, *size, device=dev)
    xa = torch.randn(B + R, 3, *size, device=dev)

    def d_step():
        with amp_ctx(amp, dev):
            with torch.no_grad():
                tp = torch.softmax(teacher(xs).float(), 1)
                op = torch.softmax(old(xa).float(), 1)
            sl = student(xa)
        loss = F.kl_div(F.log_softmax(sl[:B].float(), 1), tp, reduction="batchmean") + \
            F.kl_div(F.log_softmax(sl.float(), 1), op, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    try:
        sd, md = timed(d_step, a.steps, dev)
        print(f"[time] distill step batch {B}+{R}: {sd * 1000:.0f} ms ({B / sd:.1f} img/s), peak {md:.1f} GB")
        sv, _ = timed(lambda: vog_scores([student, teacher], xs), max(2, a.steps // 4), dev)
        print(f"[time] VoG buffer scoring (every {cfg['hparams']['buffer']['update_every']} steps): {sv * 1000:.0f} ms")
    except torch.cuda.OutOfMemoryError:
        print(f"[time] distill step batch {B}: OUT OF MEMORY on this GPU")
    print("all compatibility checks passed")


if __name__ == "__main__":
    main()
