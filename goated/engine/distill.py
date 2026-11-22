"""Phase 2: continual distillation of one student through the stage sequence.

At stage t only teacher T_t is available. Every component is a construction-time switch:
a disabled component builds nothing, runs no forward pass and contributes no gradient."""
from copy import deepcopy
from pathlib import Path
import time
import torch

from ..config import build_stages, teacher_domains
from ..data.dataset import make_loader
from ..models.segmenter import build_model, count_params
from ..components.losses import multi_source_kd, pseudo_label_ce, supervised_ce
from ..components.prototypes import BNStatRecorder, DomainPrototypeBank, TeacherRouter, layer_distance
from ..components.memory import DoSeReplayBuffer, OnlineVoG, StochasticRestore, entropy_scores
from .common import (Meter, amp_ctx, build_optimizer, build_scheduler, combine_metrics, evaluate,
                     format_epoch, make_scaler, trainable, write_json)
from .access import TeacherAccessGuard
from .reports import write_reports


class GoatedDistiller:
    def __init__(self, cfg, splits, device, eval_loaders, val_loaders=None):
        self.cfg, self.splits, self.device, self.eval_loaders = cfg, splits, device, eval_loaders
        self.val_loaders = val_loaders or {}
        self.best_val, self.learned_val, self.per_class_rows = {}, {}, []
        self.comp, self.hp = cfg["components"], cfg["hparams"]
        self.C, self.ign = len(cfg["classes"]), cfg["ignore_index"]
        self.T = cfg["distill"]["temperature"]
        self.domains = list(cfg["domains"])
        self.didx = {d: i for i, d in enumerate(self.domains)}
        self.out = Path(cfg["output_dir"])
        self.stages = build_stages(cfg)
        self.student = build_model(cfg["models"]["student"], self.C).to(device)
        self.old = None
        c, h = self.comp, self.hp
        uses_bn = c["bn_layer_distill"] or c["bn_domain_prototypes"]
        self.bank = DomainPrototypeBank("stats_aware" if c["stats_aware_prototypes"] else "ema",
                                        **h["prototypes"]["bank"]) if uses_bn else None
        self.buffer = DoSeReplayBuffer(h["buffer"]["size"], h["buffer"]["echo_topk"], h["buffer"]["echo_stride"],
                                       store_labels=c["supervised_ce"]) if c["exemplar_buffer"] else None
        self.R, self.history, self.start_stage = [], [], 0
        self.guard = TeacherAccessGuard(cfg, self.stages, self.out)
        total, trainable_n = count_params(self.student)
        write_json(self.out / "model_components.json", {
            "components": c, "student_arch": cfg["models"]["student"], "teacher_arch": cfg["models"]["teacher"],
            "student_params": total, "student_trainable": trainable_n,
            "task_order": [s["name"] for s in self.stages],
            "constructed": {"bn_prototype_bank": self.bank is not None and self.bank.mode,
                            "dose_replay_buffer": self.buffer is not None}})

    # ------------------------------------------------------------------ checkpointing
    def save(self, si):
        torch.save({"stage": si, "student": self.student.state_dict(),
                    "old": self.old.state_dict() if self.old is not None else None,
                    "bank": self.bank.state_dict() if self.bank else None,
                    "buffer": self.buffer.state_dict() if self.buffer else None,
                    "R": self.R, "history": self.history, "components": self.comp,
                    "task_order": [s["name"] for s in self.stages]}, self.out / "last.pt")

    def resume(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["components"] != self.comp:
            raise ValueError("Resume needs the same component switches as the checkpoint")
        done = ck["stage"] + 1
        order = [s["name"] for s in self.stages]
        if "task_order" in ck and ck["task_order"][:done] != order[:done]:
            raise ValueError(f"Resume needs the same task order: checkpoint {ck['task_order']}, config {order}")
        self.student.load_state_dict(ck["student"])
        if ck["old"] is not None:
            self.old = deepcopy(self.student)
            self.old.load_state_dict(ck["old"])
            self._freeze(self.old)
        for obj, key in ((self.bank, "bank"), (self.buffer, "buffer")):
            if obj is not None and ck.get(key) is not None:
                obj.load_state_dict(ck[key])
        self.R, self.history, self.start_stage = ck["R"], ck["history"], done
        print(f"[resume] continuing at stage {self.start_stage + 1}/{len(self.stages)}")

    @staticmethod
    def _freeze(m):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ routing
    @torch.no_grad()
    def _calibrate_router(self, teacher, stage, loader):
        h = self.hp["routing"]
        router = TeacherRouter(teacher, self.hp["prototypes"]["layers"], h["z"], h["sharpness"])
        own = teacher_domains(self.cfg, stage["teacher"])
        rows = [r for d in own for r in self.splits[d]["train"]]
        src = f"teacher domains {own}"
        cal_loader = make_loader(self.cfg, rows, "distill", shuffle=True) if rows else loader
        if not rows:
            src = "distillation data (teacher domains unknown)"
        dists = []
        for i, b in enumerate(cal_loader):
            if i >= h["calib_batches"]:
                break
            with router.rec, amp_ctx(self.cfg["distill"]["amp"], self.device):
                teacher(b["image"].to(self.device))
            dists.append(router.distances(router.rec.take()).cpu())
        router.calibrate(dists, src)
        print(f"[router] calibrated on {src}: d={router.mu:.4f}±{router.sd:.4f}")
        return router

    # ------------------------------------------------------------------ one stage
    def run_stage(self, si, stage):
        cfg, c, h, dev = self.cfg, self.comp, self.hp, self.device
        dc = cfg["distill"]
        bh = h["buffer"]
        print(f"\n=== Stage {si + 1}/{len(self.stages)}: {stage['name']} | teacher={stage['teacher']} "
              f"| distill_on={stage['distill_on']} | external={stage['external']} ===")
        need_teacher = c["teacher_kd"] or c["aug_pseudo_label"] or c["teacher_echo"] \
            or (c["exemplar_buffer"] and bh["priority"] == "entropy") or c["auto_domain_routing"]
        # Only T_t, only now: the guard refuses any other teacher and verifies release afterwards.
        if need_teacher:
            teacher = self.guard.load(si, stage, dev)
        else:
            teacher = None
            self.guard.begin_without_teacher(si, stage)
        self.guard.note_labels(c["supervised_ce"])
        rows = [r for d in stage["distill_on"] for r in self.splits[d]["train"]]
        loader = make_loader(cfg, rows, "distill", shuffle=True, drop_last=True)
        groups = self.student.param_groups(dc)
        params = trainable(groups)
        opt = build_optimizer(groups, dc)
        sched = build_scheduler(opt, dc, stage["epochs"] * len(loader))
        scaler = make_scaler(dc["amp"], dev)
        old_on = self.old is not None
        external_ids = {self.didx[d] for d in stage["external"]}
        router = self._calibrate_router(teacher, stage, loader) if (c["auto_domain_routing"] and c["old_student_kd"]
                                                                      and old_on) else None
        if router is not None:
            self.guard.note_router(router.calibrated_on)
        k_layers = h["prototypes"]["layers"]
        s_rec = BNStatRecorder(self.student, k_layers) if self.bank else None
        o_rec = BNStatRecorder(self.old, k_layers) if (self.bank and c["bn_layer_distill"] and old_on) else None
        restore = StochasticRestore(self.student, h["restore"]["p"]) if c["stochastic_restore"] else None
        vog = OnlineVoG(self.student, bh["vog_checkpoints"]) if (self.buffer is not None and bh["priority"] == "vog") else None
        W = h["weights"]
        route_log = {}
        self.student.train()
        step = 0
        for ep in range(stage["epochs"]):
            t0, agg, n_replay = time.time(), {}, 0
            meter = Meter(self.ign)
            for b in loader:
                x = b["image"].to(dev, non_blocking=True)
                y_gt = b["mask"].to(dev, non_blocking=True)  # measurement only (train acc)
                y = y_gt if c["supervised_ce"] else None       # the only label tensor a loss may see
                dom = torch.as_tensor(b["domain"], device=dev)
                B = x.shape[0]
                losses = {}
                with amp_ctx(dc["amp"], dev):
                    with torch.no_grad():
                        t_p1 = None
                        if teacher is not None:
                            if router is not None:
                                with router.rec:
                                    t_logits = teacher(x)
                                r_ext = router.score(router.distances(router.rec.take()))
                            else:
                                t_logits = teacher(x)
                            t_p1 = torch.softmax(t_logits.float(), 1)
                            if c["aug_pseudo_label"]:
                                t_flip = torch.softmax(teacher(x.flip(-1)).float(), 1).flip(-1)
                                t_aug = 0.5 * (t_p1 + t_flip)
                        o_p1 = torch.softmax(self.old(x).float(), 1) if (old_on and c["old_student_kd"]) else None
                    if s_rec is not None:
                        with s_rec:
                            s_cur = self.student(x)
                        s_stats = s_rec.take()
                    else:
                        s_cur = self.student(x)

                # ---- current batch: teacher + old student (routed) -------------------------
                if router is None:
                    if h["old_student_on"] == "all":
                        r_ext = torch.ones(B, device=dev)
                    else:
                        r_ext = torch.tensor([float(int(d) in external_ids) for d in dom], device=dev)
                if old_on and c["old_student_kd"]:
                    for d in dom.unique().tolist():
                        route_log.setdefault(self.domains[d], []).append(float(r_ext[dom == d].mean()))
                sources = []
                if c["teacher_kd"]:
                    sources.append((t_p1, W["teacher_kd"]))
                if old_on and c["old_student_kd"]:
                    sources.append((o_p1, W["old_student_kd"] * r_ext.view(-1, 1, 1, 1)))
                if sources:
                    losses["kd_current"] = multi_source_kd(s_cur, sources, self.T, c["entropy_gated_fusion"],
                                                           h["fusion"]["tau"])
                if c["aug_pseudo_label"]:
                    losses["aug_pseudo"] = W["aug_pseudo"] * pseudo_label_ce(s_cur, t_aug, h["aug_pseudo"]["threshold"], self.ign)
                if c["supervised_ce"]:
                    losses["ce"] = W["ce"] * supervised_ce(s_cur, y, self.ign)

                # ---- BN domain prototypes on the current batch -----------------------------
                if self.bank is not None:
                    if c["bn_domain_prototypes"]:
                        bn = self._bn_domain(s_stats, dom)
                        if bn is not None:
                            losses["bn_domain"] = W["bn_domain"] * bn
                    cur = [(mu.detach(), lv.detach()) for mu, lv in s_stats]
                    for d in dom.unique().tolist():
                        sel = dom == d
                        self.bank.update(self.domains[d], [(mu[sel], lv[sel]) for mu, lv in cur])

                loss = sum(losses.values()) if losses else torch.zeros((), device=dev)
                opt.zero_grad(set_to_none=True)
                if loss.requires_grad:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, dc.get("grad_clip", 5.0))
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                if restore is not None:
                    restore.step()

                # ---- DoSe memory: online VoG over the last k student checkpoints -----------
                if self.buffer is not None:
                    if vog is not None:
                        vog.snapshot()
                    if step % bh["update_every"] == 0 and (vog is None or vog.ready()):
                        if vog is not None:
                            pri = vog.scores(x, amp_ctx(dc["amp"], dev)).tolist()
                        else:
                            pri = entropy_scores(t_p1).tolist()
                        self.buffer.offer(stage["name"], x, dom.tolist(), pri,
                                          t_p1 if c["teacher_echo"] else None, y if c["supervised_ce"] else None)
                    # ---- DoSe replay: the whole memory, as its own step --------------------
                    if step > 0 and step % bh["replay_every"] == 0 and self.buffer.full():
                        for k, v in self._replay_step(stage, teacher, o_rec, s_rec, opt, scaler, params,
                                                      restore).items():
                            agg[k] = agg.get(k, 0.0) + v
                        n_replay += 1

                for k, v in losses.items():
                    agg[k] = agg.get(k, 0.0) + float(v)
                agg["total"] = agg.get("total", 0.0) + float(loss)
                meter.update(loss, s_cur.detach(), y_gt if (y_gt != self.ign).any() else None, t_p1)
                step += 1
            n = max(len(loader), 1)
            per = lambda k: max(n_replay, 1) if k.endswith("_replay") else n  # replay terms: mean per replay step
            last = ep + 1 == stage["epochs"]
            do_eval = last or (ep + 1) % max(1, dc.get("eval_every", 1)) == 0
            rec = {"stage": stage["name"], "epoch": ep + 1, "sec": round(time.time() - t0, 1),
                   "lr": opt.param_groups[0]["lr"], **meter.result(),
                   **{f"loss_{k}": v / per(k) for k, v in agg.items()}}
            val, extra = None, {}
            if do_eval:
                val, extra = self._epoch_eval(si, stage, rec)
            extra = {"loss terms": " ".join(f"{k}={v / per(k):.4f}" for k, v in agg.items() if k != "total"), **extra}
            if route_log:
                extra["router external score"] = ", ".join(f"{d}={sum(v) / len(v):.3f}" for d, v in route_log.items())
            if self.buffer is not None:
                summ = self.buffer.summary()
                extra["DoSe memory"] = (f"{summ['size']}/{summ['capacity']} exemplars "
                                        f"{ {k: v['size'] for k, v in summ['per_stage'].items()} }, "
                                        f"{n_replay} replay steps this epoch")
            extra["lr / time"] = f"{rec['lr']:.2e} / {rec['sec']}s"
            self.history.append(rec)
            print(format_epoch(f"[{stage['name']}]", ep + 1, stage["epochs"], rec, val, cfg["classes"], extra,
                               cfg["metrics"].get("print_per_class", True)))

        for r in (s_rec, o_rec, router):
            if r is not None:
                r.remove()
        diag = {"stage": stage["name"],
                "routing_mean_external_score": {d: sum(v) / len(v) for d, v in route_log.items()} if route_log else None,
                "router_calibrated_on": router.calibrated_on if router else None,
                "prototype_bank": self.bank.summary() if self.bank else None,
                "buffer": self.buffer.summary() if self.buffer else None}
        print(f"[stage {stage['name']}] diagnostics: {diag}")
        del teacher, router, vog
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return diag

    def _bn_domain(self, s_stats, dom):
        """DoSe Eq. 7: per-image BN statistics vs. the prototype of the image's domain."""
        terms = []
        for d in dom.unique().tolist():
            name = self.domains[d]
            if self.bank.ready(name):
                sel = dom == d
                terms.append(self.bank.distance(name, [(mu[sel], lv[sel]) for mu, lv in s_stats]).sum())
        return torch.stack(terms).sum() / dom.shape[0] if terms else None

    def _replay_step(self, stage, teacher, o_rec, s_rec, opt, scaler, params, restore):
        """One optimisation step on the ENTIRE DoSe memory (gradient-accumulated over chunks).

        Targets per exemplar: its stored teacher echo; the live current teacher for exemplars of
        the current stage; the frozen old student for exemplars of past stages. BN-prototype
        losses as on the current batch, plus DoSe Eq. 6 (student vs. old student statistics) on
        past-stage exemplars only, so current-domain statistics stay free to adapt."""
        c, h, dev, dc, W = self.comp, self.hp, self.device, self.cfg["distill"], self.hp["weights"]
        chunks = self.buffer.chunks(h["buffer"]["replay_chunk"], self._input_size(), dev)
        total = sum(ch["image"].shape[0] for ch in chunks)
        old_on = self.old is not None
        opt.zero_grad(set_to_none=True)
        logs, past_stages, stepped = {}, set(), False
        for ch in chunks:
            xr, dr = ch["image"], ch["domain"]
            n = xr.shape[0]
            is_past = torch.tensor([float(s != stage["name"]) for s in ch["stages"]], device=dev)
            losses = {}
            with amp_ctx(dc["amp"], dev):
                with torch.no_grad():
                    t_p1 = torch.softmax(teacher(xr).float(), 1) if (teacher is not None and c["teacher_kd"]) else None
                    o_p1 = o_stats = None
                    if old_on and (c["old_student_kd"] or o_rec is not None):
                        if o_rec is not None:
                            with o_rec:
                                o_logits = self.old(xr)
                            o_stats = o_rec.take()
                        else:
                            o_logits = self.old(xr)
                        o_p1 = torch.softmax(o_logits.float(), 1)
                if s_rec is not None:
                    with s_rec:
                        s_rep = self.student(xr)
                    s_stats = s_rec.take()
                else:
                    s_rep = self.student(xr)
            rsrc = []
            if c["teacher_echo"] and "echo" in ch:
                rsrc.append((ch["echo"], W["echo"]))
                past_stages.update(s for s in ch["stages"] if s != stage["name"])
            if t_p1 is not None and bool((is_past < 1).any()):
                rsrc.append((t_p1, W["teacher_kd"] * (1 - is_past).view(-1, 1, 1, 1)))
            if o_p1 is not None and c["old_student_kd"] and bool(is_past.any()):
                rsrc.append((o_p1, W["old_student_kd"] * is_past.view(-1, 1, 1, 1)))
            if rsrc:
                losses["kd_replay"] = multi_source_kd(s_rep, rsrc, self.T, c["entropy_gated_fusion"], h["fusion"]["tau"])
            if c["supervised_ce"] and "label" in ch:
                losses["ce_replay"] = W["ce"] * supervised_ce(s_rep, ch["label"], self.ign)
            if self.bank is not None:
                if c["bn_domain_prototypes"]:
                    bn = self._bn_domain(s_stats, dr)
                    if bn is not None:
                        losses["bn_domain_replay"] = W["bn_domain"] * bn
                if o_stats is not None and bool(is_past.any()):
                    sel = is_past.bool()
                    terms = []
                    for d in dr[sel].unique().tolist():
                        m = sel & (dr == d)
                        name = self.domains[d]
                        scales = self.bank.scale(name, dev) if (c["stats_aware_prototypes"] and self.bank.ready(name)) else None
                        terms.append(layer_distance([(mu[m], lv[m]) for mu, lv in s_stats],
                                                    [(mu[m], lv[m]) for mu, lv in o_stats], scales,
                                                    self.bank.margin * 0.5).sum())
                    losses["bn_layer_replay"] = W["bn_layer"] * torch.stack(terms).sum() / int(sel.sum())
            if not losses:
                continue
            loss = W["replay"] * sum(losses.values()) * (n / total)
            if loss.requires_grad:
                scaler.scale(loss).backward()
                stepped = True
            for k, v in losses.items():
                logs[k] = logs.get(k, 0.0) + float(v) * n / total
        if stepped:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, dc.get("grad_clip", 5.0))
            scaler.step(opt)
            scaler.update()
            if restore is not None:
                restore.step()
        if past_stages:
            self.guard.note_echo(sorted(past_stages))
        return logs

    def _input_size(self):
        """Fixed distillation input size [H, W] (last resize/crop of transforms.distill)."""
        size = None
        for t in self.cfg["transforms"]["distill"]:
            if t["name"] in ("resize", "random_crop", "center_crop"):
                size = tuple(t["size"])
        if size is None:
            return tuple(self.buffer.items[0]["image"].shape[-2:])
        return size

    # ------------------------------------------------------------------ per-epoch validation
    def _seen_domains(self, si):
        seen = []
        for s in self.stages[: si + 1]:
            for d in [*s["distill_on"], *teacher_domains(self.cfg, s["teacher"])]:
                if d not in seen:
                    seen.append(d)
        return seen

    def _epoch_eval(self, si, stage, rec):
        """Validate on current-stage domains (headline + per-class table) and on every seen domain
        (per-domain mIoU, forgetting and BWT so far). Uses the held-out *val* split, never test."""
        cfg = self.cfg
        mode = cfg["metrics"].get("epoch_eval_domains", "seen")
        pool = self._seen_domains(si) if mode == "seen" else list(self.val_loaders)
        doms = [d for d in pool if d in self.val_loaders]
        if not doms:
            return None, {"val": "no labelled val split"}
        per = {d: evaluate(self.student, self.val_loaders[d], cfg, self.device, cfg["eval"].get("max_batches_epoch"),
                           boundary=cfg["metrics"].get("boundary", True), return_counts=True) for d in doms}
        cur = [d for d in stage["distill_on"] if d in per] or doms
        val = combine_metrics([per[d] for d in cur], cfg["classes"])
        first = {}
        for i, s in enumerate(self.stages[: si + 1]):
            for d in [*s["distill_on"], *teacher_domains(cfg, s["teacher"])]:
                first.setdefault(d, i)
        forg, bwt = {}, {}
        for d, m in per.items():
            if first.get(d, si) < si:
                forg[d] = max(self.best_val.get(d, m["miou"]), m["miou"]) - m["miou"]
                if d in self.learned_val:
                    bwt[d] = m["miou"] - self.learned_val[d]
        for d, m in per.items():
            self.best_val[d] = max(self.best_val.get(d, m["miou"]), m["miou"])
        avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        rec.update({"val_loss": val["loss"], "val_acc": val["pixel_acc"], "val_miou": val["miou"], "val_mf1": val["mf1"],
                    "val_biou": val.get("biou"), "seen_avg_miou": avg([m["miou"] for m in per.values()]),
                    "forgetting": avg(list(forg.values())), "bwt": avg(list(bwt.values())),
                    **{f"val_miou_{d}": m["miou"] for d, m in per.items()}})
        for c in cfg["classes"]:
            self.per_class_rows.append({"stage": stage["name"], "epoch": rec["epoch"], "class": c,
                                        "iou": val["per_class_iou"][c], "f1": val["per_class_f1"][c],
                                        "biou": val.get("per_class_biou", {}).get(c)})
        fmt = lambda v: "n/a" if v != v else f"{v:.2f}"
        extra = {
            "val mIoU per seen domain": ", ".join(f"{d}={m['miou']:.2f}" for d, m in per.items())
                                        + f" | avg {fmt(rec['seen_avg_miou'])}",
            "forgetting so far": (f"avg {fmt(rec['forgetting'])} | " + ", ".join(f"{d}={v:.2f}" for d, v in forg.items()))
                                 if forg else "n/a (no earlier domain yet)",
            "BWT so far": (f"avg {fmt(rec['bwt'])} | " + ", ".join(f"{d}={v:+.2f}" for d, v in bwt.items()))
                          if bwt else "n/a",
        }
        if rec["epoch"] == stage["epochs"]:  # domains first learned in this stage: remember for BWT
            for d, m in per.items():
                if first.get(d) == si:
                    self.learned_val[d] = m["miou"]
        return val, extra

    # ------------------------------------------------------------------ full sequence
    def run(self):
        diags = []
        print("[task order] " + " -> ".join(s["name"] for s in self.stages))
        for si in range(self.start_stage, len(self.stages)):
            stage = self.stages[si]
            diags.append(self.run_stage(si, stage))
            self.guard.release()  # raises if T_t is still reachable after its stage
            self.old = deepcopy(self.student)
            self._freeze(self.old)
            row = {d: evaluate(self.student, ld, self.cfg, self.device) for d, ld in self.eval_loaders.items()}
            self.R.append({"stage": stage["name"], **{d: m["miou"] for d, m in row.items()}})
            write_json(self.out / f"eval_stage_{si + 1:02d}_{stage['name']}.json", row)
            print(f"[test after {stage['name']}] mIoU " + ", ".join(f"{d}={m['miou']:.2f}" for d, m in row.items())
                  + " | bIoU " + ", ".join(f"{d}={m.get('biou', float('nan')):.2f}" for d, m in row.items()))
            torch.save(self.student.state_dict(), self.out / f"student_stage_{si + 1:02d}.pt")
            self.save(si)
        write_json(self.out / "diagnostics.json", diags)
        print(f"[teacher access audit] {self.guard.write()}")
        if self.per_class_rows:
            import csv
            with (self.out / "per_class_val_history.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(self.per_class_rows[0]))
                w.writeheader()
                w.writerows(self.per_class_rows)
        return write_reports(self.cfg, self.R, self.history, self.stages, self.student, self.eval_loaders, self.device)
