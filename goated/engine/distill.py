"""Phase 2: continual distillation of one student through the stage sequence.

At stage t only teacher T_t is available. Every component is a construction-time switch:
a disabled component builds nothing, runs no forward pass and contributes no gradient."""
from copy import deepcopy
from pathlib import Path
import time
import torch

from ..config import COMPONENTS, build_stages, teacher_domains
from ..data.dataset import make_loader
from ..models.segmenter import Segmenter, count_params
from ..components.losses import class_trust_kd, multi_source_kd, pseudo_label_ce, supervised_ce
from ..components.prototypes import BNStatRecorder, DomainPrototypeBank, TeacherRouter, layer_distance
from ..components.memory import ExemplarBuffer, ReplayMemory, StochasticRestore, vog_scores, entropy_scores
from ..components.replay_guard import ReplayGuard
from .common import (Meter, amp_ctx, build_optimizer, make_scaler, postfix, progress, build_scheduler, combine_metrics, evaluate,
                     format_epoch, write_json)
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
        self.student = Segmenter(cfg["models"]["student"], self.C).to(device)
        self.old = None
        c, h = self.comp, self.hp
        uses_bn = c["bn_layer_distill"] or c["bn_domain_prototypes"]
        self.bank = DomainPrototypeBank("stats_aware" if c["stats_aware_prototypes"] else "ema",
                                        **h["prototypes"]["bank"]) if uses_bn else None
        self.buffer = ExemplarBuffer(h["buffer"]["per_stage"], h["buffer"]["echo_topk"], h["buffer"]["echo_stride"],
                                     store_labels=c["supervised_ce"]) if c["exemplar_buffer"] else None
        self.memory = ReplayMemory(h["replay"]["per_stage"], cfg["seed"]) if c["exemplar_replay"] else None
        self.replay_guard = ReplayGuard(self.student, h["guard"], cfg["seed"]) if c["replay_guard"] else None
        self.R, self.history, self.start_stage = [], [], 0
        self.diags = []
        self.guard = TeacherAccessGuard(cfg, self.stages, self.out)
        total, trainable = count_params(self.student)
        write_json(self.out / "model_components.json", {
            "components": c, "student_params": total, "student_trainable": trainable,
            "constructed": {"bn_prototype_bank": self.bank is not None and self.bank.mode,
                            "exemplar_buffer": self.buffer is not None,
                            "replay_memory": self.memory is not None,
                            "replay_guard": self.replay_guard is not None and self.replay_guard.blocks}})

    # ------------------------------------------------------------------ checkpointing
    def save(self, si):
        torch.save({"stage": si, "student": self.student.state_dict(),
                    "old": self.old.state_dict() if self.old is not None else None,
                    "bank": self.bank.state_dict() if self.bank else None,
                    "buffer": self.buffer.state_dict() if self.buffer else None,
                    "memory": self.memory.state_dict() if self.memory else None,
                    "replay_guard": self.replay_guard.state_dict() if self.replay_guard else None,
                    "best_val": self.best_val, "learned_val": self.learned_val, "per_class_rows": self.per_class_rows,
                    "diags": self.diags, "audit": self.guard.audit["stages"],
                    "R": self.R, "history": self.history, "components": self.comp}, self.out / "last.pt.tmp")
        (self.out / "last.pt.tmp").replace(self.out / "last.pt")   # never leaves a half-written checkpoint

    def resume(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        # switches added after the checkpoint was written count as off
        if {**dict.fromkeys(COMPONENTS, False), **ck["components"]} != self.comp:
            raise ValueError("Resume needs the same component switches as the checkpoint")
        self.student.load_state_dict(ck["student"])
        if ck["old"] is not None:
            self.old = deepcopy(self.student)
            self.old.load_state_dict(ck["old"])
            self._freeze(self.old)
        for obj, key in ((self.bank, "bank"), (self.buffer, "buffer"), (self.memory, "memory"),
                         (self.replay_guard, "replay_guard")):
            if obj is not None and ck.get(key) is not None:
                obj.load_state_dict(ck[key])
        self.best_val, self.learned_val = ck.get("best_val", {}), ck.get("learned_val", {})
        self.per_class_rows, self.diags = ck.get("per_class_rows", []), ck.get("diags", [])
        self.guard.audit["stages"] = ck.get("audit", [])
        self.R, self.history, self.start_stage = ck["R"], ck["history"], ck["stage"] + 1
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
        bar = progress(cal_loader, "[router] calibrating", total=min(h["calib_batches"], len(cal_loader)))
        for i, b in enumerate(bar):
            if i >= h["calib_batches"]:
                break
            with router.rec, amp_ctx(self.cfg["distill"]["amp"], self.device):
                teacher(b["image"].to(self.device))
            dists.append(router.distances(router.rec.take()).cpu())
        bar.close()
        router.calibrate(dists, src)
        print(f"[router] calibrated on {src}: d={router.mu:.4f}±{router.sd:.4f}")
        return router

    # ------------------------------------------------------------------ class trust (component 14)
    @torch.no_grad()
    def _trust_table(self, si, nets):
        """R_k(c): held-out val IoU of every seen teacher for every class, pooled over the val splits
        of all domains seen so far (labelled data of past and current domains only). Returns R / tau."""
        th = self.hp["trust"]
        doms = [d for d in self._seen_domains(si) if d in self.val_loaders]
        if not doms:
            raise ValueError("class_trust_kd needs labelled val splits of the seen domains to measure R")
        names = [s["teacher"] for s in self.stages[: si + 1]]
        classes = self.cfg["classes"]
        # R[k, d, c]: per domain (row of every domain index; unseen domains keep the pooled row);
        # a class absent from a domain's val falls back to the pooled value.
        R = torch.zeros(len(nets), len(self.domains), self.C)
        table, table_dom = {}, {}
        for k, (n, net) in enumerate(zip(names, nets)):
            per = {d: evaluate(net, self.val_loaders[d], self.cfg, self.device, th["calib_batches"], boundary=False,
                               return_counts=True, desc=f"[trust] teacher {n} on {d} val") for d in doms}
            iou = combine_metrics(list(per.values()), classes)["per_class_iou"]
            seen = [v for v in iou.values() if v is not None]
            mean = sum(seen) / len(seen) if seen else 0.0
            pooled = torch.tensor([(iou[c] if iou[c] is not None else mean) / 100.0 for c in classes])
            R[k] = pooled
            table[n] = {c: iou[c] for c in classes}
            table_dom[n] = {}
            if th.get("per_domain", True):
                for d, m in per.items():
                    di = m["per_class_iou"]
                    R[k, self.didx[d]] = torch.tensor([di[c] / 100.0 if di[c] is not None else float(pooled[j])
                                                       for j, c in enumerate(classes)])
                    table_dom[n][d] = di
        rec = {"domains": doms, "tau": th["tau"], "calib_batches": th["calib_batches"],
               "per_domain": th.get("per_domain", True), "class_iou_pooled": table, "class_iou_per_domain": table_dom}
        write_json(self.out / f"class_trust_stage_{si + 1:02d}.json", rec)
        self.guard.note_trust({"domains": doms, "teachers": names})
        print(f"[trust] class IoU of teachers {names} on val of {doms}: mean "
              + ", ".join(f"{n}={float(R[k, self.didx[doms[0]]].mean()) * 100:.1f}" for k, n in enumerate(names))
              + f" (on {doms[0]})")
        return (R / th["tau"]).to(self.device)

    # ------------------------------------------------------------------ one stage
    def run_stage(self, si, stage):
        cfg, c, h, dev = self.cfg, self.comp, self.hp, self.device
        dc = cfg["distill"]
        print(f"\n=== Stage {si + 1}/{len(self.stages)}: {stage['name']} | teacher={stage['teacher']} "
              f"| distill_on={stage['distill_on']} | external={stage['external']} ===")
        need_teacher = c["teacher_kd"] or c["aug_pseudo_label"] or c["teacher_echo"] \
            or (c["exemplar_replay"] and not c["supervised_ce"]) \
            or (c["exemplar_buffer"] and h["buffer"]["priority"] in ("vog", "entropy")) or c["auto_domain_routing"]
        # Only T_t, only now: the guard refuses any other teacher and verifies release afterwards.
        if need_teacher:
            teacher = self.guard.load(si, stage, dev)
        else:
            teacher = None
            self.guard.begin_without_teacher(si, stage)
        self.guard.note_labels(c["supervised_ce"])
        # Component 14: the frozen teachers of every earlier stage (never a later one) join T_t.
        past, trust = [], None
        if c["class_trust_kd"] and si > 0:
            past = [self.guard.load_past(j, dev) for j in range(si)]
            trust = self._trust_table(si, [*past, teacher])
        trust_names = [s["teacher"] for s in self.stages[: si + 1]]
        trust_log = torch.zeros(len(trust_names))
        trust_n = 0
        rows = [r for d in stage["distill_on"] for r in self.splits[d]["train"]]
        loader = make_loader(cfg, rows, "distill", shuffle=True, drop_last=True)
        params = [p for p in self.student.parameters() if p.requires_grad]
        opt = build_optimizer(self.student.param_groups(dc["lr"], dc.get("backbone_lr_mult", 1.0)), dc)
        steps = stage["epochs"] * len(loader)
        sched = build_scheduler(opt, dc, steps)
        scaler = make_scaler(dc["amp"], dev)
        old_on = self.old is not None
        external_ids = {self.didx[d] for d in stage["external"]}
        stage_dom_ids = {self.didx[d] for d in stage["distill_on"]}
        router = self._calibrate_router(teacher, stage, loader) if (c["auto_domain_routing"] and c["old_student_kd"]
                                                                      and old_on) else None
        if router is not None:
            self.guard.note_router(router.calibrated_on)
        k_layers = h["prototypes"]["layers"]
        s_rec = BNStatRecorder(self.student, k_layers) if self.bank else None
        o_rec = BNStatRecorder(self.old, k_layers) if (self.bank and c["bn_layer_distill"] and old_on) else None
        # Restore pulls weights back to the stage-start student. In stage 1 that is only the ImageNet
        # initialisation (nothing learned yet to protect), so it is off there unless asked for.
        restore = StochasticRestore(self.student, h["restore"]["p"]) if (
            c["stochastic_restore"] and (si > 0 or h["restore"].get("first_stage", False))) else None
        W = h["weights"]
        route_log = {}
        hr = h["replay"]
        self.student.train()
        if self.replay_guard is not None:
            self.replay_guard.start_stage(stage["name"])
        step = 0
        for ep in range(stage["epochs"]):
            t0, agg = time.time(), {}
            meter = Meter(self.ign)
            last_epoch = ep + 1 == stage["epochs"]
            bar = progress(loader, f"[{stage['name']}] ep {ep + 1}/{stage['epochs']}", total=len(loader))
            n_ep = 0
            for b in bar:
                x = b["image"].to(dev, non_blocking=True)
                y_gt = b["mask"].to(dev, non_blocking=True)  # measurement only (train acc)
                y = y_gt if c["supervised_ce"] else None       # the only label tensor a loss may see
                dom = torch.as_tensor(b["domain"], device=dev)
                B = x.shape[0]
                rep = None
                if self.buffer is not None and len(self.buffer) and step % h["buffer"]["replay_every"] == 0:
                    rep = self.buffer.sample(h["buffer"]["replay_batch"], x.shape[-2:], dev, exclude=(stage["name"],))
                mem = None
                if self.memory is not None and len(self.memory) and step % hr["replay_every"] == 0:
                    mem = self.memory.sample(hr["replay_batch"], x.shape[-2:], dev, exclude=(stage["name"],))
                extra_x = [t["image"] for t in (rep, mem) if t is not None]
                extra_d = [t["domain"] for t in (rep, mem) if t is not None]
                x_all = torch.cat([x, *extra_x]) if extra_x else x
                dom_all = torch.cat([dom, *extra_d]) if extra_d else dom
                R0 = B + (rep["image"].shape[0] if rep is not None else 0)  # memory images start here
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
                        tp_cur = tp_mem = None
                        if trust is not None:
                            tp_cur = [torch.softmax(net(x).float(), 1) for net in past] + [t_p1]
                            if mem is not None and h["trust"]["on_replay"]:
                                tp_mem = [torch.softmax(net(x_all[R0:]).float(), 1) for net in [*past, teacher]]
                        o_p1 = None
                        if old_on and (c["old_student_kd"] or o_rec is not None):
                            if o_rec is not None:
                                with o_rec:
                                    o_logits = self.old(x_all)
                                o_stats = o_rec.take()
                            else:
                                o_logits = self.old(x_all)
                            o_p1 = torch.softmax(o_logits.float(), 1)
                    if s_rec is not None:
                        with s_rec:
                            s_logits = self.student(x_all)
                        s_stats = s_rec.take()
                    else:
                        s_logits = self.student(x_all)
                s_cur = s_logits[:B]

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
                if c["teacher_kd"] and trust is None:
                    sources.append((t_p1, W["teacher_kd"]))
                if trust is not None:
                    l_tr, w_tr = class_trust_kd(s_cur, tp_cur, trust[:, dom], self.T)
                    losses["kd_trust"] = W["teacher_kd"] * l_tr
                    trust_log += w_tr.cpu()
                    trust_n += 1
                if old_on and c["old_student_kd"]:
                    sources.append((o_p1[:B], W["old_student_kd"] * r_ext.view(-1, 1, 1, 1)))
                if sources:
                    losses["kd_current"] = multi_source_kd(s_cur, sources, self.T, c["entropy_gated_fusion"],
                                                           h["fusion"]["tau"])
                if c["aug_pseudo_label"]:
                    losses["aug_pseudo"] = W["aug_pseudo"] * pseudo_label_ce(s_cur, t_aug, h["aug_pseudo"]["threshold"], self.ign)
                if c["supervised_ce"]:
                    losses["ce"] = W["ce"] * supervised_ce(s_cur, y, self.ign)

                # ---- replay batch: teacher echoes of past stages + old student ------------
                if rep is not None:
                    s_rep = s_logits[B:R0]
                    rsrc = []
                    if c["teacher_echo"] and "echo" in rep:
                        self.guard.note_echo(sorted(set(rep["stages"])))
                        rsrc.append((rep["echo"], W["echo"]))
                    if old_on and c["old_student_kd"]:
                        rsrc.append((o_p1[B:R0], W["old_student_kd"]))
                    if rsrc:
                        losses["kd_replay"] = W["replay"] * multi_source_kd(s_rep, rsrc, self.T, c["entropy_gated_fusion"],
                                                                            h["fusion"]["tau"])
                    if c["supervised_ce"] and "label" in rep:
                        losses["ce_replay"] = W["ce"] * W["replay"] * supervised_ce(s_rep, rep["label"], self.ign)

                # ---- BN prototypes ----------------------------------------------------------
                if self.bank is not None:
                    if c["bn_domain_prototypes"]:
                        terms = []
                        for d in dom_all.unique().tolist():
                            name = self.domains[d]
                            if self.bank.ready(name):
                                sel = dom_all == d
                                terms.append(self.bank.distance(name, [(mu[sel], lv[sel]) for mu, lv in s_stats]).sum())
                        if terms:
                            losses["bn_domain"] = W["bn_domain"] * torch.stack(terms).sum() / x_all.shape[0]
                    if o_rec is not None and x_all.shape[0] > B:
                        # Anchor feature statistics of *replayed old-domain* images (buffer and
                        # replay memory) to the old student; current-domain images stay free to adapt.
                        terms = []
                        for d in dom_all[B:].unique().tolist():
                            sel = torch.zeros_like(dom_all, dtype=torch.bool)
                            sel[B:] = dom_all[B:] == d
                            name = self.domains[d]
                            scales = self.bank.scale(name, dev) if (c["stats_aware_prototypes"] and self.bank.ready(name)) else None
                            terms.append(layer_distance([(mu[sel], lv[sel]) for mu, lv in s_stats],
                                                        [(mu[sel], lv[sel]) for mu, lv in o_stats], scales,
                                                        self.bank.margin * 0.5).sum())
                        losses["bn_layer"] = W["bn_layer"] * torch.stack(terms).sum() / max(x_all.shape[0] - B, 1)
                    cur = [(mu[:B].detach(), lv[:B].detach()) for mu, lv in s_stats]
                    for d in dom.unique().tolist():
                        sel = dom == d
                        self.bank.update(self.domains[d], [(mu[sel], lv[sel]) for mu, lv in cur])

                # ---- plain exemplar replay (real past images, hard targets) ----------------
                if mem is not None:
                    losses["replay_ce"] = W["replay_ce"] * supervised_ce(s_logits[R0:], mem["target"], self.ign)
                    if tp_mem is not None:
                        losses["kd_replay_trust"] = W["replay"] * class_trust_kd(s_logits[R0:], tp_mem, trust[:, dom_all[R0:]], self.T)[0]
                    if not c["supervised_ce"]:
                        self.guard.note_echo(sorted({self.domains[d] for d in mem["domain"].tolist()}))

                loss = sum(losses.values()) if losses else torch.zeros((), device=dev)
                opt.zero_grad(set_to_none=True)
                if loss.requires_grad:
                    # Component 15 needs a replay gradient, so it is idle in stage 1 (nothing stored yet).
                    kd_keys = [k for k in ("kd_current", "kd_trust", *(("aug_pseudo",) if h["guard"]["guard_pseudo"] else ()))
                               if k in losses] if self.replay_guard is not None else []
                    guarded = sum(losses[k] for k in kd_keys) if kd_keys else None
                    if guarded is not None and guarded.requires_grad and "replay_ce" in losses \
                            and losses["replay_ce"].requires_grad:
                        rest = [v for k, v in losses.items() if k not in kd_keys and k != "replay_ce"]
                        self.replay_guard.backward(guarded, losses["replay_ce"], sum(rest) if rest else None, scaler, ep + 1)
                    else:
                        scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, dc.get("grad_clip", 5.0))
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                if restore is not None:
                    restore.step()

                # ---- buffer update (priority = difficulty) ---------------------------------
                bh = h["buffer"]
                if self.buffer is not None and step % bh["update_every"] == 0:
                    if bh["priority"] == "vog":
                        ref = teacher if teacher is not None else self.old
                        pri = vog_scores([self.student, ref], x).tolist() if ref is not None else torch.rand(B).tolist()
                    elif bh["priority"] == "entropy":
                        pri = entropy_scores(t_p1).tolist()
                    else:
                        pri = torch.rand(B).tolist()
                    self.buffer.offer(stage["name"], x, dom.tolist(), pri,
                                      t_p1 if c["teacher_echo"] else None, y if c["supervised_ce"] else None)

                if self.memory is not None:
                    if c["supervised_ce"]:
                        tgt = y
                    else:
                        conf, tgt = t_p1.max(1)
                        tgt = tgt.masked_fill(conf < hr["confidence"], self.ign)
                    self.memory.offer(stage["name"], x, dom.tolist(), tgt)

                for k, v in losses.items():
                    agg[k] = agg.get(k, 0.0) + float(v)
                agg["total"] = agg.get("total", 0.0) + float(loss)
                meter.update(loss, s_cur.detach(), y_gt if (y_gt != self.ign).any() else None, t_p1)
                step += 1
                n_ep += 1
                # running epoch mean of every loss term that is active in this run, plus the total
                postfix(bar, {**{k: v / n_ep for k, v in agg.items()}, "lr": f"{opt.param_groups[0]['lr']:.1e}"})
            bar.close()
            n = max(len(loader), 1)
            last = ep + 1 == stage["epochs"]
            do_eval = last or (ep + 1) % max(1, dc.get("eval_every", 1)) == 0
            rec = {"stage": stage["name"], "epoch": ep + 1, "sec": round(time.time() - t0, 1),
                   "lr": opt.param_groups[0]["lr"], **meter.result(), **{f"loss_{k}": v / n for k, v in agg.items()}}
            val, extra = None, {}
            if do_eval:
                val, extra = self._epoch_eval(si, stage, rec)
            extra = {"loss terms": " ".join(f"{k}={v / n:.4f}" for k, v in agg.items() if k != "total"), **extra}
            if route_log:
                extra["router external score"] = ", ".join(f"{d}={sum(v) / len(v):.3f}" for d, v in route_log.items())
            if trust_n:
                extra["teacher trust (mean w)"] = ", ".join(f"{n}={float(v) / trust_n:.3f}"
                                                            for n, v in zip(trust_names, trust_log))
            if self.replay_guard is not None:
                self.replay_guard.flush(ep + 1)
                rows = [r for r in self.replay_guard.rows if r["stage"] == stage["name"] and r["epoch"] == ep + 1]
                if rows:
                    for b in self.replay_guard.blocks:
                        rb = [r for r in rows if r["block"] == b]
                        m = sum(r["steps"] for r in rb)
                        for k in ("cos_mean", "conflict_rate", "act_rate"):
                            rec[f"guard_{k}_{b}"] = sum(r[k] * r["steps"] for r in rb) / m
                    extra["replay guard (cos | conflict %)"] = ", ".join(
                        f"{b}={rec[f'guard_cos_mean_{b}']:+.3f} | {100 * rec[f'guard_conflict_rate_{b}']:.0f}%"
                        for b in self.replay_guard.blocks)
                self.replay_guard.write(self.out)
            if self.memory is not None:
                extra["replay memory"] = f"{len(self.memory)} images over {len(self.memory.buckets)} stage(s)"
            if self.buffer is not None:
                extra["buffer"] = f"{len(self.buffer)} exemplars over {len(self.buffer.buckets)} stage(s)"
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
                "class_trust_mean_weight": dict(zip(trust_names, (trust_log / trust_n).tolist())) if trust_n else None,
                "prototype_bank": self.bank.summary() if self.bank else None,
                "buffer": self.buffer.summary() if self.buffer else None,
                "replay_memory": self.memory.summary() if self.memory else None,
                "replay_guard": self.replay_guard.summary().get(stage["name"]) if self.replay_guard else None}
        print(f"[stage {stage['name']}] diagnostics: {diag}")
        del teacher, router, past, trust
        tp_cur = tp_mem = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return diag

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
                           desc=f"[{stage['name']}] val {d}",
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
        for si in range(self.start_stage, len(self.stages)):
            stage = self.stages[si]
            self.diags.append(self.run_stage(si, stage))
            self.guard.release()  # raises if T_t is still reachable after its stage
            self.old = deepcopy(self.student)
            self._freeze(self.old)
            row = {d: evaluate(self.student, ld, self.cfg, self.device, desc=f"[test after {stage['name']}] {d}")
                   for d, ld in self.eval_loaders.items()}
            self.R.append({"stage": stage["name"], **{d: m["miou"] for d, m in row.items()}})
            write_json(self.out / f"eval_stage_{si + 1:02d}_{stage['name']}.json", row)
            print(f"[test after {stage['name']}] mIoU " + ", ".join(f"{d}={m['miou']:.2f}" for d, m in row.items())
                  + " | bIoU " + ", ".join(f"{d}={m.get('biou', float('nan')):.2f}" for d, m in row.items()))
            torch.save(self.student.state_dict(), self.out / f"student_stage_{si + 1:02d}.pt")
            self.save(si)
        write_json(self.out / "diagnostics.json", self.diags)
        if self.device.type == "cuda":
            print(f"[gpu] peak memory reserved by this run: {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB")
        print(f"[teacher access audit] {self.guard.write()}")
        if self.per_class_rows:
            import csv
            with (self.out / "per_class_val_history.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(self.per_class_rows[0]))
                w.writeheader()
                w.writerows(self.per_class_rows)
        return write_reports(self.cfg, self.R, self.history, self.stages, self.student, self.eval_loaders, self.device)
