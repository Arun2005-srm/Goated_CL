"""Replay-guarded distillation (component 15).

    g_KD = gradient of the current teacher's KD loss on the new dataset
    g_R  = gradient of the replay loss on stored images of earlier datasets
    a    = cos(g_KD, g_R), one value per block of the student

    a >= 0  ->  g_KD is used as it is
    a <  0  ->  g_KD - (g_KD . g_R / |g_R|^2) g_R      (only the conflicting part is removed)

    update = guarded g_KD + g_R + gradient of every other loss (pseudo-label CE, ...)

Removing a gradient component that conflicts with stored examples is A-GEM's rule (Chaudhry et
al., ICLR 2019). Here it acts on the distillation gradient only, and per block.

Settings (hparams.guard):
  when         conflict: act where a < 0 | random: act on a random share of (step, block) pairs,
               whatever the sign (control) | never: only measure a, the update equals plain training
  action       project: remove the component along g_R | drop: remove the whole guarded gradient
  scope        block: one decision per block | all: one decision for the whole student
  guard_pseudo also guard the pseudo-label CE (it comes from the same teacher as KD)
  ref_momentum 0: g_R of this step is the judge | m > 0: running average of g_R is the judge
  random_rate  when=random: a share in [0,1], or the guard_summary.json of a finished `conflict`
               run, to act at that run's rate per stage and block

All losses are scaled by the same AMP factor before their backward pass, so the cosine and the
projection coefficient do not depend on it. The combined gradient is written to p.grad while still
scaled: unscaling, inf checks and gradient clipping then work exactly as in plain training."""
import json
import random
from pathlib import Path

import torch

WHEN, ACTION, SCOPE = ("conflict", "random", "never"), ("project", "drop"), ("block", "all")
FIELDS = ["stage", "epoch", "step", "block", "steps", "cos_mean", "cos_min", "conflict_rate", "act_rate",
          "kd_norm", "replay_norm", "removed_frac"]


def block_of(name):
    """encoder.layer3.0.conv1.weight -> layer3, classifier.weight -> classifier, rest -> decoder."""
    parts = name.split(".")
    return parts[1] if parts[0] == "encoder" else "classifier" if parts[0] == "classifier" else "decoder"


def param_blocks(model, scope="block"):
    """Trainable parameters, block names, and the parameter indices of each block."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    blocks = {}
    for i, (n, _) in enumerate(named):
        blocks.setdefault("all" if scope == "all" else block_of(n), []).append(i)
    return [p for _, p in named], list(blocks), list(blocks.values())


def grads(loss, params, keep_graph=True):
    """Gradients of one loss; zeros for parameters it does not reach. The last call on a graph
    must pass keep_graph=False, or the whole graph stays in memory during the next forward."""
    out = torch.autograd.grad(loss, params, retain_graph=keep_graph, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(out, params)]


def dots(ga, gb, groups):
    """Dot product per group of parameter indices, in double precision -> [G]."""
    return torch.stack([sum((ga[i].double() * gb[i].double()).sum() for i in g) for g in groups])


class ReplayGuard:
    def __init__(self, model, hp, seed=0):
        for key, allowed in (("when", WHEN), ("action", ACTION), ("scope", SCOPE)):
            if hp[key] not in allowed:
                raise ValueError(f"hparams.guard.{key} must be one of {allowed}, got {hp[key]!r}")
        self.hp = hp
        self.params, self.blocks, self.groups = param_blocks(model, hp["scope"])
        self.rng = random.Random(seed)      # own stream: the guard never shifts the data/replay sampling
        self.rates = None
        if hp["when"] == "random" and isinstance(hp["random_rate"], str):
            path = Path(hp["random_rate"])
            if not path.is_file():
                raise FileNotFoundError(f"hparams.guard.random_rate: {path} not found; finish the `when: conflict` run "
                                        "first, or give a number in [0, 1]")
            self.rates = json.loads(path.read_text())["stages"]
        self.rows, self.totals = [], {}
        self.start_stage(None)

    # ------------------------------------------------------------------ bookkeeping
    def start_stage(self, stage):
        self.stage, self.step, self.ema, self.ema_w = stage, 0, None, 0.0
        self.window = []

    def _rate(self, block):
        if self.rates is None:
            return float(self.hp["random_rate"])
        try:
            return float(self.rates[self.stage][block]["act_rate"])
        except KeyError:
            raise KeyError(f"no act_rate for stage '{self.stage}', block '{block}' in {self.hp['random_rate']}") from None

    def flush(self, epoch):
        """Close the current window: one row per block."""
        if not self.window:
            return
        W = torch.stack(self.window).double().cpu()          # [steps, 5, blocks]
        self.window = []
        W = W[torch.isfinite(W).all(2).all(1)]               # steps whose AMP scale overflowed were skipped anyway
        if not len(W):
            return
        tot = self.totals.setdefault(self.stage, torch.zeros(5, len(self.blocks), dtype=torch.float64))
        cos, act, kd, rep, removed = W[:, 0], W[:, 1], W[:, 2], W[:, 3], W[:, 4]
        tot += torch.stack([torch.full_like(cos[0], len(W)), cos.sum(0), (cos < 0).double().sum(0), act.sum(0), removed.sum(0)])
        for j, b in enumerate(self.blocks):
            self.rows.append(dict(zip(FIELDS, [
                self.stage, epoch, self.step, b, len(W), *(round(float(v), 6) for v in (
                    cos[:, j].mean(), cos[:, j].min(), (cos[:, j] < 0).double().mean(), act[:, j].mean())),
                float(kd[:, j].mean()), float(rep[:, j].mean()), round(float(removed[:, j].mean()), 6)])))

    def summary(self):
        """Per stage and block: steps, mean cosine, share of steps in conflict / acted on, mean removed |g_KD| share."""
        out = {}
        for s, t in self.totals.items():
            n = t[0].clamp_min(1)
            out[s] = {b: {"steps": int(t[0, j]), "cos_mean": float(t[1, j] / n[j]), "conflict_rate": float(t[2, j] / n[j]),
                          "act_rate": float(t[3, j] / n[j]), "removed_frac": float(t[4, j] / n[j])}
                      for j, b in enumerate(self.blocks)}
        return out

    def write(self, out):
        import csv
        with (Path(out) / "guard_log.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        (Path(out) / "guard_summary.json").write_text(json.dumps({"settings": self.hp, "stages": self.summary()}, indent=2))

    def state_dict(self):
        return {"rows": self.rows, "totals": self.totals, "rng": self.rng.getstate()}

    def load_state_dict(self, sd):
        self.rows, self.totals = sd["rows"], sd["totals"]
        self.rng.setstate(sd["rng"])

    # ------------------------------------------------------------------ one step
    def backward(self, guarded, replay, other, scaler, epoch):
        """Write the combined, still loss-scaled gradient of guarded + replay + other to p.grad.
        `other` may be None."""
        g = grads(scaler.scale(guarded), self.params)
        has_other = other is not None and other.requires_grad
        r = grads(scaler.scale(replay), self.params, keep_graph=has_other)
        o = grads(scaler.scale(other), self.params, keep_graph=False) if has_other else None
        with torch.no_grad():
            scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            ref, m = r, float(self.hp["ref_momentum"])
            rr_now = dots(r, r, self.groups)
            if m > 0:
                if self.ema is None:
                    self.ema = [torch.zeros_like(x) for x in r]
                if bool(torch.isfinite(rr_now).all()):       # kept unscaled: the AMP factor changes over time
                    for e, x in zip(self.ema, r):
                        e.mul_(m).add_(x, alpha=(1 - m) / scale)
                    self.ema_w = m * self.ema_w + (1 - m)
                if self.ema_w > 0:                           # bias-corrected, back at the current scale
                    ref = [e * (scale / self.ema_w) for e in self.ema]
            rr = rr_now if ref is r else dots(ref, ref, self.groups)
            gg, gr = dots(g, g, self.groups), dots(g, ref, self.groups)
            tiny = torch.finfo(torch.float64).tiny
            cos = gr / (gg * rr).sqrt().clamp_min(tiny)
            if self.hp["when"] == "conflict":
                act = (gr < 0).double()
            elif self.hp["when"] == "random":
                act = torch.tensor([float(self.rng.random() < self._rate(b)) for b in self.blocks],
                                   dtype=torch.float64, device=gr.device)
            else:
                act = torch.zeros_like(gr)
            if self.hp["action"] == "project":
                keep, coef = torch.ones_like(gr), act * gr / rr.clamp_min(tiny)
                removed = act * cos.abs()                    # |projection| / |g_KD|
            else:
                keep, coef = 1 - act, torch.zeros_like(gr)
                removed = act
            for j, idx in enumerate(self.groups):
                k, c = keep[j].to(g[idx[0]].dtype), coef[j].to(g[idx[0]].dtype)
                for i in idx:
                    t = g[i] * k - ref[i] * c + r[i]
                    self.params[i].grad = t + o[i] if o is not None else t
            self.window.append(torch.stack([cos, act, gg.sqrt() / scale, rr.sqrt() / scale, removed]))
        self.step += 1
        if self.step % int(self.hp["log_every"]) == 0:
            self.flush(epoch)
