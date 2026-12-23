"""Offline teacher-trust gate test: is a per-pixel gate better than class-level trust?

Uses only saved teachers (one per stage). No student or teacher is trained; the only things
fitted are tiny gates (a few hundred parameters, a small MLP for the hypernetwork).

For every pixel, K teachers give soft predictions p_k. A rule gives weights w_k(p) and a fused
target q = sum_k w_k p_k (what the student would be distilled from). Rules compared:

  own_domain       the teacher of the image's own domain (needs the domain id)
  oracle           the teacher with the highest p_k(true class): upper bound, needs the label
  average          w_k = 1/K
  class_iou_hard   the teacher whose held-out IoU for its own predicted class is highest
  class_iou        w_k = softmax_k(R_k(c_k) / tau), c_k = teacher k's predicted class
  class_iou_domain the same with R measured per domain (needs the domain id)
  linear_gate      s_k = sum_j A_kj f_kj + b_k, one A and b for every image
  hyper_gate       A, b = H(z), z = pooled image features (stage-1 teacher encoder)

Per-pixel features f_kj (named, so the gate is readable):
  class_iou        R_k(c_k), teacher k's held-out IoU for the class it predicts
  confidence       max_c of teacher k's temperature-calibrated softmax
  agreement        mean over the other teachers of their probability for c_k
  domain_distance  cosine distance of the image's pooled teacher-k features to teacher k's
                   own-domain prototype
  edge             pixel on a boundary of teacher k's predicted map (3x3)

Data. Fit set: the labelled *val* split of every domain (held out from teacher training; it
was only used to pick each teacher's best epoch). Everything that is fitted (R tables,
calibration, tau, prototypes, both gates) uses only the fit set. Score set: the *test* split.
The gates are fitted with labels: they learn to maximise log sum_k w_k p_k(y).

Measured at the teachers' output resolution (stride 4 of the eval resize), labels nearest-
downsampled to it.

  python scripts/gate_test.py --sweep runs/cs_idd_bdd_rain_hr/<stamp>

Writes <sweep>/gate_test/: gate_results.csv, gate_summary.json and figures
  GT1_fused_target_miou   fused-target mIoU per rule and domain
  GT2_selection_accuracy  how often each rule picks the best teacher, on pixels where teachers
                          disagree about correctness
  GT3_gate_coefficients   linear gate A, and the hypernetwork's mean A per domain
  GT4_trust_map_<domain>  which teacher each rule trusts, pixel by pixel, on one test image
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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

FEATS = ["class_iou", "confidence", "agreement", "domain_distance", "edge"]
RULES = ["own_domain", "oracle", "average", "class_iou_hard", "class_iou", "class_iou_domain",
         "linear_gate", "hyper_gate"]
LABEL = {"own_domain": "Own-domain teacher", "oracle": "Oracle (upper bound)", "average": "Plain average",
         "class_iou_hard": "Best class IoU (hard)", "class_iou": "Class-IoU softmax",
         "class_iou_domain": "Class-IoU softmax (per domain)", "linear_gate": "Fixed linear gate",
         "hyper_gate": "Hypernetwork gate"}
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


# ---------------------------------------------------------------------------------- teachers
def run_teachers(nets, x):
    """-> logits [B,K,C,h,w] (stride 4) and pooled encoder features [B,K,D]."""
    lgs, feats = [], []
    for net in nets:
        low, high = net.encoder(x)
        lgs.append(net._decode(low, high, x.shape[-2:], False).float())
        feats.append(high.float().mean((2, 3)))
    return torch.stack(lgs, 1), torch.stack(feats, 1)


def edge_map(pred):
    """pred [B,K,h,w] long -> bool, True where the 3x3 neighbourhood has more than one class."""
    p = pred.float()
    mx = F.max_pool2d(p, 3, 1, 1)
    mn = -F.max_pool2d(-p, 3, 1, 1)
    return mx != mn


def iou_table(cm):
    """cm [..., C, C] (rows = truth) -> IoU [..., C] in [0,1], NaN where the class never occurs."""
    tp = cm.diagonal(dim1=-2, dim2=-1).double()
    union = cm.sum(-1).double() + cm.sum(-2).double() - tp
    return torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))


def fill_nan(t, fallback):
    return torch.where(torch.isnan(t), fallback, t)


# ---------------------------------------------------------------------------------- features
class FeatureBuilder:
    def __init__(self, K, R_pool, R_dom, temps, protos):
        self.K, self.R_pool, self.R_dom, self.T, self.protos = K, R_pool, R_dom, temps, protos
        self.mu = self.sd = None

    def domain_distance(self, pooled):
        """pooled [B,K,D] -> [B,K] cosine distance to each teacher's own-domain prototype."""
        return 1 - F.cosine_similarity(pooled, self.protos[None], dim=-1)

    def raw(self, lg, edge, ddist):
        """lg [N,K,C] logits, edge [N,K] bool, ddist [N,K] -> (F [N,K,J], pred [N,K], p_raw [N,K,C])."""
        N, K, _ = lg.shape
        p_raw = lg.softmax(-1)
        p_cal = (lg / self.T.view(1, K, 1)).softmax(-1)
        conf, pred = p_cal.max(-1)
        r = self.R_pool[torch.arange(K, device=lg.device)[None], pred]
        g = p_cal.gather(2, pred[:, None, :].expand(-1, K, -1))        # g[n, j, k] = p_j(c_k)
        agree = (g.sum(1) - g.diagonal(dim1=1, dim2=2)) / max(K - 1, 1)
        Fm = torch.stack([r, conf, agree, ddist, edge.float()], -1)
        return Fm, pred, p_raw

    def fit_norm(self, Fm):
        flat = Fm.reshape(-1, Fm.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0).clamp(min=1e-4)

    def norm(self, Fm):
        return (Fm - self.mu) / self.sd


class LinearGate(nn.Module):
    def __init__(self, K, J):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(K, J))
        self.b = nn.Parameter(torch.zeros(K))

    def params(self, z=None):
        return self.A[None], self.b[None]

    def forward(self, Fn, img=None, z=None):
        return (Fn * self.A).sum(-1) + self.b


class HyperGate(nn.Module):
    """A, b = base + H(z). H is a 2-layer MLP; its last layer starts at zero, so training starts
    from the fitted linear gate and only learns the image-dependent part."""

    def __init__(self, K, J, D, hidden=64, base=None, dropout=0.1):
        super().__init__()
        self.K, self.J = K, J
        self.net = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, K * J + K))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.A0 = nn.Parameter(base.A.detach().clone() if base is not None else torch.zeros(K, J))
        self.b0 = nn.Parameter(base.b.detach().clone() if base is not None else torch.zeros(K))

    def params(self, z):
        o = self.net(z)
        A = self.A0[None] + o[:, :self.K * self.J].view(-1, self.K, self.J)
        b = self.b0[None] + o[:, self.K * self.J:]
        return A, b

    def forward(self, Fn, img, z):
        """Fn [N,K,J], img [N] row of z for each pixel, z [I,D] -> scores [N,K]."""
        A, b = self.params(z)
        return (Fn * A[img]).sum(-1) + b[img]


def mixture_nll(s, py):
    """s [N,K] gate scores, py [N,K] teacher probability of the true class -> mean -log sum w p."""
    return -(torch.logsumexp(F.log_softmax(s, -1) + py.clamp(min=1e-8).log(), -1)).mean()


def fit_gate(gate, Fn, py, z_img, img, train_img, val_img, steps, lr, wd, device, tag):
    """Full-data Adam with early stopping on held-out fit images. z_img [I,D], img [N] image index."""
    gate.to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=wd)
    tr = torch.isin(img, train_img)
    va = torch.isin(img, val_img)
    zt = z_img.to(device)
    best, best_state, bad = float("inf"), None, 0
    g = torch.Generator(device="cpu").manual_seed(0)
    idx_tr = tr.nonzero().squeeze(1)
    for it in range(steps):
        gate.train()
        sel = idx_tr[torch.randint(len(idx_tr), (min(65536, len(idx_tr)),), generator=g)]
        s = gate(Fn[sel].to(device), img[sel].to(device), zt)
        loss = mixture_nll(s, py[sel].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 25 == 0:
            gate.eval()
            with torch.no_grad():
                vs = va.nonzero().squeeze(1)
                v = mixture_nll(gate(Fn[vs].to(device), img[vs].to(device), zt), py[vs].to(device)).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in gate.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
    gate.load_state_dict(best_state)
    gate.eval()
    print(f"[gate] {tag}: held-out fit NLL {best:.4f} after {it + 1} steps")
    return best


# ---------------------------------------------------------------------------------- main
def own_index(cfg, names, d):
    for i, t in enumerate(names):
        if d in teacher_domains(cfg, t):
            return i
    return None


def pick(rows, n):
    if n and len(rows) > n:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, n).round().astype(int)]
    return rows


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", required=True, help="sweep folder: its teachers/ and one method's resolved_config.yaml")
    p.add_argument("--config", help="default: <sweep>/goated_full/resolved_config.yaml (or the first one found)")
    p.add_argument("--fit-images", type=int, default=100, help="val images per domain used for fitting")
    p.add_argument("--score-images", type=int, default=200, help="test images per domain used for scoring")
    p.add_argument("--pixels", type=int, default=2048, help="sampled pixels per fit image")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--margin", type=float, default=5.0, help="points a pixel gate must win by to be worth adding")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--out")
    a = p.parse_args()
    torch.manual_seed(0)
    t_start = time.time()

    sw = Path(a.sweep)
    cpath = Path(a.config) if a.config else (sw / "goated_full" / "resolved_config.yaml")
    if not cpath.exists():
        cpath = sorted(sw.glob("*/resolved_config.yaml"))[0]
    cfg = yaml.safe_load(cpath.read_text())
    if (sw / "teachers").is_dir():
        cfg["teachers"]["dir"] = str(sw / "teachers")
    names = [s["teacher"] for s in build_stages(cfg)]
    names = list(dict.fromkeys(names))
    missing = [t for t in names if not teacher_path(cfg, t).exists()]
    if missing:
        raise SystemExit(f"missing teacher checkpoints: {missing} in {cfg['teachers']['dir']}")
    doms = [d for d in (cfg["protocol"].get("eval_on") or list(cfg["domains"])) if own_index(cfg, names, d) is not None]
    dom_ids = {d: i for i, d in enumerate(cfg["domains"])}
    C, ign, K = len(cfg["classes"]), cfg["ignore_index"], len(names)
    device = get_device(cfg)
    out = Path(a.out) if a.out else sw / "gate_test"
    out.mkdir(parents=True, exist_ok=True)
    nets = [load_teacher(cfg, t, device) for t in names]
    own_of = {dom_ids[d]: own_index(cfg, names, d) for d in doms}
    print(f"[gate] teachers {names}; domains {doms}; config {cpath}")

    splits = maybe_cache(cfg, discover_all(cfg))

    def loader(d, split, n):
        rows = pick([r for r in splits[d].get(split, []) if r.mask], n)
        return make_loader(cfg, rows, "eval", shuffle=False, batch_size=a.batch_size), len(rows)

    def batch_out(b):
        x = b["image"].to(device, non_blocking=True)
        with amp_ctx(True, device):
            lg, pooled = run_teachers(nets, x)
        y = F.interpolate(b["mask"][:, None].float(), size=lg.shape[-2:], mode="nearest")[:, 0].long().to(device)
        return x, lg, pooled, y

    # ---------------- pass 1: fit set (val) ----------------
    cm = torch.zeros(K, len(dom_ids), C, C, dtype=torch.long)
    S_lg, S_y, S_edge, S_img = [], [], [], []
    pooled_img, dom_img = [], []
    gen = torch.Generator(device="cpu").manual_seed(0)
    for d in doms:
        ld, n = loader(d, "val", a.fit_images)
        print(f"[gate] fit  {d}: {n} val images")
        for b in ld:
            x, lg, pooled, y = batch_out(b)
            pred = lg.argmax(2)
            edge = edge_map(pred)
            for i in range(x.shape[0]):
                v = y[i] != ign
                yi = y[i][v]
                for k in range(K):
                    cm[k, dom_ids[d]] += torch.bincount(yi * C + pred[i, k][v], minlength=C * C).view(C, C).cpu()
                idx = v.flatten().nonzero().squeeze(1).cpu()
                if len(idx) == 0:
                    continue
                idx = idx[torch.randperm(len(idx), generator=gen)[:a.pixels]].to(device)
                img_id = len(pooled_img)
                S_lg.append(lg[i].flatten(2)[:, :, idx].permute(2, 0, 1).half().cpu())   # [n,K,C]
                S_y.append(y[i].flatten()[idx].cpu())
                S_edge.append(edge[i].flatten(1)[:, idx].T.cpu())
                S_img.append(torch.full((len(idx),), img_id, dtype=torch.long))
                pooled_img.append(pooled[i].cpu())
                dom_img.append(dom_ids[d])
    S_lg, S_y, S_edge, S_img = torch.cat(S_lg).float(), torch.cat(S_y), torch.cat(S_edge), torch.cat(S_img)
    pooled_img, dom_img = torch.stack(pooled_img), torch.tensor(dom_img)
    print(f"[gate] fit set: {len(pooled_img)} images, {len(S_y)} sampled pixels")

    # class-IoU tables (pooled over domains, and per domain)
    R_pool = iou_table(cm.sum(1))                                   # [K,C]
    R_pool = fill_nan(R_pool, torch.nanmean(R_pool, 1, keepdim=True).expand_as(R_pool)).float()
    R_dom = fill_nan(iou_table(cm), R_pool[:, None].expand(-1, len(dom_ids), -1)).float()   # [K,Dm,C]
    # temperature calibration per teacher (NLL on sampled fit pixels)
    grid = torch.tensor([0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0])
    temps = torch.ones(K)
    for k in range(K):
        nll = [F.cross_entropy(S_lg[:, k] / t, S_y).item() for t in grid]
        temps[k] = grid[int(np.argmin(nll))]
    # own-domain prototypes of pooled teacher features
    unit = F.normalize(pooled_img, dim=-1)
    protos = torch.stack([unit[torch.isin(dom_img, torch.tensor([dom_ids[d] for d in teacher_domains(cfg, t)
                                                                  if d in dom_ids])), k].mean(0)
                          for k, t in enumerate(names)])
    fb = FeatureBuilder(K, R_pool.to(device), R_dom.to(device), temps.to(device), protos.to(device))
    ddist_img = fb.domain_distance(pooled_img.to(device)).cpu()       # [I,K]

    Fm, S_pred, S_p = fb.raw(S_lg.to(device), S_edge.to(device), ddist_img[S_img].to(device))
    fb.fit_norm(Fm)
    Fn = fb.norm(Fm).cpu()
    S_pred, S_p = S_pred.cpu(), S_p.cpu()
    py = S_p.gather(2, S_y.view(-1, 1, 1).expand(-1, K, 1)).squeeze(2)          # [N,K]

    # tau for the class-IoU softmax (fit set)
    taus = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    r_s = R_pool[torch.arange(K)[None], S_pred]
    tau = taus[int(np.argmin([mixture_nll(r_s / t, py).item() for t in taus]))]
    r_sd = R_dom[torch.arange(K)[None], dom_img[S_img][:, None], S_pred]
    tau_d = taus[int(np.argmin([mixture_nll(r_sd / t, py).item() for t in taus]))]

    # gates, with 20% of fit images held out for early stopping
    I = len(pooled_img)
    perm = torch.randperm(I, generator=gen)
    val_img, train_img = perm[: max(1, I // 5)], perm[max(1, I // 5):]
    z_img = pooled_img[:, 0]                                       # stage-1 teacher encoder features
    z_mu, z_sd = z_img[train_img].mean(0), z_img[train_img].std(0).clamp(min=1e-4)
    z_img = (z_img - z_mu) / z_sd
    with torch.enable_grad():
        lin = LinearGate(K, len(FEATS))
        nll_lin = fit_gate(lin, Fn, py, z_img, S_img, train_img, val_img, a.steps, 0.05, 1e-4, device, "linear gate")
        hyp = HyperGate(K, len(FEATS), z_img.shape[1], base=lin)
        nll_hyp = fit_gate(hyp, Fn, py, z_img, S_img, train_img, val_img, a.steps, 3e-3, 1e-3, device, "hypernetwork gate")
    z_img = None

    # ---------------- pass 2: score set (test) ----------------
    cms = {r: torch.zeros(len(dom_ids), C, C, dtype=torch.long) for r in RULES}
    nll = {r: torch.zeros(len(dom_ids), dtype=torch.float64) for r in RULES}
    sel = {r: torch.zeros(len(dom_ids), 2, dtype=torch.float64) for r in RULES}   # [correct, count] on disagreement
    sel_all = {r: torch.zeros(len(dom_ids), 2, dtype=torch.float64) for r in RULES}
    npix = torch.zeros(len(dom_ids), dtype=torch.float64)
    ndis = torch.zeros(len(dom_ids), dtype=torch.float64)
    A_dom = torch.zeros(len(dom_ids), K, len(FEATS), dtype=torch.float64)
    contrib = torch.zeros(len(dom_ids), len(FEATS), dtype=torch.float64)   # mean |A f| of the chosen teacher
    n_img = torch.zeros(len(dom_ids))
    maps = {}
    for d in doms:
        di = dom_ids[d]
        ld, n = loader(d, "test", a.score_images)
        print(f"[gate] score {d}: {n} test images")
        for b in ld:
            x, lg, pooled, y = batch_out(b)
            pred_map = lg.argmax(2)
            edge = edge_map(pred_map)
            dd = fb.domain_distance(pooled)
            zb = (pooled[:, 0] - z_mu.to(device)) / z_sd.to(device)
            for i in range(x.shape[0]):
                h, w = y.shape[-2:]
                v = (y[i] != ign).flatten()
                L = lg[i].flatten(2).permute(2, 0, 1)                      # [hw,K,C]
                Fm, pr, pp = fb.raw(L, edge[i].flatten(1).T, dd[i][None].expand(L.shape[0], -1))
                Fn_i = fb.norm(Fm)
                yv = y[i].flatten().clamp(max=C - 1)
                pyi = pp.gather(2, yv.view(-1, 1, 1).expand(-1, K, 1)).squeeze(2)
                W = {}
                oh = lambda idx: F.one_hot(idx, K).float()
                W["own_domain"] = oh(torch.full_like(yv, own_of[di]))
                W["oracle"] = oh(pyi.argmax(1))
                W["average"] = torch.full((L.shape[0], K), 1.0 / K, device=device)
                rk = fb.R_pool[torch.arange(K, device=device)[None], pr]
                W["class_iou_hard"] = oh(rk.argmax(1))
                W["class_iou"] = (rk / tau).softmax(1)
                W["class_iou_domain"] = (fb.R_dom[torch.arange(K, device=device)[None], di, pr] / tau_d).softmax(1)
                W["linear_gate"] = lin(Fn_i).softmax(1)
                W["hyper_gate"] = hyp(Fn_i, torch.zeros(L.shape[0], dtype=torch.long, device=device),
                                      zb[i][None]).softmax(1)
                Ah, _ = hyp.params(zb[i][None])
                A_dom[di] += Ah[0].double().cpu()
                n_img[di] += 1
                correct = pr == yv[:, None]
                dis = v & correct.any(1) & ~correct.all(1)
                best = pyi.argmax(1)
                yt = yv[v]
                npix[di] += int(v.sum())
                ndis[di] += int(dis.sum())
                for r, wt in W.items():
                    q = (wt[:, :, None] * pp).sum(1)
                    pq = q.argmax(1)
                    cms[r][di] += torch.bincount(yt * C + pq[v], minlength=C * C).view(C, C).cpu()
                    nll[r][di] += float(-(q[v].gather(1, yt[:, None]).clamp(min=1e-8).log()).sum())
                    ch = wt.argmax(1)
                    sel[r][di, 0] += int((ch == best)[dis].sum())
                    sel[r][di, 1] += int(dis.sum())
                    sel_all[r][di, 0] += int((ch == best)[v].sum())
                    sel_all[r][di, 1] += int(v.sum())
                ch = W["hyper_gate"].argmax(1)
                contrib[di] += (Ah[0][ch] * Fn_i[torch.arange(len(ch), device=device), ch]).abs()[v].mean(0).double().cpu()
                if d not in maps:
                    maps[d] = {"image": x[i].cpu(), "gt": y[i].cpu(), "ign": ~v.view(h, w).cpu(),
                               **{r: W[r].argmax(1).view(h, w).cpu() for r in
                                  ("own_domain", "oracle", "class_iou", "hyper_gate")}}

    # ---------------- results ----------------
    def miou(c):
        t = iou_table(c)
        return float(torch.nanmean(t) * 100)

    rows = []
    for r in RULES:
        for d in [*doms, "all"]:
            sl = [dom_ids[x] for x in doms] if d == "all" else [dom_ids[d]]
            c = cms[r][sl].sum(0)
            rows.append({"rule": r, "domain": d, "fused_miou": round(miou(c), 2),
                         "nll": round(float(nll[r][sl].sum() / npix[sl].sum()), 4),
                         "select_acc_disagree": round(float(sel[r][sl, 0].sum() / sel[r][sl, 1].sum().clamp(min=1) * 100), 2),
                         "select_acc_all": round(float(sel_all[r][sl, 0].sum() / sel_all[r][sl, 1].sum().clamp(min=1) * 100), 2),
                         "disagree_pixel_pct": round(float(ndis[sl].sum() / npix[sl].sum() * 100), 2)})
    if "all" in [r["domain"] for r in rows]:
        # 'all' fused mIoU = mean of the per-domain mIoUs (domains weighted equally)
        for r in RULES:
            vals = [x["fused_miou"] for x in rows if x["rule"] == r and x["domain"] != "all"]
            next(x for x in rows if x["rule"] == r and x["domain"] == "all")["fused_miou"] = round(sum(vals) / len(vals), 2)
    with (out / "gate_results.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    get = lambda r, k: next(x[k] for x in rows if x["rule"] == r and x["domain"] == "all")
    best_pixel = max(("linear_gate", "hyper_gate"), key=lambda r: get(r, "select_acc_disagree"))
    gap = get(best_pixel, "select_acc_disagree") - get("class_iou_hard", "select_acc_disagree")
    gap_d = get(best_pixel, "select_acc_disagree") - get("class_iou_domain", "select_acc_disagree")
    verdict = (f"{LABEL[best_pixel]} picks the better teacher {gap:+.1f} points vs the class-IoU rule "
               f"({gap_d:+.1f} vs the per-domain class-IoU rule) on disagreement pixels: "
               + ("ADD the pixel gate" if gap >= a.margin else
                  f"below the {a.margin:g}-point bar, keep class-level trust"))
    A_mean = (A_dom / n_img.clamp(min=1)[:, None, None].double())
    summary = {
        "teachers": names, "domains": doms, "config": str(cpath),
        "fit_split": "val", "score_split": "test", "fit_images": int(I), "fit_pixels": int(len(S_y)),
        "labels_used_for_fitting": True, "resolution": "teacher output (stride 4 of the eval resize)",
        "calibration_temperature": dict(zip(names, temps.tolist())), "tau_class_iou": tau,
        "tau_class_iou_domain": tau_d, "fit_nll_heldout": {"linear_gate": nll_lin, "hyper_gate": nll_hyp},
        "features": FEATS, "linear_gate_A": lin.A.detach().cpu().tolist(), "linear_gate_b": lin.b.detach().cpu().tolist(),
        "hyper_gate_mean_A_per_domain": {d: A_mean[dom_ids[d]].tolist() for d in doms},
        "hyper_gate_mean_abs_contribution_per_domain": {
            d: dict(zip(FEATS, (contrib[dom_ids[d]] / n_img[dom_ids[d]].clamp(min=1)).tolist())) for d in doms},
        "class_iou_R_pool": {t: dict(zip(cfg["classes"], (R_pool[k] * 100).round(decimals=1).tolist())) for k, t in enumerate(names)},
        "verdict": verdict, "minutes": round((time.time() - t_start) / 60, 1),
    }
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n[gate] rule                          fused mIoU   select@disagree   NLL")
    for r in RULES:
        print(f"[gate] {LABEL[r]:32s} {get(r, 'fused_miou'):8.2f}   {get(r, 'select_acc_disagree'):10.2f}   {get(r, 'nll'):.4f}")
    print(f"[gate] teachers disagree about correctness on {get('average', 'disagree_pixel_pct'):.1f}% of pixels")
    print(f"[gate] {verdict}")

    figures(out, rows, doms, names, summary, maps, cfg, a.formats)
    print(f"[gate] wrote {out} in {summary['minutes']} min")


# ---------------------------------------------------------------------------------- figures
def figures(out, rows, doms, names, summary, maps, cfg, formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from visualize import denorm
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight"})

    def save(fig, name):
        for ext in formats:
            fig.savefig(out / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print(f"[gate] {name}")

    cols = [*doms, "all"]
    for key, name, ylabel in (("fused_miou", "GT1_fused_target_miou", "Fused-target mIoU (%)"),
                              ("select_acc_disagree", "GT2_selection_accuracy",
                               "Picks the best teacher (%), disagreement pixels")):
        fig, ax = plt.subplots(figsize=(11, 4.2))
        wdt = 0.8 / len(RULES)
        for j, r in enumerate(RULES):
            vals = [next(x[key] for x in rows if x["rule"] == r and x["domain"] == d) for d in cols]
            ax.bar(np.arange(len(cols)) + (j - len(RULES) / 2 + 0.5) * wdt, vals, wdt * 0.9, color=PAL[j % len(PAL)],
                   label=LABEL[r])
        ax.set_xticks(np.arange(len(cols)), [*doms, "mean" if key == "fused_miou" else "all pixels"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#e6e6e6")
        ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        save(fig, name)

    K, J = len(names), len(FEATS)
    panels = [("Fixed linear gate", np.array(summary["linear_gate_A"]))] + \
             [(f"Hypernetwork, {d}", np.array(summary["hyper_gate_mean_A_per_domain"][d])) for d in doms]
    vmax = max(np.abs(p).max() for _, p in panels) or 1
    fig, axs = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.9), sharey=True)
    for ax, (title, A) in zip(np.atleast_1d(axs), panels):
        im = ax.imshow(A, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(J), FEATS, fontsize=7, rotation=40, ha="right")
        ax.set_yticks(range(K), [f"T:{n}" for n in names], fontsize=8)
        for i in range(K):
            for j in range(J):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(A[i, j]) > 0.6 * vmax else "black")
    fig.colorbar(im, ax=axs, shrink=0.8, label="coefficient A (per standardised feature)")
    save(fig, "GT3_gate_coefficients")

    tc = ListedColormap(PAL[:K])
    for d, m in maps.items():
        keys = ("own_domain", "oracle", "class_iou", "hyper_gate")
        fig, axs = plt.subplots(1, 2 + len(keys), figsize=(3.3 * (2 + len(keys)), 2.2))
        img = denorm(F.interpolate(m["image"][None], size=m["gt"].shape, mode="bilinear", align_corners=False)[0])
        axs[0].imshow(img)
        axs[0].set_title(f"{d}: image", fontsize=9)
        axs[1].imshow(colorize(m["gt"].numpy(), cfg["colors"], cfg["ignore_index"]))
        axs[1].set_title("ground truth", fontsize=9)
        for ax, k in zip(axs[2:], keys):
            t = np.ma.masked_array(m[k].numpy(), m["ign"].numpy())
            ax.imshow(t, cmap=tc, vmin=-0.5, vmax=K - 0.5, interpolation="nearest")
            ax.set_title(LABEL[k], fontsize=9)
        for ax in axs:
            ax.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=PAL[k]) for k in range(K)]
        fig.legend(handles, [f"teacher {n}" for n in names], ncol=K, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, -0.12), fontsize=8)
        save(fig, f"GT4_trust_map_{d}")


if __name__ == "__main__":
    main()
