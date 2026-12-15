"""Exemplar buffer with teacher echoes (components 3, 4), plain exemplar replay (10)
and stochastic restore (11)."""
import random
import torch
import torch.nn.functional as F


def vog_scores(models, x):
    """Variance of input gradients across models (DoSe Sec. 3.3, two checkpoints).
    Per image: mean over pixels of std across models of d(sum max-logit)/dx."""
    grads = []
    for m in models:
        was = m.training
        m.eval()
        xi = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            score = m(xi).float().max(1).values.sum()
            g, = torch.autograd.grad(score, xi)
        m.train(was)
        grads.append(g.abs().mean(1))  # channel-pooled gradient magnitude map [B,H,W]
    G = torch.stack(grads)
    return G.std(0, unbiased=False).flatten(1).mean(1)


def entropy_scores(p1):
    return -(p1 * torch.log(p1.clamp_min(1e-8))).sum(1).flatten(1).mean(1)


class ExemplarBuffer:
    """Per-stage buckets of the highest-priority images. With echoes, each entry also stores
    the stage teacher's top-k T=1 probabilities, pooled to 1/stride of the input."""

    def __init__(self, per_stage, topk, stride, store_labels):
        self.cap, self.topk, self.stride, self.store_labels = per_stage, topk, stride, store_labels
        self.buckets = {}

    def __len__(self):
        return sum(len(b) for b in self.buckets.values())

    def _compress(self, p1, size):
        h, w = max(1, size[0] // self.stride), max(1, size[1] // self.stride)
        p = F.adaptive_avg_pool2d(p1.float(), (h, w))
        k = min(self.topk, p.shape[1])
        vals, idx = p.topk(k, dim=1)
        return vals.half().cpu(), idx.to(torch.int16).cpu(), p.shape[1]

    def offer(self, stage, images, domains, priorities, teacher_p1=None, labels=None):
        bucket = self.buckets.setdefault(stage, [])
        echo = self._compress(teacher_p1, images.shape[-2:]) if teacher_p1 is not None else None
        for i in range(images.shape[0]):
            pr = float(priorities[i])
            if len(bucket) >= self.cap:
                j = min(range(len(bucket)), key=lambda t: bucket[t]["priority"])
                if pr <= bucket[j]["priority"]:
                    continue
                bucket.pop(j)
            bucket.append({
                "image": images[i].detach().half().cpu(),
                "domain": int(domains[i]),
                "priority": pr,
                "echo": (echo[0][i], echo[1][i], echo[2]) if echo else None,
                "label": labels[i].to(torch.uint8).cpu() if (labels is not None and self.store_labels) else None,
            })

    @staticmethod
    def _expand(vals, idx, C):
        vals, idx = vals.float(), idx.long()
        k = vals.shape[0]
        rest = ((1 - vals.sum(0, keepdim=True)).clamp_min(0) / max(C - k, 1)) if C > k else torch.zeros_like(vals[:1])
        p = rest.expand(C, *vals.shape[1:]).clone()
        p.scatter_(0, idx, vals)
        return p / p.sum(0, keepdim=True).clamp_min(1e-8)

    def sample(self, n, size, device, exclude=()):
        keys = [k for k, b in self.buckets.items() if b and k not in exclude]
        if not keys:
            return None
        src = [random.choice(keys) for _ in range(n)]
        picks = [random.choice(self.buckets[k]) for k in src]
        imgs = torch.stack([F.interpolate(e["image"].float()[None], size=size, mode="bilinear",
                                          align_corners=False)[0] if e["image"].shape[-2:] != tuple(size)
                            else e["image"].float() for e in picks]).to(device)
        out = {"image": imgs, "domain": torch.tensor([e["domain"] for e in picks], device=device),
               "stages": src}  # which stage buckets (and so which past teachers' echoes) were replayed
        if all(e["echo"] is not None for e in picks):
            ps = [self._expand(*e["echo"]) for e in picks]
            hw = ps[0].shape[-2:]
            out["echo"] = torch.stack([F.interpolate(p[None], size=hw, mode="bilinear", align_corners=False)[0]
                                       if p.shape[-2:] != hw else p for p in ps]).to(device)
        if all(e["label"] is not None for e in picks):
            labs = [e["label"].long() for e in picks]
            out["label"] = torch.stack([F.interpolate(l[None, None].float(), size=size, mode="nearest")[0, 0].long()
                                        if l.shape != tuple(size) else l for l in labs]).to(device)
        return out

    def state_dict(self):
        return {"buckets": self.buckets}

    def load_state_dict(self, sd):
        self.buckets = sd["buckets"]

    def summary(self):
        return {k: {"size": len(b), "min_priority": min((e["priority"] for e in b), default=None)}
                for k, b in self.buckets.items()}


class ReplayMemory:
    """Plain experience replay (component 10): a reservoir sample of real past images.

    Every stage keeps a uniform random sample of the images it saw (reservoir sampling, so
    each image of the stage is equally likely to be kept, whatever the stage length). Each
    entry stores the image and a hard per-pixel target: the ground truth under supervised_ce,
    else the stage teacher's confident argmax (pixels below `confidence` -> ignore). Replay
    draws images from past stages and trains the whole student on them with plain CE."""

    def __init__(self, per_stage, seed=0):
        self.cap = per_stage
        self.buckets, self.seen = {}, {}
        self.rng = random.Random(seed)

    def __len__(self):
        return sum(len(b) for b in self.buckets.values())

    @torch.no_grad()
    def offer(self, stage, images, domains, targets):
        bucket = self.buckets.setdefault(stage, [])
        for i in range(images.shape[0]):
            n = self.seen.get(stage, 0)
            self.seen[stage] = n + 1
            if len(bucket) < self.cap:
                slot = None
            else:
                j = self.rng.randrange(n + 1)
                if j >= self.cap:
                    continue
                slot = j
            entry = {"image": images[i].detach().half().cpu(), "domain": int(domains[i]),
                     "target": targets[i].detach().to(torch.uint8).cpu()}
            if slot is None:
                bucket.append(entry)
            else:
                bucket[slot] = entry

    def sample(self, n, size, device, exclude=()):
        keys = [k for k, b in self.buckets.items() if b and k not in exclude]
        if not keys:
            return None
        picks = [self.rng.choice(self.buckets[self.rng.choice(keys)]) for _ in range(n)]
        size = tuple(size)
        imgs = torch.stack([e["image"].float() if e["image"].shape[-2:] == size else
                            F.interpolate(e["image"].float()[None], size=size, mode="bilinear", align_corners=False)[0]
                            for e in picks]).to(device)
        tgts = torch.stack([e["target"].long() if e["target"].shape == size else
                            F.interpolate(e["target"][None, None].float(), size=size, mode="nearest")[0, 0].long()
                            for e in picks]).to(device)
        return {"image": imgs, "target": tgts, "domain": torch.tensor([e["domain"] for e in picks], device=device)}

    def state_dict(self):
        return {"buckets": self.buckets, "seen": self.seen, "rng": self.rng.getstate()}

    def load_state_dict(self, sd):
        self.buckets, self.seen = sd["buckets"], sd["seen"]
        if "rng" in sd:
            self.rng.setstate(sd["rng"])

    def summary(self):
        return {k: {"size": len(b), "seen": self.seen.get(k, 0)} for k, b in self.buckets.items()}


class StochasticRestore:
    """theta <- M * theta_anchor + (1 - M) * theta, M ~ Bernoulli(p) per weight (DoSe/CoTTA)."""

    def __init__(self, model, p):
        self.p = p
        self.anchor = {n: q.detach().clone() for n, q in model.named_parameters() if q.requires_grad}
        self.model = model

    @torch.no_grad()
    def step(self):
        for n, q in self.model.named_parameters():
            if n in self.anchor:
                mask = torch.rand_like(q) < self.p
                q.copy_(torch.where(mask, self.anchor[n], q))
