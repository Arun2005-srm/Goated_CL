"""DoSe exemplar replay (component 3), teacher echoes stored with it (4) and stochastic restore (11).

DoSe replay (Reddy et al., WACV 2024; authors' code github.com/dose-iitd/code-repository):
  * ONE global memory of `size` exemplars (default 20), shared by all domains seen so far.
  * Selection is ONLINE: every `update_every` steps the incoming batch is scored and offered;
    the memory keeps the highest-priority (most difficult) samples.
  * Difficulty = online Variance of Gradients (VoG): input gradients of the predicted-class
    logit are taken under the student's weights of the previous k iterations, and the
    per-pixel variance across those k checkpoints is averaged over the image.
    (`priority: entropy` is the teacher-softmax-entropy score of the released code.)
  * Every `replay_every` steps, once the memory is full, the WHOLE memory is replayed as its
    own optimisation step (DoSe replays the buffer, it does not mix a few images per batch).
Each exemplar stores the image, its domain, the priority and, when `teacher_echo` is on, the
top-k soft output of the teacher that saw it (DoSe stores the teacher output as well)."""
from collections import deque
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- difficulty scores
class OnlineVoG:
    """Keeps the student's parameters of the last k iterations; `scores(model, x)` returns the
    per-image VoG over those k checkpoints (DoSe: VoG extended to the online setting)."""

    def __init__(self, model, k):
        if k < 2:
            raise ValueError("buffer.vog_checkpoints must be >= 2 (variance needs two checkpoints)")
        self.k = k
        self.snaps = deque(maxlen=k)
        self.model = model

    @torch.no_grad()
    def snapshot(self):
        self.snaps.append({n: p.detach().clone() for n, p in self.model.named_parameters()})

    def ready(self):
        return len(self.snaps) == self.k

    def scores(self, x, amp_ctx):
        from torch.func import functional_call
        m = self.model
        was = m.training
        m.eval()
        buffers = dict(m.named_buffers())
        with torch.no_grad(), amp_ctx:
            cls = m(x).argmax(1, keepdim=True)  # predicted class under the current weights
        grads = []
        for snap in self.snaps:
            xi = x.detach().clone().requires_grad_(True)
            with torch.enable_grad(), amp_ctx:
                logits = functional_call(m, {**snap, **buffers}, (xi,))
                score = logits.float().gather(1, cls).sum()
            g, = torch.autograd.grad(score, xi)
            grads.append(g.float().mean(1))  # channel-averaged input gradient [B,H,W]
            del logits, score
        m.train(was)
        G = torch.stack(grads)                          # [k,B,H,W]
        return G.var(0, unbiased=False).flatten(1).mean(1)


def entropy_scores(p1):
    """Mean per-pixel softmax entropy of the teacher (priority of the released DoSe code)."""
    return -(p1 * torch.log(p1.clamp_min(1e-8))).sum(1).flatten(1).mean(1)


# --------------------------------------------------------------------------- memory
class DoSeReplayBuffer:
    """Global fixed-size memory; a new sample replaces the lowest-priority entry if it is harder."""

    def __init__(self, size, topk, stride, store_labels):
        self.cap, self.topk, self.stride, self.store_labels = size, topk, stride, store_labels
        self.items = []
        self.offered = self.inserted = 0

    def __len__(self):
        return len(self.items)

    def full(self):
        return len(self.items) >= self.cap

    def _compress(self, p1, size):
        h, w = max(1, size[0] // self.stride), max(1, size[1] // self.stride)
        p = F.adaptive_avg_pool2d(p1.float(), (h, w))
        k = min(self.topk, p.shape[1])
        vals, idx = p.topk(k, dim=1)
        return vals.half().cpu(), idx.to(torch.int16).cpu(), p.shape[1]

    def offer(self, stage, images, domains, priorities, teacher_p1=None, labels=None):
        echo = self._compress(teacher_p1, images.shape[-2:]) if teacher_p1 is not None else None
        for i in range(images.shape[0]):
            pr = float(priorities[i])
            self.offered += 1
            if self.full():
                j = min(range(len(self.items)), key=lambda t: self.items[t]["priority"])
                if pr <= self.items[j]["priority"]:
                    continue
                self.items.pop(j)
            self.inserted += 1
            self.items.append({
                "image": images[i].detach().half().cpu(),
                "domain": int(domains[i]),
                "stage": stage,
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

    def chunks(self, chunk, size, device):
        """The whole memory in order, as batches of at most `chunk` (never a batch of 1, which
        BatchNorm cannot train on)."""
        n = len(self.items)
        if n == 0:
            return []
        bounds = list(range(0, n, chunk)) + [n]
        if len(bounds) > 2 and bounds[-1] - bounds[-2] == 1:
            bounds.pop(-2)
        return [self._collate(self.items[a:b], size, device) for a, b in zip(bounds[:-1], bounds[1:])]

    def _collate(self, picks, size, device):
        imgs = torch.stack([F.interpolate(e["image"].float()[None], size=size, mode="bilinear",
                                          align_corners=False)[0] if e["image"].shape[-2:] != tuple(size)
                            else e["image"].float() for e in picks]).to(device)
        out = {"image": imgs, "domain": torch.tensor([e["domain"] for e in picks], device=device),
               "stages": [e["stage"] for e in picks]}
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
        return {"items": self.items, "offered": self.offered, "inserted": self.inserted}

    def load_state_dict(self, sd):
        self.items, self.offered, self.inserted = sd["items"], sd["offered"], sd["inserted"]

    def summary(self):
        per = {}
        for e in self.items:
            s = per.setdefault(e["stage"], {"size": 0, "min_priority": float("inf")})
            s["size"] += 1
            s["min_priority"] = min(s["min_priority"], e["priority"])
        return {"capacity": self.cap, "size": len(self.items), "offered": self.offered,
                "inserted": self.inserted, "per_stage": per}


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
