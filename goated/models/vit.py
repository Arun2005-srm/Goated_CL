"""Teacher: ViT-B/16 backbone + BatchNorm multi-level decoder.

The backbone is torchvision's `vit_b_16` (ImageNet weights, default SWAG-E2E fine-tuned at
384 px). It runs at any input size that is a multiple of 16: the position embedding is
interpolated to the token grid on the fly. Four transformer blocks are tapped (default
3, 5, 7, 11, the standard ViT-B/UPerNet choice) and turned into a stride-4/8/16/32 pyramid
(ViTDet-style deconv / identity / max-pool), then fused into stride-4 decoder features.

The decoder uses BatchNorm on purpose: the data-free router (`auto_domain_routing`) reads
BN running statistics of the teacher, and a ViT has LayerNorm only."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VIT_B16_WEIGHTS = ("IMAGENET1K_SWAG_E2E_V1", "IMAGENET1K_SWAG_LINEAR_V1", "IMAGENET1K_V1")


def conv_bn(i, o, k=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ViTSegmenter(nn.Module):
    patch = 16

    def __init__(self, spec, num_classes):
        super().__init__()
        import torchvision.models as tvm
        pretrained = bool(spec.get("pretrained", True))
        wname = spec.get("weights", "IMAGENET1K_SWAG_E2E_V1")
        if pretrained and wname not in VIT_B16_WEIGHTS:
            raise ValueError(f"models.teacher.weights must be one of {VIT_B16_WEIGHTS}")
        weights = getattr(tvm.ViT_B_16_Weights, wname) if pretrained else None
        # image_size only fixes the stored position-embedding grid (384 -> 24x24 for SWAG-E2E).
        kw = {} if pretrained else {"image_size": int(spec.get("pos_grid_size", 384))}
        self.vit = tvm.vit_b_16(weights=weights, **kw)
        self.vit.heads = nn.Identity()  # classification head unused
        D = self.vit.hidden_dim
        L = len(self.vit.encoder.layers)
        self.out_indices = list(spec.get("out_indices", [3, 5, 7, 11]))
        if len(self.out_indices) != 4 or not all(0 <= i < L for i in self.out_indices):
            raise ValueError(f"models.teacher.out_indices must be 4 block indices in [0, {L - 1}]")
        self.taps_norm = nn.ModuleList([nn.LayerNorm(D, eps=1e-6) for _ in self.out_indices])
        w = int(spec.get("width", 256))
        # stride 16 tokens -> pyramid at strides 4, 8, 16, 32
        self.pyramid = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(D, D // 2, 2, 2), nn.BatchNorm2d(D // 2), nn.GELU(),
                          nn.ConvTranspose2d(D // 2, D // 4, 2, 2)),
            nn.ConvTranspose2d(D, D // 2, 2, 2),
            nn.Identity(),
            nn.MaxPool2d(2),
        ])
        chans = [D // 4, D // 2, D, D]
        self.lateral = nn.ModuleList([nn.Sequential(conv_bn(c, w, 1), conv_bn(w, w)) for c in chans])
        self.fuse = conv_bn(4 * w, w)
        self.dropout = nn.Dropout2d(float(spec.get("dropout", 0.1)))
        self.classifier = nn.Conv2d(w, num_classes, 1)
        self.feature_dim = w
        self.output_stride = 4

    # ------------------------------------------------------------------ backbone
    def _pos_embed(self, h, w):
        pos = self.vit.encoder.pos_embedding  # [1, 1 + g*g, D]
        cls_pos, grid = pos[:, :1], pos[:, 1:]
        g = int(math.isqrt(grid.shape[1]))
        if (h, w) == (g, g):
            return pos
        grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid.float(), size=(h, w), mode="bicubic", align_corners=False).to(pos.dtype)
        return torch.cat([cls_pos, grid.flatten(2).transpose(1, 2)], 1)

    def backbone(self, x):
        B, _, H, W = x.shape
        ph, pw = (-H) % self.patch, (-W) % self.patch
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        t = self.vit.conv_proj(x)
        h, w = t.shape[-2:]
        t = t.flatten(2).transpose(1, 2)
        t = torch.cat([self.vit.class_token.expand(B, -1, -1), t], 1) + self._pos_embed(h, w)
        t = self.vit.encoder.dropout(t)
        taps, j = [], 0
        for i, blk in enumerate(self.vit.encoder.layers):
            t = blk(t)
            if i in self.out_indices:
                f = self.taps_norm[j](t[:, 1:])
                taps.append(f.transpose(1, 2).reshape(B, -1, h, w))
                j += 1
        return taps

    # ------------------------------------------------------------------ head
    def forward(self, x, return_features=False):
        taps = self.backbone(x)
        levels = [lat(pyr(f)) for f, pyr, lat in zip(taps, self.pyramid, self.lateral)]
        size = levels[0].shape[-2:]
        levels = [levels[0]] + [F.interpolate(l, size=size, mode="bilinear", align_corners=False) for l in levels[1:]]
        feats = self.fuse(torch.cat(levels, 1))
        logits = self.classifier(self.dropout(feats))
        return (logits, feats) if return_features else logits

    def param_groups(self, oc):
        """AdamW groups: layer-wise lr decay over ViT blocks, `head_lr_mult` for the decoder,
        no weight decay on biases / norms / position and class tokens."""
        decay = float(oc.get("layer_decay", 1.0))
        L = len(self.vit.encoder.layers)
        head_mult = float(oc.get("head_lr_mult", 1.0))

        def depth(name):
            if name.startswith("vit.conv_proj") or name in ("vit.class_token", "vit.encoder.pos_embedding"):
                return 0
            if name.startswith("vit.encoder.layers."):
                return int(name.split(".")[3].split("_")[-1]) + 1
            return L + 1  # final ln

        groups = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_wd = p.ndim == 1 or n in ("vit.class_token", "vit.encoder.pos_embedding")
            if n.startswith("vit."):
                mult = decay ** (L + 1 - depth(n))
            else:
                mult = head_mult
            key = (round(mult, 8), no_wd)
            groups.setdefault(key, {"params": [], "lr_mult": mult, "no_weight_decay": no_wd})["params"].append(p)
        return list(groups.values())
