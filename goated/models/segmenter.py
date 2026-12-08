"""Encoders (BatchNorm CNNs and a DINOv2 ViT) + DeepLabV3+ / DeepLabV3 decoders.

Output: logits at stride 4 (ceil(H/4) x ceil(W/4), identical for every encoder/decoder so a
teacher and a student of different families can be distilled pixel-to-pixel) and the
pre-classifier pixel features (used by class-prototype replay).

Default pair (configs/base.yaml):
  teacher  dinov2_vitb14 encoder + DeepLabV3+ decoder (the decoder's BatchNorm layers are what
           the data-free router reads; the ViT itself has only LayerNorm)
  student  resnet50 (output stride 8) + DeepLabV3 decoder  ==  DeepLabV3-ResNet50"""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class TinyEncoder(nn.Module):
    """Small random-init CNN for offline tests and the synthetic smoke run."""

    def __init__(self, width=16):
        super().__init__()
        self.low = nn.Sequential(conv_bn(3, width, s=2), conv_bn(width, width, s=2))
        self.high = nn.Sequential(conv_bn(width, width * 2, s=2), conv_bn(width * 2, width * 4, s=2))

    def forward(self, x):
        low = self.low(x)
        return low, self.high(low)


class ResNetEncoder(nn.Module):
    """pretrained: true / "imagenet" (torchvision ImageNet weights), "coco" (backbone of
    torchvision's DeepLabV3 trained on COCO with VOC labels; resnet50/101 only) or false.

    frozen_stages: 0 = nothing frozen, 1 = stem + layer1, 2 = + layer2, 3 = + layer3. Frozen
    stages keep their BatchNorm in eval mode (running statistics fixed), so neither weights nor
    BN statistics drift across domains, and no backward pass runs through them."""

    def __init__(self, depth, pretrained, output_stride, frozen_stages=0):
        super().__init__()
        import torchvision.models as tvm
        fn = {18: tvm.resnet18, 34: tvm.resnet34, 50: tvm.resnet50, 101: tvm.resnet101}[depth]
        kw = {}
        if depth >= 50:
            kw["replace_stride_with_dilation"] = {32: [False, False, False], 16: [False, False, True],
                                                  8: [False, True, True]}[output_stride]
        coco = pretrained == "coco"
        m = fn(weights="DEFAULT" if (pretrained and not coco) else None, **kw)
        if coco:
            if depth not in (50, 101):
                raise ValueError("pretrained: coco needs resnet50 or resnet101")
            dl = {50: tvm.segmentation.deeplabv3_resnet50, 101: tvm.segmentation.deeplabv3_resnet101}[depth]
            sd = dl(weights="DEFAULT", weights_backbone=None).backbone.state_dict()
            m.load_state_dict(sd, strict=False)  # backbone has no fc; dilation does not change weights
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4
        k = int(frozen_stages)
        if not 0 <= k <= 3:
            raise ValueError(f"frozen_stages must be 0-3, got {frozen_stages}")
        self.stages = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]  # plain list: no re-registration
        self.n_frozen = k + 1 if k else 0  # stem counts with layer1
        for mod in self.stages[:self.n_frozen]:
            for p in mod.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        for mod in self.stages[:self.n_frozen]:
            mod.eval()
        return self

    def forward(self, x):
        # No graph through frozen stages unless input gradients are needed (VoG scoring).
        skip_graph = self.n_frozen and not x.requires_grad
        low = None
        for i, stage in enumerate(self.stages):
            with torch.no_grad() if (skip_graph and i < self.n_frozen) else nullcontext():
                x = stage(x)
            if i == 1:
                low = x
        return low, x


class MobileNetEncoder(nn.Module):
    def __init__(self, name, pretrained):
        super().__init__()
        import torchvision.models as tvm
        m = getattr(tvm, name)(weights="DEFAULT" if pretrained else None).features
        # split after the last block whose output is still at stride 4
        with torch.no_grad():
            x, split = torch.zeros(1, 3, 64, 64), 0
            for i, blk in enumerate(m):
                x = blk(x)
                if x.shape[-1] == 16:
                    split = i + 1
        self.low, self.high = m[:split], m[split:]

    def forward(self, x):
        low = self.low(x)
        return low, self.high(low)


class DINOv2Encoder(nn.Module):
    """DINOv2 ViT (timm). Patch 14, so the input is bilinearly resized to the next multiple of 14
    (features then cover exactly the image extent, keeping stride-4 outputs aligned).

    low  = tokens of block `low_layer`, upsampled to stride 4 (ViTs have no stride-4 stage)
    high = tokens of `high_layers` (normed, concatenated), at stride 14 (~ output stride 16)

    frozen_blocks = k > 0 freezes the patch embedding, position embedding, class token and
    blocks 0..k-1. The forward is split at that boundary:
        tokens = embed_frozen(x)                 # stem + blocks[:k], no autograd graph
        low, high = forward_from(tokens, grid)   # blocks[k:] + final norm (trainable)
    so the frozen part can be precomputed once (goated/data/feature_cache.py) and teacher
    training runs only the trainable blocks. All taps must be >= k-1 (block k-1's output is
    the cached tensor itself), which keeps the cached and the live path identical.

    The ViT has no BatchNorm: BN-statistic components only see the decoder's BN layers."""

    NAMES = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
             "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
             "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
             "dinov2_vitg14": "vit_giant_patch14_dinov2.lvd142m"}

    def __init__(self, name, pretrained, low_layer=3, high_layers=(11,), grad_checkpointing=False, frozen_blocks=0):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("DINOv2 encoders need timm>=0.9.11: pip install timm") from e
        self.name = name
        self.vit = timm.create_model(self.NAMES[name], pretrained=bool(pretrained), num_classes=0,
                                     dynamic_img_size=True)
        if grad_checkpointing:
            self.vit.set_grad_checkpointing(True)
        self.patch = self.vit.patch_embed.patch_size[0]
        self.embed_dim = self.vit.embed_dim
        self.prefix = self.vit.num_prefix_tokens
        self.low_layer, self.high_layers = int(low_layer), [int(i) for i in high_layers]
        n = len(self.vit.blocks)
        self.frozen_blocks = k = int(frozen_blocks)
        if not 0 <= k < n:
            raise ValueError(f"frozen_blocks must be in [0, {n - 1}] for {name}, got {k}")
        if not all(max(0, k - 1) <= i < n for i in [self.low_layer, *self.high_layers]):
            raise ValueError(f"{name} with frozen_blocks={k}: low_layer/high_layers must be in [{max(0, k - 1)}, {n - 1}],"
                             f" got low_layer={low_layer}, high_layers={high_layers}")
        if k > 0:
            for m in self.frozen_modules():
                for p in m.parameters(recurse=True) if isinstance(m, nn.Module) else [m]:
                    p.requires_grad_(False)

    def frozen_modules(self):
        v = self.vit
        mods = [v.patch_embed, v.norm_pre, *v.blocks[:self.frozen_blocks]]
        params = [p for p in (getattr(v, "cls_token", None), getattr(v, "reg_token", None), v.pos_embed)
                  if isinstance(p, nn.Parameter)]
        return mods + params

    def train(self, mode=True):
        super().train(mode)
        for m in self.frozen_modules():
            if isinstance(m, nn.Module):
                m.eval()
        return self

    def token_grid(self, H, W):
        p = self.patch
        return -(-H // p), -(-W // p)

    def _resize(self, x):
        gh, gw = self.token_grid(*x.shape[-2:])
        size = (gh * self.patch, gw * self.patch)
        return x if tuple(x.shape[-2:]) == size else F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def embed_frozen(self, x):
        """Normalized images [B,3,H,W] -> tokens after blocks[:frozen_blocks] [B, prefix+gh*gw, D]."""
        v = self.vit
        # No graph through the frozen part, unless someone needs input gradients (VoG scoring).
        with torch.no_grad() if (self.frozen_blocks and not x.requires_grad) else nullcontext():
            t = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(self._resize(x)))))
            for blk in v.blocks[:self.frozen_blocks]:
                t = blk(t)
        return t

    def forward_from(self, tokens, grid, out_hw):
        """tokens: output of block frozen_blocks-1 (or the embedding when 0) -> (low, high)."""
        v, k = self.vit, self.frozen_blocks
        gh, gw = grid
        want = {self.low_layer, *self.high_layers}
        taps = {}
        if k - 1 in want:
            taps[k - 1] = tokens
        t = tokens
        for i in range(k, max(want) + 1):
            t = v.blocks[i](t)
            if i in want:
                taps[i] = t
        to_map = lambda y: v.norm(y)[:, self.prefix:].reshape(y.shape[0], gh, gw, -1).permute(0, 3, 1, 2).contiguous()
        H, W = out_hw
        low = F.interpolate(to_map(taps[self.low_layer]), size=(-(-H // 4), -(-W // 4)), mode="bilinear",
                            align_corners=False)
        high = torch.cat([to_map(taps[i]) for i in self.high_layers], 1)
        return low, high

    def forward(self, x):
        H, W = x.shape[-2:]
        return self.forward_from(self.embed_frozen(x), self.token_grid(H, W), (H, W))


def build_encoder(spec):
    name = spec["encoder"]
    if name == "tiny":
        return TinyEncoder(spec.get("tiny_width", 16))
    if name.startswith("resnet"):
        return ResNetEncoder(int(name[6:]), spec.get("pretrained", True), spec.get("output_stride", 16),
                             spec.get("frozen_stages", 0))
    if name in ("mobilenet_v2", "mobilenet_v3_large", "mobilenet_v3_small"):
        return MobileNetEncoder(name, spec.get("pretrained", True))
    if name in DINOv2Encoder.NAMES:
        return DINOv2Encoder(name, spec.get("pretrained", True), spec.get("low_layer", 3),
                             spec.get("high_layers", [11]), spec.get("grad_checkpointing", False),
                             spec.get("frozen_blocks", 0))
    raise ValueError(f"Unknown encoder {name}")


class ASPP(nn.Module):
    def __init__(self, cin, cout, rates):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn(cin, cout, 1)] + [conv_bn(cin, cout, 3, d=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False), nn.ReLU(inplace=True))
        self.project = conv_bn(cout * (len(rates) + 2), cout, 1)

    def forward(self, x):
        p = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([b(x) for b in self.branches] + [p], 1))


class Segmenter(nn.Module):
    """decoder: deeplabv3plus (default; ASPP + stride-4 skip) or deeplabv3 (ASPP + 3x3 head,
    no skip, as torchvision's DeepLabV3). Both return stride-4 logits/features.
    freeze_backbone: true keeps the encoder fixed (requires_grad False, eval mode).
    channels_last: true stores conv weights/activations NHWC (faster tensor-core convs; CNNs only)."""

    def __init__(self, spec, num_classes):
        super().__init__()
        self.encoder = build_encoder(spec)
        self.decoder_kind = spec.get("decoder", "deeplabv3plus")
        if self.decoder_kind not in ("deeplabv3plus", "deeplabv3"):
            raise ValueError(f"Unknown decoder {self.decoder_kind}")
        with torch.no_grad():
            was = self.encoder.training
            self.encoder.eval()
            low, high = self.encoder(torch.zeros(1, 3, 64, 64))
            self.encoder.train(was)
        w = spec.get("width", 256)
        self.aspp = ASPP(high.shape[1], w, spec.get("aspp_rates", [6, 12, 18]))
        if self.decoder_kind == "deeplabv3plus":
            self.low_proj = conv_bn(low.shape[1], spec.get("low_width", 48), 1)
            self.fuse = nn.Sequential(conv_bn(w + spec.get("low_width", 48), w), conv_bn(w, w))
        else:
            self.head = conv_bn(w, w)
        self.classifier = nn.Conv2d(w, num_classes, 1)
        self.feature_dim = w
        self.channels_last = bool(spec.get("channels_last", False))
        if self.channels_last:
            self.to(memory_format=torch.channels_last)
        self.backbone_frozen = bool(spec.get("freeze_backbone", False))
        if self.backbone_frozen:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.encoder.eval()
        return self

    def forward(self, x, return_features=False):
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        low, high = self.encoder(x)
        return self._decode(low, high, x.shape[-2:], return_features)

    def forward_cached(self, tokens, grid, image_hw, return_features=False):
        """Teacher training from the frozen-block feature cache: `tokens` are the cached outputs
        of the encoder's frozen blocks; runs only the trainable blocks + decoder. Same result as
        forward() on the image the tokens were computed from."""
        if not hasattr(self.encoder, "forward_from"):
            raise TypeError("forward_cached needs a DINOv2 encoder with frozen_blocks > 0")
        p = next(self.encoder.vit.blocks[-1].parameters())
        low, high = self.encoder.forward_from(tokens.to(p.dtype), grid, image_hw)
        return self._decode(low, high, image_hw, return_features)

    def _decode(self, low, high, image_hw, return_features):
        if self.decoder_kind == "deeplabv3plus":
            h = F.interpolate(self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False)
            feats = self.fuse(torch.cat([h, self.low_proj(low)], 1))
        else:
            size = (-(-image_hw[0] // 4), -(-image_hw[1] // 4))
            feats = F.interpolate(self.head(self.aspp(high)), size=size, mode="bilinear", align_corners=False)
        logits = self.classifier(feats)
        return (logits, feats) if return_features else logits

    def param_groups(self, lr, backbone_lr_mult=1.0):
        """Optimizer groups: encoder at lr * backbone_lr_mult, decoder at lr. Frozen params skipped."""
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        ids = {id(p) for p in self.encoder.parameters()}
        dec = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
        groups = [{"params": dec, "lr": lr}]
        if enc:
            groups.append({"params": enc, "lr": lr * backbone_lr_mult})
        return groups

    def classify_features(self, z):
        """Apply the 1x1 classifier to feature vectors [N, D] -> logits [N, C]."""
        return F.linear(z, self.classifier.weight.flatten(1), self.classifier.bias)


def upsample(logits, size):
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)
