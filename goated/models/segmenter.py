"""Encoders (BatchNorm CNNs and a DINOv2 ViT) + DeepLabV3+ / DeepLabV3 decoders.

Output: logits at stride 4 (ceil(H/4) x ceil(W/4), identical for every encoder/decoder so a
teacher and a student of different families can be distilled pixel-to-pixel) and the
pre-classifier pixel features (used by class-prototype replay).

Default pair (configs/base.yaml):
  teacher  dinov2_vitb14 encoder + DeepLabV3+ decoder (the decoder's BatchNorm layers are what
           the data-free router reads; the ViT itself has only LayerNorm)
  student  resnet50 (output stride 8) + DeepLabV3 decoder  ==  DeepLabV3-ResNet50"""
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
    torchvision's DeepLabV3 trained on COCO with VOC labels; resnet50/101 only) or false."""

    def __init__(self, depth, pretrained, output_stride):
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

    def forward(self, x):
        low = self.layer1(self.stem(x))
        return low, self.layer4(self.layer3(self.layer2(low)))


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

    The ViT has no BatchNorm: BN-statistic components only see the decoder's BN layers."""

    NAMES = {"dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
             "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
             "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
             "dinov2_vitg14": "vit_giant_patch14_dinov2.lvd142m"}

    def __init__(self, name, pretrained, low_layer=3, high_layers=(11,), grad_checkpointing=False):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("DINOv2 encoders need timm>=0.9.11: pip install timm") from e
        self.vit = timm.create_model(self.NAMES[name], pretrained=bool(pretrained), num_classes=0,
                                     dynamic_img_size=True)
        if grad_checkpointing:
            self.vit.set_grad_checkpointing(True)
        self.patch = self.vit.patch_embed.patch_size[0]
        self.low_layer, self.high_layers = int(low_layer), [int(i) for i in high_layers]
        n = len(self.vit.blocks)
        if not all(0 <= i < n for i in [self.low_layer, *self.high_layers]):
            raise ValueError(f"{name} has {n} blocks; got low_layer={low_layer}, high_layers={high_layers}")

    def forward(self, x):
        H, W = x.shape[-2:]
        p = self.patch
        Hr, Wr = -(-H // p) * p, -(-W // p) * p
        if (Hr, Wr) != (H, W):
            x = F.interpolate(x, size=(Hr, Wr), mode="bilinear", align_corners=False)
        idx = sorted(set([self.low_layer, *self.high_layers]))
        feats = self.vit.forward_intermediates(x, indices=idx, norm=True, output_fmt="NCHW",
                                               intermediates_only=True)
        by = dict(zip(idx, feats))
        low = F.interpolate(by[self.low_layer], size=(-(-H // 4), -(-W // 4)), mode="bilinear", align_corners=False)
        high = torch.cat([by[i] for i in self.high_layers], 1)
        return low, high


def build_encoder(spec):
    name = spec["encoder"]
    if name == "tiny":
        return TinyEncoder(spec.get("tiny_width", 16))
    if name.startswith("resnet"):
        return ResNetEncoder(int(name[6:]), spec.get("pretrained", True), spec.get("output_stride", 16))
    if name in ("mobilenet_v2", "mobilenet_v3_large", "mobilenet_v3_small"):
        return MobileNetEncoder(name, spec.get("pretrained", True))
    if name in DINOv2Encoder.NAMES:
        return DINOv2Encoder(name, spec.get("pretrained", True), spec.get("low_layer", 3),
                             spec.get("high_layers", [11]), spec.get("grad_checkpointing", False))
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
    freeze_backbone: true keeps the encoder fixed (requires_grad False, eval mode)."""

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
        low, high = self.encoder(x)
        if self.decoder_kind == "deeplabv3plus":
            h = F.interpolate(self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False)
            feats = self.fuse(torch.cat([h, self.low_proj(low)], 1))
        else:
            size = (-(-x.shape[-2] // 4), -(-x.shape[-1] // 4))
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
