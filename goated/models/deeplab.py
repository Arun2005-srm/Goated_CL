"""Student: DeepLabV3 on a dilated ResNet-50 ("DeepLabV3-R50"), interchangeable with DeepLabV3+.

    arch: deeplabv3      torchvision DeepLabV3 head (ASPP -> 3x3 conv-BN-ReLU -> 1x1), logits at
                         the backbone output stride (8 by default)
    arch: deeplabv3plus  same ASPP plus the stride-4 low-level skip of DeepLabV3+, logits at stride 4

Both share the backbone and ASPP module names, so `backbone`, `output_stride` and `pretrained`
work identically for either head:

    backbone:      resnet50 (default) | resnet101
    output_stride: 8 (default, best accuracy) | 16 (about 2x cheaper layer3/4)
    pretrained:    coco     torchvision COCO(VOC-label) DeepLabV3 checkpoint: backbone + ASPP
                            (+ the 3x3 head conv for arch=deeplabv3); the classifier is new
                   imagenet ImageNet ResNet backbone only
                   none     random init (offline smoke test)"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def _pretrained_mode(v):
    if v is True:
        return "imagenet"
    if v in (False, None):
        return "none"
    if v not in ("coco", "imagenet", "none"):
        raise ValueError("models.student.pretrained must be coco | imagenet | none")
    return v


class DeepLabV3Segmenter(nn.Module):
    def __init__(self, spec, num_classes):
        super().__init__()
        import torchvision.models as tvm
        from torchvision.models.segmentation.deeplabv3 import ASPP
        arch = spec.get("arch", "deeplabv3")
        if arch not in ("deeplabv3", "deeplabv3plus"):
            raise ValueError(f"Unknown student arch {arch}")
        name = spec.get("backbone", "resnet50")
        if name not in ("resnet50", "resnet101"):
            raise ValueError("models.student.backbone must be resnet50 or resnet101")
        os_ = int(spec.get("output_stride", 8))
        if os_ not in (8, 16):
            raise ValueError("models.student.output_stride must be 8 or 16")
        mode = _pretrained_mode(spec.get("pretrained", "coco"))
        dil = {8: [False, True, True], 16: [False, False, True]}[os_]
        r = getattr(tvm, name)(weights="DEFAULT" if mode == "imagenet" else None, replace_stride_with_dilation=dil)
        del r.fc, r.avgpool
        self.backbone = r  # keys backbone.conv1/bn1/layer1..4 == torchvision DeepLabV3 keys
        w = int(spec.get("width", 256))
        rates = spec.get("aspp_rates") or ([12, 24, 36] if os_ == 8 else [6, 12, 18])
        self.aspp = ASPP(2048, list(rates), w)
        # The ASPP image-pooling branch normalises a 1x1 map: its BN statistics carry no spatial
        # information, so BN-prototype components skip it.
        self.aspp.convs[-1][2]._skip_bn_stats = True
        self.plus = arch == "deeplabv3plus"
        if self.plus:
            lw = int(spec.get("low_width", 48))
            self.low_proj = conv_bn(256, lw, 1)
            self.head = nn.Sequential(conv_bn(w + lw, w), conv_bn(w, w))
        else:
            self.head = conv_bn(w, w)  # == torchvision DeepLabHead[1:4]
        self.classifier = nn.Conv2d(w, num_classes, 1)
        self.feature_dim = w
        self.output_stride = 4 if self.plus else os_
        if mode == "coco":
            self._load_coco(name, w)

    def _load_coco(self, name, w):
        import torchvision.models.segmentation as seg
        src = getattr(seg, f"deeplabv3_{name}")(weights="DEFAULT").state_dict()
        sd = {}
        for k, v in src.items():
            if k.startswith("backbone."):
                sd[k] = v
            elif k.startswith("classifier.0.") and w == 256:
                sd["aspp." + k[len("classifier.0."):]] = v
            elif not self.plus and w == 256 and k.startswith(("classifier.1.", "classifier.2.")):
                i = int(k.split(".")[1]) - 1
                sd[f"head.{i}." + k.split(".", 2)[2]] = v
        missing, unexpected = self.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"COCO DeepLabV3 weights did not map cleanly: {unexpected[:5]}")

    def forward(self, x, return_features=False):
        b = self.backbone
        low = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x)))))
        high = b.layer4(b.layer3(b.layer2(low)))
        f = self.aspp(high)
        if self.plus:
            f = F.interpolate(f, size=low.shape[-2:], mode="bilinear", align_corners=False)
            f = torch.cat([f, self.low_proj(low)], 1)
        feats = self.head(f)
        logits = self.classifier(feats)
        return (logits, feats) if return_features else logits

    def param_groups(self, oc):
        """Backbone at the base lr, ASPP/decoder/classifier at `head_lr_mult` x lr; no weight decay
        on BN and bias parameters."""
        head_mult = float(oc.get("head_lr_mult", 1.0))
        groups = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            mult = 1.0 if n.startswith("backbone.") else head_mult
            no_wd = p.ndim == 1
            groups.setdefault((mult, no_wd), {"params": [], "lr_mult": mult, "no_weight_decay": no_wd})["params"].append(p)
        return list(groups.values())

