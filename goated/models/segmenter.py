"""Model factory. Teacher: ViT-B/16 (`arch: vit_b_16`). Student: DeepLabV3-R50 (`arch: deeplabv3`),
interchangeable with DeepLabV3+ (`arch: deeplabv3plus`).

Every model returns logits at its output stride and, with `return_features=True`, the
pre-classifier decoder features (used by the visualisation t-SNE)."""
import torch.nn.functional as F

from .vit import ViTSegmenter
from .deeplab import DeepLabV3Segmenter

ARCHS = {"vit_b_16": ViTSegmenter, "deeplabv3": DeepLabV3Segmenter, "deeplabv3plus": DeepLabV3Segmenter}


def build_model(spec, num_classes):
    if "encoder" in spec and "arch" not in spec:
        raise ValueError(f"Model spec {spec} uses the removed `encoder:` key (tiny/resnet/mobilenet encoders were "
                         f"deleted). Use arch: vit_b_16 (teacher) or arch: deeplabv3 | deeplabv3plus (student); "
                         f"checkpoints of the old encoders cannot be loaded and must be retrained.")
    arch = spec.get("arch")
    if arch not in ARCHS:
        raise ValueError(f"Unknown model arch '{arch}'; expected one of {list(ARCHS)}")
    return ARCHS[arch](spec, num_classes)


def param_groups(model, oc):
    """Optimizer parameter groups ({params, lr_mult, no_weight_decay}) of a model."""
    return model.param_groups(oc)


def upsample(logits, size):
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)
