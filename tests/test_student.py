"""DeepLab-ResNet student: partial freezing, decoder variants, runtime settings."""
import copy

import pytest
import torch

from goated.engine.common import _RT, build_optimizer, configure_runtime, make_scaler
from goated.models.segmenter import Segmenter

SPEC = {"encoder": "resnet50", "decoder": "deeplabv3plus", "pretrained": False, "output_stride": 16, "width": 32,
        "low_width": 16, "aspp_rates": [6, 12, 18], "frozen_stages": 1}


def test_frozen_stages_fix_weights_and_bn_stats_but_keep_input_grad():
    m = Segmenter(SPEC, 5).train()
    enc = m.encoder
    assert not any(p.requires_grad for mod in (enc.stem, enc.layer1) for p in mod.parameters())
    assert all(p.requires_grad for p in enc.layer2.parameters())
    assert not enc.stem[1].training and not enc.layer1[0].bn1.training and enc.layer2[0].bn1.training
    rm = enc.layer1[0].bn1.running_mean.clone()
    x = torch.randn(2, 3, 64, 128)
    m(x).mean().backward()
    assert torch.equal(rm, enc.layer1[0].bn1.running_mean)        # frozen BN statistics do not drift
    assert enc.layer1[0].conv1.weight.grad is None and enc.layer2[0].conv1.weight.grad is not None
    xi = x[:1].clone().requires_grad_(True)                       # VoG still gets input gradients
    g, = torch.autograd.grad(m(xi).max(1).values.sum(), xi)
    assert g.abs().sum() > 0
    old = copy.deepcopy(m)                                        # old-student copy keeps the same structure
    assert old.encoder.stages[0] is old.encoder.stem and old.encoder.stages[0] is not enc.stem


@pytest.mark.parametrize("decoder,os_", [("deeplabv3plus", 16), ("deeplabv3", 8), ("deeplabv3plus", 8)])
def test_student_variants_return_stride4(decoder, os_):
    m = Segmenter({**SPEC, "decoder": decoder, "output_stride": os_, "frozen_stages": 0}, 5).eval()
    with torch.no_grad():
        y, f = m(torch.randn(1, 3, 70, 130), return_features=True)
    assert y.shape[-2:] == (18, 33) and f.shape[1] == m.feature_dim


def test_runtime_scaler_only_for_fp16():
    try:
        configure_runtime({"runtime": {"amp_dtype": "bfloat16"}})
        if _RT["amp_dtype"] == torch.bfloat16:
            assert not make_scaler(True, torch.device("cuda")).is_enabled()
        configure_runtime({"runtime": {"amp_dtype": "float16", "fused_optimizer": True}})
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assert make_scaler(True, dev).is_enabled() == (dev.type == "cuda")
        p = torch.nn.Parameter(torch.zeros(3, device=dev))
        opt = build_optimizer([{"params": [p], "lr": 0.1}], {"optimizer": "adamw", "lr": 0.1})
        assert opt.defaults.get("fused") == (True if dev.type == "cuda" else None)
    finally:
        configure_runtime({})
