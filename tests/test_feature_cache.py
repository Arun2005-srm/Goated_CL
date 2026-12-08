"""Frozen-block feature cache: exactness, single file, stale-cache removal, deletion, lazy reads.
Needs timm and the toy dataset (python scripts/make_toy_dataset.py); skipped otherwise."""
from pathlib import Path

import numpy as np
import pytest
import torch

timm = pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "runs/toy_data/sunny").exists():
    pytest.skip("toy dataset missing: python scripts/make_toy_dataset.py", allow_module_level=True)

from goated.config import load_config  # noqa: E402
from goated.data.discovery import discover_all  # noqa: E402
from goated.data.feature_cache import (CachedFeatureDataset, build_feature_cache, read_header,  # noqa: E402
                                       release_cache)
from goated.models.segmenter import Segmenter  # noqa: E402

SPEC = {"encoder": "dinov2_vits14", "pretrained": False, "frozen_blocks": 9, "low_layer": 8, "high_layers": [11],
        "width": 32, "aspp_rates": [2, 4]}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config("configs/smoke.yaml")
    cfg["models"]["teacher"] = SPEC
    cfg["teachers"]["feature_cache"] = {"enabled": True, "size": [64, 128], "flip": True, "dtype": "float16",
                                        "keep": False, "dir": str(tmp_path), "build_batch_size": 4}
    cfg["loader"]["num_workers"] = 0
    rows = discover_all(cfg)["sunny"]["train"][:6]
    torch.manual_seed(0)
    model = Segmenter(SPEC, len(cfg["classes"])).eval()
    return cfg, rows, model, tmp_path


def test_cache_is_one_file_and_matches_live_forward(setup):
    cfg, rows, model, d = setup
    path = build_feature_cache(cfg, "sunny", rows, model.encoder, torch.device("cpu"))
    assert [p.name for p in d.iterdir()] == [path.name]          # one file, no per-image files
    ds = CachedFeatureDataset(path)
    assert len(ds) == len(rows) and ds.V == 2 and ds._tok is None          # nothing mapped until first read
    h = read_header(path)
    from goated.data.dataset import SegDataset
    from goated.data.transforms import Compose
    live = SegDataset(rows, cfg["domains"], {"sunny": 0}, Compose([{"name": "resize", "size": [64, 128]},
                      {"name": "normalize"}], 255), len(cfg["classes"]), 255)
    with torch.no_grad():
        for i in (0, 5):
            x, y = live[i]["image"][None], live[i]["mask"]
            for v, xv, yv in ((0, x, y), (1, x.flip(-1), y.flip(-1))):
                item = ds.__getitem__(i, view=v)
                ref = model(xv)
                got = model.forward_cached(item["tokens"][None].float(), tuple(h["grid"]), tuple(h["size"]))
                assert torch.allclose(ref, got, atol=1e-3), (ref - got).abs().max()
                assert torch.equal(item["mask"], yv)


def test_stale_cache_removed_and_deleted_after_training(setup):
    cfg, rows, model, d = setup
    p1 = build_feature_cache(cfg, "sunny", rows[:3], model.encoder, torch.device("cpu"))
    p2 = build_feature_cache(cfg, "sunny", rows, model.encoder, torch.device("cpu"))   # dataset changed
    assert p1 != p2 and not p1.exists() and p2.exists()
    assert build_feature_cache(cfg, "sunny", rows, model.encoder, torch.device("cpu")) == p2  # reused
    release_cache(cfg, p2)
    assert not any(d.iterdir())


def test_frozen_blocks_have_no_grad_and_taps_validated():
    m = Segmenter(SPEC, 4)
    enc = m.encoder
    assert not any(p.requires_grad for b in enc.vit.blocks[:9] for p in b.parameters())
    assert not enc.vit.pos_embed.requires_grad and not enc.vit.patch_embed.proj.weight.requires_grad
    assert all(p.requires_grad for b in enc.vit.blocks[9:] for p in b.parameters())
    with pytest.raises(ValueError):
        Segmenter({**SPEC, "low_layer": 3}, 4)
    m.train()
    assert not enc.vit.blocks[0].training and enc.vit.blocks[10].training
