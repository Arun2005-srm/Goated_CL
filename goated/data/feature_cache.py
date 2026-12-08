"""Frozen-block feature cache for teacher training (one file per teacher training set).

The DINOv2 teacher's first `frozen_blocks` blocks never change, so their output tokens are
computed once and teacher training runs only the remaining blocks + decoder.

File layout (a single file, `<teacher>_<key>.gcache`):
    b"GOATCACHE1\\n" | uint64 header length | JSON header | pad to 4096 |
    tokens  [V, N, T, D] (float16; V = 1, or 2 with the exact mirrored view)
    masks   [N, H, W]    (uint8 class ids at the cached image size)

Memory model (the two failure modes of naive feature caches):
  * Nothing is ever loaded whole. The file is opened with np.memmap; a worker reads only the
    rows of its batch, the DataLoader pins that batch and copies it to the GPU, and the batch is
    dropped after the step. GPU memory holds one batch of tokens (B x 1541 x 768 x 2 bytes ~
    2.4 MB per image at 384x768), never the cache. Host RAM use is the OS page cache, which
    the kernel reclaims under pressure.
  * No accumulation across datasets/teachers. The key hashes everything the tokens depend on
    (model, frozen blocks, weights, size, views, image+mask paths). A file with another key for
    the same teacher is stale and is deleted before building; files are written to *.tmp and
    renamed only when complete, so a crash never leaves a half cache that looks valid; and with
    keep: false the file is deleted as soon as that teacher finishes training.
"""
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import SegDataset
from .transforms import Compose

MAGIC = b"GOATCACHE1\n"
ALIGN = 4096


def _align(n):
    return -(-n // ALIGN) * ALIGN


def _write_header(f, header):
    blob = json.dumps(header).encode()
    f.seek(0)
    f.write(MAGIC + struct.pack("<Q", len(blob)) + blob)


def read_header(path):
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not a GOATED feature cache")
        n, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def cache_key(spec, size, flip, dtype, rows):
    h = hashlib.sha1()
    h.update(json.dumps({"encoder": spec["encoder"], "frozen_blocks": spec["frozen_blocks"],
                         "pretrained": spec.get("pretrained", True), "size": list(size), "flip": bool(flip),
                         "dtype": dtype}, sort_keys=True).encode())
    for r in rows:
        h.update(f"{r.image}|{r.mask}\n".encode())
    return h.hexdigest()[:16]


def _norm_spec(cfg):
    for key in ("train", "eval"):
        norm = [t for t in cfg["transforms"].get(key, []) if t["name"] == "normalize"]
        if norm:
            return norm[-1]
    return {"name": "normalize"}


@torch.no_grad()
def build_feature_cache(cfg, name, rows, encoder, device):
    """Return the path of a complete cache for `rows` (building it if needed)."""
    fc = cfg["teachers"]["feature_cache"]
    spec = cfg["models"]["teacher"]
    size = fc.get("size") or next((t["size"] for t in cfg["transforms"]["eval"] if t["name"] == "resize"), None)
    if size is None:  # eval keeps native size: use the first image's (all must then share it)
        from PIL import Image
        w, h = Image.open(rows[0].image).size
        size = [h, w]
    size = list(size)
    flip, dtype = bool(fc.get("flip", True)), fc.get("dtype", "float16")
    root = Path(fc.get("dir") or Path(cfg["teachers"]["dir"]) / "feature_cache")
    root.mkdir(parents=True, exist_ok=True)
    key = cache_key(spec, size, flip, dtype, rows)
    path = root / f"{name}_{key}.gcache"
    for old in list(root.glob(f"{name}_*.gcache")) + list(root.glob(f"{name}_*.gcache.tmp")):
        if old != path:
            print(f"[feature cache] removing stale cache {old.name}")
            old.unlink()
    if path.exists():
        print(f"[feature cache] {name}: reusing {path} ({path.stat().st_size / 2 ** 30:.1f} GB)")
        return path

    H, W = size
    gh, gw = encoder.token_grid(H, W)
    T, D, V, N = encoder.prefix + gh * gw, encoder.embed_dim, 2 if flip else 1, len(rows)
    np_dtype = np.dtype(dtype)
    tok_bytes, mask_bytes = V * N * T * D * np_dtype.itemsize, N * H * W
    free = _free_disk(root)
    need = tok_bytes + mask_bytes
    print(f"[feature cache] {name}: building {N} images x {V} view(s), tokens [{T}, {D}] {dtype} at {H}x{W} "
          f"-> {need / 2 ** 30:.1f} GB in one file ({free / 2 ** 30:.0f} GB free)")
    if free is not None and need > free * 0.95:
        raise OSError(f"feature cache needs {need / 2 ** 30:.1f} GB but only {free / 2 ** 30:.1f} GB free in {root}")

    header = {"version": 1, "key": key, "teacher": name, "encoder": spec["encoder"],
              "frozen_blocks": spec["frozen_blocks"], "size": size, "grid": [gh, gw], "views": V, "count": N,
              "tokens": {"shape": [V, N, T, D], "dtype": dtype}, "masks": {"shape": [N, H, W], "dtype": "uint8"},
              "images": [r.image for r in rows], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    blob_len = len(MAGIC) + 8 + len(json.dumps({**header, "offsets": {"tokens": 10 ** 15, "masks": 10 ** 15}}).encode())
    off_tok = _align(blob_len)
    off_mask = _align(off_tok + tok_bytes)
    header["offsets"] = {"tokens": off_tok, "masks": off_mask}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        _write_header(f, header)
        f.truncate(off_mask + mask_bytes)  # sparse allocation; filled below
    toks = np.memmap(tmp, dtype=np_dtype, mode="r+", offset=off_tok, shape=(V, N, T, D))
    masks = np.memmap(tmp, dtype=np.uint8, mode="r+", offset=off_mask, shape=(N, H, W))

    names = list(cfg["domains"])
    ds = SegDataset(rows, cfg["domains"], {n: i for i, n in enumerate(names)},
                    Compose([{"name": "resize", "size": size}, _norm_spec(cfg)], cfg["ignore_index"]),
                    len(cfg["classes"]), cfg["ignore_index"])
    lc = cfg["loader"]
    loader = DataLoader(ds, batch_size=fc.get("build_batch_size", 16), shuffle=False, num_workers=lc["num_workers"],
                        pin_memory=device.type == "cuda")
    was = encoder.training
    encoder.eval()
    t0, done = time.time(), 0
    amp = cfg["teachers"].get("amp", True) and device.type == "cuda"
    from ..engine.common import progress
    bar = progress(loader, f"[feature cache] {name}", total=len(loader), leave=True, unit="batch")
    for b in bar:
        x = b["image"].to(device, non_blocking=True)
        i0, i1 = done, done + x.shape[0]
        from ..engine.common import amp_ctx
        with amp_ctx(amp, device):
            toks[0, i0:i1] = encoder.embed_frozen(x).to(torch.float16 if dtype == "float16" else torch.float32).cpu().numpy()
            if flip:
                toks[1, i0:i1] = encoder.embed_frozen(x.flip(-1)).to(
                    torch.float16 if dtype == "float16" else torch.float32).cpu().numpy()
        masks[i0:i1] = b["mask"].numpy().astype(np.uint8)
        done = i1
        bar.set_postfix({"images": f"{done}/{N}", "views": V,
                         "written": f"{done * V * T * D * np_dtype.itemsize / 2 ** 30:.2f} GB"}, refresh=False)
        del x
    bar.close()
    encoder.train(was)
    toks.flush()
    masks.flush()
    del toks, masks
    os.replace(tmp, path)  # only a complete file carries the final name
    print(f"[feature cache] {name}: built in {time.time() - t0:.0f}s -> {path}")
    return path


def _free_disk(p):
    try:
        import shutil
        return shutil.disk_usage(p).free
    except OSError:
        return None


class CachedFeatureDataset(Dataset):
    """Item = one image: cached tokens [T, D] + mask [H, W]. With two views, each fetch picks the
    original or the exact mirrored view at random (p = 0.5, the flip augmentation), so an epoch
    is still one pass over the images and the LR schedule is unchanged. view=0/1 forces a view.

    The memmap is opened lazily inside each worker process and only the requested row is
    copied out, so neither host nor GPU memory ever holds the whole cache."""

    def __init__(self, path, domain_index=0):
        self.path = str(path)
        self.h = read_header(path)
        V, N, T, D = self.h["tokens"]["shape"]
        self.V, self.N, self.T, self.D = V, N, T, D
        self.domain = domain_index
        self._tok = self._mask = None

    def _open(self):
        if self._tok is None:
            h = self.h
            self._tok = np.memmap(self.path, dtype=np.dtype(h["tokens"]["dtype"]), mode="r",
                                  offset=h["offsets"]["tokens"], shape=tuple(h["tokens"]["shape"]))
            self._mask = np.memmap(self.path, dtype=np.uint8, mode="r", offset=h["offsets"]["masks"],
                                   shape=tuple(h["masks"]["shape"]))

    def __len__(self):
        return self.N

    def __getitem__(self, i, view=None):
        self._open()
        v = (int(torch.randint(self.V, ())) if view is None else view) if self.V > 1 else 0
        tok = torch.from_numpy(np.array(self._tok[v, i]))  # copies only this row out of the map
        m = torch.from_numpy(np.array(self._mask[i])).long()
        if v == 1:
            m = m.flip(-1)
        return {"tokens": tok, "mask": m}

    def __getstate__(self):  # never ship an open map to a worker
        d = dict(self.__dict__)
        d["_tok"] = d["_mask"] = None
        return d


def make_cached_loader(cfg, path, batch_size):
    ds = CachedFeatureDataset(path)
    lc = cfg["loader"]
    nw = cfg["teachers"]["feature_cache"].get("num_workers", lc["num_workers"])
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size,
                          num_workers=nw, pin_memory=torch.cuda.is_available(),
                          persistent_workers=nw > 0, prefetch_factor=2 if nw > 0 else None)


def release_cache(cfg, path):
    """Delete the cache after its teacher is trained unless feature_cache.keep is true."""
    if not cfg["teachers"]["feature_cache"].get("keep", False) and Path(path).exists():
        Path(path).unlink()
        print(f"[feature cache] deleted {Path(path).name} (keep: false)")
