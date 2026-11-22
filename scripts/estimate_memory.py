"""Estimate GPU memory for the configured teacher and student (no GPU needed).

    python scripts/estimate_memory.py --config configs/driving_dil.yaml
    python scripts/estimate_memory.py --config configs/driving_dil.yaml --gpu-gb 80

Measures, per image at the configured train/distill crop, the activation bytes autograd saves
under bf16 autocast (on the GPU's device if available, else CPU), plus weights/grads/AdamW
state, and prints the peak per phase for the configured batch sizes. Excludes allocator
fragmentation and cuDNN workspace: keep ~20% headroom."""
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from goated.config import load_config, validate  # noqa: E402
from goated.models.segmenter import build_model, count_params  # noqa: E402

GiB = 2 ** 30


def crop(transforms):
    size = None
    for t in transforms:
        if t["name"] in ("resize", "random_crop", "center_crop"):
            size = tuple(t["size"])
    return size


def activation_bytes(model, hw, device, train=True):
    """Bytes of tensors saved for backward for ONE image (deduplicated by storage)."""
    model.train(train)
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.dtype)
        if key not in seen:
            seen.add(key)
            total[0] += t.untyped_storage().nbytes()
        return t
    x = torch.randn(2, 3, *hw, device=device)   # batch 2 (BatchNorm), halved below
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            model(x)
    return total[0] / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--gpu-gb", type=float, default=40.0)
    a = p.parse_args()
    cfg = validate(load_config(a.config, a.set))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = len(cfg["classes"])
    t_hw, s_hw = crop(cfg["transforms"]["train"]), crop(cfg["transforms"]["distill"])
    tb, sb = cfg["teachers"]["batch_size"], cfg["loader"]["batch_size"]
    bh = cfg["hparams"]["buffer"]
    rows = {}
    for role, hw in (("teacher", t_hw), ("student", s_hw)):
        m = build_model({**cfg["models"][role], "pretrained": False if role == "teacher" else "none"}, C).to(dev)
        n, _ = count_params(m)
        act = activation_bytes(m, hw, dev)
        rows[role] = (n, act)
        print(f"{role:8s} {cfg['models'][role]['arch']:14s} params {n / 1e6:6.1f} M | crop {hw} | "
              f"activations {act / GiB:5.2f} GiB / image (bf16)")
        del m
    # weights fp32 + grads fp32 + AdamW 2 states (fp32) = 16 B / param
    tn, tact = rows["teacher"]
    sn, sact = rows["student"]
    teach = tn * 16 + tb * tact
    # distillation: student train state + old student fp32 + teacher fp32 (inference only),
    # max(student step on the batch, replay chunk, VoG input-gradient pass on the batch).
    frozen = 4 * (tn + sn)
    dist = sn * 16 + frozen + max(sb, bh["replay_chunk"]) * sact + 4 * sn * bh.get("vog_checkpoints", 0)
    print(f"\nteacher training  batch {tb:3d}: ~{teach / GiB:5.1f} GiB  (+20% headroom -> {1.2 * teach / GiB:5.1f})")
    print(f"distillation      batch {sb:3d} (replay chunk {bh['replay_chunk']}, VoG k={bh.get('vog_checkpoints')}): "
          f"~{dist / GiB:5.1f} GiB  (+20% -> {1.2 * dist / GiB:5.1f})")
    for name, need in (("teacher", teach), ("distill", dist)):
        if 1.2 * need > a.gpu_gb * GiB:
            print(f"WARNING: {name} phase may not fit a {a.gpu_gb:.0f} GB GPU; lower its batch size")
    print(f"\nlargest batch within {a.gpu_gb:.0f} GB (20% headroom): teacher "
          f"{int((a.gpu_gb * GiB / 1.2 - tn * 16) // tact)}, student "
          f"{int((a.gpu_gb * GiB / 1.2 - sn * 16 - frozen - 4 * sn * bh.get('vog_checkpoints', 0)) // sact)}")


if __name__ == "__main__":
    main()
