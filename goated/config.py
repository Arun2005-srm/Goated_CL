"""YAML configuration: inheritance (`extends`), file includes, CLI overrides, validation."""
from copy import deepcopy
from pathlib import Path
import os
import yaml

COMPONENTS = (
    "teacher_kd", "old_student_kd", "exemplar_buffer", "teacher_echo",
    "bn_layer_distill", "bn_domain_prototypes", "stats_aware_prototypes",
    "auto_domain_routing", "entropy_gated_fusion", "exemplar_replay",
    "stochastic_restore", "aug_pseudo_label", "supervised_ce", "class_trust_kd", "replay_guard",
)


def merge(base, override):
    out = deepcopy(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


def _read(path):
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(os.path.expandvars(f.read())) or {}


def load_config(path, overrides=(), _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"Cyclic config inheritance: {path}")
    seen.add(path)
    raw = _read(path)
    parent = raw.pop("extends", None)
    cfg = merge(load_config(path.parent / parent, _seen=seen), raw) if parent else raw
    # Domain specs may be given as `{include: datasets/x.yaml, ...overrides}`.
    for name, spec in list((cfg.get("domains") or {}).items()):
        if isinstance(spec, str):
            spec = {"include": spec}
        if isinstance(spec, dict) and "include" in spec:
            inc = Path(spec["include"])
            inc = inc if inc.is_absolute() else path.parent / inc
            local = {k: v for k, v in spec.items() if k != "include"}
            cfg["domains"][name] = merge(_read(inc), local)
    for item in overrides:
        key, value = item.split("=", 1)
        cur = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(value)
    return cfg


def build_stages(cfg):
    """Explicit `protocol.stages`, or one stage per domain in `domain_order`."""
    stages = cfg["protocol"].get("stages") or [
        {"name": d, "teacher": d, "distill_on": [d]} for d in cfg["domain_order"]
    ]
    out = []
    for s in stages:
        s = dict(s)
        s.setdefault("name", s["teacher"])
        s.setdefault("distill_on", [s["teacher"]])
        s.setdefault("external", [d for d in s["distill_on"] if d not in teacher_domains(cfg, s["teacher"])])
        s.setdefault("epochs", cfg["distill"]["epochs"])
        out.append(s)
    return out


def teacher_domains(cfg, teacher):
    spec = (cfg["teachers"].get("per_teacher") or {}).get(teacher, {}) or {}
    shared = list(cfg["teachers"].get("shared_domains") or [])
    return list(dict.fromkeys(spec.get("train_on", shared + [teacher])))


def eval_domains(cfg):
    """Evaluated domains in the order the student meets them, so R matrices read along the diagonal."""
    doms = cfg["protocol"].get("eval_on") or list(cfg["domains"])
    met = [d for s in build_stages(cfg) for d in [*teacher_domains(cfg, s["teacher"]), *s["distill_on"]]]
    return sorted(doms, key=lambda d: met.index(d) if d in met else len(met))


METHODS = {"goated_lean_guard": "Lean + guard", "goated_lean_guard_measure": "Lean GOATED", "goated_lean": "Lean GOATED (no log)",
           "goated_lean_guard_drop": "Lean + KD drop", "goated_lean_guard_random": "Lean + random guard",
           "goated_lean_trust": "Lean + trust", "goated_full": "GOATED", "dose_style": "DoSe", "se2d": "SE2D",
           "finetune_supervised": "Fine-tune (labels)", "kl_only": "KL only", "self_distillation": "Self-distillation"}


def method_label(name):
    return METHODS.get(name, name)


def method_order(names):
    order = list(METHODS)
    return sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n))


def validate(cfg):
    c = len(cfg["classes"])
    if c < 2:
        raise ValueError("At least two classes are required")
    if cfg.get("colors") and len(cfg["colors"]) != c:
        raise ValueError("colors must have one RGB triple per class")
    if cfg["ignore_index"] in range(c):
        raise ValueError("ignore_index must be outside class indices")
    comps = cfg["components"]
    if "class_prototype_replay" in comps:
        raise ValueError("components.class_prototype_replay (Gaussian class-prototype replay) was replaced by "
                         "components.exemplar_replay (plain replay of stored past images): rename the switch")
    if set(comps) != set(COMPONENTS) or any(type(v) is not bool for v in comps.values()):
        raise ValueError(f"components must contain exactly these booleans: {list(COMPONENTS)}")
    if not (comps["teacher_kd"] or comps["supervised_ce"] or comps["aug_pseudo_label"]):
        raise ValueError("Enable at least one current-stage learning signal: teacher_kd, aug_pseudo_label or supervised_ce")
    if comps["teacher_echo"] and not comps["exemplar_buffer"]:
        raise ValueError("teacher_echo stores soft labels on buffer exemplars: enable exemplar_buffer")
    if comps["stats_aware_prototypes"] and not (comps["bn_domain_prototypes"] or comps["bn_layer_distill"]):
        raise ValueError("stats_aware_prototypes changes the BN prototype losses: enable bn_domain_prototypes or bn_layer_distill")
    if comps["exemplar_buffer"] and not (comps["teacher_echo"] or comps["old_student_kd"] or comps["supervised_ce"]
                                         or comps["bn_domain_prototypes"]):
        raise ValueError("exemplar_buffer is unused: replayed images need echo, old-student KD, CE or BN prototypes")
    gid = (cfg.get("gpu") or {}).get("id", "auto")
    if gid != "auto" and not (isinstance(gid, int) and gid >= 0):
        raise ValueError("gpu.id must be 'auto' or a non-negative GPU index")
    if cfg["teachers"].get("loss", "ce") not in ("ce", "ohem"):
        raise ValueError("teachers.loss must be ce or ohem")
    if cfg["protocol"].get("strict_teacher_access") and comps["teacher_echo"]:
        raise ValueError("protocol.strict_teacher_access forbids teacher_echo (stored outputs of past teachers)")
    if cfg["protocol"].get("strict_teacher_access") and comps["exemplar_replay"] and not comps["supervised_ce"]:
        raise ValueError("protocol.strict_teacher_access forbids exemplar_replay without supervised_ce "
                         "(its targets are stored pseudo-labels of past teachers)")
    if comps["class_trust_kd"] and not comps["teacher_kd"]:
        raise ValueError("class_trust_kd weights the teachers' KD terms: enable teacher_kd")
    if comps["class_trust_kd"] and cfg["protocol"].get("strict_teacher_access"):
        raise ValueError("protocol.strict_teacher_access allows only the current teacher; class_trust_kd queries "
                         "the frozen teachers of every stage seen so far")
    if comps["replay_guard"]:
        g = cfg["hparams"]["guard"]
        if not (comps["teacher_kd"] and comps["exemplar_replay"]):
            raise ValueError("replay_guard compares the KD gradient with the replay gradient: enable teacher_kd "
                             "and exemplar_replay")
        for key, allowed in (("when", ("conflict", "random", "never")), ("action", ("project", "drop")),
                             ("scope", ("block", "all"))):
            if g[key] not in allowed:
                raise ValueError(f"hparams.guard.{key} must be one of {allowed}, got {g[key]!r}")
        if not 0 <= float(g["ref_momentum"]) < 1:
            raise ValueError("hparams.guard.ref_momentum must be in [0, 1)")
        if int(g["log_every"]) < 1:
            raise ValueError("hparams.guard.log_every must be >= 1")
        if not isinstance(g["random_rate"], str) and not 0 <= float(g["random_rate"]) <= 1:
            raise ValueError("hparams.guard.random_rate must be in [0, 1] or the path of a guard_summary.json")
    if comps["exemplar_replay"] and cfg["hparams"]["replay"]["per_stage"] < 1:
        raise ValueError("hparams.replay.per_stage must be >= 1 when exemplar_replay is on")
    if cfg["hparams"]["old_student_on"] not in ("external", "all"):
        raise ValueError("hparams.old_student_on must be 'external' or 'all'")
    if cfg["hparams"]["buffer"]["priority"] not in ("vog", "entropy", "random"):
        raise ValueError("buffer.priority must be vog, entropy or random")
    if not cfg["domain_order"] and not cfg["protocol"].get("stages"):
        raise ValueError("Set domain_order or protocol.stages")
    for split in ("eval",):
        for t in cfg["transforms"][split]:
            if t["name"].startswith("random") or t["name"] == "color_jitter":
                raise ValueError(f"Stochastic {split} transform is forbidden: {t['name']}")
    stages = build_stages(cfg)
    names = [s["name"] for s in stages]
    if len(set(names)) != len(names):
        raise ValueError("Stage names must be unique")
    for s in stages:
        for d in [*s["distill_on"], *s["external"], *teacher_domains(cfg, s["teacher"])]:
            if d not in cfg["domains"]:
                raise ValueError(f"Stage {s['name']} references unknown domain '{d}'")
    for name, d in cfg["domains"].items():
        if "splits" not in d:
            raise ValueError(f"Domain {name} has no splits")
    if cfg["distill"]["temperature"] <= 0:
        raise ValueError("distill.temperature must be positive")
    return cfg


def dump(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
