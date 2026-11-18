from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path=None, smoke=False, cohort=None, threshold=None, preset=None) -> dict:
    cfg = yaml.safe_load(DEFAULT.read_text())
    if preset:  # e.g. configs/fm_pilot.yaml; config.local.yaml (paths) still merges over it
        cfg = _merge(cfg, yaml.safe_load(Path(preset).read_text()) or {})
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if smoke:
        cfg = _merge(cfg, cfg["smoke"])
    if cohort:
        cfg["cohort"] = cohort
    if threshold is not None:
        cfg["target_threshold"] = threshold
    if cfg["cohort"] not in ("diabetes", "all"):
        raise ValueError(f"cohort must be 'diabetes' or 'all', got {cfg['cohort']!r}")
    cfg["smoke_run"] = bool(smoke)
    tag = f"{cfg['cohort']}_icdr{cfg['target_threshold']}" + ("_smoke" if smoke else "")
    for k in ("run_dir", "reports_dir"):
        cfg["paths"][k] = cfg["paths"][k].format(tag=tag)
    _check_local_paths(cfg["paths"])
    return cfg


def _check_local_paths(paths: dict):
    """Local-only folders (split, predictions, Grad-CAM, image cache, embedding cache, images) must never sit in,
    contain, or equal the reports folder that the owner sends back."""
    rep = Path(paths["reports_dir"]).resolve()
    for k in ("run_dir", "cache_dir", "embed_cache", "image_dir"):
        if paths.get(k):
            p = Path(paths[k]).resolve()
            if p == rep or rep in p.parents or p in rep.parents:
                raise SystemExit(f"paths.{k} ({p}) must not overlap paths.reports_dir ({rep}): "
                                 "local-only files would end up in the aggregate reports folder")
