"""Config loading (B1).

- A model config inherits the shared values with `inherit: ../_base.yaml`.
- `locked` cannot be changed by a model config. To change it, pick a profile of locked.exceptions with run.exception.
- load_config(path) returns the final dict with exceptions applied. Training, evaluation and XAI use only this dict.
"""
import copy
import hashlib
import os

import yaml

_SHA_CACHE = {}


def sha256(path, chunk=1 << 20):
    path = os.path.abspath(path)
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while b := f.read(chunk):
                h.update(b)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def check_sha(path, want, name):
    if want is None:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}: file not found ({path})")
    got = sha256(path)
    if got != want:
        raise ValueError(f"{name}: hash mismatch\n  file {path}\n  expected {want}\n  actual {got}\n"
                         "Ask A whether this is the latest file listed in PATCHES.md.")


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent is None:
        return cfg, None
    base_path = os.path.normpath(os.path.join(os.path.dirname(path), parent))
    with open(base_path) as f:
        base = yaml.safe_load(f)
    return cfg, base


def load_config(path):
    child, base = _read(path)
    if base is None:
        raise ValueError(f"{path}: 'inherit: ../_base.yaml' is missing")
    if "locked" in child:
        raise ValueError(f"{path}: a model config cannot change locked. "
                         "If it is really needed, use an exception profile via run.exception (ask B)")
    cfg = _merge(base, child)
    locked = cfg["locked"]
    model, run = cfg["model"], cfg["run"]

    for k in ["id", "library", "backbone", "weights", "normalize"]:
        if model.get(k) in (None, ""):
            raise ValueError(f"{path}: model.{k} is empty")
    if model["normalize"] not in locked["normalize_table"]:
        raise ValueError(f"model.normalize '{model['normalize']}' is not in normalize_table")
    if not run.get("modes"):
        raise ValueError(f"{path}: run.modes is empty")
    for m in run["modes"]:
        if m not in locked["modes"]:
            raise ValueError(f"'{m}' in run.modes is not in locked.modes")
        if m == "zeroshot":
            continue
        grid = (run.get("lr_grid") or {}).get(m)
        if not grid or len(grid) != locked["search"]["n_lr_candidates"]:
            raise ValueError(f"run.lr_grid.{m} must have exactly {locked['search']['n_lr_candidates']} values: {grid}")

    # apply the exception profile
    cfg["output_model_id"] = model["id"]
    exc = run.get("exception")
    if exc:
        prof = locked.get("exceptions", {}).get(exc)
        if prof is None:
            raise ValueError(f"run.exception '{exc}' is not in locked.exceptions")
        if model["id"] not in prof.get("allowed_models", []):
            raise ValueError(f"exception '{exc}' is only for {prof.get('allowed_models')} (got {model['id']})")
        for key in ["data", "budgets", "modes", "finetune", "search"]:
            if prof.get(key):
                locked[key] = _merge(locked[key], prof[key])
        cfg["output_model_id"] = prof.get("output_model_id", model["id"])
    cfg["config_path"] = os.path.abspath(path)
    return cfg


def budgets_for(cfg, mode):
    """(budgets allowed in the mode)"""
    return list(cfg["locked"]["modes"][mode]["budgets"])


def seeds_for(cfg, budget):
    b = cfg["locked"]["budgets"]
    for group in ["few_shot", "large"]:
        g = b.get(group)
        if g and budget in [str(x) for x in g["shots"]]:
            return list(g["seeds"])
    raise ValueError(f"no seed setting for budget {budget}")
