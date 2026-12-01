"""Config 읽기 (B1).

- 모델 config는 `inherit: ../_base.yaml`로 공통 값을 상속한다.
- `locked`는 모델 config에서 바꿀 수 없다. 바꾸려면 locked.exceptions의 프로필을 run.exception으로 고른다.
- load_config(path)는 예외까지 적용한 최종 dict를 돌려준다. 학습·평가·XAI는 이 dict만 쓴다.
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
        raise FileNotFoundError(f"{name}: 파일 없음 ({path})")
    got = sha256(path)
    if got != want:
        raise ValueError(f"{name}: 해시 불일치\n  파일 {path}\n  기대 {want}\n  실제 {got}\n"
                         "PATCHES.md의 최신 파일인지 A에게 확인하세요.")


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
        raise ValueError(f"{path}: 'inherit: ../_base.yaml'이 없습니다")
    if "locked" in child:
        raise ValueError(f"{path}: locked는 모델 config에서 바꿀 수 없습니다. "
                         "꼭 필요하면 run.exception으로 예외 프로필을 쓰세요 (B에게 문의)")
    cfg = _merge(base, child)
    locked = cfg["locked"]
    model, run = cfg["model"], cfg["run"]

    for k in ["id", "library", "backbone", "weights", "normalize"]:
        if model.get(k) in (None, ""):
            raise ValueError(f"{path}: model.{k}가 비어 있습니다")
    if model["normalize"] not in locked["normalize_table"]:
        raise ValueError(f"model.normalize '{model['normalize']}'는 normalize_table에 없습니다")
    if not run.get("modes"):
        raise ValueError(f"{path}: run.modes가 비어 있습니다")
    for m in run["modes"]:
        if m not in locked["modes"]:
            raise ValueError(f"run.modes의 '{m}'는 locked.modes에 없습니다")
        if m == "zeroshot":
            continue
        grid = (run.get("lr_grid") or {}).get(m)
        if not grid or len(grid) != locked["search"]["n_lr_candidates"]:
            raise ValueError(f"run.lr_grid.{m}는 정확히 {locked['search']['n_lr_candidates']}개여야 합니다: {grid}")

    # 예외 프로필 적용
    cfg["output_model_id"] = model["id"]
    exc = run.get("exception")
    if exc:
        prof = locked.get("exceptions", {}).get(exc)
        if prof is None:
            raise ValueError(f"run.exception '{exc}'는 locked.exceptions에 없습니다")
        if model["id"] not in prof.get("allowed_models", []):
            raise ValueError(f"예외 '{exc}'는 {prof.get('allowed_models')}만 쓸 수 있습니다 (지금 {model['id']})")
        for key in ["data", "budgets", "modes", "finetune", "search"]:
            if prof.get(key):
                locked[key] = _merge(locked[key], prof[key])
        cfg["output_model_id"] = prof.get("output_model_id", model["id"])
    cfg["config_path"] = os.path.abspath(path)
    return cfg


def budgets_for(cfg, mode):
    """(모드에서 허용된 예산 목록)"""
    return list(cfg["locked"]["modes"][mode]["budgets"])


def seeds_for(cfg, budget):
    b = cfg["locked"]["budgets"]
    for group in ["few_shot", "large"]:
        g = b.get(group)
        if g and budget in [str(x) for x in g["shots"]]:
            return list(g["seeds"])
    raise ValueError(f"예산 {budget}에 해당하는 seed 설정이 없습니다")
