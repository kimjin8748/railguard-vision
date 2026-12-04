"""C6 test 예측: 모든 selection.json이 고른 run의 test_predictions.csv를 한 번에 만든다. 점수는 내지 않는다.

  python -m src.c6_test --dry-run                       # 대상·준비 상태만 확인 (test는 건드리지 않음)
  python -m src.c6_test --allow-test                    # 전체. 실험 동결 후 C6에서 한 번
  python -m src.c6_test --allow-test --resume           # 끊긴 뒤 이어 가기 (test 예측이 이미 있는 run은 건너뜀)
  python -m src.c6_test --allow-test --models M2:probe M4:finetune --budgets 50 all

그다음 점수: python -m src.results --split test --allow-test --models ... (M2_orig는 eval.py --patches patches_orig.csv)

- 대상: <runs_root>/<모델>/<모드>/<예산>/selection.json의 chosen_runs (모드 probe·finetune·scratch·zeroshot).
  단 SKIP의 칸은 selection.json이 있어도 늘 뺀다 (원래 M1 scratch 1·5·10 → M1_long으로 대체, 12/1 결정).
  --models·--budgets로 지정해도 빠지며, --dry-run에 제외한 칸을 출력한다.
  run 폴더는 selection.json 위치 기준으로 다시 만든다 (다른 PC에서 돌린 run도 그대로 찾음, results.py와 같음).
- 설정: run의 config_used.yaml에 적힌 config 파일 이름(M2.yaml, M1_long.yaml …)을 이 PC의 configs/examples에서
  다시 읽는다. 데이터·체크포인트 경로는 이 PC 값을 쓰고, 모델·클래스·전처리·patch 해시·필터는 config_used와
  같은지 확인한다 (다르면 멈춤).
- 점검 관문: test 전에 run마다 같은 방식으로 val을 다시 예측해, 저장된 val_predictions.csv와 예측 클래스가
  같은 비율을 본다. --min-agree(기본 0.99)보다 낮으면 그 run의 test는 만들지 않고 멈춘다.
- probe·zero-shot: 모델 폴더(백본)마다 val+test 특징을 한 번만 뽑고, run마다 head(zero-shot은 저장된 텍스트
  임베딩)만 적용한다. 특징은 저장하지 않는다.
- fine-tune·scratch: run마다 best.pt로 모델을 만들어 val(점검)과 test를 예측한다.
- 시작 전에 test 예측이 이미 있는 run이 하나라도 있으면 멈춘다 (--resume이면 그 run만 건너뜀).
- 기록: --manifest (기본 <runs_root>/../results/c6_test_manifest.json). run마다 점검 일치율, 행 수, 시간,
  backbone_id(체크포인트는 sha16 포함), git commit.
"""
import argparse
import datetime
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.config import load_config
from src.data import PatchDataset, load_table, split_rows
from src.models import build_backbone
from src.results import chosen_run_dirs
from src.train import _loader, backbone_id, device, env_info, extract_features, load_run, predict_loader, \
    save_json, save_predictions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "configs", "examples")
MODES = ["probe", "finetune", "scratch", "zeroshot"]
PRED = "test_predictions.csv"
# selection.json이 있어도 test 예측을 만들지 않는 칸: (모델, 모드, 예산) → 이유
SKIP = {("M1", "scratch", b): "M1_long으로 대체 (12/1 결정, 원래 M1 1·5·10은 test 안 함)" for b in ("1", "5", "10")}
WEIGHTS = {"probe": "head.pt", "finetune": "best.pt", "scratch": "best.pt", "zeroshot": "text_embeddings.pt"}

# config_used와 지금 config가 같아야 하는 값 (경로는 PC마다 달라서 비교하지 않음)
SAME_KEYS = [("output_model_id",), ("model", "id"), ("model", "library"), ("model", "backbone"),
             ("model", "normalize"), ("locked", "classes"), ("locked", "data", "patch_sha256"),
             ("locked", "data", "crop_size"), ("locked", "data", "input_size"), ("locked", "data", "resize"),
             ("locked", "filters", "val"), ("locked", "filters", "test")]


# ───────── 대상 찾기 ─────────
def _budget_key(b):
    return (b == "all", int(b) if b.isdigit() else 0, b)


def find_targets(runs_root, models=None, budgets=None, skipped=None):
    """[{model, mode, budget, seed, run_dir}] — selection.json이 있는 (모델, 모드, 예산)의 chosen_runs 전부.
    SKIP 칸은 빼고, skipped 리스트를 주면 뺀 칸 (model, mode, budget)을 거기에 담는다."""
    out = []
    for model in sorted(os.listdir(runs_root)):
        for mode in MODES:
            if models and (model, mode) not in models:
                continue
            mdir = os.path.join(runs_root, model, mode)
            if not os.path.isdir(mdir):
                continue
            for budget in sorted(os.listdir(mdir), key=_budget_key):
                sd = os.path.join(mdir, budget)
                if (budgets and budget not in budgets) or not os.path.exists(os.path.join(sd, "selection.json")):
                    continue
                if (model, mode, budget) in SKIP:
                    if skipped is not None:
                        skipped.append((model, mode, budget))
                    continue
                _, runs = chosen_run_dirs(sd)
                out += [{"model": model, "mode": mode, "budget": budget, "seed": s, "run_dir": rd} for s, rd in runs]
    return out


def preflight(targets):
    """test를 건드리기 전에 run마다 필요한 파일이 다 있는지. 빠진 것 목록을 돌려줌."""
    missing = []
    for t in targets:
        for name in ["config_used.yaml", "val_predictions.csv", WEIGHTS[t["mode"]]]:
            if not os.path.exists(os.path.join(t["run_dir"], name)):
                missing.append(os.path.join(t["run_dir"], name))
    return missing


# ───────── 설정 ─────────
def used_config(run_dir):
    with open(os.path.join(run_dir, "config_used.yaml")) as f:
        return yaml.safe_load(f)


def current_config(used, config_dir=CONFIG_DIR):
    """config_used의 config 파일 이름으로 이 PC의 config를 다시 읽음 (경로는 이 PC 값)."""
    name = re.split(r"[\\/]", used["config_path"])[-1]
    path = os.path.join(config_dir, name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} 없음 (config_used.yaml의 config_path {used['config_path']})")
    return load_config(path)


def _get(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return KeyError
        d = d[k]
    return d


def setup_diffs(used, now):
    """모델·전처리·데이터가 학습 때와 다른 항목. config_used에 아예 없는 항목(옛 형식)은 비교하지 않음."""
    keys = list(SAME_KEYS)
    if used["model"]["library"] != "checkpoint":            # checkpoint는 weights가 PC마다 다른 경로
        keys.append(("model", "weights"))
    diffs = []
    for k in keys:
        a, b = _get(used, k), _get(now, k)
        if a is not KeyError and a != b:
            diffs.append(f"{'.'.join(k)}: 학습 {a} / 지금 {b}")
    norm = used["model"]["normalize"]
    a, b = _get(used, ("locked", "normalize_table", norm)), _get(now, ("locked", "normalize_table", norm))
    if a is not KeyError and a != b:
        diffs.append(f"normalize_table.{norm}: 학습 {a} / 지금 {b}")
    return diffs


# ───────── 예측 ─────────
def agreement(rows, logits, val_pred_path):
    """다시 예측한 val과 저장된 val_predictions.csv의 예측 클래스 일치율."""
    old = pd.read_csv(val_pred_path, dtype={"patch_id": str})
    cols = sorted((c for c in old.columns if c.startswith("logit_")), key=lambda c: int(c.split("_")[1]))
    old = pd.DataFrame({"patch_id": old["patch_id"], "old": old[cols].to_numpy().argmax(1)})
    new = pd.DataFrame({"patch_id": rows["patch_id"].to_numpy(), "new": np.asarray(logits).argmax(1)})
    m = old.merge(new, on="patch_id")
    if not (len(m) == len(old) == len(new)):
        raise SystemExit(f"{val_pred_path}: val patch가 다릅니다 (저장 {len(old)}, 지금 {len(new)}, 겹침 {len(m)})")
    return float((m["old"] == m["new"]).mean())


def backbone_for(cfg):
    """probe·zero-shot의 특징 추출 백본 (테스트에서 바꿔 끼움)."""
    return build_backbone(cfg)[0]


class FeatureBank:
    """(모델 폴더, 백본) 하나의 val+test 특징. 처음 필요할 때 한 번만 뽑음."""

    def __init__(self, workers):
        self.workers, self.key, self.feats = workers, None, None

    def get(self, model, cfg, val, test):
        key = (model, cfg["config_path"], backbone_id(cfg))
        if key != self.key:
            self.key, self.feats = key, None                  # 이전 모델 특징은 버림 (메모리)
            t = time.time()
            self.feats = extract_features(backbone_for(cfg), pd.concat([val, test], ignore_index=True), cfg,
                                          self.workers)
            print(f"[특징] {model}: val {len(val)} + test {len(test)} ({time.time() - t:.0f}초)")
        X = lambda rows: torch.stack([self.feats[p] for p in rows["patch_id"]]).float()
        return X(val), X(test)


def head_logits(t, used, Xv, Xt):
    rd = t["run_dir"]
    if t["mode"] == "zeroshot":
        from src.zeroshot import zeroshot_logits
        s = torch.load(os.path.join(rd, "text_embeddings.pt"), map_location="cpu")
        f = lambda X: zeroshot_logits(X, s["text_emb"], s["logit_scale"]).numpy()
    else:
        head = nn.Linear(Xv.shape[1], len(used["locked"]["classes"]))
        head.load_state_dict(torch.load(os.path.join(rd, "head.pt"), map_location="cpu")["head"])
        f = lambda X: head(X).detach().numpy()
    with torch.no_grad():
        return f(Xv), f(Xt)


def model_logits(t, cfg, val, test, workers):
    model, _ = load_run(t["run_dir"])                     # best.pt (pretrained 가중치는 다시 받지 않음)
    model.to(device())
    run = lambda rows: predict_loader(model, _loader(PatchDataset(rows, cfg), 128, False, 0, workers))
    return run(val), run(test)


# ───────── 기록 ─────────
def load_manifest(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"runs": {}}


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ───────── CLI ─────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="C6 test 예측 (selection.json이 고른 run 전부)")
    ap.add_argument("--runs_root", help="기본: _base.yaml의 locked.output.root")
    ap.add_argument("--models", nargs="+", default=[], help="모델:모드만 (예: M2:probe M4:finetune). 기본: 전부")
    ap.add_argument("--budgets", nargs="+", default=[], help="기본: 전부")
    ap.add_argument("--allow-test", dest="allow_test", action="store_true")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", help="대상만 출력")
    ap.add_argument("--resume", action="store_true", help="test 예측이 이미 있는 run은 건너뜀")
    ap.add_argument("--min-agree", dest="min_agree", type=float, default=0.99, help="val 점검 일치율 하한")
    ap.add_argument("--manifest", help="기본: <runs_root>/../results/c6_test_manifest.json")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    if not a.dry_run and not a.allow_test:
        raise SystemExit("test는 C6에서 한 번만 합니다. --allow-test를 붙이세요 (대상 확인은 --dry-run)")
    if a.runs_root is None:
        with open(os.path.join(REPO, "configs", "_base.yaml")) as f:
            a.runs_root = yaml.safe_load(f)["locked"]["output"]["root"]
    models = {tuple(s.split(":")) for s in a.models}
    skipped = []
    targets = find_targets(a.runs_root, models, set(a.budgets), skipped)
    for c in skipped:
        print(f"제외: {' '.join(c)} — {SKIP[c]}")
    if not targets:
        raise SystemExit(f"{a.runs_root}에서 selection.json을 찾지 못했습니다")

    done = [t for t in targets if os.path.exists(os.path.join(t["run_dir"], PRED))]
    cells = pd.DataFrame(targets).groupby(["model", "mode", "budget"], sort=False).size()
    print(f"대상 {len(targets)}개 run ({len(cells)}칸), test 예측이 이미 있는 run {len(done)}개")
    for (m, mode, b), n in cells.items():
        print(f"  {m:8s} {mode:9s} {b:>4s}  seed {n}개")
    missing = preflight(targets)
    if missing:
        raise SystemExit(f"필요한 파일이 없는 run이 있습니다 ({len(missing)}개, 예: {missing[:3]})")
    if a.dry_run:
        return targets
    if done and not a.resume:
        raise SystemExit(f"test 예측이 이미 있는 run {len(done)}개 (예: {done[0]['run_dir']}). "
                         "test는 한 번만 만듭니다. 끊긴 작업을 잇는 거라면 --resume")

    manifest_path = a.manifest or os.path.join(os.path.dirname(os.path.abspath(a.runs_root)), "results",
                                               "c6_test_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    man = load_manifest(manifest_path)
    man.setdefault("started", _now())
    man.update(runs_root=a.runs_root, min_agree=a.min_agree)
    bank = FeatureBank(a.workers)
    data = {}                                              # config 파일별 (cfg, val 행, test 행)
    bb_ids = {}                                            # config 파일별 backbone_id (체크포인트 해시는 한 번만)
    todo = [t for t in targets if t not in done]
    for i, t in enumerate(todo, 1):
        rd, t0 = t["run_dir"], time.time()
        used = used_config(rd)
        cfg = current_config(used)
        diffs = setup_diffs(used, cfg)
        if diffs:
            raise SystemExit(f"{rd}: 학습 때 설정과 다릅니다\n  " + "\n  ".join(diffs))
        if cfg["config_path"] not in data:
            table = load_table(cfg)
            data[cfg["config_path"]] = (split_rows(cfg, table, "val"), split_rows(cfg, table, "test"))
            man.setdefault("env", env_info(cfg))
        val, test = data[cfg["config_path"]]
        if cfg["config_path"] not in bb_ids:
            try:
                bb_ids[cfg["config_path"]] = backbone_id(cfg)
            except OSError:                                # 체크포인트 파일을 못 읽어도 예측은 계속 (기록만 None)
                bb_ids[cfg["config_path"]] = None
        if t["mode"] in ("probe", "zeroshot"):
            Xv, Xt = bank.get(t["model"], cfg, val, test)
            lv, lt = head_logits(t, used, Xv, Xt)
        else:
            lv, lt = model_logits(t, cfg, val, test, a.workers)
        agree = agreement(val, lv, os.path.join(rd, "val_predictions.csv"))
        rec = {k: t[k] for k in ("model", "mode", "budget", "seed")} | {
            "val_agree": round(agree, 4), "n_val": len(val), "n_test": len(test),
            "backbone_id": bb_ids[cfg["config_path"]], "when": _now()}
        key = os.path.relpath(rd, a.runs_root)
        if agree < a.min_agree:
            man["runs"][key] = rec | {"status": "gate_failed"}
            save_json(manifest_path, man)
            raise SystemExit(f"{rd}: val 점검 실패 (저장된 val 예측과 일치율 {agree:.4f} < {a.min_agree}). "
                             "test는 만들지 않았습니다. 전처리·가중치·데이터 경로를 확인하세요")
        save_predictions(os.path.join(rd, PRED), test, lt)
        man["runs"][key] = rec | {"status": "done", "seconds": round(time.time() - t0, 1)}
        save_json(manifest_path, man)
        print(f"[{i}/{len(todo)}] {t['model']} {t['mode']} {t['budget']} seed{t['seed']}: "
              f"val 점검 {agree:.4f}, test {len(test)}개 → {PRED}")
    man["finished"] = _now()
    save_json(manifest_path, man)
    print(f"끝: {len(todo)}개 run test 예측, 기록 {manifest_path}")
    print("점수: python -m src.results --split test --allow-test --models ... --budgets ...")
    return targets


if __name__ == "__main__":
    main()
