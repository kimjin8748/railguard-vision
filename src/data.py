"""patch 데이터 (B1). 학습·평가·XAI가 모두 이 파일의 함수로 patch를 만든다.

공개 함수
- load_table(cfg)             : 해시를 확인한 patch 목록 DataFrame (+ y = 클래스 index)
- split_rows(cfg, table, name): filters.{train,val,test} 적용
- train_rows(cfg, table, budget, seed): 예산별 학습 patch (few-shot은 fewshot_csv의 고정 목록)
- load_patch(row, cfg, augment=False, rng=None): (3, 224, 224) 정규화된 tensor   ← D(XAI)도 이 함수를 씀
- to_pixels(x, cfg)           : 정규화를 되돌려 [0,1] 이미지로 (시각화용)
"""
import os
import random
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import check_sha

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from fewshot import load_subsets  # noqa: E402  (A6, src/fewshot.py)


# ───────── 목록 ─────────
def load_table(cfg):
    d = cfg["locked"]["data"]
    check_sha(d["patch_list"], d["patch_sha256"], "patch_list")
    if d.get("split_csv"):
        check_sha(d["split_csv"], d.get("split_sha256"), "split_csv")
    if d.get("split_source", "patch_list") != "patch_list":
        raise ValueError("split_source는 patch_list만 지원합니다")
    t = pd.read_csv(d["patch_list"], dtype={"patch_id": str, "orig_id": str, "group_id": str,
                                             "image_path": str, "boxes_in_crop": str})
    for c in ["crop_x", "crop_y", "crop_size", "pure", "copy"]:
        t[c] = t[c].astype(int)
    bad = set(t["crop_size"]) - {d["crop_size"]}
    if bad:
        raise ValueError(f"patch 목록 crop_size {bad} ≠ config {d['crop_size']}")
    classes = cfg["locked"]["classes"]
    unknown = set(t["label"]) - set(classes)
    if unknown:
        raise ValueError(f"patch 목록에 config에 없는 클래스: {unknown}")
    t["y"] = t["label"].map({c: i for i, c in enumerate(classes)}).astype(int)
    return t


def split_rows(cfg, table, name):
    # engine="python" 필수: numexpr 엔진(Colab 기본 설치)에서는 'copy'가 열이 아니라 DataFrame.copy 메서드로 해석돼
    # "copy == 0"이 항상 거짓이 됨 → train이 0행. 빈 결과도 오류로 멈춤.
    rows = table.query(cfg["locked"]["filters"][name], engine="python").reset_index(drop=True)
    if len(rows) == 0:
        raise ValueError(f"filters.{name} 결과가 0행입니다: {cfg['locked']['filters'][name]}")
    return rows


def train_rows(cfg, table, budget, seed):
    pool = split_rows(cfg, table, "train")
    if str(budget) == "all":
        return pool
    d = cfg["locked"]["data"]
    if not d.get("fewshot_csv"):
        raise ValueError("이 config(예외 프로필)는 few-shot 예산을 쓸 수 없습니다")
    check_sha(d["fewshot_csv"], d.get("fewshot_sha256"), "fewshot_csv")
    ids = load_subsets(d["fewshot_csv"], int(budget), int(seed))
    rows = pool[pool["patch_id"].isin(ids)].reset_index(drop=True)
    if len(rows) != len(ids):
        missing = len(ids) - len(rows)
        raise ValueError(f"few-shot 목록의 patch {missing}개가 train 필터에 없습니다 (patch 목록 버전 확인)")
    return rows


# ───────── patch 하나 ─────────
@lru_cache(maxsize=64)
def _open_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def crop_pixels(row, cfg):
    """원본 이미지에서 crop만 잘라 uint8 (H, W, 3)로. 리사이즈·정규화 전."""
    d = cfg["locked"]["data"]
    img = _open_image(os.path.join(d["extract_to"], row["image_path"]))
    x, y, s = int(row["crop_x"]), int(row["crop_y"]), int(row["crop_size"])
    patch = img[y:y + s, x:x + s]
    if patch.shape[:2] != (s, s):
        raise ValueError(f"{row['patch_id']}: crop이 이미지 밖으로 나감 ({patch.shape})")
    return patch


def _augment(x, rng):
    """x: (3, H, W) in [0,1]. locked.finetune.augment와 같은 내용."""
    if rng.random() < 0.5:
        x = x.flip(-1)
    if rng.random() < 0.5:
        x = x.flip(-2)
    k = rng.randrange(4)
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def load_patch(row, cfg, augment=False, rng=None):
    """patch 하나 → 모델 입력 (3, input_size, input_size) float tensor.

    순서: crop(128px) → [0,1] → (증강: 반전·90° 회전) → 리사이즈(bicubic) → (증강: 밝기 ±10%) → 정규화.
    XAI는 augment=False로 부르면 학습 때 val 입력과 똑같은 tensor를 얻는다.
    """
    L = cfg["locked"]
    d = L["data"]
    x = torch.from_numpy(crop_pixels(row, cfg).copy()).permute(2, 0, 1).float().div_(255)
    if augment:
        rng = rng or random
        x = _augment(x, rng)
    size = d["input_size"]
    rs = d.get("resize", {"interpolation": "bicubic", "antialias": False})
    x = F.interpolate(x[None], size=(size, size), mode=rs["interpolation"],
                      antialias=bool(rs.get("antialias", False)), align_corners=False)[0]
    x = x.clamp_(0, 1)
    if augment:
        b = L["finetune"]["augment"].get("brightness", 0)
        if b:
            x = (x * (1 + rng.uniform(-b, b))).clamp_(0, 1)
    norm = L["normalize_table"][cfg["model"]["normalize"]]
    mean = torch.tensor(norm["mean"]).view(3, 1, 1)
    std = torch.tensor(norm["std"]).view(3, 1, 1)
    return (x - mean) / std


def to_pixels(x, cfg):
    norm = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
    mean = torch.tensor(norm["mean"], device=x.device).view(3, 1, 1)
    std = torch.tensor(norm["std"], device=x.device).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


class PatchDataset(torch.utils.data.Dataset):
    """repeats > 1: 한 epoch에 각 patch를 repeats번 돌림 (M1_long). 같은 patch라도 반복마다 증강 난수가 다름."""

    def __init__(self, rows, cfg, augment=False, seed=0, repeats=1):
        self.rows = rows.reset_index(drop=True)
        self.cfg, self.augment, self.seed = cfg, augment, seed
        self.repeats = max(1, int(repeats))
        self.epoch = 0

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, j):
        i = j % len(self.rows)                       # 실제 patch 위치 (repeats=1이면 j와 같음)
        row = self.rows.iloc[i]
        rng = random.Random(f"{self.seed}|{self.epoch}|{j}") if self.augment else None   # j: 반복마다 다른 난수
        return load_patch(row, self.cfg, self.augment, rng), int(row["y"]), i
