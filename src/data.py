"""Patch data (B1). Training, evaluation and XAI all build patches with the functions in this file.

Public functions
- load_table(cfg)             : patch list DataFrame after the hash check (+ y = class index)
- split_rows(cfg, table, name): apply filters.{train,val,test}
- train_rows(cfg, table, budget, seed): training patches per budget (few-shot = fixed list in fewshot_csv)
- load_patch(row, cfg, augment=False, rng=None): normalised tensor (3, 224, 224)   <- D (XAI) uses this too
- to_pixels(x, cfg)           : undo the normalisation to a [0,1] image (for plots)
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


# ───────── Lists ─────────
def load_table(cfg):
    d = cfg["locked"]["data"]
    check_sha(d["patch_list"], d["patch_sha256"], "patch_list")
    if d.get("split_csv"):
        check_sha(d["split_csv"], d.get("split_sha256"), "split_csv")
    if d.get("split_source", "patch_list") != "patch_list":
        raise ValueError("split_source supports patch_list only")
    t = pd.read_csv(d["patch_list"], dtype={"patch_id": str, "orig_id": str, "group_id": str,
                                             "image_path": str, "boxes_in_crop": str})
    for c in ["crop_x", "crop_y", "crop_size", "pure", "copy"]:
        t[c] = t[c].astype(int)
    bad = set(t["crop_size"]) - {d["crop_size"]}
    if bad:
        raise ValueError(f"patch list crop_size {bad} != config {d['crop_size']}")
    classes = cfg["locked"]["classes"]
    unknown = set(t["label"]) - set(classes)
    if unknown:
        raise ValueError(f"classes in the patch list that are not in the config: {unknown}")
    t["y"] = t["label"].map({c: i for i, c in enumerate(classes)}).astype(int)
    return t


def split_rows(cfg, table, name):
    # engine="python" is required: with the numexpr engine (installed on Colab) 'copy' is read as the DataFrame.copy method, not the column,
    # so "copy == 0" is always false and train has 0 rows. An empty result also stops with an error.
    rows = table.query(cfg["locked"]["filters"][name], engine="python").reset_index(drop=True)
    if len(rows) == 0:
        raise ValueError(f"filters.{name} returns 0 rows: {cfg['locked']['filters'][name]}")
    return rows


def train_rows(cfg, table, budget, seed):
    pool = split_rows(cfg, table, "train")
    if str(budget) == "all":
        return pool
    d = cfg["locked"]["data"]
    if not d.get("fewshot_csv"):
        raise ValueError("this config (exception profile) cannot use few-shot budgets")
    check_sha(d["fewshot_csv"], d.get("fewshot_sha256"), "fewshot_csv")
    ids = load_subsets(d["fewshot_csv"], int(budget), int(seed))
    rows = pool[pool["patch_id"].isin(ids)].reset_index(drop=True)
    if len(rows) != len(ids):
        missing = len(ids) - len(rows)
        raise ValueError(f"{missing} patches of the few-shot list are not in the train filter (check the patch list version)")
    return rows


# ───────── One patch ─────────
@lru_cache(maxsize=64)
def _open_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def crop_pixels(row, cfg):
    """Cut the crop from the original image as uint8 (H, W, 3), before resize and normalisation."""
    d = cfg["locked"]["data"]
    img = _open_image(os.path.join(d["extract_to"], row["image_path"]))
    x, y, s = int(row["crop_x"]), int(row["crop_y"]), int(row["crop_size"])
    patch = img[y:y + s, x:x + s]
    if patch.shape[:2] != (s, s):
        raise ValueError(f"{row['patch_id']}: crop goes outside the image ({patch.shape})")
    return patch


def _augment(x, rng):
    """x: (3, H, W) in [0,1]. Same content as locked.finetune.augment."""
    if rng.random() < 0.5:
        x = x.flip(-1)
    if rng.random() < 0.5:
        x = x.flip(-2)
    k = rng.randrange(4)
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def load_patch(row, cfg, augment=False, rng=None):
    """One patch -> model input, float tensor (3, input_size, input_size).

    Order: crop (128 px) -> [0,1] -> (augment: flip, 90-degree rotation) -> resize (bicubic) -> (augment: brightness +-10%) -> normalise.
    XAI calls it with augment=False and gets exactly the val input used in training.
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
    """repeats > 1: each patch is used repeats times per epoch (M1_long). Augmentation randomness differs between repeats."""

    def __init__(self, rows, cfg, augment=False, seed=0, repeats=1):
        self.rows = rows.reset_index(drop=True)
        self.cfg, self.augment, self.seed = cfg, augment, seed
        self.repeats = max(1, int(repeats))
        self.epoch = 0

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, j):
        i = j % len(self.rows)                       # actual patch position (equals j when repeats=1)
        row = self.rows.iloc[i]
        rng = random.Random(f"{self.seed}|{self.epoch}|{j}") if self.augment else None   # j: different randomness for each repeat
        return load_patch(row, self.cfg, self.augment, rng), int(row["y"]), i
