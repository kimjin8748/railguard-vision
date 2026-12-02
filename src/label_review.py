"""B5·C8 라벨 일관성 판정: 샘플 목록 만들기와 판정 화면용 그림.

  python -I -m src.label_review --out /content/drive/MyDrive/railguard/results/label_review/sample_v1.csv

샘플 규칙 (docs/LABEL_REVIEW.md)
- 후보: patches_v2에서 split ∈ {train, val}, pure == 1, copy == 0  (test는 C6 전까지 보지 않음)
- 개수: 표면결함 5종(Cracks·Flakings·Shelling·Spalling·Squats)과 normal은 30장씩, 나머지 4종은 15장씩 → 240장
- 퍼뜨리기: 클래스마다 그룹을 돌아가며 한 장씩 뽑고, 같은 원본 이미지(orig_id)에서는 한 장만
- 순서: 클래스가 섞이도록 전체를 seed로 섞음. 두 판정자가 같은 순서로 봄
"""
import argparse
import hashlib
import os
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SURFACE5 = ["Cracks", "Flakings", "Shelling", "Spalling", "Squats"]
PER_CLASS = {**{c: 30 for c in SURFACE5}, "normal": 30,
             "Corrosion": 15, "Joints": 15, "Missing-fastener": 15, "Wheel-burn": 15}
CLASS_ID = {"Corrosion": 1, "Cracks": 2, "Flakings": 3, "Joints": 4, "Missing-fastener": 5,
            "Shelling": 6, "Spalling": 7, "Squats": 8, "Wheel-burn": 9}   # boxes_in_crop의 원 데이터셋 id
SAMPLE_COLS = ["review_id", "patch_id", "label", "split", "group_id", "orig_id", "image_path",
               "crop_x", "crop_y", "crop_size", "boxes_in_crop"]
JUDGE_COLS = ["review_id", "patch_id", "judgement", "seen_class", "memo"]
JUDGEMENTS = ["agree", "disagree", "unsure"]                 # 일치 / 불일치 / 판단 불가
SEEN_CLASSES = list(PER_CLASS) + ["not_rail", "other"]       # 불일치일 때 보이는 것


def make_sample(patches_csv, seed=0, per_class=None):
    per_class = per_class or PER_CLASS
    p = pd.read_csv(patches_csv, dtype={"patch_id": str, "orig_id": str, "group_id": str, "boxes_in_crop": str})
    pool = p[p["split"].isin(["train", "val"]) & (p["pure"].astype(int) == 1) & (p["copy"].astype(int) == 0)]
    rng = random.Random(seed)
    picked, used_orig = [], set()
    for cls, k in per_class.items():
        c = pool[pool["label"] == cls]
        groups = sorted(c["group_id"].unique())
        rng.shuffle(groups)
        by_group = {g: c[c["group_id"] == g].sample(frac=1, random_state=rng.randrange(2**31)) for g in groups}
        n, round_ = 0, 0
        while n < k and any(len(v) for v in by_group.values()):
            for g in groups:
                if n >= k:
                    break
                rows = by_group[g]
                while len(rows):
                    r, rows = rows.iloc[0], rows.iloc[1:]
                    if r["orig_id"] not in used_orig:
                        picked.append(r); used_orig.add(r["orig_id"]); n += 1
                        break
                by_group[g] = rows
            round_ += 1
        if n < k:
            print(f"⚠️ {cls}: 후보가 부족해 {n}/{k}장만 뽑음")
    s = pd.DataFrame(picked).sample(frac=1, random_state=seed).reset_index(drop=True)
    s["review_id"] = [f"r{i + 1:03d}" for i in range(len(s))]
    return s[SAMPLE_COLS]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ───────── 판정 화면 그림 ─────────
def parse_boxes(s):
    out = []
    if isinstance(s, str) and s.strip():
        for part in s.split(";"):
            cid, xy = part.split(":")
            out.append((int(cid), [float(v) for v in xy.split(",")]))
    return out


def render(row, data_root, scale=3, ctx=384):
    """왼쪽: patch를 scale배 확대(박스 표시, 보간 없이). 오른쪽: 원본 전체에서 patch 위치(빨간 사각형)."""
    img = Image.open(os.path.join(data_root, row["image_path"])).convert("RGB")
    x, y, s = int(row["crop_x"]), int(row["crop_y"]), int(row["crop_size"])
    crop = img.crop((x, y, x + s, y + s)).resize((s * scale, s * scale), Image.NEAREST)
    d = ImageDraw.Draw(crop)
    own = CLASS_ID.get(row["label"])
    for cid, (x0, y0, x1, y1) in parse_boxes(row.get("boxes_in_crop")):
        color, w = ((255, 220, 0), 3) if cid == own else ((160, 160, 160), 1)
        d.rectangle([x0 * scale, y0 * scale, x1 * scale - 1, y1 * scale - 1], outline=color, width=w)
    r = ctx / max(img.size)
    context = img.resize((int(img.size[0] * r), int(img.size[1] * r)))
    dc = ImageDraw.Draw(context)
    dc.rectangle([x * r, y * r, (x + s) * r, (y + s) * r], outline=(255, 0, 0), width=2)
    canvas = Image.new("RGB", (crop.width + 16 + context.width, max(crop.height, context.height)), (30, 30, 30))
    canvas.paste(crop, (0, 0)); canvas.paste(context, (crop.width + 16, 0))
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="/content/drive/MyDrive/railguard/patches/patches_v2.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out}가 이미 있습니다. 판정이 시작된 뒤에는 목록을 바꾸지 않습니다")
    s = make_sample(a.patches, a.seed)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    s.to_csv(a.out, index=False)
    print(s["label"].value_counts().to_string())
    print(f"split: {s['split'].value_counts().to_dict()}, 그룹 {s['group_id'].nunique()}개, 총 {len(s)}장")
    print(f"→ {a.out}\nsha256 {sha256(a.out)}")


if __name__ == "__main__":
    main()
