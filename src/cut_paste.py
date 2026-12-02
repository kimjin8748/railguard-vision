"""D7 잘라 붙이기 시험: 결함 영역을 넣고 빼면 예측이 따라 바뀌는가. 설계·해석 기준: docs/CUTPASTE.md

    python -m src.cut_paste --run_dir /content/drive/MyDrive/railguard/runs/M2/finetune/all/seed0/lr0.0001 --tag chosen

편집은 128px crop(uint8)에서 하고, B1과 같은 리사이즈·정규화(to_input)를 거친다. 데이터는 val만 쓴다.
- 붙이기: 모델이 정상으로 맞게 예측하는 val 정상 patch에 클래스 k의 결함 box 영역(val 결함 patch에서, 같은 좌표)을 붙임.
  대조 = 같은 좌표·크기를 다른 val 정상 patch에서 붙임.
- 덮기: 모델이 정답으로 맞게 예측하는 val 결함 patch(occupancy < 0.5)의 box를 val 정상 patch의 같은 좌표 픽셀로 덮음.
  대조 = 같은 모양을 box와 겹치지 않는 곳에 같은 질감으로 덮음. 변형 = box를 ImageNet 평균색으로 채움.
"""
import argparse
import json
import math
import os
import random

import numpy as np
import pandas as pd

MEAN_RGB = (124, 116, 104)   # D5(bbox_mask.py)와 같은 평균색. 정규화 후 0에 가깝다


# ───────── 편집 (numpy만 씀) ─────────
def box_mask(boxes_str, cls, size):
    """boxes_in_crop 문자열 → 클래스 cls box들의 합집합 bool (size, size). 좌표는 crop 픽셀, 바깥으로 올림해 자른다."""
    m = np.zeros((size, size), bool)
    for part in (boxes_str or "").split(";"):
        if not part:
            continue
        c, xy = part.split(":")
        if int(c) != cls:
            continue
        x0, y0, x1, y1 = map(float, xy.split(","))
        m[max(0, math.floor(y0)):min(size, math.ceil(y1)), max(0, math.floor(x0)):min(size, math.ceil(x1))] = True
    return m


def paste(target, source, mask):
    """target(uint8 HxWx3)의 mask 영역을 source의 같은 좌표 픽셀로 바꾼 복사본."""
    out = target.copy()
    out[mask] = source[mask]
    return out


def fill(target, mask, rgb=MEAN_RGB):
    out = target.copy()
    out[mask] = np.array(rgb, np.uint8)
    return out


def shifted_mask(mask, rng, tries=300):
    """mask와 같은 모양·면적이면서 mask와 겹치지 않는 평행이동본. 못 찾으면 None (box가 너무 커서 자리가 없음)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    H, W = mask.shape
    for _ in range(tries):
        dy = rng.randint(-int(ys.min()), H - 1 - int(ys.max()))
        dx = rng.randint(-int(xs.min()), W - 1 - int(xs.max()))
        if (dy, dx) == (0, 0):
            continue
        out = np.zeros_like(mask)
        out[ys + dy, xs + dx] = True
        if not (out & mask).any():
            return out
    return None


# ───────── 모델 입력 (B1 load_patch와 같은 경로) ─────────
def to_input(crop_u8, cfg):
    """edited crop → 모델 입력 (3, S, S). src.data.load_patch(augment=False)와 같은 tensor여야 한다 (tests/test_cut_paste.py)."""
    import torch
    import torch.nn.functional as F
    L = cfg["locked"]
    d = L["data"]
    x = torch.from_numpy(crop_u8.copy()).permute(2, 0, 1).float().div_(255)
    size = d["input_size"]
    rs = d.get("resize", {"interpolation": "bicubic", "antialias": False})
    x = F.interpolate(x[None], size=(size, size), mode=rs["interpolation"],
                      antialias=bool(rs.get("antialias", False)), align_corners=False)[0].clamp_(0, 1)
    norm = L["normalize_table"][cfg["model"]["normalize"]]
    return (x - torch.tensor(norm["mean"]).view(3, 1, 1)) / torch.tensor(norm["std"]).view(3, 1, 1)


def logodds(z, cls):
    """logits (N, C) → class cls의 log-odds = z_cls − logsumexp(나머지). 확률이 1.0에서 포화해도 변화가 보인다."""
    rest = z.clone()
    rest[:, cls] = float("-inf")
    return z[:, cls] - rest.logsumexp(-1)


def predict(model, crops, cfg, dev, batch=64):
    """crop 목록(uint8) → logits (N, C) cpu float."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            x = torch.stack([to_input(c, cfg) for c in crops[i:i + batch]]).to(dev)
            out.append(model(x).float().cpu())
    return torch.cat(out)


# ───────── 두 시험 ─────────
def run_paste(model, cfg, val, dev, seed):
    from src.data import crop_pixels
    classes = cfg["locked"]["classes"]
    S = cfg["locked"]["data"]["crop_size"]
    normals = val[val["label"] == "normal"].reset_index(drop=True)
    defects = val[(val["label"] != "normal") & (val["occupancy"].astype(float) < 0.5)]
    crops = [crop_pixels(r, cfg) for _, r in normals.iterrows()]
    pred0 = predict(model, crops, cfg, dev).argmax(1)
    rows = []
    for i, r in normals.iterrows():
        if int(pred0[i]) != 0:          # 처음부터 정상이 아니라고 예측하는 patch는 뒤집힘을 잴 수 없다
            continue
        for k in range(1, len(classes)):
            pool = defects[defects["y"] == k]
            if len(pool) == 0:
                continue
            rng = random.Random(f"{seed}|paste|{r['patch_id']}|{k}")
            don = pool.iloc[rng.randrange(len(pool))]
            mask = box_mask(don["boxes_in_crop"], k, S)
            if not mask.any():
                continue
            j = rng.choice([x for x in range(len(normals)) if x != i])
            ed = [crops[i], paste(crops[i], crop_pixels(don, cfg), mask), paste(crops[i], crops[j], mask)]
            z = predict(model, ed, cfg, dev)
            lo = logodds(z, k)
            p = z.argmax(1).tolist()
            rows.append({"patch_id": r["patch_id"], "group_id": r["group_id"], "k": classes[k], "donor": don["patch_id"],
                         "ctrl_src": normals.loc[j, "patch_id"], "area": int(mask.sum()),
                         "pred_orig": classes[p[0]], "pred_paste": classes[p[1]], "pred_ctrl": classes[p[2]],
                         "lo_orig": float(lo[0]), "lo_paste": float(lo[1]), "lo_ctrl": float(lo[2])})
    return pd.DataFrame(rows), len(normals)


def run_cover(model, cfg, val, dev, seed):
    from src.data import crop_pixels
    classes = cfg["locked"]["classes"]
    S = cfg["locked"]["data"]["crop_size"]
    normals = val[val["label"] == "normal"].reset_index(drop=True)
    ncrops = [crop_pixels(r, cfg) for _, r in normals.iterrows()]
    defects = val[(val["label"] != "normal") & (val["occupancy"].astype(float) < 0.5)].reset_index(drop=True)
    dcrops = [crop_pixels(r, cfg) for _, r in defects.iterrows()]
    pred0 = predict(model, dcrops, cfg, dev).argmax(1)
    rows = []
    for i, r in defects.iterrows():
        k = int(r["y"])
        if int(pred0[i]) != k:          # 처음부터 틀린 patch는 덮은 효과를 해석하기 어렵다
            continue
        mask = box_mask(r["boxes_in_crop"], k, S)
        if not mask.any():
            continue
        rng = random.Random(f"{seed}|cover|{r['patch_id']}")
        tex = ncrops[rng.randrange(len(ncrops))]
        ctrl = shifted_mask(mask, rng)
        ed = [dcrops[i], paste(dcrops[i], tex, mask), fill(dcrops[i], mask)]
        if ctrl is not None:
            ed.append(paste(dcrops[i], tex, ctrl))
        z = predict(model, ed, cfg, dev)
        lo = logodds(z, k)
        p = [classes[v] for v in z.argmax(1).tolist()]
        rows.append({"patch_id": r["patch_id"], "group_id": r["group_id"], "label": r["label"], "area": int(mask.sum()),
                     "pred_orig": p[0], "pred_cover": p[1], "pred_gray": p[2],
                     "pred_ctrl": p[3] if ctrl is not None else "", "ctrl_ok": ctrl is not None,
                     "lo_orig": float(lo[0]), "lo_cover": float(lo[1]), "lo_gray": float(lo[2]),
                     "lo_ctrl": float(lo[3]) if ctrl is not None else np.nan})
    return pd.DataFrame(rows), len(defects)


# ───────── 요약 ─────────
def _boot(df, fn, n=1000, seed=0):
    """group_id 단위 bootstrap 95% 구간. 그룹이 1개면 구간을 만들 수 없어 None."""
    groups = [g for _, g in df.groupby("group_id")]
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = [fn(pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def _stat(df, fn):
    return {"n": len(df), "value": float(fn(df)) if len(df) else None, "ci95_group_bootstrap": _boot(df, fn) if len(df) else None,
            "n_groups": int(df["group_id"].nunique()) if len(df) else 0}


def summarize_paste(df):
    """붙임 − 대조 (값이 클수록 모델이 붙인 결함 내용에 반응). flip_k = 예측이 붙인 클래스, flip_any = 정상이 아닌 아무 결함."""
    f = {"flip_k": lambda d: (d["pred_paste"] == d["k"]).mean() - (d["pred_ctrl"] == d["k"]).mean(),
         "flip_any": lambda d: (d["pred_paste"] != "normal").mean() - (d["pred_ctrl"] != "normal").mean(),
         "dlogodds": lambda d: (d["lo_paste"] - d["lo_orig"]).mean() - (d["lo_ctrl"] - d["lo_orig"]).mean()}
    raw = {"paste_flip_k": lambda d: (d["pred_paste"] == d["k"]).mean(), "ctrl_flip_k": lambda d: (d["pred_ctrl"] == d["k"]).mean()}
    out = {"overall": {m: _stat(df, fn) for m, fn in {**f, **raw}.items()}, "by_class": {}}
    for k, g in df.groupby("k"):
        out["by_class"][k] = {m: _stat(g, fn) for m, fn in {**f, **raw}.items()}
    return out


def summarize_cover(df):
    """덮음 − 대조 (대조가 있는 patch만). normal_flip = 예측이 정상으로 바뀐 비율, dlogodds = 정답 클래스 log-odds 변화."""
    d = df[df["ctrl_ok"].astype(bool)]
    f = {"normal_flip": lambda g: (g["pred_cover"] == "normal").mean() - (g["pred_ctrl"] == "normal").mean(),
         "dlogodds": lambda g: (g["lo_cover"] - g["lo_orig"]).mean() - (g["lo_ctrl"] - g["lo_orig"]).mean()}
    raw = {"cover_normal": lambda g: (g["pred_cover"] == "normal").mean(), "ctrl_normal": lambda g: (g["pred_ctrl"] == "normal").mean(),
           "gray_normal": lambda g: (g["pred_gray"] == "normal").mean()}
    out = {"n_all": len(df), "n_with_control": len(d), "overall": {m: _stat(d, fn) for m, fn in {**f, **raw}.items()}, "by_class": {}}
    for k, g in d.groupby("label"):
        out["by_class"][k] = {m: _stat(g, fn) for m, fn in {**f, **raw}.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", help="결과 폴더. 기본: <railguard>/results/cutpaste")
    ap.add_argument("--tag", default="provisional")
    ap.add_argument("--edit_seed", type=int, default=0, help="기증 patch·질감·대조 위치를 고르는 seed (모델 seed와 별개)")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--skip_sanity", action="store_true")
    a = ap.parse_args(argv)

    from src.data import load_patch, load_table, split_rows
    from src.train import device, load_run, lr_str
    from src.xai_run import Fp32Logits, sanity_gate
    dev = device()
    model, cfg = load_run(a.run_dir)
    model = Fp32Logits(model.to(dev), dev).eval()
    val = split_rows(cfg, load_table(cfg), "val")
    val = val[(val["pure"] == 1) & (val["copy"] == 0)].reset_index(drop=True)

    # 점검 1: 편집하지 않은 crop의 입력이 load_patch와 같은가 (다르면 모든 결과가 학습 입력과 다른 이미지에 대한 것)
    from src.data import crop_pixels
    import torch
    for _, r in val.sample(8, random_state=0).iterrows():
        if not torch.equal(to_input(crop_pixels(r, cfg), cfg), load_patch(r, cfg)):
            raise RuntimeError(f"{r['patch_id']}: to_input이 load_patch와 다릅니다. 전처리 경로를 맞춘 뒤 다시 돌리세요.")
    # 점검 2: val 점수가 학습 기록과 같은가 (xai_run과 같은 관문)
    sanity = None
    if not a.skip_sanity:
        got, want = sanity_gate(model, split_rows(cfg, load_table(cfg), "val"), cfg, a.run_dir, a.tol)
        sanity = {"recomputed": got, "logged": {k: want[k] for k in got}}

    name = "-".join([cfg["output_model_id"], cfg["mode"], str(cfg["budget"]), f"seed{cfg['seed']}",
                     f"lr{lr_str(cfg['lr'])}", "val", a.tag])
    root = a.run_dir.split("/runs/")[0] if "/runs/" in a.run_dir else os.path.dirname(a.run_dir)
    out = a.out or os.path.join(root, "results", "cutpaste")
    os.makedirs(out, exist_ok=True)
    pdf, n_norm = run_paste(model, cfg, val, dev, a.edit_seed)
    cdf, n_def = run_cover(model, cfg, val, dev, a.edit_seed)
    pdf.to_csv(os.path.join(out, name + "_paste.csv"), index=False)
    cdf.to_csv(os.path.join(out, name + "_cover.csv"), index=False)
    summary = {"name": name, "run_dir": a.run_dir, "edit_seed": a.edit_seed, "sanity": sanity,
               "paste": {"n_normal_val": n_norm, "n_targets": int(pdf["patch_id"].nunique()), **summarize_paste(pdf)},
               "cover": {"n_defect_val": n_def, **summarize_cover(cdf)}}
    with open(os.path.join(out, name + "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps({"paste": summary["paste"]["overall"], "cover": summary["cover"]["overall"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
