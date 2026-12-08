"""D7 cut-and-paste test: does the prediction follow when the defect region is added or removed? Design and reading rules: docs/CUTPASTE.md

    python -m src.cut_paste --run_dir /content/drive/MyDrive/railguard/runs/M2/finetune/all/seed0/lr0.0001 --tag chosen

Edits are made on the 128 px crop (uint8), followed by the same resize and normalisation as B1 (to_input). Val data only.
- Paste: the defect box region of class k (from a val defect patch, same coordinates) is pasted onto a val normal patch that the model correctly predicts as normal.
    Control = the same coordinates and size pasted from another val normal patch.
- Cover: the box of a val defect patch (occupancy < 0.5) that the model predicts correctly is covered with the pixels of a val normal patch at the same coordinates.
    Control = the same shape covered with the same texture where it does not overlap the box. Variant = box filled with the ImageNet mean colour.
"""
import argparse
import json
import math
import os
import random

import numpy as np
import pandas as pd

MEAN_RGB = (124, 116, 104)   # same mean colour as D5 (bbox_mask.py). Close to 0 after normalisation


# ───────── Edits (numpy only) ─────────
def box_mask(boxes_str, cls, size):
    """boxes_in_crop string -> union of the class cls boxes as bool (size, size). Coordinates are crop pixels, rounded outwards and clipped."""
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
    """Copy of target (uint8 HxWx3) with the mask region replaced by the source pixels at the same coordinates."""
    out = target.copy()
    out[mask] = source[mask]
    return out


def fill(target, mask, rgb=MEAN_RGB):
    out = target.copy()
    out[mask] = np.array(rgb, np.uint8)
    return out


def shifted_mask(mask, rng, tries=300):
    """A shifted copy of mask (same shape and area) that does not overlap it. None if not found (box too large, no room)."""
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


# ───────── Model input (same path as B1 load_patch) ─────────
def to_input(crop_u8, cfg):
    """edited crop -> model input (3, S, S). Must equal the tensor of src.data.load_patch(augment=False) (tests/test_cut_paste.py)."""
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
    """logits (N, C) -> log-odds of class cls = z_cls - logsumexp(others). Changes stay visible even when the probability saturates at 1.0."""
    rest = z.clone()
    rest[:, cls] = float("-inf")
    return z[:, cls] - rest.logsumexp(-1)


def predict(model, crops, cfg, dev, batch=64):
    """list of crops (uint8) -> logits (N, C), cpu float."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            x = torch.stack([to_input(c, cfg) for c in crops[i:i + batch]]).to(dev)
            out.append(model(x).float().cpu())
    return torch.cat(out)


# ───────── The two tests ─────────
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
        if int(pred0[i]) != 0:          # a flip cannot be measured on a patch already predicted as not normal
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
        if int(pred0[i]) != k:          # the effect of covering is hard to read on a patch that is already wrong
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


# ───────── Summary ─────────
def _boot(df, fn, n=1000, seed=0):
    """95% bootstrap interval over group_id. None with a single group (no interval possible)."""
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
    """paste - control (larger = the model reacts to the pasted defect). flip_k = predicted as the pasted class, flip_any = any defect."""
    f = {"flip_k": lambda d: (d["pred_paste"] == d["k"]).mean() - (d["pred_ctrl"] == d["k"]).mean(),
         "flip_any": lambda d: (d["pred_paste"] != "normal").mean() - (d["pred_ctrl"] != "normal").mean(),
         "dlogodds": lambda d: (d["lo_paste"] - d["lo_orig"]).mean() - (d["lo_ctrl"] - d["lo_orig"]).mean()}
    raw = {"paste_flip_k": lambda d: (d["pred_paste"] == d["k"]).mean(), "ctrl_flip_k": lambda d: (d["pred_ctrl"] == d["k"]).mean()}
    out = {"overall": {m: _stat(df, fn) for m, fn in {**f, **raw}.items()}, "by_class": {}}
    for k, g in df.groupby("k"):
        out["by_class"][k] = {m: _stat(g, fn) for m, fn in {**f, **raw}.items()}
    return out


def summarize_cover(df):
    """cover - control (patches with a control only). normal_flip = share that becomes normal, dlogodds = change of the true-class log-odds."""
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
    ap.add_argument("--out", help="output folder. Default: <railguard>/results/cutpaste")
    ap.add_argument("--tag", default="provisional")
    ap.add_argument("--edit_seed", type=int, default=0, help="seed for donor patches, texture and control position (separate from the model seed)")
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

    # check 1: is the input of an unedited crop equal to load_patch (otherwise all results are about images unlike the training input)
    from src.data import crop_pixels
    import torch
    for _, r in val.sample(8, random_state=0).iterrows():
        if not torch.equal(to_input(crop_pixels(r, cfg), cfg), load_patch(r, cfg)):
            raise RuntimeError(f"{r['patch_id']}: to_input differs from load_patch. Align the preprocessing path and run again.")
    # check 2: does the val score match the training record (same gate as xai_run)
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
