"""D6 진단: deletion gap이 왜 0 근처/음수인가. xai_run.py와 별개이고 결과는 results/xai_diag/에만 쓴다.

가설: 지도 순서 삭제(연속된 덩어리)와 '무작위 픽셀' 삭제(흩어진 점)는 모양이 달라서, 평균색 점이 흩어진 쪽이
CNN을 훨씬 빨리 망가뜨린다 → gap이 음수여도 지도가 틀린 것이 아닐 수 있다.
같은 모양끼리 비교한다: (a) 지도 순서 MoRF vs 반대 순서 LeRF, (b) 8px 칸 단위 무작위 순서.

    python -m src.xai_diag --run_dir <run> --split val --per_class 12 --ref_csv <xai_run이 만든 csv>
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from src.train import device, load_run, lr_str
from src.xai import (FRACTIONS, _auc, _pixel_order, class_logodds, class_prob, deletion_curve, occlusion_map,
                     parse_boxes, scale_boxes)
from src.xai_run import Fp32Logits, pick_rows
from src.data import load_patch

EARLY = (0, 0.01, 0.02, 0.05, 0.1, 0.2)
CELL = 8


def cell_order(heat, seed, descending=True, cell=CELL):
    """칸(cell x cell) 평균 지도 순서(동점은 무작위)로 칸을 통째로 지우는 픽셀 순서."""
    H, W = heat.shape
    gh, gw = H // cell, W // cell
    score = heat[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).mean((1, 3)).flatten()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(score.numel(), generator=g)
    key = -score[perm] if descending else score[perm]
    return cells_to_pixels(perm[key.argsort(stable=True)], gh, gw, H, W, cell)


def random_cell_order(seed, H, W, cell=CELL):
    gh, gw = H // cell, W // cell
    return cells_to_pixels(torch.randperm(gh * gw, generator=torch.Generator().manual_seed(seed)), gh, gw, H, W, cell)


def cells_to_pixels(cells, gh, gw, H, W, cell):
    idx = torch.arange(H * W).view(H, W)
    out = [idx[(c // gw) * cell:(c // gw + 1) * cell, (c % gw) * cell:(c % gw + 1) * cell].flatten() for c in cells.tolist()]
    rest = idx[gh * cell:, :].flatten().tolist() + idx[:gh * cell, gw * cell:].flatten().tolist()
    return torch.cat(out + [torch.tensor(rest, dtype=torch.long)])


def stats(fr, curve):
    f = list(fr)
    at = lambda q: curve[f.index(q)]
    early = [curve[f.index(q)] for q in EARLY]
    return {"auc": _auc(f, curve), "auc_early": _auc(list(EARLY), early), "p5": at(0.05), "p10": at(0.1), "p20": at(0.2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", default="val", choices=["val"])  # test는 C6 전에 보지 않는다
    ap.add_argument("--per_class", type=int, default=12)
    ap.add_argument("--ref_csv", help="xai_run CSV (patch_id, gap): 무작위 픽셀 gap이 같은 값인지 점검")
    ap.add_argument("--out", help="기본: <railguard>/results/xai_diag")
    ap.add_argument("--n_random", type=int, default=5)
    a = ap.parse_args(argv)

    dev = device()
    model, cfg = load_run(a.run_dir)
    model = Fp32Logits(model.to(dev), dev).eval()
    _, rows = pick_rows(cfg, a.split, a.per_class)
    classes, size = cfg["locked"]["classes"], cfg["locked"]["data"]["input_size"]
    ref = {}
    if a.ref_csv:
        with open(a.ref_csv, encoding="utf-8") as f:
            ref = {r["patch_id"]: float(r["gap"]) for r in csv.DictReader(f)}
    root = a.run_dir.split("/runs/")[0]
    out = a.out or os.path.join(root, "results", "xai_diag")
    os.makedirs(out, exist_ok=True)
    name = f"{cfg['output_model_id']}-{cfg['mode']}-{cfg['budget']}-seed{cfg['seed']}-lr{lr_str(cfg['lr'])}-val-gapdiag"
    recs, selfcheck = [], []
    fr = list(FRACTIONS)
    for _, row in rows.iterrows():
        x = load_patch(row, cfg).to(dev)
        cls = classes.index(row["label"])
        heat = occlusion_map(class_logodds(model, cls), x)
        sc = class_prob(model, cls)
        H, W = heat.shape
        orders = {"morf_px": _pixel_order(heat, 0), "lerf_px": _pixel_order(-heat, 0),
                  "morf_cell": cell_order(heat, 0), "lerf_cell": cell_order(heat, 0, descending=False)}
        r = {"patch_id": row["patch_id"], "label": row["label"], "p_true": float(sc(x[None])[0])}
        for k, o in orders.items():
            for m, v in stats(fr, deletion_curve(sc, x, o)).items():
                r[f"{k}_{m}"] = v
        for kind, mk in (("rand_px", lambda s: torch.randperm(H * W, generator=torch.Generator().manual_seed(s))),
                         ("rand_cell", lambda s: random_cell_order(s, H, W))):
            ss = [stats(fr, deletion_curve(sc, x, mk(1 + i))) for i in range(a.n_random)]
            for m in ss[0]:
                r[f"{kind}_{m}"] = float(np.mean([s[m] for s in ss]))
        # 비교: 값이 클수록 '무작위보다 지도 순서가 더 빨리 떨어뜨림'
        for m in ("auc", "auc_early"):
            r[f"gap_px_{m}"] = r[f"rand_px_{m}"] - r[f"morf_px_{m}"]
            r[f"gap_cell_{m}"] = r[f"rand_cell_{m}"] - r[f"morf_cell_{m}"]
            r[f"lerf_minus_morf_px_{m}"] = r[f"lerf_px_{m}"] - r[f"morf_px_{m}"]
            r[f"lerf_minus_morf_cell_{m}"] = r[f"lerf_cell_{m}"] - r[f"morf_cell_{m}"]
        if row["patch_id"] in ref:
            selfcheck.append(abs(r["gap_px_auc"] - ref[row["patch_id"]]))
        recs.append(r)
    with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    keys = [k for k in recs[0] if k.startswith(("gap_", "lerf_minus"))]
    summary = {"name": name, "n": len(recs), "self_check_max_abs_diff_vs_ref_gap": max(selfcheck) if selfcheck else None,
               "mean": {k: float(np.mean([r[k] for r in recs])) for k in keys},
               "frac_positive": {k: float(np.mean([r[k] > 0 for r in recs])) for k in keys},
               "by_label": {lab: {k: float(np.mean([r[k] for r in recs if r["label"] == lab])) for k in keys}
                            for lab in sorted({r["label"] for r in recs})}}
    with open(os.path.join(out, name + "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ("name", "n", "self_check_max_abs_diff_vs_ref_gap", "mean", "frac_positive")},
                     indent=1))


if __name__ == "__main__":
    main()
