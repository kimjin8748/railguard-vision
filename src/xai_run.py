"""D6 runner: one run folder -> occlusion pointing game + deletion test (val or test).

    python -m src.xai_run --run_dir /content/drive/MyDrive/railguard/runs/M2/finetune/all/seed0/lr0.0003 \
        --split val --per_class 3

Order
1. Rebuild the model with load_run and compare accuracy and macro-F1 on the whole val with result.json (sanity gate, on val even with --split test).
      It stops here if preprocessing or class order differ from training. Without this gate every map would be meaningless.
2. Take defect patches only (label != normal, copy == 0, occupancy < 0.5) and for each
      an occlusion map (score = class_logodds) -> pointing hit (box of the true class) + deletion test (score = class_prob).
3. Append each patch to the CSV at once (the same command resumes after a Colab disconnect). A summary json is written at the end.
Decisions are in docs/XAI.md. By team rule test is used once, in C6 (--split test requires --allow_test and is refused
if a test summary of the same run already exists. An interrupted CSV resumes with the same --tag).
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from src.data import PatchDataset, load_patch, load_table, split_rows
from src.train import device, lr_str, load_run
from src.xai import (FLAT, class_logodds, class_prob, deletion_test, occlusion_map, parse_boxes,
                     pointing_game, pointing_hit, scale_boxes)

COLS = ["patch_id", "label", "occupancy", "pred", "p_true", "hit", "auc_heat", "auc_random", "gap",
        "gap_cell", "lerf_minus_morf", "lerf_minus_morf_cell", "seconds"]


class Fp32Logits(nn.Module):
    """Forward with fp16 autocast on CUDA, as in training, and return float32 logits. With amp=False everything is fp32."""
    def __init__(self, model, dev, amp=True):
        super().__init__()
        self.model, self.dev, self.amp = model, dev, amp

    def forward(self, x):
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp and self.dev.type == "cuda"):
            return self.model(x).float()


def clean_csv(path):
    """Clean the CSV before appending. Drive writes land late, so a Colab disconnect can cut the last line.
    Rewrites the file keeping only newline-terminated rows with the right number of columns and no empty cell, and returns the set of finished patch_id.
    SystemExit if the header differs from COLS; if the header line is incomplete the file is deleted and the run starts over."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")[:-1]   # the last element is "" (clean end) or a line cut without newline -> dropped
    if not lines:
        os.remove(path)
        return set()
    if next(csv.reader([lines[0]])) != COLS:
        raise SystemExit(f"columns of {path} differ from the current code. Use a different --tag to write a new file.")
    good = []
    for ln in lines[1:]:
        r = next(csv.reader([ln.rstrip("\r")]), [])
        if len(r) == len(COLS) and all(v != "" for v in r):
            good.append(ln.rstrip("\r"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join([lines[0].rstrip("\r")] + good) + "\n")
    os.replace(tmp, path)
    return {next(csv.reader([ln]))[0] for ln in good}


@torch.no_grad()
def sanity_gate(model, rows, cfg, run_dir, tol, workers=2):
    """Predict the whole val and compare with val_acc and val_macro_f1 in result.json. RuntimeError on mismatch."""
    from sklearn.metrics import f1_score
    dl = torch.utils.data.DataLoader(PatchDataset(rows, cfg), batch_size=128, num_workers=workers)
    logits = torch.cat([model(x.to(next(model.parameters()).device)).cpu() for x, _, _ in dl])
    y, pred = rows["y"].to_numpy(), logits.argmax(1).numpy()
    n = len(cfg["locked"]["classes"])
    got = {"val_acc": float((pred == y).mean()),
           "val_macro_f1": float(f1_score(y, pred, labels=list(range(n)), average="macro", zero_division=0))}
    want = json.load(open(os.path.join(run_dir, "result.json"), encoding="utf-8"))
    for k, v in got.items():
        print(f"  check {k}: recomputed {v:.4f} / training record {want[k]:.4f}")
        if abs(v - want[k]) > tol:
            raise RuntimeError(f"{k} differs from the training record by {abs(v - want[k]):.4f} (tolerance {tol}). Check preprocessing, class order "
                               "and weight loading. XAI is not run.")
    return got, want


def pick_rows(cfg, split, per_class):
    t = load_table(cfg)
    val = split_rows(cfg, t, split)
    # 'copy' is also a DataFrame method, so use val['copy'] and not val.copy == 0
    xai = val[(val["label"] != "normal") & (val["copy"] == 0) & (val["occupancy"].astype(float) < 0.5)]
    if per_class:
        xai = xai.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), per_class), random_state=0))
    return val, xai.sort_values("patch_id").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true", help="only after agreeing with C6")
    ap.add_argument("--per_class", type=int, default=0, help="maximum patches per class (0 = all)")
    ap.add_argument("--out", help="output folder. Default: <railguard>/results/xai")
    ap.add_argument("--tag", default="provisional", help="suffix of the file names")
    ap.add_argument("--tol", type=float, default=0.01, help="tolerance of the sanity gate")
    ap.add_argument("--skip_sanity", action="store_true")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--map_precision", default="fp16", choices=["fp16", "fp32"],
                    help="precision of the occlusion maps. The sanity gate and deletion test always use fp16 (as in training)")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test XAI is run only once, together with C6 (--allow_test).")

    dev = device()
    model, cfg = load_run(a.run_dir)
    model = model.to(dev)
    map_model = Fp32Logits(model, dev, amp=a.map_precision == "fp16").eval()
    model = Fp32Logits(model, dev).eval()
    val, xai = pick_rows(cfg, a.split, a.per_class)
    name = "-".join([cfg["output_model_id"], cfg["mode"], str(cfg["budget"]), f"seed{cfg['seed']}",
                     f"lr{lr_str(cfg['lr'])}", a.split, a.tag])
    root = a.run_dir.split("/runs/")[0] if "/runs/" in a.run_dir else os.path.dirname(a.run_dir)
    out = a.out or os.path.join(root, "results", "xai")
    os.makedirs(out, exist_ok=True)
    if a.split == "test":
        done_test = glob.glob(os.path.join(glob.escape(out), name[:len(name) - len(a.tag)] + "*_summary.json"))   # refused even with another tag
        if done_test:
            raise SystemExit(f"{done_test[0]} already exists. Test XAI is run only once (C6)")
    csv_path, sum_path = os.path.join(out, name + ".csv"), os.path.join(out, name + "_summary.json")
    print(f"{name}: {len(xai)} XAI targets among {len(val)} {a.split} rows -> {csv_path}")

    sanity = None
    if not a.skip_sanity:
        # result.json holds the val score, so the check uses val rows even with --split test
        gate = val if a.split == "val" else pick_rows(cfg, "val", 0)[0]
        got, want = sanity_gate(model, gate, cfg, a.run_dir, a.tol)
        sanity = {"recomputed": got, "logged": {k: want[k] for k in got}}

    done = clean_csv(csv_path) if os.path.exists(csv_path) else set()
    new = not os.path.exists(csv_path)
    classes, size = cfg["locked"]["classes"], cfg["locked"]["data"]["input_size"]
    t0 = time.time()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        for i, row in xai.iterrows():
            if row["patch_id"] in done:
                continue
            t = time.time()
            x = load_patch(row, cfg).to(dev)
            cls = classes.index(row["label"])
            heat = occlusion_map(class_logodds(map_model, cls), x, batch_size=a.batch_size)
            boxes = scale_boxes(parse_boxes(row["boxes_in_crop"]), int(row["crop_size"]), size)
            hit = pointing_hit(heat, boxes, cls)
            dele = deletion_test(class_prob(model, cls), x, heat)
            with torch.no_grad():
                logit = model(x[None])[0]
            w.writerow({"patch_id": row["patch_id"], "label": row["label"], "occupancy": float(row["occupancy"]),
                        "pred": classes[int(logit.argmax())], "p_true": float(logit.softmax(-1)[cls]),
                        "hit": hit, "auc_heat": dele["auc_heat"], "auc_random": dele["auc_random"],
                        "gap": dele["gap"], "gap_cell": dele["gap_cell"],
                        "lerf_minus_morf": dele["lerf_minus_morf"],
                        "lerf_minus_morf_cell": dele["lerf_minus_morf_cell"], "seconds": round(time.time() - t, 2)})
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(xai)} ({time.time() - t0:.0f}s)")

    with open(csv_path, encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    hits = [(r["label"], float(r["occupancy"]), FLAT if r["hit"] == FLAT else r["hit"] == "True") for r in recs]
    game = pointing_game(hits)
    stat = {k: {} for k in ("gap", "gap_cell", "lerf_minus_morf", "lerf_minus_morf_cell")}
    for r in recs:
        for k in stat:
            stat[k].setdefault(r["label"], []).append(float(r[k]))
    gaps = stat["gap"]
    allv = lambda k: [v for vs in stat[k].values() for v in vs]
    summary = {"name": name, "run_dir": a.run_dir, "split": a.split, "n_patches": len(recs),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "sec_per_patch_mean": float(np.mean([float(r["seconds"]) for r in recs])),
               "sanity": sanity, "pointing_game": game,
               "deletion_gap_mean_by_class": {k: float(np.mean(v)) for k, v in gaps.items()},
               "deletion_gap_mean": float(np.mean([g for v in gaps.values() for g in v])),
               **{f"{k}_{m}": ({c: float(np.mean(v)) for c, v in stat[k].items()} if m == "mean_by_class"
                              else float(np.mean(allv(k))) if m == "mean" else float(np.mean(np.array(allv(k)) > 0)))
                  for k in ("gap_cell", "lerf_minus_morf", "lerf_minus_morf_cell")
                  for m in ("mean_by_class", "mean", "frac_positive")},
               "top1_correct": float(np.mean([r["pred"] == r["label"] for r in recs])) if recs else None}
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
