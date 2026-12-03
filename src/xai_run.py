"""D6 runner: run 폴더 하나 → occlusion pointing game + deletion test (val 또는 test).

    python -m src.xai_run --run_dir /content/drive/MyDrive/railguard/runs/M2/finetune/all/seed0/lr0.0003 \
        --split val --per_class 3

순서
1. load_run으로 모델을 다시 만들고, val 전체 accuracy·macro-F1을 result.json 값과 비교한다 (점검 관문, --split test여도 val로).
   전처리나 클래스 순서가 학습과 다르면 여기서 멈춘다. 이 관문 없이 지도를 만들면 결과가 모두 무의미하다.
2. 결함 patch만 (label != normal, copy == 0, occupancy < 0.5) 골라 patch마다
   occlusion 지도(점수 = class_logodds) → pointing hit(정답 클래스 box) + deletion test(점수 = class_prob).
3. patch마다 CSV에 바로 덧붙인다 (Colab이 끊겨도 같은 명령으로 이어 감). 끝나면 summary json.
결정 사항은 docs/XAI.md. test는 팀 규칙상 C6에서 한 번만 쓴다 (--split test는 --allow_test가 있어야 하고,
같은 run의 test summary가 이미 있으면 거부. 끊긴 CSV는 같은 --tag로 이어 감).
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
    """학습 때처럼 CUDA에서는 fp16 autocast로 forward하고 logit은 float32로 돌려준다. amp=False면 전부 fp32."""
    def __init__(self, model, dev, amp=True):
        super().__init__()
        self.model, self.dev, self.amp = model, dev, amp

    def forward(self, x):
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.amp and self.dev.type == "cuda"):
            return self.model(x).float()


def clean_csv(path):
    """이어 쓰기 전 CSV 정리. Drive는 쓰기가 늦게 반영돼 Colab이 끊기면 마지막 줄이 중간에서 잘릴 수 있다.
    개행으로 끝난 줄 중 열 수가 맞고 비어 있는 칸이 없는 행만 남겨 파일을 다시 쓰고, 끝난 patch_id 집합을 돌려준다.
    헤더가 현재 COLS와 다르면 SystemExit, 헤더 줄이 온전하지 않으면 파일을 지워 처음부터 다시 시작한다."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")[:-1]   # 마지막 원소는 "" (정상 종료) 또는 개행 없이 잘린 줄 → 버림
    if not lines:
        os.remove(path)
        return set()
    if next(csv.reader([lines[0]])) != COLS:
        raise SystemExit(f"{path}의 열이 현재 코드와 다릅니다. --tag를 바꿔 새 파일로 돌리세요.")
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
    """val 전체를 예측해 result.json의 val_acc·val_macro_f1과 비교. 어긋나면 RuntimeError."""
    from sklearn.metrics import f1_score
    dl = torch.utils.data.DataLoader(PatchDataset(rows, cfg), batch_size=128, num_workers=workers)
    logits = torch.cat([model(x.to(next(model.parameters()).device)).cpu() for x, _, _ in dl])
    y, pred = rows["y"].to_numpy(), logits.argmax(1).numpy()
    n = len(cfg["locked"]["classes"])
    got = {"val_acc": float((pred == y).mean()),
           "val_macro_f1": float(f1_score(y, pred, labels=list(range(n)), average="macro", zero_division=0))}
    want = json.load(open(os.path.join(run_dir, "result.json"), encoding="utf-8"))
    for k, v in got.items():
        print(f"  점검 {k}: 다시 계산 {v:.4f} / 학습 기록 {want[k]:.4f}")
        if abs(v - want[k]) > tol:
            raise RuntimeError(f"{k}가 학습 기록과 {abs(v - want[k]):.4f} 다릅니다 (허용 {tol}). 전처리·클래스 순서·"
                               "가중치 로드를 확인하세요. XAI를 돌리지 않습니다.")
    return got, want


def pick_rows(cfg, split, per_class):
    t = load_table(cfg)
    val = split_rows(cfg, t, split)
    # 'copy'는 DataFrame 메서드와 이름이 같아 val.copy == 0 이 아니라 val['copy']를 써야 함
    xai = val[(val["label"] != "normal") & (val["copy"] == 0) & (val["occupancy"].astype(float) < 0.5)]
    if per_class:
        xai = xai.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), per_class), random_state=0))
    return val, xai.sort_values("patch_id").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true", help="C6와 합의한 뒤에만")
    ap.add_argument("--per_class", type=int, default=0, help="클래스당 최대 patch 수 (0 = 전부)")
    ap.add_argument("--out", help="결과 폴더. 기본: <railguard>/results/xai")
    ap.add_argument("--tag", default="provisional", help="파일 이름에 붙는 꼬리표")
    ap.add_argument("--tol", type=float, default=0.01, help="점검 관문 허용 오차")
    ap.add_argument("--skip_sanity", action="store_true")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--map_precision", default="fp16", choices=["fp16", "fp32"],
                    help="occlusion 지도 계산의 정밀도. 점검 관문과 deletion test는 항상 fp16(학습과 같게)")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test XAI는 C6와 함께 한 번만 돌립니다 (--allow_test).")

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
        done_test = glob.glob(os.path.join(glob.escape(out), name[:len(name) - len(a.tag)] + "*_summary.json"))   # tag가 달라도 거부
        if done_test:
            raise SystemExit(f"{done_test[0]}가 이미 있습니다. test XAI는 한 번만 (C6)")
    csv_path, sum_path = os.path.join(out, name + ".csv"), os.path.join(out, name + "_summary.json")
    print(f"{name}: {a.split} {len(val)}행 중 XAI 대상 {len(xai)}개 → {csv_path}")

    sanity = None
    if not a.skip_sanity:
        # result.json은 val 점수라 --split test여도 점검은 val 행으로 한다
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
                print(f"  {i + 1}/{len(xai)} ({time.time() - t0:.0f}초)")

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
