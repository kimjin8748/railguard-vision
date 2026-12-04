"""카메라 출처 점검 (보고서 4.3, docs/CAMERA_SOURCE.md): 저장된 예측만으로 still(photo·web)과 video patch를 비교.

  python -m src.camera_source --out /content/drive/MyDrive/railguard/results/camera_source_val
  python -m src.camera_source --split test --allow-test --out .../camera_source_test      # C6 뒤

- 대상: 미리 정한 11칸 (TARGETS). selection.json의 chosen_runs → {split}_predictions.csv. GPU 불필요.
- val에서는 다시 계산한 macro-F1(Joints 제외) seed 평균이 selection.json 값과 같아야 계속한다.
- test에서는 11칸의 run이 모두 c6_test_manifest.json에 done이어야 예측을 읽는다.
- sign 열은 seed가 2개 이상일 때만 higher/lower. run 1개(zero-shot)는 n/a.
- 출력: <out>_summary.csv, _per_class.csv, _false_alarms.csv, _groups.csv, .json
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from src import eval as ev
from src import results as rs

NAMES = ev.CLASS_NAMES
IN_S = [NAMES.index("Joints"), NAMES.index("Missing-fastener")]
STILL, VIDEO = {"photo", "web"}, "video"
MIN_STILL = 10                      # 이보다 still patch가 적은 클래스는 단독 해석하지 않음 (pooled에는 남음)
TARGETS = ([("M1", "scratch", "all")]
           + [(m, mode, "all") for m in ("M2", "M3a", "M3b", "M4") for mode in ("probe", "finetune")]
           + [("M5", "probe", "all"), ("M5", "zeroshot", "none")])


def eval_set(patches, split):
    """평가 대상 patch (pure==1 & copy==0)에 still 표시를 붙임."""
    p = patches[(patches["split"] == split) & (patches["pure"] == 1) & (patches["copy"] == 0)]
    unknown = set(p["source"]) - STILL - {VIDEO}
    if unknown:
        raise ValueError(f"source에 모르는 값: {sorted(unknown)}")
    return p.assign(still=p["source"].isin(STILL))


def load_cell(sel_dir, patches, split, target):
    """selection.json의 chosen_runs 예측. target patch를 하나도 빠뜨리지 않았는지 확인."""
    sel, runs = rs.chosen_run_dirs(sel_dir)
    preds = []
    for _, rd in runs:
        path = os.path.join(rd, f"{split}_predictions.csv")
        df = rs.load_main(path, patches, split)
        missing = set(target["patch_id"]) - set(df["patch_id"])
        if missing:
            raise ValueError(f"{path}: {split} patch {len(missing)}개의 예측이 없습니다")
        preds.append(df.assign(still=df["source"].isin(STILL)))
    return sel, preds


def check_manifest(manifest_path, runs_root):
    """test 예측을 읽기 전에: TARGETS의 chosen run이 모두 C6(c6_test)에서 done인지 확인."""
    if not os.path.exists(manifest_path):
        raise SystemExit(f"{manifest_path} 없음. C6 test 예측이 끝난 뒤에 실행하세요")
    with open(manifest_path) as f:
        runs = json.load(f)["runs"]
    status = {k.replace("\\", "/"): v.get("status") for k, v in runs.items()}
    bad = []
    for model, mode, budget in TARGETS:
        for _, rd in rs.chosen_run_dirs(rs.selection_dir(runs_root, model, mode, budget))[1]:
            key = os.path.relpath(rd, runs_root).replace("\\", "/")
            if status.get(key) != "done":
                bad.append(f"{key} ({status.get(key, '기록 없음')})")
    if bad:
        raise SystemExit(f"C6에서 done이 아닌 run {len(bad)}개: {', '.join(bad[:5])}")


def check_val_f1(sel, preds, name):
    got = float(np.mean([ev.core_metrics(ev.confusion(d["patch_label"].to_numpy(), d["pred"].to_numpy()))
                         ["macro_f1_no_joints"] for d in preds]))
    if sel.get("chosen_lr") is None:
        want = sel["mean"][sel["chosen_variant"]]
    else:
        want = next(v for k, v in sel["mean"].items() if math.isclose(float(k), float(sel["chosen_lr"])))
    if not math.isclose(got, want, abs_tol=5e-4):
        raise ValueError(f"{name}: 다시 계산한 val macro-F1 {got:.4f} != selection.json {want:.4f}")
    return got


def pooled_classes(target):
    """S 밖에서 이 split에 still patch가 있는 클래스. video patch가 없으면 비교할 수 없으므로 멈춤."""
    cls = [c for c in range(len(NAMES)) if c not in IN_S and ((target["patch_label"] == c) & target["still"]).any()]
    for c in cls:
        if not ((target["patch_label"] == c) & ~target["still"]).any():
            raise ValueError(f"{NAMES[c]}: video patch가 없어 still과 비교할 수 없습니다")
    return cls


def per_class_measures(df, classes):
    rows = []
    for c in classes:
        for still in (True, False):
            g = df[(df["patch_label"] == c) & (df["still"] == still)]
            rows.append({"cls": NAMES[c], "still": still, "n": len(g),
                         "pull": g["pred"].isin(IN_S).mean(), "recall": (g["pred"] == c).mean()})
    return pd.DataFrame(rows).set_index(["cls", "still"])


def pooled(r):
    """클래스를 모은 값. video 값은 still patch의 클래스 구성으로 다시 가중."""
    w = r.xs(True, level="still")["n"]
    w = w / w.sum()
    return {(k, s): float((r.xs(s, level="still")[k] * w).sum()) for k in ("pull", "recall") for s in (True, False)}


def sign(diffs):
    """모든 seed에서 still − video의 부호가 같을 때만 higher/lower. seed가 1개면 규칙을 적용할 수 없어 n/a."""
    d = np.asarray(diffs)
    if len(d) < 2:
        return "n/a"
    return "higher" if (d > 1e-9).all() else "lower" if (d < -1e-9).all() else "-"


def analyse(preds, classes):
    """한 칸(모델·모드): 요약 한 줄, 클래스별 seed 평균, normal 오경보, 그룹별 pull."""
    per_seed = [per_class_measures(d, classes) for d in preds]
    pool = [pooled(r) for r in per_seed]
    row = {"n_seeds": len(preds)}
    for k in ("pull", "recall"):
        a = [p[(k, True)] for p in pool]
        b = [p[(k, False)] for p in pool]
        row[f"{k}_still"], row[f"{k}_video"] = float(np.mean(a)), float(np.mean(b))
        row[f"{k}_diff"] = float(np.mean(np.subtract(a, b)))
        row[f"{k}_sign"] = sign(np.subtract(a, b))
    per_class = (sum(per_seed) / len(per_seed)).reset_index()
    n_still = per_seed[0].xs(True, level="still")["n"]
    per_class["n"] = per_class["n"].astype(int)
    per_class["n_still"] = per_class["cls"].map(n_still).astype(int)
    per_class["interpret_alone"] = per_class["n_still"] >= MIN_STILL

    both = pd.concat(preds)
    false_alarms = []
    for still in (True, False):
        g = both[(both["patch_label"] == 0) & (both["still"] == still)]
        into = g[g["pred"] != 0]["pred"].map(lambda i: NAMES[i]).value_counts(normalize=True).head(2)
        false_alarms.append({"still": still, "n": len(g) // len(preds), "false_alarm": (g["pred"] != 0).mean(),
                             "into": ", ".join(f"{k} {v:.0%}" for k, v in into.items())})
    x = both[both["still"] & both["patch_label"].isin(classes)]
    groups = [{"group_id": g, "n": len(d) // len(preds), "pull": float(d["pred"].isin(IN_S).mean())}
              for g, d in x.groupby("group_id")]
    return row, per_class, false_alarms, groups


def main(argv=None):
    L = rs._locked()
    ap = argparse.ArgumentParser(description="카메라 출처 점검 (docs/CAMERA_SOURCE.md)")
    ap.add_argument("--runs_root", default=L["output"]["root"])
    ap.add_argument("--patches", default=L["data"]["patch_list"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", dest="allow_test", action="store_true", help="--split test에 필요 (C6 뒤에만)")
    ap.add_argument("--out", required=True, help="출력 경로 앞부분")
    ap.add_argument("--manifest", help="C6 기록 (test만). 기본: <runs_root>/../results/c6_test_manifest.json")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test 수치는 C6 뒤에만 냅니다. --allow-test를 붙이세요")

    from src.config import check_sha
    check_sha(a.patches, L["data"]["patch_sha256"], "patch_list")
    patches = ev.load_patches(a.patches)
    target = eval_set(patches, a.split)
    classes = pooled_classes(target)
    if a.split == "test":
        check_manifest(a.manifest or os.path.join(os.path.dirname(os.path.abspath(a.runs_root)), "results",
                                                  "c6_test_manifest.json"), a.runs_root)

    # 11칸을 모두 읽고 확인한 뒤에 계산 (빠진 칸을 건너뛰지 않음)
    cells = {}
    for model, mode, budget in TARGETS:
        sel, preds = load_cell(rs.selection_dir(a.runs_root, model, mode, budget), patches, a.split, target)
        if a.split == "val":
            check_val_f1(sel, preds, f"{model}:{mode}")
        cells[(model, mode)] = preds

    summary, per_class, false_alarms, groups = [], [], [], []
    for (model, mode), preds in cells.items():
        key = {"model": model, "mode": mode}
        row, pc, fa, gr = analyse(preds, classes)
        summary.append(key | row)
        per_class.append(pc.assign(**key))
        false_alarms += [key | r for r in fa]
        groups += [key | r for r in gr]
    tables = {"summary": pd.DataFrame(summary), "per_class": pd.concat(per_class, ignore_index=True),
              "false_alarms": pd.DataFrame(false_alarms), "groups": pd.DataFrame(groups)}

    still = target[target["still"] & target["patch_label"].isin(classes)]
    meta = {"split": a.split, "eval_set": "pure==1 & copy==0", "pooled_classes": [NAMES[c] for c in classes],
            "n_still_pooled": len(still), "n_still_groups": int(still["group_id"].nunique()),
            "patch_sha256": L["data"]["patch_sha256"]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for name, t in tables.items():
        t.to_csv(f"{a.out}_{name}.csv", index=False)
    with open(a.out + ".json", "w") as f:
        json.dump({"meta": meta} | {k: t.to_dict("records") for k, t in tables.items()}, f, indent=1,
                  ensure_ascii=False, default=float)
    print(f"[{a.split}] still patch {meta['n_still_pooled']}개 ({meta['n_still_groups']}그룹), "
          f"클래스 {meta['pooled_classes']}")
    print(tables["summary"].round(3).to_string(index=False))
    return tables, meta


if __name__ == "__main__":
    main()
