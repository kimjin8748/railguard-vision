"""Camera-source check (report 4.3, docs/CAMERA_SOURCE.md): compare still (photo, web) and video patches using saved predictions only.

  python -m src.camera_source --out /content/drive/MyDrive/railguard/results/camera_source_val
  python -m src.camera_source --split test --allow-test --out .../camera_source_test      # after C6

- Targets: 11 fixed cells (TARGETS). chosen_runs in selection.json -> {split}_predictions.csv. No GPU needed.
- On val, the recomputed seed-mean macro-F1 (without Joints) must equal the value in selection.json, otherwise it stops.
- On test, predictions are read only if every run of the 11 cells is done in c6_test_manifest.json.
- The sign column says higher/lower only with 2 or more seeds. A single run (zero-shot) is n/a.
- Output: <out>_summary.csv, _per_class.csv, _false_alarms.csv, _groups.csv, .json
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
MIN_STILL = 10                      # a class with fewer still patches than this is not interpreted on its own (it stays in the pooled value)
TARGETS = ([("M1", "scratch", "all")]
           + [(m, mode, "all") for m in ("M2", "M3a", "M3b", "M4") for mode in ("probe", "finetune")]
           + [("M5", "probe", "all"), ("M5", "zeroshot", "none")])


def eval_set(patches, split):
    """Add a still flag to the evaluated patches (pure==1 & copy==0)."""
    p = patches[(patches["split"] == split) & (patches["pure"] == 1) & (patches["copy"] == 0)]
    unknown = set(p["source"]) - STILL - {VIDEO}
    if unknown:
        raise ValueError(f"unknown values in source: {sorted(unknown)}")
    return p.assign(still=p["source"].isin(STILL))


def load_cell(sel_dir, patches, split, target):
    """Predictions of chosen_runs in selection.json. Checks that no target patch is missing."""
    sel, runs = rs.chosen_run_dirs(sel_dir)
    preds = []
    for _, rd in runs:
        path = os.path.join(rd, f"{split}_predictions.csv")
        df = rs.load_main(path, patches, split)
        missing = set(target["patch_id"]) - set(df["patch_id"])
        if missing:
            raise ValueError(f"{path}: predictions are missing for {len(missing)} {split} patches")
        preds.append(df.assign(still=df["source"].isin(STILL)))
    return sel, preds


def check_manifest(manifest_path, runs_root):
    """Before reading test predictions: check that every chosen run of TARGETS is done in C6 (c6_test)."""
    if not os.path.exists(manifest_path):
        raise SystemExit(f"{manifest_path} not found. Run this after the C6 test predictions are finished")
    with open(manifest_path) as f:
        runs = json.load(f)["runs"]
    status = {k.replace("\\", "/"): v.get("status") for k, v in runs.items()}
    bad = []
    for model, mode, budget in TARGETS:
        for _, rd in rs.chosen_run_dirs(rs.selection_dir(runs_root, model, mode, budget))[1]:
            key = os.path.relpath(rd, runs_root).replace("\\", "/")
            if status.get(key) != "done":
                bad.append(f"{key} ({status.get(key, 'not recorded')})")
    if bad:
        raise SystemExit(f"{len(bad)} runs are not done in C6: {', '.join(bad[:5])}")


def check_val_f1(sel, preds, name):
    got = float(np.mean([ev.core_metrics(ev.confusion(d["patch_label"].to_numpy(), d["pred"].to_numpy()))
                         ["macro_f1_no_joints"] for d in preds]))
    if sel.get("chosen_lr") is None:
        want = sel["mean"][sel["chosen_variant"]]
    else:
        want = next(v for k, v in sel["mean"].items() if math.isclose(float(k), float(sel["chosen_lr"])))
    if not math.isclose(got, want, abs_tol=5e-4):
        raise ValueError(f"{name}: recomputed val macro-F1 {got:.4f} != selection.json {want:.4f}")
    return got


def pooled_classes(target):
    """Classes outside S that have still patches in this split. Stops if one has no video patch to compare with."""
    cls = [c for c in range(len(NAMES)) if c not in IN_S and ((target["patch_label"] == c) & target["still"]).any()]
    for c in cls:
        if not ((target["patch_label"] == c) & ~target["still"]).any():
            raise ValueError(f"{NAMES[c]}: no video patch to compare with the still patches")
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
    """Pooled value over classes. Video values are reweighted to the class mix of the still patches."""
    w = r.xs(True, level="still")["n"]
    w = w / w.sum()
    return {(k, s): float((r.xs(s, level="still")[k] * w).sum()) for k in ("pull", "recall") for s in (True, False)}


def sign(diffs):
    """higher/lower only if still - video has the same sign in every seed. With one seed the rule cannot apply: n/a."""
    d = np.asarray(diffs)
    if len(d) < 2:
        return "n/a"
    return "higher" if (d > 1e-9).all() else "lower" if (d < -1e-9).all() else "-"


def analyse(preds, classes):
    """One cell (model, mode): summary row, per-class seed means, normal false alarms, pull per group."""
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
    ap = argparse.ArgumentParser(description="Camera-source check (docs/CAMERA_SOURCE.md)")
    ap.add_argument("--runs_root", default=L["output"]["root"])
    ap.add_argument("--patches", default=L["data"]["patch_list"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", dest="allow_test", action="store_true", help="required for --split test (only after C6)")
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--manifest", help="C6 record (test only). Default: <runs_root>/../results/c6_test_manifest.json")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("Test numbers are produced only after C6. Add --allow-test")

    from src.config import check_sha
    check_sha(a.patches, L["data"]["patch_sha256"], "patch_list")
    patches = ev.load_patches(a.patches)
    target = eval_set(patches, a.split)
    classes = pooled_classes(target)
    if a.split == "test":
        check_manifest(a.manifest or os.path.join(os.path.dirname(os.path.abspath(a.runs_root)), "results",
                                                  "c6_test_manifest.json"), a.runs_root)

    # read and check all 11 cells before computing (no missing cell is skipped)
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
    print(f"[{a.split}] {meta['n_still_pooled']} still patches ({meta['n_still_groups']} groups), "
          f"classes {meta['pooled_classes']}")
    print(tables["summary"].round(3).to_string(index=False))
    return tables, meta


if __name__ == "__main__":
    main()
