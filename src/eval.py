"""RailGuard Vision — common evaluation module (C2).

Every model is scored by this file so that all parts report the same numbers.

Input
-----
1. Prediction CSV written by the training script (B1):
       patch_id, label, logit_0, logit_1, ..., logit_9
   `label` is the class index the model was trained on (normal = 0).
2. Patch list `patches_v2.csv` (data/PATCHES.md): used for group_id, split,
   source, pure, copy, the class name in `label` (checked against the
   prediction file) and the classes inside each crop (`boxes_in_crop`).

Class order (locked): 0 normal, 1 Corrosion, 2 Cracks, 3 Flakings, 4 Joints,
5 Missing-fastener, 6 Shelling, 7 Spalling, 8 Squats, 9 Wheel-burn.

Main evaluation set: pure == 1 and copy == 0.
Auxiliary evaluation: pure == 0 patches, a prediction counts as correct if it
matches any class inside the crop.

Usage
-----
    python src/eval.py --pred runs/M4/probe/10/seed0/val_logits.csv \
                       --patches /content/drive/MyDrive/railguard/patches/patches_v2.csv \
                       --out runs/M4/probe/10/seed0/val_metrics.json

    # test may only be scored once, in C6:
    python src/eval.py --pred ... --split test --allow-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = ["normal", "Corrosion", "Cracks", "Flakings", "Joints",
               "Missing-fastener", "Shelling", "Spalling", "Squats", "Wheel-burn"]
NUM_CLASSES = len(CLASS_NAMES)
NORMAL = 0
DEFECTS = list(range(1, NUM_CLASSES))
JOINTS = 4
# boxes_in_crop uses the original dataset ids, where 0 is Broken-rail (excluded class).
# Model index 0 is normal, so a Broken-rail box is never a correct answer.
BROKEN_RAIL_BOX_ID = 0
# Classes whose images come mostly from one camera source (PATCHES.md): flag in tables.
SOURCE_FLAGGED = [4, 5]  # Joints, Missing-fastener
# Classes averaged by each macro metric
MACRO_CLASSES = {
    "macro_f1_defect9": DEFECTS,
    "macro_f1_defect8_no_joints": [k for k in DEFECTS if k != JOINTS],
    "macro_f1_10": list(range(NUM_CLASSES)),
    "macro_f1_no_joints": [k for k in range(NUM_CLASSES) if k != JOINTS],
}

# Metric names shared with B1 (config: locked.search.select_by)
SELECTION_METRICS = {
    "macro_f1_10": "macro-F1 over all 10 classes",
    "macro_f1_no_joints": "macro-F1 over 9 classes (10 minus Joints)",
    "macro_f1_defect9": "macro-F1 over the 9 defect classes",
    "macro_f1_defect8_no_joints": "macro-F1 over 8 defect classes (no normal, no Joints)",
}
BOOTSTRAP_METRICS = ["binary_recall", "false_alarm_rate", "macro_f1_defect9",
                     "macro_f1_defect8_no_joints", "macro_f1_10", "macro_f1_no_joints", "accuracy",
                     "defect_class_acc_given_flagged"]


# ─────────────────────────── loading ───────────────────────────
def box_classes(value) -> set[int]:
    """boxes_in_crop '2:28,37,42,65;9:13,0,87,47' -> {2, 9}.

    Format (PATCHES.md): `class_id:x0,y0,x1,y1` joined by ';', empty for normal patches.
    Broken-rail boxes (id 0) are dropped.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    ids = set()
    for box in str(value).split(";"):
        box = box.strip()
        if not box:
            continue
        m = re.fullmatch(r"(\d+):[\d.,\s-]+", box)
        if not m:
            raise ValueError(f"cannot parse boxes_in_crop entry {box!r}")
        ids.add(int(m.group(1)))
    return ids - {BROKEN_RAIL_BOX_ID}


def load_predictions(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    logit_cols = [f"logit_{k}" for k in range(NUM_CLASSES)]
    missing = [c for c in ["patch_id", "label", *logit_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["patch_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated patch_id")
    df["pred"] = df[logit_cols].to_numpy().argmax(axis=1)
    return df


def load_patches(path: str | Path) -> pd.DataFrame:
    p = pd.read_csv(path)
    need = ["patch_id", "group_id", "split", "source", "label", "boxes_in_crop", "pure", "copy"]
    missing = [c for c in need if c not in p.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    name_to_idx = {name: k for k, name in enumerate(CLASS_NAMES)}
    unknown = sorted(set(p["label"]) - set(name_to_idx))
    if unknown:
        raise ValueError(f"{path}: unknown class names in 'label': {unknown}")
    p["patch_label"] = p["label"].map(name_to_idx).astype(int)
    # classes a prediction may hit on a mixed patch: every box class in the crop plus its own label
    p["crop_labels"] = [box_classes(b) | {k} for b, k in zip(p["boxes_in_crop"], p["patch_label"])]
    return p[["patch_id", "group_id", "split", "source", "patch_label", "crop_labels", "pure", "copy"]]


def merge(pred: pd.DataFrame, patches: pd.DataFrame) -> pd.DataFrame:
    df = pred.merge(patches, on="patch_id", how="left", validate="one_to_one")
    if df["group_id"].isna().any():
        n = int(df["group_id"].isna().sum())
        raise ValueError(f"{n} predicted patch_id(s) are not in the patch list")
    bad = df["label"].astype(int) != df["patch_label"]
    if bad.any():
        ex = df.loc[bad, ["patch_id", "label", "patch_label"]].head(3).to_dict("records")
        raise ValueError(f"{int(bad.sum())} row(s): 'label' in the prediction file differs from patches_v2 "
                         f"(check the class order). Examples: {ex}")
    return df


# ─────────────────────────── metrics ───────────────────────────
def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _f1_per_class(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        precision = np.where(support > 0, precision, np.nan)
        f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0)
        f1 = np.where(support > 0, f1, np.nan)
    return precision, recall, f1


def _macro(values: np.ndarray, classes: list[int]) -> float:
    v = values[classes]
    v = v[~np.isnan(v)]  # classes absent from this set are skipped (and reported in n_classes)
    return float(v.mean()) if len(v) else float("nan")


def core_metrics(cm: np.ndarray) -> dict:
    precision, recall, f1 = _f1_per_class(cm)
    total = cm.sum()
    defect_rows = cm[DEFECTS]
    n_defect = defect_rows.sum()
    n_normal = cm[NORMAL].sum()

    missed = defect_rows[:, NORMAL].sum()                  # defect -> normal
    false_alarm = cm[NORMAL, DEFECTS].sum()                # normal -> defect
    flagged_defect = n_defect - missed                     # defect predicted as some defect
    correct_defect = np.trace(cm[np.ix_(DEFECTS, DEFECTS)])

    return {
        "n": int(total),
        "accuracy": float(np.trace(cm) / total) if total else float("nan"),
        # binary view: defect vs normal
        "binary_recall": float(flagged_defect / n_defect) if n_defect else float("nan"),
        "false_alarm_rate": float(false_alarm / n_normal) if n_normal else float("nan"),
        # main multi-class metrics
        **{name: _macro(f1, classes) for name, classes in MACRO_CLASSES.items()},
        # confusion split (A's request 1): defect<->normal vs defect<->defect
        "confusion_split": {
            "defect_to_normal": int(missed),
            "normal_to_defect": int(false_alarm),
            "defect_to_other_defect": int(flagged_defect - correct_defect),
            "defect_to_correct_defect": int(correct_defect),
            "defect_to_normal_rate": float(missed / n_defect) if n_defect else float("nan"),
            "defect_to_other_defect_rate": float((flagged_defect - correct_defect) / n_defect) if n_defect else float("nan"),
        },
        # among defects the model flagged, how often the class is right
        "defect_class_acc_given_flagged": float(correct_defect / flagged_defect) if flagged_defect else float("nan"),
        "per_class": {
            CLASS_NAMES[k]: {
                "support": int(cm[k].sum()),
                "recall": None if np.isnan(recall[k]) else float(recall[k]),
                "precision": None if np.isnan(precision[k]) else float(precision[k]),
                "f1": None if np.isnan(f1[k]) else float(f1[k]),
                "source_flag": k in SOURCE_FLAGGED,
            } for k in range(NUM_CLASSES)
        },
    }


def group_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Resample whole groups (group_id) with replacement, recompute metrics, percentile CI.

    A class can be missing from a resample (val has Joints in 2 of 10 groups, so about 11% of
    resamples have no Joints). Such a resample is kept: its macro average skips the missing class.
    Skipping the resample instead would turn the interval into one conditional on that class being
    drawn. How often it happens is recorded: `resamples_missing_class` per macro metric and
    `_info.class_absent_resamples` per class.
    """
    rng = np.random.default_rng(seed)
    groups = df["group_id"].unique()
    by_group = {g: confusion(d["label"].to_numpy(), d["pred"].to_numpy()) for g, d in df.groupby("group_id")}
    samples = {m: [] for m in BOOTSTRAP_METRICS}
    present_in_data = confusion(df["label"].to_numpy(), df["pred"].to_numpy()).sum(axis=1) > 0
    absent_count = np.zeros(NUM_CLASSES, dtype=int)
    missing = {name: 0 for name in MACRO_CLASSES}
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        cm = sum(by_group[g] for g in pick)
        m = core_metrics(cm)
        for name in BOOTSTRAP_METRICS:
            samples[name].append(m[name])
        absent = present_in_data & (cm.sum(axis=1) == 0)   # in the evaluated set, but not drawn
        absent_count += absent
        for name, classes in MACRO_CLASSES.items():
            missing[name] += int(absent[classes].any())
    out = {}
    for name, vals in samples.items():
        v = np.array(vals, dtype=float)
        v = v[~np.isnan(v)]
        out[name] = {
            "low": float(np.quantile(v, alpha / 2)) if len(v) else None,
            "high": float(np.quantile(v, 1 - alpha / 2)) if len(v) else None,
            "valid_resamples": int(len(v)),
        }
        if name in MACRO_CLASSES:
            out[name]["resamples_missing_class"] = missing[name]
    out["_info"] = {
        "n_boot": n_boot, "n_groups": int(len(groups)), "unit": "group_id", "seed": seed,
        "class_absent_resamples": {CLASS_NAMES[k]: int(c) for k, c in enumerate(absent_count) if c},
    }
    return out


def mixed_patch_accuracy(df: pd.DataFrame) -> dict:
    """Auxiliary eval on pure == 0: correct if the prediction is any class inside the crop."""
    if df.empty:
        return {"n": 0, "any_hit_accuracy": None}
    hit = [int(p) in lbls for p, lbls in zip(df["pred"], df["crop_labels"])]
    return {"n": int(len(df)), "any_hit_accuracy": float(np.mean(hit))}


def source_composition(df: pd.DataFrame) -> dict:
    """Share of each source (video / photo) per true class, for the source-bias flag (C7)."""
    tab = pd.crosstab(df["label"], df["source"], normalize="index")
    return {CLASS_NAMES[int(k)]: {str(s): float(v) for s, v in row.items()} for k, row in tab.iterrows()}


# ─────────────────────────── main entry ───────────────────────────
def evaluate(pred_path, patches_path, split="val", n_boot=2000, seed=0, allow_test=False) -> dict:
    if split == "test" and not allow_test:
        raise SystemExit("Refusing to score test. Test is run once in C6 with --allow-test.")
    df = merge(load_predictions(pred_path), load_patches(patches_path))
    other = sorted(set(df["split"]) - {split})
    if other:
        raise ValueError(f"prediction file contains splits {other}, expected only '{split}'")

    main = df[(df["pure"] == 1) & (df["copy"] == 0)]
    mixed = df[(df["pure"] == 0) & (df["copy"] == 0)]
    cm = confusion(main["label"].to_numpy(), main["pred"].to_numpy())
    result = {
        "split": split,
        "eval_set": "pure==1 & copy==0",
        "class_names": CLASS_NAMES,
        "source_flagged_classes": [CLASS_NAMES[k] for k in SOURCE_FLAGGED],
        "metrics": core_metrics(cm),
        "confusion_matrix": cm.tolist(),
        "bootstrap_ci_95": group_bootstrap(main, n_boot=n_boot, seed=seed) if n_boot > 0 else None,
        "mixed_patches": mixed_patch_accuracy(mixed),
        "source_composition": source_composition(main),
        "groups_per_class": {CLASS_NAMES[int(k)]: int(v) for k, v in main.groupby("label")["group_id"].nunique().items()},
    }
    return result


def select_metric(metrics: dict, name: str) -> float:
    """Value used by B1 to choose the learning rate (name = config locked.search.select_by)."""
    if name not in SELECTION_METRICS:
        raise ValueError(f"unknown selection metric {name}; choose from {list(SELECTION_METRICS)}")
    return metrics["metrics"][name] if "metrics" in metrics else metrics[name]


def aggregate_seeds(results: list[dict], keys=("binary_recall", "false_alarm_rate", "macro_f1_defect9",
                                                "macro_f1_defect8_no_joints", "macro_f1_10",
                                                "macro_f1_no_joints")) -> dict:
    """Mean and std over seeds for one (model, mode, budget). Used for the C6 results table."""
    out = {"n_seeds": len(results)}
    for k in keys:
        v = np.array([r["metrics"][k] for r in results], dtype=float)
        out[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0}
    return out


def summary_line(res: dict) -> str:
    m, ci = res["metrics"], res.get("bootstrap_ci_95") or {}
    def fmt(k):
        c = ci.get(k)
        return f"{m[k]:.3f}" + (f" [{c['low']:.3f}, {c['high']:.3f}]" if c and c["low"] is not None else "")
    return (f"{res['split']}: n={m['n']} | defect recall {fmt('binary_recall')} | false alarm {fmt('false_alarm_rate')}"
            f" | macro-F1 defect9 {fmt('macro_f1_defect9')} | no Joints {fmt('macro_f1_defect8_no_joints')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = evaluate(a.pred, a.patches, a.split, a.bootstrap, a.seed, a.allow_test)
    print(summary_line(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print("saved", a.out)


if __name__ == "__main__":
    main(sys.argv[1:])
