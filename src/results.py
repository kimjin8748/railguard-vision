"""C6 result tables: chosen_runs of selection.json -> eval.py -> per-seed values, seed mean and group-bootstrap 95% CI.

  python -m src.results --models M2:probe M3b:probe --budgets 1 5 10 50 all \
      --compare M3b:probe-M2:probe --out /content/drive/MyDrive/railguard/results/val_M2_M3b_probe

- Input: <runs_root>/<model>/<mode>/<budget>/selection.json and val_predictions.csv of the chosen_runs.
    The absolute paths in chosen_runs belong to the PC that ran them (Colab /content/..., 5080 /mnt/g/...), so they are not used;
    they are rebuilt as seed{n}/lr{lr} under the folder of selection.json.
- Evaluation: same as eval.py (pure==1 & copy==0, class-order check, bootstrap over group_id)
- CI of the seed mean: each bootstrap draw resamples the groups of the evaluated split (val or test), computes the metric of every seed on them and averages -> quantiles.
    (better than averaging per-seed CIs; the spread between seeds is reported separately as std)
- Comparison A-B: same group resample + pairs with the same seed number (in few-shot the same seed means the same training patches)
    -> CI of the difference and share of resamples with A<B
    A separate 95% interval per comparison (no multiple-comparison correction). Say so in the report when grouping comparisons
- Default is val. In C6 use --split test --allow-test (test_predictions.csv is made first with python -m src.c6_test).
    On test the lr/variant stay as chosen on val; CIs and comparisons resample the test groups.
    M2_orig (released split) has another patch list, so it is not mixed in; score it with eval.py --patches patches_orig.csv
- Output: <out>_table.csv (one row per model, mode, budget), <out>_compare.csv, <out>.json (everything)

Merging decision (docs/MERGE_CRITERIA.md, pre-registered in C1):
  python -m src.results --merge-decision --out /content/drive/MyDrive/railguard/results/merge_decision
- chosen_runs (seeds 0-2) of the M2 and M4 probe all, val. Surface defects S = {2 Cracks, 3 Flakings, 6 Shelling, 7 Spalling, 8 Squats}
- R_S = mean recall of the S classes, P_in = (errors of S classes going to another S class) / (all errors of S classes). Computed per seed, then averaged
- if both models have R_S < 0.50 and P_in >= 0.50: (b) merge into 6 classes, otherwise (a) keep 9

6-class appendix (MERGE_CRITERIA.md section 5, "the other option also goes to the appendix"): --merge-surface
  python -m src.results --merge-surface --models ... --budgets ... --compare ... --out …/results/val_merged6
- uses the saved predictions and scores the 5 surface defects (S) as one class Surface-defect. No retraining or new prediction
- equals using the maximum of the 5 logits as the Surface-defect logit (argmax inside S -> Surface-defect) -> the S rows and columns of the 10x10
    confusion matrix are summed into a 6x6 matrix before computing
- classes: normal, Corrosion, Surface-defect, Joints, Missing-fastener, Wheel-burn.
    macro_f1_no_joints = mean of 5 classes without Joints (normal included), macro_f1_6 = 6 classes, macro_f1_defect5 = 5 defect classes.
    binary_recall and false_alarm_rate do not depend on merging (same as with 9 classes)
- --split test --allow-test works too: it only rescores test_predictions.csv from C6 and makes no new prediction
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from src import eval as ev

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_METRICS = ["macro_f1_no_joints", "macro_f1_10", "macro_f1_defect9", "binary_recall", "false_alarm_rate"]

# merging criteria (docs/MERGE_CRITERIA.md sections 3 and 4, fixed before seeing results)
SURFACE = [2, 3, 6, 7, 8]                      # Cracks, Flakings, Shelling, Spalling, Squats
MERGE_REFS = [("M2", "probe", "all"), ("M4", "probe", "all")]
R_S_MAX, P_IN_MIN = 0.50, 0.50                 # R_S < 0.50 and P_in >= 0.50

# 6-class appendix (MERGE_CRITERIA.md section 5): original class -> merged class
MERGED_NAMES = ["normal", "Corrosion", "Surface-defect", "Joints", "Missing-fastener", "Wheel-burn"]
TO_MERGED = np.array([0, 1, 2, 2, 3, 4, 2, 2, 2, 5])
MERGED_JOINTS = 3
MERGED_METRICS = ["macro_f1_no_joints", "macro_f1_6", "macro_f1_defect5", "binary_recall", "false_alarm_rate"]


def _locked():
    with open(os.path.join(REPO, "configs", "_base.yaml")) as f:
        return yaml.safe_load(f)["locked"]


# ───────── Find runs ─────────
def selection_dir(runs_root, model, mode, budget):
    return os.path.join(runs_root, model, mode, str(budget))


def chosen_run_dirs(sel_dir):
    """selection.json -> (selection dict, [(seed, run_dir)]). run_dir is rebuilt relative to sel_dir."""
    path = os.path.join(sel_dir, "selection.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (not every lr x seed is finished yet, or the path differs)")
    with open(path) as f:
        sel = json.load(f)
    runs = []
    for p in sel["chosen_runs"]:
        parts = os.path.normpath(p).split(os.sep)
        seed_part, run_part = parts[-2], parts[-1]          # seed{n}, lr{lr} or prompt_{variant}
        if not seed_part.startswith("seed"):
            raise ValueError(f"unexpected chosen_runs path: {p}")
        runs.append((int(seed_part[4:]), os.path.join(sel_dir, seed_part, run_part)))
    return sel, sorted(runs)


def lr_at_edge(sel):
    """'low'/'high' if the chosen lr is at the edge of the candidates, else ''. zero-shot (no lr) gives ''."""
    if sel.get("chosen_lr") is None:
        return ""
    lrs = sorted(float(k) for k in sel["mean"])
    c = float(sel["chosen_lr"])
    if np.isclose(c, lrs[0]):
        return "low"
    if np.isclose(c, lrs[-1]):
        return "high"
    return ""


# ───────── Evaluation ─────────
def load_main(pred_path, patches, split="val"):
    """Main evaluation rows after the same checks and filters as eval.evaluate (pure==1 & copy==0)."""
    df = ev.merge(ev.load_predictions(pred_path), patches)
    other = sorted(set(df["split"]) - {split})
    if other:
        raise ValueError(f"{pred_path}: contains split {other} other than {split}")
    return df[(df["pure"] == 1) & (df["copy"] == 0)]


def group_confusions(df):
    return {g: ev.confusion(d["label"].to_numpy(), d["pred"].to_numpy()) for g, d in df.groupby("group_id")}


def merge_cm(cm):
    """10x10 confusion matrix -> 6x6 (rows and columns of the 5 surface defects summed)."""
    cm = np.asarray(cm)
    out = np.zeros((len(MERGED_NAMES),) * 2, dtype=cm.dtype)
    np.add.at(out, (TO_MERGED[:, None], TO_MERGED[None, :]), cm)
    return out


def merged_metrics(cm):
    """10x10 confusion matrix -> metrics on 6 classes (same key names, so tables and comparisons work unchanged)."""
    m6 = merge_cm(cm)
    _, recall, f1 = ev._f1_per_class(m6)
    base = ev.core_metrics(np.asarray(cm))               # normal vs defect metrics do not depend on merging
    return {"n": base["n"],
            "macro_f1_no_joints": ev._macro(f1, [k for k in range(len(MERGED_NAMES)) if k != MERGED_JOINTS]),
            "macro_f1_6": ev._macro(f1, list(range(len(MERGED_NAMES)))),
            "macro_f1_defect5": ev._macro(f1, list(range(1, len(MERGED_NAMES)))),
            "binary_recall": base["binary_recall"], "false_alarm_rate": base["false_alarm_rate"],
            "surface_recall": None if np.isnan(recall[2]) else float(recall[2])}


def evaluate_cell(sel_dir, patches, metrics=TABLE_METRICS, split="val", metric_fn=ev.core_metrics):
    """One (model, mode, budget): per-seed metrics and per-group confusion matrices. Reads {split}_predictions.csv.
    metric_fn: 10x10 confusion matrix -> metric dict (default eval.core_metrics; merged_metrics for the 6-class appendix)."""
    sel, runs = chosen_run_dirs(sel_dir)
    seeds, per_seed, by_group, groups, cms = [], [], [], None, []
    for seed, rd in runs:
        pred = os.path.join(rd, f"{split}_predictions.csv")
        if not os.path.exists(pred):
            hint = ("python -m src.c6_test --allow-test" if split == "test"
                    else f"for a fine-tune run: python -m src.predict --run_dir {rd} --split val")
            raise FileNotFoundError(f"{pred} not found ({hint})")
        df = load_main(pred, patches, split)
        g = sorted(df["group_id"].unique())
        if groups is None:
            groups = g
        elif g != groups:
            raise ValueError(f"{rd}: the {split} groups differ from another seed")
        cm = ev.confusion(df["label"].to_numpy(), df["pred"].to_numpy())
        m = metric_fn(cm)
        seeds.append(seed)
        per_seed.append({k: m[k] for k in metrics} | {"n": m["n"]})
        by_group.append(group_confusions(df))
        cms.append(cm)
    return {"selection": sel, "seeds": seeds, "per_seed": per_seed, "by_group": by_group, "groups": groups,
            "cms": cms}


# ───────── Merging decision (C1 criteria) ─────────
def merge_stats(cm, S=SURFACE):
    """One confusion matrix -> R_S (mean surface-defect recall), P_in (share of surface-defect errors that stay among surface defects)."""
    cm = np.asarray(cm)
    support = cm[S].sum(1)
    present = [k for k, n in zip(S, support) if n > 0]
    recall = {ev.CLASS_NAMES[k]: float(cm[k, k] / cm[k].sum()) for k in present}
    wrong = sum(cm[k].sum() - cm[k, k] for k in S)
    within = sum(cm[i, j] for i in S for j in S if i != j)
    return {"R_S": float(np.mean(list(recall.values()))) if recall else float("nan"),
            "P_in": float(within / wrong) if wrong else float("nan"),
            "recall": recall, "wrong": int(wrong), "within_surface": int(within),
            "to_normal": int(sum(cm[k, 0] for k in S))}


def merge_decision(runs_root, patches, refs=MERGE_REFS):
    """The decision uses R_S and P_in computed per seed and averaged. The value computed once from the summed matrices (pooled)
    is kept for reference, with methods_agree=False if the two decisions differ."""
    ok = lambda r, p: (r < R_S_MAX) and (p >= P_IN_MIN)
    out, ok_all, ok_all_pooled = {}, True, True
    for model, mode, budget in refs:
        c = evaluate_cell(selection_dir(runs_root, model, mode, budget), patches)
        per = [merge_stats(cm) for cm in c["cms"]]
        r_s = float(np.mean([p["R_S"] for p in per]))
        p_in = float(np.mean([p["P_in"] for p in per]))
        pooled = merge_stats(np.sum(np.asarray(c["cms"]), axis=0))
        ok_all &= ok(r_s, p_in)
        ok_all_pooled &= ok(pooled["R_S"], pooled["P_in"])
        out[f"{model}:{mode}:{budget}"] = {"seeds": c["seeds"], "R_S": r_s, "P_in": p_in,
                                           "R_S_lt_0.50": r_s < R_S_MAX, "P_in_ge_0.50": p_in >= P_IN_MIN,
                                           "both": ok(r_s, p_in), "per_seed": per,
                                           "pooled": {"R_S": pooled["R_S"], "P_in": pooled["P_in"],
                                                      "both": ok(pooled["R_S"], pooled["P_in"])},
                                           "chosen_lr": c["selection"].get("chosen_lr")}
    decide = lambda flag: "b_merge_surface" if flag else "a_keep_9"
    return {"rule": "if both reference models have R_S < 0.50 and P_in >= 0.50: (b) merge into 6 classes, else (a) keep 9 (MERGE_CRITERIA.md)",
            "averaging": "R_S and P_in per seed, then averaged (pooled = computed once from the three summed confusion matrices, for reference)",
            "decision": decide(ok_all), "decision_pooled": decide(ok_all_pooled),
            "methods_agree": ok_all == ok_all_pooled, "models": out, "split": "val"}


def bootstrap_means(cells, metrics=TABLE_METRICS, n_boot=2000, seed=0, metric_fn=ev.core_metrics):
    """cells: {name: result of evaluate_cell}. The same group resample is used for every cell to sample the seed-mean metrics.
    Returns {name: {metric: np.array(n_boot)}} (nan stays nan when a resample misses a class)."""
    groups = None
    for c in cells.values():
        if groups is None:
            groups = c["groups"]
        elif c["groups"] != groups:
            raise ValueError("evaluation groups differ between models (check the same patch list and filters)")
    rng = np.random.default_rng(seed)
    picks = [rng.choice(len(groups), size=len(groups), replace=True) for _ in range(n_boot)]
    out = {}
    for name, c in cells.items():
        mats = [np.stack([bg[g] for g in groups]) for bg in c["by_group"]]     # per seed (n_groups, 10, 10)
        samples = {k: np.empty(n_boot) for k in metrics}
        for b, idx in enumerate(picks):
            vals = {k: [] for k in metrics}
            for M in mats:
                m = metric_fn(M[idx].sum(0))
                for k in metrics:
                    vals[k].append(m[k])
            for k in metrics:
                samples[k][b] = np.nanmean(vals[k]) if not np.all(np.isnan(vals[k])) else np.nan
        out[name] = samples
    return out


def _f(x, fmt=".3f"):
    return "nan" if x is None else format(x, fmt)


def _ci(v, alpha=0.05):
    v = v[~np.isnan(v)]
    if not len(v):
        return None, None
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def cell_row(name, model, mode, budget, c, boot, metrics=TABLE_METRICS):
    sel = c["selection"]
    row = {"model": model, "mode": mode, "budget": str(budget), "n_seeds": len(c["seeds"]),
           "chosen_lr": sel.get("chosen_lr"), "chosen_variant": sel.get("chosen_variant", ""),
           "lr_at_edge": lr_at_edge(sel), "n_val": c["per_seed"][0]["n"]}
    for k in metrics:
        v = np.array([s[k] for s in c["per_seed"]], dtype=float)
        lo, hi = _ci(boot[k])
        row[f"{k}_mean"] = float(np.nanmean(v))
        row[f"{k}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
    key = metrics[0]
    row[f"{key}_per_seed"] = " ".join(f"{s}:{p[key]:.4f}" for s, p in zip(c["seeds"], c["per_seed"]))
    return row


def compare_row(a, b, budget, ca, cb, boot_a, boot_b, key="macro_f1_no_joints"):
    """A - B. Paired differences if the seed numbers match, otherwise the difference of means."""
    paired = ca["seeds"] == cb["seeds"]
    va = np.array([s[key] for s in ca["per_seed"]])
    vb = np.array([s[key] for s in cb["per_seed"]])
    diff = boot_a[key] - boot_b[key]
    lo, hi = _ci(diff)
    ok = ~np.isnan(diff)
    row = {"budget": str(budget), "A": a, "B": b, "metric": key, "paired_by_seed": paired,
           "diff_mean": float(va.mean() - vb.mean()), "diff_ci_low": lo, "diff_ci_high": hi,
           "frac_resamples_A_below_B": float((diff[ok] < 0).mean()) if ok.any() else None}
    if paired:
        d = va - vb
        row["seeds_A_below_B"] = f"{int((d < 0).sum())}/{len(d)}"
        row["diff_std_over_seeds"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return row


# ───────── CLI ─────────
def parse_spec(s):
    model, mode = s.split(":")
    return model, mode


def main(argv=None):
    L = _locked()
    ap = argparse.ArgumentParser(description="C6 result tables (per-seed values, seed mean + group-bootstrap CI)")
    ap.add_argument("--models", nargs="+", default=[], help="model:mode (e.g. M2:probe M3b:probe M4:finetune)")
    ap.add_argument("--budgets", nargs="+", default=[])
    ap.add_argument("--merge-decision", dest="merge_decision", action="store_true",
                    help="merging decision by the MERGE_CRITERIA.md rule (M2 and M4 probe all, val)")
    ap.add_argument("--merge-surface", dest="merge_surface", action="store_true",
                    help="6-class appendix: score the 5 surface defects as one class (MERGE_CRITERIA.md section 5, predictions unchanged)")
    ap.add_argument("--compare", nargs="*", default=[], help="modelA:mode-modelB:mode (A - B)")
    ap.add_argument("--runs_root", default=L["output"]["root"])
    ap.add_argument("--patches", default=L["data"]["patch_list"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", dest="allow_test", action="store_true", help="required for --split test (C6 only)")
    ap.add_argument("--out", help="output path prefix (..._table.csv, ..._compare.csv, ....json)")
    a = ap.parse_args(argv)

    if not a.merge_decision and not (a.models and a.budgets):
        ap.error("give --models and --budgets, or use --merge-decision")
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test scores are produced only in C6. Add --allow-test")
    if a.merge_surface and a.merge_decision:
        ap.error("--merge-surface is for the 6-class appendix. Run the merging decision (--merge-decision) separately on 9-class predictions")
    if a.merge_surface and not (a.models and a.budgets):
        ap.error("--merge-surface needs --models and --budgets")
    if a.split == "test" and a.merge_decision:
        raise SystemExit("the merging decision uses val only (MERGE_CRITERIA.md). --merge-decision cannot be combined with --split test")

    from src.config import check_sha
    check_sha(a.patches, L["data"]["patch_sha256"], "patch_list")
    patches = ev.load_patches(a.patches)

    if a.merge_decision:
        d = merge_decision(a.runs_root, patches)
        for name, m in d["models"].items():
            print(f"{name}: R_S {m['R_S']:.3f} ({'<' if m['R_S_lt_0.50'] else '≥'} 0.50), "
                  f"P_in {m['P_in']:.3f} ({'≥' if m['P_in_ge_0.50'] else '<'} 0.50) -> condition {'met' if m['both'] else 'not met'}"
                  f"  | pooled R_S {m['pooled']['R_S']:.3f}, P_in {m['pooled']['P_in']:.3f}")
        print(f"decision: {'(b) merge the 5 surface defects' if d['decision'] == 'b_merge_surface' else '(a) keep 9 classes'}"
              + ("" if d["methods_agree"] else "  ⚠️ the pooled method decides differently (state both in the report)"))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out + ".json", "w") as f:
                json.dump(d, f, indent=1, ensure_ascii=False)
            print(f"saved: {a.out}.json")
        if not a.models:
            return d
    specs = [parse_spec(s) for s in a.models]
    comps = [tuple(parse_spec(x) for x in c.split("-")) for c in a.compare]
    for A, B in comps:
        for s in (A, B):
            if s not in specs:
                raise SystemExit(f"{s[0]}:{s[1]} in --compare is not in --models")

    metrics = MERGED_METRICS if a.merge_surface else TABLE_METRICS
    metric_fn = merged_metrics if a.merge_surface else ev.core_metrics
    rows, crow, detail = [], [], {}
    for budget in a.budgets:
        cells = {}
        for model, mode in specs:
            sd = selection_dir(a.runs_root, model, mode, budget)
            try:
                cells[(model, mode)] = evaluate_cell(sd, patches, metrics, split=a.split, metric_fn=metric_fn)
            except FileNotFoundError as e:
                print(f"[skipped] {model} {mode} {budget}: {e}")
        if not cells:
            continue
        boot = bootstrap_means(cells, metrics, n_boot=a.bootstrap, seed=a.seed, metric_fn=metric_fn)
        for (model, mode), c in cells.items():
            r = cell_row(f"{model}:{mode}", model, mode, budget, c, boot[(model, mode)], metrics)
            rows.append(r)
            detail[f"{model}:{mode}:{budget}"] = {"seeds": c["seeds"], "per_seed": c["per_seed"],
                                                  "selection": c["selection"]}
            k = metrics[0]
            edge = f"  ⚠️ lr at edge ({r['lr_at_edge']})" if r["lr_at_edge"] else ""
            print(f"[{a.split}{' 6-class' if a.merge_surface else ''}] {model:6s} {mode:9s} {budget:>4s}  {k} {r[k + '_mean']:.3f} ± {r[k + '_std']:.3f} "
                  f"[{_f(r[k + '_ci_low'])}, {_f(r[k + '_ci_high'])}]  seeds {r['n_seeds']}{edge}")
        for A, B in comps:
            if A in cells and B in cells:
                cr = compare_row(f"{A[0]}:{A[1]}", f"{B[0]}:{B[1]}", budget, cells[A], cells[B], boot[A], boot[B])
                crow.append(cr)
                print(f"   {cr['A']} − {cr['B']} {budget:>4s}: {cr['diff_mean']:+.3f} "
                      f"[{_f(cr['diff_ci_low'], '+.3f')}, {_f(cr['diff_ci_high'], '+.3f')}]"
                      + (f", A lower in seeds {cr['seeds_A_below_B']}" if cr["paired_by_seed"] else ""))

    meta = {"split": a.split, "eval_set": "pure==1 & copy==0", "n_boot": a.bootstrap, "boot_seed": a.seed,
            "unit": "group_id", "ci": "95% group-bootstrap quantiles of the seed-mean metric", "patch_sha256": L["data"]["patch_sha256"],
            "merged_surface": a.merge_surface, "classes": MERGED_NAMES if a.merge_surface else ev.CLASS_NAMES}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out + "_table.csv", index=False)
        if crow:
            pd.DataFrame(crow).to_csv(a.out + "_compare.csv", index=False)
        with open(a.out + ".json", "w") as f:
            json.dump({"meta": meta, "table": rows, "compare": crow, "detail": detail}, f, indent=1,
                      ensure_ascii=False, default=float)
        print(f"saved: {a.out}_table.csv" + (f", {a.out}_compare.csv" if crow else "") + f", {a.out}.json")
    return rows, crow


if __name__ == "__main__":
    main()
