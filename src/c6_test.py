"""C6 test predictions: write test_predictions.csv for every run chosen by any selection.json, in one go. No scores here.

    python -m src.c6_test --dry-run                       # only list targets and readiness (test is not touched)
    python -m src.c6_test --allow-test                    # everything, once, in C6 after the experiments are frozen
    python -m src.c6_test --allow-test --resume           # continue after a disconnect (runs with test predictions are skipped)
  python -m src.c6_test --allow-test --models M2:probe M4:finetune --budgets 50 all

Then score: python -m src.results --split test --allow-test --models ... (M2_orig: eval.py --patches patches_orig.csv)

- Targets: chosen_runs of <runs_root>/<model>/<mode>/<budget>/selection.json (modes probe, finetune, scratch, zeroshot).
    Cells in SKIP are always left out even with a selection.json (original M1 scratch 1/5/10, replaced by M1_long, decided 12/1).
    They are left out even if named with --models/--budgets, and --dry-run lists them.
    Run folders are rebuilt from the location of selection.json (runs made on another PC are found, as in results.py).
- Settings: the config file named in config_used.yaml of the run (M2.yaml, M1_long.yaml, ...) is read again from configs/examples
    on this PC. Data and checkpoint paths are those of this PC; model, classes, preprocessing, patch hash and filters must equal
    config_used (otherwise it stops).
- Sanity gate: before test, val is predicted again the same way for each run and compared with the saved val_predictions.csv.
    If the share of equal predicted classes is below --min-agree (default 0.99), test is not predicted for that run and it stops.
- probe and zero-shot: val+test features are extracted once per model folder (backbone), and only the head (zero-shot: the saved
    text embeddings) is applied per run. Features are not saved.
- fine-tune and scratch: each run builds the model from best.pt and predicts val (check) and test.
- It stops at the start if any run already has test predictions (with --resume those runs are skipped).
- Record: --manifest (default <runs_root>/../results/c6_test_manifest.json). Per run: agreement of the check, rows, time,
    backbone_id (with sha16 for checkpoints), git commit.
"""
import argparse
import datetime
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.config import load_config
from src.data import PatchDataset, load_table, split_rows
from src.models import build_backbone
from src.results import chosen_run_dirs
from src.train import _loader, backbone_id, device, env_info, extract_features, load_run, predict_loader, \
    save_json, save_predictions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "configs", "examples")
MODES = ["probe", "finetune", "scratch", "zeroshot"]
PRED = "test_predictions.csv"
# cells without test predictions even with a selection.json: (model, mode, budget) -> reason
SKIP = {("M1", "scratch", b): "replaced by M1_long (decided 12/1, original M1 1/5/10 are not tested)" for b in ("1", "5", "10")}
WEIGHTS = {"probe": "head.pt", "finetune": "best.pt", "scratch": "best.pt", "zeroshot": "text_embeddings.pt"}

# values that must be equal in config_used and the current config (paths differ between PCs and are not compared)
SAME_KEYS = [("output_model_id",), ("model", "id"), ("model", "library"), ("model", "backbone"),
             ("model", "normalize"), ("locked", "classes"), ("locked", "data", "patch_sha256"),
             ("locked", "data", "crop_size"), ("locked", "data", "input_size"), ("locked", "data", "resize"),
             ("locked", "filters", "val"), ("locked", "filters", "test")]


# ───────── Find targets ─────────
def _budget_key(b):
    return (b == "all", int(b) if b.isdigit() else 0, b)


def find_targets(runs_root, models=None, budgets=None, skipped=None):
    """[{model, mode, budget, seed, run_dir}]: all chosen_runs of every (model, mode, budget) with a selection.json.
    SKIP cells are left out; if a skipped list is given, the left-out (model, mode, budget) are added to it."""
    out = []
    for model in sorted(os.listdir(runs_root)):
        for mode in MODES:
            if models and (model, mode) not in models:
                continue
            mdir = os.path.join(runs_root, model, mode)
            if not os.path.isdir(mdir):
                continue
            for budget in sorted(os.listdir(mdir), key=_budget_key):
                sd = os.path.join(mdir, budget)
                if (budgets and budget not in budgets) or not os.path.exists(os.path.join(sd, "selection.json")):
                    continue
                if (model, mode, budget) in SKIP:
                    if skipped is not None:
                        skipped.append((model, mode, budget))
                    continue
                _, runs = chosen_run_dirs(sd)
                out += [{"model": model, "mode": mode, "budget": budget, "seed": s, "run_dir": rd} for s, rd in runs]
    return out


def preflight(targets):
    """Before touching test: does every run have the files it needs? Returns the missing ones."""
    missing = []
    for t in targets:
        for name in ["config_used.yaml", "val_predictions.csv", WEIGHTS[t["mode"]]]:
            if not os.path.exists(os.path.join(t["run_dir"], name)):
                missing.append(os.path.join(t["run_dir"], name))
    return missing


# ───────── Settings ─────────
def used_config(run_dir):
    with open(os.path.join(run_dir, "config_used.yaml")) as f:
        return yaml.safe_load(f)


def current_config(used, config_dir=CONFIG_DIR):
    """Read this PC's config again using the config file name in config_used (paths are those of this PC)."""
    name = re.split(r"[\\/]", used["config_path"])[-1]
    path = os.path.join(config_dir, name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found (config_path in config_used.yaml: {used['config_path']})")
    return load_config(path)


def _get(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return KeyError
        d = d[k]
    return d


def setup_diffs(used, now):
    """Items where model, preprocessing or data differ from training. Items absent from config_used (old format) are not compared."""
    keys = list(SAME_KEYS)
    if used["model"]["library"] != "checkpoint":            # for checkpoints, weights is a path that differs between PCs
        keys.append(("model", "weights"))
    diffs = []
    for k in keys:
        a, b = _get(used, k), _get(now, k)
        if a is not KeyError and a != b:
            diffs.append(f"{'.'.join(k)}: training {a} / now {b}")
    norm = used["model"]["normalize"]
    a, b = _get(used, ("locked", "normalize_table", norm)), _get(now, ("locked", "normalize_table", norm))
    if a is not KeyError and a != b:
        diffs.append(f"normalize_table.{norm}: training {a} / now {b}")
    return diffs


# ───────── Prediction ─────────
def agreement(rows, logits, val_pred_path):
    """Share of equal predicted classes between the new val prediction and the saved val_predictions.csv."""
    old = pd.read_csv(val_pred_path, dtype={"patch_id": str})
    cols = sorted((c for c in old.columns if c.startswith("logit_")), key=lambda c: int(c.split("_")[1]))
    old = pd.DataFrame({"patch_id": old["patch_id"], "old": old[cols].to_numpy().argmax(1)})
    new = pd.DataFrame({"patch_id": rows["patch_id"].to_numpy(), "new": np.asarray(logits).argmax(1)})
    m = old.merge(new, on="patch_id")
    if not (len(m) == len(old) == len(new)):
        raise SystemExit(f"{val_pred_path}: val patches differ (saved {len(old)}, now {len(new)}, common {len(m)})")
    return float((m["old"] == m["new"]).mean())


def backbone_for(cfg):
    """Feature-extraction backbone of probe and zero-shot (replaced in tests)."""
    return build_backbone(cfg)[0]


class FeatureBank:
    """val+test features of one (model folder, backbone). Extracted once, when first needed."""

    def __init__(self, workers):
        self.workers, self.key, self.feats = workers, None, None

    def get(self, model, cfg, val, test):
        key = (model, cfg["config_path"], backbone_id(cfg))
        if key != self.key:
            self.key, self.feats = key, None                  # drop the features of the previous model (memory)
            t = time.time()
            self.feats = extract_features(backbone_for(cfg), pd.concat([val, test], ignore_index=True), cfg,
                                          self.workers)
            print(f"[features] {model}: val {len(val)} + test {len(test)} ({time.time() - t:.0f}s)")
        X = lambda rows: torch.stack([self.feats[p] for p in rows["patch_id"]]).float()
        return X(val), X(test)


def head_logits(t, used, Xv, Xt):
    rd = t["run_dir"]
    if t["mode"] == "zeroshot":
        from src.zeroshot import zeroshot_logits
        s = torch.load(os.path.join(rd, "text_embeddings.pt"), map_location="cpu")
        f = lambda X: zeroshot_logits(X, s["text_emb"], s["logit_scale"]).numpy()
    else:
        head = nn.Linear(Xv.shape[1], len(used["locked"]["classes"]))
        head.load_state_dict(torch.load(os.path.join(rd, "head.pt"), map_location="cpu")["head"])
        f = lambda X: head(X).detach().numpy()
    with torch.no_grad():
        return f(Xv), f(Xt)


def model_logits(t, cfg, val, test, workers):
    model, _ = load_run(t["run_dir"])                     # best.pt (pretrained weights are not downloaded again)
    model.to(device())
    run = lambda rows: predict_loader(model, _loader(PatchDataset(rows, cfg), 128, False, 0, workers))
    return run(val), run(test)


# ───────── Record ─────────
def load_manifest(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"runs": {}}


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ───────── CLI ─────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="C6 test predictions (all runs chosen by selection.json)")
    ap.add_argument("--runs_root", help="default: locked.output.root of _base.yaml")
    ap.add_argument("--models", nargs="+", default=[], help="only model:mode (e.g. M2:probe M4:finetune). Default: all")
    ap.add_argument("--budgets", nargs="+", default=[], help="default: all")
    ap.add_argument("--allow-test", dest="allow_test", action="store_true")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", help="only list the targets")
    ap.add_argument("--resume", action="store_true", help="skip runs that already have test predictions")
    ap.add_argument("--min-agree", dest="min_agree", type=float, default=0.99, help="minimum agreement of the val check")
    ap.add_argument("--manifest", help="default: <runs_root>/../results/c6_test_manifest.json")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    if not a.dry_run and not a.allow_test:
        raise SystemExit("test is done only once, in C6. Add --allow-test (use --dry-run to see the targets)")
    if a.runs_root is None:
        with open(os.path.join(REPO, "configs", "_base.yaml")) as f:
            a.runs_root = yaml.safe_load(f)["locked"]["output"]["root"]
    models = {tuple(s.split(":")) for s in a.models}
    skipped = []
    targets = find_targets(a.runs_root, models, set(a.budgets), skipped)
    for c in skipped:
        print(f"left out: {' '.join(c)} - {SKIP[c]}")
    if not targets:
        raise SystemExit(f"no selection.json found under {a.runs_root}")

    done = [t for t in targets if os.path.exists(os.path.join(t["run_dir"], PRED))]
    cells = pd.DataFrame(targets).groupby(["model", "mode", "budget"], sort=False).size()
    print(f"{len(targets)} target runs ({len(cells)} cells), {len(done)} runs already have test predictions")
    for (m, mode, b), n in cells.items():
        print(f"  {m:8s} {mode:9s} {b:>4s}  {n} seeds")
    missing = preflight(targets)
    if missing:
        raise SystemExit(f"some runs lack required files ({len(missing)}, e.g. {missing[:3]})")
    if a.dry_run:
        return targets
    if done and not a.resume:
        raise SystemExit(f"{len(done)} runs already have test predictions (e.g. {done[0]['run_dir']}). "
                         "Test is predicted only once. To continue an interrupted job use --resume")

    manifest_path = a.manifest or os.path.join(os.path.dirname(os.path.abspath(a.runs_root)), "results",
                                               "c6_test_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    man = load_manifest(manifest_path)
    man.setdefault("started", _now())
    man.update(runs_root=a.runs_root, min_agree=a.min_agree)
    bank = FeatureBank(a.workers)
    data = {}                                              # per config file: (cfg, val rows, test rows)
    bb_ids = {}                                            # backbone_id per config file (checkpoint hashed only once)
    todo = [t for t in targets if t not in done]
    for i, t in enumerate(todo, 1):
        rd, t0 = t["run_dir"], time.time()
        used = used_config(rd)
        cfg = current_config(used)
        diffs = setup_diffs(used, cfg)
        if diffs:
            raise SystemExit(f"{rd}: settings differ from training\n  " + "\n  ".join(diffs))
        if cfg["config_path"] not in data:
            table = load_table(cfg)
            data[cfg["config_path"]] = (split_rows(cfg, table, "val"), split_rows(cfg, table, "test"))
            man.setdefault("env", env_info(cfg))
        val, test = data[cfg["config_path"]]
        if cfg["config_path"] not in bb_ids:
            try:
                bb_ids[cfg["config_path"]] = backbone_id(cfg)
            except OSError:                                # prediction continues even if the checkpoint file cannot be read (only the record is None)
                bb_ids[cfg["config_path"]] = None
        if t["mode"] in ("probe", "zeroshot"):
            Xv, Xt = bank.get(t["model"], cfg, val, test)
            lv, lt = head_logits(t, used, Xv, Xt)
        else:
            lv, lt = model_logits(t, cfg, val, test, a.workers)
        agree = agreement(val, lv, os.path.join(rd, "val_predictions.csv"))
        rec = {k: t[k] for k in ("model", "mode", "budget", "seed")} | {
            "val_agree": round(agree, 4), "n_val": len(val), "n_test": len(test),
            "backbone_id": bb_ids[cfg["config_path"]], "when": _now()}
        key = os.path.relpath(rd, a.runs_root)
        if agree < a.min_agree:
            man["runs"][key] = rec | {"status": "gate_failed"}
            save_json(manifest_path, man)
            raise SystemExit(f"{rd}: val check failed (agreement with saved val predictions {agree:.4f} < {a.min_agree}). "
                             "Test was not predicted. Check preprocessing, weights and data paths")
        save_predictions(os.path.join(rd, PRED), test, lt)
        man["runs"][key] = rec | {"status": "done", "seconds": round(time.time() - t0, 1)}
        save_json(manifest_path, man)
        print(f"[{i}/{len(todo)}] {t['model']} {t['mode']} {t['budget']} seed{t['seed']}: "
              f"val check {agree:.4f}, {len(test)} test patches -> {PRED}")
    man["finished"] = _now()
    save_json(manifest_path, man)
    print(f"done: test predictions for {len(todo)} runs, record {manifest_path}")
    print("scores: python -m src.results --split test --allow-test --models ... --budgets ...")
    return targets


if __name__ == "__main__":
    main()
