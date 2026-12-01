"""src/results.py 확인: 가짜 patch 목록·run 폴더로 eval.py와 같은 값, CI, 짝지은 비교, 경로 재구성."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import eval as ev  # noqa: E402
from src import results as rs  # noqa: E402

CLASSES = ev.CLASS_NAMES


def _patches(tmp_path, n_groups=6, per_group=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            k = int(rng.integers(0, 10))
            rows.append({"patch_id": f"g{g}_{i}", "group_id": f"G{g}", "split": "val",
                         "source": "video" if k not in (4, 5) else "photo", "label": CLASSES[k],
                         "boxes_in_crop": "" if k == 0 else f"{k + 1}:0,0,10,10", "pure": 1, "copy": 0})
    p = tmp_path / "patches.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _write_run(rd, patches_csv, acc, seed):
    """정답을 확률 acc로 맞히는 가짜 예측."""
    os.makedirs(rd, exist_ok=True)
    p = pd.read_csv(patches_csv)
    y = p["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    rng = np.random.default_rng(seed)
    pred = np.where(rng.random(len(y)) < acc, y, rng.integers(0, 10, len(y)))
    logits = np.full((len(y), 10), -1.0)
    logits[np.arange(len(y)), pred] = 1.0
    df = pd.DataFrame({"patch_id": p["patch_id"], "label": y})
    for k in range(10):
        df[f"logit_{k}"] = logits[:, k]
    df.to_csv(os.path.join(rd, "val_predictions.csv"), index=False)


def _model(root, patches_csv, model, budget, seeds, acc, chosen="0.003", lrs=("0.001", "0.003", "0.01")):
    sd = os.path.join(root, model, "probe", budget)
    runs = []
    for s in seeds:
        rd = os.path.join(sd, f"seed{s}", f"lr{chosen}")
        _write_run(rd, patches_csv, acc, seed=100 * s + int(acc * 10))
        runs.append(f"/mnt/g/elsewhere/{model}/probe/{budget}/seed{s}/lr{chosen}")   # 다른 PC 경로
    sel = {"select_by": "val_macro_f1_no_joints", "chosen_lr": float(chosen),
           "mean": {lr: 0.1 for lr in lrs}, "seeds": list(seeds), "chosen_runs": runs}
    with open(os.path.join(sd, "selection.json"), "w") as f:
        json.dump(sel, f)
    return sd


def test_per_seed_matches_eval(tmp_path):
    pc = _patches(tmp_path)
    sd = _model(str(tmp_path / "runs"), pc, "M2", "10", [0, 1, 2], acc=0.6)
    c = rs.evaluate_cell(sd, ev.load_patches(pc))
    assert c["seeds"] == [0, 1, 2]
    for s, ps in zip(c["seeds"], c["per_seed"]):
        ref = ev.evaluate(os.path.join(sd, f"seed{s}", "lr0.003", "val_predictions.csv"), pc, n_boot=0)["metrics"]
        for k in rs.TABLE_METRICS:
            assert ps[k] == pytest.approx(ref[k])


def test_ci_and_identical_compare(tmp_path):
    pc = _patches(tmp_path)
    root = str(tmp_path / "runs")
    sd = _model(root, pc, "M2", "10", [0, 1, 2], acc=0.6)
    patches = ev.load_patches(pc)
    ca = rs.evaluate_cell(sd, patches)
    cb = rs.evaluate_cell(sd, patches)                        # 같은 run → 차이 0
    boot = rs.bootstrap_means({"a": ca, "b": cb}, n_boot=200)
    row = rs.cell_row("a", "M2", "probe", "10", ca, boot["a"])
    assert row["macro_f1_no_joints_ci_low"] <= row["macro_f1_no_joints_mean"] <= row["macro_f1_no_joints_ci_high"]
    cr = rs.compare_row("a", "b", "10", ca, cb, boot["a"], boot["b"])
    assert cr["paired_by_seed"] and cr["diff_mean"] == 0
    assert cr["diff_ci_low"] == cr["diff_ci_high"] == 0


def test_better_model_wins(tmp_path):
    pc = _patches(tmp_path, n_groups=8, per_group=60)
    root = str(tmp_path / "runs")
    patches = ev.load_patches(pc)
    good = rs.evaluate_cell(_model(root, pc, "A", "all", [0, 1, 2], acc=0.9), patches)
    bad = rs.evaluate_cell(_model(root, pc, "B", "all", [0, 1, 2], acc=0.3), patches)
    boot = rs.bootstrap_means({"g": good, "b": bad}, n_boot=300)
    cr = rs.compare_row("A", "B", "all", good, bad, boot["g"], boot["b"])
    assert cr["diff_ci_low"] > 0 and cr["frac_resamples_A_below_B"] == 0 and cr["seeds_A_below_B"] == "0/3"


def test_lr_edge():
    assert rs.lr_at_edge({"chosen_lr": 0.01, "mean": {"0.001": 0, "0.003": 0, "0.01": 0}}) == "high"
    assert rs.lr_at_edge({"chosen_lr": 0.001, "mean": {"0.001": 0, "0.003": 0, "0.01": 0}}) == "low"
    assert rs.lr_at_edge({"chosen_lr": 0.003, "mean": {"0.001": 0, "0.003": 0, "0.01": 0}}) == ""
    assert rs.lr_at_edge({"chosen_lr": None, "mean": {"names": 0}}) == ""


def test_missing_predictions_hint(tmp_path):
    pc = _patches(tmp_path)
    sd = _model(str(tmp_path / "runs"), pc, "M2", "all", [0], acc=0.5)
    os.remove(os.path.join(sd, "seed0", "lr0.003", "val_predictions.csv"))
    with pytest.raises(FileNotFoundError, match="src.predict"):
        rs.evaluate_cell(sd, ev.load_patches(pc))


def test_main_writes_outputs(tmp_path, monkeypatch):
    import src.config
    pc = _patches(tmp_path)
    root = str(tmp_path / "runs")
    for b in ["5", "all"]:
        _model(root, pc, "M2", b, [0, 1], acc=0.6)
        _model(root, pc, "M3b", b, [0, 1], acc=0.5, chosen="0.01")
    monkeypatch.setattr(src.config, "check_sha", lambda *a, **k: None)
    out = str(tmp_path / "res" / "val")
    rows, comp = rs.main(["--models", "M2:probe", "M3b:probe", "--budgets", "5", "all", "10",
                          "--compare", "M3b:probe-M2:probe", "--runs_root", root, "--patches", str(pc),
                          "--bootstrap", "100", "--out", out])
    assert len(rows) == 4 and len(comp) == 2                  # 10-shot은 selection.json이 없어 건너뜀
    t = pd.read_csv(out + "_table.csv")
    assert set(t["lr_at_edge"].fillna("")) == {"", "high"}
    assert os.path.exists(out + "_compare.csv") and os.path.exists(out + ".json")
