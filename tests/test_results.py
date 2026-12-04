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


def _patches(tmp_path, n_groups=6, per_group=30, seed=0, split="val"):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            k = int(rng.integers(0, 10))
            rows.append({"patch_id": f"g{g}_{i}", "group_id": f"G{g}", "split": split,
                         "source": "video" if k not in (4, 5) else "photo", "label": CLASSES[k],
                         "boxes_in_crop": "" if k == 0 else f"{k + 1}:0,0,10,10", "pure": 1, "copy": 0})
    p = tmp_path / "patches.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _write_run(rd, patches_csv, acc, seed, split="val"):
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
    df.to_csv(os.path.join(rd, f"{split}_predictions.csv"), index=False)


def _model(root, patches_csv, model, budget, seeds, acc, chosen="0.003", lrs=("0.001", "0.003", "0.01"), split="val"):
    sd = os.path.join(root, model, "probe", budget)
    runs = []
    for s in seeds:
        rd = os.path.join(sd, f"seed{s}", f"lr{chosen}")
        _write_run(rd, patches_csv, acc, seed=100 * s + int(acc * 10), split=split)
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


def test_test_split_needs_allow_test(tmp_path):
    with pytest.raises(SystemExit, match="allow-test"):
        rs.main(["--models", "M2:probe", "--budgets", "all", "--split", "test", "--patches", "x"])
    with pytest.raises(SystemExit, match="val로만"):
        rs.main(["--merge-decision", "--split", "test", "--allow-test", "--patches", "x"])


def test_test_split_reads_test_predictions(tmp_path, monkeypatch):
    import src.config
    pc = _patches(tmp_path, split="test")
    root = str(tmp_path / "runs")
    _model(root, pc, "M2", "all", [0, 1, 2], acc=0.6, split="test")
    _model(root, pc, "M4", "all", [0, 1, 2], acc=0.7, split="test")
    monkeypatch.setattr(src.config, "check_sha", lambda *a, **k: None)
    out = str(tmp_path / "res" / "test")
    rows, comp = rs.main(["--models", "M2:probe", "M4:probe", "--budgets", "all", "--compare", "M4:probe-M2:probe",
                          "--split", "test", "--allow-test", "--runs_root", root, "--patches", str(pc),
                          "--bootstrap", "100", "--out", out])
    assert len(rows) == 2 and len(comp) == 1
    ref = ev.evaluate(os.path.join(root, "M2", "probe", "all", "seed0", "lr0.003", "test_predictions.csv"), pc,
                      split="test", n_boot=0, allow_test=True)["metrics"]
    m2 = next(r for r in rows if r["model"] == "M2")
    assert m2["macro_f1_no_joints_per_seed"].startswith(f"0:{ref['macro_f1_no_joints']:.4f}")
    assert json.load(open(out + ".json"))["meta"]["split"] == "test"
    # test 행을 val로 읽으면 거부
    with pytest.raises(ValueError, match="val이 아닌 split"):
        rs.load_main(os.path.join(root, "M2", "probe", "all", "seed0", "lr0.003", "test_predictions.csv"),
                     ev.load_patches(pc))


def _cm(pairs):
    cm = np.zeros((10, 10), dtype=int)
    for (i, j), n in pairs.items():
        cm[i, j] = n
    return cm


def test_merge_stats_by_hand():
    # Cracks(2) 10장: 정답 4, Flakings(3)로 4, normal로 2 / Squats(8) 10장: 정답 6, Spalling(7)로 1, Corrosion(1)로 3
    cm = _cm({(2, 2): 4, (2, 3): 4, (2, 0): 2, (8, 8): 6, (8, 7): 1, (8, 1): 3, (1, 1): 5})
    s = rs.merge_stats(cm)
    assert s["recall"] == {"Cracks": 0.4, "Squats": 0.6}       # support 0인 S 클래스는 평균에서 빠짐
    assert s["R_S"] == pytest.approx(0.5)
    assert s["wrong"] == 10 and s["within_surface"] == 5 and s["to_normal"] == 2
    assert s["P_in"] == pytest.approx(0.5)


def test_merge_decision_needs_both_models(monkeypatch):
    merge_cm = _cm({(2, 2): 2, (2, 3): 8, (3, 3): 2, (3, 2): 8})        # R_S 0.2, P_in 1.0 → 조건 충족
    keep_cm = _cm({(2, 2): 2, (2, 0): 8, (3, 3): 2, (3, 0): 8})         # R_S 0.2, P_in 0.0 → 불충족
    cells = {"M2": [merge_cm] * 3, "M4": [merge_cm] * 3}
    monkeypatch.setattr(rs, "evaluate_cell", lambda sd, p: {"cms": cells[sd.split(os.sep)[-3]], "seeds": [0, 1, 2],
                                                             "selection": {"chosen_lr": 0.001}})
    assert rs.merge_decision("/r", None)["decision"] == "b_merge_surface"
    cells["M4"] = [keep_cm] * 3
    d = rs.merge_decision("/r", None)
    assert d["decision"] == "a_keep_9"
    assert d["models"]["M2:probe:all"]["both"] and not d["models"]["M4:probe:all"]["both"]


def test_merge_decision_pooled_can_differ(monkeypatch):
    # seed 0·1: 오답 1개가 표면결함끼리 → P_in 1.0 / seed 2: 오답 10개가 전부 normal로 → P_in 0.0
    # seed별 평균 P_in 0.667(충족), 합산 P_in 2/12 = 0.167(불충족). R_S는 둘 다 0
    a = _cm({(2, 3): 1})
    b = _cm({(2, 0): 10})
    monkeypatch.setattr(rs, "evaluate_cell", lambda sd, p: {"cms": [a, a, b], "seeds": [0, 1, 2],
                                                             "selection": {"chosen_lr": 0.001}})
    d = rs.merge_decision("/r", None)
    m = d["models"]["M2:probe:all"]
    assert abs(m["P_in"] - 2 / 3) < 1e-9 and abs(m["pooled"]["P_in"] - 2 / 12) < 1e-9
    assert d["decision"] == "b_merge_surface" and d["decision_pooled"] == "a_keep_9"
    assert d["methods_agree"] is False


def test_merge_decision_cli(tmp_path, monkeypatch):
    import src.config
    pc = _patches(tmp_path)
    root = str(tmp_path / "runs")
    _model(root, pc, "M2", "all", [0, 1, 2], acc=0.6)
    _model(root, pc, "M4", "all", [0, 1, 2], acc=0.7)
    monkeypatch.setattr(src.config, "check_sha", lambda *a, **k: None)
    out = str(tmp_path / "res" / "merge")
    d = rs.main(["--merge-decision", "--runs_root", root, "--patches", str(pc), "--out", out])
    assert d["decision"] in ("a_keep_9", "b_merge_surface") and set(d["models"]) == {"M2:probe:all", "M4:probe:all"}
    assert os.path.exists(out + ".json")


# ───────── 6종 부록 (--merge-surface) ─────────
def test_merge_cm_equals_surface_logit_max():
    """표면결함 5개 logit의 최댓값을 한 클래스로 쓴 예측 = 10×10 혼동행렬의 S 행·열 합치기."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 500)
    logits = rng.normal(size=(500, 10))
    cm10 = ev.confusion(y, logits.argmax(1))
    other = [k for k in range(10) if k not in rs.SURFACE]
    merged_logits = np.empty((500, 6))
    for k in other:
        merged_logits[:, rs.TO_MERGED[k]] = logits[:, k]
    merged_logits[:, 2] = logits[:, rs.SURFACE].max(1)
    direct = np.zeros((6, 6), dtype=int)
    np.add.at(direct, (rs.TO_MERGED[y], merged_logits.argmax(1)), 1)
    assert (rs.merge_cm(cm10) == direct).all()
    assert rs.merge_cm(cm10).sum() == 500


def test_merged_metrics_by_hand():
    # Cracks 10장이 전부 Flakings로 → 9종에서는 Cracks·Flakings F1 0, 6종에서는 Surface-defect 정답
    # Joints 2장은 Missing-fastener로 (Missing-fastener는 정답 patch가 없어 평균에서 빠짐)
    cm = _cm({(2, 3): 10, (0, 0): 5, (1, 1): 5, (4, 5): 2})
    m = rs.merged_metrics(cm)
    assert m["surface_recall"] == 1.0
    assert m["macro_f1_no_joints"] == pytest.approx(1.0)            # normal·Corrosion·Surface 모두 1 (나머지는 없음)
    assert m["macro_f1_6"] == pytest.approx(0.75)                   # Joints F1 0 포함 4종 평균
    assert ev.core_metrics(cm)["macro_f1_no_joints"] < 1.0
    assert m["binary_recall"] == ev.core_metrics(cm)["binary_recall"]


def test_main_merge_surface(tmp_path, monkeypatch):
    import src.config
    pc = _patches(tmp_path)
    root = str(tmp_path / "runs")
    _model(root, pc, "M2", "all", [0, 1, 2], acc=0.6)
    _model(root, pc, "M4", "all", [0, 1, 2], acc=0.7)
    monkeypatch.setattr(src.config, "check_sha", lambda *a, **k: None)
    out = str(tmp_path / "res" / "val_merged6")
    rows, comp = rs.main(["--merge-surface", "--models", "M2:probe", "M4:probe", "--budgets", "all",
                          "--compare", "M4:probe-M2:probe", "--runs_root", root, "--patches", str(pc),
                          "--bootstrap", "100", "--out", out])
    assert len(rows) == 2 and len(comp) == 1
    df = rs.load_main(os.path.join(root, "M2", "probe", "all", "seed0", "lr0.003", "val_predictions.csv"),
                      ev.load_patches(pc))
    ref = rs.merged_metrics(ev.confusion(df["label"].to_numpy(), df["pred"].to_numpy()))
    m2 = next(r for r in rows if r["model"] == "M2")
    assert m2["macro_f1_no_joints_per_seed"].startswith(f"0:{ref['macro_f1_no_joints']:.4f}")
    assert "macro_f1_6_mean" in m2 and "macro_f1_10_mean" not in m2
    meta = json.load(open(out + ".json"))["meta"]
    assert meta["merged_surface"] is True and meta["classes"][2] == "Surface-defect"
    with pytest.raises(SystemExit):
        rs.main(["--merge-surface", "--merge-decision", "--patches", str(pc)])
