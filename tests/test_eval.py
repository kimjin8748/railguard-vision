"""Checks for src/eval.py on small synthetic data (run: python -m pytest tests/ or python tests/test_eval.py).

The synthetic patch list uses the same column format as patches_v2.csv:
`label` is the class name and `boxes_in_crop` is `class_id:x0,y0,x1,y1` joined by ';'.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import eval as ev  # noqa: E402


def _box(k: int) -> str:
    return f"{k}:10,10,40,40"


def make_files(tmp: Path, preds, labels, groups, split="val", pure=None, boxes=None, source=None,
               patch_labels=None):
    """labels: class index written to the prediction file. patch_labels: index stored in the patch list
    (defaults to labels). boxes: boxes_in_crop strings (default: one box of the patch class, empty for normal)."""
    n = len(labels)
    pid = [f"p{i}" for i in range(n)]
    logits = np.full((n, 10), -5.0)
    logits[np.arange(n), preds] = 5.0
    pred = pd.DataFrame({"patch_id": pid, "label": labels, **{f"logit_{k}": logits[:, k] for k in range(10)}})
    patch_labels = labels if patch_labels is None else patch_labels
    if boxes is None:
        boxes = ["" if k == ev.NORMAL else _box(k) for k in patch_labels]
    patches = pd.DataFrame({
        "patch_id": pid, "image_path": "x.jpg", "group_id": groups, "split": split,
        "source": source or ["video"] * n, "crop_x": 0, "crop_y": 0, "crop_size": 128,
        "label": [ev.CLASS_NAMES[k] for k in patch_labels], "boxes_in_crop": boxes, "aug_flag": 0,
        "orig_id": pid, "copy": 0, "pure": pure or [1] * n, "occupancy": 0.1,
    })
    pred.to_csv(tmp / "pred.csv", index=False)
    patches.to_csv(tmp / "patches.csv", index=False)
    return tmp / "pred.csv", tmp / "patches.csv"


def test_perfect(tmp_path):
    labels = list(range(10)) * 3
    p, q = make_files(tmp_path, labels, labels, [f"g{i % 6}" for i in range(30)])
    r = ev.evaluate(p, q, n_boot=200)
    m = r["metrics"]
    assert m["accuracy"] == 1 and m["binary_recall"] == 1 and m["false_alarm_rate"] == 0
    assert m["macro_f1_defect9"] == 1 and m["macro_f1_defect8_no_joints"] == 1
    assert r["bootstrap_ci_95"]["macro_f1_defect9"]["low"] == 1


def test_confusion_split(tmp_path):
    # 4 normal (1 false alarm), 6 defects: 2 missed -> normal, 1 wrong defect, 3 right
    labels = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3]
    preds = [0, 0, 0, 6, 0, 1, 0, 3, 3, 3]
    p, q = make_files(tmp_path, preds, labels, ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
    m = ev.evaluate(p, q, n_boot=0)["metrics"]
    cs = m["confusion_split"]
    assert cs["defect_to_normal"] == 2 and cs["normal_to_defect"] == 1
    assert cs["defect_to_other_defect"] == 1 and cs["defect_to_correct_defect"] == 3
    assert abs(m["binary_recall"] - 4 / 6) < 1e-9 and abs(m["false_alarm_rate"] - 1 / 4) < 1e-9
    assert abs(m["defect_class_acc_given_flagged"] - 3 / 4) < 1e-9


def test_joints_variants(tmp_path):
    labels = [1, 2, 4, 4]
    preds = [1, 2, 0, 0]  # Joints always missed
    p, q = make_files(tmp_path, preds, labels, ["a", "b", "c", "d"])
    m = ev.evaluate(p, q, n_boot=0)["metrics"]
    assert m["macro_f1_defect8_no_joints"] == 1.0
    assert m["macro_f1_defect9"] < 1.0


def test_mixed_and_filter(tmp_path):
    labels = [1, 2, 3, 3]
    preds = [1, 6, 9, 7]
    boxes = [_box(1), f"{_box(2)};{_box(6)}", f"{_box(3)};{_box(7)}", f"{_box(3)};{_box(7)}"]
    p, q = make_files(tmp_path, preds, labels, ["a", "b", "c", "d"], pure=[1, 0, 0, 0], boxes=boxes)
    r = ev.evaluate(p, q, n_boot=0)
    assert r["metrics"]["n"] == 1                       # only pure==1 in main set
    # 6 is in crop b (hit), 9 is not in crop c (miss), 7 is in crop d (hit)
    assert r["mixed_patches"]["n"] == 3
    assert abs(r["mixed_patches"]["any_hit_accuracy"] - 2 / 3) < 1e-9


def test_broken_rail_box_is_not_an_answer(tmp_path):
    # a Cracks patch that also overlaps a Broken-rail box (id 0): predicting 0 (normal) is wrong
    p, q = make_files(tmp_path, [0, 2], [2, 2], ["a", "b"], pure=[0, 0],
                      boxes=[f"{_box(2)};{_box(0)}", f"{_box(2)};{_box(0)}"])
    assert ev.evaluate(p, q, n_boot=0)["mixed_patches"]["any_hit_accuracy"] == 0.5


def test_box_parser():
    assert ev.box_classes("2:28,37,42,65;9:13,0,87,47;2:34,0,51,35") == {2, 9}
    assert ev.box_classes("") == set() and ev.box_classes(float("nan")) == set()
    assert ev.box_classes("0:1,2,3,4;5:1,2,3,4") == {5}
    try:
        ev.box_classes("Cracks")
        raise AssertionError("malformed boxes_in_crop should raise")
    except ValueError:
        pass


def test_label_mismatch_is_refused(tmp_path):
    # prediction file says Corrosion (1), patch list says Cracks (2): wrong class order in the writer
    p, q = make_files(tmp_path, [1], [1], ["a"], patch_labels=[2])
    try:
        ev.evaluate(p, q, n_boot=0)
        raise AssertionError("label mismatch should raise")
    except ValueError as e:
        assert "class order" in str(e)


def test_bootstrap_counts_missing_class(tmp_path):
    # 5 groups with normal, Corrosion, Cracks; Joints only in g0 -> about (4/5)^5 = 33% of resamples lack Joints
    labels, groups = [], []
    for g in range(5):
        labels += [0, 1, 2] + ([4] if g == 0 else [])
        groups += [f"g{g}"] * (4 if g == 0 else 3)
    p, q = make_files(tmp_path, labels, labels, groups)
    ci = ev.evaluate(p, q, n_boot=2000)["bootstrap_ci_95"]
    n_absent = ci["_info"]["class_absent_resamples"]["Joints"]
    assert 0.25 < n_absent / 2000 < 0.40
    assert set(ci["_info"]["class_absent_resamples"]) == {"Joints"}   # classes never in the data are not counted
    assert ci["macro_f1_10"]["resamples_missing_class"] == n_absent
    assert ci["macro_f1_defect9"]["resamples_missing_class"] == n_absent
    assert ci["macro_f1_no_joints"]["resamples_missing_class"] == 0
    assert ci["macro_f1_defect8_no_joints"]["resamples_missing_class"] == 0


def test_test_guard(tmp_path):
    labels = [0, 1]
    p, q = make_files(tmp_path, labels, labels, ["a", "b"], split="test")
    try:
        ev.evaluate(p, q, split="test", n_boot=0)
        raise AssertionError("test split should be refused without allow_test")
    except SystemExit:
        pass
    assert ev.evaluate(p, q, split="test", n_boot=0, allow_test=True)["metrics"]["accuracy"] == 1


def test_selection_metric(tmp_path):
    labels = list(range(10))
    p, q = make_files(tmp_path, labels, labels, [f"g{i}" for i in range(10)])
    r = ev.evaluate(p, q, n_boot=0)
    for name in ev.SELECTION_METRICS:
        assert ev.select_metric(r, name) == 1.0
    agg = ev.aggregate_seeds([r, r])
    assert agg["n_seeds"] == 2 and agg["macro_f1_no_joints"]["mean"] == 1.0


if __name__ == "__main__":
    import inspect
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("ok", name)
