"""Checks of src/camera_source.py: hand-computed pull, recall and reweighted values, seed sign rule, target cells, test refusal, C6 manifest check."""
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import camera_source as cs  # noqa: E402


def _df():
    """normal: 2 still (1 as Joints=4), 2 video (all correct). Cracks=2: 6 still (3 correct, 3 as MF=5),
    4 video (all correct). Video is reweighted to normal:Cracks = 2:6."""
    rows = [(0, True, 0), (0, True, 4), (0, False, 0), (0, False, 0)]
    rows += [(2, True, 2)] * 3 + [(2, True, 5)] * 3 + [(2, False, 2)] * 4
    d = pd.DataFrame(rows, columns=["patch_label", "still", "pred"])
    d["group_id"] = ["a" if s else "b" for s in d["still"]]
    return d


def test_pooled_values_by_hand():
    row, per_class, fa, groups = cs.analyse([_df(), _df()], [0, 2])
    assert row["pull_still"] == pytest.approx(0.25 * 0.5 + 0.75 * 0.5)
    assert row["pull_video"] == 0
    assert row["recall_still"] == pytest.approx(0.25 * 0.5 + 0.75 * 0.5)
    assert row["recall_video"] == 1
    assert (row["pull_sign"], row["recall_sign"]) == ("higher", "lower")
    assert set(per_class["n_still"]) == {2, 6} and not per_class["interpret_alone"].any()
    assert fa[0]["false_alarm"] == 0.5 and fa[0]["into"] == "Joints 100%"
    assert groups == [{"group_id": "a", "n": 8, "pull": 0.5}]


def test_sign_needs_every_seed():
    assert cs.sign([0.1, 0.2]) == "higher"
    assert cs.sign([-0.1, -0.2]) == "lower"
    assert cs.sign([0.1, -0.2]) == "-"
    assert cs.sign([0.1, 0.0]) == "-"
    assert cs.sign([0.1]) == "n/a"
    assert cs.analyse([_df()], [0, 2])[0]["pull_sign"] == "n/a"


def test_targets_are_preregistered():
    assert len(cs.TARGETS) == 11 and not any(m == "M2-ViT" for m, _, _ in cs.TARGETS)


def test_unknown_source_rejected():
    p = pd.DataFrame({"split": ["val"], "pure": [1], "copy": [0], "source": ["drone"]})
    with pytest.raises(ValueError):
        cs.eval_set(p, "val")


def test_test_split_needs_flag(tmp_path):
    with pytest.raises(SystemExit):
        cs.main(["--split", "test", "--out", str(tmp_path / "x")])


def test_manifest_needs_every_run_done(tmp_path):
    root, status = tmp_path / "runs", {}
    for model, mode, budget in cs.TARGETS:
        sd = root / model / mode / budget
        sd.mkdir(parents=True)
        (sd / "selection.json").write_text(json.dumps({"chosen_runs": ["/other/pc/seed0/lr0.001"]}))
        status[f"{model}/{mode}/{budget}/seed0/lr0.001"] = {"status": "done"}
    man = tmp_path / "man.json"
    with pytest.raises(SystemExit):
        cs.check_manifest(str(man), str(root))                       # file missing
    man.write_text(json.dumps({"runs": status}))
    cs.check_manifest(str(man), str(root))
    status["M5/zeroshot/none/seed0/lr0.001"] = {"status": "gate_failed"}
    man.write_text(json.dumps({"runs": status}))
    with pytest.raises(SystemExit, match="gate_failed"):
        cs.check_manifest(str(man), str(root))
