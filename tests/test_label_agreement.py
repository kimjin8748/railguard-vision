"""Tests of the C8 summary (src/label_agreement.py) on a small review sheet that can be counted by hand."""
import json

import pandas as pd
import pytest

from src import label_agreement as la


def _write(tmp_path, sample, b, c):
    cols = ["review_id", "patch_id", "judgement", "seen_class", "memo"]
    pd.DataFrame(sample, columns=["review_id", "patch_id", "label"]).to_csv(tmp_path / "sample_v1.csv", index=False)
    pd.DataFrame(b, columns=cols).to_csv(tmp_path / "label_review_B.csv", index=False)
    pd.DataFrame(c, columns=cols).to_csv(tmp_path / "label_review_C.csv", index=False)


SAMPLE = [("r001", "p1", "Cracks"), ("r002", "p2", "Cracks"), ("r003", "p3", "Squats"),
          ("r004", "p4", "Squats"), ("r005", "p5", "normal"), ("r006", "p6", "normal")]
B = [("r001", "p1", "agree", "", ""), ("r002", "p2", "disagree", "Spalling", ""),
     ("r003", "p3", "agree", "", ""), ("r004", "p4", "unsure", "", ""),
     ("r005", "p5", "agree", "", ""), ("r006", "p6", "disagree", "other", "")]
C = [("r001", "p1", "agree", "", ""), ("r002", "p2", "disagree", "Flakings", ""),   # both disagree but see different things
     ("r003", "p3", "agree", "", ""), ("r004", "p4", "agree", "", ""),
     ("r005", "p5", "agree", "", ""), ("r006", "p6", "disagree", "other", "")]


def test_counts_by_hand(tmp_path):
    _write(tmp_path, SAMPLE, B, C)
    la.main(["--dir", str(tmp_path), "--out", str(tmp_path / "out" / "ag")])
    r = json.load(open(tmp_path / "out" / "ag.json"))
    # same category: r001, r003, r005, r006 -> 4/6. r002 differs in seen_class, r004 is unsure vs agree
    assert r["all"]["agreement"] == round(4 / 6, 3)
    assert r["all"]["n_both_sure"] == 5 and r["all"]["agreement_both_sure"] == round(4 / 5, 3)
    # the 5 surface defects (4 Cracks/Squats patches): r001, r003 -> 2/4
    assert r["surface5"]["n"] == 4 and r["surface5"]["agreement"] == 0.5
    assert r["surface5"]["below_threshold"] is True
    assert r["per_class"]["normal"]["agreement"] == 1.0


def test_surface_confusion_uses_seen_class(tmp_path):
    _write(tmp_path, SAMPLE, B, C)
    la.main(["--dir", str(tmp_path), "--out", str(tmp_path / "ag")])
    conf = pd.read_csv(tmp_path / "ag_surface_confusion.csv", index_col=0)
    assert conf.loc["Spalling", "Flakings"] == 1      # r002: B says Spalling, C sees Flakings
    assert conf.loc["unsure", "Squats"] == 1          # r004: B cannot tell, C agrees (label Squats)
    assert "normal" not in conf.index                 # surface-defect patches only


def test_kappa_perfect_and_degenerate():
    assert la._kappa(["agree", "unsure"], ["agree", "unsure"]) == 1.0
    assert la._kappa(["agree", "agree"], ["agree", "agree"]) is None


def test_both_unsure_counted(tmp_path):
    c = list(C)
    c[3] = ("r004", "p4", "unsure", "", "")   # r004: both unsure -> counted as agreement
    _write(tmp_path, SAMPLE, B, c)
    la.main(["--dir", str(tmp_path), "--out", str(tmp_path / "ag")])
    r = json.load(open(tmp_path / "ag.json"))
    assert r["all"]["n_both_unsure"] == 1 and r["all"]["agreement"] == round(5 / 6, 3)


def test_patch_id_mismatch_stops(tmp_path):
    b = list(B)
    b[0] = ("r001", "p999", "agree", "", "")   # as if judged on another sample
    _write(tmp_path, SAMPLE, b, C)
    with pytest.raises(SystemExit, match="patch_id"):
        la.main(["--dir", str(tmp_path), "--out", str(tmp_path / "ag")])


def test_mismatched_files_stop(tmp_path):
    _write(tmp_path, SAMPLE, B[:-1], C)   # B judged one patch fewer
    with pytest.raises(SystemExit):
        la.main(["--dir", str(tmp_path), "--out", str(tmp_path / "ag")])
