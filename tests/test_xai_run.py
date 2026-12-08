"""Check of the resume clean-up in xai_run (clean_csv). Imitates a CSV whose end was cut by a Colab disconnect."""
import os
import sys
import tempfile

import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import src.xai_run as xr  # noqa: E402
from src.xai_run import COLS, clean_csv  # noqa: E402


def _row(pid):
    return ",".join([pid, "Cracks", "0.1", "Cracks", "0.9", "True", "0.1", "0.2", "0.1", "0.0", "0.3", "0.3", "1.05"])


def _write(text):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.csv")
    open(p, "w", encoding="utf-8", newline="").write(text)
    return p


def test_clean_csv():
    head = ",".join(COLS) + "\n"
    # intact file: unchanged, all ids done
    p = _write(head + _row("a") + "\n" + _row("b") + "\n")
    assert clean_csv(p) == {"a", "b"}
    # last line cut without a newline (all columns present, but a value may be cut) -> dropped
    p = _write(head + _row("a") + "\n" + _row("b"))
    assert clean_csv(p) == {"a"}
    assert open(p, encoding="utf-8").read() == head + _row("a") + "\n"   # rewritten with intact rows only, ending in a newline
    # cut mid-line (missing columns) or empty field in the middle -> dropped
    p = _write(head + _row("a") + "\n" + "b,Cracks,0.1,Cra" + "\n" + _row("c").replace("0.9", "") + "\n" + _row("d") + "\n")
    assert clean_csv(p) == {"a", "d"}
    # header only -> empty, file kept (appending must not duplicate the header)
    p = _write(head)
    assert clean_csv(p) == set() and os.path.exists(p)
    # header line cut -> file deleted, start over
    p = _write(head[:20])
    assert clean_csv(p) == set() and not os.path.exists(p)
    # old file with other columns -> stop
    p = _write("patch_id,label,gap\na,Cracks,0.1\n")
    with pytest.raises(SystemExit):
        clean_csv(p)


def test_test_split(monkeypatch, tmp_path):
    """--split test: the check gate uses val rows; refused if a test summary of the same run exists."""
    cfg = {"output_model_id": "M2", "mode": "probe", "budget": "all", "seed": 0, "lr": 0.01}
    seen = []

    def gate(model, rows, *a):
        seen.append(rows)
        raise SystemExit("gate")

    monkeypatch.setattr(xr, "load_run", lambda d: (xr.nn.Linear(1, 1), cfg))
    monkeypatch.setattr(xr, "pick_rows", lambda c, split, n: ([split], []))
    monkeypatch.setattr(xr, "sanity_gate", gate)
    argv = ["--run_dir", "r", "--split", "test", "--allow_test", "--out", str(tmp_path), "--tag", "c6"]
    with pytest.raises(SystemExit, match="gate"):
        xr.main(argv)
    assert seen == [["val"]]
    # empty tag: the prefix must not be empty (with only a val summary it is not refused and goes on to the gate)
    (tmp_path / f"M2-probe-all-seed0-lr{xr.lr_str(0.01)}-val-x_summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="gate"):
        xr.main(argv[:-1] + [""])
    (tmp_path / f"M2-probe-all-seed0-lr{xr.lr_str(0.01)}-test-other_summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="only once"):
        xr.main(argv)


if __name__ == "__main__":
    test_clean_csv()
    print("ok")
