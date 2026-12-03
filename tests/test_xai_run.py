"""xai_run의 이어 쓰기 정리(clean_csv) 확인. Colab이 끊겨 CSV 끝이 잘린 경우를 흉내 낸다."""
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
    # 정상 파일: 그대로, 끝난 id 모두
    p = _write(head + _row("a") + "\n" + _row("b") + "\n")
    assert clean_csv(p) == {"a", "b"}
    # 마지막 줄이 개행 없이 잘림(열은 다 있어도 값이 잘렸을 수 있음) → 버림
    p = _write(head + _row("a") + "\n" + _row("b"))
    assert clean_csv(p) == {"a"}
    assert open(p, encoding="utf-8").read() == head + _row("a") + "\n"   # 정상 행만으로 다시 쓰고 개행으로 끝남
    # 줄 중간에서 잘림(열 수 부족)·가운데 빈 칸 → 버림
    p = _write(head + _row("a") + "\n" + "b,Cracks,0.1,Cra" + "\n" + _row("c").replace("0.9", "") + "\n" + _row("d") + "\n")
    assert clean_csv(p) == {"a", "d"}
    # 헤더만 있음 → 비어 있음, 파일은 유지(새로 쓰면 헤더 중복이 없어야 함)
    p = _write(head)
    assert clean_csv(p) == set() and os.path.exists(p)
    # 헤더 줄이 잘림 → 파일 삭제, 처음부터
    p = _write(head[:20])
    assert clean_csv(p) == set() and not os.path.exists(p)
    # 열이 다른 옛 파일 → 멈춤
    p = _write("patch_id,label,gap\na,Cracks,0.1\n")
    with pytest.raises(SystemExit):
        clean_csv(p)


def test_test_split(monkeypatch, tmp_path):
    """--split test: 점검 관문은 val 행, 같은 run의 test summary가 있으면 거부."""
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
    # 빈 tag: 접두어가 비지 않아야 함 (val summary만 있으면 거부하지 않고 점검 관문까지 간다)
    (tmp_path / f"M2-probe-all-seed0-lr{xr.lr_str(0.01)}-val-x_summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="gate"):
        xr.main(argv[:-1] + [""])
    (tmp_path / f"M2-probe-all-seed0-lr{xr.lr_str(0.01)}-test-other_summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="한 번만"):
        xr.main(argv)


if __name__ == "__main__":
    test_clean_csv()
    print("ok")
