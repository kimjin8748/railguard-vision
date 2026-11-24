"""Checks for src/prompts.py and configs/prompts/clip_v1.yaml (run: python -m pytest tests/ or python tests/test_prompts.py)."""
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import prompts as pr  # noqa: E402

CLIP_V1 = REPO / "configs" / "prompts" / "clip_v1.yaml"


def test_clip_v1_is_valid():
    spec = pr.load_spec(CLIP_V1)
    assert spec["classes"] == pr._locked()["classes"]


def test_variants_shape():
    names = pr.load_prompts(CLIP_V1, "names")
    desc = pr.load_prompts(CLIP_V1, "descriptions")
    ens = pr.load_prompts(CLIP_V1, "ensemble")
    assert len(names) == len(desc) == len(ens) == 10
    for a, b, c in zip(names, desc, ens):
        assert c == a + b                      # ensemble = names part + descriptions part
    assert all("{}" not in p for plist in ens for p in plist)


def _broken_copy(tmp_path, edit):
    spec = yaml.safe_load(CLIP_V1.read_text())
    edit(spec)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(spec, allow_unicode=True))
    return path


def _raises(path, fragment):
    try:
        pr.load_spec(path)
    except ValueError as e:
        assert fragment in str(e), str(e)
        return
    raise AssertionError(f"expected ValueError containing {fragment!r}")


def test_wrong_class_order_is_refused(tmp_path):
    def swap(s):
        s["classes"][1], s["classes"][2] = s["classes"][2], s["classes"][1]
    _raises(_broken_copy(tmp_path, swap), "locked.classes")


def test_variant_count_matches_lr_candidates(tmp_path):
    def add(s):
        s["variants"]["extra"] = ["descriptions"]
    _raises(_broken_copy(tmp_path, add), "n_lr_candidates")


def test_empty_descriptions_refused(tmp_path):
    def empty(s):
        s["prompts"]["Squats"]["descriptions"] = []
    _raises(_broken_copy(tmp_path, empty), "Squats")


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
