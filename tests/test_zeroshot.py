"""Checks of the computation in src/zeroshot.py (fake encoder, no CLIP). The real CLIP text encoder is tested only with RG_CLIP_TEST=1 (about 600 MB of weights)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch.nn as nn  # noqa: E402

from src import zeroshot as zs  # noqa: E402
from src.config import load_config  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
M5 = os.path.join(REPO, "configs", "examples", "M5.yaml")


def _fake_encoder(table):
    """Prompt string -> fixed vector."""
    return lambda prompts: torch.stack([table[p] for p in prompts])


def test_class_embeddings_average_of_normalized():
    # prompts with the same direction but different length must not matter, since they are normalised before averaging
    table = {"a": torch.tensor([10.0, 0.0]), "b": torch.tensor([0.0, 1.0]), "c": torch.tensor([0.0, 3.0])}
    T = zs.class_embeddings(_fake_encoder(table), [["a", "b"], ["c"]])
    assert T.shape == (2, 2)
    assert torch.allclose(T.norm(dim=1), torch.ones(2))
    s = 2 ** -0.5
    assert torch.allclose(T[0], torch.tensor([s, s]))          # lengths 10 and 1 get the same weight
    assert torch.allclose(T[1], torch.tensor([0.0, 1.0]))


def test_logits_are_scaled_cosine():
    T = torch.eye(3)
    X = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.1, 0.1]])
    lg = zs.zeroshot_logits(X, T, 100.0)
    assert torch.allclose(lg[0], torch.tensor([100.0, 0.0, 0.0]))
    s = 100 * 2 ** -0.5
    assert torch.allclose(lg[1], torch.tensor([0.0, s, s]), atol=1e-4)
    # the length of the image embedding does not change the result
    assert torch.allclose(zs.zeroshot_logits(X * 7, T, 100.0), lg)


def test_choose_variant_first_on_tie():
    assert zs.choose_variant({"names": 0.3, "descriptions": 0.5, "ensemble": 0.5}) == "descriptions"


def test_classifier_matches_function():
    T = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
    model = zs.ZeroShotClassifier(nn.Identity(), T, 100.0)
    x = torch.randn(4, 8)
    assert torch.allclose(model(x), zs.zeroshot_logits(x, T, 100.0))
    assert "text_emb" in dict(model.named_buffers())           # moves along with .to(device)


def test_paths_follow_b1_layout():
    cfg = load_config(M5)
    rd = zs.run_dir_for(cfg, "ensemble", "/r")
    assert rd == "/r/M5/zeroshot/none/seed0/prompt_ensemble"
    # selection.json sits above the seed folder (budget folder), as in B1
    assert zs.selection_path(cfg, "/r") == os.path.join(os.path.dirname(os.path.dirname(rd)), "selection.json")
    assert os.path.exists(zs.prompt_file(cfg))
    assert "zeroshot" in cfg["run"]["modes"]


def test_test_split_needs_flag():
    with pytest.raises(SystemExit, match="allow-test"):
        zs.run_test(load_config(M5), None, type("A", (), {"allow_test": False, "smoke": False})())


@pytest.mark.skipif(os.environ.get("RG_CLIP_TEST") != "1", reason="only with RG_CLIP_TEST=1 (downloads CLIP weights)")
def test_real_clip_text_side():
    from src.prompts import load_prompts
    cfg = load_config(M5)
    encode, scale = zs.load_text_encoder(cfg)
    assert abs(scale - 100.0) < 1e-3
    T = zs.class_embeddings(encode, load_prompts(zs.prompt_file(cfg), "ensemble"))
    assert T.shape == (10, cfg["model"]["feature_dim"])
    off = (T @ T.T).fill_diagonal_(-1)
    assert off.max() < 0.99                                    # two classes do not get the same embedding


def test_val_then_test_end_to_end(tmp_path, monkeypatch):
    """From run_val to selection.json to run_test (once only) with fake image features and text encoder."""
    import json
    import pandas as pd
    cfg = load_config(M5)
    g = torch.Generator().manual_seed(0)
    rows = pd.DataFrame({"patch_id": [f"p{i}" for i in range(30)], "y": [i % 10 for i in range(30)]})
    X = torch.randn(30, 512, generator=g)

    def fake_encoder(prompts):
        return torch.stack([torch.randn(512, generator=torch.Generator().manual_seed(hash(p) % 2**31)) for p in prompts])

    monkeypatch.setattr(zs, "SMOKE_ROOT", str(tmp_path))
    monkeypatch.setattr(zs, "image_features", lambda cfg, table, split, args: (rows, X))
    monkeypatch.setattr(zs, "load_text_encoder", lambda cfg: (fake_encoder, 100.0))
    args = type("A", (), {"smoke": True, "workers": 0, "allow_test": True})()

    zs.run_val(cfg, None, args)
    sel = json.load(open(zs.selection_path(cfg, str(tmp_path))))
    assert set(sel["mean"]) == {"names", "descriptions", "ensemble"}
    assert sel["chosen_variant"] == zs.choose_variant(sel["mean"])
    rd = sel["chosen_runs"][0]
    for f in ["config_used.yaml", "val_predictions.csv", "result.json", "text_embeddings.pt"]:
        assert os.path.exists(os.path.join(rd, f)), f
    pred = pd.read_csv(os.path.join(rd, "val_predictions.csv"))
    assert list(pred.columns) == ["patch_id", "label"] + [f"logit_{i}" for i in range(10)]   # eval.py format

    zs.run_test(cfg, None, args)
    assert os.path.exists(os.path.join(rd, "test_predictions.csv"))
    with pytest.raises(SystemExit, match="only once"):
        zs.run_test(cfg, None, args)


def test_image_features_extracts_only_that_split(monkeypatch):
    """val features are extracted for val rows only; the B1 feature cache (train ∪ val) is not called."""
    import pandas as pd
    import src.train
    table = pd.DataFrame({"patch_id": [f"p{i}" for i in range(10)],
                          "split": ["train"] * 6 + ["val"] * 4, "y": [0] * 10})
    seen = {}

    def fake_extract(backbone, rows, cfg, workers):
        seen["ids"] = list(rows["patch_id"])
        return {p: torch.ones(4) for p in rows["patch_id"]}

    monkeypatch.setattr(zs, "split_rows", lambda cfg, t, s: t[t["split"] == s].reset_index(drop=True))
    monkeypatch.setattr(zs, "build_backbone", lambda cfg: (nn.Identity(), 4))
    monkeypatch.setattr(zs, "extract_features", fake_extract)
    monkeypatch.setattr(src.train, "feature_cache", lambda *a, **k: pytest.fail("feature_cache must not be called"))
    args = type("A", (), {"smoke": False, "workers": 0})()
    rows, X = zs.image_features({}, table, "val", args)
    assert seen["ids"] == ["p6", "p7", "p8", "p9"] and X.shape == (4, 4)
