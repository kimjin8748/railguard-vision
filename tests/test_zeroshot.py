"""src/zeroshot.py 계산 확인 (CLIP 없이 가짜 인코더로). 실제 CLIP 텍스트 인코더 확인은 RG_CLIP_TEST=1일 때만 (가중치 약 600MB)."""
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
    """프롬프트 문자열 → 고정 벡터."""
    return lambda prompts: torch.stack([table[p] for p in prompts])


def test_class_embeddings_average_of_normalized():
    # 같은 방향이라도 길이가 다른 프롬프트는 정규화 후 평균이라 길이에 영향받지 않아야 함
    table = {"a": torch.tensor([10.0, 0.0]), "b": torch.tensor([0.0, 1.0]), "c": torch.tensor([0.0, 3.0])}
    T = zs.class_embeddings(_fake_encoder(table), [["a", "b"], ["c"]])
    assert T.shape == (2, 2)
    assert torch.allclose(T.norm(dim=1), torch.ones(2))
    s = 2 ** -0.5
    assert torch.allclose(T[0], torch.tensor([s, s]))          # 길이 10과 1이 같은 무게
    assert torch.allclose(T[1], torch.tensor([0.0, 1.0]))


def test_logits_are_scaled_cosine():
    T = torch.eye(3)
    X = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.1, 0.1]])
    lg = zs.zeroshot_logits(X, T, 100.0)
    assert torch.allclose(lg[0], torch.tensor([100.0, 0.0, 0.0]))
    s = 100 * 2 ** -0.5
    assert torch.allclose(lg[1], torch.tensor([0.0, s, s]), atol=1e-4)
    # 이미지 임베딩 길이는 결과에 영향 없음
    assert torch.allclose(zs.zeroshot_logits(X * 7, T, 100.0), lg)


def test_choose_variant_first_on_tie():
    assert zs.choose_variant({"names": 0.3, "descriptions": 0.5, "ensemble": 0.5}) == "descriptions"


def test_classifier_matches_function():
    T = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
    model = zs.ZeroShotClassifier(nn.Identity(), T, 100.0)
    x = torch.randn(4, 8)
    assert torch.allclose(model(x), zs.zeroshot_logits(x, T, 100.0))
    assert "text_emb" in dict(model.named_buffers())           # .to(device)로 같이 옮겨짐


def test_paths_follow_b1_layout():
    cfg = load_config(M5)
    rd = zs.run_dir_for(cfg, "ensemble", "/r")
    assert rd == "/r/M5/zeroshot/none/seed0/prompt_ensemble"
    # selection.json은 B1처럼 seed 폴더의 상위 (예산 폴더)
    assert zs.selection_path(cfg, "/r") == os.path.join(os.path.dirname(os.path.dirname(rd)), "selection.json")
    assert os.path.exists(zs.prompt_file(cfg))
    assert "zeroshot" in cfg["run"]["modes"]


def test_test_split_needs_flag():
    with pytest.raises(SystemExit, match="allow-test"):
        zs.run_test(load_config(M5), None, type("A", (), {"allow_test": False, "smoke": False})())


@pytest.mark.skipif(os.environ.get("RG_CLIP_TEST") != "1", reason="RG_CLIP_TEST=1일 때만 (CLIP 가중치 다운로드)")
def test_real_clip_text_side():
    from src.prompts import load_prompts
    cfg = load_config(M5)
    encode, scale = zs.load_text_encoder(cfg)
    assert abs(scale - 100.0) < 1e-3
    T = zs.class_embeddings(encode, load_prompts(zs.prompt_file(cfg), "ensemble"))
    assert T.shape == (10, cfg["model"]["feature_dim"])
    off = (T @ T.T).fill_diagonal_(-1)
    assert off.max() < 0.99                                    # 두 클래스가 같은 임베딩이 되지 않음


def test_val_then_test_end_to_end(tmp_path, monkeypatch):
    """가짜 이미지 특징·텍스트 인코더로 run_val → selection.json → run_test(1회만)까지."""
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
    assert list(pred.columns) == ["patch_id", "label"] + [f"logit_{i}" for i in range(10)]   # eval.py 형식

    zs.run_test(cfg, None, args)
    assert os.path.exists(os.path.join(rd, "test_predictions.csv"))
    with pytest.raises(SystemExit, match="한 번만"):
        zs.run_test(cfg, None, args)


def test_image_features_extracts_only_that_split(monkeypatch):
    """val 특징은 val 행만 직접 뽑고, B1 특징 캐시(train ∪ val)는 부르지 않는다."""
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
    monkeypatch.setattr(src.train, "feature_cache", lambda *a, **k: pytest.fail("feature_cache를 부르면 안 됨"))
    args = type("A", (), {"smoke": False, "workers": 0})()
    rows, X = zs.image_features({}, table, "val", args)
    assert seen["ids"] == ["p6", "p7", "p8", "p9"] and X.shape == (4, 4)
