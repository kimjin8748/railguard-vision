"""Checks of src/c6_test.py with small fake images, patch list and run folders (M1 SmallCNN, no download):
test prediction, refusal if present and --resume, val check gate, settings mismatch, missing files."""
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image  # noqa: E402

from src import c6_test as c6  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import PatchDataset, load_table, split_rows  # noqa: E402
from src.models import SmallCNN, build_classifier  # noqa: E402
from src.train import _loader, extract_features, predict_loader, save_predictions  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
M1 = os.path.abspath(os.path.join(REPO, "configs", "examples", "M1.yaml"))


def _data(tmp_path):
    """From 2 images (val, test), 2 groups x 4 patches of 128 px per split."""
    rng = np.random.default_rng(0)
    img = tmp_path / "imgs"
    img.mkdir()
    rows = []
    for split in ["train", "val", "test"]:
        Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)).save(img / f"{split}.png")
        for g in range(2):
            for i in range(4):
                rows.append({"patch_id": f"{split}{g}{i}", "orig_id": split, "group_id": f"{split}G{g}",
                             "image_path": f"{split}.png", "boxes_in_crop": "", "crop_x": 32 * i, "crop_y": 64 * g,
                             "crop_size": 128, "pure": 1, "copy": 0, "label": "normal" if i % 2 else "Cracks",
                             "split": split, "source": "video"})
    pd.DataFrame(rows).to_csv(tmp_path / "patches.csv", index=False)
    cfg = load_config(M1)
    d = cfg["locked"]["data"]
    d.update(patch_list=str(tmp_path / "patches.csv"), patch_sha256=None, split_csv=None, fewshot_csv=None,
             extract_to=str(img))
    return cfg


def _run(root, cfg, model, mode, budget, leaf, backbone=None):
    """One run folder + selection.json. val_predictions.csv is made the same way as c6_test does."""
    sd = os.path.join(root, model, mode, budget)
    rd = os.path.join(sd, "seed0", leaf)
    os.makedirs(rd)
    used = copy.deepcopy(cfg) | {"mode": mode, "budget": budget, "seed": 0, "config_path": "/elsewhere/configs/M1.yaml"}
    with open(os.path.join(rd, "config_used.yaml"), "w") as f:
        import yaml
        yaml.safe_dump(used, f, allow_unicode=True)
    val = split_rows(cfg, load_table(cfg), "val")
    torch.manual_seed(1)
    if mode == "scratch":
        net = build_classifier(cfg, pretrained=False).eval()
        torch.save({"model": net.state_dict(), "epoch": 1}, os.path.join(rd, "best.pt"))
        lg = predict_loader(net, _loader(PatchDataset(val, cfg), 128, False, 0, 0))
    else:
        f = extract_features(backbone, val, cfg, 0)
        X = torch.stack([f[p] for p in val["patch_id"]]).float()
        if mode == "probe":
            head = torch.nn.Linear(X.shape[1], 10)
            torch.save({"head": head.state_dict(), "epoch": 1}, os.path.join(rd, "head.pt"))
            lg = head(X).detach().numpy()
        else:
            from src.zeroshot import zeroshot_logits
            T = torch.nn.functional.normalize(torch.randn(10, X.shape[1]), dim=1)
            torch.save({"text_emb": T, "logit_scale": 100.0}, os.path.join(rd, "text_embeddings.pt"))
            lg = zeroshot_logits(X, T, 100.0).numpy()
    save_predictions(os.path.join(rd, "val_predictions.csv"), val, lg)
    with open(os.path.join(sd, "selection.json"), "w") as f:
        json.dump({"chosen_lr": None, "mean": {}, "seeds": [0],
                   "chosen_runs": [f"/mnt/g/railguard/runs/{model}/{mode}/{budget}/seed0/{leaf}"]}, f)
    return rd


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = _data(tmp_path)
    torch.manual_seed(2)
    bb = SmallCNN().eval()
    monkeypatch.setattr(c6, "current_config", lambda used: copy.deepcopy(cfg))
    monkeypatch.setattr(c6, "backbone_for", lambda cfg: bb)
    root = str(tmp_path / "runs")
    rds = {"scratch": _run(root, cfg, "M1", "scratch", "50", "lr0.001"),
           "probe": _run(root, cfg, "M1x", "probe", "all", "lr0.01", bb),
           "zeroshot": _run(root, cfg, "M1x", "zeroshot", "none", "prompt_ensemble", bb)}
    args = ["--runs_root", root, "--manifest", str(tmp_path / "results" / "manifest.json"), "--workers", "0"]
    return {"root": root, "rds": rds, "args": args, "manifest": tmp_path / "results" / "manifest.json", "cfg": cfg}


def test_writes_test_predictions_and_manifest(setup):
    c6.main(setup["args"] + ["--allow-test"])
    for rd in setup["rds"].values():
        p = pd.read_csv(os.path.join(rd, "test_predictions.csv"))
        assert len(p) == 8 and p["patch_id"].str.startswith("test").all()
        assert [c for c in p.columns if c.startswith("logit_")] == [f"logit_{k}" for k in range(10)]
    m = json.load(open(setup["manifest"]))
    assert len(m["runs"]) == 3 and all(r["status"] == "done" and r["val_agree"] == 1.0 for r in m["runs"].values())
    assert all(r["backbone_id"] == c6.backbone_id(setup["cfg"]) for r in m["runs"].values())
    assert "finished" in m


def test_needs_allow_test_and_dry_run_touches_nothing(setup):
    with pytest.raises(SystemExit, match="allow-test"):
        c6.main(setup["args"])
    targets = c6.main(setup["args"] + ["--dry-run"])
    assert len(targets) == 3
    assert not any(os.path.exists(os.path.join(rd, "test_predictions.csv")) for rd in setup["rds"].values())
    assert not setup["manifest"].exists()


def test_existing_predictions_refused_unless_resume(setup):
    c6.main(setup["args"] + ["--allow-test"])
    p = os.path.join(setup["rds"]["scratch"], "test_predictions.csv")
    before = open(p).read()
    with pytest.raises(SystemExit, match="already have test predictions"):
        c6.main(setup["args"] + ["--allow-test"])
    os.remove(os.path.join(setup["rds"]["probe"], "test_predictions.csv"))     # one was not made because of a disconnect
    c6.main(setup["args"] + ["--allow-test", "--resume"])
    assert open(p).read() == before                                            # existing ones are not made again
    assert os.path.exists(os.path.join(setup["rds"]["probe"], "test_predictions.csv"))


def test_gate_failure_writes_no_test(setup):
    vp = os.path.join(setup["rds"]["scratch"], "val_predictions.csv")
    v = pd.read_csv(vp)
    cols = [f"logit_{k}" for k in range(10)]
    v[cols] = -v[cols].to_numpy()                                             # as if the saved val predictions came from another model
    v.to_csv(vp, index=False)
    with pytest.raises(SystemExit, match="val check failed"):
        c6.main(setup["args"] + ["--allow-test"])
    assert not os.path.exists(os.path.join(setup["rds"]["scratch"], "test_predictions.csv"))
    m = json.load(open(setup["manifest"]))
    assert m["runs"]["M1/scratch/50/seed0/lr0.001"]["status"] == "gate_failed"


def test_setup_mismatch_stops(setup, monkeypatch):
    other = copy.deepcopy(setup["cfg"])
    other["model"]["normalize"] = "clip" if other["model"]["normalize"] != "clip" else "imagenet"
    monkeypatch.setattr(c6, "current_config", lambda used: copy.deepcopy(other))
    with pytest.raises(SystemExit, match="settings differ from training"):
        c6.main(setup["args"] + ["--allow-test"])


def test_missing_file_stops_before_test(setup):
    os.remove(os.path.join(setup["rds"]["probe"], "head.pt"))
    with pytest.raises(SystemExit, match="required files"):
        c6.main(setup["args"] + ["--allow-test"])
    assert not any(os.path.exists(os.path.join(rd, "test_predictions.csv")) for rd in setup["rds"].values())


def test_setup_diffs_ignores_paths_and_unrecorded_keys():
    cfg = load_config(M1)
    used = copy.deepcopy(cfg)
    used["locked"]["data"]["patch_list"] = "/mnt/g/railguard/patches/patches_v2.csv"   # path of another PC
    del used["locked"]["data"]["resize"]                                           # old format, not recorded
    assert c6.setup_diffs(used, cfg) == []
    used["locked"]["classes"] = list(reversed(cfg["locked"]["classes"]))
    assert any("classes" in d for d in c6.setup_diffs(used, cfg))


def test_skip_cells_never_targeted(setup, capsys):
    """Original M1 scratch 1/5/10 (replaced by M1_long) are no test targets, with a selection.json or even when named."""
    skip = [_run(setup["root"], setup["cfg"], "M1", "scratch", b, "lr0.001") for b in ("1", "5", "10")]
    targets = c6.main(setup["args"] + ["--dry-run"])
    assert len(targets) == 3 and not any(t["run_dir"] in skip for t in targets)
    out = capsys.readouterr().out
    assert all(f"left out: M1 scratch {b}" in out for b in ("1", "5", "10"))
    with pytest.raises(SystemExit, match="no selection.json found"):                       # left out even when named
        c6.main(setup["args"] + ["--allow-test", "--models", "M1:scratch", "--budgets", "1", "5", "10"])
    c6.main(setup["args"] + ["--allow-test"])
    assert not any(os.path.exists(os.path.join(rd, "test_predictions.csv")) for rd in skip)
    assert os.path.exists(os.path.join(setup["rds"]["scratch"], "test_predictions.csv"))       # M1 scratch 50 is a target
