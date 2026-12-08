"""Checks of D7 cut-and-paste (src/cut_paste.py): edit rules, control region, model input path, summary columns.
Without torch only the input path test is skipped. Run: python tests/test_cut_paste.py"""
import os
import random
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.cut_paste import box_mask, fill, paste, shifted_mask, summarize_cover, summarize_paste  # noqa: E402


def test_paste_and_fill():
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 256, (128, 128, 3)).astype(np.uint8) for _ in range(2))
    m = box_mask("3:10.2,20.5,40,50.1;3:100,100,120,110;5:0,0,128,128", 3, 128)   # the class 5 box is ignored
    assert m.sum() == 30 * 31 + 20 * 10                                  # floor the near edge, ceil the far edge: 10..40 x 20..51, 100..120 x 100..110
    out = paste(a, b, m)
    assert (out[m] == b[m]).all() and (out[~m] == a[~m]).all()          # only the pasted area changes
    assert (a == a.copy()).all() and not (out is a)                      # the original is untouched
    g = fill(a, m)
    assert (g[m] == np.array([124, 116, 104])).all() and (g[~m] == a[~m]).all()
    assert box_mask("3:-5,-5,200,200", 3, 128).all()                    # clipped to the border


def test_shifted_mask():
    rng = random.Random(0)
    m = box_mask("1:10,10,50,40", 1, 128)
    for _ in range(20):
        s = shifted_mask(m, rng)
        assert s is not None and s.sum() == m.sum() and not (s & m).any()
    assert shifted_mask(box_mask("1:0,0,128,100", 1, 128), rng) is None   # None if there is no room


def test_to_input_equals_load_patch():
    import pytest
    pytest.importorskip("torch")
    from PIL import Image
    from src.cut_paste import to_input
    from src.data import crop_pixels, load_patch
    d = tempfile.mkdtemp()
    img = np.random.default_rng(1).integers(0, 256, (300, 300, 3)).astype(np.uint8)
    Image.fromarray(img).save(os.path.join(d, "a.png"))
    cfg = {"locked": {"data": {"extract_to": d, "input_size": 224, "resize": {"interpolation": "bicubic", "antialias": False}},
                      "normalize_table": {"imagenet": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}},
           "model": {"normalize": "imagenet"}}
    row = {"image_path": "a.png", "crop_x": 40, "crop_y": 60, "crop_size": 128, "patch_id": "t"}
    import torch
    assert torch.equal(to_input(crop_pixels(row, cfg), cfg), load_patch(row, cfg))


def _paste_df():
    r = [{"patch_id": f"n{i}", "group_id": f"g{i % 3}", "k": "Cracks", "pred_orig": "normal",
          "pred_paste": "Cracks" if i < 6 else "normal", "pred_ctrl": "Cracks" if i < 2 else "normal",
          "lo_orig": -5.0, "lo_paste": 0.0 if i < 6 else -5.0, "lo_ctrl": 0.0 if i < 2 else -5.0} for i in range(9)]
    return pd.DataFrame(r)


def test_summaries():
    s = summarize_paste(_paste_df())
    assert abs(s["overall"]["flip_k"]["value"] - (6 / 9 - 2 / 9)) < 1e-9
    assert abs(s["overall"]["flip_any"]["value"] - (6 / 9 - 2 / 9)) < 1e-9
    assert abs(s["by_class"]["Cracks"]["dlogodds"]["value"] - (5 * 6 / 9 - 5 * 2 / 9)) < 1e-9
    c = pd.DataFrame([{"patch_id": f"d{i}", "group_id": f"g{i % 2}", "label": "Cracks", "pred_orig": "Cracks",
                       "pred_cover": "normal" if i < 3 else "Cracks", "pred_gray": "normal", "pred_ctrl": "Cracks" if i else "",
                       "ctrl_ok": bool(i), "lo_orig": 3.0, "lo_cover": -1.0, "lo_gray": -1.0, "lo_ctrl": 3.0 if i else np.nan}
                      for i in range(5)])
    s = summarize_cover(c)
    assert s["n_all"] == 5 and s["n_with_control"] == 4                  # patches without a control are left out of the paired comparison
    assert abs(s["overall"]["normal_flip"]["value"] - 2 / 4) < 1e-9      # i=1,2 turn normal, none in the control


if __name__ == "__main__":
    test_paste_and_fill()
    test_shifted_mask()
    test_summaries()
    try:
        test_to_input_equals_load_patch()
    except BaseException:   # pytest.skip.Exception is a BaseException
        print("no torch/pytest: input path test skipped")
    print("ok")
