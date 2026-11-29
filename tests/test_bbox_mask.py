"""Checks for src/bbox_mask.py without the dataset. Run: python tests/test_bbox_mask.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bbox_mask import CS, MEAN_RGB, masked_crop, borrow_layouts, balanced_acc, group_ci, fit  # noqa: E402


def test_masked_crop():
    with tempfile.TemporaryDirectory() as d:
        Image.new('RGB', (300, 300), 'white').save(Path(d) / 'a.png')
        row = {'image_path': 'a.png', 'crop_x': '10', 'crop_y': '20', 'crop_size': '128'}
        im = np.asarray(masked_crop(d, row, '3:16,32,48,64;6:100,100,128,128'))
        assert im.shape == (224, 224, 3)
        assert tuple(im[84, 56]) == MEAN_RGB             # box centre (32,48) crop px -> x1.75
        assert tuple(im[200, 200]) == MEAN_RGB           # second box, touching the crop corner
        assert tuple(im[5, 5]) == (255, 255, 255)        # outside every box: untouched
        assert (np.asarray(masked_crop(d, row)) == 255).all()   # no layout = unmasked


def test_borrow_layouts():
    donors = [{'boxes_in_crop': f'1:{i},0,{i + 5},5'} for i in range(4)]
    a = borrow_layouts(range(50), donors, np.random.default_rng(0))
    b = borrow_layouts(range(50), donors, np.random.default_rng(0))
    assert a == b and len(a) == 50                     # deterministic per seed
    assert set(a) <= {d['boxes_in_crop'] for d in donors} and len(set(a)) > 1


def test_balanced_acc_and_ci():
    y = np.array([1] * 30 + [0] * 70)
    g = np.array([i % 10 for i in range(100)])
    assert balanced_acc(y, y) == 1.0
    assert balanced_acc(y, np.ones(100)) == 0.5          # always "defect" = chance, whatever the imbalance
    ci = group_ci(y, y, g, n_boot=200)
    assert ci['low'] == ci['high'] == 1.0 and ci['skipped_resamples'] == 0
    ci = group_ci(y, np.ones(100), g, n_boot=200)
    assert ci['low'] == ci['high'] == 0.5


def test_fit_picks_c_on_train_groups():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(150, int), np.zeros(50, int)]
    X = rng.normal(size=(200, 20))
    X[:, 0] += 3 * y                                     # one informative feature
    _, sel = fit(X, y, groups=np.arange(200) % 10)
    assert sel['C'] in CS and set(sel['cv_by_C']) == {str(c) for c in CS}
    assert sel['cv_balanced_acc'] > 0.9
    _, sel = fit(rng.normal(size=(200, 20)), y, groups=np.arange(200) % 10)   # pure noise
    assert sel['cv_balanced_acc'] < 0.65


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
