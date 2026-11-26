"""Checks for src/xai.py with a synthetic model. Run: python tests/test_xai.py (needs torch)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from xai import parse_boxes, scale_boxes, occlusion_map, pointing_hit, pointing_game  # noqa: E402


def test_boxes():
    b = parse_boxes('3:16,32,48,64;6:0,0,8,8')
    assert b == [(3, 16.0, 32.0, 48.0, 64.0), (6, 0.0, 0.0, 8.0, 8.0)]
    assert parse_boxes('') == []
    assert scale_boxes(b, 128, 224)[0] == (3, 28.0, 56.0, 84.0, 112.0)


def test_occlusion_finds_the_region():
    # the model only "looks at" rows 100-140, cols 60-100 of channel 0
    calls = []
    def score(batch):
        calls.append(len(batch))
        return batch[:, 0, 100:140, 60:100].mean((1, 2))
    x = torch.ones(3, 224, 224)
    heat = occlusion_map(score, x, window=32, stride=8, batch_size=64)
    assert heat.shape == (224, 224)
    assert sum(calls) == 1 + 25 * 25            # base + 625 windows
    assert len(calls) == 1 + 10                  # 625 windows in batches of 64
    assert heat[:60].abs().max() < 1e-6          # far from the region: no effect
    y, x0 = divmod(int(heat.argmax()), 224)
    assert 100 <= y < 140 and 60 <= x0 < 100
    assert pointing_hit(heat, [(4, 60, 100, 100, 140)], 4)
    assert not pointing_hit(heat, [(4, 60, 100, 100, 140)], 5)       # other class
    assert not pointing_hit(heat, [(4, 150, 150, 200, 200)], 4)      # box elsewhere


def test_pointing_game():
    res = [('Cracks', 0.1, True), ('Cracks', 0.3, False), ('Cracks', 0.6, True),
           ('normal', 0.0, None), ('Joints', 0.2, True)]
    g = pointing_game(res)
    assert g['Cracks'] == {'n': 2, 'hits': 1, 'excluded': 1, 'hit_rate': 0.5, 'chance': 0.2}
    assert g['normal']['n'] == 0 and g['normal']['excluded'] == 1 and g['normal']['hit_rate'] is None
    assert g['Joints']['hit_rate'] == 1.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
