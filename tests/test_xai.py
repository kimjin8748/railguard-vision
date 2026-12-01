"""Checks for src/xai.py with a synthetic model. Run: python tests/test_xai.py (needs torch)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from xai import (FLAT, class_logodds, class_prob, deletion_test, occlusion_map, parse_boxes,  # noqa: E402
                 peak_pixel, pointing_game, pointing_hit, scale_boxes)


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
    assert g['Cracks'] == {'n': 2, 'hits': 1, 'excluded': 1, 'flat': 0, 'hit_rate': 0.5, 'chance': 0.2}
    assert g['normal']['n'] == 0 and g['normal']['excluded'] == 1 and g['normal']['hit_rate'] is None
    assert g['Joints']['hit_rate'] == 1.0


class Saturated(torch.nn.Module):
    """Class 1 logit = 30 + 20 * mean of one region of channel 0; the other two logits stay 0.
    On an all-ones input the gap to the rivals is >= 37 even with a window occluded, so softmax is exactly
    1.0 in float32 (the confident-model case that made every occlusion map flat)."""
    def forward(self, x):
        z = torch.zeros(len(x), 3)
        z[:, 1] = 30 + 20 * x[:, 0, 100:140, 60:100].mean((1, 2))
        return z


def test_saturation_is_flat_not_a_miss():
    x, box = torch.ones(3, 224, 224), [(1, 60, 100, 100, 140)]
    m = Saturated()
    assert float(m(x[None]).softmax(-1)[0, 1]) == 1.0                         # the premise: saturated
    flat = occlusion_map(class_prob(m, 1), x)
    assert float(flat.max() - flat.min()) <= 1e-6                             # old behaviour: no signal at all
    assert pointing_hit(flat, box, 1) == FLAT                                 # ... reported as flat, not False
    g = pointing_game([('Cracks', 0.2, pointing_hit(flat, box, 1)), ('Cracks', 0.2, True)])
    assert g['Cracks']['flat'] == 1 and g['Cracks']['n'] == 1 and g['Cracks']['hit_rate'] == 1.0
    ok = occlusion_map(class_logodds(m, 1), x)                                # log-odds keeps the signal
    assert float(ok.max() - ok.min()) > 1.0
    assert pointing_hit(ok, box, 1) is True


def test_normal_patches_are_not_flat():
    # None (not evaluated: normal patch / large box) stays "excluded"; it must not turn into "flat"
    g = pointing_game([('normal', 0.0, None), ('Cracks', 0.7, None)])
    assert g['normal'] == {'n': 0, 'hits': 0, 'excluded': 1, 'flat': 0, 'hit_rate': None, 'chance': None}
    assert g['Cracks']['flat'] == 0 and g['Cracks']['excluded'] == 1


def test_logodds_matches_probability():
    torch.manual_seed(0)
    z = torch.randn(8, 10) * 2

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return z[:len(x)]
    p = class_prob(Fixed(), 4)(torch.zeros(8, 1))
    lo = class_logodds(Fixed(), 4)(torch.zeros(8, 1))
    assert torch.allclose(lo, torch.log(p / (1 - p)), atol=1e-4)               # same quantity, other scale
    assert torch.equal(lo.argsort(), p.argsort())                              # same ranking


def test_peak_is_plateau_centre():
    heat = torch.zeros(224, 224)
    heat[8:16, 8:16] = 1.0                                                     # one 8 px plateau
    y, x = peak_pixel(heat)
    assert 11 <= y <= 12 and 11 <= x <= 12                                     # centre, not the corner (8, 8)
    assert pointing_hit(heat, [(2, 10, 10, 14, 14)], 2) is True               # old argmax (8.5, 8.5) would miss


def test_deletion_test():
    # score = mean of one region of channel 0 (1.0 on an all-ones input): deleting the region first drives it to 0
    def score(batch):
        return batch[:, 0, 100:140, 60:100].mean((1, 2))
    x = torch.ones(3, 224, 224)
    heat = occlusion_map(score, x)
    r = deletion_test(score, x, heat, n_random=5)
    assert r['fractions'][0] == 0 and r['fractions'][-1] == 1.0
    assert r['heat_curve'][0] == r['random_curve'][0] == 1.0                   # nothing deleted yet
    assert r['heat_curve'][-1] == r['random_curve'][-1] == 0.0                 # everything deleted
    assert r['heat_curve'][5] < 1e-3                                           # 20% deleted covers the region
    assert all(a >= b for a, b in zip(r['heat_curve'], r['heat_curve'][1:]))   # monotone for this model
    assert r['auc_heat'] < 0.1 and 0.3 < r['auc_random'] < 0.7
    assert r['gap'] > 0.3                                                      # beats random
    assert r['lerf_minus_morf'] > 0.3 and r['lerf_minus_morf_cell'] > 0.3      # right direction
    assert r['gap_cell'] > 0.1                                                 # beats random 8 px squares too
    bad = deletion_test(score, x, heat.max() - heat, n_random=5)               # points at the wrong pixels
    assert bad['gap'] < -0.1
    assert bad['lerf_minus_morf'] < -0.1
    flat = deletion_test(score, x, torch.zeros(224, 224), n_random=5)          # no signal = random order
    assert abs(flat['gap']) < 0.15
    assert abs(flat['lerf_minus_morf']) < 0.05 and abs(flat['gap_cell']) < 0.15
    assert deletion_test(score, x, heat, n_random=2, seed=3) == deletion_test(score, x, heat, n_random=2, seed=3)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
