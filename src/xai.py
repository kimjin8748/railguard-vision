"""Shared XAI code for every model (part D): occlusion maps and the bounding-box pointing game.

Decisions and usage: docs/XAI.md. Patch format: data/PATCHES.md (128 px crops, model input 224).
- D1: explain the TRUE class of each patch (class_logodds(model, true_class) for the maps, class_prob for curves).
- Occlusion is the quantitative map for every model; Grad-CAM / attention maps are figures only.
- Saturation: a confident model has p(true class) == 1.0 in float32, so occluding changes nothing and the map is
  flat. class_logodds does not saturate; a map that is still flat is reported as FLAT, never as a miss.
"""
import torch

FLAT = 'flat'  # pointing_hit result for a map with no signal (distinct from None = "not evaluated")


def parse_boxes(s):
    """'cls:x0,y0,x1,y1;...' (crop pixels, the boxes_in_crop column) -> [(cls, x0, y0, x1, y1), ...]."""
    if not s:
        return []
    out = []
    for part in s.split(';'):
        c, xy = part.split(':')
        out.append((int(c), *map(float, xy.split(','))))
    return out


def scale_boxes(boxes, crop_size, input_size):
    """Crop-pixel boxes -> model-input-pixel boxes (the crop is resized to input_size)."""
    s = input_size / crop_size
    return [(c, x0 * s, y0 * s, x1 * s, y1 * s) for c, x0, y0, x1, y1 in boxes]


def class_prob(model, cls):
    """score_fn: softmax probability of class `cls`. Saturates at 1.0 for confident models, so use it for
    probability curves (deletion test), not for pointing-game maps (see class_logodds)."""
    return lambda batch: model(batch).softmax(-1)[:, cls]


def class_logodds(model, cls):
    """score_fn for occlusion_map: log(p / (1 - p)) of class `cls`, computed from the logits as
    z_cls - logsumexp(other logits). Strictly increasing in p (same ranking as class_prob) but it does not
    saturate in float32, so a very confident model still gets a usable map."""
    def score(batch):
        z = model(batch).float()
        rest = z.clone()
        rest[:, cls] = float('-inf')
        return z[:, cls] - rest.logsumexp(-1)
    return score


def _starts(n, window, stride):
    s = list(range(0, n - window + 1, stride))
    if s[-1] != n - window:  # last window always reaches the border
        s.append(n - window)
    return s


@torch.no_grad()
def occlusion_map(score_fn, x, window=32, stride=8, fill=0.0, batch_size=64):
    """Per-pixel mean drop of score_fn when a window x window square is set to `fill`.

    score_fn: (N, C, H, W) -> (N,) scores of the explained class (see class_prob).
    x: (C, H, W) normalized input; fill=0 is the mean colour of the model's normalization.
    Returns an (H, W) CPU tensor; higher = occluding there lowers the score more.
    """
    _, H, W = x.shape
    base = float(score_fn(x[None])[0])
    pos = [(y, x0) for y in _starts(H, window, stride) for x0 in _starts(W, window, stride)]
    heat, count = torch.zeros(H, W), torch.zeros(H, W)
    for i in range(0, len(pos), batch_size):
        chunk = pos[i:i + batch_size]
        batch = x.repeat(len(chunk), 1, 1, 1)
        for k, (y, x0) in enumerate(chunk):
            batch[k, :, y:y + window, x0:x0 + window] = fill
        drop = base - score_fn(batch).float().cpu()
        for k, (y, x0) in enumerate(chunk):
            heat[y:y + window, x0:x0 + window] += drop[k]
            count[y:y + window, x0:x0 + window] += 1
    return heat / count


def _pixel_order(heat, seed):
    """Pixel indices (flattened) from highest to lowest heat. Ties (the map is piecewise constant) are broken
    by a seeded random permutation, not by raster order, so equal-heat pixels are not deleted top-left first."""
    flat = heat.flatten()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(flat.numel(), generator=g)
    return perm[(-flat[perm]).argsort(stable=True)]


CELL = 8


def _cells_to_pixels(cells, H, W, cell=CELL):
    """Pixel order that deletes whole cell x cell squares in the given cell order (cells are numbered row by row)."""
    gh, gw = H // cell, W // cell
    idx = torch.arange(H * W).view(H, W)
    out = [idx[(c // gw) * cell:(c // gw + 1) * cell, (c % gw) * cell:(c % gw + 1) * cell].flatten() for c in cells.tolist()]
    rest = idx[gh * cell:, :].flatten().tolist() + idx[:gh * cell, gw * cell:].flatten().tolist()
    return torch.cat(out + [torch.tensor(rest, dtype=torch.long)])


def _cell_order(heat, seed, descending=True, cell=CELL):
    """Cells by mean heat (ties broken randomly), highest first unless descending=False."""
    H, W = heat.shape
    gh, gw = H // cell, W // cell
    score = heat[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).mean((1, 3)).flatten()
    perm = torch.randperm(score.numel(), generator=torch.Generator().manual_seed(seed))
    key = -score[perm] if descending else score[perm]
    return _cells_to_pixels(perm[key.argsort(stable=True)], H, W, cell)


FRACTIONS = (0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


@torch.no_grad()
def deletion_curve(score_fn, x, order, fractions=FRACTIONS, fill=0.0, batch_size=64):
    """Score of the explained class as the first `f` fraction of pixels in `order` is set to `fill`.
    order: flattened pixel indices (see _pixel_order). Returns a list of scores, one per fraction."""
    C, H, W = x.shape
    out = []
    for i in range(0, len(fractions), batch_size):
        batch = x.repeat(len(fractions[i:i + batch_size]), 1, 1, 1)
        for k, f in enumerate(fractions[i:i + batch_size]):
            drop = torch.zeros(H * W, dtype=torch.bool)
            drop[order[:round(f * H * W)]] = True
            batch[k][:, drop.view(H, W)] = fill
        out += score_fn(batch).float().cpu().tolist()
    return out


def _auc(fractions, scores):
    """Trapezoid area under the curve, x = fraction deleted in [0, 1]."""
    return sum((fractions[i + 1] - fractions[i]) * (scores[i] + scores[i + 1]) / 2 for i in range(len(scores) - 1))


def deletion_test(score_fn, x, heat, n_random=5, fractions=FRACTIONS, fill=0.0, seed=0):
    """Faithfulness of a heat map: delete pixels most-important-first (MoRF) and watch the score fall.

    Use a probability-like score_fn (class_prob): the curves read as 'how much of the true-class probability is
    left'. Returns {'fractions', 'heat_curve', 'random_curve', 'auc_heat', 'auc_random', 'gap', ...}.

    Three comparisons (each > 0 means the map does better):
    - gap = auc_random - auc_heat: against random single pixels. Scattered mean-colour dots damage a CNN much more
      than one contiguous region, so this baseline is easy to win or lose for the wrong reason (see docs/XAI.md).
    - gap_cell = auc_random_cell - auc_heat_cell: against random 8 px squares, compared with the map ordered by 8 px
      squares too (same shape of deletion on both sides).
    - lerf_minus_morf = auc_lerf - auc_heat: least-important-first minus most-important-first. Both are the same
      shape, so no random baseline is needed; it asks only whether the map ranks pixels in a useful direction.
    A flat map gives ~0 for all three by construction.
    """
    fr = list(fractions)
    heat_curve = deletion_curve(score_fn, x, _pixel_order(heat, seed), fr, fill)
    rand = [deletion_curve(score_fn, x, torch.randperm(heat.numel(), generator=torch.Generator().manual_seed(seed + 1 + r)),
                           fr, fill) for r in range(n_random)]
    random_curve = [sum(c[i] for c in rand) / n_random for i in range(len(fr))]
    a_h, a_r = _auc(fr, heat_curve), _auc(fr, random_curve)
    H, W = heat.shape
    a_l = _auc(fr, deletion_curve(score_fn, x, _pixel_order(-heat, seed), fr, fill))
    a_hc = _auc(fr, deletion_curve(score_fn, x, _cell_order(heat, seed), fr, fill))
    a_lc = _auc(fr, deletion_curve(score_fn, x, _cell_order(heat, seed, descending=False), fr, fill))
    rc = [_auc(fr, deletion_curve(score_fn, x, _cells_to_pixels(
        torch.randperm((H // CELL) * (W // CELL), generator=torch.Generator().manual_seed(seed + 1 + r)), H, W), fr, fill))
        for r in range(n_random)]
    a_rc = sum(rc) / n_random
    return {'fractions': fr, 'heat_curve': heat_curve, 'random_curve': random_curve,
            'auc_heat': a_h, 'auc_random': a_r, 'gap': a_r - a_h,
            'auc_lerf': a_l, 'lerf_minus_morf': a_l - a_h,
            'auc_heat_cell': a_hc, 'auc_random_cell': a_rc, 'gap_cell': a_rc - a_hc,
            'lerf_minus_morf_cell': a_lc - a_hc}


def peak_pixel(heat, tol=1e-6):
    """(y, x) of the map's maximum. With a 32 px window and 8 px stride the map is piecewise constant, so the
    maximum is a plateau, not a pixel: return the plateau pixel closest to the plateau's centroid (plain argmax
    would always pick its top-left corner, a bias of up to ~7 px)."""
    ys, xs = (heat >= heat.max() - tol).nonzero(as_tuple=True)
    cy, cx = ys.float().mean(), xs.float().mean()
    k = int(((ys - cy) ** 2 + (xs - cx) ** 2).argmin())
    return int(ys[k]), int(xs[k])


def pointing_hit(heat, boxes, cls, flat_eps=1e-6):
    """True if the map's peak lies inside any box of class `cls`, False if not, FLAT if the map has no signal
    (max - min <= flat_eps, e.g. a saturated score): a flat map has no peak, so it must not count as a miss.
    Boxes are in the same pixel frame as the map, e.g. scale_boxes(..., 224)."""
    if float(heat.max() - heat.min()) <= flat_eps:
        return FLAT
    y, x = peak_pixel(heat)
    cy, cx = y + 0.5, x + 0.5
    return any(c == cls and x0 <= cx <= x1 and y0 <= cy <= y1 for c, x0, y0, x1, y1 in boxes)


def pointing_game(results, max_occupancy=0.5):
    """results: iterable of (label, occupancy, hit). hit=None or occupancy >= max_occupancy -> excluded;
    hit=FLAT (map without signal) -> flat. Neither counts toward n, hits, hit_rate or chance.
    Returns {label: {'n', 'hits', 'hit_rate', 'chance', 'excluded', 'flat'}}; chance = mean occupancy of the
    counted samples (the hit rate of a map that points at a random pixel)."""
    out = {}
    for label, occ, hit in results:
        d = out.setdefault(label, {'n': 0, 'hits': 0, 'occ_sum': 0.0, 'excluded': 0, 'flat': 0})
        if hit is None or occ >= max_occupancy:
            d['excluded'] += 1
            continue
        if hit == FLAT:
            d['flat'] += 1
            continue
        d['n'] += 1
        d['hits'] += bool(hit)
        d['occ_sum'] += occ
    for d in out.values():
        n, occ_sum = d['n'], d.pop('occ_sum')   # pop always: a class with n == 0 must not leak the internal sum
        d['hit_rate'] = d['hits'] / n if n else None
        d['chance'] = occ_sum / n if n else None
    return out
