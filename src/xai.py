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
