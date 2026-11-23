"""Shared XAI code for every model (part D): occlusion maps and the bounding-box pointing game.

Decisions and usage: docs/XAI.md. Patch format: data/PATCHES.md (128 px crops, model input 224).
- D1: explain the TRUE class of each patch (class_prob(model, true_class)).
- Occlusion is the quantitative map for every model; Grad-CAM / attention maps are figures only.
"""
import torch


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
    """score_fn for occlusion_map: softmax probability of class `cls` for a batch of inputs."""
    return lambda batch: model(batch).softmax(-1)[:, cls]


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


def pointing_hit(heat, boxes, cls):
    """True if the centre of the map's maximum pixel lies inside any box of class `cls`
    (boxes in the same pixel frame as the map, e.g. scale_boxes(..., 224))."""
    y, x = divmod(int(heat.argmax()), heat.shape[1])
    cy, cx = y + 0.5, x + 0.5
    return any(c == cls and x0 <= cx <= x1 and y0 <= cy <= y1 for c, x0, y0, x1, y1 in boxes)


def pointing_game(results, max_occupancy=0.5):
    """results: iterable of (label, occupancy, hit). hit=None or occupancy >= max_occupancy -> excluded.
    Returns {label: {'n', 'hits', 'hit_rate', 'chance', 'excluded'}}; chance = mean occupancy of the
    counted samples (the hit rate of a map that points at a random pixel)."""
    out = {}
    for label, occ, hit in results:
        d = out.setdefault(label, {'n': 0, 'hits': 0, 'occ_sum': 0.0, 'excluded': 0})
        if hit is None or occ >= max_occupancy:
            d['excluded'] += 1
            continue
        d['n'] += 1
        d['hits'] += bool(hit)
        d['occ_sum'] += occ
    for d in out.values():
        n = d['n']
        d['hit_rate'] = d['hits'] / n if n else None
        d['chance'] = d.pop('occ_sum') / n if n else None
    return out
