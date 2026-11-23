"""Build the patch list (v0) from split_v1.

Usage: python -I src/patches.py <dataset_root> [--split data/split_v1.csv] [--out data/patches_v0.csv]
                                [--size 128] [--seed 0] [--normal-rule rail|random] [--no-write]
  dataset_root = .../rail defects detection.v18i.yolov8  (contains train/valid/test)

Output CSV columns (agreed patch-list format, S1):
  patch_id, image_path, group_id, split, source, crop_x, crop_y, crop_size, label, boxes_in_crop, aug_flag
  - image_path     : relative to dataset_root (same as split_v1 `image`)
  - source         : video | photo | web   (from the split_v1 group prefix)
  - crop_x, crop_y : top-left corner of the square crop, in image pixels; crop_size = side length
  - label          : class name of the box the patch was built from, or "normal"
  - boxes_in_crop  : every annotated box that overlaps the crop, "cls:x0,y0,x1,y1" in crop pixels
                     (clipped to the crop), joined by ";"; empty for normal patches
  - aug_flag       : 1 if the image comes from the released train folder (Roboflow-augmented copy), else 0

Rules:
  - Defect patch: one per box, classes 1-9 (Broken-rail excluded). Fixed size crop; the crop centre is
    the box centre shifted by a random offset of up to size/4 in x and y, so defects are not always
    in the middle. The crop is moved (not padded) to stay inside the image.
  - Normal patch, 'rail' rule (default, A4 draft): estimate the rail direction from the defect boxes
    of the same image (PCA of box centres; else the long axis of the box), step 1-2.5 patch sizes
    from a defect along it, and keep the first crop that overlaps no box. One normal per 3 defect
    boxes, at most 2 per image (team doc #1). Normal patches therefore come from the same images,
    sources and structures as the defects.
  - Normal patch, 'random' rule (v0): one random crop per image that overlaps no box. It picks
    ballast and sleepers far more often than the rail, so it is kept only for comparison.
  - Any patch whose crop has >= 5% near-black pixels (grey < 10) is dropped: this removes both the
    resize letterbox bands and the rotation corners of augmented copies.
"""
import argparse, csv, math, random, sys, zlib
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

NAMES = ['Broken-rail', 'Corrosion', 'Cracks', 'Flakings', 'Joints', 'Missing-fastener',
         'Shelling', 'Spalling', 'Squats', 'Wheel-burn']
EXCLUDED = {0}
DARK_LEVEL = 10        # grey value below which a pixel counts as black
DARK_MAX = 0.05        # drop the patch if this fraction or more of it is black
NORMAL_TRIES = 50      # random positions tried per image for a normal patch ('random' rule)
RAIL_CLASSES = {1, 2, 3, 6, 7, 8, 9}  # defects that lie on the rail: used to estimate its direction
MIN_SPREAD = 20       # px; box centres closer than this give no usable direction
DEFECTS_PER_NORMAL = 3  # 'rail' rule: one normal patch per this many defect boxes in the image
NORMAL_PER_IMAGE_MAX = 2
COLUMNS = ['patch_id', 'image_path', 'group_id', 'split', 'source', 'crop_x', 'crop_y', 'crop_size',
           'label', 'boxes_in_crop', 'aug_flag']


def source_kind(group):
    if group.startswith('vid:'):
        return 'video'
    if group.startswith('photo_session:'):
        return 'photo'
    return 'web'


def read_boxes(label_path, w, h):
    """YOLO lines -> [(cls, x0, y0, x1, y1)] in image pixels."""
    boxes = []
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def clamp_crop(cx, cy, size, w, h):
    x = int(round(cx - size / 2))
    y = int(round(cy - size / 2))
    return min(max(x, 0), max(w - size, 0)), min(max(y, 0), max(h - size, 0))


def boxes_in(crop, boxes):
    x, y, s = crop
    out = []
    for c, x0, y0, x1, y1 in boxes:
        ix0, iy0, ix1, iy1 = max(x0, x), max(y0, y), min(x1, x + s), min(y1, y + s)
        if ix1 - ix0 >= 1 and iy1 - iy0 >= 1:
            out.append((c, int(ix0 - x), int(iy0 - y), int(round(ix1 - x)), int(round(iy1 - y))))
    return out


def dark_fraction(grey, crop):
    x, y, s = crop
    hist = grey.crop((x, y, x + s, y + s)).histogram()
    return sum(hist[:DARK_LEVEL]) / (s * s)


def rng_for(seed, *keys):
    return random.Random(zlib.crc32(('|'.join(map(str, (seed, *keys)))).encode()))


def valid_normal(crop, boxes, grey):
    return not boxes_in(crop, boxes) and dark_fraction(grey, crop) < DARK_MAX


def random_normals(rng, boxes, grey, size, w, h):
    """v0 rule: one random crop anywhere in the image that touches no box."""
    for _ in range(NORMAL_TRIES):
        crop = (rng.randint(0, w - size), rng.randint(0, h - size), size)
        if valid_normal(crop, boxes, grey):
            return [crop]
    return []


def rail_direction(boxes):
    """Unit vector of the main axis through the centres of rail-surface boxes (PCA), or None."""
    pts = [((x0 + x1) / 2, (y0 + y1) / 2) for c, x0, y0, x1, y1 in boxes if c in RAIL_CLASSES]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    if sxx + syy < MIN_SPREAD ** 2:
        return None
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    return math.cos(theta), math.sin(theta)


def rail_normals(rng, boxes, grey, size, w, h):
    """Rail rule: step from a defect along the rail direction to a crop that touches no box.

    The rail direction comes from the defect boxes of the same image; with fewer than two usable
    boxes the long axis of the defect box is used. Steps are 1-2.5 patch sizes with a small
    sideways jitter, so normal patches sit on the same structure as the defects next to them.
    The number of normal patches per image follows the number of defect boxes (capped).
    """
    defects = [b for b in boxes if b[0] not in EXCLUDED]
    if not defects:
        return []
    want = min(NORMAL_PER_IMAGE_MAX, max(1, math.ceil(len(defects) / DEFECTS_PER_NORMAL)))
    axis = rail_direction(boxes)
    order = defects[:]
    rng.shuffle(order)
    out = []
    for c, x0, y0, x1, y1 in order:
        if len(out) >= want:
            break
        ux, uy = axis if axis else ((1.0, 0.0) if (x1 - x0) >= (y1 - y0) else (0.0, 1.0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        steps = [s * k for k in (1.0, 1.5, 2.0, 2.5) for s in (1, -1)]
        rng.shuffle(steps)
        for step in steps:
            side = rng.uniform(-size / 8, size / 8)
            px = cx + step * size * ux - side * uy
            py = cy + step * size * uy + side * ux
            if not (0 <= px < w and 0 <= py < h):
                continue
            crop = (*clamp_crop(px, py, size, w, h), size)
            if crop in out or any(abs(crop[0] - o[0]) < size and abs(crop[1] - o[1]) < size for o in out):
                continue
            if valid_normal(crop, boxes, grey):
                out.append(crop)
                break
    return out


def build(root, split_csv, size, seed, normal_rule='rail'):
    rows = list(csv.DictReader(open(split_csv, newline='')))
    patches, stats = [], defaultdict(Counter)
    for r in rows:
        img_path = root / r['image']
        with Image.open(img_path) as im:
            w, h = im.size
            grey = im.convert('L')
        if w < size or h < size:
            stats[r['split']]['image_too_small'] += 1
            continue
        boxes = read_boxes(root / r['label'], w, h)
        base = dict(image_path=r['image'], group_id=r['group'], split=r['split'],
                    source=source_kind(r['group']), crop_size=size,
                    aug_flag=int(r['image'].startswith('train/')))

        for i, (c, x0, y0, x1, y1) in enumerate(boxes):
            if c in EXCLUDED:
                continue
            rng = rng_for(seed, r['image'], i)
            j = size / 4
            cx = (x0 + x1) / 2 + rng.uniform(-j, j)
            cy = (y0 + y1) / 2 + rng.uniform(-j, j)
            crop = (*clamp_crop(cx, cy, size, w, h), size)
            if dark_fraction(grey, crop) >= DARK_MAX:
                stats[r['split']][f'dropped_dark:{NAMES[c]}'] += 1
                continue
            inside = boxes_in(crop, boxes)
            patches.append(dict(base, crop_x=crop[0], crop_y=crop[1], label=NAMES[c],
                                boxes_in_crop=';'.join(f'{b[0]}:{b[1]},{b[2]},{b[3]},{b[4]}' for b in inside)))
            if any(b[0] != c for b in inside):
                stats[r['split']][f'mixed:{NAMES[c]}'] += 1

        rng = rng_for(seed, r['image'], 'normal')
        if normal_rule == 'random':
            crops = random_normals(rng, boxes, grey, size, w, h)
        else:
            crops = rail_normals(rng, boxes, grey, size, w, h)
        for crop in crops:
            patches.append(dict(base, crop_x=crop[0], crop_y=crop[1], label='normal', boxes_in_crop=''))
        if not crops:
            stats[r['split']]['no_normal_found'] += 1

    for k, p in enumerate(patches):
        p['patch_id'] = f'p{k:06d}'
    return patches, stats


def report(patches, stats):
    order = ['train', 'val', 'test']
    count = defaultdict(Counter)
    for p in patches:
        count[p['split']][p['label']] += 1
    labels = NAMES[1:] + ['normal']
    print(f"{'label':18s}" + ''.join(f'{s:>8s}' for s in order) + f"{'pure%':>8s}{'dark':>7s}")
    for lab in labels:
        n = sum(count[s][lab] for s in order)
        mixed = sum(stats[s][f'mixed:{lab}'] for s in order)
        dark = sum(stats[s][f'dropped_dark:{lab}'] for s in order)
        pure = '' if lab == 'normal' else f'{(n - mixed) / n:7.0%}' if n else '      -'
        print(f'{lab:18s}' + ''.join(f'{count[s][lab]:8d}' for s in order) + f'{pure:>8s}{dark:7d}')
    print(f"{'total':18s}" + ''.join(f'{sum(count[s].values()):8d}' for s in order))
    print('images without a normal patch:', {s: stats[s]['no_normal_found'] for s in order})
    print('pure% = defect patches whose crop has no box of another class')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--split', type=Path, default=Path('data/split_v1.csv'))
    ap.add_argument('--out', type=Path, default=Path('data/patches_v0.csv'))
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--normal-rule', choices=['rail', 'random'], default='rail',
                    help="'rail' (default): along the rail next to defects; 'random': v0 rule")
    ap.add_argument('--no-write', action='store_true', help='only print the summary (for size simulation)')
    a = ap.parse_args()
    patches, stats = build(a.root, a.split, a.size, a.seed, a.normal_rule)
    report(patches, stats)
    if not a.no_write:
        with open(a.out, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=COLUMNS)
            wr.writeheader()
            wr.writerows(patches)
        print(f'wrote {len(patches)} patches -> {a.out}')


if __name__ == '__main__':
    sys.exit(main())
