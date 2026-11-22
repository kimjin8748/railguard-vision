import csv, re, sys
from pathlib import Path
from collections import Counter, defaultdict

root = Path(sys.argv[1]); split_csv = Path(sys.argv[2])
NAMES = ['Broken-rail','Corrosion','Cracks','Flakings','Joints','Missing-fastener','Shelling','Spalling','Squats','Wheel-burn']

def kind(src):
    if re.search(r'_(mp4|MOV|mov)-\d+$', src): return 'video'
    if src.startswith('IMG_'): return 'phone'
    return 'web'

rows = list(csv.DictReader(open(split_csv, encoding='utf-8')))
src_kind = Counter(); box_kind = defaultdict(Counter)
multi = 0; nested = 0; nboxes = 0
for r in rows:
    k = kind(r['source']); src_kind[k] += 1
    boxes = [list(map(float, l.split())) for l in (root/r['label']).read_text().splitlines() if l.strip()]
    for b in boxes: box_kind[int(b[0])][k] += 1
    if len({int(b[0]) for b in boxes}) >= 2: multi += 1
    for i, (c, x, y, w, h) in enumerate(boxes):
        nboxes += 1
        a = (x-w/2, y-h/2, x+w/2, y+h/2)
        for j, (c2, x2, y2, w2, h2) in enumerate(boxes):
            if j == i or int(c2) == int(c): continue
            bb = (x2-w2/2, y2-h2/2, x2+w2/2, y2+h2/2)
            iw = max(0, min(a[2], bb[2]) - max(a[0], bb[0])); ih = max(0, min(a[3], bb[3]) - max(a[1], bb[1]))
            if w*h > 0 and iw*ih / (w*h) >= 0.5: nested += 1; break
print('split_v1 sources by kind:', dict(src_kind))
print(f'images with >=2 classes: {multi}/{len(rows)} = {multi/len(rows):.1%}')
print(f'boxes >=50% inside another-class box: {nested}/{nboxes} = {nested/nboxes:.1%}')
print('boxes by source kind (split_v1, unique):')
for c in range(10):
    t = sum(box_kind[c].values())
    print(f'  {c} {NAMES[c]:17}', {k: f"{v} ({v/t:.0%})" for k, v in box_kind[c].items()})

# image/label mismatch in release: are all of them '(1)' duplicates?
for s in ['train', 'valid', 'test']:
    imgs = {p.stem for p in (root/s/'images').glob('*')}; labs = {p.stem for p in (root/s/'labels').glob('*.txt')}
    io, lo = imgs - labs, labs - imgs
    print(s, 'img-only', len(io), 'all (1):', all('(1)' in x for x in io),
          'base has label:', all(x.replace('(1)', '') in labs for x in io),
          '| label-only', len(lo), 'all (1):', all('(1)' in x for x in lo))
