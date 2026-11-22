import sys, re, json
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

root = Path(sys.argv[1])
src = lambda n: re.sub(r'\.rf\.[0-9a-f]+$', '', Path(n).stem)
out = {}
sources = {}
for s in ['train', 'valid', 'test']:
    imgs = {p.stem for p in (root/s/'images').glob('*')}
    labs = {p.stem for p in (root/s/'labels').glob('*.txt')}
    cls_box, cls_img, per_img, sizes, areas = Counter(), Counter(), Counter(), Counter(), defaultdict(list)
    bad, empty = 0, 0
    for st in sorted(imgs & labs):
        lines = [l.split() for l in (root/s/'labels'/f'{st}.txt').read_text().splitlines() if l.strip()]
        if not lines: empty += 1
        per_img[min(len(lines), 6)] += 1
        seen = set()
        for l in lines:
            if len(l) != 5: bad += 1; continue  # polygon or malformed
            c = int(l[0]); w, h = float(l[3]), float(l[4])
            cls_box[c] += 1; seen.add(c); areas[c].append(w*h)
        for c in seen: cls_img[c] += 1
    for p in list((root/s/'images').glob('*'))[:300]:
        sizes[Image.open(p).size] += 1
    sources[s] = {src(n) for n in imgs}
    out[s] = dict(images=len(imgs), labels=len(labs), img_no_label=len(imgs-labs), label_no_img=len(labs-imgs),
                  empty_labels=empty, non_bbox_lines=bad, unique_sources=len(sources[s]),
                  boxes_per_class=dict(sorted(cls_box.items())), images_per_class=dict(sorted(cls_img.items())),
                  boxes_per_image=dict(sorted(per_img.items())), sizes_sample300={f"{w}x{h}": n for (w, h), n in sizes.most_common(5)},
                  median_box_area=dict(sorted((c, round(sorted(a)[len(a)//2], 4)) for c, a in areas.items())))
out['source_overlap'] = {f'{a}&{b}': len(sources[a] & sources[b]) for a, b in [('train','valid'),('train','test'),('valid','test')]}
aug = Counter(Counter(src(p.stem) for p in (root/'train'/'images').glob('*')).values())
out['train_copies_per_source'] = dict(sorted(aug.items()))
print(json.dumps(out, indent=1, default=str))
