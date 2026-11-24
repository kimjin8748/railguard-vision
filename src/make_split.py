"""Group-level re-split of the Mendeley rail-defect export.

Usage: python -I src/make_split.py <dataset_root> [out_csv]   (default out: data/split_v1.csv)
       python -I src/make_split.py <dataset_root> data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
  dataset_root = .../rail defects detection.v18i.yolov8  (contains train/valid/test)
Output CSV: image,label,split,group,source,classes   (paths relative to dataset_root)

- Drops Roboflow augmented copies (keeps 1 image per source), "(1)" duplicates, unlabeled images.
- Groups: video frames -> video id; IMG_<date>_<time> phone photos -> shooting session (gap > 5 min);
  everything else -> its own group.
  ponytail: session = time gap only; perceptual-hash dedup if near-duplicates show up across splits.
- --merge CSV (group_a,group_b): groups listed there are the same footage under different names
  (WhatsApp re-shares) and are merged into one group before splitting. split_v2 uses this.
- --min-groups N: penalise splits where a class appears in fewer than N groups of val or test.
  Without --merge/--min-groups the output is byte-identical to split_v1.
- Assigns whole groups to train/val/test (70/15/15) by random search that matches per-class
  box ratios; Broken-rail (0) is ignored in the score.
"""
import argparse, csv, random, re, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

NAMES = ['Broken-rail', 'Corrosion', 'Cracks', 'Flakings', 'Joints', 'Missing-fastener',
         'Shelling', 'Spalling', 'Squats', 'Wheel-burn']
TARGET = {'train': 0.70, 'val': 0.15, 'test': 0.15}
SESSION_GAP_S = 30  # photos are 2-10 s apart while walking; 300 s lumped 65% of Joints/Missing-fastener into one group
TRIES = 20000


def source_of(stem):
    return re.sub(r'(_(jpg|jpeg|png|webp))?\.rf\.[0-9a-f]+$', '', stem)


def video_of(src):
    m = re.match(r'(.+)_(mp4|MOV|mov)-\d+$', src)
    return m.group(1) if m else None


def collect(root):
    """One (image, label, source, boxes-per-class) per unique source."""
    seen = {}
    for s in ['train', 'valid', 'test']:
        for img in sorted((root/s/'images').glob('*')):
            if '(1)' in img.stem:
                continue
            lab = root/s/'labels'/f'{img.stem}.txt'
            if not lab.exists():
                continue
            src = source_of(img.stem)
            if src in seen:  # ponytail: keeps first augmented copy; originals aren't in the export
                continue
            cls = Counter(int(l.split()[0]) for l in lab.read_text().splitlines() if l.strip())
            seen[src] = (img.relative_to(root).as_posix(), lab.relative_to(root).as_posix(), cls)
    return seen


def assign_groups(sources):
    group = {}
    photos = []
    for src in sources:
        v = video_of(src)
        m = re.match(r'IMG_(\d{8}_\d{6})', src)
        if v:
            group[src] = 'vid:' + v
        elif m:
            photos.append((datetime.strptime(m.group(1), '%Y%m%d_%H%M%S'), src))
        else:
            group[src] = 'img:' + src
    photos.sort()
    sess, prev = 0, None
    for t, src in photos:
        if prev and (t - prev).total_seconds() > SESSION_GAP_S:
            sess += 1
        group[src] = f'photo_session:{sess:02d}'
        prev = t
    return group


def search_split(group_cls, seed=0, min_groups=0):
    """Random group->split assignment minimizing deviation from TARGET per class (+ image count)."""
    rng = random.Random(seed)
    groups = sorted(group_cls)
    tot = Counter()
    for c in group_cls.values():
        tot.update(c)
    keys = [k for k in tot if k != 'n_img' and k != 0] + ['n_img']
    best, best_score = None, float('inf')
    for _ in range(TRIES):
        asg = {g: rng.choices(list(TARGET), weights=TARGET.values())[0] for g in groups}
        per = {s: Counter() for s in TARGET}
        for g, s in asg.items():
            per[s].update(group_cls[g])
        score = 0.0
        for k in keys:
            for s, t in TARGET.items():
                frac = per[s][k] / tot[k]
                score += (frac - t) ** 2 + (10 if per[s][k] == 0 else 0)
        if min_groups:
            for k in keys:
                if k == 'n_img':
                    continue
                for s in ('val', 'test'):
                    n = sum(1 for g, sg in asg.items() if sg == s and group_cls[g][k])
                    score += 0.05 * max(0, min_groups - n)
        if score < best_score:
            best, best_score = asg, score
    return best, best_score


def merge_groups(group, merge_csv):
    """Rename every group listed together in merge_csv to one joint name (union-find)."""
    parent = {}
    def find(g):
        parent.setdefault(g, g)
        while parent[g] != g:
            g = parent[g]
        return g
    for r in csv.DictReader(open(merge_csv, encoding='utf-8')):
        a, b = find(r['group_a']), find(r['group_b'])
        if a != b:
            parent[max(a, b)] = min(a, b)
    members = defaultdict(set)
    for g in set(group.values()):
        members[find(g)].add(g)
    joint = {g: (sorted(m)[0] if len(m) == 1 else sorted(m)[0] + '+' + '+'.join(x.split(':', 1)[1] for x in sorted(m)[1:]))
             for root_g, m in members.items() for g in m}
    unknown = {r for row in csv.DictReader(open(merge_csv, encoding='utf-8')) for r in (row['group_a'], row['group_b'])} - set(group.values())
    assert not unknown, f'merge list names unknown groups: {unknown}'
    return {src: joint[g] for src, g in group.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('out', type=Path, nargs='?', default=Path(__file__).resolve().parents[1] / 'data' / 'split_v1.csv')
    ap.add_argument('--merge', type=Path, help='CSV of duplicate groups to merge (group_a,group_b,...)')
    ap.add_argument('--min-groups', type=int, default=0)
    a = ap.parse_args()
    root, out = a.root, a.out
    data = collect(root)
    group = assign_groups(data)
    if a.merge:
        group = merge_groups(group, a.merge)
    group_cls = defaultdict(Counter)
    for src, (_, _, cls) in data.items():
        group_cls[group[src]].update(cls)
        group_cls[group[src]]['n_img'] += 1
    asg, score = search_split(group_cls, min_groups=a.min_groups)

    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image', 'label', 'split', 'group', 'source', 'classes'])
        for src in sorted(data):
            img, lab, cls = data[src]
            g = group[src]
            w.writerow([img, lab, asg[g], g, src, ' '.join(map(str, sorted(cls)))])

    # report + self-check
    per = {s: Counter() for s in TARGET}
    ng = Counter(asg.values())
    for g, s in asg.items():
        per[s].update(group_cls[g])
    print(f'sources={len(data)} groups={len(group_cls)} score={score:.4f} out={out}')
    print(f'{"":18}' + ''.join(f'{s:>14}' for s in TARGET))
    print(f'{"groups":18}' + ''.join(f'{ng[s]:>14}' for s in TARGET))
    for k in ['n_img'] + list(range(10)):
        name = 'images' if k == 'n_img' else f'{k} {NAMES[k]}'
        t = sum(per[s][k] for s in TARGET)
        print(f'{name:18}' + ''.join(f'{per[s][k]:>7} ({per[s][k]/max(t,1):4.0%})' for s in TARGET))
    rows = list(csv.DictReader(open(out, encoding='utf-8')))
    assert len(rows) == len({r['source'] for r in rows}), 'duplicate source'
    g2s = defaultdict(set)
    for r in rows:
        g2s[r['group']].add(r['split'])
    assert all(len(v) == 1 for v in g2s.values()), 'group leaks across splits'
    assert all((root/r['image']).exists() and (root/r['label']).exists() for r in rows)
    print('checks passed')


if __name__ == '__main__':
    main()
