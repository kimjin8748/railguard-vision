"""A7 input: the released (Roboflow) train/valid/test split, for the leakage comparison.

Usage:
    python -I src/orig_split.py --patches <patches_v2.csv> \
        [--split data/split_v2.csv] [--out-split data/split_orig.csv] [--out-patches patches_orig.csv]

What it writes
  split_orig.csv   : split_v2.csv with `split` replaced by the folder the image was released in
                     (train/ -> train, valid/ -> val, test/ -> test). Groups are unchanged.
  patches_orig.csv : the copy == 0 rows of patches_v2.csv with the same `split` replacement.
                     Crops, labels, patch_id and every other column are identical to patches_v2,
                     so a model trained/evaluated on the two lists differs only in which images
                     are in train/val/test. Roboflow copies (copy 1, 2) are left out, as in the
                     main experiments (11/24 team decision).

Same columns as patches_v2, so src/eval.py reads it with --patches patches_orig.csv.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

FOLDER_TO_SPLIT = {'train': 'train', 'valid': 'val', 'test': 'test'}


def released_split(image_path: str) -> str:
    folder = image_path.split('/', 1)[0]
    if folder not in FOLDER_TO_SPLIT:
        raise ValueError(f'unexpected folder in {image_path!r}')
    return FOLDER_TO_SPLIT[folder]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--patches', type=Path, required=True, help='patches_v2.csv')
    ap.add_argument('--split', type=Path, default=Path('data/split_v2.csv'))
    ap.add_argument('--out-split', type=Path, default=Path('data/split_orig.csv'))
    ap.add_argument('--out-patches', type=Path, default=Path('patches_orig.csv'))
    a = ap.parse_args(argv)

    rows = list(csv.DictReader(open(a.split, newline='')))
    for r in rows:
        r['split'] = released_split(r['image'])
    with open(a.out_split, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    patches = [p for p in csv.DictReader(open(a.patches, newline='')) if p['copy'] == '0']
    for p in patches:
        p['split'] = released_split(p['image_path'])
    with open(a.out_patches, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(patches[0]))
        w.writeheader()
        w.writerows(patches)

    # leakage summary: images whose group (video / photo session) also has train images
    train_groups = {r['group'] for r in rows if r['split'] == 'train'}
    n = Counter(r['split'] for r in rows)
    shared = Counter(r['split'] for r in rows if r['split'] != 'train' and r['group'] in train_groups)
    print(f'images: ' + ', '.join(f'{s} {n[s]}' for s in ('train', 'val', 'test')))
    for s in ('val', 'test'):
        print(f'{s}: {shared[s]}/{n[s]} images share a group with train')
    pure = defaultdict(Counter)
    for p in patches:
        if p['pure'] == '1':
            pure[p['split']][p['label']] += 1
    print(f'patches (copy 0): {len(patches)}; pure per split: ' +
          ', '.join(f'{s} {sum(pure[s].values())}' for s in ('train', 'val', 'test')))


if __name__ == '__main__':
    main()
