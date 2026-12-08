"""Check of the numbers from the second review (suggested changes to the proposal).

Usage: python -I eda/verify_review2.py <dataset_root> data/split_v1.csv
- share of video frames in the released test whose video is also in train (size of the leakage)
- which original split each split of split_v1 comes from (original train = augmented copies)
"""
import csv, re, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1]); rows = list(csv.DictReader(open(sys.argv[2], encoding='utf-8')))
src = lambda stem: re.sub(r'(_(jpg|jpeg|png|webp))?\.rf\.[0-9a-f]+$', '', stem)
vid = lambda s: (m.group(1) if (m := re.match(r'(.+)_(mp4|MOV|mov)-\d+$', s)) else None)

train_videos = {vid(src(p.stem)) for p in (root/'train'/'images').glob('*')} - {None}
test = {src(p.stem) for p in (root/'test'/'images').glob('*') if '(1)' not in p.stem}
frames = [s for s in test if vid(s)]
leak = sum(vid(s) in train_videos for s in frames)
print(f'release test sources {len(test)}: {len(frames)} video frames, {leak} from a video also in train ({leak/len(test):.0%})')

mix = Counter((r['split'], r['image'].split('/')[0]) for r in rows)
for s in ['train', 'val', 'test']:
    t = sum(v for (a, _), v in mix.items() if a == s)
    print(f'split_v1 {s}: {mix[(s, "train")]}/{t} = {mix[(s, "train")]/t:.0%} from release train (augmented copies)')
