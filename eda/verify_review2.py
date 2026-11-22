"""2차 검토(제안서 수정 권고) 수치 확인.

Usage: python -I eda/verify_review2.py <dataset_root> data/split_v1.csv
- 배포본 test의 영상 프레임 중 train에도 있는 영상 출신 비율 (누수 크기)
- split_v1 각 split이 원래 어느 split 출신(원래 train = 증강 사본)으로 구성됐는지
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
