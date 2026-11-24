"""Orientation-invariant near-duplicate check between groups.
For every image: 256-bit dHash (17x16) of a centre crop (drops black corners/bands), computed for all
8 flips/rotations; distance between two images = min over the 8 variants. Reports group pairs that
share images, across splits and within train.
Usage: python -I eda/near_dup_check.py <dataset_root> data/split_v2.csv   (needs numpy, pillow)
Positive control: on data/split_v1.csv it lists the 12 pairs in data/dup_videos.csv; on split_v2 it lists none."""
import sys, csv, collections
import numpy as np
from PIL import Image
root, sp = sys.argv[1:3]
rows = list(csv.DictReader(open(sp)))
def hashes(p):
    im = Image.open(p).convert('L')
    w, h = im.size
    im = im.crop((int(w*.15), int(h*.15), int(w*.85), int(h*.85)))
    out = []
    for k in range(4):
        for flip in (False, True):
            t = im.rotate(90*k, expand=True)
            if flip: t = t.transpose(Image.FLIP_LEFT_RIGHT)
            a = np.asarray(t.resize((17, 16), Image.BILINEAR), dtype=np.int16)
            out.append((a[:, 1:] > a[:, :-1]).ravel())
    return np.array(out)
H = np.array([hashes(f"{root}/{r['image']}") for r in rows])   # N x 8 x 256
base = H[:, 0, :]                                               # N x 256 (identity variant)
grp = [r['group'] for r in rows]; spl = [r['split'] for r in rows]
N = len(rows)
best = np.full(N, 999); arg = np.zeros(N, int)
for v in range(8):
    V = H[:, v, :]
    for i0 in range(0, N, 256):
        D = (V[i0:i0+256, None, :] != base[None, :, :]).sum(2)
        for k in range(D.shape[0]):
            i = i0 + k
            D[k, [j for j in range(N) if grp[j] == grp[i]]] = 999
            j = int(D[k].argmin())
            if D[k, j] < best[i]: best[i], arg[i] = D[k, j], j
hist = collections.Counter(min(int(b) // 8 * 8, 64) for b in best)
print('min distance to an image of another group (256-bit, bucket of 8):', dict(sorted(hist.items())))
pairs = collections.defaultdict(list)
for i in range(N):
    if best[i] <= 24:
        j = arg[i]; key = tuple(sorted((grp[i], grp[j])))
        pairs[key].append((int(best[i]), i, j))
print('group pairs with images at distance <= 24 (of 256):')
for (a, b), m in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
    sa = spl[[i for i in range(N) if grp[i] == a][0]]; sb = spl[[i for i in range(N) if grp[i] == b][0]]
    cross = 'CROSS-SPLIT' if sa != sb else ''
    print(f'  {len(m):3d} imgs  best d={min(x[0] for x in m):3d}  {a} [{sa}] ~ {b} [{sb}] {cross}')

