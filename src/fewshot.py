"""Few-shot label subsets shared by every model (A6).

Usage:
  python -I src/fewshot.py [--patches data/patches_v2.csv] [--out data/fewshot_v2.csv]
                           [--shots 1 5 10 50] [--seeds 0 1 2 3 4 5 6 7 8 9]
In code:
  from fewshot import load_subsets;  ids = load_subsets('data/fewshot_v2.csv', k=5, seed=3)  # set of patch_id

Rules (data/PATCHES.md):
  - Pool: split == train, pure == 1, copy == 0 (one labeled view per original image), all 9 defect
    classes and normal.
  - A shot is counted per original image (orig_id): one patch from each chosen original.
  - Originals are taken round-robin over groups (videos / photo sessions), so k shots come from as
    many different groups as possible; a class with fewer groups than k repeats groups.
  - For a given seed the subsets are nested: the 1-shot set is inside the 5-shot set, and so on.
  - A class with fewer originals than k uses all of them (Joints: 45 originals for k = 50).
Output CSV columns: seed, shots, label, patch_id, orig_id, group_id, rank
  (rank = position in the class's round-robin order for that seed; the k-shot set is rank < k)
"""
import argparse, csv, random, sys
from collections import defaultdict, OrderedDict
from pathlib import Path


def class_orders(rows, seed):
    """label -> ordered list of (patch_id, orig_id, group_id), one entry per original, round-robin over groups."""
    pool = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # label -> group -> orig -> [patch rows]
    for r in rows:
        if r['split'] == 'train' and r['pure'] == '1' and r['copy'] == '0':
            pool[r['label']][r['group_id']][r['orig_id']].append(r['patch_id'])
    orders = {}
    for label in sorted(pool):
        rng = random.Random(f'{seed}|{label}')
        queues = []
        for g in sorted(pool[label]):
            origs = sorted(pool[label][g])
            rng.shuffle(origs)
            queues.append((g, [(rng.choice(sorted(pool[label][g][o])), o) for o in origs]))
        rng.shuffle(queues)
        order = []
        while any(q for _, q in queues):
            for g, q in queues:
                if q:
                    pid, o = q.pop(0)
                    order.append((pid, o, g))
        orders[label] = order
    return orders


def build(patches_csv, shots, seeds):
    rows = list(csv.DictReader(open(patches_csv, newline='')))
    out = []
    for seed in seeds:
        orders = class_orders(rows, seed)
        for k in shots:
            for label, order in orders.items():
                for rank, (pid, o, g) in enumerate(order[:k]):
                    out.append(OrderedDict(seed=seed, shots=k, label=label, patch_id=pid, orig_id=o,
                                           group_id=g, rank=rank))
    return out


def load_subsets(path, k, seed):
    """Set of patch_id in the k-shot subset for this seed."""
    return {r['patch_id'] for r in csv.DictReader(open(path, newline=''))
            if int(r['shots']) == k and int(r['seed']) == seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patches', type=Path, default=Path('data/patches_v2.csv'))
    ap.add_argument('--out', type=Path, default=Path('data/fewshot_v2.csv'))
    ap.add_argument('--shots', type=int, nargs='+', default=[1, 5, 10, 50])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    a = ap.parse_args()
    out = build(a.patches, a.shots, a.seeds)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # summary: per class, shots actually available and distinct groups at each k (seed 0)
    s0 = defaultdict(lambda: defaultdict(set))
    n0 = defaultdict(lambda: defaultdict(int))
    for r in out:
        if r['seed'] == a.seeds[0]:
            s0[r['label']][r['shots']].add(r['group_id'])
            n0[r['label']][r['shots']] += 1
    print(f"{'label':18s}" + ''.join(f'{f"k={k}":>12s}' for k in a.shots) + '   (shots / distinct groups, seed %d)' % a.seeds[0])
    for label in sorted(s0):
        print(f'{label:18s}' + ''.join(f'{f"{n0[label][k]}/{len(s0[label][k])}":>12s}' for k in a.shots))
    print(f'wrote {len(out)} rows -> {a.out}')


if __name__ == '__main__':
    sys.exit(main())
