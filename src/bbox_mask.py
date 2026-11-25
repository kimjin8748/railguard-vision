"""D5 bbox masking diagnostic: is there defect-vs-normal signal left OUTSIDE the annotated boxes?

Every box of a defect patch is filled with the ImageNet mean colour; every normal patch is filled at a
box layout borrowed from a defect patch of the same split, so "where the grey is" carries no label.
A logistic regression on frozen ImageNet ResNet-50 features (the M2 backbone) then learns defect vs
normal on masked train patches and is scored on masked val patches. Balanced accuracy near 0.5 = no
label signal outside the boxes; clearly above 0.5 = context (background, source, framing) still tells
the classes apart. The same pipeline without masking is reported as a sanity check (it should be high).
Per class: class-k defects vs val normals masked with class-k layouts. Decisions: docs/BBOX_MASK.md.

Usage: python src/bbox_mask.py <data_root> <patches_v2.csv> --out d5_bbox_mask.json [--cache d5_feats.npz]
Needs torch, torchvision, pillow, numpy, scikit-learn.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MEAN_RGB = (124, 116, 104)  # ImageNet mean x 255 -> 0 after normalization (same fill as xai.occlusion_map)
NORM = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
INPUT = 224
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # inverse L2 strength, chosen by group k-fold on train only (val unseen)


def fit(X, y, groups, folds=5):
    """Standardize + logistic regression; C picked by balanced accuracy over GroupKFold of train groups."""
    cv = list(GroupKFold(n_splits=folds).split(X, y, groups))
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=cv, scoring='balanced_accuracy', class_weight='balanced', max_iter=5000))
    clf.fit(X, y)
    lr = clf[-1]
    return clf, {'C': float(lr.C_[0]), 'cv_balanced_acc': float(lr.scores_[1].mean(axis=0).max()),
                 'cv_by_C': {str(c): float(s) for c, s in zip(CS, lr.scores_[1].mean(axis=0))}}


def masked_crop(root, row, layout=None):
    """128 px crop of the patch, boxes of `layout` ('cls:x0,y0,x1,y1;...' in crop pixels) filled with
    the mean colour, resized to the model input. layout=None -> unmasked."""
    x, y, s = int(row['crop_x']), int(row['crop_y']), int(row['crop_size'])
    im = Image.open(Path(root) / row['image_path']).convert('RGB').crop((x, y, x + s, y + s))
    if layout:
        draw = ImageDraw.Draw(im)
        for part in layout.split(';'):
            x0, y0, x1, y1 = map(float, part.split(':')[1].split(','))
            draw.rectangle([math.floor(x0), math.floor(y0), math.ceil(x1) - 1, math.ceil(y1) - 1], fill=MEAN_RGB)
    # ponytail: bilinear resize; switch to B1's preprocessing function once it exists
    return im.resize((INPUT, INPUT), Image.BILINEAR)


def borrow_layouts(normals, donors, rng):
    """One donor box layout per normal patch, drawn with replacement from `donors` (defect rows)."""
    pick = rng.integers(len(donors), size=len(normals))
    return [donors[i]['boxes_in_crop'] for i in pick]


def balanced_acc(y, p):
    return 0.5 * (float((p[y == 1] == 1).mean()) + float((p[y == 0] == 0).mean()))


def group_ci(y, p, groups, n_boot=2000, seed=0):
    """95% percentile CI of balanced accuracy, resampling whole groups (videos / photo sessions).
    Resamples that draw only one side (no defect or no normal) are skipped and counted."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals, skipped = [], 0
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug))])
        if y[pick].min() == y[pick].max():
            skipped += 1
            continue
        vals.append(balanced_acc(y[pick], p[pick]))
    lo, hi = (np.quantile(vals, [0.025, 0.975]) if vals else (np.nan, np.nan))
    return {'low': float(lo), 'high': float(hi), 'skipped_resamples': skipped}


def score(y, p, groups, n_boot, seed):
    return {'n_defect': int(y.sum()), 'n_normal': int((y == 0).sum()),
            'balanced_acc': balanced_acc(y, p),
            'defect_recall': float((p[y == 1] == 1).mean()), 'normal_recall': float((p[y == 0] == 0).mean()),
            'ci95': group_ci(y, p, groups, n_boot, seed)}


@torch.no_grad()
def embed(model, root, jobs, device, batch=64):
    """jobs: list of (row, layout). Returns (len(jobs), 2048) ResNet-50 pooled features."""
    out, t = [], time.time()
    for i in range(0, len(jobs), batch):
        x = torch.stack([NORM(torchvision.transforms.functional.to_tensor(masked_crop(root, r, l)))
                         for r, l in jobs[i:i + batch]])
        out.append(model(x.to(device)).float().cpu())
        if i // batch % 20 == 0:
            print(f'  {i + len(x)}/{len(jobs)} ({time.time() - t:.0f}s)', flush=True)
    return torch.cat(out).numpy()


def run(root, patches_csv, seed=0, n_boot=2000, device=None, cache=None):
    rows = list(csv.DictReader(open(patches_csv, encoding='utf-8')))
    split = {s: [r for r in rows if r['split'] == s and r['pure'] == '1' and r['copy'] == '0'] for s in ('train', 'val')}
    rng = np.random.default_rng(seed)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)  # M2 weights
    model.fc = torch.nn.Identity()
    model.eval().to(device)

    def side(rs):
        return [r for r in rs if r['label'] != 'normal'], [r for r in rs if r['label'] == 'normal']

    tr_d, tr_n = side(split['train'])
    va_d, va_n = side(split['val'])
    classes = sorted({r['label'] for r in va_d})

    # all forward passes, deduplicated by key
    jobs = {}
    for name, rs in (('tr_d', tr_d), ('tr_n', tr_n), ('va_d', va_d), ('va_n', va_n)):
        jobs[name + '_raw'] = [(r, None) for r in rs]
    jobs['tr_d_mask'] = [(r, r['boxes_in_crop']) for r in tr_d]
    jobs['tr_n_mask'] = list(zip(tr_n, borrow_layouts(tr_n, tr_d, rng)))
    jobs['va_d_mask'] = [(r, r['boxes_in_crop']) for r in va_d]
    jobs['va_n_mask'] = list(zip(va_n, borrow_layouts(va_n, va_d, rng)))
    for c in classes:
        jobs[f'va_n_mask_{c}'] = list(zip(va_n, borrow_layouts(va_n, [r for r in va_d if r['label'] == c], rng)))
    # features are deterministic for a given patch list + seed, so a cache lets classifier changes rerun in seconds
    feats = dict(np.load(cache)) if cache and Path(cache).exists() else {}
    for k, js in jobs.items():
        if k in feats and len(feats[k]) == len(js):
            continue
        print(f'{k}: {len(js)} patches', flush=True)
        feats[k] = embed(model, root, js, device)
        if cache:
            np.savez(cache, **feats)

    va_label = np.array([r['label'] for r in va_d])
    g_d, g_n = np.array([r['group_id'] for r in va_d]), np.array([r['group_id'] for r in va_n])
    g_tr = np.array([r['group_id'] for r in tr_d + tr_n])
    y_tr = np.r_[np.ones(len(tr_d), int), np.zeros(len(tr_n), int)]
    out = {'settings': {'backbone': 'resnet50 IMAGENET1K_V1 (M2)',
                        'classifier': f'StandardScaler + LogisticRegressionCV(balanced, C in {CS}, GroupKFold(5) on train groups)',
                        'mask_fill': MEAN_RGB, 'input': INPUT, 'seed': seed, 'n_boot': n_boot, 'device': device,
                        'n_train': {'defect': len(tr_d), 'normal': len(tr_n)}, 'n_val': {'defect': len(va_d), 'normal': len(va_n)}}}
    for mode, suffix in (('unmasked', '_raw'), ('masked', '_mask')):
        clf, sel = fit(np.concatenate([feats['tr_d' + suffix], feats['tr_n' + suffix]]), y_tr, g_tr)
        p_d = clf.predict(feats['va_d' + suffix])
        p_n = clf.predict(feats['va_n' + suffix])
        y = np.r_[np.ones(len(va_d), int), np.zeros(len(va_n), int)]
        res = {'train_cv': sel, 'pooled': score(y, np.r_[p_d, p_n], np.r_[g_d, g_n], n_boot, seed), 'per_class': {}}
        for c in classes:
            m = va_label == c
            p_nc = p_n if mode == 'unmasked' else clf.predict(feats[f'va_n_mask_{c}'])
            yc = np.r_[np.ones(m.sum()), np.zeros(len(va_n))]
            res['per_class'][c] = score(yc, np.r_[p_d[m], p_nc], np.r_[g_d[m], g_n], n_boot, seed)
        out[mode] = res
    return out


def report(out):
    for mode in ('unmasked', 'masked'):
        s = out[mode]['train_cv']
        print(f"{mode:9} C={s['C']:g}  train group-CV balanced acc={s['cv_balanced_acc']:.3f}")
    print(f"\nbalanced accuracy, val (95% group-bootstrap CI). 0.5 = no defect-vs-normal signal")
    print(f"{'':18}{'unmasked':>26}{'masked (boxes grey)':>30}")
    keys = ['pooled'] + list(out['masked']['per_class'])
    for k in keys:
        cells = []
        for mode in ('unmasked', 'masked'):
            s = out[mode]['pooled'] if k == 'pooled' else out[mode]['per_class'][k]
            cells.append(f"{s['balanced_acc']:.3f} [{s['ci95']['low']:.2f}, {s['ci95']['high']:.2f}] n={s['n_defect']}")
        print(f"{k:18}{cells[0]:>26}{cells[1]:>30}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('data_root')
    ap.add_argument('patches_csv')
    ap.add_argument('--out', default='d5_bbox_mask.json')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--cache', help='.npz of features; reused if present, written as each set is embedded')
    a = ap.parse_args()
    out = run(a.data_root, a.patches_csv, a.seed, a.n_boot, cache=a.cache)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    report(out)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
