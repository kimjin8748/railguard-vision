# Patch list (decision record of part A)

`patches_v2.csv` is **the frozen patch list used by every experiment** (split: `split_v2.csv`). The file is not in git but in Drive `railguard/patches/`. The commands below recreate the same file at any time.

```
python -I src/make_split.py <data path> data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
python -I src/patches.py <data path> --split data/split_v2.csv --with-copies --out data/patches_v2.csv
```

| File | Content | sha256 |
|---|---|---|
| `split_v2.csv` (git) | **Current split.** 84 groups with duplicate videos merged (train 57 / val 13 / test 14) | `09c36e482b72530cc566c7d39b22ee78af30ee2870ca47146378458821e81d6b` |
| `patches_v2.csv` (Drive) | **Frozen.** From split_v2, 128px, rail rule (tightened in A9), Roboflow copies included (30,760 rows) | `8cc621e7034706105773b58b3f429bc23cc4c267fd87bb4571b863a3400f8705` |
| `split_v1.csv`, `patches_v0*/v1*.csv` | earlier versions, kept for the record, not used in experiments | — |

The frozen file was verified by an independent script that recomputed all 30,760 rows from the original labels (crop range, box list, `pure`, `occupancy`, black border, no box overlap for normal patches, consistency of split, group and copy).

## 1. Decisions and reasons

| Item | Decision | Reason |
|---|---|---|
| **split_v2** | 12 pairs of identical videos under different names (`data/dup_videos.csv`) are merged into one group each, then re-split. Each class is steered into at least 3 groups in val and test (`--min-groups 3`) | in split_v1 the same videos, renamed by re-sharing over WhatsApp (even frame numbers match), were split between train and val/test: WA0014 (109 test images) = WA0017 (train), WA0019 (26 test) = WA0016 (train), WA0007 (45 val) = WA0005 (train), WA0003 (38 val) ≈ WA0004 (train). **29% of test and 24% of val were images whose video was also in train**. In a dHash nearest-neighbour check, val/test images at distance 0 went from 24 (split_v1) to 0 (split_v2). A 256-bit check invariant to rotation and flipping (`eda/near_dup_check.py`) finds exactly these 12 pairs in split_v1 (positive control) and 0 pairs in split_v2 |
| patch size | **128px** (resized to 224 for the model) | 112px gives 5–10% more pure patches, but the share with occupancy of 50% or more rises to 82% for Wheel-burn (66% at 128px) and 63% for Corrosion (46%), making the pointing game almost impossible for large defects. 160px increases mixed patches and black-border rejects |
| defect patches | one per box, centre shifted randomly by up to 32px from the box centre | if the defect is always central, a model that "looks only at the middle" scores in the pointing game (team document #3) |
| normal patches | **rail rule**: estimate the rail axis (PCA) from the centres of rail-surface defect boxes around a defect (within 2.5 patches), and take a place **on the axis** 128–320px along it from the defect that overlaps no box. Skip if the axis is uncertain (centres spread less than 0.5 patch along it, or a centre more than 0.4 patch off the axis = two rails or a curve). If surrounding boxes cannot fix the axis, use the long axis of that defect box only if it is elongated (long ≥ 2 × short, ≥64px, not Cracks). One per 3 defect boxes, at most 2 per image | with a random rule normal patches are mostly ballast and sleepers, and a simple linear model separates defect/normal with 70.7% even with all boxes masked. The rail rule gives 0.53–0.56 (4 seeds, chance 50%) (team document #1). The first rule (direction from all boxes of the image, box long axis on failure) was tightened because the A9 visual check found about 14 of 60 (23%) off the rail (ballast, sleepers, fasteners, buildings); after tightening, a sample of 60 taken the same way had 5 ballast (8%, by the A9 criteria). The price: normal patches (pure train) fell from 2,097 to 1,289 and most photo-source normals are gone |
| black border | drop if 5% or more of pixels are nearly black (grey < 10) | removes resize border bands (all origins) and rotation-augmentation corners (original train) alike (#16) |
| invalid boxes | a box with a side under 2px makes no defect patch (normal patches still avoid it) | the release has 2 boxes 0.27px and 0.5px high, which would give a defect label to a patch with no visible defect. Boxes of 3px and more are kept, since real small cracks form a continuum there |
| single vs multi-label | **Option A: train and mainly evaluate on pure patches (no box of another class).** Mixed patches are kept for a secondary evaluation | multi-label (option B) would change the metrics, CLIP and few-shot definitions of every part and does not fit the "9 classes + normal" classification of the proposal. Counted in originals, every class except Joints (43) fills 50-shot (#10) |
| Roboflow copies | the file has patches of the other 2 copies of the same original **for train only** (`copy` 1, 2). **Not used in experiments (team decision 11/24, config PR #2 `filters.train`)** | copies only rotate or re-expose the same original and add little. All label budgets (1-shot to all) need the same condition (`copy == 0`) for a clean curve, which also matches "no augmentation" of the probe. The price is a smaller all budget (e.g. Joints 54, Missing-fastener 127). val and test never had copies |
| Joints | **kept but marked as "too few samples"** | pure patches: 9 in val (2 groups), 9 in test (3 groups). Very wide confidence intervals. Augmentation does not add evaluation samples |
| Broken-rail | excluded (earlier decision) | 46 boxes |

## 2. Columns

| Column | Meaning |
|---|---|
| `patch_id` | ID based on the row number |
| `image_path` | image path relative to the data root |
| `group_id`, `split` | group and split of split_v2 (merged groups look like `vid:A+B`) |
| `source` | video / photo / web |
| `crop_x`, `crop_y`, `crop_size` | top-left of the crop in image pixels and side length (128) |
| `label` | class name or `normal` |
| `boxes_in_crop` | all boxes overlapping the crop, `classid:x0,y0,x1,y1` (crop coordinates, clipped to the crop) joined with `;`. Empty for normal patches. Class ids are the original dataset numbers and **0 is Broken-rail** (excluded class). 31 patches contain an id 0 box, all with `pure == 0`. Since model output 0 means normal, the secondary evaluation of mixed patches must remove id 0 boxes from the accepted answers |
| `aug_flag` | 1 if from the original train folder (Roboflow augmented) |
| `orig_id` | original image name. **Copies of the same original share it** |
| `copy` | 0 = representative image of the split, 1 and 2 = extra copies (train only) |
| `pure` | 1 = no box of another class in the crop (1 for normal patches) |
| `occupancy` | share of the crop covered by boxes of the same class = chance baseline of the pointing game |

## 3. How each part uses it

| Purpose | Filter |
|---|---|
| **training (100%)** | `split == train and pure == 1 and copy == 0` (team decision: copies unused) |
| **few-shot sampling** | **do not sample yourself, use `data/fewshot_v2.csv`** (section 5), so that every model sees the same subset |
| **main val/test evaluation** | `split in (val, test) and pure == 1` (val and test have no copies) |
| **secondary evaluation (mixed scenes)** | `split == test and pure == 0`. Correct if the prediction is one of the classes in `boxes_in_crop` (id 0 = Broken-rail excluded) |
| **pointing game** | only defect patches with `occupancy < 0.5`. Report the number excluded per class. Baseline is `occupancy` |
| **box-masking diagnostic** | mask the boxes of `boxes_in_crop`. Normal patches borrow the box positions of a defect patch and mask the same places |

Every model uses the same training augmentation (B1 shared script). Flips, 90° rotations and mild brightness changes are used; arbitrary-angle rotation (black corners), strong colour jitter, grayscale (colour cue of Corrosion and Wheel-burn) and defect cut-and-paste are not.

## 4. Counts

**Pure patches (`copy == 0`, the unit of the main experiments)** and the number of extra copy patches for training. Brackets give the number of groups containing the class.

| Class | train | val | test | extra train copies (all) |
|---|---|---|---|---|
| Corrosion | 964 | 137 (3) | 275 (3) | 2,152 |
| Cracks | 444 | 80 (5) | 147 (3) | 1,885 |
| Flakings | 584 | 161 (4) | 174 (3) | 1,745 |
| Joints | 54 | 9 (2) | 9 (3) | 155 |
| Missing-fastener | 127 | 22 (3) | 15 (4) | 244 |
| Shelling | 894 | 127 (5) | 413 (4) | 2,162 |
| Spalling | 509 | 176 (7) | 109 (7) | 1,668 |
| Squats | 342 | 46 (4) | 53 (4) | 1,405 |
| Wheel-burn | 568 | 63 (7) | 78 (6) | 1,716 |
| normal | 1,289 | 216 (5) | 377 (8) | 1,758 |

30,760 rows in total: 15,870 representative images, 7,472 of copy 1, 7,418 of copy 2. For the share of mixed (`pure == 0`) defect patches and occupancy see the body of PR #1.

**Few-shot candidate pool** (train, `pure == 1`, `copy == 0`): originals / groups

| Corrosion | Cracks | Flakings | Joints | Missing-fastener | Shelling | Spalling | Squats | Wheel-burn | normal |
|---|---|---|---|---|---|---|---|---|---|
| 455 / 9 | 263 / 15 | 302 / 15 | **43** / 8 | 95 / 22 | 439 / 18 | 327 / 23 | 277 / 23 | 435 / 19 | 1,124 / 28 |

With fewer groups than k, "every shot from a different group" is impossible (50-shot for all classes; Joints is already borderline at 10-shot). So shots are spread as far as possible by drawing one per group in turn. **Joints 50-shot uses all 43 originals.** Corrosion has only 9 train groups, so from 10-shot on some groups give 2 or more.

## 5. Few-shot list (`data/fewshot_v2.csv`, A6)

A **fixed list** made by `src/fewshot.py` (in git). Every part picks its k-shot training data from this file.

```
python -I src/fewshot.py                      # data/patches_v2.csv -> data/fewshot_v2.csv (seeds 0-9, k = 1, 5, 10, 50)
```
```python
import sys; sys.path.insert(0, 'src')
from fewshot import load_subsets
ids = load_subsets('data/fewshot_v2.csv', k=5, seed=3)          # set of patch_id (10 classes × 5)
train = patches[patches.patch_id.isin(ids)]
```

| Rule | Content |
|---|---|
| candidates | `split == train`, `pure == 1`, `copy == 0`. 9 defect classes + normal |
| 1 shot | 1 patch from 1 original (`orig_id`). No original is drawn twice |
| group spread | per class the group order is shuffled and one original is drawn per group in turn; when a group is used up, continue with the rest |
| nesting | for the same seed 1-shot ⊂ 5-shot ⊂ 10-shot ⊂ 50-shot (the curve depends less on sampling luck) |
| seed | each seed draws different originals (1 of 50 shared between the 5-shot sets of seeds 0 and 1) |
| short classes | Joints 50-shot = 43 (all originals). Corrosion has 9 groups, so 2 per group from 10-shot on |

Columns: `seed, shots, label, patch_id, orig_id, group_id, rank` (k-shot set = `rank < k`). Generation is deterministic; candidate conditions, no duplicate originals, sizes, group spread and nesting were all checked and passed.

## 6. Known limits (to be stated in the report as they are)

- **Classes with few groups:** on pure patches Joints has 2 val and 3 test groups, Corrosion 3 each. Group-bootstrap intervals are wide, so the result tables mark them.
- **Share deviations in split_v2:** merging groups and requiring group counts makes the box shares less even than in split_v1 (e.g. Corrosion test 24%, Spalling val 22%).
- **Selection bias:** using only pure patches drops scenes dense with defects. The secondary evaluation on mixed patches complements this.
- **Images without a normal patch:** 1,490 of 3,133 images (48%) give none: defects so dense that no rail is free of boxes, or no reliable rail axis (a single small box, fastener or joint photos, two rails close together).
- **Groups of normal patches:** pure normal patches come from only 5 val and 8 test groups (photo sessions and web images mostly dropped). The group-bootstrap intervals of the normal class widen, and nearly all normal patches are from video.
- **Exposure:** washed-out patches make up 18% of normal, 31% of Flakings, 18% of Spalling, 17% of Cracks and 17% of Squats. This is no cue for defect vs normal but may be one between defect classes.
- **No normal counterpart for Joints and Missing-fastener:** without position labels of fastenings and joints, pairs such as "clip present vs absent" cannot be built. The tightened rail rule takes almost no normal patches from these photos, so the two classes differ from normal already in source (photo vs video). Their results are quite possibly scene discrimination (#2).
- **Contaminated normal patches (A9 visual check, `data/a9_normal_review.csv`):** one person judged 60 random patches (20 per split, 1 per image). Criterion: "silvery lengthwise texture is normal; wavy or crosswise texture, pits or stains are a problem".

  | Judgement | Count |
  |---|---|
  | clean | 14 |
  | clear defect traces (pits, large stains, black lengthwise lines, etc.) | 10 |
  | a few black dots | 17 |
  | washed out, cannot judge | 10 |
  | ballast (off the rail) | 5 |
  | rail side or rail shot crosswise (judgement withheld) | 4 |

  Of the 41 judgeable rail surfaces, **10 have clear defect traces (24%, 95% CI 14–39%)**, and **27 (66%, 51–78%)** if black dots are included. So `normal` in this data is not "rail without a defect" but **"rail near a defect where the labeller drew no box"**. At this resolution we could not tell how many black dots are real defects (early Squats or Spalling) and how many are dust or compression noise. **We use 24% as the main contamination figure and 66% only as an upper bound.** No box drawn by the labeller has a short side under 8px inside the 128px crop (lowest 5%: Cracks 11, Spalling 12, Squats 15, Shelling 18px), while the black dots are mostly a few px, i.e. below the labelling standard of this data. Off-rail (ballast) is 5/60 (8%, 4–18%).

  Effect on interpretation: part of the defect↔normal confusion is label noise, not model error. So (1) defect↔normal confusion and confusion between defect classes are reported separately, and (2) some misclassified normal patches are re-checked with this criterion. Normal precision and recall are interpreted assuming their ceiling is below 100%.
- **Invalid boxes:** 2 boxes with a side under 2px were excluded from defect patches.
- **Representative images are augmented too:** the release has no unaugmented version of originals from the original train folder, so even the representative image (`copy == 0`) is a copy with rotation and exposure changes.

## 7. Original split for the A7 leakage comparison (`data/split_orig.csv`, `patches_orig.csv`)

A list that uses the released train/valid/test folders as the split. To build it (no images needed, a few seconds):

```
python -I src/orig_split.py --patches <patches_v2.csv> --out-patches patches_orig.csv
```

- `split_orig.csv`: `split_v2.csv` with only `split` replaced by the folder the image was released in (train → train, valid → val, test → test). Groups unchanged.
- `patches_orig.csv`: the 15,870 `copy == 0` rows of `patches_v2.csv` with `split` replaced the same way. Crops, labels, `patch_id` and other columns equal patches_v2, so a difference between results on the two lists comes only from "which images went into train/val/test". sha256 `553ef5ec7005bba829a8e4c617d4b1bd1ad6df1a6ad2a81f583bca1021a8de5b`, 3,594,695 B. Confirmed that crops, labels and splits equal on every row a list newly built by `src/patches.py` from `split_orig.csv`.
- Copies (`copy` 1, 2) are not used, as in the main experiments.
- It goes into `src/eval.py` (C2) as is with `--patches patches_orig.csv`.

| | train | val | test |
|---|---|---|---|
| images | 2,227 | 606 | 300 |
| images sharing a group with train | — | 602 (576 video + 26 photo session) | 300 (289 video + 11 photo session) |
| pure patches | 5,790 | 1,800 | 872 |

Pure patches per class (groups):

| Class | train | val | test |
|---|---|---|---|
| Corrosion | 923 (15) | 274 (13) | 179 (11) |
| Cracks | 433 (23) | 156 (16) | 82 (12) |
| Flakings | 637 (21) | 204 (17) | 78 (13) |
| Joints | 60 (11) | 8 (3) | 4 (2) |
| Missing-fastener | 141 (28) | 18 (6) | 5 (4) |
| Shelling | 992 (21) | 294 (20) | 148 (15) |
| Spalling | 525 (33) | 193 (26) | 76 (19) |
| Squats | 305 (30) | 96 (19) | 40 (17) |
| Wheel-burn | 493 (31) | 135 (22) | 81 (19) |
| normal | 1,281 (40) | 422 (30) | 179 (20) |

**Caution when interpreting:** in the original split all train images are Roboflow augmentations while val and test are unaugmented originals. In split_v2, val and test mix images from the original train folder (augmented) and from the original valid/test folders (originals). So the score difference between the original split and split_v2 contains, besides leakage, a "difference in augmentation of training and evaluation images". The report states that we cannot separate the two.
