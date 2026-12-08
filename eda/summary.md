# EDA of the main dataset (2026-11-19)

Subject: `rail defects detection.yolov8/rail defects detection.v18i.yolov8/` (Roboflow v18 export)
Reproduce: `python -I eda/stats.py <data path>`, `python -I eda/viz.py <data path> eda`

## 1. Structure
- **No `data.yaml`** -> class names were fixed by matching Table 2 of the paper (section 3 below)
  - Paper: Mordia & Verma, "Multi-class rail defect detection using advanced artificial intelligence", *High-speed Railway* (2026), doi:10.1016/j.hspr.2026.03.002 (open access)
  - Collection: 45 videos taken with a Galaxy S21 FE mounted on a vehicle on North Western Railways (Jodhpur), India; original 1080×2400; one annotator
- Resolution: all 640×640 (Roboflow resize; black borders from rotation/shear augmentation)
- The paper says "split by video, augmentation on train only, 80/12/8 (6070/910/607)", but **the Mendeley release is not like that** (different split sizes, and videos span all splits, section 2). The "pre-augmentation" numbers in Table 2 of the paper also match totals that include the augmented train (×3)

| split | images | labels | originals (augmentation removed) |
|---|---|---|---|
| train | 6,781 | 6,691 | 2,227 (3 copies per original) |
| valid | 606 | 616 | 606 |
| test | 310 | 310 | 300 |

- The 140 files with `(1)` (110 images, 30 labels) are byte-identical duplicates -> dropped. Every image-label mismatch in the release comes from these duplicates; the originals are paired
- 34 empty label files

## 2. ⚠️ Data leakage
- About 90% of the images are **video frames** (`<video>_mp4-<frame number>`), from only 36 videos
- **All 36 videos span train/valid/test** -> adjacent frames sit in both train and test
- Using the released split inflates test performance -> **it has to be re-split by video**

## 3. Class distribution (train, augmentation included)
Class names = the 10 classes of the paper in alphabetical order. The box totals per id (train+valid+test) match Table 2 of the paper exactly for all 10.

| id | name | total (paper) | train boxes | train images | median box area | judged from samples |
|---|---|---|---|---|---|---|
| 0 | Broken-rail | 138 | 138 | 75 | 5.6% | really a break. **In train only**, from a different source |
| 1 | Corrosion | 6,028 | 5,241 | 1,578 | 2.1% | rust band on the head side, correct |
| 2 | Cracks | 4,855 | 4,199 | 1,781 | 0.26% | ⚠️ very small dots rather than cracks. Label quality doubtful |
| 3 | Flakings | 4,737 | 4,190 | 1,590 | 0.68% | small flaking on the head |
| 4 | Joints | 396 | 363 | 288 | 1.8% | joint gap, correct |
| 5 | Missing-fastener | 510 | 480 | 357 | 2.1% | clip gone, only the insert left |
| 6 | Shelling | 6,245 | 5,501 | 2,069 | 0.38% | small flaws on the head corner |
| 7 | Spalling | 4,945 | 4,336 | 2,195 | 0.29% | black dots and scratches |
| 8 | Squats | 3,654 | 3,208 | 2,115 | 0.61% | hard to tell apart |
| 9 | Wheel-burn | 4,041 | 3,561 | 2,427 | 3.1% | wide discoloured patch, correct |

```yaml
names: [Broken-rail, Corrosion, Cracks, Flakings, Joints, Missing-fastener, Shelling, Spalling, Squats, Wheel-burn]
```

- In valid/test, class 4 has only 19/8 images and class 5 only 15/7
- 30% of images have 6 or more boxes, so defects are dense -> little room to cut normal patches
- Boxes of classes 2, 6, 7 are about 32px squares at 640px

Samples: `eda/class_<k>.jpg` (top row: red = that class, yellow = other classes / bottom row: the largest boxes enlarged)

## 4. Re-split (split_v1, final)
`python -I src/make_split.py <data path>` -> [data/split_v1.csv](../data/split_v1.csv) (columns: image, label, split, group, source, classes; paths relative to the data root)

- One augmented copy per original; `(1)` duplicates and unlabelled images excluded -> **3,133 images / 96 groups**
- Groups: 36 videos = video id; 208 phone photos = capture sessions cut where the gap exceeds 30 seconds (19); the remaining 41 web images = one group each
  - A first cut at 5 minutes put 65% of Joints and Missing-fastener in one session, so it was reduced to 30 seconds
- Random search over groups (20,000 trials) to bring the per-class box share close to 70/15/15. Self-check: no group spans splits, no duplicate originals

| | train | val | test |
|---|---|---|---|
| groups | 68 | 15 | 13 |
| images | 2,315 (74%) | 350 (11%) | 468 (15%) |
| 0 Broken-rail | 34 | 3 | 9 |
| 1 Corrosion | 1,721 | 326 | 487 |
| 2 Cracks | 1,362 | 353 | 341 |
| 3 Flakings | 1,353 | 344 | 247 |
| 4 Joints | 122 | 17 | 15 |
| 5 Missing-fastener | 134 | 36 | 20 |
| 6 Shelling | 1,914 | 255 | 407 |
| 7 Spalling | 1,456 | 263 | 337 |
| 8 Squats | 1,114 | 148 | 254 |
| 9 Wheel-burn | 1,231 | 205 | 231 |
(numbers = box counts = defect patch counts)

Remaining limits: only augmented copies exist, so rotation/brightness changes are mixed in. Whether the same place was filmed again in another video cannot be checked from names alone

## 5. To decide (proposal)
1. ~~Re-split by video~~ -> done (section 4)
2. **Exclude Broken-rail (0)**: few, in train only, and from another domain
3. **Patches**: cut a fixed size (e.g. 96–128px) centred on the box with context margin, then resize to 224. Normal patches come from the rail head where they do not overlap a box
4. **1% labels**: classes 4 and 5 would have only 1–3 images at 1% -> instead of ratios, run **1/5/10/50-shot per class** + 100%
5. The 6 surface classes (Cracks, Flakings, Shelling, Spalling, Squats + part of Corrosion) are small, alike and labelled by one annotator -> label noise may drive fine-grained results. Options: **(a) keep 10 classes / (b) merge into 6: Surface-defect, Corrosion, Wheel-burn, Joints, Missing-fastener, Normal**. Decide after the first results
6. Talking point: the paper says video-level split, but the release has frame leakage -> our video-level re-split is what sets the experiment design apart
