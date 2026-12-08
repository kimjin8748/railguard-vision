# Box-masking diagnostic (D5)

**Question:** can defect and normal still be told apart when the annotated boxes are erased? If so, label cues remain outside the boxes (background, source, framing) and a model can take that shortcut. Code: `src/bbox_mask.py`; check: `python tests/test_bbox_mask.py`.

## 1. Method

| Item | Decision | Reason |
|---|---|---|
| Data | `pure == 1`, `copy == 0` of `patches_v2.csv`. Train on train, evaluate on val. Test is not used | same condition as config `locked.filters`. Test is used only once, in C6 |
| Masking defect patches | all boxes in `boxes_in_crop` are filled with the ImageNet mean colour `(124, 116, 104)` (on the 128px crop, before resizing to 224) | 0 after normalisation = same fill value as occlusion (`src/xai.py`). Black would mix with the black-border cue |
| Masking normal patches | pick a random defect patch of the same split and **borrow its box layout**, filling the same sizes and positions | so that the position and size of the grey area alone cannot tell defect from normal (role split D5, PATCHES.md section 3) |
| Classifier | frozen ImageNet ResNet-50 features (`IMAGENET1K_V1`, M2 weights), 2048-d -> standardise -> logistic regression (`class_weight='balanced'`). C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1} chosen by **5-fold cross-validation over train groups** (val is not seen) | same features as the M2 probe of the real experiments, so it measures the "cues M2 can use" |
| Metric | val **balanced accuracy** = (defect recall + normal recall) / 2. **Chance = 0.5** (independent of class imbalance). 95% CI: 2,000 bootstrap draws over group_id | there are only 10 val groups, so one group can move the score a lot (same unit as C2) |
| Per class | one classifier (all defects vs normal). Score of class k = val defect patches of k vs all val normal patches **masked with the box layout of k** | box size and position differ by class (e.g. Wheel-burn is large), so normals must be masked with the same class layout |
| Baseline | the same procedure run once more **without masking** | shows that 0.5 under masking is not due to a weak classifier (unmasked it should be high) |

**Decision rule:** pass (no cue outside the boxes) if the lower CI bound without masking is above 0.5 (the classifier can see defects) and the masked CI includes 0.5. A class whose masked score is clearly above 0.5 has a cue outside the boxes and is looked at together with the D6 XAI results and the C7 source-imbalance analysis.

## 2. Run

```
python src/bbox_mask.py <data path> <patches_v2.csv> --out d5_bbox_mask.json --cache d5_feats.npz
```

About 15,600 forward passes (train 11,550 + val 4,018). A few minutes on a Colab T4, about 25 minutes on 8 CPU threads. With `--cache` the features (about 120 MB) are saved, so a rerun that only changes the classifier takes seconds. The result JSON goes to Drive `railguard/results/xai/`.

## 3. Results

### Second run (2026-11-25, CPU, seed 0): main result

C was chosen by 5-fold cross-validation over train groups (unmasked C = 0.001, masked C = 0.01). val balanced accuracy with 95% group-bootstrap CI in brackets. 216 val normal patches.

| | defect n | unmasked | boxes masked |
|---|---|---|---|
| train cross-validation (5-fold, by group) | 4,486 | 0.687 | 0.585 |
| **all val** | 821 | **0.664** [0.58, 0.71] | **0.541** [0.43, 0.58] |
| Corrosion | 137 | 0.740 [0.32, 0.79] | 0.614 [0.22, 0.64] |
| Cracks | 80 | 0.675 [0.55, 0.72] | **0.659** [0.47, 0.73] |
| Flakings | 161 | 0.611 [0.48, 0.76] | 0.531 [0.44, 0.57] |
| Joints | 9 | 0.553 [0.32, 0.68] | 0.516 [0.39, 0.59] |
| Missing-fastener | 22 | 0.649 [0.60, 0.83] | 0.557 [0.46, 0.90] |
| Shelling | 127 | 0.662 [0.55, 0.69] | 0.572 [0.41, 0.71] |
| Spalling | 176 | 0.669 [0.55, 0.75] | 0.562 [0.45, 0.61] |
| Squats | 46 | 0.614 [0.59, 0.75] | 0.476 [0.37, 0.80] |
| Wheel-burn | 63 | 0.664 [0.55, 0.80] | 0.497 [0.36, 0.60] |

**Decision: mostly passed, Cracks needs care.**
- Unmasked the score is 0.664 with a lower CI bound of 0.58, so this classifier clearly separates defect from normal when the defect is visible (the baseline holds).
- With boxes masked it drops to 0.541 and the CI includes 0.5. About 3/4 of the margin above chance disappears (0.164 -> 0.041), so **the defect/normal cues are mostly inside the annotated boxes.**
- For reference, the linear-model value **0.53–0.56** that A measured when fixing the normal-patch rule (rail rule, PATCHES.md section 1) is in a similar range. It is not the same measurement, though: A used 16×16 pixels and 4 statistics as features, grey (127) masking and a sample of 1,500 defects, with no unmasked baseline. So this is not a like-for-like comparison; it only says that A's conclusion (unlike 70.7% under a random normal rule, the rail rule leaves almost no cue outside the box) **also comes out similarly with other features (raw pixels)**.
- In train cross-validation, however, 0.585 remains under masking, a small cue. It shows only on the larger train sample and is not detected by the val CI.
- **Cracks barely changes when masked (0.675 -> 0.659).** In the first run too, only masked Cracks had a CI above 0.5 (0.613 [0.55, 0.67]). Cracks seem to continue outside the box, or traces remain around the thin box; D6 checks this together with the pointing game for Cracks.
- Corrosion (3 val groups) and Joints (9 patches) have CIs too wide to interpret.
- We think the baseline itself stays at only 0.66–0.69 because of contaminated normal patches (24% of judgeable normals show traces of defects, PATCHES.md section 6) and the definition of a normal patch as "rail near a defect". It is also the limit of fixed features + a linear classifier, so this diagnostic speaks only about "cues a linear probe can use".
- **Missing control** (suggested by Sunghyun): the unmasked value of 0.664 is low, so the test behind "no cue outside the box" has little power. A control that masks **the same area outside the box** in defect patches and compares the drop with box masking would make the decision firmer. It was not part of this PR and can be done separately if needed.

### First run (C fixed at 1): decision withheld, kept for the record

Unmasked 0.627 [0.52, 0.66], masked 0.533 [0.46, 0.56]. The baseline was too low (overfitting from weak regularisation) to interpret the masked result. The second run chooses C by train cross-validation.

## 4. Limits

- Only one feature extractor, ImageNet ResNet-50. Other models (DINO, CLIP) may use other cues, but D5 is a diagnostic of cues left in the data, so we considered one model enough. If needed, D6 can feed the same masked inputs to each model.
- Boxes are those of the annotator. A real defect outside the box (24% contaminated normal patches, PATCHES.md section 6) also counts as a "cue outside the box".
- Resizing is bilinear. It will be replaced by the B1 preprocessing function once that exists.
