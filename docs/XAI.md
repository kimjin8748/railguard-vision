# XAI (decision record of part D)

The evidence of every model is measured **with the same method and settings**. Shared code is `src/xai.py`, checked with `python tests/test_xai.py`. The patch format follows A's `data/PATCHES.md` (128px crop resized to the 224 model input).

## 1. Decisions and reasons

| Item | Decision | Reason |
|---|---|---|
| **What is explained (D1)** | the **true class**. For wrongly predicted patches the map of the true class is measured too | our question is "does the model decide from the region the annotator marked as defect". Explaining the predicted class would, for low-accuracy models (M1 etc.), compare the map of another class with the true box and break the comparison between models |
| Quantitative map | **occlusion** for all models | Grad-CAM is CNN-only, and attention maps do not depend on the class or reflect the linear probe head. Both are used only as figures (team document #5) |
| Score | how much the **log-odds** of the true class, `z_true − logsumexp(other logits)`, drops when covered (`class_logodds`) | log-odds is monotone in the probability `p`, so it ranks like "how much the true-class probability drops", but it does not saturate as float32 `softmax` does when a confident model reaches exactly 1.0. When saturated, covering anything leaves the score unchanged and the map is all 0 (Sunghyun's review, 11/26). The pointing game uses only **the position of the maximum**, so different log-odds scales between models do not matter. Probability curves (deletion test) use `class_prob` |
| Window, stride | 32px window, 8px stride (25×25 = 625 positions on the 224 input) | the size at which 1–3 windows cover a surface-defect box (30–50px a side, about 50–90px at 224). 626 forward passes per patch |
| Fill value | **0** in the normalised input (= mean colour of each model's normalisation) | covering with black (pixel 0) creates an artificial cue similar to black borders and shadows |
| pointing game | **defect** patches with `occupancy < 0.5` only. A hit if the map maximum is inside any box of the same class. Next to the per-class hit rate report the **chance baseline (mean occupancy)** and the **number excluded**. A **flat map** (max − min ≤ 1e-6) has no maximum, so it is counted as `FLAT` (the `flat` count) rather than a miss and left out of `n`, `hit_rate` and `chance`. The maximum is the **centre** of the 8px plateau (`argmax` would always pick the top-left corner, up to about 7px off) | `data/PATCHES.md` section 3 and team document #3. If a box covers much of the patch any point is a hit, so it is left out of the quantitative evaluation. Normal patches have no box and are excluded |
| faithfulness (deletion test) | cover pixels from the highest map values (mean colour, 10 steps from 0.01 to 1.0), draw the `class_prob` curve and compare its area (AUC) with a **random order** (mean of 5). `gap = auc_random − auc_heat` | `gap > 0` means the map lowers the score faster than random (faithful), ≈ 0 means the same as random (a flat map gives 0 by construction), < 0 means it points at the wrong pixels. `class_prob` because these are probability curves (`class_logodds` has another unit and the curve is hard to read). The same mean-colour fill keeps the condition equal to the pointing game and box masking |
| deletion baseline (diagnosis 11/30) | do not rely on one baseline; report **three together**: ① `gap` (vs random pixels), ② `gap_cell` (vs random 8px cells, the map also deleted in 8px cells), ③ `lerf_minus_morf` (curve deleting least important first − curve deleting most important first) | scattered mean-colour dots break a CNN much faster than deleting one block, so ① changes sign with the sample (M2 seed 0: −0.03 on 640, +0.02 on a sample of 91). ③ compares two orders of the same shape and needs no baseline, ② is a random baseline of matched shape. M2 seed 0, 91 patches: ③ +0.27 (positive in 97% of patches), ② +0.01 (near 0) -> the map has the right direction but cannot be said to beat deleting random cells of the same size |

## 2. Usage

Each part passes a model that maps **input (normalised 224 image) -> logits**. For a linear probe this is backbone and head combined.

Class numbers follow `locked.classes` of `configs/_base.yaml` (0 normal, 1 Corrosion … 9 Wheel-burn). Defects 1–9 equal the original dataset ids in `boxes_in_crop`, so no conversion is needed. id 0 in `boxes_in_crop` is Broken-rail (excluded class), but the pointing game looks only at boxes with the id of the defect patch's class (1–9), so id 0 boxes do not affect the result.

```python
import sys, yaml; sys.path.insert(0, 'src')
from xai import parse_boxes, scale_boxes, class_logodds, class_prob, occlusion_map, pointing_hit, pointing_game, deletion_test
CLASSES = yaml.safe_load(open('configs/_base.yaml', encoding='utf-8'))['locked']['classes']

SPLIT = 'val'                                     # develop on val. 'test' only once, in C6 (--allow-test of C2 eval.py)
patches = patches[(patches.pure == 1) & (patches['copy'] == 0) & (patches.split == SPLIT)]   # patches: patches_v2.csv

results = []
for row, x in patches_and_inputs(patches):        # row: one row of patches, x: normalised input (3, 224, 224)
    if row.label == 'normal' or float(row.occupancy) >= 0.5:
        results.append((row.label, float(row.occupancy), None)); continue   # only counted as excluded
    cls = CLASSES.index(row.label)                # model output index = class id in boxes_in_crop
    heat = occlusion_map(class_logodds(model, cls), x)                     # (224, 224), does not saturate
    boxes = scale_boxes(parse_boxes(row.boxes_in_crop), int(row.crop_size), 224)
    results.append((row.label, float(row.occupancy), pointing_hit(heat, boxes, cls)))
print(pointing_game(results))   # {label: {n, hits, hit_rate, chance, excluded, flat}}

# faithfulness: deletion test on the same heat (one patch)
r = deletion_test(class_prob(model, cls), x, heat)   # {fractions, heat_curve, random_curve, auc_heat, auc_random, gap, lerf_minus_morf, gap_cell, ...}
```

**Always write `patches['copy']` for `copy`.** `patches.copy` is not the column but the DataFrame `copy` method, so `(patches.copy == 0)` is silently always False and leaves 0 rows. With `query()` add `engine="python"` (B1 notice, `split_rows` in `src/data.py`).

Pass the model in `model.eval()` state and, on GPU, `x` on the GPU. Forward passes run in batches of 64; reduce `batch_size` if memory runs out.

## 3. Verification record

| Check | How | Result |
|---|---|---|
| Computation | `python tests/test_xai.py` (synthetic model: a score that looks at one region only) | passed (8). 625 windows, map maximum inside the region, 0 outside, pointing game counts |
| Saturation (fixed before D6) | synthetic model: true logit exceeds the others by 37 or more, so float32 softmax is exactly 1.0 | the `class_prob` map is completely flat -> counted as `FLAT` (not a miss). The `class_logodds` map peaks in the region and hits. Also tested: normal patches (`None`) are not counted as `flat`, log-odds = log(p/(1−p)), choice of the plateau centre |
| Real patches (D2 done criterion) | `python tests/smoke_xai_resnet.py <repo> <data path> patches_v2.csv out.png`: ImageNet ResNet-50, 6 pure test defect patches (one per class) | runs end to end. Maps are smooth and not empty. The ImageNet head explains the ImageNet top-1 class, so the hit rate means nothing |
| Speed | same run, 8 CPU threads | **about 57 s per patch** -> the quantitative evaluation runs on a Colab GPU. GPU time is recorded at the first run |
| Speed (GPU) | `src/xai_run.py`, Colab T4, fp16 autocast, ResNet-type M2 | **about 0.93 s per patch** (625 occlusion + about 60 deletion forwards). 640 val defects in about 10 min |
| Real model check (first D6 run) | recompute val accuracy and macro-F1 (1,037 rows) of M2 fine-tune seed 0 `lr0.0001` (provisional) with the `load_run` model and compare with `result.json` | both agree to 4 decimals (0.6962 / 0.6504), so `load_run`, `load_patch` and the class order match training |

`patches_v2.csv` was regenerated with A's `src/patches.py` and used after confirming that its sha256 equals the frozen one in `data/PATCHES.md`.

## 4. Remaining work

- The deletion test (`deletion_test`) is implemented and checked on a synthetic model (gap > 0.3 for a correct map, < −0.1 for the inverted map, ≈ 0 for a flat map). Real-model results are recorded at the first run with checkpoints. Box masking (D5) is done with `src/bbox_mask.py` (`docs/BBOX_MASK.md`).
- If some model still has a large `flat` count after the saturation fix, it goes into the result table. How often `flat` occurs on real models is recorded at the first run once checkpoints exist.
- Class order and normalisation values are locked in the config (S2). The two things requested for D6 are in B1 PR #16 (`b1-train`, before merge): `from src.train import load_run` -> `model, cfg = load_run(run_dir)` (eval mode, backbone + head, best val weights), and `from src.data import load_patch` -> `load_patch(row, cfg)` (same preprocessing as training; 128→224 is **bicubic without antialias**, `locked.data.resize`). XAI inputs are built with `augment=False`. `xai.py` of this document does not import B1, so it can be merged separately from #16.
- No XAI libraries (grad-cam, captum). This file is enough for occlusion, and the Grad-CAM and attention figures (D9) are only figures, built with a few lines of hooks.

## 5. Execution (`src/xai_run.py`: one run folder -> pointing game + deletion test)

```
python -m src.xai_run --run_dir <railguard>/runs/M2/finetune/all/seed0/lr0.0001 --split val --tag <tag>
```

- First a check gate: val accuracy and macro-F1 are recomputed, and it stops if they differ from `result.json` by more than 0.01. Maps are made only after this gate passes.
- Targets are defect patches (`label != normal`, `copy == 0`, `occupancy < 0.5`); maps use `class_logodds`, the deletion test `class_prob`. Each patch is appended to the CSV at once, so the same command resumes after a Colab disconnect.
- Results are `<railguard>/results/xai/<model>-<mode>-<budget>-seed<n>-lr<lr>-<split>-<tag>.csv` and `_summary.json`. A small trial run is possible with `--per_class 2`.
- By team rule (once, in C6) test needs `--allow_test`. The check gate uses val also for test runs, and a run that already has a test summary is refused (even with another `--tag`).

### M2 fine-tune all, chosen_runs of `selection.json` (lr 1e-4, seeds 0, 1, 2), val (11/30)

```
python -m src.xai_run --run_dir <railguard>/runs/M2/finetune/all/seed{0,1,2}/lr0.0001 --split val --tag chosen
```

640 defect patches each, 0 flat maps (`flat`), all 3 check gates passed. Values are mean ± standard deviation over seeds (seed 0 / 1 / 2).

| Metric | seed 0 / 1 / 2 | mean ± sd | Reading |
|---|---|---|---|
| pointing game hit rate | 0.606 / 0.678 / 0.702 | **0.662±0.041** (chance 0.211) | 3 times chance |
| `gap` (vs random pixels) | −0.027 / −0.108 / −0.046 | −0.060±0.035 | unsuitable baseline (diagnosis 11/30), not used as a result-table metric |
| `gap_cell` (vs random 8px cells) | −0.003 / 0.084 / 0.057 | 0.046±0.036 | near 0, share of positive patches 0.53±0.07 -> cannot be said to beat random deletion of the same size |
| `lerf_minus_morf` | 0.295 / 0.271 / 0.341 | **0.302±0.029** | share of positive patches 0.943±0.008 -> the map has the right direction of importance |

Per-class hit rate (mean ± sd over seeds): Flakings 0.908±0.007, Corrosion 0.864±0.037, Wheel-burn 0.713±0.172 (n=29), Spalling 0.616±0.088, Cracks 0.532±0.090, Shelling 0.517±0.042, Squats 0.434±0.079, Joints 0.667±0.236 (n=6), Missing-fastener n=1 (not interpreted). `lerf_minus_morf` is especially small for Squats (0.136) and Wheel-burn (0.078).

Reading: the model points at the defect far better than chance (pointing), and the high and low values of the map follow importance (LeRF−MoRF). Compared with deleting random cells of the same size, however, the difference is small (gap_cell), so we cannot go as far as "the map picks the important places better than random deletion". Cells with few patches (Missing-fastener, Joints) and with large differences between seeds (Wheel-burn) are left out of the interpretation. This is the result of M2 fine-tune only. Below it is compared with M1 and the M2 probe, and M3, M4 and M5 are run with the same command and appended.

### Model comparison (12/1, chosen_runs of `selection.json`, seeds 0, 1, 2, 640 val defect patches, mean ± sd over seeds)

| Model | val macro-F1 (all) | pointing hit rate | `gap_cell` | `lerf_minus_morf` | share of patches with LeRF>MoRF |
|---|---|---|---|---|---|
| M1 scratch (SmallCNN, lr 3e-4) | 0.493±0.017 | 0.562±0.032 | −0.034±0.027 | 0.185±0.025 | 0.944±0.025 |
| M2 probe (ResNet, lr 1e-2) | 0.523±0.007 | 0.468±0.006 | 0.009±0.013 | 0.167±0.008 | 0.930±0.005 |
| M2 fine-tune (ResNet, lr 1e-4) | 0.654±0.012 | 0.662±0.041 | 0.046±0.036 | 0.302±0.029 | 0.943±0.008 |
| M3b probe (SimCLR ResNet-50, lr 3e-3) | 0.500±0.009 | 0.361±0.006 | −0.021±0.007 | 0.107±0.007 | 0.939±0.005 |
| M4 probe (DINO ViT-S/16, lr 1e-3) | 0.553±0.016 | 0.504±0.011 | 0.008±0.020 | 0.382±0.002 | 0.969±0.004 |
| M4 fine-tune (DINO ViT-S/16, lr 1e-5) | 0.664±0.008 | **0.755±0.033** | 0.040±0.043 | 0.368±0.010 | 0.955±0.010 |
| M5 probe (CLIP ViT-B/16, lr 1e-2) | 0.492±0.004 | 0.458±0.006 | 0.082±0.004 | 0.148±0.003 | 0.904±0.004 |
| M3b fine-tune (SimCLR ResNet-50, lr 3e-5) | 0.651±0.016 | 0.628±0.028 | −0.032±0.017 | 0.222±0.017 | 0.948±0.032 |
| M3a fine-tune (SimCLR ResNet-50, lr 3e-4) | 0.501±0.030 | 0.539±0.028 | −0.028±0.006 | 0.193±0.042 | 0.931±0.014 |

The description of the first three models (M1, M2) is the 12/1 result; the four rows of M3b, M4 and M5 were added on 12/2 (same 640 val defect patches, seeds 0, 1, 2, all 12 runs passed the check gate, 0 flat maps, chance 0.211). Implementation and checks are the same `src/xai_run.py` as for M1 and M2, and `load_run` worked unchanged on these four models.

### M3b, M4, M5 added (12/2)

- **M4 fine-tune (DINO) has the highest hit rate, 0.755±0.033.** Its F1 (0.664) is also the highest, and it locates better than M2 fine-tune (0.662). The lr 1e-5 of M4 fine-tune is the smallest candidate, so the choice sits at the edge of the grid (needs a note in the result table).
- **The M3b probe (SimCLR) has the lowest hit rate, 0.361±0.006.** Above chance (0.211), but below the M2 probe of similar F1 (0.523 -> hit 0.468). In this probe, the representation trained by SSL on rail images uses location cues the least. Its `gap_cell` is also below 0, −0.021±0.007.
- **The M4 probe (0.504) and M5 probe (0.458) are in a similar range to the M2 probe (0.468).** The M5 probe is the only one of these whose `gap_cell` (0.082±0.004) clearly differs from 0, but the value itself is small.
- **`gap_cell` is not distinguishable from 0 for the M3b and M4 probes**, and for M4 fine-tune (0.040±0.043) it varies much between seeds, so as in the previous section we do not claim "better than random cells of the same size". `lerf_minus_morf` is largest for M4 probe and fine-tune (0.38, 0.37) and smallest for M3b (0.107).
- **Per-class hit rate** (seed mean, chance in brackets): Spalling (n 171, 0.130) M3b 0.271 / M4 probe 0.682 / M4 ft 0.856 / M5 0.649. Cracks (n 79, 0.118) 0.118 / 0.312 / 0.688 / 0.127. Corrosion (n 71, 0.368) 0.484 / 0.277 / 0.728 / 0.563. Shelling (n 120, 0.163) 0.106 / 0.392 / 0.717 / 0.239. Flakings (n 120, 0.322) 0.811 / 0.761 / 0.875 / 0.767. Squats (n 43, 0.193) 0.233 / 0.271 / 0.357 / 0.078. Wheel-burn (n 29, 0.312) 0.575 / 0.264 / 0.690 / 0.218.
  - The probe-like models are at chance on Cracks (M3b 0.118, M5 0.127, chance 0.118), and M3b and M5 are below chance on some of Shelling, Squats and Wheel-burn. Only M4 fine-tune is high on Cracks (0.688).
  - Joints (n 6) and Missing-fastener (n 1) are not interpreted.
- Accuracy and location accuracy again do not move together. M3b has an F1 similar to M1 (0.50 vs 0.49) but a lower hit rate (0.36 vs 0.56). Conversely, the two fine-tuned models are high in both F1 and hit rate.
- Limits as in the previous section (3 seeds, val, small n for some classes). The results concern one map (occlusion, window 32, stride 8) and are separate from the ViT attention maps and Grad-CAM figures.

The chance baseline (hit rate) is 0.211 for all three models. All 6 runs passed the check gate, with 0 flat maps.

- **All three models point at the defect better than chance (0.211).** Accuracy (val F1) and location accuracy (hit rate) do not move together, though. M1 and the M2 probe have similar F1 (0.49 vs 0.52) but M1 has the higher hit rate (0.56 vs 0.47). A probe that freezes the pretrained features and trains only the last layer uses location cues less.
- **Fine-tune is best** (F1 0.65, hit rate 0.66, `lerf_minus_morf` 0.30). The share of patches whose map order follows importance (LeRF>MoRF) is almost equal in the three (0.93–0.94); the size (`lerf_minus_morf`) differs.
- **`gap_cell` is near 0 for all three**, so for none of them can we say "it picks the important places better than deleting random cells of the same size".
- Per class, M1 has a Shelling hit rate of 0.100±0.018, below chance (0.163), and the M2 probe has 0.209±0.000 on Squats, equal to chance (0.193). Flakings is high (0.78 or more) in all three.
- **Caution**: 3 seeds, val; cells with few patches per class (Missing-fastener n=1, Joints n=6) are not interpreted. Some M1 runs reached their best near the 30-epoch cap and may be under-trained (reported by A). So read not "M1 is weak" but "M1 with this training setup".
- **Precision check (requested in Taeho's review)**: computing maps in fp16 and fp32 on 25 patches gave identical hits (hit rate 0.56 = 0.56, mean difference of `lerf_minus_morf` 0.003). fp32 takes 2.04 s per patch, about 1.9 times slower than fp16 (1.09 s), so fp16 is the default and `--map_precision fp32` switches. With 25 samples, smaller differences would not be seen.

### M3b and M3a fine-tune added (12/2, run on the 5080 queue)

Same 640 val defect patches, seeds 0, 1, 2, all 6 runs passed the check gate, 0 flat maps. `load_run` worked unchanged for both models.

- **M3b fine-tune (SimCLR, lr 3e-5) is at the same level as M2 fine-tune (0.654, 0.662±0.041) in F1 (0.651) and hit rate (0.628±0.028).** There is no evidence that SSL pretraining on rail images changed location accuracy on the same ResNet-50. It is far above the probe on the same SimCLR representation (hit 0.361), which points to fine-tuning creating the location cues.
- **M3a fine-tune (lr 3e-4) is lower, F1 0.501±0.030 and hit rate 0.539±0.028**, but above chance (0.211). Being a low-accuracy model, we link its location accuracy first to classification performance rather than to an effect of pretraining.
- **`gap_cell` is below 0 for both (−0.032, −0.028)**, so we do not claim "better than random cells of the same size". `lerf_minus_morf` (0.222, 0.193) is smaller than that of M2 fine-tune (0.302).
- **Per-class hit rate** (M3b ft / M3a ft, chance in brackets): Spalling (171, 0.130) 0.637 / 0.604. Cracks (79, 0.118) 0.511 / 0.367. Corrosion (71, 0.368) 0.765 / 0.634. Shelling (120, 0.163) 0.422 / 0.242. Flakings (120, 0.322) 0.908 / 0.897. Squats (43, 0.193) 0.333 / 0.248. Wheel-burn (29, 0.312) 0.690 / 0.667. For M3a ft, Shelling and Squats are close to chance. Joints (n 6) and Missing-fastener (n 1) are not interpreted.
- **Edge of the grid**: lr 3e-5 of M3b fine-tune is the **smallest** of the candidates (3e-5/1e-4/3e-4) (lr selection metric on val, 9 classes without Joints, different from the 10-class F1 in the table above: 0.639/0.617/0.609; gap to the neighbour 0.022 ≈ twice the sd of 0.010). lr 3e-4 of M3a fine-tune is the **largest** (same metric, 0.439/0.520/0.536; gap to the neighbour 0.015 < sd 0.036). lr 1e-5 of M4 fine-tune is also the smallest. All are noted in the result tables.

## D9 Grad-CAM and attention figures (`src/xai_figs.py`, 12/3)

```
python -m src.xai_figs --run_dirs <M1> <M2> <M3b> <M4> <M5> --per_class 2 --tag chosen
```

- Targets: the seed-0 chosen runs of M1 scratch, M2, M3b, M4 fine-tune and M5 probe. Up to 2 val defect patches per class (fixed seed), the same patches for all. Results in Drive `results/xai_figs/`.
- Check: the occlusion hit decisions in the figures agreed with the D6 CSVs 17/17 for all 5 models.
- Only the boxes of the true class are drawn in the figures.
- For the caption: Grad-CAM and attention are for illustration; the quantitative metric is occlusion. Attention does not depend on the class and does not reflect the probe head. Grad-CAM and attention are different methods, so their columns are not compared directly; models are compared by the occlusion column.
- M5 (CLIP) attention appears as scattered points, often outside the box. The cause was not checked, so hit/miss is not interpreted.
- Joints and Missing-fastener have very few samples and are not interpreted.
