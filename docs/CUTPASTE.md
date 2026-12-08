# Cut-and-paste test (D7): design draft

**Status (12/1): implemented (`src/cut_paste.py`, `tests/test_cut_paste.py`), not yet checked on Colab.** Owner D, due 12/4 (week 14, experiment freeze 12/5).
Fixed: the covering material is normal texture (grey is also recorded as the variant `pred_gray`), val only, 3 models, test is not used (agree with C6 if needed). There is no torch locally, so only the editing and summary tests were checked; the input-path test and the runs are done on Colab.
Run: `python -m src.cut_paste --run_dir <run> --tag chosen` -> Drive `results/cutpaste/{name}_paste.csv`, `_cover.csv`, `_summary.json`. Before starting it checks that an unedited crop gives the same input as `load_patch` and that the val score equals the training record, and stops otherwise.

**Question:** does the decision of a trained model follow the defect region marked by the annotator? It is tested in two directions.

1. **Pasting:** if the defect box region is pasted into a normal patch, does the prediction change to that defect class?
2. **Covering:** if the box region of a defect patch is covered with normal rail texture, does the prediction change to normal?

Both are compared with **a control edit of the same shape**. Looking only at "it changed" without a control cannot rule out that the model reacted to the seam (pasted border) or the area change rather than the defect (we met the same problem with the random-pixel baseline of the deletion test and the unmasked baseline of D5).

## Difference from D5 and D6

| | Subject | Question |
|---|---|---|
| D5 box masking | **fixed features + logistic regression** of ImageNet ResNet-50 | are cues left outside the box in the data |
| D6 occlusion | each trained model | **where** does the model look (correlation) |
| **D7 cut-and-paste** | each trained model (M1, M2 probe, M2 fine-tune, later M3b, M4, M5) | does the prediction follow when the defect region is **put in and taken out** (intervention) |

Even when D6 maps point at the box (hit rate 0.47–0.66), D6 cannot say whether the model **depends** on that region (gap_cell ≈ 0). D7 measures dependence by changing the region directly.

## 1. Method

| Item | Decision | Reason |
|---|---|---|
| Data | **val only.** `pure == 1`, `copy == 0`. Target patches, donor boxes and covering texture all come from val. Test is used only once, in C6 | a box taken from train has been memorised by the model, so a change after pasting cannot be told apart between "defect evidence" and "memory" |
| Where to edit | edit in the **128px crop space**, then apply the same resize (bicubic) and normalisation as B1 | editing at 224 would mix in an interpolation different from the training input |
| Preprocessing check | an unedited crop fed through the new path must give **the same tensor** as `load_patch` (test) | the D7 version of the D6 check gate (recomputing the val score) |
| Control unit | for pasting and covering the **control edit is applied to the same patch**, and the difference is reported | see above |

### 1.1 Pasting (defect -> normal patch)

- **Targets:** those of the 216 val `normal` patches that **the model already predicts as normal** (if the first prediction is not normal, a flip cannot be measured). n differs by model.
- **Donor box:** for each class k and each target patch, one of the pure val defect patches (`occupancy < 0.5`) is picked at random with a fixed seed. The pixels of its class-k box region (`boxes_in_crop`) are pasted into the target patch **at the donor's own crop coordinates** (size and position fixed, the same way D5 borrows box layouts).
- **Pasting control:** a region of the same coordinates and size is taken from **another val normal patch** and pasted (normal -> normal). It measures the effect of the seam and of pasting itself.
- **Measurement:** three forward passes per target patch: {original, pasted, control}.

### 1.2 Covering (defect patch -> normal texture)

- **Targets:** those pure val defect patches (`occupancy < 0.5`) that **the model classifies correctly** (the effect of covering is hard to interpret on a patch that was wrong from the start). n is reported per class, and Joints and Missing-fastener are not interpreted (same rule as D6).
- **Covering texture:** one val normal patch is picked with a fixed seed and its **pixels at the same coordinates** cover the box (real normal rail, so the input stays in distribution).
- **Covering control:** a region of the same size **outside the box** of the defect patch (not overlapping, fixed seed) is covered with the same normal texture. It doubles as the "same area outside the box" control that Sunghyun suggested for D5.
- **Reference (optional):** one variant covers with the mean colour (grey; same value as D5 and occlusion). Comparing it with texture covering shows whether the model reacts to "an empty cell" or to "rail without a defect".
- **Measurement:** per target patch {original, covered (texture), control, (grey)}.

## 2. Metrics

| Metric | Definition | Reading |
|---|---|---|
| **flip rate (pasting)** | share whose prediction changes to the pasted class k (pasted − control) | above the control means the model followed the pasted **defect** |
| **defect flip rate** | share whose prediction changes from normal to any defect (pasted − control) | whether it reacts to "a defect appeared" even without the class |
| **normal flip rate (covering)** | share whose prediction changes to normal (covered − control) | above the control means the result depends on the **content** of the box |
| **Δ log-odds** | change of `class_logodds` of the class concerned (k for pasting, the true class for covering) | log-odds, not probability. On confident patches the probability saturates at 1.0 and shows no change (seen with occlusion) |

All are reported per class and overall, as mean ± standard deviation over 3 seeds. Confidence intervals are group bootstraps (`group_id`). Note that val normal patches come from only **5 groups**, so the pasting intervals are very wide (reported as they are).

## 3. Reading rules (fixed before running)

| Result | Reading |
|---|---|
| pasted flip rate − control > 0 and covered normal flip rate − control > 0 | the decision follows the **content** of the defect region |
| pasting equals the control | it reacts to the seam or area change rather than the pasted region, or depends on context (rail position) |
| covering equals the control | it reacts to the area/texture change itself, not to the inside of the box |
| pasting does not flip, covering keeps the prediction | it decides from **context** (source, background, framing), not the defect region |

Results are written per model as "what did it react to" (e.g. "M1 did not react to pasted Cracks more than to the control"). The question is not which model is better but **what each reacts to**.

## 4. Size and execution

- Pasting: 216 normals × 9 classes × 3 conditions ≈ 5,800 forward passes; covering: at most 640 defects × 3–4 conditions ≈ 2,500. **Within a few minutes per model** (T4; single forward passes, far lighter than the 626× of occlusion).
- Models: the 3-seed `chosen_runs` of M1 (scratch), M2 probe and M2 fine-tune. M3b, M4 and M5 are added with the same command once their checkpoints are uploaded.
- Output: CSV + `_summary.json` in Drive `results/cutpaste/`. The resume logic (`clean_csv`) and check gate (recomputing the val score) of D6 are reused.

## 5. Implementation plan

- `src/cut_paste.py`: edit functions (pasting and covering, fixed coordinates and seed), crop -> model input conversion (same path as `load_patch`), run script. Reuses `Fp32Logits`, the check gate and `clean_csv` of `xai_run.py`.
- `tests/test_cut_paste.py`: ① pasted pixels equal those of the donor box and nothing else changes ② the input of an unedited crop equals `load_patch` ③ the covering control region does not overlap the box.
- Branch `feat/d7-cut-paste`; a separate notebook in the same form as the D6 notebook.

## 6. Known limits

- The pasted region is a rectangular box, so background is mixed in at its edges. The pasting control covers the seam effect, but "background inside the box" and "defect" are not separated.
- Val normal patches come from 5 groups (videos/sessions), so the variety of pasting targets is low.
- About 24% of normal patches show traces of defects (PATCHES.md section 6). On those, "predicted normal" is already unstable.
- At the model input resolution (224) the border of a pasted box is softened by resizing. Since editing is in crop space with the same interpolation, it matches the training input.
- Only one box (or all boxes of one class) is handled at a time. Mixed patches (with boxes of other classes) are not used.

## 7. Results (2026-12-01, val, mean ± standard deviation of 3 model seeds)

Runs: 9 `chosen_runs` (M1 scratch lr 3e-4, M2 probe lr 1e-2, M2 fine-tune lr 1e-4, seeds 0–2 each), one edit seed (0). All runs passed both checks. Files: Drive `results/cutpaste/*-val-chosen_*`. All values below are **treatment − control** (raw values in rows without a control), and ± without brackets is the standard deviation of the 3 model seeds. Per-class confidence intervals are left out of the tables because with 1–5 groups they mean little.

| | M1 scratch | M2 probe | M2 fine-tune |
|---|---|---|---|
| val macro-F1 | 0.493±0.017 | 0.523±0.007 | 0.654±0.012 |
| **Pasting** target patches (val normals predicted normal) | 117 / 111 / 103 | 106 / 112 / 102 | 144 / 150 / 145 |
| changed to the pasted class: pasted | 0.272±0.019 | 0.233±0.009 | 0.318±0.051 |
| changed to the pasted class: control | 0.058±0.010 | 0.057±0.003 | 0.027±0.004 |
| **flip_k (pasted−control)** | **0.214±0.022** | **0.176±0.012** | **0.291±0.052** |
| flip_any (any defect) | 0.098±0.019 | 0.168±0.005 | 0.319±0.037 |
| Δ log-odds (pasted−control) | 1.80±0.15 | 2.63±0.07 | 3.37±0.97 |
| **Covering** target patches (classified correctly / of which with a control) | 331·368·344 / 178·210·203 | 337·338·353 / 203·206·213 | 440·408·419 / 282·265·264 |
| changed to normal: covered (texture) | 0.196±0.028 | 0.216±0.020 | 0.542±0.090 |
| changed to normal: control | 0.048±0.003 | 0.035±0.010 | 0.078±0.030 |
| **normal_flip (covered−control)** | **0.148±0.024** | **0.180±0.027** | **0.464±0.060** |
| changed to normal: mean grey | 0.237±0.027 | 0.158±0.019 | 0.666±0.122 |
| Δ log-odds (true class, covered−control) | −1.80±0.19 | −1.89±0.07 | −5.17±1.40 |

Per-class flip_k (pasting) and normal_flip (covering). Joints and Missing-fastener, with small n (one to a few val donor patches per class), and Wheel-burn (covering n 2–3) are not interpreted and are left out.

| Class | paste M1 | paste probe | paste fine-tune | cover M1 | cover probe | cover fine-tune |
|---|---|---|---|---|---|---|
| Corrosion | 0.573 | 0.592 | 0.531 | 0.261 | 0.326 | 0.699 |
| Cracks | 0.086 | 0.025 | 0.103 | 0.139 | 0.290 | 0.436 |
| Flakings | 0.530 | 0.174 | 0.386 | 0.110 | 0.071 | 0.413 |
| Shelling | 0.032 | 0.203 | 0.168 | 0.038 | 0.042 | 0.440 |
| Spalling | 0.308 | 0.166 | 0.415 | 0.194 | 0.174 | 0.513 |
| Squats | 0.095 | 0.053 | 0.175 | 0.111 | 0.366 | 0.165 |

### 7.1 M3b, M4, M5 added (2026-12-02, same method, same val, edit seed 0)

Runs: 12 `chosen_runs` (M3b probe lr 3e-3, M4 probe lr 1e-3, M4 fine-tune lr 1e-5, M5 probe lr 1e-2, seeds 0–2 each). All 12 passed both checks (so `load_run` also reads the SimCLR, DINO (timm) and open_clip checkpoints with the same input as in training). As above, values are **treatment − control** and ± is the standard deviation of the 3 model seeds.

| | M3b probe | M4 probe | M4 fine-tune | M5 probe |
|---|---|---|---|---|
| val macro-F1 | 0.500±0.009 | 0.553±0.016 | 0.664±0.008 | 0.492±0.004 |
| **Pasting** target patches (range) | 72–103 | 117–124 | 121–142 | 90–99 |
| changed to the pasted class: pasted / control | 0.175 / 0.035 | 0.245 / 0.049 | 0.322 / 0.021 | 0.345 / 0.078 |
| **flip_k (pasted−control)** | **0.141±0.007** | **0.196±0.008** | **0.301±0.027** | **0.267±0.006** |
| flip_any | 0.097 | 0.176 | 0.346 | 0.224 |
| Δ log-odds (pasted−control) | 1.81 | 3.43 | 4.86 | 2.24 |
| **Covering** target patches (classified correctly) | about 336–353 | about 336–353 | about 431–445 | about 336–353 |
| changed to normal: covered (texture) / control | 0.224 / 0.074 | 0.213 / 0.043 | 0.582 / 0.099 | 0.219 / 0.078 |
| **normal_flip (covered−control)** | **0.150±0.022** | **0.170±0.003** | **0.483±0.042** | **0.141±0.038** |
| changed to normal: mean grey | 0.334 | 0.220 | 0.732 | 0.613 |
| Δ log-odds (true class, covered−control) | −0.96 | −2.67 | −6.11 | −1.51 |

Per class (without Joints, Missing-fastener, Wheel-burn):

| Class | paste M3b | M4 probe | M4 ft | M5 | cover M3b | M4 probe | M4 ft | M5 |
|---|---|---|---|---|---|---|---|---|
| Corrosion | 0.652 | 0.423 | 0.583 | 0.474 | 0.252 | 0.234 | 0.613 | 0.083 |
| Cracks | 0.026 | 0.097 | 0.067 | 0.088 | 0.417 | 0.068 | 0.495 | 0.106 |
| Flakings | 0.145 | 0.272 | 0.340 | 0.175 | 0.112 | 0.164 | 0.568 | −0.015 |
| Shelling | 0.026 | 0.168 | 0.173 | 0.049 | 0.148 | 0.000 | 0.505 | 0.168 |
| Spalling | 0.176 | 0.227 | 0.258 | 0.470 | 0.035 | 0.290 | 0.475 | 0.194 |
| Squats | 0.054 | 0.111 | 0.218 | 0.088 | 0.048 | 0.387 | 0.239 | 0.203 |

Reading (by the rules of section 3):

- **In all four models pasting and covering exceed the control.** Same conclusion as for M1 and M2. The seam alone does not explain it (pasting control 0.02–0.08).
- **Only the fine-tuned models change a lot when the box is covered** (M2 0.464, M4 0.483). The probe-like models (M1, M2, M3b, M4, M5) stay at 0.14–0.18 and keep about 80% of their predictions. Same direction as M4 fine-tune having the highest hit rate in D6 (0.755).
- **Pasting is large for M4 fine-tune (0.301) and the M5 probe (0.267) and smallest for M3b (0.141).** M3b also had the lowest hit rate in D6 (0.361). This is evidence that the rail SSL representation is weak both in location and in reacting to box content. M3b has only 72–103 pasting targets, though, so it varies a lot.
- **The M5 probe is the most sensitive to grey filling** (changed to normal: texture 0.219, grey 0.613). We read that much of the reaction is to "a uniform cell that was not in the original image" rather than "the defect texture disappeared". M4 fine-tune too has grey 0.732 > texture 0.582.
- **The class differences persist.** In pasting, Corrosion is the clearest in all four models (0.42–0.65), and Cracks hardly changes (0.03–0.10, like M1 and M2).
- **The lr 1e-5 of M4 fine-tune is the smallest candidate**, so the choice sits at the edge of the grid (note in the result tables).
- Limits as above (about 35–46% lost to the covering control, few pasting targets and groups, one edit seed). The per-class values of M3b, M4 and M5 have small n, so only the direction is read.

### 7.2 M3b and M3a fine-tune added (2026-12-02, same method, same val, edit seed 0, run on the 5080 queue)

Runs: M3b fine-tune (lr 3e-5) and M3a fine-tune (lr 3e-4), seeds 0–2 each; all 6 passed both checks. As above, values are **treatment − control** and ± is the standard deviation of the 3 model seeds.

| | M3b fine-tune | M3a fine-tune |
|---|---|---|
| val macro-F1 | 0.651±0.016 | 0.501±0.030 |
| **Pasting** targets (n per seed) | 1206–1287 (patch × normal combinations) | 792–1044 |
| changed to the pasted class: pasted / control | 0.252 / 0.027 | 0.207 / 0.057 |
| **flip_k (pasted−control)** | **0.225±0.012** | **0.150±0.021** |
| flip_any | 0.233±0.023 | 0.082±0.041 |
| Δ log-odds (pasted−control) | 2.95±0.34 | 2.01±0.59 |
| **Covering** target patches (per seed) | 284 / 267 / 264 | 216 / 195 / 203 |
| changed to normal: covered (texture) / control | 0.526 / 0.103 | 0.135 / 0.034 |
| **normal_flip (covered−control)** | **0.423±0.122** | **0.101±0.045** |
| changed to normal: mean grey | 0.701 | 0.348 |
| Δ log-odds (true class, covered−control) | −4.76 | −2.18 |

Per class (Joints, Missing-fastener, Wheel-burn left out, n 1–3):

| Class | paste M3b ft | M3a ft | cover M3b ft | M3a ft |
|---|---|---|---|---|
| Corrosion | 0.544 | 0.540 | 0.559 | 0.312 |
| Cracks | 0.026 | 0.036 | 0.471 | 0.155 |
| Flakings | 0.354 | 0.274 | 0.251 | 0.091 |
| Shelling | 0.055 | 0.139 | 0.533 | 0.000 |
| Spalling | 0.329 | 0.197 | 0.387 | 0.084 |
| Squats | 0.225 | 0.105 | 0.293 | 0.033 |

Reading (by the rules of section 3):

- **M3b fine-tune sides with M2 and M4 fine-tune.** It changes a lot when covered (normal_flip 0.423 vs M2 0.464, M4 0.483; with an sd of 0.122 the three are not distinguished), and its pasting flip_k of 0.225 is a little below M2 fine-tune (0.291). It is far larger than the probe on the same representation (M3b probe: pasting 0.141, covering 0.150).
- **M3a fine-tune is at the probe level** (normal_flip 0.101, flip_k 0.150). With F1 0.50 it is a model that uses the defect weakly, and we link the low reaction first to classification performance rather than to the pretraining method.
- **Grey filling > texture filling** (M3b ft 0.701 > 0.526, M3a ft 0.348 > 0.135). Same pattern as M4 fine-tune and the M5 probe, so part of the reaction is to "a uniform cell appearing".
- **The class differences persist.** In pasting Corrosion is largest (0.54) and Cracks hardly changes (0.03–0.04).
- **Edge of the grid**: lr 3e-5 of M3b fine-tune is the smallest candidate, lr 3e-4 of M3a fine-tune the largest. Both choices sit at the edge.
- Limits as above. Per-class covering n is 10–60 and the sd between seeds is large, so only the direction is read. The number of pasting targets differs by seed. Each model gets different patches right, so the target sets differ too (the intersection check after 7.1 does not yet include M3b and M3a fine-tune).

### Reading (rules of section 3 applied; M1 and M2)

- **In all three models both pasting and covering exceed the control.** The decision follows the **content** of the defect region to some degree. The seam or area change alone does not explain it (controls 0.03–0.08).
- **The degree differs a lot.** Covering the box turns 46 points (control subtracted) of fine-tune predictions to normal, but only 15–18 points for M1 and the probe. Since about 80% of M1 and probe predictions stay when the box is covered, we read that much of their decision comes from context outside the box (background, framing) or from traces left outside it. This experiment cannot separate the two.
- **Same direction as D6.** Fine-tune had the highest pointing hit (0.66) and F1 (0.65), and here it also reacts most to box content. In D6 too, M1 and the probe had low hit rates or hit rates that did not follow F1 (M1 hit 0.56, probe 0.47).
- **It depends on the class.** In pasting Corrosion is the clearest in all three (0.53–0.59), and Cracks hardly changes in any (0.03–0.10). As in D5 (still separable with the box masked), Cracks seems due to cues outside the box or its thin shape; this experiment alone cannot separate the cause.
- **Fine-tune is more sensitive to grey filling.** The share turned normal is 0.542 with texture and 0.666 with grey. Since texture is lower, we see some share as "reacting to an empty cell". The direction is not consistent: probe grey 0.158 < texture 0.216, M1 grey 0.237 > texture 0.196.
- M1 has a flip_any smaller than flip_k in pasting (0.098 vs 0.214) because its control also often changes to some other defect (control subtracted, so the value comes out small). The tendency to change to any defect and to change to the pasted class are read separately.

### Limits (read before interpreting)

- **Loss in the covering control:** 35–46% of patches drop out because no control position (same shape, not overlapping the box) is found (e.g. M1 331→178). Patches with large boxes drop out, so the covering results lean towards small boxes.
- **Few pasting targets:** only the normals predicted normal among 216 are used (about 100–117 for M1 and probe, about 145 for fine-tune), from only 5 groups.
- **Donor imbalance:** Missing-fastener has a single val donor patch (`p000003`) and Joints only a few, so both classes are excluded from the results.
- **One edit seed:** donor patches, textures and control positions use seed 0 only. The standard deviation over 3 model seeds does not include the variation of the edit choices.
- **The intervals do not include the variation from the choice of donors:** the pasting bootstrap resamples only the group_id of the target normal patches, with donors fixed. With few val donors per class (Squats, Wheel-burn, etc.) the same donor repeats over many targets, and that variation is not in the interval (same kind of limit as the single edit seed; Taeho's review, 12/2).
- **The target sets differ by model:** pasting uses normals predicted correctly and covering uses defects classified correctly, so differences between models mix with differences in "which patches were right" (e.g. harder patches also enter the covering targets of fine-tune). Recomputing covering on the intersection of patches every model got right is item 4 of section 8.
- Other defect traces may remain outside the covered box (about 24% of normal patches are contaminated), so the expectation "covered means normal" is itself imperfect. Read only the difference from the control.

## 8. Still open

Fixed (12/1): the covering material is texture (grey as a variant), scope is val only with 3 models, test is not used. Remaining:

1. **M3b, M4, M5:** added on 12/2 (section 7.1). Remaining are M3b fine-tune (when Taeho's training finishes) and zero-shot (Jimin's question, awaiting a decision).
2. **Loss in the covering control (35–46%):** what to do with large-box patches that have no control position (shrink the control to cover only part of the box area, or exclude large boxes and report n separately).
3. **Edit seed:** currently only seed 0. Whether to use 3 edit seeds to put the choice variation into the standard deviation.
4. **Covering on the intersection (Taeho's review, 12/2): done (12/2).** Recomputed on only those patches that all 7 models (M1, M2 probe and fine-tune, M3b, M4 probe and fine-tune, M5) classify correctly and that have a covering control position (intersection by equal seed number, using only `*_cover.csv`).
   - The intersection has 58 / 69 / 61 patches per seed from only 3–4 recording groups, so **only the direction is read.**
   - normal_flip (covered−control, mean ± sd of 3 seeds): M1 0.135±0.053, M2 probe 0.252±0.063, **M2 fine-tune 0.620±0.081**, M3b 0.196±0.065, M4 probe 0.267±0.033, **M4 fine-tune 0.594±0.022**, M5 0.198±0.046.
   - Mean grey -> normal: M1 0.185, M2 probe 0.201, M2 ft 0.783, M3b 0.411, M4 probe 0.254, M4 ft 0.794, M5 0.697. Covered (texture) -> normal: M1 0.140, M2 probe 0.269, M2 ft 0.650, M3b 0.233, M4 probe 0.282, M4 ft 0.637, M5 0.272.
   - Reading: even on the same patches **only the two fine-tuned models (0.59–0.62) change a lot when the box is covered, the others 0.14–0.27**, the same direction as the conclusion on the full sets (fine-tune 0.46–0.48, probe-like 0.14–0.18). The difference in target sets did not create the conclusion. The values are larger than on the full sets (probe 0.14–0.18 -> 0.20–0.27); we read this as the intersection being "easy patches every model got right", so the controls are near 0 (0.005–0.07) and any patch that one model got wrong dropped out.
   - The grey sensitivity of M5 (0.697 vs texture 0.272) and M3b (0.411 vs 0.233) remains on the intersection.
