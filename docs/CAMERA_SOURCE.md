# Camera-source check (report 4.3)

Agreed by D and C on 2026-12-04 (PR #36), before any test prediction existed.

## Text for report 4.3 (replaces `[TODO D/C]`)

**Camera source.** *Still* means a patch whose `source` in `patches_v2.csv` is `photo` or `web`; the rest are `video`. Let S = {Joints, Missing-fastener}, the classes whose training patches are almost all still (98% and 100%). Comparing S with other classes would mix camera source with class difficulty, so we compare still and video patches *within* classes outside S. For each model we use only its saved predictions, with all labels and the selected learning rate (probe, and fine-tuning or scratch where run; CLIP zero-shot as well), averaged over seeds, and report:

1. **Pull into S.** The share of patches whose true class is outside S that are predicted as a class in S, for still and for video patches, per class and pooled.
2. **Recall by source.** Recall of each such class on still and on video patches.
3. **False alarms by source.** The share of normal patches predicted as a defect, still versus video, and the classes they are predicted as.

Pooled values use only the classes that have still patches in that split, with the video values reweighted to the class mix of the still patches. We call a source effect *suggested* only when the still-video difference has the same sign in every seed. The check is descriptive: the still patches are few and come from few sessions (outside S: val 82 patches from 6 groups, test 27 from 5; one session holds 85 of the 113 still val patches), so we give patch and group counts and no bootstrap intervals or significance tests. A difference would show that errors follow the source, not why they do (still photographs may also frame the rail differently), and no difference is not evidence that there is no shortcut. Within S there are almost no video patches, so this check cannot tell whether a model recognises those two classes by the defect or by the photograph.

## Additions (12/4, after seeing val, before any test prediction)

- A class with fewer than 10 still patches in a split is not interpreted on its own (as the † rule in 5.y); it stays in the pooled value. This covers Cracks on val and normal, Wheel-burn and Squats on test.
- Models: M1 scratch; M2, M3a, M3b, M4 probe and fine-tuning; M5 probe and zero-shot. M2-ViT is left out, to keep the same model set as the XAI of 5.y (it stays in the test results table).
- Test pools normal 6, Spalling 17, Squats 1, Wheel-burn 3. Spalling dominates, so test can mainly confirm a direction.
- Splits are by group, so test still patches share no group with val (outside S: 25 of 27 from photo sessions 03, 04, 07 and 09, val mostly from 08 and 16). The same direction on test would be a repeat on other sessions.
- The test numbers are computed by a separate script (`--split val|test`) that also reproduces the val numbers; it is merged before any test number is computed.

## Counts used (pure patches, `copy == 0`)

| Class outside S | val still / video | test still / video |
|---|---|---|
| Shelling | 31 / 96 | 0 / 413 |
| Spalling | 21 / 155 | 17 / 92 |
| normal | 15 / 201 | 6 / 371 |
| Wheel-burn | 13 / 50 | 3 / 75 |
| Cracks | 2 / 78 | 0 / 147 |
| Squats | 0 / 46 | 1 / 52 |
| Corrosion, Flakings | 0 / all | 0 / all |
| **Total still** | **82 (6 groups)** | **27 (5 groups)** |

Source: `patches_v2.csv` rebuilt locally with `src/patches.py`; sha256 matches the frozen file (8cc621e7…).

## Inputs and cost

`val_predictions.csv` / `test_predictions.csv` of each run in `chosen_runs`, joined to `patches_v2.csv` on `patch_id`. No GPU, no extra inference. `src/eval.py` reports `source_composition` but no per-source metrics.

Script: `src/camera_source.py` (test: `tests/test_camera_source.py`). It reads the 11 pre-registered cells only and stops if any prediction is missing. On test it first requires every chosen run of those cells to be `done` in `results/c6_test_manifest.json`. A cell with one run (zero-shot) gets `n/a` in the sign columns, since the "every seed" rule cannot apply.

```
python -m src.camera_source --out <results>/camera_source_val
python -m src.camera_source --split test --allow-test --out <results>/camera_source_test    # after C6
```

On 2026-12-04 the script reproduced the val table below (all 66 cells within rounding) and the earlier per-class and false-alarm values; no test prediction was read.

## Val results (computed 2026-12-04, after the procedure above was written; procedure unchanged)

All labels, selected learning rate, seed mean (zero-shot: one run). Pooled over normal, Cracks, Shelling, Spalling, Wheel-burn (82 still patches, 6 groups); video values reweighted to the still class mix. Every run's recomputed val macro-F1 matched its `selection.json`.

| Model | Predicted into S: still | video | Recall: still | video | Normal false alarm: still | video |
|---|---|---|---|---|---|---|
| M1 scratch | 0.565 | 0.002 | 0.146 | 0.425 | 0.844 | 0.463 |
| M2 probe | 0.150 | 0.004 | 0.260 | 0.475 | 0.244 | 0.527 |
| M2 fine-tune | 0.167 | 0.000 | 0.443 | 0.634 | 0.356 | 0.322 |
| M3a probe | 0.520 | 0.000 | 0.118 | 0.395 | 0.844 | 0.522 |
| M3a fine-tune | 0.480 | 0.000 | 0.171 | 0.486 | 0.689 | 0.498 |
| M3b probe | 0.602 | 0.000 | 0.138 | 0.464 | 0.756 | 0.584 |
| M3b fine-tune | 0.142 | 0.000 | 0.301 | 0.607 | 0.489 | 0.355 |
| M4 probe | 0.102 | 0.001 | 0.248 | 0.488 | 0.400 | 0.446 |
| M4 fine-tune | 0.126 | 0.001 | 0.472 | 0.627 | 0.489 | 0.395 |
| M5 probe | 0.285 | 0.000 | 0.317 | 0.461 | 0.644 | 0.554 |
| M5 zero-shot | 0.012 | 0.105 | 0.195 | 0.183 | 0.867 | 0.826 |

- By the pre-specified rule, pull into S is higher on still patches for all ten trained models (every seed). All runs score the same 82 patches, about 77 of them from two sessions, so agreement across seeds and models is not independent evidence about other photographs.
- Zero-shot CLIP, not trained on our data, shows no such pull (0.012 still, 0.105 video) and level recall. This is weak support (its macro-F1 is 0.20) for the pull being learned from the training source mix (180 of the 312 still train patches are in S) rather than still patches simply being hard.
- Rival explanation: patches from these sessions may show fastener or joint hardware that is not boxed, so the pull may follow scene content instead of the camera.
- Pooled recall on the same classes is lower on still patches in every seed of all ten trained models. Not every class follows: normal recall is higher on still patches for the M2 and M4 probes, and M5 probe is level on Shelling.
- Normal false alarms by source have no common direction across models.
- The pull is smaller for M2, M4 and the fine-tuned M3b (0.10-0.17) than for M1, M3a and the M3b probe (0.48-0.60).
- Still patches come mostly from two sessions (`photo_session:08`: 64 patches outside S, `photo_session:16`: 13). Session 08 also contains Joints and Missing-fastener patches, so scene content and camera are not separated.
