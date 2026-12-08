# Evaluation module (C2): `src/eval.py`

All model scores are computed by this one file. The training script (B1) only saves predictions; every metric is computed here.

## 1. Input

**Prediction file** (saved by B1, e.g. `val_logits.csv`)

| Column | Content |
|---|---|
| `patch_id` | patch_id of `patches_v2.csv` |
| `label` | true class index (order below) |
| `logit_0` … `logit_9` | model output logits. The prediction is the argmax |

**Patch list**: `patches_v2.csv` (sha256 `8cc621e7…`). Uses `group_id, split, source, label, boxes_in_crop, pure, copy`.

- It **stops** if any `label` (index) of the prediction file differs from the `label` (class name) of the patch list, to catch a training script that numbered the classes differently.
- The accepted answers for a mixed patch are the class ids in `boxes_in_crop` (`classid:x0,y0,x1,y1` joined with `;`) and the patch's own label. **id 0 is Broken-rail** (excluded class) and is removed from the candidates, because model output 0 is normal.

**Class order (locked)**: 0 normal, 1 Corrosion, 2 Cracks, 3 Flakings, 4 Joints, 5 Missing-fastener, 6 Shelling, 7 Spalling, 8 Squats, 9 Wheel-burn

## 2. What is evaluated

- **Main evaluation**: `pure == 1` and `copy == 0`
- **Secondary evaluation**: `pure == 0` (mixed patches). Correct if it hits any class inside the crop (`mixed_patches.any_hit_accuracy`)
- It stops if the prediction file has rows outside the given split.
- **Test is not computed without `--allow-test`.** It is used only once, in C6.

## 3. Metrics

| Name | Definition |
|---|---|
| `binary_recall` | share of defect patches predicted as a defect (any class), i.e. defects not missed as normal |
| `false_alarm_rate` | share of normal patches predicted as a defect. **Always reported with binary_recall** |
| `macro_f1_defect9` | mean F1 of the 9 defect classes |
| `macro_f1_defect8_no_joints` | mean F1 of the 8 defect classes without Joints |
| `macro_f1_10` / `macro_f1_no_joints` | 10 classes including normal / 9 classes without Joints only (`macro_f1_no_joints` is the main metric and the selection metric, `locked.search.select_by`) |
| `per_class` | support, recall, precision, F1 and `source_flag` per class |
| `confusion_split` | counts and shares of **defect->normal**, **normal->defect**, **defect->other defect**, **defect->right defect**. Because of noise in the normal labels (24% of judgeable normal patches show traces of defects), defect↔normal and defect↔defect confusion are looked at separately |
| `defect_class_acc_given_flagged` | among patches flagged as defect, share with the right class |
| `confusion_matrix` | 10×10, rows = truth, columns = prediction |
| `bootstrap_ci_95` | 95% interval of a bootstrap **over group_id** (2,000 draws by default). The main evaluation set has **10 val and 11 test groups** (of the 13 and 14 groups of split_v2, single web-image groups without a pure patch drop out). See "missing classes" below |
| `source_composition`, `groups_per_class` | source (video/photo) share and number of groups per class |

**Classes missing in the bootstrap**: a class with few groups may not be drawn at all in a resample. In val, Joints is in only 2 of 10 groups and is missing in about 10% of draws ((8/10)^10). Such draws are not discarded; the macro mean is computed over the remaining classes, because discarding them would turn the interval into one "given that the class was drawn". How often a class was missing is recorded as well.

- `bootstrap_ci_95.<macro metric>.resamples_missing_class`: number of draws missing at least one of the classes the metric averages
- `bootstrap_ci_95._info.class_absent_resamples`: number of draws missing each class (classes absent from the evaluation set are not counted)

Actual val (2,000 draws, seed 0): Joints 198 draws, Missing-fastener 58, Corrosion 49, others 9 or fewer. `macro_f1_10` and `macro_f1_defect9` miss a class in 291 draws (14.6%), `macro_f1_no_joints` and `macro_f1_defect8_no_joints` in 107 (5.4%). The result tables give these shares in a footnote.

**Source-imbalance flag**: Joints and Missing-fastener have `source_flag: true`, marked † in the result tables (mostly photo classes that might be told apart by source alone).

## 4. Run

```bash
python src/eval.py --pred runs/M4/probe/10/seed0/val_logits.csv \
                   --patches /content/drive/MyDrive/railguard/patches/patches_v2.csv \
                   --out runs/M4/probe/10/seed0/val_metrics.json
```

Output format (numbers are examples):
```
val: n=… | defect recall 0.983 [0.976, 0.991] | false alarm 0.219 [0.196, 0.246] | macro-F1 defect9 0.746 [0.722, 0.770] | no Joints 0.788 [0.768, 0.806]
```

For learning-rate selection during training (B1):
```python
from eval import evaluate, select_metric
res = evaluate(pred_csv, patches_csv, split="val", n_boot=0)   # no bootstrap during selection
score = select_metric(res, "macro_f1_no_joints")               # locked.search.select_by
```

Average over seeds (C6 result tables): `aggregate_seeds([res_seed0, res_seed1, ...])`

## 5. Verification

`python tests/test_eval.py` or `python -m pytest tests/`: on synthetic data with the same columns as patches_v2 it checks perfect predictions, the confusion-split counts, with/without Joints, mixed-patch scoring (including exclusion of Broken-rail boxes), `boxes_in_crop` parsing, rejection of a class-order mismatch, the test block, the selection metric and the seed average.

**Check on the real `patches_v2.csv` (sha256 `8cc621e7…8705`)**: run with fake predictions on all 2,061 val rows:

| Prediction | Main evaluation (n = 1,037) | Mixed patches (n = 1,024) |
|---|---|---|
| the truth itself (oracle) | all metrics 1.000, interval [1.000, 1.000] | any-hit 1.000 |
| random logits | defect recall 0.884, false alarm 0.889, macro-F1 defect9 0.093 | any-hit 0.223 |
| classes 1 and 2 swapped | stops with `ValueError` (234 label mismatches) | — |

The number of val groups per class matches PATCHES.md section 4 (Joints 2, Corrosion 3, …).
