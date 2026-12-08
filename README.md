# RailGuard Vision

Final project for SWE-3052 Introduction to Deep Neural Networks (SKKU, Fall 2026).

Rail defect datasets have few labels and those labels are noisy. This project asks three questions on a public rail-defect dataset:

1. **Label efficiency.** How much does pretraining (ImageNet supervised, SimCLR on our own rail images, DINO, CLIP) help when only 1, 5, 10, 50 or all labeled patches per class are available?
2. **Evaluation leakage.** How much does the released train/val/test split overstate accuracy, compared with a split that keeps each video in a single subset?
3. **Explanations.** Does the model look at the annotated defect, or at the background (XAI pointing game, deletion test, bbox masking, cut-and-paste test)?

The full write-up is in the final report. This README explains how to reproduce the numbers in it.

**Main findings (test set, scored once).** The main metric is macro-F1 over the 9 classes other than Joints; differences are paired by seed with a group bootstrap, and each comparison has its own 95% interval (no correction for multiple comparisons).

- *Pretraining.* With all labels the frozen DINO ViT-S (M4, 0.594) and ImageNet ResNet-50 (M2, 0.559) give the best linear probes, and the difference between them is not distinguishable from zero at any budget. After full fine-tuning M2, M4 and M3b are level (0.652, 0.648, 0.646). SimCLR on our own 2,147 train images did not beat ImageNet: as frozen features it is lower than M2 at almost every budget (all labels: −0.079 continued from ImageNet, −0.123 from random initialisation), and SimCLR from scratch stays lower after fine-tuning (−0.110). CLIP zero-shot without any training reaches only 0.154.
- *Label efficiency.* With 5 or 10 labels per class the ImageNet probe beats a CNN trained from scratch (−0.060 and −0.089 for the scratch model, all 10 seeds); at 1 shot neither is distinguishable.
- *Leakage.* Trained and tested on the released split, M2 scores 0.593 (probe) and 0.725 (fine-tune), against 0.559 and 0.652 on our video-grouped split. The two test sets differ (872 vs 1,650 patches), so this is a side-by-side comparison, not a paired one.
- *Explanations (test).* Fine-tuned models point at the annotated defect more often than linear probes (pointing-game hit rate M2 0.625 vs 0.413, M4 0.716 vs 0.426; chance 0.216).

## Team

| Part | Member | Responsibility |
|---|---|---|
| A | Sunghyun Choi | Data: group split, patch list, few-shot subsets, leakage study (A7), M1 baseline |
| B | Taeho Gil | Self-supervised and transfer learning: shared training code (B1), SimCLR (B2), M2/M3 experiments, label review (B5), Colab template |
| C | Jimin Cheon | Models and evaluation: evaluation module, M4/M5, CLIP prompts, final test run (C6), results tables |
| D | Yongjin Kim | Explainability: occlusion pointing game, deletion test, bbox masking, cut-and-paste test (D7), M2-ViT |

## Data

Source: [Rail defects detection (Mendeley Data)](https://data.mendeley.com/datasets/88sh5y3tmj/2), file `rail defects detection.yolov8.zip` (458 MB, YOLOv8 boxes, 10 defect classes).

The released split puts neighbouring frames of the same video into train and test, so we do not use it for the main experiments. We grouped the 3,133 original images by video, phone-capture session or web source, merged 12 video pairs that are the same video under different names (`data/dup_videos.csv`) and split by group:

| | train | val | test |
|---|---|---|---|
| groups | 57 | 13 | 14 |
| images | 2,147 | 398 | 588 |

Models classify **128 px patches** (resized to 224 px for the networks) into 10 classes: `0 normal, 1 Corrosion, 2 Cracks, 3 Flakings, 4 Joints, 5 Missing-fastener, 6 Shelling, 7 Spalling, 8 Squats, 9 Wheel-burn`. Broken-rail is excluded because it has too few images. Defect patches are cut around each box with a random offset. Normal patches are taken along the rail axis away from any box. Training and the main evaluation use patches that contain one class only (`pure == 1`) and no Roboflow augmented copies (`copy == 0`). The patch rules and the reasons for each are in [data/PATCHES.md](data/PATCHES.md).

| File | Where | sha256 (first 8) |
|---|---|---|
| `split_v2.csv` | git `data/` | `09c36e48` |
| `patches_v2.csv` (30,760 rows) | Drive `railguard/patches/` | `8cc621e7` |
| `fewshot_v2.csv` (seeds 0–9 × k = 1, 5, 10, 50) | git `data/` | `641a0b8f` |
| `patches_orig.csv` (released split, leakage study only) | Drive `railguard/patches/` | `553ef5ec` |

Every training run checks these hashes, so a run on an old file stops instead of producing a silently different result.

## Models

| ID | Backbone | Pretraining | Modes |
|---|---|---|---|
| M1 | small CNN | none | scratch |
| M2 | ResNet-50 (`resnet50.tv_in1k`) | ImageNet-1k supervised | probe, fine-tune |
| M3a | ResNet-50 | SimCLR on our train images, from random init | probe, fine-tune |
| M3b | ResNet-50 | SimCLR on our train images, continued from M2 | probe, fine-tune |
| M4 | ViT-S/16 (`vit_small_patch16_224.dino`) | DINO on ImageNet | probe, fine-tune |
| M5 | CLIP ViT-B/16 (OpenAI) | image–text contrastive | zero-shot, probe |
| M2-ViT | DeiT-S/16 (`deit_small_patch16_224.fb_in1k`) | ImageNet-1k supervised | probe (XAI comparison with M4) |
| M2_orig | as M2 | as M2 | probe, fine-tune on the **released** split (leakage study) |
| M1_long | as M1 | none | scratch with at least 20 steps per epoch at 1/5/10-shot |

Label budgets: 1, 5, 10 shots (10 seeds each), 50 shots and all (3 seeds each). Fine-tuning is run at 50 and all only.

## Protocol

All shared settings are in [configs/_base.yaml](configs/_base.yaml) under `locked`. A model config in `configs/examples/` cannot override them. The only exceptions are the two named profiles `leakage_orig` (M2_orig) and `m1_longer` (M1_long).

- **Linear probe.** Frozen backbone. Features are extracted once and cached; the cache key includes the backbone identity, so a changed backbone is never read from an old cache. AdamW, weight decay 0, batch 256, up to 100 epochs, early stopping with patience 10.
- **Fine-tuning and scratch.** AdamW, weight decay 0.05, batch 64, 1 warm-up epoch then cosine decay, mixed precision. Augmentation: flips, 90° rotations, brightness ±10 %. Up to 30 epochs, early stopping with patience 5.
- **Class imbalance.** Cross-entropy with inverse-square-root class weights.
- **Model selection.** Three learning rates per (model, mode, budget). The learning rate with the best seed-mean val `macro_f1_no_joints` (9 classes: normal plus 8 defects, without Joints) is selected and written to `selection.json`. A warning is printed when the choice is at the edge of the grid.
- **Test set.** Used once, after all experiments were finished, for the selected configurations only (step C6, run on 12/4). `src/c6_test.py`, `src/predict.py`, `src/zeroshot.py` and `src/xai_run.py` refuse a second test run.
- **Metrics.** Computed only by [src/eval.py](src/eval.py) (definitions in [docs/EVAL.md](docs/EVAL.md)). The main metric is `macro_f1_no_joints`: macro-F1 over 9 classes (normal plus the 8 defect classes other than Joints), the same quantity used for model selection. The 10-class macro-F1, defect recall and the false-alarm rate on normal patches are reported alongside. Model differences are reported with a paired-by-seed group bootstrap (2,000 resamples).

### SimCLR (M3a, M3b)

[src/simclr.py](src/simclr.py), settings in `locked.ssl`:

- Data: the 2,147 train images of `split_v2` only. Val and test images are never seen.
- Views: random 64–160 px square crops resized to 128 px. Crops with more than 5 % black margin are redrawn.
- Augmentation, on the GPU: flips, 90° rotations, brightness and contrast ±0.3, saturation ±0.2, light blur. No hue change and no grayscale, so colour cues are kept.
- Model and loss: NT-Xent with temperature 0.2; projection head 2048 → 2048 → 128.
- Optimizer: batch 256, AdamW, 200 warm-up steps then cosine decay, 3,000 steps.
- Checkpoint selection: every 250 steps the backbone is scored by k-NN (k = 20) on val patches. The best checkpoint after the first 10 % of training is saved as `backbone_final.pt`, and the log is saved as `knn_log.csv`.

## Repository layout

```
configs/
  _base.yaml            shared locked settings (schema v0.4) and exception profiles
  examples/             one config per model (M1 … M5, M2-ViT, M2_orig, M1_long)
  ssl/                  SimCLR configs (M3a, M3b)
  prompts/clip_v1.yaml  CLIP prompt variants for M5
data/                   split_v1/v2, split_orig, dup_videos, fewshot_v2, PATCHES.md, a9_normal_review
docs/                   EVAL, XAI, BBOX_MASK, CUTPASTE, CAMERA_SOURCE, MERGE_CRITERIA, LABEL_REVIEW
eda/                    dataset statistics and duplicate checks
notebooks/
  00_template.ipynb     Colab start template (copy this for every experiment notebook)
  B5_label_review.ipynb label-consistency review UI
  D6_xai_run.ipynb, D7_cut_paste.ipynb, D8_m2vit_probe.ipynb, D9_xai_figs.ipynb
src/
  make_split.py, patches.py, fewshot.py, orig_split.py   data (A)
  config.py, data.py, models.py, train.py, predict.py    shared training code (B1)
  simclr.py                                              SimCLR pretraining (B2)
  label_review.py                                        label review sample and rendering (B5)
  eval.py, results.py, prompts.py, zeroshot.py           evaluation, result tables, CLIP (C)
  label_agreement.py                                     label-review agreement (C8)
  xai.py, xai_run.py, bbox_mask.py, cut_paste.py         explainability (D)
  xai_figs.py, camera_source.py                          example maps, camera-source check (D)
tests/                  unit and smoke tests
results/                test result tables (main table, paired comparisons, released-split study)
```

Large files are not in git. They are on the shared Google Drive folder `railguard/`:

```
railguard/
  data/        dataset zip
  patches/     patches_v2.csv, patches_orig.csv
  features/    linear-probe feature cache, {model}/{patch-list hash}.pt
  checkpoints/ssl/{M3a,M3b}/   backbone_final.pt, knn_log.csv, info.json
  runs/{model}/{mode}/{budget}/seed{s}/lr{lr}/   result.json, best.pt or head.pt, predictions
  results/     evaluation tables, XAI outputs, label review
```

## Reproducing

### 1. Environment

Reference environment: Colab T4, Python 3.13, torch 2.14.1 and torchvision 0.29.1 (CUDA 13.0). `requirements.txt` pins the other packages (timm 1.0.31, open_clip_torch 4.2.2, …) and leaves torch to the Colab install. Experiments ran on Colab and on one team member's RTX 5080.

```
pip install -r requirements.txt
```

On Colab, make a copy of `notebooks/00_template.ipynb` and run cells 0–6. They mount Drive, clone the repo, install packages, check the file hashes and unzip the images to local disk. The template expects a Colab secret `GITHUB_TOKEN` while the repo is private.

### 2. Data files (part A)

```
python -I src/make_split.py <data_root> data/split_v2.csv --merge data/dup_videos.csv --min-groups 3
python -I src/patches.py   <data_root> --split data/split_v2.csv --with-copies --out patches_v2.csv
python -I src/fewshot.py   --patches patches_v2.csv --out data/fewshot_v2.csv
python -I src/orig_split.py --patches patches_v2.csv            # released split, for M2_orig
```

`<data_root>` is the unzipped `rail defects detection.v18i.yolov8` folder (it contains `train/`, `valid/`, `test/`). Each output should match the hash in the table above.

### 3. SimCLR pretraining (M3a, M3b)

```
python -m src.simclr --config configs/ssl/M3b.yaml --smoke   # a few minutes, checks the pipeline
python -m src.simclr --config configs/ssl/M3b.yaml
python -m src.simclr --config configs/ssl/M3a.yaml
```

### 4. Training

One command runs every learning rate and seed for the given budgets. It skips finished runs and resumes fine-tuning from `last.pt`, so an interrupted Colab session can simply be restarted.

```
python -m src.train --config configs/examples/M2.yaml --mode probe    --budget 1 5 10 50 all
python -m src.train --config configs/examples/M2.yaml --mode finetune --budget 50 all
python -m src.train --config configs/examples/M1.yaml --mode scratch  --budget 1 5 10 50 all
python -m src.train --config configs/examples/M1_long.yaml --mode scratch --budget 1 5 10
python -m src.train --config configs/examples/M2_orig.yaml --mode probe --budget all
```

Use the same pattern for M3a, M3b, M4, M5 (probe) and M2-ViT. Useful options: `--seeds`, `--lrs` to split a long job, `--micro_batch 32` when GPU memory is short (the effective batch stays 64), and `--smoke` for a quick check.

CLIP zero-shot (M5) selects one of three prompt variants on val:

```
python -m src.zeroshot --config configs/examples/M5.yaml
```

### 5. Evaluation (validation)

```
python -m src.predict --run_dir <railguard>/runs/M2/probe/all/seed0/lr0.01 --split val
python src/eval.py --pred <run_dir>/val_predictions.csv --patches patches_v2.csv --split val --out val_eval.json
```

`src/results.py` builds the result tables from every `selection.json`: per-seed scores, the seed mean with a 95% group-bootstrap interval (2,000 resamples over val groups), a flag when the chosen learning rate is at the edge of the grid, and paired model differences (same group resample, same seed numbers). Each interval is a separate 95% interval with no correction for multiple comparisons.

```
python -m src.results --models M2:probe M3a:probe M2:finetune M3b:finetune M3a:finetune \
    --budgets 1 5 10 50 all \
    --compare M3a:probe-M2:probe M3b:finetune-M2:finetune M3a:finetune-M2:finetune \
    --out <railguard>/results/val_M2_M3a_M3b_compare
```

The same script applies the pre-registered class-merging rule ([docs/MERGE_CRITERIA.md](docs/MERGE_CRITERIA.md)): the five surface-defect classes are merged only if both the M2 and M4 probes (all labels, seeds 0–2) have surface recall below 0.50 and at least half of their surface-defect errors go to another surface-defect class. Both quantities are computed per seed and averaged; pooling the confusion matrices gives the same decision. Neither model met the rule (M2: recall 0.514, share 0.471; M4: 0.505, 0.433), so the nine defect classes are kept separate. As pre-registered, the results with the five classes merged are still reported in the appendix: `--merge-surface` rescores the saved predictions with one Surface-defect class (no retraining, no new test predictions).

```
python -m src.results --merge-decision --out <railguard>/results/merge_decision
```

### 6. Final test run (C6, once)

After all experiments were finished, `src/c6_test.py` writes `test_predictions.csv` for every run listed in `chosen_runs` of every `selection.json` (the original M1 scratch runs at 1, 5 and 10 shots are always skipped, because M1_long replaces them). Before each run it re-predicts val and stops if fewer than 99% of the predictions match the saved `val_predictions.csv`; it refuses to start if any test prediction already exists, and records every run in `results/c6_test_manifest.json`. `src/results.py` then scores test with the learning rates chosen on val:

```
python -m src.c6_test --dry-run          # list the target runs, touch nothing
python -m src.c6_test --allow-test       # once; --resume only to continue after a disconnect
python -m src.results --split test --allow-test \
    --models M1:scratch M1_long:scratch M2:probe M3a:probe M3b:probe M4:probe M5:probe M5:zeroshot M2-ViT:probe \
             M2:finetune M3a:finetune M3b:finetune M4:finetune \
    --budgets 1 5 10 50 all none \
    --compare M3a:probe-M2:probe M3b:probe-M2:probe M4:probe-M2:probe M1_long:scratch-M2:probe \
              M3a:finetune-M2:finetune M3b:finetune-M2:finetune M4:finetune-M2:finetune \
    --out <railguard>/results/test_main
python src/eval.py --pred <M2_orig run>/test_predictions.csv --patches patches_orig.csv --split test --allow-test   # A7, per seed
```

The seven comparisons were fixed before test was scored. M2_orig uses a different patch list, so it is scored separately with `eval.py`.


### 7. Explainability (part D)

```
python -m src.xai_run --run_dir <run_dir> --split val --tag chosen
python src/bbox_mask.py <data_root> patches_v2.csv --out d5_bbox_mask.json
python -m src.cut_paste --run_dir <run_dir> --tag chosen
```

`xai_run` first rebuilds the model and checks that its val accuracy and macro-F1 match `result.json`. It stops if preprocessing or class order differ from training. `cut_paste` pastes defect boxes onto normal patches and covers boxes in defect patches, each against a matched control edit, and runs the same check before it starts. Run both for every run in `chosen_runs`. Seed means are computed from the per-run `*_summary.json` files (cells D6-4 and D7-4 in the D6 and D7 notebooks). `cut_paste` uses val only. Decisions are in [docs/XAI.md](docs/XAI.md), [docs/BBOX_MASK.md](docs/BBOX_MASK.md) and [docs/CUTPASTE.md](docs/CUTPASTE.md).

Example maps (Grad-CAM for CNNs, attention for ViTs, next to the occlusion map on the same val patches) and the camera-source check (still against video patches, from saved predictions only, no GPU):

```
python -m src.xai_figs --run_dirs <run_dir> <run_dir> ... --split val --per_class 2 --tag chosen
python -m src.camera_source --out <railguard>/results/camera_source_val
python -m src.camera_source --split test --allow-test --out <railguard>/results/camera_source_test   # after C6
```

The figures are for illustration; models are compared by the occlusion results. The camera-source rules are in [docs/CAMERA_SOURCE.md](docs/CAMERA_SOURCE.md).

### 8. Label consistency review (B5, C8)

```
python -I -m src.label_review --patches patches_v2.csv --out sample_v1.csv
```

This draws a 240-patch sample from train and val (30 each for the five surface-defect classes and normal, 15 each for the other four). It was judged twice with `notebooks/B5_label_review.ipynb`, following [docs/LABEL_REVIEW.md](docs/LABEL_REVIEW.md): once by a team member, and once by another team member (4 patches) and a language model (Claude, 236 patches) given the same criteria and screens and blind to the first review.

The agreement between the two judges (overall, for the five surface-defect classes and per class, with Cohen's kappa) is computed from the two judgement sheets:

```
python -m src.label_agreement --dir <railguard>/results/label_review \
    --out <railguard>/results/label_review/agreement_v1
```

The folder must hold `sample_v1.csv`, `label_review_B.csv` and `label_review_C.csv`; the script stops if the two sheets do not cover the same patches as the sample.

## Results

Test macro-F1 (9 classes other than Joints), mean over seeds at the learning rate chosen on validation. Budgets of 1, 5 and 10 shots use 10 seeds; 50 shots and all labels use 3. The full table with seed standard deviations, 95% group-bootstrap intervals and other metrics is `results/test_main_table.csv`; the paired comparisons are in `results/test_main_compare.csv`.

| Model | 1 | 5 | 10 | 50 | all |
|---|---|---|---|---|---|
| M1 / M1_long (scratch CNN)¹ | 0.136 | 0.177 | 0.202 | 0.284 | 0.549 |
| M2 probe (ImageNet) | 0.145 | 0.237 | 0.291 | 0.412 | 0.559 |
| M3a probe (SimCLR, scratch) | 0.125 | 0.206 | 0.228 | 0.326 | 0.437 |
| M3b probe (SimCLR from M2) | 0.108 | 0.173 | 0.209 | 0.321 | 0.481 |
| M4 probe (DINO) | 0.135 | 0.234 | 0.297 | 0.448 | 0.594 |
| M5 probe (CLIP) | 0.130 | 0.199 | 0.235 | 0.332 | 0.532 |
| M2-ViT probe (DeiT-S) | 0.127 | 0.193 | 0.227 | 0.347 | 0.517 |
| M2 fine-tune | — | — | — | 0.468 | 0.652 |
| M3a fine-tune | — | — | — | — | 0.542 |
| M3b fine-tune | — | — | — | 0.437 | 0.646 |
| M4 fine-tune | — | — | — | 0.493 | 0.648 |

¹ At 1, 5 and 10 shots the scratch baseline is M1_long (at least 20 updates per epoch); at 50 shots and all labels it is M1. CLIP zero-shot (M5, no training on our data, best of three prompt variants on validation) scores 0.154.

Leakage study (A7, `results/test_M2_orig.json`): M2 trained and tested on the released split scores 0.593 (probe, all labels) and 0.725 (fine-tune, all labels).

Discussion, explanation results and limitations are in the final report.

Explanations (test, scored once after C6). Same order as on validation; fine-tuned models point at the annotated defect more often than probes (M2 0.625 vs 0.413, M4 0.716 vs 0.426; chance 0.216).

## Rules we followed

- `data/split_v2.csv` and the Drive patch list are frozen. Hyperparameters and class merging were decided on val only.
- Test was used once for the selected configurations: predictions and scores at C6 (12/4), then one test XAI run on the same selected runs.
- Changes to `src/` went through a pull request reviewed by another member.
- The two label reviews were made without seeing each other's judgements.
