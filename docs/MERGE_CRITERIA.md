# Class merging criteria (C1)

> This document is fixed **before** seeing experiment results. Merging is decided by applying the rule below mechanically, without looking at test results.

## 1. Options

- **(a) Keep 9 classes**: Corrosion, Cracks, Flakings, Joints, Missing-fastener, Shelling, Spalling, Squats, Wheel-burn + normal
- **(b) 6 classes with merged surface defects**: Cracks, Flakings, Shelling, Spalling, Squats (2, 3, 6, 7, 8) -> one **Surface-defect**; Corrosion, Wheel-burn, Joints, Missing-fastener and normal stay

Only the 5 surface defects are candidates for merging. No other class is merged.
Reason: the boxes of the 5 surface defects are small (30–50px a side), they look alike, and there is a single annotator (PATCHES.md, EDA 11/19).

## 2. Data used for the decision

- **val only.** Test is not looked at.
- Reference models: the probes of **M2 (ResNet-50 ImageNet)** and **M4 (DINO ViT-S/16)**, label budget **all**, mean of seeds 0–2. One supervised and one self-supervised backbone, so that one model's traits do not drive the decision.
- Evaluation set: `pure == 1`, `copy == 0` (eval.py default)

## 3. Metrics

Computed from the val confusion matrix for the 5 surface defects S = {2, 3, 6, 7, 8}.

1. **Mean surface-defect recall** R_S = mean of the recalls of the S classes
2. **Share of confusion inside the surface defects** P_in = (S patches misclassified as **another** S class) / (all errors on S patches)

## 4. Rule (pre-registered)

Merge into (b) if **both reference models** satisfy the two conditions below. Otherwise keep (a).

| Condition | Meaning |
|---|---|
| R_S < **0.50** | surface defects are hardly told apart by type |
| P_in ≥ **0.50** | at least half of the errors are confusions among surface defects (not with normal) |

- If the inter-reviewer agreement on the 5 surface defects in the C8 label review is **below 0.6**, the report mentions it as support for merging. (The rule itself uses only the two conditions above.)

## 5. After the decision

- The decision is made **once, in C6**, after the val results of all models are in. The date and the R_S and P_in values are written in the Notion decision log.
- If merged, the result tables of all models are recomputed with 6 classes (prediction logits unchanged; the maximum of the 5 surface logits is evaluated as Surface-defect). No retraining.
- Whichever is decided, **the results of the other option also go in the appendix**.
- Thresholds are not changed after the decision.
