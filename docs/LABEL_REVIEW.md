# Label consistency review (B5, C8)

B (Taeho Gil) and C (Jimin Cheon) judge **the same 240 patches** **independently**, and C summarises the agreement of the two. The task is not to find the right answer but to see **whether the labels of this dataset are applied consistently**. Neither is a rail-defect expert, so the result reads as "how far two non-experts read the labels as the same class".

## 1. Sample (`src/label_review.py`, seed 0)

| Item | Rule |
|---|---|
| Candidates | `split ∈ {train, val}`, `pure == 1`, `copy == 0` of patches_v2. **Test is not looked at** (until C6) |
| Counts | **30 each** of the 5 surface defects (Cracks, Flakings, Shelling, Spalling, Squats) and normal, **15 each** of Corrosion, Joints, Missing-fastener, Wheel-burn = 240 |
| Spread | within each class one patch per group in turn, at most one per original image (`orig_id`) |
| Order | everything shuffled with seed 0. Both reviewers see the same order (`review_id`) |
| File | Drive `railguard/results/label_review/sample_v1.csv` (made once by B and not changed afterwards; sha256 announced) |

The 5 surface defects get 30 each because `docs/MERGE_CRITERIA.md` records an inter-reviewer agreement below 0.6 on them as support for merging.

## 2. Screen

- **Left:** the patch (128px) enlarged 3×, without interpolation, so the real resolution is visible. **Thick yellow rectangle = box of the label class**, thin grey rectangle = other boxes (rare, since patches are pure).
- **Right:** the whole original image with the patch position (red rectangle), to check whether it is on the rail and what the scene is.
- The **given label** is shown at the top.

## 3. Judgement criteria

| Judgement | When |
|---|---|
| **Agree** (`agree`) | defect patch: something that passes for that class is visible inside the yellow box. normal: no clear defect visible in the patch |
| **Disagree** (`disagree`) | it looks like something other than the label. **Always pick what is seen** (another class, `not_rail` = off the rail, `other` = anything else) |
| **Unsure** (`unsure`) | washed out, blurred, too small, or impossible to decide between two classes |

- **normal:** follow the A9 criteria. Silvery, lengthwise texture is normal. Clear wavy or crosswise texture, pits or stains mean disagree (pick the class seen). **Ignore black dots a few px wide** (no box drawn by the labeller has a short side under 8px, PATCHES.md).
- **About 10 seconds per patch.** If it takes long, mark unsure and leave a memo.
- **Independent judgement:** until the summary, do not open the other CSV or discuss individual patches. Questions about the criteria are settled only by editing this document (and announcing it).

## 4. Class descriptions (shared team criteria, same content as the descriptions in `configs/prompts/clip_v1.yaml`)

| Class | Appearance |
|---|---|
| Corrosion | orange or brown rust covering the rail steel, rough stained metal |
| Cracks | thin dark crack lines across the top of the rail |
| Flakings | thin layers of metal peeling off the running surface, small shallow scales |
| Joints | where two rails meet: a gap and a fishplate held by bolts |
| Missing-fastener | an empty fastening seat on the sleeper, without the clip or bolt that holds the rail |
| Shelling | irregular shell-shaped cavities where pieces of metal broke off the edge of the rail head |
| Spalling | small broken-out chips and pits on the running surface, shallow holes |
| Squats | dark spots and shallow depressions in the middle of the running surface, widened kidney shape |
| Wheel-burn | elongated discoloured burn marks from spinning wheels, melted and smeared metal |
| normal | smooth silvery rail running surface with no visible defect |

## 5. Review sheet (one per person)

Drive `railguard/results/label_review/label_review_{B|C}.csv`

| Column | Value |
|---|---|
| `review_id` | number in the sample (r001…) |
| `patch_id` | patch_id of patches_v2 |
| `judgement` | `agree` / `disagree` / `unsure` |
| `seen_class` | only for disagree: one of the 10 class names, `not_rail`, `other` |
| `memo` | free text |

The review screen of the notebook `notebooks/B5_label_review.ipynb` saves in this format after every patch (a disconnect can be resumed).

## 6. Summary (C8)

C matches the two sheets by `review_id` and reports per-class agreement (same `judgement`, and for disagree also the same `seen_class`) and Cohen's κ. The 5 surface defects are compared with the 0.6 threshold of `MERGE_CRITERIA.md`, and a separate table shows which of the 5 were confused with each other by `seen_class`. C decides the details of the summary.
