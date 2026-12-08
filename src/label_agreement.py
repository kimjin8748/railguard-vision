"""C8 label consistency: agreement and Cohen's kappa of the B and C judgement sheets (docs/LABEL_REVIEW.md section 6).

  python -m src.label_agreement --dir /content/drive/MyDrive/railguard/results/label_review \
                                --out /content/drive/MyDrive/railguard/results/label_review/agreement_v1

Category of one judgement
- agree / unsure are kept; disagree becomes "disagree:<seen_class>" (two disagreements match only if they see the same thing)
- agreement counts patches that both marked unsure as matching (their number is n_both_unsure). agreement_both_sure uses only patches both judged
- a 3-level kappa (judgement only) is reported too
- stops if the patch_id of the B or C sheet differs from the sample (checks that both used the same sample_v1.csv)

Output
- <out>.json : n, agreement and kappa for all, the 5 surface defects and each class; agreement on patches both judged (not unsure)
- <out>_items.csv : both judgements per review_id
- <out>_surface_confusion.csv : for surface-defect patches, what B saw x what C saw
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

SURFACE5 = ["Cracks", "Flakings", "Shelling", "Spalling", "Squats"]
THRESHOLD = 0.6   # MERGE_CRITERIA.md: inter-rater agreement below this on the 5 surface defects is noted as a reason to merge


def category(judgement, seen):
    return f"disagree:{seen}" if judgement == "disagree" else judgement


def seen_as(label, judgement, seen):
    """What the judge saw: the label if agreeing, seen_class if disagreeing, unsure if undecided."""
    return label if judgement == "agree" else (seen if judgement == "disagree" else "unsure")


def merge(sample, b, c):
    tag = lambda d, k: d.rename(columns={col: f"{col}_{k}" for col in d.columns if col != "review_id"})
    m = sample[["review_id", "patch_id", "label"]].merge(tag(b, "B"), on="review_id").merge(tag(c, "C"), on="review_id")
    if len(m) != len(sample):
        raise SystemExit(f"judgement sheets do not match the sample: sample {len(sample)}, judged by both {len(m)}")
    bad = m[(m["patch_id_B"] != m["patch_id"]) | (m["patch_id_C"] != m["patch_id"])]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have the same review_id but a patch_id that differs from the sample "
                         f"(e.g. {bad['review_id'].iloc[0]}). Check that the same sample_v1.csv was judged")
    for k in "BC":
        m[f"cat_{k}"] = [category(j, s) for j, s in zip(m[f"judgement_{k}"], m[f"seen_class_{k}"])]
        m[f"seen_{k}"] = [seen_as(l, j, s) for l, j, s in zip(m["label"], m[f"judgement_{k}"], m[f"seen_class_{k}"])]
    m["same"] = m["cat_B"] == m["cat_C"]
    return m


def _kappa(a, b):
    if len(set(a) | set(b)) < 2:
        return None          # kappa is undefined with a single category
    k = cohen_kappa_score(a, b)
    return None if pd.isna(k) else round(float(k), 3)


def stats(d):
    sure = d[(d["judgement_B"] != "unsure") & (d["judgement_C"] != "unsure")]
    return {
        "n": int(len(d)),
        "agreement": round(float(d["same"].mean()), 3),   # patches both marked unsure share a category, so they count as agreement
        "n_both_unsure": int(((d["judgement_B"] == "unsure") & (d["judgement_C"] == "unsure")).sum()),
        "kappa": _kappa(d["cat_B"], d["cat_C"]),
        "kappa_3level": _kappa(d["judgement_B"], d["judgement_C"]),
        "n_both_sure": int(len(sure)),
        "agreement_both_sure": round(float(sure["same"].mean()), 3) if len(sure) else None,
        "counts_B": d["judgement_B"].value_counts().to_dict(),
        "counts_C": d["judgement_C"].value_counts().to_dict(),
    }


def summarize(m):
    surf = m[m["label"].isin(SURFACE5)]
    res = {"all": stats(m), "surface5": stats(surf)}
    res["surface5"]["below_threshold"] = res["surface5"]["agreement"] < THRESHOLD
    res["threshold"] = THRESHOLD
    res["per_class"] = {c: stats(m[m["label"] == c]) for c in sorted(m["label"].unique())}
    res["judgement_crosstab"] = pd.crosstab(m["judgement_B"], m["judgement_C"]).to_dict()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="C8 label consistency summary")
    ap.add_argument("--dir", required=True, help="folder with sample_v1.csv, label_review_B.csv, label_review_C.csv")
    ap.add_argument("--out", required=True, help="output path prefix")
    a = ap.parse_args(argv)
    rd = lambda n: pd.read_csv(os.path.join(a.dir, n), dtype=str).fillna("")
    m = merge(rd("sample_v1.csv"), rd("label_review_B.csv"), rd("label_review_C.csv"))
    res = summarize(m)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    m.to_csv(a.out + "_items.csv", index=False)
    surf = m[m["label"].isin(SURFACE5)]
    pd.crosstab(surf["seen_B"], surf["seen_C"]).to_csv(a.out + "_surface_confusion.csv")
    s = res["surface5"]
    print(f"all {res['all']['n']} patches: agreement {res['all']['agreement']}, kappa {res['all']['kappa']}")
    print(f"5 surface defects, {s['n']} patches: agreement {s['agreement']} (threshold {THRESHOLD}, below={s['below_threshold']}), kappa {s['kappa']}")
    for c, v in res["per_class"].items():
        print(f"  {c:17s} n={v['n']:3d} agreement {v['agreement']:.3f} kappa {v['kappa']}")
    print(f"→ {a.out}.json")


if __name__ == "__main__":
    main()
