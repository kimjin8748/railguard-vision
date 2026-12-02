"""C8 라벨 일관성 집계: B·C 판정지의 일치율과 Cohen's kappa (docs/LABEL_REVIEW.md 6절).

  python -m src.label_agreement --dir /content/drive/MyDrive/railguard/results/label_review \
                                --out /content/drive/MyDrive/railguard/results/label_review/agreement_v1

판정 한 장의 범주
- agree / unsure 는 그대로, disagree 는 "disagree:<seen_class>" (불일치면 보이는 것까지 같아야 일치)
- agreement는 둘 다 unsure인 장도 일치로 셈 (그 수는 n_both_unsure). 둘 다 판단한 장만의 값은 agreement_both_sure
- 3단계 kappa(judgement만)도 같이 냄
- B·C 판정지의 patch_id가 샘플과 다르면 멈춤 (같은 sample_v1.csv로 판정했는지 확인)

출력
- <out>.json : 전체·표면결함 5종·클래스별 n, 일치율, kappa, 둘 다 판단한 장(unsure 아님)만의 일치율
- <out>_items.csv : review_id별 두 판정
- <out>_surface_confusion.csv : 표면결함 5종 patch에서 B가 본 것 × C가 본 것
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

SURFACE5 = ["Cracks", "Flakings", "Shelling", "Spalling", "Squats"]
THRESHOLD = 0.6   # MERGE_CRITERIA.md: 표면결함 5종 판정자 간 일치율이 이보다 낮으면 병합 근거로 적음


def category(judgement, seen):
    return f"disagree:{seen}" if judgement == "disagree" else judgement


def seen_as(label, judgement, seen):
    """판정자가 이 patch를 무엇으로 봤는지: 일치면 라벨, 불일치면 seen_class, 판단 불가면 unsure."""
    return label if judgement == "agree" else (seen if judgement == "disagree" else "unsure")


def merge(sample, b, c):
    tag = lambda d, k: d.rename(columns={col: f"{col}_{k}" for col in d.columns if col != "review_id"})
    m = sample[["review_id", "patch_id", "label"]].merge(tag(b, "B"), on="review_id").merge(tag(c, "C"), on="review_id")
    if len(m) != len(sample):
        raise SystemExit(f"판정지가 샘플과 맞지 않습니다: 샘플 {len(sample)}, 둘 다 판정 {len(m)}")
    bad = m[(m["patch_id_B"] != m["patch_id"]) | (m["patch_id_C"] != m["patch_id"])]
    if len(bad):
        raise SystemExit(f"review_id는 같은데 patch_id가 샘플과 다른 장이 {len(bad)}개 있습니다 "
                         f"(예: {bad['review_id'].iloc[0]}). 같은 sample_v1.csv로 판정했는지 확인하세요")
    for k in "BC":
        m[f"cat_{k}"] = [category(j, s) for j, s in zip(m[f"judgement_{k}"], m[f"seen_class_{k}"])]
        m[f"seen_{k}"] = [seen_as(l, j, s) for l, j, s in zip(m["label"], m[f"judgement_{k}"], m[f"seen_class_{k}"])]
    m["same"] = m["cat_B"] == m["cat_C"]
    return m


def _kappa(a, b):
    if len(set(a) | set(b)) < 2:
        return None          # 한 범주뿐이면 kappa 정의 안 됨
    k = cohen_kappa_score(a, b)
    return None if pd.isna(k) else round(float(k), 3)


def stats(d):
    sure = d[(d["judgement_B"] != "unsure") & (d["judgement_C"] != "unsure")]
    return {
        "n": int(len(d)),
        "agreement": round(float(d["same"].mean()), 3),   # 둘 다 unsure인 장도 같은 범주라 일치로 셈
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
    ap = argparse.ArgumentParser(description="C8 라벨 일관성 집계")
    ap.add_argument("--dir", required=True, help="sample_v1.csv, label_review_B.csv, label_review_C.csv가 있는 폴더")
    ap.add_argument("--out", required=True, help="출력 경로 앞부분")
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
    print(f"전체 {res['all']['n']}장: 일치율 {res['all']['agreement']}, kappa {res['all']['kappa']}")
    print(f"표면결함 5종 {s['n']}장: 일치율 {s['agreement']} (기준 {THRESHOLD}, 미만={s['below_threshold']}), kappa {s['kappa']}")
    for c, v in res["per_class"].items():
        print(f"  {c:17s} n={v['n']:3d} 일치율 {v['agreement']:.3f} kappa {v['kappa']}")
    print(f"→ {a.out}.json")


if __name__ == "__main__":
    main()
