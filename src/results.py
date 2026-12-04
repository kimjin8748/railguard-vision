"""C6 결과표: selection.json의 chosen_runs → eval.py → seed별 값, seed 평균과 group bootstrap 95% CI.

  python -m src.results --models M2:probe M3b:probe --budgets 1 5 10 50 all \
      --compare M3b:probe-M2:probe --out /content/drive/MyDrive/railguard/results/val_M2_M3b_probe

- 입력: <runs_root>/<model>/<mode>/<budget>/selection.json 과 chosen_runs의 val_predictions.csv
  chosen_runs의 절대경로는 실행한 PC 경로(Colab /content/…, 5080 /mnt/g/…)라 쓰지 않고, selection.json이 있는
  폴더 아래 seed{n}/lr{lr}로 다시 만든다.
- 평가: eval.py와 같음 (pure==1 & copy==0, 클래스 순서 검사, group_id 단위 bootstrap)
- seed 평균의 CI: bootstrap 한 번에 평가 split(val 또는 test)의 그룹을 다시 뽑고, 그 그룹으로 모든 seed의 지표를 계산해 평균 → 분위수.
  (seed마다 따로 낸 CI를 평균하는 것보다 맞는 방법. seed 간 차이는 std로 따로 적음)
- 비교 A-B: 같은 그룹 재표본 + 같은 seed 번호끼리 짝 (few-shot은 seed가 같으면 학습 patch 목록이 같음)
  → 차이의 CI와 A<B인 재표본 비율
  비교마다 따로 낸 95% 구간 (다중 비교 보정 없음). 여러 비교를 묶어 말할 때는 보고서에 이 점을 적음
- 기본은 val. C6에서는 --split test --allow-test (test_predictions.csv는 python -m src.c6_test로 먼저 만듦).
  test에서도 lr·변형은 val로 고른 그대로이고, CI·비교는 test 그룹으로 다시 뽑음.
  M2_orig(배포본 split)는 patch 목록이 달라 여기서 섞지 않고 eval.py --patches patches_orig.csv로 따로 냄
- 출력: <out>_table.csv (모델·모드·예산마다 한 줄), <out>_compare.csv, <out>.json (전부)

병합 결정 (docs/MERGE_CRITERIA.md, C1 사전 등록):
  python -m src.results --merge-decision --out /content/drive/MyDrive/railguard/results/merge_decision
- M2·M4 probe all의 chosen_runs(seed 0~2), val. 표면결함 S = {2 Cracks, 3 Flakings, 6 Shelling, 7 Spalling, 8 Squats}
- R_S = S 클래스 recall 평균, P_in = (S 클래스가 S의 다른 클래스로 틀린 수) / (S 클래스의 전체 오답 수). seed마다 계산해 평균
- 두 모델 모두 R_S < 0.50 이고 P_in ≥ 0.50 이면 (b) 6종 병합, 아니면 (a) 9종 유지

6종 부록 (MERGE_CRITERIA.md 5절 "다른 쪽 결과도 부록에"): --merge-surface
  python -m src.results --merge-surface --models ... --budgets ... --compare ... --out …/results/val_merged6
- 저장된 예측을 그대로 쓰고, 표면결함 5종(S)을 Surface-defect 한 클래스로 묶어 채점. 재학습·재예측 없음
- 5개 logit의 최댓값을 Surface-defect logit으로 쓰는 것과 같다 (argmax가 S 안이면 Surface-defect) → 10×10 혼동행렬의
  S 행·열을 합쳐 6×6으로 만든 뒤 계산
- 클래스: normal, Corrosion, Surface-defect, Joints, Missing-fastener, Wheel-burn.
  macro_f1_no_joints = Joints를 뺀 5종(normal 포함) 평균, macro_f1_6 = 6종, macro_f1_defect5 = 결함 5종.
  binary_recall·false_alarm_rate는 병합과 무관 (9종 결과와 같음)
- --split test --allow-test도 됨: C6에서 만든 test_predictions.csv를 다시 채점할 뿐, 예측을 새로 만들지 않음
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from src import eval as ev

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_METRICS = ["macro_f1_no_joints", "macro_f1_10", "macro_f1_defect9", "binary_recall", "false_alarm_rate"]

# 병합 기준 (docs/MERGE_CRITERIA.md 3·4절, 결과를 보기 전에 고정)
SURFACE = [2, 3, 6, 7, 8]                      # Cracks, Flakings, Shelling, Spalling, Squats
MERGE_REFS = [("M2", "probe", "all"), ("M4", "probe", "all")]
R_S_MAX, P_IN_MIN = 0.50, 0.50                 # R_S < 0.50 그리고 P_in ≥ 0.50

# 6종 부록 (MERGE_CRITERIA.md 5절): 원래 클래스 → 병합 클래스
MERGED_NAMES = ["normal", "Corrosion", "Surface-defect", "Joints", "Missing-fastener", "Wheel-burn"]
TO_MERGED = np.array([0, 1, 2, 2, 3, 4, 2, 2, 2, 5])
MERGED_JOINTS = 3
MERGED_METRICS = ["macro_f1_no_joints", "macro_f1_6", "macro_f1_defect5", "binary_recall", "false_alarm_rate"]


def _locked():
    with open(os.path.join(REPO, "configs", "_base.yaml")) as f:
        return yaml.safe_load(f)["locked"]


# ───────── run 찾기 ─────────
def selection_dir(runs_root, model, mode, budget):
    return os.path.join(runs_root, model, mode, str(budget))


def chosen_run_dirs(sel_dir):
    """selection.json → (selection dict, [(seed, run_dir)]). run_dir은 sel_dir 기준으로 다시 만든다."""
    path = os.path.join(sel_dir, "selection.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 없음 (아직 모든 lr × seed가 끝나지 않았거나 경로가 다름)")
    with open(path) as f:
        sel = json.load(f)
    runs = []
    for p in sel["chosen_runs"]:
        parts = os.path.normpath(p).split(os.sep)
        seed_part, run_part = parts[-2], parts[-1]          # seed{n}, lr{lr} 또는 prompt_{variant}
        if not seed_part.startswith("seed"):
            raise ValueError(f"chosen_runs 경로 모양이 다릅니다: {p}")
        runs.append((int(seed_part[4:]), os.path.join(sel_dir, seed_part, run_part)))
    return sel, sorted(runs)


def lr_at_edge(sel):
    """고른 lr이 후보의 끝값이면 'low'/'high', 아니면 ''. zero-shot(lr 없음)은 ''."""
    if sel.get("chosen_lr") is None:
        return ""
    lrs = sorted(float(k) for k in sel["mean"])
    c = float(sel["chosen_lr"])
    if np.isclose(c, lrs[0]):
        return "low"
    if np.isclose(c, lrs[-1]):
        return "high"
    return ""


# ───────── 평가 ─────────
def load_main(pred_path, patches, split="val"):
    """eval.evaluate와 같은 검사·필터를 거친 주 평가 행 (pure==1 & copy==0)."""
    df = ev.merge(ev.load_predictions(pred_path), patches)
    other = sorted(set(df["split"]) - {split})
    if other:
        raise ValueError(f"{pred_path}: {split}이 아닌 split {other}")
    return df[(df["pure"] == 1) & (df["copy"] == 0)]


def group_confusions(df):
    return {g: ev.confusion(d["label"].to_numpy(), d["pred"].to_numpy()) for g, d in df.groupby("group_id")}


def merge_cm(cm):
    """10×10 혼동행렬 → 6×6 (표면결함 5종의 행·열을 합침)."""
    cm = np.asarray(cm)
    out = np.zeros((len(MERGED_NAMES),) * 2, dtype=cm.dtype)
    np.add.at(out, (TO_MERGED[:, None], TO_MERGED[None, :]), cm)
    return out


def merged_metrics(cm):
    """10×10 혼동행렬 → 6종 기준 지표 (키 이름은 결과표·비교가 그대로 쓰도록 맞춤)."""
    m6 = merge_cm(cm)
    _, recall, f1 = ev._f1_per_class(m6)
    base = ev.core_metrics(np.asarray(cm))               # normal↔결함 지표는 병합과 무관
    return {"n": base["n"],
            "macro_f1_no_joints": ev._macro(f1, [k for k in range(len(MERGED_NAMES)) if k != MERGED_JOINTS]),
            "macro_f1_6": ev._macro(f1, list(range(len(MERGED_NAMES)))),
            "macro_f1_defect5": ev._macro(f1, list(range(1, len(MERGED_NAMES)))),
            "binary_recall": base["binary_recall"], "false_alarm_rate": base["false_alarm_rate"],
            "surface_recall": None if np.isnan(recall[2]) else float(recall[2])}


def evaluate_cell(sel_dir, patches, metrics=TABLE_METRICS, split="val", metric_fn=ev.core_metrics):
    """(모델, 모드, 예산) 하나: seed별 지표와 그룹별 혼동행렬. split의 예측 파일({split}_predictions.csv)을 읽음.
    metric_fn: 10×10 혼동행렬 → 지표 dict (기본 eval.core_metrics, 6종 부록은 merged_metrics)."""
    sel, runs = chosen_run_dirs(sel_dir)
    seeds, per_seed, by_group, groups, cms = [], [], [], None, []
    for seed, rd in runs:
        pred = os.path.join(rd, f"{split}_predictions.csv")
        if not os.path.exists(pred):
            hint = ("python -m src.c6_test --allow-test" if split == "test"
                    else f"fine-tune run이면 python -m src.predict --run_dir {rd} --split val")
            raise FileNotFoundError(f"{pred} 없음 ({hint})")
        df = load_main(pred, patches, split)
        g = sorted(df["group_id"].unique())
        if groups is None:
            groups = g
        elif g != groups:
            raise ValueError(f"{rd}: {split} 그룹이 다른 seed와 다릅니다")
        cm = ev.confusion(df["label"].to_numpy(), df["pred"].to_numpy())
        m = metric_fn(cm)
        seeds.append(seed)
        per_seed.append({k: m[k] for k in metrics} | {"n": m["n"]})
        by_group.append(group_confusions(df))
        cms.append(cm)
    return {"selection": sel, "seeds": seeds, "per_seed": per_seed, "by_group": by_group, "groups": groups,
            "cms": cms}


# ───────── 병합 결정 (C1 기준) ─────────
def merge_stats(cm, S=SURFACE):
    """혼동행렬 하나 → R_S(표면결함 recall 평균), P_in(표면결함 오답 중 표면결함끼리의 비율)."""
    cm = np.asarray(cm)
    support = cm[S].sum(1)
    present = [k for k, n in zip(S, support) if n > 0]
    recall = {ev.CLASS_NAMES[k]: float(cm[k, k] / cm[k].sum()) for k in present}
    wrong = sum(cm[k].sum() - cm[k, k] for k in S)
    within = sum(cm[i, j] for i in S for j in S if i != j)
    return {"R_S": float(np.mean(list(recall.values()))) if recall else float("nan"),
            "P_in": float(within / wrong) if wrong else float("nan"),
            "recall": recall, "wrong": int(wrong), "within_surface": int(within),
            "to_normal": int(sum(cm[k, 0] for k in S))}


def merge_decision(runs_root, patches, refs=MERGE_REFS):
    """결정은 seed마다 R_S·P_in을 낸 뒤 평균한 값으로 함. 세 seed 혼동행렬을 합쳐 한 번 계산한 값(pooled)도
    참고로 남기고, 두 방식의 결정이 다르면 methods_agree=False로 표시."""
    ok = lambda r, p: (r < R_S_MAX) and (p >= P_IN_MIN)
    out, ok_all, ok_all_pooled = {}, True, True
    for model, mode, budget in refs:
        c = evaluate_cell(selection_dir(runs_root, model, mode, budget), patches)
        per = [merge_stats(cm) for cm in c["cms"]]
        r_s = float(np.mean([p["R_S"] for p in per]))
        p_in = float(np.mean([p["P_in"] for p in per]))
        pooled = merge_stats(np.sum(np.asarray(c["cms"]), axis=0))
        ok_all &= ok(r_s, p_in)
        ok_all_pooled &= ok(pooled["R_S"], pooled["P_in"])
        out[f"{model}:{mode}:{budget}"] = {"seeds": c["seeds"], "R_S": r_s, "P_in": p_in,
                                           "R_S_lt_0.50": r_s < R_S_MAX, "P_in_ge_0.50": p_in >= P_IN_MIN,
                                           "both": ok(r_s, p_in), "per_seed": per,
                                           "pooled": {"R_S": pooled["R_S"], "P_in": pooled["P_in"],
                                                      "both": ok(pooled["R_S"], pooled["P_in"])},
                                           "chosen_lr": c["selection"].get("chosen_lr")}
    decide = lambda flag: "b_merge_surface" if flag else "a_keep_9"
    return {"rule": "두 기준 모델 모두 R_S < 0.50 이고 P_in ≥ 0.50 이면 (b) 6종 병합, 아니면 (a) 9종 유지 (MERGE_CRITERIA.md)",
            "averaging": "seed마다 R_S·P_in 계산 후 평균 (pooled = 세 seed 혼동행렬 합산 후 한 번 계산, 참고용)",
            "decision": decide(ok_all), "decision_pooled": decide(ok_all_pooled),
            "methods_agree": ok_all == ok_all_pooled, "models": out, "split": "val"}


def bootstrap_means(cells, metrics=TABLE_METRICS, n_boot=2000, seed=0, metric_fn=ev.core_metrics):
    """cells: {이름: evaluate_cell 결과}. 모든 cell에 같은 그룹 재표본을 써서 seed 평균 지표의 표본을 만든다.
    반환: {이름: {지표: np.array(n_boot)}} (재표본에 클래스가 빠져 nan이면 nan 그대로)."""
    groups = None
    for c in cells.values():
        if groups is None:
            groups = c["groups"]
        elif c["groups"] != groups:
            raise ValueError("모델마다 평가 그룹이 다릅니다 (같은 patch 목록·필터인지 확인)")
    rng = np.random.default_rng(seed)
    picks = [rng.choice(len(groups), size=len(groups), replace=True) for _ in range(n_boot)]
    out = {}
    for name, c in cells.items():
        mats = [np.stack([bg[g] for g in groups]) for bg in c["by_group"]]     # seed마다 (n_groups, 10, 10)
        samples = {k: np.empty(n_boot) for k in metrics}
        for b, idx in enumerate(picks):
            vals = {k: [] for k in metrics}
            for M in mats:
                m = metric_fn(M[idx].sum(0))
                for k in metrics:
                    vals[k].append(m[k])
            for k in metrics:
                samples[k][b] = np.nanmean(vals[k]) if not np.all(np.isnan(vals[k])) else np.nan
        out[name] = samples
    return out


def _f(x, fmt=".3f"):
    return "nan" if x is None else format(x, fmt)


def _ci(v, alpha=0.05):
    v = v[~np.isnan(v)]
    if not len(v):
        return None, None
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def cell_row(name, model, mode, budget, c, boot, metrics=TABLE_METRICS):
    sel = c["selection"]
    row = {"model": model, "mode": mode, "budget": str(budget), "n_seeds": len(c["seeds"]),
           "chosen_lr": sel.get("chosen_lr"), "chosen_variant": sel.get("chosen_variant", ""),
           "lr_at_edge": lr_at_edge(sel), "n_val": c["per_seed"][0]["n"]}
    for k in metrics:
        v = np.array([s[k] for s in c["per_seed"]], dtype=float)
        lo, hi = _ci(boot[k])
        row[f"{k}_mean"] = float(np.nanmean(v))
        row[f"{k}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
    key = metrics[0]
    row[f"{key}_per_seed"] = " ".join(f"{s}:{p[key]:.4f}" for s, p in zip(c["seeds"], c["per_seed"]))
    return row


def compare_row(a, b, budget, ca, cb, boot_a, boot_b, key="macro_f1_no_joints"):
    """A − B. seed 번호가 같으면 짝지은 차이, 다르면 평균끼리의 차이."""
    paired = ca["seeds"] == cb["seeds"]
    va = np.array([s[key] for s in ca["per_seed"]])
    vb = np.array([s[key] for s in cb["per_seed"]])
    diff = boot_a[key] - boot_b[key]
    lo, hi = _ci(diff)
    ok = ~np.isnan(diff)
    row = {"budget": str(budget), "A": a, "B": b, "metric": key, "paired_by_seed": paired,
           "diff_mean": float(va.mean() - vb.mean()), "diff_ci_low": lo, "diff_ci_high": hi,
           "frac_resamples_A_below_B": float((diff[ok] < 0).mean()) if ok.any() else None}
    if paired:
        d = va - vb
        row["seeds_A_below_B"] = f"{int((d < 0).sum())}/{len(d)}"
        row["diff_std_over_seeds"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return row


# ───────── CLI ─────────
def parse_spec(s):
    model, mode = s.split(":")
    return model, mode


def main(argv=None):
    L = _locked()
    ap = argparse.ArgumentParser(description="C6 결과표 (seed별 값, seed 평균 + group bootstrap CI)")
    ap.add_argument("--models", nargs="+", default=[], help="모델:모드 (예: M2:probe M3b:probe M4:finetune)")
    ap.add_argument("--budgets", nargs="+", default=[])
    ap.add_argument("--merge-decision", dest="merge_decision", action="store_true",
                    help="MERGE_CRITERIA.md 규칙으로 병합 결정 (M2·M4 probe all, val)")
    ap.add_argument("--merge-surface", dest="merge_surface", action="store_true",
                    help="6종 부록: 표면결함 5종을 한 클래스로 묶어 채점 (MERGE_CRITERIA.md 5절, 예측은 그대로)")
    ap.add_argument("--compare", nargs="*", default=[], help="A모델:모드-B모델:모드 (A − B)")
    ap.add_argument("--runs_root", default=L["output"]["root"])
    ap.add_argument("--patches", default=L["data"]["patch_list"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", dest="allow_test", action="store_true", help="--split test에 필요 (C6에서만)")
    ap.add_argument("--out", help="출력 경로 앞부분 (…_table.csv, …_compare.csv, ….json)")
    a = ap.parse_args(argv)

    if not a.merge_decision and not (a.models and a.budgets):
        ap.error("--models와 --budgets를 주거나 --merge-decision을 쓰세요")
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test 점수는 C6에서만 냅니다. --allow-test를 붙이세요")
    if a.merge_surface and a.merge_decision:
        ap.error("--merge-surface는 6종 부록 채점용입니다. 병합 결정(--merge-decision)은 9종 예측으로 따로 하세요")
    if a.merge_surface and not (a.models and a.budgets):
        ap.error("--merge-surface에는 --models와 --budgets가 필요합니다")
    if a.split == "test" and a.merge_decision:
        raise SystemExit("병합 결정은 val로만 합니다 (MERGE_CRITERIA.md). --merge-decision은 --split test와 같이 쓸 수 없습니다")

    from src.config import check_sha
    check_sha(a.patches, L["data"]["patch_sha256"], "patch_list")
    patches = ev.load_patches(a.patches)

    if a.merge_decision:
        d = merge_decision(a.runs_root, patches)
        for name, m in d["models"].items():
            print(f"{name}: R_S {m['R_S']:.3f} ({'<' if m['R_S_lt_0.50'] else '≥'} 0.50), "
                  f"P_in {m['P_in']:.3f} ({'≥' if m['P_in_ge_0.50'] else '<'} 0.50) → 조건 {'충족' if m['both'] else '불충족'}"
                  f"  | 합산 방식 R_S {m['pooled']['R_S']:.3f}, P_in {m['pooled']['P_in']:.3f}")
        print(f"결정: {'(b) 표면결함 5종 병합' if d['decision'] == 'b_merge_surface' else '(a) 9종 유지'}"
              + ("" if d["methods_agree"] else "  ⚠️ 합산 방식으로는 결정이 다름 (보고서에 함께 적기)"))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out + ".json", "w") as f:
                json.dump(d, f, indent=1, ensure_ascii=False)
            print(f"저장: {a.out}.json")
        if not a.models:
            return d
    specs = [parse_spec(s) for s in a.models]
    comps = [tuple(parse_spec(x) for x in c.split("-")) for c in a.compare]
    for A, B in comps:
        for s in (A, B):
            if s not in specs:
                raise SystemExit(f"--compare의 {s[0]}:{s[1]}가 --models에 없습니다")

    metrics = MERGED_METRICS if a.merge_surface else TABLE_METRICS
    metric_fn = merged_metrics if a.merge_surface else ev.core_metrics
    rows, crow, detail = [], [], {}
    for budget in a.budgets:
        cells = {}
        for model, mode in specs:
            sd = selection_dir(a.runs_root, model, mode, budget)
            try:
                cells[(model, mode)] = evaluate_cell(sd, patches, metrics, split=a.split, metric_fn=metric_fn)
            except FileNotFoundError as e:
                print(f"[건너뜀] {model} {mode} {budget}: {e}")
        if not cells:
            continue
        boot = bootstrap_means(cells, metrics, n_boot=a.bootstrap, seed=a.seed, metric_fn=metric_fn)
        for (model, mode), c in cells.items():
            r = cell_row(f"{model}:{mode}", model, mode, budget, c, boot[(model, mode)], metrics)
            rows.append(r)
            detail[f"{model}:{mode}:{budget}"] = {"seeds": c["seeds"], "per_seed": c["per_seed"],
                                                  "selection": c["selection"]}
            k = metrics[0]
            edge = f"  ⚠️ lr 끝값({r['lr_at_edge']})" if r["lr_at_edge"] else ""
            print(f"[{a.split}{' 6종' if a.merge_surface else ''}] {model:6s} {mode:9s} {budget:>4s}  {k} {r[k + '_mean']:.3f} ± {r[k + '_std']:.3f} "
                  f"[{_f(r[k + '_ci_low'])}, {_f(r[k + '_ci_high'])}]  seeds {r['n_seeds']}{edge}")
        for A, B in comps:
            if A in cells and B in cells:
                cr = compare_row(f"{A[0]}:{A[1]}", f"{B[0]}:{B[1]}", budget, cells[A], cells[B], boot[A], boot[B])
                crow.append(cr)
                print(f"   {cr['A']} − {cr['B']} {budget:>4s}: {cr['diff_mean']:+.3f} "
                      f"[{_f(cr['diff_ci_low'], '+.3f')}, {_f(cr['diff_ci_high'], '+.3f')}]"
                      + (f", seed {cr['seeds_A_below_B']}에서 A가 낮음" if cr["paired_by_seed"] else ""))

    meta = {"split": a.split, "eval_set": "pure==1 & copy==0", "n_boot": a.bootstrap, "boot_seed": a.seed,
            "unit": "group_id", "ci": "seed 평균 지표의 group bootstrap 95% 분위수", "patch_sha256": L["data"]["patch_sha256"],
            "merged_surface": a.merge_surface, "classes": MERGED_NAMES if a.merge_surface else ev.CLASS_NAMES}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out + "_table.csv", index=False)
        if crow:
            pd.DataFrame(crow).to_csv(a.out + "_compare.csv", index=False)
        with open(a.out + ".json", "w") as f:
            json.dump({"meta": meta, "table": rows, "compare": crow, "detail": detail}, f, indent=1,
                      ensure_ascii=False, default=float)
        print(f"저장: {a.out}_table.csv" + (f", {a.out}_compare.csv" if crow else "") + f", {a.out}.json")
    return rows, crow


if __name__ == "__main__":
    main()
