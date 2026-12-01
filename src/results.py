"""C6 결과표: selection.json의 chosen_runs → eval.py → seed별 값, seed 평균과 group bootstrap 95% CI.

  python -m src.results --models M2:probe M3b:probe --budgets 1 5 10 50 all \
      --compare M3b:probe-M2:probe --out /content/drive/MyDrive/railguard/results/val_M2_M3b_probe

- 입력: <runs_root>/<model>/<mode>/<budget>/selection.json 과 chosen_runs의 val_predictions.csv
  chosen_runs의 절대경로는 실행한 PC 경로(Colab /content/…, 5080 /mnt/g/…)라 쓰지 않고, selection.json이 있는
  폴더 아래 seed{n}/lr{lr}로 다시 만든다.
- 평가: eval.py와 같음 (pure==1 & copy==0, 클래스 순서 검사, group_id 단위 bootstrap)
- seed 평균의 CI: bootstrap 한 번에 val 그룹을 다시 뽑고, 그 그룹으로 모든 seed의 지표를 계산해 평균 → 분위수.
  (seed마다 따로 낸 CI를 평균하는 것보다 맞는 방법. seed 간 차이는 std로 따로 적음)
- 비교 A-B: 같은 그룹 재표본 + 같은 seed 번호끼리 짝 (few-shot은 seed가 같으면 학습 patch 목록이 같음)
  → 차이의 CI와 A<B인 재표본 비율
- val만. test 점수는 C6에서 따로 (--allow-test 없음)
- 출력: <out>_table.csv (모델·모드·예산마다 한 줄), <out>_compare.csv, <out>.json (전부)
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
def load_main(pred_path, patches):
    """eval.evaluate와 같은 검사·필터를 거친 주 평가 행 (pure==1 & copy==0)."""
    df = ev.merge(ev.load_predictions(pred_path), patches)
    other = sorted(set(df["split"]) - {"val"})
    if other:
        raise ValueError(f"{pred_path}: val이 아닌 split {other}")
    return df[(df["pure"] == 1) & (df["copy"] == 0)]


def group_confusions(df):
    return {g: ev.confusion(d["label"].to_numpy(), d["pred"].to_numpy()) for g, d in df.groupby("group_id")}


def evaluate_cell(sel_dir, patches, metrics=TABLE_METRICS):
    """(모델, 모드, 예산) 하나: seed별 지표와 그룹별 혼동행렬."""
    sel, runs = chosen_run_dirs(sel_dir)
    seeds, per_seed, by_group, groups = [], [], [], None
    for seed, rd in runs:
        pred = os.path.join(rd, "val_predictions.csv")
        if not os.path.exists(pred):
            raise FileNotFoundError(f"{pred} 없음 (fine-tune run이면 python -m src.predict --run_dir {rd} --split val)")
        df = load_main(pred, patches)
        g = sorted(df["group_id"].unique())
        if groups is None:
            groups = g
        elif g != groups:
            raise ValueError(f"{rd}: val 그룹이 다른 seed와 다릅니다")
        m = ev.core_metrics(ev.confusion(df["label"].to_numpy(), df["pred"].to_numpy()))
        seeds.append(seed)
        per_seed.append({k: m[k] for k in metrics} | {"n": m["n"]})
        by_group.append(group_confusions(df))
    return {"selection": sel, "seeds": seeds, "per_seed": per_seed, "by_group": by_group, "groups": groups}


def bootstrap_means(cells, metrics=TABLE_METRICS, n_boot=2000, seed=0):
    """cells: {이름: evaluate_cell 결과}. 모든 cell에 같은 그룹 재표본을 써서 seed 평균 지표의 표본을 만든다.
    반환: {이름: {지표: np.array(n_boot)}} (재표본에 클래스가 빠져 nan이면 nan 그대로)."""
    groups = None
    for c in cells.values():
        if groups is None:
            groups = c["groups"]
        elif c["groups"] != groups:
            raise ValueError("모델마다 val 그룹이 다릅니다 (같은 patch 목록·필터인지 확인)")
    rng = np.random.default_rng(seed)
    picks = [rng.choice(len(groups), size=len(groups), replace=True) for _ in range(n_boot)]
    out = {}
    for name, c in cells.items():
        mats = [np.stack([bg[g] for g in groups]) for bg in c["by_group"]]     # seed마다 (n_groups, 10, 10)
        samples = {k: np.empty(n_boot) for k in metrics}
        for b, idx in enumerate(picks):
            vals = {k: [] for k in metrics}
            for M in mats:
                m = ev.core_metrics(M[idx].sum(0))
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
    ap = argparse.ArgumentParser(description="C6 val 결과표 (seed별 값, seed 평균 + group bootstrap CI)")
    ap.add_argument("--models", nargs="+", required=True, help="모델:모드 (예: M2:probe M3b:probe M4:finetune)")
    ap.add_argument("--budgets", nargs="+", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="A모델:모드-B모델:모드 (A − B)")
    ap.add_argument("--runs_root", default=L["output"]["root"])
    ap.add_argument("--patches", default=L["data"]["patch_list"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="출력 경로 앞부분 (…_table.csv, …_compare.csv, ….json)")
    a = ap.parse_args(argv)

    from src.config import check_sha
    check_sha(a.patches, L["data"]["patch_sha256"], "patch_list")
    patches = ev.load_patches(a.patches)
    specs = [parse_spec(s) for s in a.models]
    comps = [tuple(parse_spec(x) for x in c.split("-")) for c in a.compare]
    for A, B in comps:
        for s in (A, B):
            if s not in specs:
                raise SystemExit(f"--compare의 {s[0]}:{s[1]}가 --models에 없습니다")

    rows, crow, detail = [], [], {}
    for budget in a.budgets:
        cells = {}
        for model, mode in specs:
            sd = selection_dir(a.runs_root, model, mode, budget)
            try:
                cells[(model, mode)] = evaluate_cell(sd, patches)
            except FileNotFoundError as e:
                print(f"[건너뜀] {model} {mode} {budget}: {e}")
        if not cells:
            continue
        boot = bootstrap_means(cells, n_boot=a.bootstrap, seed=a.seed)
        for (model, mode), c in cells.items():
            r = cell_row(f"{model}:{mode}", model, mode, budget, c, boot[(model, mode)])
            rows.append(r)
            detail[f"{model}:{mode}:{budget}"] = {"seeds": c["seeds"], "per_seed": c["per_seed"],
                                                  "selection": c["selection"]}
            k = TABLE_METRICS[0]
            edge = f"  ⚠️ lr 끝값({r['lr_at_edge']})" if r["lr_at_edge"] else ""
            print(f"{model:6s} {mode:9s} {budget:>4s}  {k} {r[k + '_mean']:.3f} ± {r[k + '_std']:.3f} "
                  f"[{_f(r[k + '_ci_low'])}, {_f(r[k + '_ci_high'])}]  seeds {r['n_seeds']}{edge}")
        for A, B in comps:
            if A in cells and B in cells:
                cr = compare_row(f"{A[0]}:{A[1]}", f"{B[0]}:{B[1]}", budget, cells[A], cells[B], boot[A], boot[B])
                crow.append(cr)
                print(f"   {cr['A']} − {cr['B']} {budget:>4s}: {cr['diff_mean']:+.3f} "
                      f"[{_f(cr['diff_ci_low'], '+.3f')}, {_f(cr['diff_ci_high'], '+.3f')}]"
                      + (f", seed {cr['seeds_A_below_B']}에서 A가 낮음" if cr["paired_by_seed"] else ""))

    meta = {"split": "val", "eval_set": "pure==1 & copy==0", "n_boot": a.bootstrap, "boot_seed": a.seed,
            "unit": "group_id", "ci": "seed 평균 지표의 group bootstrap 95% 분위수", "patch_sha256": L["data"]["patch_sha256"]}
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
