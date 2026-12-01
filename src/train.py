"""B1 공통 학습 스크립트.

사용 (레포 루트에서, Colab 템플릿 0~6번 셀 실행 후):
  python -m src.train --config configs/examples/M2.yaml --mode probe --budget 1 5 10 50 all
  python -m src.train --config configs/examples/M2.yaml --mode finetune --budget all --seeds 0
  python -m src.train --config configs/examples/M2.yaml --mode probe --budget 5 --smoke   # 빠른 동작 확인

- (모델, 모드, 예산)마다 lr 후보 × seed를 모두 돌린다. --seeds/--lrs로 나눠 돌려도 된다.
- 끝난 run(result.json 있음)은 건너뛰고, fine-tuning은 last.pt에서 이어 간다 (Colab 끊김 대비).
- 한 예산의 run이 모두 끝나면 seed 평균 val로 lr을 골라 selection.json에 적는다.
- 저장되는 가중치(best.pt / head.pt)는 마지막 epoch가 아니라 early stopping이 고른 val 최고 시점이다.

다른 파트가 쓰는 함수: load_run(run_dir) → (이미지 → logit) nn.Module, cfg
"""
import argparse
import copy
import csv
import json
import math
import os
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score

from src.config import budgets_for, load_config, seeds_for, sha256
from src.data import PatchDataset, load_table, split_rows, train_rows
from src.models import build_backbone, build_classifier, PatchClassifier

JOINTS = 4  # locked.classes에서 Joints의 index (선택 지표에서 제외)


# ───────── 지표 (eval.py가 공식. 여기 값은 early stopping·lr 선택용) ─────────
def metrics(y, logits, n_classes):
    pred = logits.argmax(1)
    labels_nj = [c for c in range(n_classes) if c != JOINTS]
    return {
        "val_macro_f1_no_joints": float(f1_score(y, pred, labels=labels_nj, average="macro", zero_division=0)),
        "val_macro_f1": float(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "val_acc": float((pred == y).mean()),
    }


def class_weights(y, n_classes, kind):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    present = counts > 0
    if kind == "inverse_sqrt_freq":
        w[present] = 1 / np.sqrt(counts[present])
    elif kind == "inverse_freq":
        w[present] = 1 / counts[present]
    elif kind in (None, "none"):
        w[present] = 1
    else:
        raise ValueError(f"class_weight '{kind}' 없음")
    w *= len(y) / (w[y].sum())          # 샘플 평균 가중치 = 1
    return torch.tensor(w, dtype=torch.float32)


# ───────── 경로·기록 ─────────
def lr_str(lr):
    return f"{lr:g}"


def run_dir_of(cfg, mode, budget, seed, lr, root=None):
    root = root or cfg["locked"]["output"]["root"]
    return os.path.join(root, cfg["output_model_id"], mode, str(budget), f"seed{seed}", f"lr{lr_str(lr)}")


def env_info(cfg):
    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""
    return {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__, "python": platform.python_version(),
        "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "patch_sha256": cfg["locked"]["data"]["patch_sha256"],
    }


def save_predictions(path, rows, logits):
    n = logits.shape[1]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patch_id", "label"] + [f"logit_{i}" for i in range(n)])
        for pid, y, lg in zip(rows["patch_id"], rows["y"], logits):
            w.writerow([pid, int(y)] + [f"{v:.6g}" for v in lg])
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(ds, batch, shuffle, seed, workers):
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=g, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=False)


# ───────── probe: 특징 한 번 추출 → 선형 head ─────────
@torch.no_grad()
def extract_features(backbone, rows, cfg, workers, batch=128):
    dev = device()
    backbone.eval().to(dev)
    ds = PatchDataset(rows.sort_values("image_path"), cfg)          # 같은 이미지를 연달아 읽어 캐시 활용
    out, order = [], []
    for x, _, idx in _loader(ds, batch, False, 0, workers):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            f = backbone(x.to(dev, non_blocking=True))
        out.append(f.float().cpu())
        order.append(idx)
    feats = torch.cat(out)
    order = torch.cat(order)
    pids = ds.rows["patch_id"].to_numpy()[order.numpy()]
    return dict(zip(pids, feats))


def backbone_id(cfg):
    """특징 캐시가 어떤 백본으로 만들어졌는지. 체크포인트는 파일 해시까지 넣음 (SSL을 다시 돌리면 달라짐)."""
    m = cfg["model"]
    tag = f"{m['library']}:{m['backbone']}:{m['weights']}:{m['normalize']}"
    if m["library"] == "checkpoint":
        tag += ":" + sha256(m["weights"])[:16]
    return tag


def feature_cache(cfg, table, args):
    """filters.train ∪ filters.val 전체 patch의 특징. Drive에 캐시.
    캐시의 backbone_id가 지금 config와 다르면(백본·가중치·정규화·체크포인트가 바뀜) 버리고 다시 뽑는다."""
    rows = pd.concat([split_rows(cfg, table, "train"), split_rows(cfg, table, "val")], ignore_index=True)
    if args.smoke:
        return None, rows
    root = cfg["locked"]["output"]["features_root"]
    path = os.path.join(root, cfg["output_model_id"], cfg["locked"]["data"]["patch_sha256"][:16] + ".pt")
    bid = backbone_id(cfg)
    if os.path.exists(path):
        cache = torch.load(path)
        if cache.get("backbone_id") != bid:
            print(f"특징 캐시를 다시 만듭니다: 캐시 {cache.get('backbone_id', '(기록 없음, 옛 캐시)')} ≠ 지금 {bid}")
        elif set(rows["patch_id"]) <= set(cache["patch_id"]):
            print(f"특징 캐시 사용: {path}")
            return dict(zip(cache["patch_id"], cache["feats"].float())), rows
    print(f"특징 추출: {len(rows)}개 patch → {path}")
    t = time.time()
    backbone, _ = build_backbone(cfg)
    fd = extract_features(backbone, rows, cfg, args.workers)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pids = list(fd)
    torch.save({"patch_id": pids, "feats": torch.stack([fd[p] for p in pids]).half(),
                "model": cfg["output_model_id"], "backbone_id": bid, "seconds": time.time() - t}, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"특징 추출 완료 ({time.time() - t:.0f}초)")
    return fd, rows


def train_probe(cfg, tr, va, feats, seed, lr, rdir, args):
    L = cfg["locked"]
    n_cls = len(L["classes"])
    dev = device()
    Xtr = torch.stack([feats[p] for p in tr["patch_id"]]).to(dev)
    Xva = torch.stack([feats[p] for p in va["patch_id"]]).to(dev)
    ytr = torch.tensor(tr["y"].to_numpy(), device=dev)
    yva = va["y"].to_numpy()

    torch.manual_seed(seed)
    head = nn.Linear(Xtr.shape[1], n_cls).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=L["probe"]["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(tr["y"].to_numpy(), n_cls, L["loss"]["class_weight"]).to(dev))
    g = torch.Generator(device="cpu").manual_seed(seed)
    bs = L["probe"]["batch_size"]
    max_ep = 2 if args.smoke else L["search"]["max_epochs_probe"]
    patience = L["search"]["early_stop_patience_probe"]
    key = L["search"]["select_by"]

    best, best_ep, bad, best_state, best_logits, log = -1, -1, 0, None, None, []
    for ep in range(1, max_ep + 1):
        head.train()
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = loss_fn(head(Xtr[b]), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        head.eval()
        with torch.no_grad():
            lg = head(Xva).float().cpu().numpy()
        m = metrics(yva, lg, n_cls)
        log.append({"epoch": ep, "train_loss": tot / len(Xtr), **m})
        if m[key] > best:
            best, best_ep, bad = m[key], ep, 0
            best_state = copy.deepcopy(head.state_dict())
            best_logits = lg
        else:
            bad += 1
            if bad >= patience:
                break
    torch.save({"head": best_state, "epoch": best_ep}, os.path.join(rdir, "head.pt"))
    return best_logits, best_ep, log


# ───────── fine-tuning / scratch ─────────
def train_finetune(cfg, tr, va, seed, lr, rdir, args):
    L = cfg["locked"]
    F_ = L["finetune"]
    n_cls = len(L["classes"])
    dev = device()
    key = L["search"]["select_by"]
    max_ep = 2 if args.smoke else L["search"]["max_epochs_finetune"]
    patience = L["search"]["early_stop_patience_finetune"]
    micro = args.micro_batch or F_["batch_size"]
    accum = max(1, F_["batch_size"] // micro)
    # 기본 0 = 한 epoch에 데이터 한 바퀴. >0이면 데이터가 적어도 epoch당 최소 그만큼 업데이트 (M1_long 예외에서만)
    min_steps = int(F_.get("min_steps_per_epoch", 0) or 0)
    repeats = math.ceil(min_steps * F_["batch_size"] / len(tr)) if min_steps else 1   # 각 patch를 같은 횟수만큼

    torch.manual_seed(seed)
    model = build_classifier(cfg, pretrained=cfg["model"]["library"] != "custom").to(dev)
    tr_ds = PatchDataset(tr, cfg, augment=True, seed=seed, repeats=repeats)
    va_ds = PatchDataset(va, cfg)
    tr_dl = _loader(tr_ds, micro, True, seed, args.workers)
    va_dl = _loader(va_ds, 128, False, 0, args.workers)

    steps_per_ep = math.ceil(len(tr_dl) / accum)
    total = steps_per_ep * max_ep
    warm = steps_per_ep * F_["warmup_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=F_["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = F_["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(tr["y"].to_numpy(), n_cls, L["loss"]["class_weight"]).to(dev))

    state = {"epoch": 0, "best": -1.0, "best_ep": -1, "bad": 0, "log": []}
    last = os.path.join(rdir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"  이어 돌리기: epoch {state['epoch']}부터 (best {state['best']:.4f} @ {state['best_ep']})")

    yva = va["y"].to_numpy()
    while state["epoch"] < max_ep and state["bad"] < patience:
        ep = state["epoch"] + 1
        t = time.time()
        tr_ds.epoch = ep
        tr_dl = _loader(tr_ds, micro, True, seed * 1000 + ep, args.workers)
        model.train()
        tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y, _) in enumerate(tr_dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(tr_dl):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            tot += loss.item() * len(y); n += len(y)
        lg = predict_loader(model, va_dl)
        m = metrics(yva, lg, n_cls)
        state["log"].append({"epoch": ep, "train_loss": tot / n, **m, "seconds": round(time.time() - t, 1)})
        print(f"  epoch {ep}: loss {tot / n:.4f}  {key} {m[key]:.4f}  ({time.time() - t:.0f}초)")
        if m[key] > state["best"]:
            state.update(best=m[key], best_ep=ep, bad=0)
            torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(rdir, "best.pt.tmp"))
            os.replace(os.path.join(rdir, "best.pt.tmp"), os.path.join(rdir, "best.pt"))
            save_predictions(os.path.join(rdir, "val_predictions.csv"), va, lg)
        else:
            state["bad"] += 1
        state["epoch"] = ep
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last + ".tmp")
        os.replace(last + ".tmp", last)
    os.remove(last)                     # 끝난 run은 용량 큰 last.pt를 지움 (best.pt는 남김)
    return state["best_ep"], state["log"]


@torch.no_grad()
def predict_loader(model, dl):
    dev = device()
    model.eval()
    out = []
    for x, _, _ in dl:
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


# ───────── run 하나 ─────────
SMOKE_ROOT = os.environ.get("RG_SMOKE_ROOT", "/content/smoke_runs")


def run_one(cfg, table, mode, budget, seed, lr, feats, args):
    root = SMOKE_ROOT if args.smoke else None
    rdir = run_dir_of(cfg, mode, budget, seed, lr, root)
    if os.path.exists(os.path.join(rdir, "result.json")):
        print(f"[건너뜀] {rdir}")
        return
    os.makedirs(rdir, exist_ok=True)
    tr = train_rows(cfg, table, budget, seed)
    va = split_rows(cfg, table, "val")
    if args.smoke:
        tr, va = tr.head(40), va.sample(min(60, len(va)), random_state=0)
    print(f"[{cfg['output_model_id']} {mode} {budget} seed{seed} lr{lr_str(lr)}] train {len(tr)} / val {len(va)}")
    used = {k: v for k, v in cfg.items() if k != "config_path"}
    used.update(mode=mode, budget=str(budget), seed=seed, lr=lr, config_path=cfg["config_path"])
    with open(os.path.join(rdir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(used, f, allow_unicode=True, sort_keys=False)
    t = time.time()
    if mode == "probe":
        lg, best_ep, log = train_probe(cfg, tr, va, feats, seed, lr, rdir, args)
        save_predictions(os.path.join(rdir, "val_predictions.csv"), va, lg)
    else:
        best_ep, log = train_finetune(cfg, tr, va, seed, lr, rdir, args)
    with open(os.path.join(rdir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader(); w.writerows(log)
    best = next(r for r in log if r["epoch"] == best_ep)
    save_json(os.path.join(rdir, "result.json"), {
        "model": cfg["output_model_id"], "mode": mode, "budget": str(budget), "seed": seed, "lr": lr,
        "n_train": len(tr), "n_val": len(va), "best_epoch": best_ep, "epochs_run": len(log),
        **{k: v for k, v in best.items() if k.startswith("val_")},
        "wall_time_s": round(time.time() - t, 1), **env_info(cfg)})
    print(f"  → best epoch {best_ep}, {cfg['locked']['search']['select_by']} "
          f"{best[cfg['locked']['search']['select_by']]:.4f} ({time.time() - t:.0f}초)")


def select_lr(cfg, mode, budget, root=None):
    """seed 평균 val로 lr 하나 선택. 모든 lr × seed가 끝났을 때만 selection.json을 쓴다."""
    key = cfg["locked"]["search"]["select_by"]
    lrs = cfg["run"]["lr_grid"][mode]
    seeds = seeds_for(cfg, budget)
    table, missing = {}, []
    for lr in lrs:
        vals = []
        for s in seeds:
            p = os.path.join(run_dir_of(cfg, mode, budget, s, lr, root), "result.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))[key])
            else:
                missing.append((s, lr))
        table[lr_str(lr)] = vals
    if missing:
        print(f"[선택 보류] {mode} {budget}: 남은 run {len(missing)}개 (seed, lr) = {missing[:6]}")
        return None
    means = {lr: float(np.mean(v)) for lr, v in table.items()}
    chosen = max(means, key=means.get)
    out = {"select_by": key, "rule": "seed_mean_val", "chosen_lr": float(chosen), "mean": means,
           "per_seed": table, "seeds": seeds,
           "chosen_runs": [run_dir_of(cfg, mode, budget, s, float(chosen), root) for s in seeds]}
    sdir = os.path.dirname(os.path.dirname(run_dir_of(cfg, mode, budget, seeds[0], lrs[0], root)))
    save_json(os.path.join(sdir, "selection.json"), out)
    print(f"[선택] {mode} {budget}: lr {chosen} (seed 평균 {key} {means[chosen]:.4f}) → {sdir}/selection.json")
    if chosen in (lr_str(lrs[0]), lr_str(lrs[-1])):
        print("  ⚠️ 고른 lr이 후보의 끝값입니다. pilot이면 범위를 다시 보세요")
    return out


# ───────── 다른 파트용: run 폴더 → 모델 ─────────
def load_run(run_dir, map_location="cpu"):
    """run 폴더에서 (이미지 → logit) 모델을 다시 만든다. val 최고 시점 가중치. eval 모드로 돌려줌.

    model, cfg = load_run(".../runs/M2/probe/all/seed0/lr0.001")
    x = load_patch(row, cfg)[None]            # src.data.load_patch (학습과 같은 전처리)
    logits = model(x)
    """
    with open(os.path.join(run_dir, "config_used.yaml")) as f:
        cfg = yaml.safe_load(f)
    if cfg["mode"] == "probe":
        backbone, dim = build_backbone(cfg)
        head = nn.Linear(dim, len(cfg["locked"]["classes"]))
        head.load_state_dict(torch.load(os.path.join(run_dir, "head.pt"), map_location=map_location)["head"])
        model = PatchClassifier(backbone, head)
    else:
        model = build_classifier(cfg, pretrained=False)
        model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=map_location)["model"])
    return model.eval(), cfg


# ───────── CLI ─────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="RailGuard 공통 학습 (B1)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["probe", "finetune", "scratch", "zeroshot"])
    ap.add_argument("--budget", nargs="+", required=True, help="1 5 10 50 all 중 여러 개 가능")
    ap.add_argument("--seeds", nargs="+", type=int, help="기본: 예산의 모든 seed")
    ap.add_argument("--lrs", nargs="+", type=float, help="기본: lr_grid 전체")
    ap.add_argument("--micro_batch", type=int, help="GPU 메모리 부족 시 (예: 32 → 기울기 누적 2번, 실효 배치 64 유지)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="동작 확인용: 데이터 일부·2 epoch, /content/smoke_runs에 저장")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.mode == "zeroshot":
        raise SystemExit("zero-shot(M5)은 B1 범위가 아닙니다. C의 프롬프트 스크립트를 쓰세요")
    if args.mode not in cfg["run"]["modes"]:
        raise SystemExit(f"{cfg['model']['id']}의 run.modes {cfg['run']['modes']}에 {args.mode}가 없습니다")
    allowed = [str(b) for b in budgets_for(cfg, args.mode)]
    for b in args.budget:
        if b not in allowed:
            raise SystemExit(f"{args.mode} 모드는 예산 {allowed}만 가능합니다 (요청 {b})")
    grid = cfg["run"]["lr_grid"][args.mode]
    lrs = args.lrs or grid
    for lr in lrs:
        if not any(abs(lr - g) < 1e-12 for g in grid):
            raise SystemExit(f"lr {lr}은 lr_grid {grid}에 없습니다 (탐색 범위는 config에 먼저 적기)")

    table = load_table(cfg)
    feats = None
    if args.mode == "probe":
        feats, rows = feature_cache(cfg, table, args)
        if feats is None:                                   # smoke: 캐시 없이 필요한 만큼만 추출
            need = []
            for b in args.budget:
                for s in (args.seeds or seeds_for(cfg, b)):
                    need.append(train_rows(cfg, table, b, s).head(40))
            need.append(split_rows(cfg, table, "val").sample(min(60, len(split_rows(cfg, table, "val"))), random_state=0))
            rows = pd.concat(need).drop_duplicates("patch_id")
            backbone, _ = build_backbone(cfg)
            feats = extract_features(backbone, rows, cfg, args.workers)

    for b in args.budget:
        seeds = args.seeds or seeds_for(cfg, b)
        for s in seeds:
            for lr in lrs:
                run_one(cfg, table, args.mode, b, s, lr, feats, args)
        select_lr(cfg, args.mode, b, SMOKE_ROOT if args.smoke else None)


if __name__ == "__main__":
    main()
