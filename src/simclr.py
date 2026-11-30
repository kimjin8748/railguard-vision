"""B2 SimCLR 사전학습 (파일 이름을 ssl.py로 하면 파이썬 표준 ssl 모듈과 충돌해서 simclr.py)

 (M3a: 처음부터, M3b: ImageNet에서 이어서).

사용 (레포 루트, 노트북 템플릿 0~6번 셀 실행 후, GPU):
  python -m src.simclr --config configs/ssl/M3b.yaml --smoke     # 동작 확인 (몇 분, /content/smoke_ssl에 저장)
  python -m src.simclr --config configs/ssl/M3b.yaml             # 실제 학습 → Drive checkpoints/ssl/M3b/

설계 (locked.ssl)
- 입력: split_v2.csv에서 split == train인 이미지만 (val·test 누수 없음). 처음에 전부 RAM에 올림.
- view: 원본에서 64~160px 정사각형을 무작위로 잘라 128px로 (하류 patch 128px와 비슷한 크기).
  검은 여백(grey < 10)이 5% 넘는 crop은 다시 뽑음. 위치는 균일 무작위 (box 정보 안 씀).
- 증강은 GPU에서: 반전·90° 회전·밝기/대비/채도(약하게)·약한 blur. hue·grayscale 없음 (색 단서 보존).
- 손실: NT-Xent (온도 0.2), MLP head 2048→2048→128.
- eval_every_steps마다 kNN(k=20)으로 val macro_f1_no_joints를 재고, 가장 좋은 시점의 backbone을
  backbone_final.pt로 저장 (학습 초반 10% 제외). 같은 주기로 last.pt를 저장해 끊겨도 이어 감.
- backbone_final.pt는 timm resnet50(num_classes=0)의 state_dict → configs/examples/M3a·M3b.yaml이 그대로 읽음.
"""
import argparse
import copy
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align

from src.config import _merge, _read, check_sha
from src.data import crop_pixels, load_table, split_rows
from src.train import metrics

SMOKE_ROOT = os.environ.get("RG_SMOKE_SSL", "/content/smoke_ssl")


# ───────── config ─────────
def load_ssl_config(path):
    child, base = _read(path)
    if base is None or "locked" in child:
        raise ValueError(f"{path}: inherit: ../_base.yaml이 필요하고 locked는 바꿀 수 없습니다")
    cfg = _merge(base, child)
    for k in ["init", "lr", "steps"]:
        if cfg.get("ssl_run", {}).get(k) is None:
            raise ValueError(f"{path}: ssl_run.{k}가 비어 있습니다")
    if cfg["ssl_run"]["init"] not in ("pretrained", "scratch"):
        raise ValueError("ssl_run.init은 pretrained 또는 scratch")
    cfg["output_model_id"] = cfg["model"]["id"]
    cfg["config_path"] = os.path.abspath(path)
    return cfg


# ───────── 데이터 ─────────
def train_images(cfg):
    d = cfg["locked"]["data"]
    check_sha(d["split_csv"], d["split_sha256"], "split_csv")
    s = pd.read_csv(d["split_csv"])
    paths = s.loc[s["split"] == "train", "image"].tolist()
    if not paths:
        raise ValueError("split_csv에 train 이미지가 없습니다")
    return [os.path.join(d["extract_to"], p) for p in paths]


def load_images(paths, workers=4):
    """모든 train 이미지를 uint8 (N, 3, H, W) CPU tensor 하나에 바로 채움 (RAM 2,147장 × 640² ≈ 2.6GB, 중간 복사 없음).
    크기가 다르면 오른쪽·아래를 0(검정)으로 채움 → 검은 여백 검사로 걸러짐."""
    def size(p):
        with Image.open(p) as im:
            return im.size
    with ThreadPoolExecutor(workers) as ex:
        sz = list(ex.map(size, paths))
    W = max(w for w, h in sz)
    H = max(h for w, h in sz)
    out = torch.zeros(len(paths), 3, H, W, dtype=torch.uint8)
    def fill(i):
        with Image.open(paths[i]) as im:
            a = torch.from_numpy(np.array(im.convert("RGB")))
        out[i, :, :a.shape[0], :a.shape[1]] = a.permute(2, 0, 1)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fill, range(len(paths))))
    return out, torch.tensor(sz, dtype=torch.float32)          # sizes: (w, h)


class ViewMaker:
    """GPU에서 crop + 증강 + 정규화."""

    def __init__(self, cfg, device):
        S = cfg["locked"]["ssl"]
        self.S, self.dev = S, device
        self.lo, self.hi = S["crop_px"]
        self.out = S["input_size"]
        norm = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
        self.mean = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)
        bm = S["black_margin_reject"]
        self.dark_thr, self.dark_max = bm["grey_below"] / 255, bm["max_fraction"]

    def _boxes(self, sizes, g):
        n = len(sizes)
        side = torch.empty(n).uniform_(self.lo, self.hi, generator=g)
        side = torch.minimum(side, sizes.min(1).values)
        x0 = torch.rand(n, generator=g) * (sizes[:, 0] - side)
        y0 = torch.rand(n, generator=g) * (sizes[:, 1] - side)
        return torch.stack([x0, y0, x0 + side, y0 + side], 1)

    def crops(self, imgs, sizes, g, tries=10):
        """imgs: float (B,3,H,W) on GPU in [0,1]. 이미지마다 crop 하나."""
        B = len(imgs)
        idx = torch.arange(B, dtype=torch.float32).view(-1, 1)
        boxes = self._boxes(sizes, g)
        out = None
        todo = torch.arange(B)
        for t in range(tries):
            bx = torch.cat([idx[todo], boxes[todo]], 1).to(self.dev)
            c = roi_align(imgs, bx, output_size=self.out, spatial_scale=1.0, sampling_ratio=2, aligned=True)
            out = c if out is None else out.index_copy_(0, todo.to(self.dev), c)
            dark = (out[todo.to(self.dev)].mean(1) < self.dark_thr).float().mean((1, 2)) > self.dark_max
            if not dark.any() or t == tries - 1:
                break
            todo = todo[dark.cpu()]
            boxes[todo] = self._boxes(sizes[todo], g)
        return out

    def augment(self, x, g):
        A = self.S["augment"]
        B = len(x)
        r = lambda: torch.rand(B, generator=g).to(self.dev)
        if A.get("hflip"):
            m = r() < 0.5
            x = torch.where(m.view(-1, 1, 1, 1), x.flip(-1), x)
        if A.get("vflip"):
            m = r() < 0.5
            x = torch.where(m.view(-1, 1, 1, 1), x.flip(-2), x)
        if A.get("rot90"):
            k = torch.randint(0, 4, (B,), generator=g).to(self.dev)
            for kk in (1, 2, 3):
                m = k == kk
                if m.any():
                    x[m] = torch.rot90(x[m], kk, dims=(2, 3))
        on = (r() < A["color_p"]).float().view(-1, 1, 1, 1)
        def factor(a):
            return 1 + on * (r().view(-1, 1, 1, 1) * 2 - 1) * a
        x = x * factor(A["brightness"])
        grey = x.mean(1, keepdim=True)
        x = (x - grey.mean((2, 3), keepdim=True)) * factor(A["contrast"]) + grey.mean((2, 3), keepdim=True)
        grey = x.mean(1, keepdim=True)
        x = grey + (x - grey) * factor(A["saturation"])
        x = x.clamp(0, 1)
        if A.get("blur_p", 0) > 0:
            x = self._blur(x, r() < A["blur_p"], A["blur_sigma"], g)
        return (x - self.mean) / self.std

    def _blur(self, x, mask, sig_range, g, k=7):
        if not mask.any():
            return x
        xb = x[mask]
        n = len(xb)
        sig = torch.empty(n).uniform_(*sig_range, generator=g).to(self.dev)
        t = torch.arange(k, device=self.dev, dtype=x.dtype) - k // 2
        ker = torch.exp(-(t.view(1, -1) ** 2) / (2 * sig.view(-1, 1) ** 2))
        ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(3, 0)         # (n*3, k)
        y = xb.reshape(1, n * 3, *xb.shape[2:])
        y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), ker.view(n * 3, 1, 1, k), groups=n * 3)
        y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), ker.view(n * 3, 1, k, 1), groups=n * 3)
        x = x.clone()
        x[mask] = y.view_as(xb)
        return x


# ───────── 모델 ─────────
class SimCLR(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import timm
        m, S = cfg["model"], cfg["locked"]["ssl"]
        pre = cfg["ssl_run"]["init"] == "pretrained"
        name = f"{m['backbone']}.{m['weights']}" if pre else m["backbone"]
        self.backbone = timm.create_model(name, pretrained=pre, num_classes=0)
        d = self.backbone.num_features
        hid, out = S["projection"]
        self.head = nn.Sequential(nn.Linear(d, hid, bias=False), nn.BatchNorm1d(hid), nn.ReLU(inplace=True),
                                  nn.Linear(hid, out))

    def forward(self, x):
        return self.head(self.backbone(x))


def nt_xent(z1, z2, tau):
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = len(z1)
    sim = z @ z.t() / tau
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target), z[:n].std(0).mean().item()


# ───────── kNN 평가 (모니터링·체크포인트 선택) ─────────
class KNNEval:
    def __init__(self, cfg, device, smoke=False):
        table = load_table(cfg)
        self.bank_rows = split_rows(cfg, table, cfg["locked"]["ssl"]["knn"]["bank"]).reset_index(drop=True)
        self.query_rows = split_rows(cfg, table, cfg["locked"]["ssl"]["knn"]["query"]).reset_index(drop=True)
        if smoke:
            self.bank_rows = self.bank_rows.sample(min(300, len(self.bank_rows)), random_state=0).reset_index(drop=True)
            self.query_rows = self.query_rows.sample(min(100, len(self.query_rows)), random_state=0).reset_index(drop=True)
        t = time.time()
        self.bank_x = self._load(cfg, self.bank_rows)
        self.query_x = self._load(cfg, self.query_rows)
        print(f"kNN용 patch 적재: bank {len(self.bank_rows)} / query {len(self.query_rows)} ({time.time() - t:.0f}초)")
        self.bank_y = torch.tensor(self.bank_rows["y"].to_numpy(), device=device)
        self.query_y = self.query_rows["y"].to_numpy()
        self.cfg, self.dev = cfg, device
        norm = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
        self.mean = torch.tensor(norm["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm["std"], device=device).view(1, 3, 1, 1)
        self.n_cls = len(cfg["locked"]["classes"])

    @staticmethod
    def _load(cfg, rows):
        """원본 128px crop을 uint8로만 보관 (6,800개 ≈ 0.3GB). 224 리사이즈·정규화는 평가 때 GPU에서
        load_patch와 같은 방식(bicubic, antialias 없음, clamp, 정규화)으로 처리."""
        s = cfg["locked"]["data"]["crop_size"]
        x = torch.empty(len(rows), 3, s, s, dtype=torch.uint8)
        for i in rows.sort_values("image_path").index:          # 같은 이미지를 연달아 읽어 캐시 활용
            x[i] = torch.from_numpy(crop_pixels(rows.loc[i], cfg).copy()).permute(2, 0, 1)
        return x

    def _prep(self, xb):
        d = self.cfg["locked"]["data"]
        rs = d.get("resize", {"interpolation": "bicubic", "antialias": False})
        x = xb.to(self.dev).float().div_(255)
        x = F.interpolate(x, size=(d["input_size"],) * 2, mode=rs["interpolation"],
                          antialias=bool(rs.get("antialias", False)), align_corners=False).clamp_(0, 1)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def features(self, backbone, x, bs=256):
        out = []
        for i in range(0, len(x), bs):
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                out.append(F.normalize(backbone(self._prep(x[i:i + bs])).float(), dim=1))
        return torch.cat(out)

    @torch.no_grad()
    def __call__(self, backbone):
        K = self.cfg["locked"]["ssl"]["knn"]
        was = backbone.training
        backbone.eval()
        fb, fq = self.features(backbone, self.bank_x), self.features(backbone, self.query_x)
        sim = fq @ fb.t()
        s, i = sim.topk(min(K["k"], len(fb)), dim=1)
        votes = torch.zeros(len(fq), self.n_cls, device=self.dev)
        votes.scatter_add_(1, self.bank_y[i], (s / K["temperature"]).exp())
        backbone.train(was)
        return metrics(self.query_y, votes.cpu().numpy(), self.n_cls)


# ───────── 학습 ─────────
def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="B2 SimCLR")
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch", type=int, help="GPU 메모리 부족 시에만 (기본 locked.ssl.batch_size)")
    ap.add_argument("--smoke", action="store_true", help="이미지 일부·40 step·작은 kNN, /content/smoke_ssl에 저장")
    args = ap.parse_args(argv)

    cfg = load_ssl_config(args.config)
    S, R = cfg["locked"]["ssl"], cfg["ssl_run"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps = 40 if args.smoke else int(R["steps"])
    every = 20 if args.smoke else S["eval_every_steps"]
    bs = args.batch or S["batch_size"]
    out_dir = os.path.join(SMOKE_ROOT if args.smoke else S["output"], cfg["output_model_id"])
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "info.json")) and json.load(open(os.path.join(out_dir, "info.json"))).get("done"):
        print(f"[완료됨] {out_dir}/info.json"); return

    paths = train_images(cfg)
    if args.smoke:
        paths = paths[:64]
    t = time.time()
    imgs, sizes = load_images(paths)
    print(f"train 이미지 {len(paths)}장 적재 {tuple(imgs.shape)} = {imgs.numel() / 1e9:.1f}GB ({time.time() - t:.0f}초)")
    bs = min(bs, len(paths))
    knn = KNNEval(cfg, dev, smoke=args.smoke)

    torch.manual_seed(S["seed"])
    model = SimCLR(cfg).to(dev).to(memory_format=torch.channels_last)
    views = ViewMaker(cfg, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=R["lr"], weight_decay=S["weight_decay"])
    warm = min(S["warmup_steps"], steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    g = torch.Generator().manual_seed(S["seed"])
    state = {"step": 0, "best": -1.0, "best_step": -1, "log": []}

    last = os.path.join(out_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        g.set_state(ck["gen"]); state = ck["state"]
        print(f"이어 돌리기: step {state['step']}부터 (best {state['best']:.4f} @ {state['best_step']})")
    else:
        m0 = knn(model.backbone)
        state["log"].append({"step": 0, "loss": None, "z_std": None, **m0})
        print(f"step 0 (시작점) kNN {S['select_by']} {m0[S['select_by']]:.4f}  ← 선택 대상 아님")

    min_step = int(steps * S["min_select_frac"])
    model.train()
    t0, run_loss, run_std, n_run = time.time(), 0.0, 0.0, 0
    while state["step"] < steps:
        idx = torch.randint(0, len(imgs), (bs,), generator=g)
        batch = imgs[idx].to(dev, non_blocking=True).float().div_(255)
        x1 = views.augment(views.crops(batch, sizes[idx], g), g).contiguous(memory_format=torch.channels_last)
        x2 = views.augment(views.crops(batch, sizes[idx], g), g).contiguous(memory_format=torch.channels_last)
        del batch
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            z = model(torch.cat([x1, x2]))
        loss, zstd = nt_xent(z[:bs], z[bs:], S["temperature"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        state["step"] += 1
        run_loss += loss.item(); run_std += zstd; n_run += 1
        step = state["step"]
        if step % 50 == 0 or step == 1 or args.smoke and step % 10 == 0:
            sec = (time.time() - t0) / n_run
            print(f"step {step}/{steps}  loss {run_loss / n_run:.4f}  z_std {run_std / n_run:.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {sec:.2f}초/step  (남은 약 {sec * (steps - step) / 60:.0f}분)")
        if step % every == 0 or step == steps:
            m = knn(model.backbone)
            rec = {"step": step, "loss": run_loss / n_run, "z_std": run_std / n_run, **m}
            state["log"].append(rec)
            key = m[S["select_by"]]
            mark = ""
            if step >= min_step and key > state["best"]:
                state.update(best=key, best_step=step)
                save_atomic(model.backbone.state_dict(), os.path.join(out_dir, "backbone_final.pt"))
                mark = "  ★ best → backbone_final.pt"
            print(f"  kNN step {step}: {S['select_by']} {key:.4f}  acc {m['val_acc']:.4f}{mark}")
            if run_std / n_run < 0.02:
                print("  ⚠️ z_std가 매우 작음 → 표현이 무너지는(collapse) 중일 수 있음")
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "gen": g.get_state(), "state": state}, last)
            with open(os.path.join(out_dir, "knn_log.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(state["log"][-1]))
                w.writeheader(); w.writerows(state["log"])
            t0, run_loss, run_std, n_run = time.time(), 0.0, 0.0, 0

    info = {"model": cfg["output_model_id"], "init": R["init"], "lr": R["lr"], "steps": steps, "batch": bs,
            "best_step": state["best_step"], S["select_by"]: state["best"],
            "start_point": state["log"][0], "n_images": len(paths), "done": True,
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "patch_sha256": cfg["locked"]["data"]["patch_sha256"], "split_sha256": cfg["locked"]["data"]["split_sha256"]}
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    os.remove(last)
    print(f"완료: best step {state['best_step']}, {S['select_by']} {state['best']:.4f} → {out_dir}/backbone_final.pt")


if __name__ == "__main__":
    main()
