"""D9: Grad-CAM(CNN)·attention(ViT) 그림 + 같은 patch의 occlusion 지도를 나란히 놓는다.

    python -m src.xai_figs --run_dirs <run1> <run2> ... --split val --per_class 2 --tag chosen

- 그림용이다 (docs/XAI.md 2절). 정량 지표는 occlusion(src.xai_run). Grad-CAM·attention의 peak hit는 참고값으로 CSV에만 남긴다.
- 설명 대상은 정답 클래스(D1). Grad-CAM은 정답 logit의 기울기. ViT attention은 마지막 block의 CLS→patch (head 평균)이고
  클래스와 무관하며 linear probe 헤드를 반영하지 않는다.
- patch는 첫 run의 val 결함 patch에서 클래스마다 seed 고정으로 뽑아 모든 모델이 같은 patch를 쓴다. 라이브러리(grad-cam, captum) 안 씀.
- test는 C6에서 한 번만 (--split test는 --allow_test가 있어야 함).
"""
import argparse
import csv
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import load_patch
from src.train import device, load_run
from src.xai import class_logodds, occlusion_map, parse_boxes, pointing_hit, scale_boxes
from src.xai_run import Fp32Logits, pick_rows, sanity_gate

SIZE = 224


def _up(m, size=SIZE):
    """(h, w) 또는 (1, h, w) → (size, size) CPU float (bilinear)."""
    m = m.detach().float().cpu()
    return F.interpolate(m.reshape(1, 1, *m.shape[-2:]), size=(size, size), mode="bilinear", align_corners=False)[0, 0]


def grad_cam(model, x, cls):
    """x: (3,H,W) 정규화된 입력 → (H,W) 지도. 마지막 conv 블록 출력에 대한 정답 logit의 기울기 (fp32)."""
    bb = model.backbone
    layer = bb.layer4 if hasattr(bb, "layer4") else bb.features[-2]     # timm ResNet / SmallCNN(마지막 ReLU 뒤)
    st = {}

    def fwd(_, __, out):
        st["a"] = out
        out.register_hook(lambda g: st.__setitem__("g", g))

    h = layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            z = model(x[None].clone().requires_grad_(True))
            model.zero_grad()
            z[0, cls].backward()
    finally:
        h.remove()
    a, g = st["a"][0].detach(), st["g"][0]
    cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
    return _up(cam)


def clip_attn_weights(a, y):
    """open_clip의 self-attention(4.2.2, batch-first)에서 (weights, v)를 직접 계산. a(y)는 attention 행렬을 돌려주지 않는다."""
    B, N, C = y.shape
    d = C // a.num_heads
    q, k, v = (t.reshape(B, N, a.num_heads, d).transpose(1, 2)
               for t in F.linear(y, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1))
    ln_q, ln_k = getattr(a, "ln_q", nn.Identity()), getattr(a, "ln_k", nn.Identity())
    return ((ln_q(q) * d ** -0.5) @ ln_k(k).transpose(-2, -1)).softmax(-1), v      # (B, heads, N, N)


@torch.no_grad()
def vit_attention(model, x):
    """timm ViT(M4)·open_clip ViT(M5): 마지막 block의 CLS→patch attention을 head 평균해 (H,W)로 올린다."""
    bb, cap = model.backbone, {}
    if hasattr(bb, "visual"):                                    # open_clip
        blk = bb.visual.transformer.resblocks[-1]
        h = blk.register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("x", a[0] if a else kw["q_x"]), with_kwargs=True)
        model(x[None])
        h.remove()
        w, _ = clip_attn_weights(blk.attn, blk.ln_1(cap["x"]))
        row, p = w[0, :, 0].mean(0), 1
    else:                                                        # timm: fused attention이면 행렬이 없어 직접 계산
        at = bb.blocks[-1].attn
        h = at.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0]))
        model(x[None])
        h.remove()
        t = cap["x"]
        B, N, C = t.shape
        q, k, _ = at.qkv(t).reshape(B, N, 3, at.num_heads, C // at.num_heads).permute(2, 0, 3, 1, 4)
        w = ((at.q_norm(q) * at.scale) @ at.k_norm(k).transpose(-2, -1)).softmax(-1)[0]  # (heads, N, N)
        row, p = w[:, 0].mean(0), getattr(bb, "num_prefix_tokens", 1)
    tok = row[p:]
    g = math.isqrt(tok.numel())
    assert g * g == tok.numel(), f"patch token {tok.numel()}개가 정사각 격자가 아님"
    return _up(tok.reshape(g, g))


def cam_for(model, x, cls):
    """(지도, 종류). 종류는 'attention' 또는 'gradcam'."""
    if hasattr(model.backbone, "visual") or hasattr(model.backbone, "cls_token"):
        return vit_attention(model, x), "attention"
    return grad_cam(model, x, cls), "gradcam"


def norm01(m):
    lo, hi = float(m.min()), float(m.max())
    return torch.zeros_like(m) if hi - lo < 1e-9 else (m - lo) / (hi - lo)


def show_image(cfg, row):
    """표시용 RGB (224,224,3) numpy. 정규화를 되돌린다."""
    x = load_patch(row, cfg)
    n = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
    x = x * torch.tensor(n["std"]).view(3, 1, 1) + torch.tensor(n["mean"]).view(3, 1, 1)
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dirs", nargs="+", required=True, help="모델마다 run 폴더 하나 (seed0 권장)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true", help="C6와 합의한 뒤에만")
    ap.add_argument("--per_class", type=int, default=2, help="클래스당 patch 수")
    ap.add_argument("--out", help="결과 폴더. 기본: <railguard>/results/xai_figs")
    ap.add_argument("--tag", default="provisional")
    ap.add_argument("--skip_sanity", action="store_true")
    ap.add_argument("--no_occ", action="store_true", help="occlusion 열 생략 (smoke용)")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test XAI는 C6와 함께 한 번만 돌립니다 (--allow_test).")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dev = device()
    models = []
    for rd in a.run_dirs:
        m, cfg = load_run(rd)
        m = m.to(dev)
        name = f"{cfg['output_model_id']}-{cfg['mode']}"
        if not a.skip_sanity:
            print(f"[{name}] 점검 관문")
            sanity_gate(Fp32Logits(m, dev).eval(), pick_rows(cfg, "val", 0)[0], cfg, rd, 0.01)   # result.json은 val 점수
        models.append((name, m, cfg, rd))
    cfg0 = models[0][2]
    classes = cfg0["locked"]["classes"]
    _, xai = pick_rows(cfg0, a.split, 0)
    pick = xai.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), a.per_class), random_state=0))
    pick = pick.sort_values(["label", "patch_id"]).reset_index(drop=True)
    root = a.run_dirs[0].split("/runs/")[0] if "/runs/" in a.run_dirs[0] else os.path.dirname(a.run_dirs[0])
    out = a.out or os.path.join(root, "results", "xai_figs")
    os.makedirs(out, exist_ok=True)
    rows_csv = []
    ncol = 1 + (1 if a.no_occ else 2) * len(models)

    for label, grp in pick.groupby("label"):
        cls = classes.index(label)
        fig, axes = plt.subplots(len(grp), ncol, figsize=(2.1 * ncol, 2.3 * len(grp)), squeeze=False)
        for r, (_, row) in enumerate(grp.iterrows()):
            boxes = scale_boxes(parse_boxes(row["boxes_in_crop"]), int(row["crop_size"]), SIZE)
            img = show_image(cfg0, row)
            ax = axes[r][0]
            ax.imshow(img)
            ax.set_title(f"{label}\n{row['patch_id']}", fontsize=6)
            col = 1
            for name, m, cfg, rd in models:
                x = load_patch(row, cfg).to(dev)
                cam, kind = cam_for(m, x, cls)
                with torch.no_grad():
                    pred = classes[int(Fp32Logits(m, dev).eval()(x[None])[0].argmax())]
                maps = [(kind, cam)]
                if not a.no_occ:
                    occ = occlusion_map(class_logodds(Fp32Logits(m, dev, amp=True).eval(), cls), x)
                    maps.append(("occlusion", occ))
                for k, hm in maps:
                    hit = pointing_hit(hm, boxes, cls)
                    rows_csv.append({"patch_id": row["patch_id"], "label": label, "model": name, "map": k,
                                     "pred": pred, "hit": hit})
                    ax = axes[r][col]
                    ax.imshow(img)
                    ax.imshow(norm01(hm).numpy(), cmap="jet", alpha=0.5)
                    ax.set_title(f"{name} {k}\npred {pred} · {'hit' if hit is True else 'miss' if hit is False else 'flat'}",
                                 fontsize=6)
                    col += 1
            for ax in axes[r]:
                ax.axis("off")
                for _, x0, y0, x1, y1 in (b for b in boxes if b[0] == cls):   # hit은 정답 클래스 box만 센다
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.2))
        fig.tight_layout()
        path = os.path.join(out, f"xai-figs-{label}-{a.split}-{a.tag}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"{path}")
    with open(os.path.join(out, f"xai-figs-hits-{a.split}-{a.tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["patch_id", "label", "model", "map", "pred", "hit"])
        w.writeheader()
        w.writerows(rows_csv)


if __name__ == "__main__":
    main()
