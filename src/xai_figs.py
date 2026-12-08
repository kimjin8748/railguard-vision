"""D9: Grad-CAM (CNN) and attention (ViT) figures next to the occlusion map of the same patch.

    python -m src.xai_figs --run_dirs <run1> <run2> ... --split val --per_class 2 --tag chosen

- For figures only (docs/XAI.md section 2). The quantitative metric is occlusion (src.xai_run). Grad-CAM/attention peak hits are kept in the CSV for reference.
- The explained class is the true class (D1). Grad-CAM uses the gradient of the true-class logit. ViT attention is CLS->patch of the last block (head mean),
    independent of the class, and does not reflect the linear-probe head.
- Patches are sampled per class with a fixed seed from the val defect patches of the first run, so all models share them. No grad-cam or captum library.
- Test is used once, in C6 (--split test requires --allow_test).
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
    """(h, w) or (1, h, w) -> (size, size) CPU float (bilinear)."""
    m = m.detach().float().cpu()
    return F.interpolate(m.reshape(1, 1, *m.shape[-2:]), size=(size, size), mode="bilinear", align_corners=False)[0, 0]


def grad_cam(model, x, cls):
    """x: normalised input (3,H,W) -> map (H,W). Gradient of the true-class logit w.r.t. the last conv block output (fp32)."""
    bb = model.backbone
    layer = bb.layer4 if hasattr(bb, "layer4") else bb.features[-2]     # timm ResNet / SmallCNN (after the last ReLU)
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
    """Compute (weights, v) of the open_clip self-attention (4.2.2, batch-first) directly; a(y) does not return the attention matrix."""
    B, N, C = y.shape
    d = C // a.num_heads
    q, k, v = (t.reshape(B, N, a.num_heads, d).transpose(1, 2)
               for t in F.linear(y, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1))
    ln_q, ln_k = getattr(a, "ln_q", nn.Identity()), getattr(a, "ln_k", nn.Identity())
    return ((ln_q(q) * d ** -0.5) @ ln_k(k).transpose(-2, -1)).softmax(-1), v      # (B, heads, N, N)


@torch.no_grad()
def vit_attention(model, x):
    """timm ViT (M4), open_clip ViT (M5): CLS->patch attention of the last block, head mean, upsampled to (H,W)."""
    bb, cap = model.backbone, {}
    if hasattr(bb, "visual"):                                    # open_clip
        blk = bb.visual.transformer.resblocks[-1]
        h = blk.register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("x", a[0] if a else kw["q_x"]), with_kwargs=True)
        model(x[None])
        h.remove()
        w, _ = clip_attn_weights(blk.attn, blk.ln_1(cap["x"]))
        row, p = w[0, :, 0].mean(0), 1
    else:                                                        # timm: with fused attention there is no matrix, so compute it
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
    assert g * g == tok.numel(), f"{tok.numel()} patch tokens do not form a square grid"
    return _up(tok.reshape(g, g))


def cam_for(model, x, cls):
    """(map, kind). kind is 'attention' or 'gradcam'."""
    if hasattr(model.backbone, "visual") or hasattr(model.backbone, "cls_token"):
        return vit_attention(model, x), "attention"
    return grad_cam(model, x, cls), "gradcam"


def norm01(m):
    lo, hi = float(m.min()), float(m.max())
    return torch.zeros_like(m) if hi - lo < 1e-9 else (m - lo) / (hi - lo)


def show_image(cfg, row):
    """RGB (224,224,3) numpy for display, with the normalisation undone."""
    x = load_patch(row, cfg)
    n = cfg["locked"]["normalize_table"][cfg["model"]["normalize"]]
    x = x * torch.tensor(n["std"]).view(3, 1, 1) + torch.tensor(n["mean"]).view(3, 1, 1)
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dirs", nargs="+", required=True, help="one run folder per model (seed0 recommended)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow_test", action="store_true", help="only after agreeing with C6")
    ap.add_argument("--per_class", type=int, default=2, help="patches per class")
    ap.add_argument("--out", help="output folder. Default: <railguard>/results/xai_figs")
    ap.add_argument("--tag", default="provisional")
    ap.add_argument("--skip_sanity", action="store_true")
    ap.add_argument("--no_occ", action="store_true", help="skip the occlusion column (for smoke runs)")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test XAI is run only once, together with C6 (--allow_test).")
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
            print(f"[{name}] sanity gate")
            sanity_gate(Fp32Logits(m, dev).eval(), pick_rows(cfg, "val", 0)[0], cfg, rd, 0.01)   # result.json holds the val score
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
                for _, x0, y0, x1, y1 in (b for b in boxes if b[0] == cls):   # a hit counts only boxes of the true class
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
