"""M5 CLIP zero-shot baseline (C5). Prompts: configs/prompts/clip_v1.yaml from C4.

Usage (repo root, after cells 0-6 of the Colab template):
    python -m src.zeroshot --config configs/examples/M5.yaml                  # val, 3 variants -> selection.json
    python -m src.zeroshot --config configs/examples/M5.yaml --smoke          # quick sanity run (60 val patches, /content/smoke_runs)
    python -m src.zeroshot --config configs/examples/M5.yaml --split test --allow-test   # C6 only, the chosen variant

Computation (as in the header of clip_v1.yaml)
    - for each class, encode the prompts with the CLIP text encoder -> L2-normalise each -> average -> L2-normalise again
    - logit_k = logit_scale * cos(image embedding, text embedding of class k)   (logit_scale of OpenAI CLIP = 100)
    - image embeddings are extracted directly with B1 extract_features for the evaluated split only (1,037 val patches, minutes even on CPU).
        The B1 feature cache (features/M5/) is neither read nor written: train is not needed, the 5080 does not upload caches to Drive,
        and without a cache there is no risk of reading one built with an older backbone

Search rule (same size as the lr search)
    - 3 prompt variants (names / descriptions / ensemble) play the role of 3 lr candidates. prompts.py checks the count
    - deterministic, so a single seed 0. One variant is chosen on val by locked.search.select_by (val_macro_f1_no_joints)
    - test uses only the chosen variant, once, in C6

Output (same layout as a B1 run folder, so C6 and eval.py read it as is)
  runs/M5/zeroshot/none/seed0/prompt_{variant}/
      config_used.yaml, val_predictions.csv (patch_id, label, logit_0…9), result.json, text_embeddings.pt
  runs/M5/zeroshot/none/selection.json   (chosen_variant, chosen_runs)

For other parts: load_zeroshot_run(run_dir) -> (image -> logits) nn.Module, cfg   (use in XAI instead of load_run)
"""
import argparse
import hashlib
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.config import load_config
from src.data import load_table, split_rows
from src.models import build_backbone
from src.prompts import load_prompts, load_spec
from src.train import SMOKE_ROOT, env_info, extract_features, metrics, save_json, save_predictions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODE, BUDGET, SEED = "zeroshot", "none", 0


# ───────── Computation (the encoder is an argument, so it can be tested without CLIP) ─────────
@torch.no_grad()
def class_embeddings(encode_text, per_class):
    """per_class: prompt list for each class (locked order). encode_text(list[str]) -> tensor (n, D).
    Returns (n_classes, D), each row with L2 norm 1."""
    rows = []
    for prompts in per_class:
        e = F.normalize(encode_text(prompts).float(), dim=-1)
        rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows)


def zeroshot_logits(img_feats, text_emb, logit_scale):
    """img_feats (N, D): image embeddings before normalisation, text_emb (C, D): normalised -> logits (N, C)."""
    return logit_scale * F.normalize(img_feats.float(), dim=-1) @ text_emb.float().T


def choose_variant(scores):
    """scores: {variant: select_by value} (yaml order). The largest; the earlier one on a tie."""
    return max(scores, key=scores.get)


class ZeroShotClassifier(nn.Module):
    """backbone (image -> embedding) + fixed text embeddings, so XAI can use it like a probe model."""

    def __init__(self, backbone, text_emb, logit_scale):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("text_emb", text_emb.float())
        self.logit_scale = float(logit_scale)

    def forward(self, x):
        return zeroshot_logits(self.backbone(x), self.text_emb, self.logit_scale)


# ───────── Paths ─────────
def run_dir_for(cfg, variant, root=None):
    root = root or cfg["locked"]["output"]["root"]
    return os.path.join(root, cfg["output_model_id"], MODE, BUDGET, f"seed{SEED}", f"prompt_{variant}")


def selection_path(cfg, root=None):
    root = root or cfg["locked"]["output"]["root"]
    return os.path.join(root, cfg["output_model_id"], MODE, BUDGET, "selection.json")


def _file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def prompt_file(cfg):
    zs = (cfg["run"].get("zeroshot") or {})
    if not zs.get("prompts"):
        raise SystemExit("run.zeroshot.prompts is missing in the config (see configs/examples/M5.yaml)")
    path = zs["prompts"]
    return path if os.path.isabs(path) else os.path.join(REPO, path)


# ───────── CLIP text side ─────────
def load_text_encoder(cfg):
    """(encode_text function, logit_scale) of the open_clip model. The image side is built by B1 build_backbone."""
    m = cfg["model"]
    if m["library"] != "open_clip":
        raise SystemExit(f"zero-shot works with open_clip models only (got {m['library']})")
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(m["backbone"], pretrained=m["weights"])
    tok = open_clip.get_tokenizer(m["backbone"])
    model.eval()

    @torch.no_grad()
    def encode(prompts):
        return model.encode_text(tok(prompts))

    return encode, float(model.logit_scale.exp().item())


# ───────── Run ─────────
def image_features(cfg, table, split, args):
    """Rows of the split and their image embeddings (N, D). Only that split is extracted (no feature cache)."""
    rows = split_rows(cfg, table, split)
    if args.smoke:
        rows = rows.sample(min(60, len(rows)), random_state=0).reset_index(drop=True)
    t = time.time()
    backbone, _ = build_backbone(cfg)
    feats = extract_features(backbone, rows, cfg, args.workers)
    print(f"[features] {split}: {len(rows)} patches ({time.time() - t:.0f}s, {'GPU' if torch.cuda.is_available() else 'CPU'})")
    return rows, torch.stack([feats[p] for p in rows["patch_id"]]).float()


def run_val(cfg, table, args):
    root = SMOKE_ROOT if args.smoke else None
    ppath = prompt_file(cfg)
    spec = load_spec(ppath)
    variants = list(spec["variants"])
    key = cfg["locked"]["search"]["select_by"]
    n_cls = len(cfg["locked"]["classes"])

    t0 = time.time()
    rows, X = image_features(cfg, table, "val", args)
    encode, scale = load_text_encoder(cfg)
    y = rows["y"].to_numpy()
    print(f"[M5 zeroshot] {len(rows)} val patches, logit_scale {scale:.2f}, variants {variants}")

    scores, runs = {}, {}
    for v in variants:
        rdir = run_dir_for(cfg, v, root)
        os.makedirs(rdir, exist_ok=True)
        per_class = load_prompts(ppath, v)
        T = class_embeddings(encode, per_class)
        lg = zeroshot_logits(X, T, scale).numpy()
        m = metrics(y, lg, n_cls)
        used = {k: val for k, val in cfg.items() if k != "config_path"}
        used.update(mode=MODE, budget=BUDGET, seed=SEED, lr=None, prompt_variant=v,
                    prompt_file=os.path.relpath(ppath, REPO), prompt_sha256=_file_sha(ppath),
                    config_path=cfg["config_path"])
        with open(os.path.join(rdir, "config_used.yaml"), "w") as f:
            yaml.safe_dump(used, f, allow_unicode=True, sort_keys=False)
        torch.save({"text_emb": T, "logit_scale": scale, "variant": v, "prompts": per_class},
                   os.path.join(rdir, "text_embeddings.pt"))
        save_predictions(os.path.join(rdir, "val_predictions.csv"), rows, lg)
        save_json(os.path.join(rdir, "result.json"), {
            "model": cfg["output_model_id"], "mode": MODE, "budget": BUDGET, "seed": SEED, "lr": None,
            "prompt_variant": v, "prompt_version": spec["version"], "n_prompts": [len(p) for p in per_class],
            "logit_scale": scale, "n_train": 0, "n_val": len(rows), **m,
            "wall_time_s": round(time.time() - t0, 1), **env_info(cfg)})
        scores[v], runs[v] = m[key], rdir
        print(f"  {v:13s} {key} {m[key]:.4f} | macro_f1 {m['val_macro_f1']:.4f} | acc {m['val_acc']:.4f}")

    chosen = choose_variant(scores)
    save_json(selection_path(cfg, root), {
        "select_by": key, "rule": "val_single_run (zero-shot is deterministic, so a single seed 0)",
        "chosen_variant": chosen, "chosen_lr": None, "mean": scores,
        "per_seed": {v: [s] for v, s in scores.items()}, "seeds": [SEED],
        "chosen_runs": [runs[chosen]], "prompt_file": os.path.relpath(ppath, REPO), "prompt_sha256": _file_sha(ppath)})
    print(f"[selected] variant {chosen} ({key} {scores[chosen]:.4f}) -> {selection_path(cfg, root)}")


def run_test(cfg, table, args):
    """C6 only. Test predictions with the variant chosen in selection.json. Refused if they already exist."""
    if not args.allow_test:
        raise SystemExit("test is done only once, in C6. Add --allow-test")
    root = SMOKE_ROOT if args.smoke else None
    sel_path = selection_path(cfg, root)
    if not os.path.exists(sel_path):
        raise SystemExit(f"{sel_path} not found. Run val first")
    import json
    sel = json.load(open(sel_path))
    # chosen_runs holds absolute paths of the PC that ran val, so rebuild them from the location of selection.json (seed0/prompt_{variant})
    rdir = os.path.join(os.path.dirname(sel_path), *os.path.normpath(sel["chosen_runs"][0]).split(os.sep)[-2:])
    out = os.path.join(rdir, "test_predictions.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists. Test predictions are made only once (C6)")
    if _file_sha(prompt_file(cfg)) != sel["prompt_sha256"]:
        raise SystemExit("the prompt file changed after the val selection. A new version is reported separately as clip_v2")
    saved = torch.load(os.path.join(rdir, "text_embeddings.pt"))
    rows, X = image_features(cfg, table, "test", args)
    lg = zeroshot_logits(X, saved["text_emb"], saved["logit_scale"]).numpy()
    save_predictions(out, rows, lg)
    print(f"{len(rows)} test patches -> {out}  (score with eval.py --split test --allow-test)")


def load_zeroshot_run(run_dir, map_location="cpu"):
    """run folder -> (image -> logits) model, cfg. Input: src.data.load_patch(row, cfg)."""
    with open(os.path.join(run_dir, "config_used.yaml")) as f:
        cfg = yaml.safe_load(f)
    saved = torch.load(os.path.join(run_dir, "text_embeddings.pt"), map_location=map_location)
    backbone, _ = build_backbone(cfg)
    return ZeroShotClassifier(backbone, saved["text_emb"], saved["logit_scale"]).eval(), cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description="M5 CLIP zero-shot (C5)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", dest="allow_test", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="sanity run on 60 val patches, saved to /content/smoke_runs")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if MODE not in cfg["run"]["modes"]:
        raise SystemExit(f"zeroshot is not in run.modes {cfg['run']['modes']} of {cfg['model']['id']}")
    table = load_table(cfg)
    if args.split == "val":
        run_val(cfg, table, args)
    else:
        run_test(cfg, table, args)


if __name__ == "__main__":
    main()
