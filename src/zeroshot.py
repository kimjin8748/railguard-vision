"""M5 CLIP zero-shot 기준선 (C5). 프롬프트는 C4의 configs/prompts/clip_v1.yaml.

사용 (레포 루트에서, Colab 템플릿 0~6번 셀 실행 후):
  python -m src.zeroshot --config configs/examples/M5.yaml                  # val, 변형 3개 → selection.json
  python -m src.zeroshot --config configs/examples/M5.yaml --smoke          # 빠른 동작 확인 (val 60장, /content/smoke_runs)
  python -m src.zeroshot --config configs/examples/M5.yaml --split test --allow-test   # C6에서만, 고른 변형 하나

계산 (clip_v1.yaml 머리말과 같음)
  - 클래스마다 프롬프트를 CLIP 텍스트 인코더로 인코딩 → 각각 L2 정규화 → 평균 → 다시 L2 정규화
  - logit_k = logit_scale · cos(이미지 임베딩, 클래스 텍스트 임베딩_k)   (OpenAI CLIP의 logit_scale = 100)
  - 이미지 임베딩은 B1 extract_features로 평가할 split만 직접 뽑음 (val 1,037장, CPU로도 몇 분).
    B1 특징 캐시(features/M5/)는 읽지도 쓰지도 않음: train까지 뽑을 필요가 없고, 5080은 캐시를 Drive에 올리지 않으며,
    캐시를 거치지 않으니 예전 백본으로 만든 캐시를 잘못 읽을 일도 없음

탐색 규칙 (lr 탐색과 같은 크기)
  - 프롬프트 변형 3개(names / descriptions / ensemble)가 lr 후보 3개 역할. 변형 개수는 prompts.py가 검사
  - 결정적이라 seed는 0 하나. locked.search.select_by(val_macro_f1_no_joints)로 val에서 하나 고름
  - test는 고른 변형 하나만, C6에서 한 번

출력 (B1 run 폴더와 같은 모양이라 C6 집계·eval.py가 그대로 읽음)
  runs/M5/zeroshot/none/seed0/prompt_{variant}/
      config_used.yaml, val_predictions.csv (patch_id, label, logit_0…9), result.json, text_embeddings.pt
  runs/M5/zeroshot/none/selection.json   (chosen_variant, chosen_runs)

다른 파트용: load_zeroshot_run(run_dir) → (이미지 → logit) nn.Module, cfg   (XAI에서 load_run 대신)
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


# ───────── 계산 (CLIP 없이 테스트할 수 있게 인코더를 인자로 받음) ─────────
@torch.no_grad()
def class_embeddings(encode_text, per_class):
    """per_class: 클래스마다 프롬프트 목록 (locked 순서). encode_text(list[str]) → (n, D) tensor.
    반환: (n_classes, D), 행마다 L2 노름 1."""
    rows = []
    for prompts in per_class:
        e = F.normalize(encode_text(prompts).float(), dim=-1)
        rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows)


def zeroshot_logits(img_feats, text_emb, logit_scale):
    """img_feats (N, D) 정규화 전 이미지 임베딩, text_emb (C, D) 정규화됨 → (N, C) logit."""
    return logit_scale * F.normalize(img_feats.float(), dim=-1) @ text_emb.float().T


def choose_variant(scores):
    """scores: {변형: select_by 값} (yaml 순서). 가장 큰 값, 같으면 앞의 것."""
    return max(scores, key=scores.get)


class ZeroShotClassifier(nn.Module):
    """backbone(이미지 → 임베딩) + 고정된 텍스트 임베딩. XAI가 probe 모델처럼 쓸 수 있게."""

    def __init__(self, backbone, text_emb, logit_scale):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("text_emb", text_emb.float())
        self.logit_scale = float(logit_scale)

    def forward(self, x):
        return zeroshot_logits(self.backbone(x), self.text_emb, self.logit_scale)


# ───────── 경로 ─────────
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
        raise SystemExit("config에 run.zeroshot.prompts가 없습니다 (configs/examples/M5.yaml 참고)")
    path = zs["prompts"]
    return path if os.path.isabs(path) else os.path.join(REPO, path)


# ───────── CLIP 텍스트 쪽 ─────────
def load_text_encoder(cfg):
    """open_clip 모델의 (encode_text 함수, logit_scale). 이미지 쪽은 B1 build_backbone이 만듦."""
    m = cfg["model"]
    if m["library"] != "open_clip":
        raise SystemExit(f"zero-shot은 open_clip 모델만 됩니다 (지금 {m['library']})")
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(m["backbone"], pretrained=m["weights"])
    tok = open_clip.get_tokenizer(m["backbone"])
    model.eval()

    @torch.no_grad()
    def encode(prompts):
        return model.encode_text(tok(prompts))

    return encode, float(model.logit_scale.exp().item())


# ───────── 실행 ─────────
def image_features(cfg, table, split, args):
    """split 행과 그 이미지 임베딩 (N, D). 그 split만 직접 뽑음 (특징 캐시는 쓰지 않음)."""
    rows = split_rows(cfg, table, split)
    if args.smoke:
        rows = rows.sample(min(60, len(rows)), random_state=0).reset_index(drop=True)
    t = time.time()
    backbone, _ = build_backbone(cfg)
    feats = extract_features(backbone, rows, cfg, args.workers)
    print(f"[특징] {split} {len(rows)}개 ({time.time() - t:.0f}초, {'GPU' if torch.cuda.is_available() else 'CPU'})")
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
    print(f"[M5 zeroshot] val {len(rows)}개, logit_scale {scale:.2f}, 변형 {variants}")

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
        "select_by": key, "rule": "val_single_run (zero-shot은 결정적이라 seed 0 하나)",
        "chosen_variant": chosen, "chosen_lr": None, "mean": scores,
        "per_seed": {v: [s] for v, s in scores.items()}, "seeds": [SEED],
        "chosen_runs": [runs[chosen]], "prompt_file": os.path.relpath(ppath, REPO), "prompt_sha256": _file_sha(ppath)})
    print(f"[선택] 변형 {chosen} ({key} {scores[chosen]:.4f}) → {selection_path(cfg, root)}")


def run_test(cfg, table, args):
    """C6에서만. selection.json이 고른 변형 하나로 test 예측. 이미 있으면 거부."""
    if not args.allow_test:
        raise SystemExit("test는 C6에서 한 번만 합니다. --allow-test를 붙이세요")
    root = SMOKE_ROOT if args.smoke else None
    sel_path = selection_path(cfg, root)
    if not os.path.exists(sel_path):
        raise SystemExit(f"{sel_path}가 없습니다. val부터 돌리세요")
    import json
    sel = json.load(open(sel_path))
    # chosen_runs는 val을 돌린 PC의 절대경로라, selection.json 위치 기준으로 다시 만듦 (seed0/prompt_{변형})
    rdir = os.path.join(os.path.dirname(sel_path), *os.path.normpath(sel["chosen_runs"][0]).split(os.sep)[-2:])
    out = os.path.join(rdir, "test_predictions.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out}가 이미 있습니다. test 예측은 한 번만 (C6)")
    if _file_sha(prompt_file(cfg)) != sel["prompt_sha256"]:
        raise SystemExit("프롬프트 파일이 val 선택 이후 바뀌었습니다. 새 버전은 clip_v2로 따로 보고합니다")
    saved = torch.load(os.path.join(rdir, "text_embeddings.pt"))
    rows, X = image_features(cfg, table, "test", args)
    lg = zeroshot_logits(X, saved["text_emb"], saved["logit_scale"]).numpy()
    save_predictions(out, rows, lg)
    print(f"test {len(rows)}개 → {out}  (점수는 eval.py --split test --allow-test)")


def load_zeroshot_run(run_dir, map_location="cpu"):
    """run 폴더 → (이미지 → logit) 모델, cfg. 입력은 src.data.load_patch(row, cfg)."""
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
    ap.add_argument("--smoke", action="store_true", help="val 60장으로 동작 확인, /content/smoke_runs에 저장")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if MODE not in cfg["run"]["modes"]:
        raise SystemExit(f"{cfg['model']['id']}의 run.modes {cfg['run']['modes']}에 zeroshot이 없습니다")
    table = load_table(cfg)
    if args.split == "val":
        run_val(cfg, table, args)
    else:
        run_test(cfg, table, args)


if __name__ == "__main__":
    main()
