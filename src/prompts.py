"""CLIP zero-shot prompt files (C4): load and check configs/prompts/*.yaml.

    from prompts import load_prompts
    per_class = load_prompts("configs/prompts/clip_v1.yaml", "ensemble")   # 10 lists, locked class order
    # encode each list with the CLIP text encoder, L2-normalise, average, L2-normalise -> class embedding

    python src/prompts.py configs/prompts/clip_v1.yaml      # check the file and print prompt counts
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO / "configs" / "_base.yaml"
PARTS = {"templates_x_names", "descriptions"}
MAX_WORDS = 40  # CLIP text context is 77 tokens; 40 English words stays well under it


def _locked(base_config: Path = BASE_CONFIG) -> dict:
    return yaml.safe_load(Path(base_config).read_text())["locked"]


def load_spec(path: str | Path, base_config: str | Path = BASE_CONFIG) -> dict:
    """Read a prompt file and check it against configs/_base.yaml. Raises ValueError on any problem."""
    spec = yaml.safe_load(Path(path).read_text())
    locked = _locked(Path(base_config))
    errors = []

    if spec.get("classes") != locked["classes"]:
        errors.append(f"classes {spec.get('classes')} != locked.classes {locked['classes']}")
    prompts = spec.get("prompts", {})
    if list(prompts) != locked["classes"]:
        errors.append(f"prompts keys {list(prompts)} are not the locked classes in order")

    n_variants = locked["search"]["n_lr_candidates"]
    variants = spec.get("variants", {})
    if len(variants) != n_variants:
        errors.append(f"{len(variants)} variants, expected {n_variants} (= locked.search.n_lr_candidates)")
    for name, parts in variants.items():
        if not parts or set(parts) - PARTS:
            errors.append(f"variant {name}: parts must be a non-empty subset of {sorted(PARTS)}")

    templates = spec.get("templates", [])
    if not templates or any(t.count("{}") != 1 for t in templates):
        errors.append("templates must be non-empty and each must contain '{}' exactly once")

    for cls, entry in prompts.items():
        for key in ("names", "descriptions"):
            if not (entry or {}).get(key):
                errors.append(f"{cls}: '{key}' is empty")

    if not errors:
        for name in variants:
            for cls, plist in zip(locked["classes"], _expand(spec, name)):
                if len(set(plist)) != len(plist):
                    errors.append(f"{name}/{cls}: duplicated prompt")
                long = [p for p in plist if len(p.split()) > MAX_WORDS]
                if long:
                    errors.append(f"{name}/{cls}: prompt over {MAX_WORDS} words: {long[0]!r}")
    if errors:
        raise ValueError(f"{path}:\n  " + "\n  ".join(errors))
    return spec


def _expand(spec: dict, variant: str) -> list[list[str]]:
    parts = spec["variants"][variant]
    out = []
    for cls in spec["classes"]:
        entry = spec["prompts"][cls]
        plist = []
        if "templates_x_names" in parts:
            plist += [t.format(n) for t in spec["templates"] for n in entry["names"]]
        if "descriptions" in parts:
            plist += list(entry["descriptions"])
        out.append(plist)
    return out


def load_prompts(path: str | Path, variant: str, base_config: str | Path = BASE_CONFIG) -> list[list[str]]:
    """Prompts per class, in locked class order (index = model output index)."""
    spec = load_spec(path, base_config)
    if variant not in spec["variants"]:
        raise ValueError(f"unknown variant {variant!r}; choose from {list(spec['variants'])}")
    return _expand(spec, variant)


def main(argv: list[str]) -> None:
    path = argv[0] if argv else REPO / "configs" / "prompts" / "clip_v1.yaml"
    spec = load_spec(path)
    print(f"{spec['version']}: ok ({len(spec['classes'])} classes)")
    for name in spec["variants"]:
        counts = [len(p) for p in _expand(spec, name)]
        longest = max(len(p.split()) for plist in _expand(spec, name) for p in plist)
        print(f"  {name:13s} prompts per class {counts[0]}..{max(counts)}, longest {longest} words")


if __name__ == "__main__":
    main(sys.argv[1:])
