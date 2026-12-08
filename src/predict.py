"""Write a prediction file with the model of a run folder (B1).

  python -m src.predict --run_dir .../runs/M2/probe/all/seed0/lr0.001 --split val
  python -m src.predict --run_dir ... --split test      # C6 only! test is used once, after the experiments are frozen

Output: run_dir/{split}_predictions.csv  (patch_id, label, logit_0 ... logit_9, the format of C2 eval.py)
"""
import argparse
import os

from src.data import PatchDataset, load_table, split_rows
from src.train import _loader, device, load_run, predict_loader, save_predictions


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    out = os.path.join(a.run_dir, f"{a.split}_predictions.csv")
    if a.split == "test" and os.path.exists(out):
        raise SystemExit(f"{out} already exists. Test predictions are made only once (C6)")
    model, cfg = load_run(a.run_dir)
    model.to(device())
    rows = split_rows(cfg, load_table(cfg), a.split)
    lg = predict_loader(model, _loader(PatchDataset(rows, cfg), 128, False, 0, a.workers))
    save_predictions(out, rows, lg)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
