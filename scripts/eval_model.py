#!/usr/bin/env python3
"""Évalue un checkpoint sur des paliers/tailles. Usage : python scripts/eval_model.py --ckpt runs/x/best.pt [--tiers seen:test,unseen_interp:test]"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config                                       # noqa: E402
from nashlab.data.storage import list_sizes, load_shard                      # noqa: E402
from nashlab.evaluation.metrics import evaluate_shard, summarize, uniform_baseline_gap   # noqa: E402
from nashlab.training.checkpoint import load_model                           # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", default=str(ROOT / cfg["dataset"]["root"]))
    ap.add_argument("--tiers", default="seen:test"); ap.add_argument("--out")
    a = ap.parse_args()
    model, _ = load_model(a.ckpt)
    rows = []
    for spec in a.tiers.split(","):
        tier, split = spec.split(":")
        for (m, n) in list_sizes(a.data, tier):
            d = load_shard(a.data, tier, m, n, split=split)
            if not len(d["A"]):
                continue
            r = dict(tier=tier, size=f"{m}x{n}", **summarize(evaluate_shard(model, d)),
                     uniform_gap_mean=float(uniform_baseline_gap(d).mean()))
            rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if a.out:
        df.to_csv(a.out, index=False)
