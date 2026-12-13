#!/usr/bin/env python3
"""Contrôle qualité : re-vérifie chaque équilibre stocké. Usage : python scripts/check_dataset.py [--root data] [--tiers a,b]"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config            # noqa: E402
from nashlab.data.quality import validate_dataset  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / cfg["dataset"]["root"]))
    ap.add_argument("--tiers", default=",".join(cfg["dataset"]["tiers"]))
    a = ap.parse_args()
    df, ok = validate_dataset(a.root, cfg, a.tiers.split(","))
    out = ROOT / "results" / "phase3"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "quality.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nQUALITÉ GLOBALE :", "OK" if ok else "ÉCHEC")
    sys.exit(0 if ok else 1)
