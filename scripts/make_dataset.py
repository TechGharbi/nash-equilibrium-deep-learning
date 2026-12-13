#!/usr/bin/env python3
"""Génère le dataset (résumable). Usage : python scripts/make_dataset.py [--tiers a,b] [--max-seconds 240] [--root data]
Relancer la commande jusqu'à « status: complete » ; les shards déjà construits sont conservés.
Kaggle : sys.path.insert(0, ".../nash_project/src") ; %run scripts/make_dataset.py --root /kaggle/working/data
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config            # noqa: E402
from nashlab.data.builder import build_dataset    # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / cfg["dataset"]["root"]))
    ap.add_argument("--tiers", default=",".join(cfg["dataset"]["tiers"]))
    ap.add_argument("--max-seconds", type=float, default=240.0)
    a = ap.parse_args()
    res = build_dataset(cfg, a.root, a.tiers.split(","), a.max_seconds)
    print(f"status: {res['status']} ({res['elapsed_s']:.0f}s) -> {a.root}")
