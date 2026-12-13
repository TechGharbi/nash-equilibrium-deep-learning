#!/usr/bin/env python3
"""Résout un jeu bimatrice et compare solveur exact / réseau / réseau poli (sans navigateur : utilisable sur Kaggle).
Exemples :
  python scripts/solve_game.py --game battle_of_sexes
  python scripts/solve_game.py --random 6 6 --dist uniform --seed 3
  python scripts/solve_game.py --file examples/jeu_exemple.txt
  python scripts/solve_game.py --A "3 0;0 1" --B "2 0;0 3"
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd                                                       # noqa: E402
from nashlab.app import service                                           # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--game"); g.add_argument("--random", nargs=2, type=int, metavar=("M", "N"))
    g.add_argument("--file"); g.add_argument("--A")
    ap.add_argument("--B"); ap.add_argument("--dist", default="uniform"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", help="checkpoint .pt ; défaut : premier modèle trouvé dans runs/")
    ap.add_argument("--no-nn", action="store_true")
    a = ap.parse_args()
    if a.game:
        A, B = service.preset_games()[a.game]
    elif a.random:
        A, B = service.random_game(*a.random, a.dist, a.seed)
    elif a.file:
        A, B = service.parse_pairs_text(Path(a.file).read_text(encoding="utf-8"))
    else:
        A, B = service.parse_matrix(a.A), service.parse_matrix(a.B)
    model = None
    if not a.no_nn:
        ck = a.ckpt or next(iter(service.find_checkpoints(ROOT / "runs").values()), None)
        model = service.load_checkpoint(ck) if ck else None
    cmp = service.compare(A, B, model)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(f"Jeu {A.shape[0]}x{A.shape[1]}\n")
    print(cmp.table().to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for name, (x, y) in cmp.profiles().items():
        print(f"\n{name}\n  x = {[round(float(v), 4) for v in x]}\n  y = {[round(float(v), 4) for v in y]}")
