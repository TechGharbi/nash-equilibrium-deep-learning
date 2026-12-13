#!/usr/bin/env python3
"""Entraînement. Exemple (Kaggle, GPU) :
    %run scripts/train.py --model equi --loss gap_sup --epochs 60 --run-dir /kaggle/working/runs/equi_gap_sup
Reprise automatique si last.pt existe (relancer la même commande). --max-seconds borne la durée d'un appel."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config            # noqa: E402
from nashlab.training.trainer import train        # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["equi", "bicnn"]); ap.add_argument("--loss", choices=["gap", "gap_sup", "value"])
    ap.add_argument("--epochs", type=int); ap.add_argument("--batch-size", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--lambda-sup", type=float); ap.add_argument("--seed", type=int); ap.add_argument("--device")
    ap.add_argument("--data", default=str(ROOT / cfg["dataset"]["root"]))
    ap.add_argument("--run-dir", required=True); ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    over = {k: v for k, v in {"epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "lambda_sup": a.lambda_sup,
                              "seed": a.seed, "device": a.device}.items() if v is not None}
    hist, status = train(cfg, a.data, a.run_dir, a.model, a.loss, a.max_seconds, not a.no_resume, overrides=over)
    print(f"status: {status} | époques effectuées : {len(hist)} | meilleur gap val : {hist['val_gap'].min():.4f}")
