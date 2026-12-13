"""Sauvegarde / chargement de modèles (la spécification du modèle est stockée avec les poids)."""
from pathlib import Path
import torch

from ..models.factory import build_model


def save_checkpoint(path, model, model_name, model_params, optimizer=None, scheduler=None, epoch=0,
                    best_val=float("inf"), extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": model_name, "model_params": model_params, "state": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer else None,
                "scheduler": scheduler.state_dict() if scheduler else None,
                "epoch": epoch, "best_val": best_val, "extra": extra or {}}, path)


def load_model(path, device="cpu"):
    """Reconstruit et charge un modèle depuis un checkpoint ; retourne (modèle en eval, dict du checkpoint)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model_name"], ck["model_params"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck
