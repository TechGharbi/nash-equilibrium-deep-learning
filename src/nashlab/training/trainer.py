"""Module 4 - entraînement (journal CSV, checkpoints best/last, reprise, arrêt anticipé, budget de temps)."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.torch_loader import BucketedDataset
from ..models.factory import build_model, count_parameters
from .checkpoint import save_checkpoint
from .losses import compute_loss, exact_gap


def resolve_device(name):
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else ("cpu" if name == "auto" else name))


def tau_schedule(epoch, epochs, tau_start, tau_end):
    """Décroissance géométrique de la température du max lissé."""
    if epochs <= 1:
        return tau_end
    return float(tau_start * (tau_end / tau_start) ** (epoch / (epochs - 1)))


@torch.no_grad()
def validate(model, dataset, device, batch_size=256):
    """Écart de Nash exact moyen par taille puis moyenné sur les tailles (équilibré entre tailles)."""
    model.eval()
    per_size = {}
    for key, b in dataset.batches(batch_size, shuffle=False, device=device):
        x, y = model.probabilities(b["A"], b["B"])
        per_size.setdefault(key, []).append(exact_gap(b["A"], b["B"], x, y).cpu().numpy())
    means = {k: float(np.concatenate(v).mean()) for k, v in per_size.items()}
    return float(np.mean(list(means.values()))), means


def train(cfg, root, run_dir, model_name=None, loss_mode=None, max_seconds=None, resume=True, log=print,
          train_tier="seen", overrides=None):
    """Entraîne un modèle. `overrides` : dict qui remplace des clés de cfg['training']. Retourne l'historique."""
    tc = {**cfg["training"], **(overrides or {})}
    model_name = model_name or tc["model"]
    loss_mode = loss_mode or tc["loss"]
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc["seed"]); rng = np.random.default_rng(tc["seed"])
    device = resolve_device(tc["device"])
    
    tiers = [train_tier] + (["known"] if tc.get("use_known", True) and train_tier == "seen" else [])
    repeat = {"known": tc.get("known_repeat", 20)}
    train_ds = BucketedDataset(root, tiers, "train", repeat=repeat)
    val_ds = BucketedDataset(root, tiers, "val")
    n_known = train_ds.count("known") if "known" in tiers else 0
    if "known" in tiers and n_known == 0:
        log("ATTENTION : aucun jeu connu en train (reconstruire : make_dataset.py --tiers known)")
    
    params = copy.deepcopy(cfg["model"][model_name])
    model = build_model(model_name, params).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"], eta_min=tc["lr"] * 0.01)

    start, best, history, bad = 0, float("inf"), [], 0
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start, best = ck["epoch"], ck["best_val"]
        history = ck["extra"].get("history", []); bad = ck["extra"].get("bad", 0)
        rng = np.random.default_rng(tc["seed"] + start)
        log(f"reprise à l'époque {start}")
    (run_dir / "config.json").write_text(json.dumps({"training": tc, "model": model_name, "model_params": params,
                                                    "loss": loss_mode, "n_params": count_parameters(model)}, indent=2))
    log(f"{model_name} ({count_parameters(model):,} paramètres) | perte {loss_mode} | {len(train_ds)} jeux train "
        f"(dont {n_known} jeux connus x{repeat['known']}) | {device}")
    t0, status = time.time(), "complete"
    for epoch in range(start, tc["epochs"]):
        if max_seconds is not None and time.time() - t0 >= max_seconds:
            status = "partial"; break
        te = time.time()
        tau = tau_schedule(epoch, tc["epochs"], tc["tau_start"], tc["tau_end"])
        model.train()
        losses, gaps, n_games = [], [], 0
        for _, b in train_ds.batches(tc["batch_size"], rng, shuffle=True, augment=tc["augment"], device=device):
            x, y = model.probabilities(b["A"], b["B"])
            loss, comps = compute_loss(loss_mode, b, x, y, tau, tc["lambda_sup"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tc["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            nb = len(b["A"]); n_games += nb
            losses.append(float(loss) * nb); gaps.append(comps["gap_exact"] * nb)
        sched.step()
        val_gap, _ = validate(model, val_ds, device)
        row = dict(epoch=epoch + 1, lr=opt.param_groups[0]["lr"], tau=tau, train_loss=sum(losses) / n_games,
                   train_gap=sum(gaps) / n_games, val_gap=val_gap, seconds=time.time() - te)
        history.append(row)
        improved = val_gap < best
        if improved:
            best, bad = val_gap, 0
            save_checkpoint(run_dir / "best.pt", model, model_name, params, epoch=epoch + 1, best_val=best)
        else:
            bad += 1
        save_checkpoint(run_dir / "last.pt", model, model_name, params, opt, sched, epoch + 1, best,
                        {"history": history, "bad": bad})
        pd.DataFrame(history).to_csv(run_dir / "log.csv", index=False)
        log(f"  époque {epoch + 1:3d} | perte {row['train_loss']:.4f} | gap train {row['train_gap']:.4f} | "
            f"gap val {val_gap:.4f}{' *' if improved else ''} | {row['seconds']:.1f}s")
        if bad >= tc["patience"]:
            log("arrêt anticipé"); status = "early_stop"; break
    return pd.DataFrame(history), status
