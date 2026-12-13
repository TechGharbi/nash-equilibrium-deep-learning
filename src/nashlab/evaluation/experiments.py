"""Module 5 - protocole expérimental : résultats par jeu, agrégation multi-graines, intervalles de confiance.

Trois statuts de solution (jamais confondus) :
  exact        : produite par un solveur et vérifiée (écart de Nash ~ 1e-15)
  poli-exact   : prédiction du réseau tirée vers un équilibre exact PUIS vérifiée (solvers.polish)
  approximatif : prédiction brute du réseau ; seule la valeur mesurée de l'écart de Nash la qualifie
"""
import numpy as np
import pandas as pd

from ..data.builder import distribution_table
from ..data.storage import list_sizes, load_shard
from ..solvers.polish import polish
from .metrics import evaluate_shard, uniform_baseline_gap

# (étiquette, dossier de base, dossier des graines supplémentaires)
MODEL_FAMILIES = {
    "EquiNet+gap_sup": ("equi_gap_sup", "equi_gap_sup_s{s}"),
    "EquiNet+gap": ("equi_gap", "equi_gap_s{s}"),
    "BiCNN+gap_sup": ("bicnn_gap_sup", "bicnn_gap_sup_s{s}"),
    "BiCNN+perte_thèse": ("bicnn_value", "bicnn_value_s{s}"),
}
BASE_SEED, EXTRA_SEEDS = 2026, (1, 2)
SEEN_SIZES = {(m, n) for m in (2, 3, 4, 6) for n in (2, 3, 4, 6)}
DEFAULT_TIERS = ("seen:test", "unseen_interp:test", "unseen_extrap:test", "unseen_large:test",
                 "unseen_dist:test", "known:test")


def model_runs(runs_root):
    """Liste (étiquette, graine, chemin best.pt) des modèles entraînés."""
    from pathlib import Path
    out = []
    for label, (base, extra) in MODEL_FAMILIES.items():
        out.append((label, BASE_SEED, Path(runs_root) / base / "best.pt"))
        out += [(label, s, Path(runs_root) / "seeds" / extra.format(s=s) / "best.pt") for s in EXTRA_SEEDS]
    return [r for r in out if r[2].exists()]


def evaluate_per_game(model, label, seed, root, cfg, tiers=DEFAULT_TIERS, do_polish=False):
    """DataFrame : une ligne par jeu de test (écart de Nash, distance au plus proche équilibre, polissage)."""
    tags = [t["tag"] for t in distribution_table(cfg)]
    rows = []
    for spec in tiers:
        tier, split = spec.split(":")
        for (m, n) in list_sizes(root, tier):
            d = load_shard(root, tier, m, n, split=split)
            if not len(d["A"]):
                continue
            r = evaluate_shard(model, d)
            unif = uniform_baseline_gap(d)
            for i in range(len(d["A"])):
                ok, ptv = np.nan, np.nan
                if do_polish:
                    res = polish(d["A"][i], d["B"][i], r["x"][i], r["y"][i])
                    ok = float(res is not None)
                    if res is not None:
                        ptv = max(0.5 * np.abs(res[0] - r["x"][i]).sum(), 0.5 * np.abs(res[1] - r["y"][i]).sum())
                rows.append(dict(label=label, seed=seed, tier=tier, size=f"{m}x{n}", m=m, n=n,
                                 dist=tags[int(d["dist_id"][i])], name=str(d["name"][i]), gap=r["gap"][i],
                                 tv_closest=r["tv_closest"][i], complete=bool(d["complete"][i]), uniform_gap=unif[i],
                                 polish_ok=ok, polish_tv=ptv))
    return pd.DataFrame(rows)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """Intervalle de confiance bootstrap (percentile) de la moyenne."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def seed_table(df, by):
    """Agrégation : métriques par graine puis moyenne ± écart-type SUR LES GRAINES (par étiquette et `by`)."""
    g = df.groupby(["label", "seed", *by])
    per_seed = g.agg(games=("gap", "size"), gap_mean=("gap", "mean"), gap_median=("gap", "median"),
                     gap_p95=("gap", lambda v: np.quantile(v, 0.95)), gap_max=("gap", "max"),
                     frac_lt_1e2=("gap", lambda v: (v < 1e-2).mean()), uniform_gap=("uniform_gap", "mean"),
                     polish_rate=("polish_ok", "mean")).reset_index()
    per_seed["rel_gap"] = per_seed["gap_mean"] / per_seed["uniform_gap"]
    cols = ["gap_mean", "gap_median", "gap_p95", "gap_max", "frac_lt_1e2", "rel_gap", "polish_rate"]
    agg = per_seed.groupby(["label", *by]).agg(
        games=("games", "first"), n_seeds=("seed", "nunique"), uniform_gap=("uniform_gap", "first"),
        **{f"{c}": (c, "mean") for c in cols}, **{f"{c}_std": (c, "std") for c in ["gap_mean", "frac_lt_1e2", "polish_rate"]})
    return agg.reset_index()
