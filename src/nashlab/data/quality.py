"""Contrôle de qualité du dataset (Phase 3) : chaque équilibre stocké est RE-vérifié mathématiquement."""
import numpy as np
import pandas as pd

from ..core.equilibrium import check_profile
from ..solvers import support_enumeration
from .builder import tier_sizes, distribution_table
from .splits import fingerprint, SPLIT_NAMES
from .storage import load_shard, list_sizes

GENERIC_TAGS = {"uniform", "normal", "covariant", "covariant_neg", "covariant_pos", "coordination", "zero_sum"}


def validate_shard(root, tier, m, n, cfg):
    """Retourne un dict d'indicateurs ; `ok` est vrai si tous les compteurs d'erreurs sont nuls."""
    d = load_shard(root, tier, m, n)
    tags = [t["tag"] for t in distribution_table(cfg)]
    N = len(d["A"])
    bad_eq = no_eq = bad_gap = nonfinite = 0
    n_eq_total = n_pure = 0
    for i in range(N):
        A, B = d["A"][i], d["B"][i]
        nonfinite += int(not (np.isfinite(A).all() and np.isfinite(B).all()))
        ks = np.flatnonzero(d["eq_mask"][i])
        no_eq += int(len(ks) == 0)
        gmax = 0.0
        for k in ks:
            x, y = d["eq_x"][i, k], d["eq_y"][i, k]
            rep = check_profile(A, B, x, y, tol=1e-7)
            bad_eq += int(not rep.is_nash)
            gmax = max(gmax, rep.gap_normalized)
            n_eq_total += 1; n_pure += int(x.max() > 1 - 1e-9 and y.max() > 1 - 1e-9)
        bad_gap += int(gmax > 1e-7)
    count_mismatch = int(np.sum(d["eq_mask"].sum(axis=1) != d["n_eq"]))
    generic = np.array([tags[j] in GENERIC_TAGS for j in d["dist_id"]])
    parity = int(np.sum(d["complete"] & generic & (d["n_eq"] % 2 == 0)))
    dups = N - len({fingerprint(d["A"][i], d["B"][i]) for i in range(N)})
    split_err = 0
    if tier == "seen":
        for j in np.unique(d["dist_id"]):
            sel = d["dist_id"] == j
            for code, name in enumerate(SPLIT_NAMES[1:], 1):
                ideal = cfg["dataset"]["fractions"][name] * sel.sum()
                split_err += int(abs(np.sum(d["split"][sel] == code) - ideal) > 1.0)
    known_mismatch = 0
    if tier == "known":
        for i in range(N):
            known_mismatch += int(len(support_enumeration(d["A"][i], d["B"][i], method="direct").equilibria) != d["n_eq"][i])
    errors = dict(bad_equilibria=bad_eq, games_without_eq=no_eq, bad_gap=bad_gap, nonfinite=nonfinite,
                  count_mismatch=count_mismatch, parity_violations=parity, duplicates=dups,
                  split_errors=split_err, known_mismatch=known_mismatch)
    row = dict(tier=tier, size=f"{m}x{n}", games=N,
               train=int(np.sum(d["split"] == 0)), val=int(np.sum(d["split"] == 1)), test=int(np.sum(d["split"] == 2)),
               complete_frac=float(d["complete"].mean()), degenerate_frac=float(d["degenerate"].mean()),
               mean_n_eq=float(d["n_eq"].mean()), max_n_eq=int(d["n_eq"].max()),
               pure_eq_frac=n_pure / max(n_eq_total, 1), max_stored_gap=float(d["gap_max"].max()))
    row.update(errors)
    row["ok"] = all(v == 0 for v in errors.values())
    return row


def validate_dataset(root, cfg, tiers=None):
    """Valide tous les shards présents. Retourne (DataFrame, ok_global)."""
    rows = []
    for tier in (tiers or list(cfg["dataset"]["tiers"])):
        for (m, n) in list_sizes(root, tier):
            rows.append(validate_shard(root, tier, m, n, cfg))
    df = pd.DataFrame(rows)
    return df, bool(len(df) and df["ok"].all())
