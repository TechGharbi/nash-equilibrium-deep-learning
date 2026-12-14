#!/usr/bin/env python3
"""Phase 5 - évaluation et comparaison. Sous-commandes (une par appel, résumables) :
    eval    : résultats par jeu pour tous les modèles (results/phase5/pergame/*.csv.gz)
    timing  : temps d'exécution réseau vs solveurs  (--sizes small|large)
    report  : tableaux des expériences 1 à 6 + figures (results/phase5/)
Tout chiffre produit provient de l'exécution réelle ; rien n'est inventé."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config                                           # noqa: E402
from nashlab.data.storage import load_shard                                      # noqa: E402
from nashlab.evaluation.experiments import (model_runs, evaluate_per_game, seed_table, bootstrap_ci,   # noqa: E402
                                            SEEN_SIZES)
from nashlab.evaluation.metrics import predict_batch, predict_game, batch_gaps   # noqa: E402
from nashlab.data.batching import normalize_batch                                # noqa: E402
from nashlab.games.generator import generate_game                                # noqa: E402
from nashlab.solvers import fischer_burmeister, lemke_howson, support_enumeration, count_supports  # noqa: E402
from nashlab.solvers.polish import polish                                        # noqa: E402
from nashlab.training.checkpoint import load_model                               # noqa: E402
from nashlab.data.splits import SPLIT_NAMES                                      # noqa: E402

OUT = ROOT / "results" / "phase5"
PG = OUT / "pergame"
DATA = ROOT / "data"
RUNS = ROOT / "runs"


def cmd_eval(cfg, max_seconds):
    PG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for label, seed, path in model_runs(RUNS):
        f = PG / f"{label}_s{seed}.csv.gz"
        if f.exists():
            continue
        if time.time() - t0 > max_seconds:
            print("budget atteint : relancer pour continuer"); return
        model, _ = load_model(path)
        t = time.time()
        df = evaluate_per_game(model, label, seed, DATA, cfg, do_polish=label.startswith("EquiNet"))
        df.to_csv(f, index=False)
        print(f"  {label} s{seed}: {len(df)} jeux ({time.time() - t:.0f}s)", flush=True)
    print("eval complet")


def load_pergame():
    return pd.concat([pd.read_csv(f) for f in sorted(PG.glob("*.csv.gz"))], ignore_index=True)


def cmd_timing(cfg, which, device="cpu"):
    import torch
    torch.set_num_threads(1)
    model, _ = load_model(RUNS / "equi_gap_sup" / "best.pt", device)
    sizes = {"small": [(2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (8, 8), (10, 10), (15, 15)],
             "large": [(20, 20), (30, 30), (40, 40)]}[which]
    rows = []
    for (m, n) in sizes:
        N = 20 if m <= 10 else 10
        games = [generate_game(m, n, "uniform", seed=cfg["seed"] + 10_000 + i) for i in range(N)]
        A, B = np.stack([g[0] for g in games]), np.stack([g[1] for g in games])
        An, Bn = normalize_batch(A, B)
        predict_batch(model, A, B, device); predict_game(model, A[0], B[0], device)  # échauffement (MÊME forme que la mesure)
        t = time.perf_counter(); x, y = predict_batch(model, A, B, device); t_nn = (time.perf_counter() - t) / N
        gaps = batch_gaps(An, Bn, x, y)
        t = time.perf_counter()
        for i in range(N):
            predict_game(model, A[i], B[i], device)
        t_lat = (time.perf_counter() - t) / N
        t = time.perf_counter(); res = [polish(A[i], B[i], x[i], y[i]) for i in range(N)]; t_pol = (time.perf_counter() - t) / N
        ok = np.mean([r is not None for r in res])
        rows.append(dict(method="Réseau (lot)", size=f"{m}x{n}", games=N, ms_per_game=1e3 * t_nn, success=1.0, gap_mean=gaps.mean()))
        rows.append(dict(method="Réseau (1 jeu)", size=f"{m}x{n}", games=N, ms_per_game=1e3 * t_lat, success=1.0, gap_mean=gaps.mean()))
        rows.append(dict(method="Réseau + polissage", size=f"{m}x{n}", games=N, ms_per_game=1e3 * (t_nn + t_pol), success=ok,
                         gap_mean=float(np.mean([0.0 if r is not None else g for r, g in zip(res, gaps)]))))
        t = time.perf_counter(); lh = [lemke_howson(A[i], B[i], 0) for i in range(N)]; t_lh = (time.perf_counter() - t) / N
        rows.append(dict(method="Lemke-Howson (1 étiquette)", size=f"{m}x{n}", games=N, ms_per_game=1e3 * t_lh, success=1.0,
                         gap_mean=float(np.mean([e.gap for e in lh]))))
        if m <= 20:
            t = time.perf_counter(); fb = [fischer_burmeister(A[i], B[i], n_starts=30, seed=i, stop_at_first=True) for i in range(N)]
            t_fb = (time.perf_counter() - t) / N
            rows.append(dict(method="Fischer-Burmeister (1er équilibre)", size=f"{m}x{n}", games=N, ms_per_game=1e3 * t_fb,
                             success=float(np.mean([len(r.equilibria) > 0 for r in fb])),
                             gap_mean=float(np.mean([r.equilibria[0].gap for r in fb if r.equilibria] or [np.nan]))))
        if count_supports(m, n) <= 5000:
            t = time.perf_counter(); se = [support_enumeration(A[i], B[i], method="direct") for i in range(N)]
            rows.append(dict(method="Énumération des supports (tous)", size=f"{m}x{n}", games=N,
                             ms_per_game=1e3 * (time.perf_counter() - t) / N, success=1.0,
                             gap_mean=float(np.mean([max(e.gap for e in r.equilibria) for r in se]))))
        print(f"  {m}x{n} ok", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"timing_{device.split(':')[0]}.csv"
    new = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old["size"].isin(new["size"])], new], ignore_index=True)
    new.to_csv(f, index=False)


def md(df, floatfmt="{:.4f}"):
    return df.to_string(index=False, float_format=lambda v: floatfmt.format(v))


def cmd_report(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load_pergame()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    keep = ["label", "tier", "size", "games", "n_seeds", "gap_mean", "gap_mean_std", "gap_median", "gap_p95", "gap_max",
            "frac_lt_1e2", "rel_gap", "polish_rate", "uniform_gap"]
    main = ["EquiNet+gap_sup", "EquiNet+gap", "BiCNN+gap_sup", "BiCNN+perte_thèse"]
    t = seed_table(df, ["tier", "size"])
    t.to_csv(OUT / "all_by_size.csv", index=False)

    def pick(pairs, name):
        sel = pd.concat([t[(t.tier == a) & (t["size"].isin(b))] for a, b in pairs])
        sel = sel[keep].sort_values(["tier", "size", "label"])
        sel.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n=== {name} ===\n{md(sel[sel.label.isin(main)])}")
        return sel
    pick([("seen", ["2x2", "3x3"]), ("known", ["2x2", "3x3"])], "exp1_small")
    pick([("unseen_interp", ["5x5"]), ("seen", ["6x6"]), ("unseen_extrap", ["7x7", "8x8", "10x10"])], "exp2_medium")
    pick([("unseen_large", ["15x15", "20x20", "30x30", "40x40", "20x30"])], "exp3_large")
    # Exp 4 : généralisation selon le statut de la taille
    d4 = df[df.tier.isin(["seen", "unseen_interp", "unseen_extrap", "unseen_large"])].copy()
    d4["statut"] = d4.tier.map({"seen": "1 vue", "unseen_interp": "2 intermédiaire (5)", "unseen_extrap": "3 plus grande (7-10)", "unseen_large": "4 grande (15-40)"})
    t4 = seed_table(d4, ["statut"]); t4.to_csv(OUT / "exp4_generalization.csv", index=False)
    print(f"\n=== exp4_generalization ===\n{md(t4[t4.label.isin(main)][['label','statut','games','gap_mean','gap_mean_std','rel_gap','frac_lt_1e2','polish_rate','uniform_gap']])}")
    ts = t[t.tier.isin(["seen", "unseen_interp", "unseen_extrap", "unseen_large"]) & t.label.isin(main)].copy()
    ts["mn"] = ts["size"].str.split("x").map(lambda p: int(p[0]) * int(p[1]))
    order = ts[["size", "mn"]].drop_duplicates().sort_values("mn")["size"].tolist()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for lab in main:
        s = ts[ts.label == lab].set_index("size").reindex(order)
        ax.errorbar(range(len(order)), s["gap_mean"], yerr=s["gap_mean_std"], marker="o", ms=3, capsize=2, label=lab)
    u = ts[ts.label == main[0]].set_index("size").reindex(order)
    ax.plot(range(len(order)), u["uniform_gap"], "k--", label="profil uniforme")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=70, fontsize=7); ax.set_yscale("log")
    for i, sz in enumerate(order):
        tier = ts[ts["size"] == sz].tier.iloc[0]
        ax.axvspan(i - .5, i + .5, color={"seen": "#dff0d8", "unseen_interp": "#fcf8e3", "unseen_extrap": "#fde2e2", "unseen_large": "#e8e0f5"}[tier], alpha=.5, lw=0)
    ax.set_ylabel("écart de Nash moyen (log)"); ax.set_title("Exp. 4 - généralisation aux tailles (vert : vues ; jaune : taille 5 ; rouge : 7-10 ; violet : 15-40)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "fig_exp4_generalization.png", dpi=150); plt.close(fig)
    # Exp 5 : robustesse aux distributions (tailles vues uniquement)
    d5 = df[df.tier.isin(["seen", "unseen_dist"])]
    t5 = seed_table(d5, ["tier", "dist"]); t5.to_csv(OUT / "exp5_robustness.csv", index=False)
    print(f"\n=== exp5_robustness ===\n{md(t5[t5.label.isin(main)][['label','tier','dist','games','gap_mean','gap_mean_std','rel_gap','frac_lt_1e2','polish_rate']])}")
    dists = list(dict.fromkeys(t5[t5.label == main[0]].sort_values(['tier', 'dist']).dist))
    fig, ax = plt.subplots(figsize=(10, 4)); w = 0.2
    for k, lab in enumerate(main):
        s = t5[t5.label == lab].set_index("dist").reindex(dists)
        ax.bar(np.arange(len(dists)) + k * w, s["gap_mean"], w, yerr=s["gap_mean_std"], capsize=2, label=lab)
    ax.set_xticks(np.arange(len(dists)) + 1.5 * w); ax.set_xticklabels(dists, rotation=30); ax.set_yscale("log")
    ax.set_ylabel("écart de Nash moyen (log)"); ax.set_title("Exp. 5 - robustesse (4 premières : distributions d'entraînement ; 5 suivantes : jamais vues)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "fig_exp5_robustness.png", dpi=150); plt.close(fig)
    # Intervalles de confiance bootstrap du modèle principal (graine 2026)
    rows = []
    m0 = df[(df.label == main[0]) & (df.seed == 2026)]
    for tier, g in m0.groupby("tier"):
        lo, hi = bootstrap_ci(g.gap.values)
        rows.append(dict(tier=tier, games=len(g), gap_mean=g.gap.mean(), ci95_low=lo, ci95_high=hi))
    ci = pd.DataFrame(rows); ci.to_csv(OUT / "main_model_bootstrap_ci.csv", index=False)
    print(f"\n=== IC bootstrap 95% (EquiNet+gap_sup, graine 2026) ===\n{md(ci, '{:.5f}')}")
    # distribution complète des écarts (queue)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for tier, g in m0.groupby("tier"):
        v = np.sort(g.gap.values); ax.plot(v, np.arange(1, len(v) + 1) / len(v), label=f"{tier} (n={len(v)})")
    ax.set_xscale("symlog", linthresh=1e-4); ax.set_xlabel("écart de Nash (brut, non poli)"); ax.set_ylabel("fraction des jeux ≤ x")
    ax.grid(alpha=.3); ax.legend(fontsize=7); ax.set_title("EquiNet+gap_sup : fonction de répartition des écarts")
    fig.tight_layout(); fig.savefig(OUT / "fig_gap_ecdf.png", dpi=150); plt.close(fig)
    # Exp 6 : temps
    f = OUT / "timing_cpu.csv"
    if f.exists():
        tm = pd.read_csv(f)
        piv = tm.pivot(index="size", columns="method", values="ms_per_game")
        piv = piv.reindex(sorted(piv.index, key=lambda s: int(s.split("x")[0])))
        print(f"\n=== exp6 : ms par jeu (CPU 1 coeur) ===\n{piv.round(3).to_string()}")
        sc = tm.pivot(index="size", columns="method", values="success").reindex(piv.index)
        print(f"\n=== taux de succès ===\n{sc.round(2).to_string()}")
        piv.to_csv(OUT / "exp6_timing_ms.csv")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for c in piv.columns:
            ax.semilogy(range(len(piv)), piv[c], "o-", ms=3, label=c)
        ax.set_xticks(range(len(piv))); ax.set_xticklabels(piv.index, rotation=45); ax.set_ylabel("ms par jeu (log)")
        ax.set_title("Exp. 6 - temps d'exécution (CPU, 1 coeur)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT / "fig_exp6_timing.png", dpi=150); plt.close(fig)
    # prédictions sur les jeux classiques (vérifiables à la main)
    model, _ = load_model(RUNS / "equi_gap_sup" / "best.pt")
    rows = []
    for (m, n) in [(2, 2), (3, 2), (3, 3), (4, 4), (5, 5)]:
        d = load_shard(DATA, "known", m, n)
        x, y = predict_batch(model, d["A"], d["B"])
        An, Bn = normalize_batch(d["A"], d["B"]); g = batch_gaps(An, Bn, x, y)
        for i, name in enumerate(d["name"]):
            if name.startswith("diag_coordination") or name == "":
                continue
            p = polish(d["A"][i], d["B"][i], x[i], y[i])
            rows.append(dict(jeu=name, split=SPLIT_NAMES[int(d["split"][i])], x_pred=np.round(x[i], 3).tolist(),
                             y_pred=np.round(y[i], 3).tolist(), gap_brut=g[i], poli_exact=p is not None))
    cl = pd.DataFrame(rows); cl.to_csv(OUT / "classics_predictions.csv", index=False)
    print(f"\n=== jeux classiques (prédiction brute) ===\n{md(cl, '{:.5f}')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "timing", "report"]); ap.add_argument("--sizes", default="small"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-seconds", type=float, default=240)
    a = ap.parse_args()
    cfg = load_config()
    {"eval": lambda: cmd_eval(cfg, a.max_seconds), "timing": lambda: cmd_timing(cfg, a.sizes, a.device), "report": lambda: cmd_report(cfg)}[a.cmd]()
