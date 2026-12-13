#!/usr/bin/env python3
"""Validation quantitative de la Partie I (Phase 2). Tout résultat provient de l'exécution réelle.

Usage : python scripts/phase2_validation.py <partie> [--quick]
  parties : classics | random | starts | scaling | report   (une partie par appel : chacune écrit un CSV)
Sorties : results/phase2/*.csv et scaling.png
Kaggle  : sys.path.insert(0, "/kaggle/input/<dataset>/nash_project/src") puis %run scripts/phase2_validation.py random
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nashlab.config import load_config                                   # noqa: E402
from nashlab.games.classics import classic_games                          # noqa: E402
from nashlab.games.generator import generate_game                         # noqa: E402
from nashlab.solvers import (support_enumeration, fischer_burmeister, lemke_howson_all_labels,  # noqa: E402
                             lemke_howson, count_supports)

OUT = ROOT / "results" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)


def is_in(e, eqs, tol=1e-6):
    return any(np.max(np.abs(e.x - b.x)) < tol and np.max(np.abs(e.y - b.y)) < tol for b in eqs)


def max_gap(eqs):
    return max((e.gap for e in eqs), default=float("nan"))


def part_classics(cfg, quick):
    rows = []
    for name, (A, B, known) in classic_games().items():
        se = support_enumeration(A, B)
        fb = fischer_burmeister(A, B, n_starts=cfg["fischer_burmeister"]["n_starts"], seed=cfg["seed"])
        lh = lemke_howson_all_labels(A, B)
        rows.append(dict(game=name, size=f"{A.shape[0]}x{A.shape[1]}", n_known=len(known) if known else None,
                         n_support_enum=len(se.equilibria), n_fb=len(fb.equilibria), n_lh=len(lh.equilibria),
                         max_gap=max(map(max_gap, (se.equilibria, fb.equilibria, lh.equilibria)))))
    return pd.DataFrame(rows)


def part_random(cfg, quick):
    sizes = [(2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (2, 5), (3, 7), (5, 3), (7, 7)]
    rows = []
    for (m, n) in sizes:
        N = (3 if (m, n) == (7, 7) else 6) if quick else (8 if (m, n) == (7, 7) else 40)
        acc = {k: [] for k in ("n_eq", "gap", "fb_any", "fb_false", "fb_frac", "fb_succ", "lh_false", "t_se", "t_fb", "t_lh")}
        for g in range(N):
            A, B = generate_game(m, n, "uniform", seed=cfg["seed"] + 7919 * m + 104729 * n + g)
            se = support_enumeration(A, B)
            fb = fischer_burmeister(A, B, n_starts=cfg["fischer_burmeister"]["n_starts"], seed=g)
            lh = lemke_howson_all_labels(A, B)
            acc["n_eq"].append(len(se.equilibria)); acc["gap"].append(max_gap(se.equilibria))
            acc["fb_any"].append(len(fb.equilibria) >= 1)
            acc["fb_false"].append(sum(not is_in(e, se.equilibria) for e in fb.equilibria))
            acc["fb_frac"].append(len(fb.equilibria) / len(se.equilibria))
            acc["fb_succ"].append(fb.stats["n_success"] / fb.stats["n_starts"])
            acc["lh_false"].append(sum(not is_in(e, se.equilibria) for e in lh.equilibria))
            acc["t_se"].append(se.stats["time_s"]); acc["t_fb"].append(fb.stats["time_s"]); acc["t_lh"].append(lh.stats["time_s"])
        rows.append(dict(size=f"{m}x{n}", games=N, supports=count_supports(m, n),
                         mean_n_eq=np.mean(acc["n_eq"]), max_n_eq=max(acc["n_eq"]),
                         frac_odd=np.mean([k % 2 for k in acc["n_eq"]]), max_gap_support=max(acc["gap"]),
                         fb_found_any=np.mean(acc["fb_any"]), fb_false_positives=sum(acc["fb_false"]),
                         fb_frac_of_equilibria=np.mean(acc["fb_frac"]), fb_start_success=np.mean(acc["fb_succ"]),
                         lh_false_positives=sum(acc["lh_false"]),
                         ms_support=1e3 * np.mean(acc["t_se"]), ms_fb_30starts=1e3 * np.mean(acc["t_fb"]),
                         ms_lh_all_labels=1e3 * np.mean(acc["t_lh"])))
        print(f"  {m}x{n} ({N} jeux)", flush=True)
    return pd.DataFrame(rows)


def part_starts(cfg, quick):
    """Probabilité que FB trouve >= 1 équilibre en fonction du nombre de départs."""
    rows = []
    for (m, n) in [(5, 5), (7, 7), (10, 10)]:
        N = 6 if quick else 20
        games = [generate_game(m, n, "uniform", seed=cfg["seed"] + 13 * m + g) for g in range(N)]
        for k in (1, 3, 10, 30, 100):
            ok, t = [], []
            for g, (A, B) in enumerate(games):
                t0 = time.perf_counter(); r = fischer_burmeister(A, B, n_starts=k, seed=g)
                t.append(time.perf_counter() - t0); ok.append(len(r.equilibria) >= 1)
            rows.append(dict(size=f"{m}x{n}", games=N, n_starts=k, found_any=np.mean(ok), ms_mean=1e3 * np.mean(t)))
        print(f"  starts {m}x{n}", flush=True)
    return pd.DataFrame(rows)


def part_scaling(cfg, quick):
    sizes = [5, 10, 20, 30] if quick else [5, 10, 15, 20, 30, 40]
    rows = []
    for s in sizes:
        reps = 3 if (quick or s >= 30) else 8
        g_fb, g_lh, t_fb, t_lh, ok = [], [], [], [], []
        for g in range(reps):
            A, B = generate_game(s, s, "uniform", seed=cfg["seed"] + s * 31 + g)
            t = time.perf_counter(); fb = fischer_burmeister(A, B, n_starts=cfg["fischer_burmeister"]["n_starts"], seed=g)
            t_fb.append(time.perf_counter() - t); ok.append(len(fb.equilibria) >= 1)
            if fb.equilibria: g_fb.append(max_gap(fb.equilibria))
            t = time.perf_counter(); lh = lemke_howson(A, B, 0); t_lh.append(time.perf_counter() - t); g_lh.append(lh.gap)
        rows.append(dict(size=f"{s}x{s}", reps=reps, fb_found_any=np.mean(ok),
                         fb_max_gap=max(g_fb) if g_fb else float("nan"), lh_max_gap=max(g_lh),
                         ms_fb_30starts=1e3 * np.mean(t_fb), ms_lh_one_label=1e3 * np.mean(t_lh),
                         supports_equal_mode=count_supports(s, s)))
        print(f"  scaling {s}x{s}", flush=True)
    return pd.DataFrame(rows)


def part_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for name in ("classics", "random_study", "fb_starts", "scaling"):
        p = OUT / f"{name}.csv"
        if p.exists():
            print(f"\n=== {name} ===\n{pd.read_csv(p).to_string(index=False, float_format=lambda v: f'{v:.4g}')}")
    p = OUT / "scaling.csv"
    if p.exists():
        s = pd.read_csv(p); ns = [int(x.split("x")[0]) for x in s["size"]]
        fig, ax = plt.subplots(figsize=(6.2, 4))
        ax.semilogy(ns, s["ms_fb_30starts"], "o-", label="Fischer-Burmeister (30 départs)")
        ax.semilogy(ns, s["ms_lh_one_label"], "s-", label="Lemke-Howson (1 étiquette)")
        ax.set_xlabel("taille m = n"); ax.set_ylabel("temps moyen (ms)"); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / "scaling.png", dpi=150); print("\nfigure : results/phase2/scaling.png")


PARTS = {"classics": ("classics", part_classics), "random": ("random_study", part_random),
         "starts": ("fb_starts", part_starts), "scaling": ("scaling", part_scaling)}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "report"
    if which == "report":
        part_report()
    else:
        fname, fn = PARTS[which]
        fn(load_config(), "--quick" in sys.argv).to_csv(OUT / f"{fname}.csv", index=False)
        print(f"-> results/phase2/{fname}.csv")
