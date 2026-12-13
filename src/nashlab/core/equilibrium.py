"""Vérification mathématique d'un équilibre de Nash (bimatrice).

Écart de Nash (regret maximal d'un joueur) :
    eps(x, y) = max( max_i (A y)_i - x^T A y ,  max_j (B^T x)_j - x^T B y )  >= 0
eps = 0  <=>  (x, y) est un équilibre de Nash (chaque joueur joue une meilleure réponse).
"""
from dataclasses import dataclass
import numpy as np

from .types import Equilibrium


def payoff_range(M):
    """Étendue max-min d'une matrice de gains (1 si constante)."""
    r = float(np.max(M) - np.min(M))
    return r if r > 0 else 1.0


def nash_gap_components(A, B, x, y):
    """Regrets (g1, g2) des deux joueurs : gain du meilleur pur - gain espéré."""
    u1, u2 = A @ y, B.T @ x
    return float(np.max(u1) - x @ u1), float(np.max(u2) - y @ u2)


def nash_gap(A, B, x, y, normalized=False):
    """Écart de Nash ; si normalized, chaque regret est divisé par l'étendue de ses gains."""
    g1, g2 = nash_gap_components(A, B, x, y)
    if normalized:
        g1, g2 = g1 / payoff_range(A), g2 / payoff_range(B)
    return max(g1, g2)


@dataclass
class NashReport:
    gap: float               # écart de Nash brut
    gap_normalized: float    # écart de Nash normalisé par les étendues de gains
    simplex_error: float     # max(|sum x - 1|, |sum y - 1|)
    min_prob: float          # plus petite probabilité (doit être >= 0)
    is_nash: bool


def check_profile(A, B, x, y, tol=1e-7):
    """Vérifie contraintes de probabilité + conditions de meilleure réponse."""
    gap = nash_gap(A, B, x, y)
    gapn = nash_gap(A, B, x, y, normalized=True)
    simplex = max(abs(float(np.sum(x)) - 1.0), abs(float(np.sum(y)) - 1.0))
    minp = float(min(np.min(x), np.min(y)))
    ok = gapn <= tol and simplex <= tol and minp >= -tol
    return NashReport(gap, gapn, simplex, minp, ok)


def make_equilibrium(A, B, x, y):
    """Construit un Equilibrium (nettoyage numérique + écart de Nash normalisé)."""
    x = np.clip(np.asarray(x, float), 0.0, None); x = x / x.sum()
    y = np.clip(np.asarray(y, float), 0.0, None); y = y / y.sum()
    eq = Equilibrium(x, y, nash_gap(A, B, x, y, normalized=True))
    eq.degenerate = len(eq.support_x) != len(eq.support_y)
    return eq


def unique_equilibria(eqs, tol=1e-6):
    """Supprime les doublons (distance infinie < tol)."""
    out = []
    for e in eqs:
        if not any(np.max(np.abs(e.x - o.x)) < tol and np.max(np.abs(e.y - o.y)) < tol for o in out):
            out.append(e)
    return out
