"""Normalisation des gains.

Les équilibres de Nash sont invariants par transformation affine positive des gains de
chaque joueur (A -> a*A + b, a > 0). On ramène donc chaque matrice dans [0, 1].
"""
import numpy as np


def minmax(M):
    """Transformation affine positive de M vers [0, 1] (M constante -> zéros)."""
    lo, hi = float(np.min(M)), float(np.max(M))
    return (M - lo) / (hi - lo) if hi > lo else np.zeros_like(M, dtype=float)


def normalize_game(A, B):
    """Retourne (A', B') dans [0,1], ayant exactement les mêmes équilibres que (A, B)."""
    return minmax(np.asarray(A, float)), minmax(np.asarray(B, float))


def swap_players(A, B):
    """Jeu (B^T, A^T) : (x, y) est un équilibre de (A,B) ssi (y, x) en est un de (B^T, A^T)."""
    return B.T.copy(), A.T.copy()
