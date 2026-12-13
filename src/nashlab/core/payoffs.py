"""Gains espérés pour un jeu bimatrice (A, B) et un profil mixte (x, y).

Convention : A, B de forme (m, n) ; le joueur 1 choisit la ligne i, le joueur 2 la colonne j ;
x in Delta_m, y in Delta_n ; u1 = x^T A y, u2 = x^T B y.
"""
import numpy as np


def expected_payoffs(A, B, x, y):
    """Retourne (u1, u2) = (x^T A y, x^T B y)."""
    return float(x @ A @ y), float(x @ B @ y)


def pure_vs_mixed(A, B, x, y):
    """Gains de chaque stratégie pure face à l'autre joueur mixte.

    Retourne (u1_pures, u2_pures) avec u1_pures = A y  (taille m) et u2_pures = B^T x (taille n).
    """
    return A @ y, B.T @ x
