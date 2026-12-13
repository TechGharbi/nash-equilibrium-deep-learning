import numpy as np


def contains(eqs, x, y, tol=1e-6):
    """Vrai si (x, y) figure dans la liste d'équilibres (distance infinie < tol)."""
    return any(np.max(np.abs(e.x - x)) < tol and np.max(np.abs(e.y - y)) < tol for e in eqs)


def same_set(eqs, known, tol=1e-6):
    """Même cardinal et chaque équilibre connu est retrouvé."""
    return len(eqs) == len(known) and all(contains(eqs, x, y, tol) for x, y in known)
