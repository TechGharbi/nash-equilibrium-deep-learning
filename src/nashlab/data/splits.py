"""Découpage Training / Validation / Testing et suppression des doublons (anti-fuite)."""
import hashlib
import numpy as np

from ..games.normalize import normalize_game

SPLIT_NAMES = ("train", "val", "test")
TRAIN, VAL, TEST = range(3)


def fingerprint(A, B, decimals=6):
    """Empreinte d'un jeu normalisé (deux jeux équivalents par transformation affine ont la même)."""
    An, Bn = normalize_game(A, B)
    h = hashlib.sha1()
    h.update(np.round(An, decimals).tobytes()); h.update(np.round(Bn, decimals).tobytes())
    return h.hexdigest()


def stratified_split(cell_ids, fractions, rng):
    """Code de split (0/1/2) pour chaque jeu, en respectant les proportions DANS chaque cellule."""
    cell_ids = np.asarray(cell_ids)
    out = np.full(len(cell_ids), TRAIN, dtype=np.int8)
    for c in np.unique(cell_ids):
        idx = np.flatnonzero(cell_ids == c)
        rng.shuffle(idx)
        N = len(idx)
        n_val, n_test = int(round(fractions["val"] * N)), int(round(fractions["test"] * N))
        out[idx[:n_val]] = VAL
        out[idx[n_val:n_val + n_test]] = TEST
    return out
