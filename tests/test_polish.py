import numpy as np
import pytest
from nashlab.core.equilibrium import check_profile
from nashlab.games.classics import classic_games
from nashlab.games.generator import generate_game
from nashlab.solvers import fischer_burmeister, support_enumeration
from nashlab.solvers.polish import polish


def test_polish_recovers_exact_equilibrium_from_a_noisy_prediction():
    A, B, eqs = classic_games()["battle_of_sexes"]
    x, y = eqs[2]                                                  # équilibre mixte
    noisy = (np.array([0.6, 0.4]), np.array([0.4, 0.6]))
    px, py = polish(A, B, *noisy)
    assert np.allclose(px, x, atol=1e-9) and np.allclose(py, y, atol=1e-9)


def test_polish_returns_only_verified_equilibria_on_random_games():
    rng = np.random.default_rng(0)
    ok = 0
    for seed in range(40):
        A, B = generate_game(5, 5, "uniform", seed=seed)
        truth = support_enumeration(A, B).equilibria
        e = truth[seed % len(truth)]
        x0 = np.clip(e.x + rng.normal(0, 0.03, 5), 1e-6, None); y0 = np.clip(e.y + rng.normal(0, 0.03, 5), 1e-6, None)
        res = polish(A, B, x0 / x0.sum(), y0 / y0.sum())
        if res is not None:
            assert check_profile(A, B, *res, tol=1e-9).is_nash
            ok += 1
    assert ok >= 30                                                # une prédiction proche est presque toujours rattrapée


def test_polish_failure_returns_none_instead_of_a_fake_equilibrium():
    A, B, _ = classic_games()["prisoners_dilemma"]
    assert polish(A, B, np.array([1.0, 0.0]), np.array([1.0, 0.0])) is None      # (C, C) n'est pas un équilibre


def test_fb_stop_at_first_returns_a_single_verified_equilibrium():
    A, B = generate_game(6, 6, "uniform", seed=3)
    r = fischer_burmeister(A, B, n_starts=60, seed=0, stop_at_first=True)
    assert len(r.equilibria) == 1 and check_profile(A, B, r.equilibria[0].x, r.equilibria[0].y).is_nash
