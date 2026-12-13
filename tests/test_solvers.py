import numpy as np
import pytest
from helpers import contains, same_set
from nashlab.core.equilibrium import check_profile
from nashlab.games.classics import classic_games
from nashlab.games.generator import generate_game
from nashlab.solvers import (solve_robust, support_enumeration, fischer_burmeister, lemke_howson,
                             lemke_howson_all_labels, count_supports)

CLASSICS = {k: v for k, v in classic_games().items() if v[2]}


@pytest.mark.parametrize("name", sorted(CLASSICS))
@pytest.mark.parametrize("method", ["bvls", "direct"])
def test_support_enumeration_finds_exactly_the_known_equilibria(name, method):
    A, B, known = CLASSICS[name]
    assert same_set(support_enumeration(A, B, method=method).equilibria, known)


@pytest.mark.parametrize("name", sorted(CLASSICS))
def test_fischer_burmeister_finds_only_true_equilibria_and_all_of_them(name):
    A, B, known = CLASSICS[name]
    res = fischer_burmeister(A, B, n_starts=60, seed=1)
    assert all(check_profile(A, B, e.x, e.y).is_nash for e in res.equilibria)
    assert same_set(res.equilibria, known)


@pytest.mark.parametrize("name", sorted(classic_games()))
def test_lemke_howson_returns_valid_equilibria_in_the_true_set(name):
    A, B, _ = classic_games()[name]
    truth = support_enumeration(A, B).equilibria
    for eq in lemke_howson_all_labels(A, B).equilibria:
        assert check_profile(A, B, eq.x, eq.y).is_nash and contains(truth, eq.x, eq.y)


def test_all_returned_equilibria_respect_probability_constraints():
    A, B = generate_game(5, 6, "uniform", seed=3)
    for eq in support_enumeration(A, B).equilibria:
        assert abs(eq.x.sum() - 1) < 1e-9 and abs(eq.y.sum() - 1) < 1e-9
        assert eq.x.min() >= 0 and eq.y.min() >= 0 and eq.gap < 1e-7


@pytest.mark.parametrize("m,n", [(2, 2), (2, 3), (3, 2), (3, 3), (3, 5), (4, 4), (5, 2), (5, 5)])
def test_odd_number_of_equilibria_in_generic_games(m, n):
    """Théorème (Wilson 1971) : un jeu bimatrice non dégénéré a un nombre IMPAIR d'équilibres."""
    for seed in range(15):
        A, B = generate_game(m, n, "uniform", seed=1000 * m + 10 * n + seed)
        assert len(support_enumeration(A, B).equilibria) % 2 == 1


def test_bvls_and_direct_agree_and_all_mode_matches_equal_mode_on_generic_games():
    for seed in range(8):
        A, B = generate_game(3, 4, "normal", seed=seed)
        e1 = support_enumeration(A, B, method="bvls").equilibria
        assert same_set(support_enumeration(A, B, method="direct").equilibria, [(e.x, e.y) for e in e1])
        assert same_set(support_enumeration(A, B, mode="all").equilibria, [(e.x, e.y) for e in e1])


def test_fb_and_lh_results_are_subsets_of_support_enumeration_on_random_games():
    for seed in range(10):
        A, B = generate_game(4, 5, "uniform", seed=seed)
        truth = support_enumeration(A, B).equilibria
        fb = fischer_burmeister(A, B, n_starts=25, seed=seed)
        assert len(fb.equilibria) >= 1 and all(contains(truth, e.x, e.y) for e in fb.equilibria)
        assert all(contains(truth, e.x, e.y) for e in lemke_howson_all_labels(A, B).equilibria)


def test_larger_games_fb_and_lh_give_verified_equilibria():
    for m, n in [(10, 10), (15, 12), (20, 20)]:
        A, B = generate_game(m, n, "uniform", seed=m + n)
        for eq in (fischer_burmeister(A, B, n_starts=40, seed=0).equilibria[:1] + [lemke_howson(A, B, 0)]):
            assert check_profile(A, B, eq.x, eq.y).is_nash


def test_degenerate_games_all_mode_returns_valid_equilibria():
    A = np.zeros((3, 3)); B = np.zeros((3, 3))                   # tout profil est un équilibre
    res = support_enumeration(A, B, mode="all")
    assert len(res.equilibria) >= 1 and all(check_profile(A, B, e.x, e.y).is_nash for e in res.equilibria)
    A = np.array([[1., 1], [1, 1]]); B = np.array([[2., 0], [2, 0]])   # jeu dégénéré (égalités)
    res = support_enumeration(A, B, mode="all")
    assert len(res.equilibria) >= 1 and all(check_profile(A, B, e.x, e.y).is_nash for e in res.equilibria)
    lh = lemke_howson(A, B, 0)
    assert check_profile(A, B, lh.x, lh.y).is_nash


def test_support_counting_and_guard():
    assert count_supports(10, 10, "equal") == 184755
    assert count_supports(3, 4, "all") == 7 * 15
    A, B = generate_game(12, 12, "uniform", seed=0)
    with pytest.raises(ValueError):
        support_enumeration(A, B, max_supports=1000)


def test_solve_robust_always_returns_a_verified_equilibrium_with_provenance():
    for (m, n, seed) in [(6, 6, 0), (3, 7, 3), (4, 4, 1), (8, 8, 2)]:
        A, B = generate_game(m, n, "uniform", seed=seed)
        res = solve_robust(A, B, n_starts=3, seed=seed)       # peu de départs : le repli LH peut servir
        assert len(res.equilibria) >= 1 and res.stats["provenance"] in ("fb", "lh")
        assert all(check_profile(A, B, e.x, e.y).is_nash for e in res.equilibria)
