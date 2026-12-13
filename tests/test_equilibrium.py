import numpy as np
from nashlab.core.equilibrium import nash_gap, check_profile
from nashlab.core.payoffs import expected_payoffs
from nashlab.games.classics import classic_games
from nashlab.games.normalize import normalize_game, swap_players
from nashlab.solvers import support_enumeration


def test_gap_zero_at_known_equilibrium_and_positive_elsewhere():
    A, B, known = classic_games()["battle_of_sexes"]
    for x, y in known:
        assert nash_gap(A, B, x, y) < 1e-12
    assert nash_gap(A, B, np.array([1., 0]), np.array([0., 1])) > 0.5     # (A1, B2) n'est pas un équilibre


def test_expected_payoffs_matching_pennies_value_zero():
    A, B, known = classic_games()["matching_pennies"]
    u1, u2 = expected_payoffs(A, B, *known[0])
    assert abs(u1) < 1e-12 and abs(u2) < 1e-12


def test_check_profile_flags_constraint_violations():
    A, B, _ = classic_games()["prisoners_dilemma"]
    assert check_profile(A, B, np.array([0., 1]), np.array([0., 1])).is_nash
    assert not check_profile(A, B, np.array([0.5, 0.6]), np.array([0., 1])).is_nash   # somme != 1
    assert not check_profile(A, B, np.array([-0.2, 1.2]), np.array([0., 1])).is_nash  # proba négative


def test_invariance_positive_affine_transformation():
    A, B, known = classic_games()["tp_example_3x3"]
    A2, B2 = 3.7 * A + 11.0, 0.2 * B - 4.0
    for x, y in known:
        assert nash_gap(A2, B2, x, y, normalized=True) < 1e-12
    An, Bn = normalize_game(A, B)
    assert An.min() == 0 and An.max() == 1 and Bn.min() == 0 and Bn.max() == 1


def test_permutation_equivariance_and_player_swap():
    A, B, _ = classic_games()["tp_example_3x3"]
    eq = support_enumeration(A, B).equilibria[0]
    p, q = np.array([2, 0, 1]), np.array([1, 2, 0])
    assert nash_gap(A[p][:, q], B[p][:, q], eq.x[p], eq.y[q], normalized=True) < 1e-12
    As, Bs = swap_players(A, B)
    assert nash_gap(As, Bs, eq.y, eq.x, normalized=True) < 1e-12
