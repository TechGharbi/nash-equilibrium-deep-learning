import numpy as np
import pytest
torch = pytest.importorskip("torch")
from nashlab.games.classics import classic_games
from nashlab.training.losses import (exact_gap, nash_gaps, nearest_equilibrium_kl, compute_loss, value_loss)


def _t(a, d=torch.float64):
    return torch.as_tensor(np.asarray(a), dtype=d)


def _game(name):
    A, B, eqs = classic_games()[name]
    return _t(A)[None], _t(B)[None], eqs


def test_exact_gap_zero_at_every_known_equilibrium_and_positive_elsewhere():
    A, B, eqs = _game("battle_of_sexes")
    for x, y in eqs:
        assert exact_gap(A, B, _t(x)[None], _t(y)[None]).item() < 1e-12
    assert exact_gap(A, B, _t([1., 0])[None], _t([0., 1])[None]).item() > 0.5


def test_smooth_gap_upper_bounds_exact_gap_with_tau_log_m_margin():
    torch.manual_seed(0)
    A, B = torch.rand(20, 5, 6, dtype=torch.float64), torch.rand(20, 5, 6, dtype=torch.float64)
    x, y = torch.softmax(torch.randn(20, 5, dtype=torch.float64), -1), torch.softmax(torch.randn(20, 6, dtype=torch.float64), -1)
    e1, e2 = nash_gaps(A, B, x, y)
    for tau in (0.1, 0.01):
        s1, s2 = nash_gaps(A, B, x, y, tau)
        assert (s1 >= e1 - 1e-12).all() and (s2 >= e2 - 1e-12).all()
        assert (s1 - e1 <= tau * np.log(5) + 1e-12).all() and (s2 - e2 <= tau * np.log(6) + 1e-12).all()


def test_nearest_equilibrium_kl_is_min_over_equilibria_and_zero_on_one_of_them():
    A, B, eqs = _game("battle_of_sexes")
    K = len(eqs)
    ex = _t([e[0] for e in eqs])[None]; ey = _t([e[1] for e in eqs])[None]
    mask = torch.ones(1, K, dtype=torch.bool)
    for x, y in eqs:                                              # n'importe quel équilibre -> perte nulle
        assert nearest_equilibrium_kl(_t(x)[None], _t(y)[None], ex, ey, mask).item() < 1e-6
    px, py = _t([0.6, 0.4])[None], _t([0.4, 0.6])[None]          # proche de l'équilibre MIXTE ((2/3,1/3),(1/3,2/3))
    near = nearest_equilibrium_kl(px, py, ex, ey, mask).item()
    only_first = nearest_equilibrium_kl(px, py, ex[:, :1], ey[:, :1], mask[:, :1]).item()   # seul l'équilibre pur connu
    assert near < only_first                                     # plus d'équilibres connus -> pénalité plus faible
    masked = mask.clone(); masked[0, 1:] = False
    assert nearest_equilibrium_kl(_t(eqs[1][0])[None], _t(eqs[1][1])[None], ex, ey, masked).item() > 1.0   # équilibre masqué ignoré


def _batch(name, complete=True):
    A, B, eqs = _game(name)
    ex = _t([e[0] for e in eqs])[None]; ey = _t([e[1] for e in eqs])[None]
    return dict(A=A, B=B, eq_x=ex, eq_y=ey, eq_mask=torch.ones(1, len(eqs), dtype=torch.bool),
                complete=torch.tensor([complete])), eqs


def test_compute_loss_modes_and_incomplete_games_get_no_supervised_term():
    b, eqs = _batch("battle_of_sexes")
    x, y = _t([0.5, 0.5])[None], _t([0.5, 0.5])[None]
    l_gap, c1 = compute_loss("gap", b, x, y, 0.01)
    l_sup, c2 = compute_loss("gap_sup", b, x, y, 0.01, lambda_sup=0.5)
    assert c2["sup_kl"] > 0 and l_sup > l_gap and "sup_kl" not in c1
    b2, _ = _batch("battle_of_sexes", complete=False)
    l_inc, c3 = compute_loss("gap_sup", b2, x, y, 0.01, lambda_sup=0.5)
    assert c3["sup_kl"] == 0.0 and abs(float(l_inc) - float(l_gap)) < 1e-12
    with pytest.raises(ValueError):
        compute_loss("inconnue", b, x, y, 0.01)


def test_value_loss_of_the_thesis_can_be_zero_for_a_non_equilibrium():
    """Contre-exemple : le profil (ligne 1, colonnes 50/50) a les mêmes gains (0, 0) que l'équilibre de
    Matching Pennies, donc une perte sur les VALEURS est nulle, alors que J2 peut gagner 1 en déviant."""
    b, _ = _batch("matching_pennies")
    x, y = _t([1., 0])[None], _t([0.5, 0.5])[None]
    assert float(value_loss(b["A"], b["B"], x, y, b["eq_x"], b["eq_y"])) < 1e-12
    assert exact_gap(b["A"], b["B"], x, y).item() > 0.99


def test_gradients_flow_and_are_finite():
    b, _ = _batch("tp_example_3x3")
    for k in ("A", "B", "eq_x", "eq_y"):
        b[k] = b[k].float()
    logits = torch.zeros(1, 3, requires_grad=True); logits2 = torch.zeros(1, 3, requires_grad=True)
    for mode in ("gap", "gap_sup", "value"):
        loss, _ = compute_loss(mode, b, torch.softmax(logits, -1), torch.softmax(logits2, -1), 0.05)
        loss.backward()
        assert torch.isfinite(logits.grad).all() and torch.isfinite(logits2.grad).all()
