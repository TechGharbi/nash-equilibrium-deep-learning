import math
from pathlib import Path
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from nashlab.app import plots, service
from nashlab.core.equilibrium import check_profile

ROOT = Path(__file__).resolve().parents[1]
CKPTS = service.find_checkpoints(ROOT / "runs")
needs_ckpt = pytest.mark.skipif(not CKPTS, reason="aucun checkpoint dans runs/")


def test_parse_matrix_accepts_separators_and_fractions():
    assert np.array_equal(service.parse_matrix("1 2\n3 4"), [[1, 2], [3, 4]])
    assert np.array_equal(service.parse_matrix("1,2;3,4"), [[1, 2], [3, 4]])
    assert np.allclose(service.parse_matrix("1/2 -3/4\n0.5 2"), [[0.5, -0.75], [0.5, 2]])


@pytest.mark.parametrize("bad", ["", "   ", "1 2\n3", "a b", "1/0 2", "1 nan", "1 inf"])
def test_parse_matrix_rejects_invalid_input_with_value_error(bad):
    with pytest.raises(ValueError):
        service.parse_matrix(bad)


def test_parse_pairs_text_homework_format_and_validation():
    A, B = service.parse_pairs_text((ROOT / "examples" / "jeu_exemple.txt").read_text(encoding="utf-8"))
    assert A.shape == B.shape == (3, 3) and A[1, 1] == 5 and B[2, 0] == 2
    with pytest.raises(ValueError):
        service.parse_pairs_text("2 2\n1,2 0,0")
    with pytest.raises(ValueError):
        service.validate_game(np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        service.validate_game(np.ones((service.MAX_SIZE + 1, 2)), np.ones((service.MAX_SIZE + 1, 2)))


def test_solver_only_comparison_on_battle_of_sexes():
    A, B = service.preset_games()["battle_of_sexes"]
    cmp = service.compare(A, B)
    assert cmp.nn is None and cmp.polished is None
    assert len(cmp.solver.equilibria) == 3 and cmp.solver.status == service.EXACT and "complète" in cmp.solver.note
    t = cmp.table()
    assert (t["écart_Nash"] < 1e-12).all() and t["contraintes_ok"].all() and (t["temps_ms"].dropna() > 0).all()


def test_large_game_uses_lemke_howson_and_flags_partial_list():
    A, B = service.random_game(12, 12, "uniform", 1)
    res = service.solve_exact(A, B)
    assert res.name == "Lemke-Howson" and "PARTIELLE" in res.note
    assert all(check_profile(A, B, x, y).is_nash for x, y in res.equilibria)


@needs_ckpt
def test_statuses_never_confuse_raw_prediction_with_exact_equilibrium():
    model = service.load_checkpoint(next(iter(CKPTS.values())))
    for name in ("battle_of_sexes", "tp_example_3x3", "chicken"):
        A, B = service.preset_games()[name]
        cmp = service.compare(A, B, model)
        assert cmp.nn.status == service.APPROX
        assert cmp.polished.status in (service.POLISHED, service.FAILED)
        if cmp.polished.status == service.POLISHED:
            x, y = cmp.polished.equilibria[0]
            assert check_profile(A, B, x, y, tol=1e-9).is_nash
        else:
            assert cmp.polished.equilibria == []
        t = cmp.table()
        assert set(t["statut"]) <= {service.EXACT, service.APPROX, service.POLISHED, service.FAILED}


def test_find_checkpoints_lists_main_models_first():
    if not CKPTS:
        pytest.skip("aucun checkpoint")
    assert any(k.startswith("EquiNet+gap_sup") for k in CKPTS)


def test_plots_return_savable_figures(tmp_path):
    A, B = service.preset_games()["rock_paper_scissors"]
    cmp = service.compare(A, B)
    for i, fig in enumerate((plots.heatmaps(A, B), plots.profiles_figure(cmp.profiles(), 3, 3), plots.gaps_figure(cmp.table()))):
        fig.savefig(tmp_path / f"f{i}.png")
        assert (tmp_path / f"f{i}.png").stat().st_size > 1000


def test_streamlit_app_smoke_and_error_handling():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=180).run()
    assert not at.exception
    at.button(key="go").click().run()
    assert not at.exception and len(at.dataframe) >= 1 and len(at.tabs) == 4
    at.radio(key="source").set_value("Saisie manuelle").run()
    at.text_area(key="A_text").set_value("1 2\n3").run()                      # saisie invalide -> message, pas de crash
    assert not at.exception and len(at.error) == 1
    at.text_area(key="A_text").set_value("3 0\n0 1").run(); at.text_area(key="B_text").set_value("2 0\n0 3").run()
    at.button(key="go").click().run()
    assert not at.exception and len(at.error) == 0
