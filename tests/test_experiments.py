import numpy as np
import pandas as pd
import pytest
torch = pytest.importorskip("torch")
from nashlab.evaluation.experiments import bootstrap_ci, seed_table, evaluate_per_game
from nashlab.models import build_model


def test_bootstrap_ci_contains_the_mean_and_shrinks_with_more_data():
    rng = np.random.default_rng(0)
    small, large = rng.normal(1.0, 1.0, 30), rng.normal(1.0, 1.0, 3000)
    lo, hi = bootstrap_ci(small)
    assert lo < small.mean() < hi
    lo2, hi2 = bootstrap_ci(large)
    assert (hi2 - lo2) < (hi - lo)


def test_seed_table_mean_and_std_over_seeds():
    rows = []
    for seed, g in ((1, 0.1), (2, 0.3)):
        for v in (g, g, g):
            rows.append(dict(label="M", seed=seed, tier="t", gap=v, uniform_gap=1.0, polish_ok=1.0, tv_closest=0.0))
    t = seed_table(pd.DataFrame(rows), ["tier"])
    assert t.loc[0, "gap_mean"] == pytest.approx(0.2) and t.loc[0, "gap_mean_std"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
    assert t.loc[0, "n_seeds"] == 2 and t.loc[0, "rel_gap"] == pytest.approx(0.2)


def test_evaluate_per_game_columns_and_polish_statuses(torch_cfg, tiny_data_root):
    model = build_model("equi", torch_cfg["model"]["equi"])
    df = evaluate_per_game(model, "M", 0, tiny_data_root, torch_cfg, tiers=("seen:test",), do_polish=True)
    assert len(df) > 0 and set(df["tier"]) == {"seen"}
    assert {"gap", "tv_closest", "polish_ok", "uniform_gap", "dist", "size"} <= set(df.columns)
    assert df["gap"].between(0, 1).all() and df["polish_ok"].isin([0.0, 1.0]).all()
    nop = evaluate_per_game(model, "M", 0, tiny_data_root, torch_cfg, tiers=("seen:test",), do_polish=False)
    assert nop["polish_ok"].isna().all()
