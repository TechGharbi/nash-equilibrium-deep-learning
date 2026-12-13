import numpy as np
import pytest
from nashlab.games.generator import generate_game, generate_batch, DISTRIBUTIONS


@pytest.mark.parametrize("dist", sorted(DISTRIBUTIONS))
def test_shape_and_reproducibility(dist):
    A1, B1 = generate_game(4, 7, dist, seed=5)
    A2, B2 = generate_game(4, 7, dist, seed=5)
    assert A1.shape == B1.shape == (4, 7)
    assert np.array_equal(A1, A2) and np.array_equal(B1, B2)
    assert not np.array_equal(A1, generate_game(4, 7, dist, seed=6)[0])


def test_structured_families():
    A, B = generate_game(5, 5, "zero_sum", seed=1)
    assert np.allclose(B, -A)
    A, B = generate_game(5, 5, "coordination", seed=1)
    assert np.allclose(A, B)
    A, B = generate_game(200, 200, "covariant", seed=1, params={"rho": 0.8})
    assert abs(np.corrcoef(A.ravel(), B.ravel())[0, 1] - 0.8) < 0.03


def test_distribution_parameters():
    A, _ = generate_game(300, 300, "uniform", seed=2, params={"low": 10, "high": 90})
    assert 10 <= A.min() and A.max() <= 90
    A, _ = generate_game(300, 300, "poisson", seed=2)
    assert np.all(A == np.round(A)) and abs(A.mean() - 50) < 1


def test_batch_and_errors():
    games = generate_batch(6, 3, 4, "normal", seed=9)
    assert len(games) == 6 and all(a.shape == (3, 4) for a, _ in games)
    assert not np.array_equal(games[0][0], games[1][0])
    with pytest.raises(ValueError):
        generate_game(3, 3, "inconnue")
    with pytest.raises(ValueError):
        generate_game(0, 3)
