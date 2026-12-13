import numpy as np
import pytest
torch = pytest.importorskip("torch")
from nashlab.config import load_config
from nashlab.models import build_model, count_parameters

CFG = load_config()["model"]
SIZES = [(1, 1), (2, 2), (3, 7), (15, 12)]


@pytest.mark.parametrize("name", ["bicnn", "equi"])
@pytest.mark.parametrize("m,n", SIZES)
def test_variable_size_output_shapes_and_simplex(name, m, n):
    model = build_model(name, CFG[name]).eval()
    A, B = torch.rand(3, m, n), torch.rand(3, m, n)
    lx, ly = model(A, B)
    assert lx.shape == (3, m) and ly.shape == (3, n)
    x, y = model.probabilities(A, B)
    assert torch.allclose(x.sum(-1), torch.ones(3), atol=1e-6) and torch.allclose(y.sum(-1), torch.ones(3), atol=1e-6)
    assert (x >= 0).all() and (y >= 0).all()


def test_parameter_count_does_not_depend_on_game_size():
    for name in ("bicnn", "equi"):
        model = build_model(name, CFG[name])
        n0 = count_parameters(model)
        model(torch.rand(2, 3, 4), torch.rand(2, 3, 4)); model(torch.rand(2, 9, 6), torch.rand(2, 9, 6))
        assert count_parameters(model) == n0


def test_equinet_is_equivariant_to_strategy_permutations():
    torch.manual_seed(0)
    model = build_model("equi", CFG["equi"]).eval()
    A, B = torch.rand(5, 6, 4), torch.rand(5, 6, 4)
    p, q = torch.randperm(6), torch.randperm(4)
    lx, ly = model(A, B)
    lx2, ly2 = model(A[:, p][:, :, q], B[:, p][:, :, q])
    assert torch.allclose(lx2, lx[:, p], atol=1e-5) and torch.allclose(ly2, ly[:, q], atol=1e-5)


def test_bicnn_architecture_matches_thesis_table_3_1():
    model = build_model("bicnn", CFG["bicnn"])
    convs = lambda seq: [l[0] for l in seq]
    assert [c.out_channels for c in convs(model.shared)] == [8, 16, 32, 64]
    assert [c.out_channels for c in convs(model.branch1)] == [32, 16, 16, 8]
    assert [c.out_channels for c in convs(model.branch2)] == [32, 16, 16, 8]
    assert all(c.kernel_size == (3, 3) and c.padding == (1, 1) for c in convs(model.shared))
    assert model.shared[0][0].in_channels == 2 and model.branch1[0][0].in_channels == 64
    assert all(isinstance(l[1], torch.nn.BatchNorm2d) and isinstance(l[2], torch.nn.LeakyReLU) for l in model.shared)


def test_unknown_model_and_bad_pooling():
    with pytest.raises(ValueError):
        build_model("inconnu", {})
    with pytest.raises(ValueError):
        build_model("bicnn", {**CFG["bicnn"], "pooling": "x"})
