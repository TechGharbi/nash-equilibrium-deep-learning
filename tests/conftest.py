import copy
import pytest
from nashlab.config import load_config


@pytest.fixture(scope="session")
def torch_cfg():
    """Config réduite pour les tests PyTorch : peu d'époques, petites tailles."""
    cfg = copy.deepcopy(load_config())
    cfg["dataset"]["tiers"]["seen"].update(grid=[2, 3], games_per_cell=40)
    cfg["training"].update(epochs=3, batch_size=32, patience=50, device="cpu")
    cfg["model"]["equi"].update(width=16, trunk_layers=2, branch_layers=1)
    return cfg


@pytest.fixture(scope="session")
def tiny_data_root(torch_cfg, tmp_path_factory):
    from nashlab.data.builder import build_dataset
    root = tmp_path_factory.mktemp("data")
    build_dataset(torch_cfg, root, ["seen"], max_seconds=300, log=lambda *_: None)
    return root
