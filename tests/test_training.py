import json
import numpy as np
import pandas as pd
import pytest
torch = pytest.importorskip("torch")
from nashlab.core.equilibrium import nash_gap
from nashlab.data.storage import load_shard
from nashlab.data.torch_loader import BucketedDataset
from nashlab.evaluation.metrics import (batch_gaps, tv_closest, predict_game, evaluate_shard, summarize,
                                        uniform_baseline_gap)
from nashlab.data.batching import normalize_batch
from nashlab.training.checkpoint import load_model
from nashlab.training.losses import exact_gap
from nashlab.training.trainer import train, tau_schedule


def test_tau_schedule_endpoints_and_monotonicity():
    assert tau_schedule(0, 10, 0.05, 0.005) == pytest.approx(0.05)
    assert tau_schedule(9, 10, 0.05, 0.005) == pytest.approx(0.005)
    vals = [tau_schedule(e, 10, 0.05, 0.005) for e in range(10)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_bucketed_dataset_batches_have_consistent_sizes_and_valid_augmented_equilibria(tiny_data_root):
    ds = BucketedDataset(tiny_data_root, "seen", "train")
    assert set(ds.buckets) == {(2, 2), (2, 3), (3, 2), (3, 3)}
    n = 0
    for (m, k), b in ds.batches(32, np.random.default_rng(0), augment=True):
        assert b["A"].shape[1:] == (m, k) and b["eq_x"].shape[2] == m and b["eq_y"].shape[2] == k
        assert 0 <= float(b["A"].min()) and float(b["A"].max()) <= 1
        n += len(b["A"])
        for i in range(len(b["A"])):
            for e in torch.nonzero(b["eq_mask"][i]).flatten():
                g = exact_gap(b["A"][i:i + 1], b["B"][i:i + 1], b["eq_x"][i:i + 1, e], b["eq_y"][i:i + 1, e])
                assert g.item() < 1e-4                             # float32
    assert n == len(ds)


@pytest.mark.parametrize("loss_mode", ["gap", "gap_sup", "value"])
def test_train_smoke_all_losses_and_files(torch_cfg, tiny_data_root, tmp_path, loss_mode):
    hist, status = train(torch_cfg, tiny_data_root, tmp_path / loss_mode, "equi", loss_mode, log=lambda *_: None)
    assert status == "complete" and len(hist) == 3
    assert np.isfinite(hist[["train_loss", "train_gap", "val_gap"]].to_numpy()).all()
    for f in ("log.csv", "best.pt", "last.pt", "config.json"):
        assert (tmp_path / loss_mode / f).exists()
    assert json.loads((tmp_path / loss_mode / "config.json").read_text())["loss"] == loss_mode


def test_bicnn_trains_too(torch_cfg, tiny_data_root, tmp_path):
    hist, _ = train(torch_cfg, tiny_data_root, tmp_path / "b", "bicnn", "gap", log=lambda *_: None, overrides={"epochs": 2})
    assert len(hist) == 2 and np.isfinite(hist["val_gap"]).all()


def test_training_is_deterministic_for_a_given_seed(torch_cfg, tiny_data_root, tmp_path):
    h1, _ = train(torch_cfg, tiny_data_root, tmp_path / "r1", "equi", "gap_sup", log=lambda *_: None)
    h2, _ = train(torch_cfg, tiny_data_root, tmp_path / "r2", "equi", "gap_sup", log=lambda *_: None)
    assert np.allclose(h1["val_gap"], h2["val_gap"], atol=1e-9) and np.allclose(h1["train_loss"], h2["train_loss"], atol=1e-9)


def test_resume_continues_the_epoch_counter(torch_cfg, tiny_data_root, tmp_path):
    train(torch_cfg, tiny_data_root, tmp_path / "res", "equi", "gap", log=lambda *_: None, overrides={"epochs": 2})
    h, status = train(torch_cfg, tiny_data_root, tmp_path / "res", "equi", "gap", log=lambda *_: None, overrides={"epochs": 4})
    assert status == "complete" and list(h["epoch"]) == [1, 2, 3, 4]
    assert list(pd.read_csv(tmp_path / "res" / "log.csv")["epoch"]) == [1, 2, 3, 4]


def test_time_budget_stops_cleanly(torch_cfg, tiny_data_root, tmp_path):
    h, status = train(torch_cfg, tiny_data_root, tmp_path / "t", "equi", "gap", max_seconds=0.0, log=lambda *_: None)
    assert status == "partial" and len(h) == 0


def test_training_reduces_the_nash_gap_below_the_uniform_baseline(torch_cfg, tiny_data_root, tmp_path):
    h, _ = train(torch_cfg, tiny_data_root, tmp_path / "learn", "equi", "gap_sup", log=lambda *_: None, overrides={"epochs": 12})
    assert h["train_gap"].iloc[-1] < h["train_gap"].iloc[0]
    model, _ = load_model(tmp_path / "learn" / "best.pt")
    shard = load_shard(tiny_data_root, "seen", 3, 3, split="val")
    assert evaluate_shard(model, shard)["gap"].mean() < uniform_baseline_gap(shard).mean()


def test_checkpoint_roundtrip_gives_identical_predictions(torch_cfg, tiny_data_root, tmp_path):
    train(torch_cfg, tiny_data_root, tmp_path / "c", "equi", "gap", log=lambda *_: None, overrides={"epochs": 1})
    m1, _ = load_model(tmp_path / "c" / "last.pt"); m2, _ = load_model(tmp_path / "c" / "last.pt")
    A = np.random.default_rng(0).random((3, 4)); B = np.random.default_rng(1).random((3, 4))
    x1, y1 = predict_game(m1, A, B); x2, y2 = predict_game(m2, A, B)
    assert np.array_equal(x1, x2) and abs(x1.sum() - 1) < 1e-12 and abs(y1.sum() - 1) < 1e-12 and x1.shape == (3,) and y1.shape == (4,)


def test_metrics_agree_with_core_functions(tiny_data_root):
    d = load_shard(tiny_data_root, "seen", 3, 3, split="test")
    An, Bn = normalize_batch(d["A"], d["B"])
    x, y = d["eq_x"][:, 0], d["eq_y"][:, 0]
    assert np.allclose(batch_gaps(An, Bn, x, y), 0, atol=1e-9)           # équilibres stockés : écart nul
    assert np.allclose(tv_closest(x, y, d["eq_x"], d["eq_y"], d["eq_mask"]), 0, atol=1e-12)
    rng = np.random.default_rng(0)
    xr, yr = rng.dirichlet(np.ones(3), len(An)), rng.dirichlet(np.ones(3), len(An))
    ref = [nash_gap(d["A"][i], d["B"][i], xr[i], yr[i], normalized=True) for i in range(len(An))]
    assert np.allclose(batch_gaps(An, Bn, xr, yr), ref, atol=1e-9)
    s = summarize(dict(gap=np.array([0., 0.02, 0.2]), tv_closest=np.array([0., 0.1, 0.5]), complete=np.array([True, True, False])))
    assert s["gap_max"] == 0.2 and s["frac_gap<0.01"] == pytest.approx(1 / 3) and s["tv_closest_mean(complete)"] == pytest.approx(0.05)
