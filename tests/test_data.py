import copy
import numpy as np
import pytest
from helpers import contains
from nashlab.config import load_config
from nashlab.core.equilibrium import check_profile, nash_gap
from nashlab.data.batching import iter_batches, normalize_batch, permute_batch
from nashlab.data.builder import build_dataset, build_shard, build_known, distribution_table
from nashlab.data.labeling import label_game, lh_label_subset, LH, SUPPORT_ENUM
from nashlab.data.quality import validate_dataset
from nashlab.data.splits import stratified_split, fingerprint
from nashlab.data.storage import load_shard, list_sizes, save_shard
from nashlab.games.generator import generate_game
from nashlab.games.known import diag_coordination, cyclic_zero_sum, stag_hunt
from nashlab.solvers import support_enumeration


@pytest.fixture
def tiny_cfg():
    cfg = copy.deepcopy(load_config())
    t = cfg["dataset"]["tiers"]
    t["seen"].update(grid=[2, 3], games_per_cell=20)
    t["unseen_interp"].update(list=[[5, 5]], games_per_cell=3)
    t["unseen_dist"].update(grid=[2], games_per_cell=5)
    for k in ("unseen_extrap", "unseen_large"):
        t[k].update(list=[[8, 8]] if k == "unseen_extrap" else [[24, 24]], games_per_cell=2)
    return cfg


# ---------------------------------------------------------------- jeux connus
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_diag_coordination_analytic_equilibria_are_exact_and_complete(n):
    A, B, eqs = diag_coordination(np.random.default_rng(n).uniform(1, 10, n))
    assert len(eqs) == 2 ** n - 1
    assert all(check_profile(A, B, x, y, 1e-12).is_nash for x, y in eqs)
    found = support_enumeration(A, B, method="direct").equilibria
    assert len(found) == len(eqs) and all(contains(found, x, y) for x, y in eqs)


def test_stag_hunt_and_cyclic_zero_sum():
    A, B, eqs = stag_hunt()
    assert all(check_profile(A, B, x, y, 1e-12).is_nash for x, y in eqs) and len(support_enumeration(A, B).equilibria) == 3
    for n in (3, 5):
        A, B, eqs = cyclic_zero_sum(n)
        found = support_enumeration(A, B).equilibria
        assert len(found) == 1 and contains(found, *eqs[0])
    with pytest.raises(ValueError):
        cyclic_zero_sum(4)


# ---------------------------------------------------------------- étiquetage
def test_label_game_small_is_complete_and_enumerated(tiny_cfg):
    A, B = generate_game(4, 4, "uniform", seed=1)
    lab = label_game(A, B, tiny_cfg["dataset"])
    assert lab.complete and not lab.degenerate and lab.provenance == SUPPORT_ENUM and len(lab.equilibria) % 2 == 1


def test_label_game_degenerate_is_flagged_incomplete(tiny_cfg):
    lab = label_game(np.zeros((3, 3)), np.zeros((3, 3)), tiny_cfg["dataset"])
    assert lab.degenerate and not lab.complete and len(lab.equilibria) >= 1


def test_label_game_large_uses_lemke_howson_and_is_incomplete(tiny_cfg):
    A, B = generate_game(20, 20, "uniform", seed=2)
    lab = label_game(A, B, tiny_cfg["dataset"])
    assert lab.provenance == LH and not lab.complete
    assert all(check_profile(A, B, e.x, e.y).is_nash for e in lab.equilibria)
    assert lh_label_subset(8, 8, 4) == list(range(16)) and len(lh_label_subset(30, 30, 4)) == 4


# ---------------------------------------------------------------- découpage
def test_stratified_split_proportions_and_coverage():
    cells = np.repeat([0, 1, 2, 3], 250)
    sp = stratified_split(cells, {"train": .8, "val": .1, "test": .1}, np.random.default_rng(0))
    for c in range(4):
        s = sp[cells == c]
        assert (s == 1).sum() == 25 and (s == 2).sum() == 25 and (s == 0).sum() == 200
    assert set(np.unique(sp)) == {0, 1, 2}


def test_fingerprint_invariant_to_positive_affine_transform():
    A, B = generate_game(3, 3, "uniform", seed=4)
    assert fingerprint(A, B) == fingerprint(2.5 * A + 7, 0.1 * B - 3)
    assert fingerprint(A, B) != fingerprint(B, A)


# ---------------------------------------------------------------- construction + stockage
def test_build_shard_is_deterministic_and_seed_sensitive(tiny_cfg):
    a1, _ = build_shard(tiny_cfg, "seen", 3, 3)
    a2, _ = build_shard(tiny_cfg, "seen", 3, 3)
    assert all(np.array_equal(a1[k], a2[k]) for k in a1)
    cfg2 = copy.deepcopy(tiny_cfg); cfg2["seed"] += 1
    assert not np.array_equal(a1["A"], build_shard(cfg2, "seen", 3, 3)[0]["A"])


def test_shard_layout_split_and_roundtrip(tiny_cfg, tmp_path):
    arrays, removed = build_shard(tiny_cfg, "seen", 2, 3)
    assert arrays["A"].shape == (80, 2, 3) and arrays["eq_x"].shape[2] == 2 and arrays["eq_y"].shape[2] == 3
    assert removed == 0 and set(np.unique(arrays["split"])) == {0, 1, 2}
    save_shard(tmp_path, "seen", 2, 3, arrays)
    back = load_shard(tmp_path, "seen", 2, 3)
    assert all(np.array_equal(arrays[k], back[k]) for k in arrays)
    tr = load_shard(tmp_path, "seen", 2, 3, split="train")
    assert len(tr["A"]) == (arrays["split"] == 0).sum()


def test_duplicates_are_removed_before_splitting(tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["dataset"]["unseen_distributions"] = [{"tag": "integer", "name": "integer", "params": {"low": 0, "high": 0}}] * 5
    arrays, removed = build_shard(cfg, "unseen_dist", 2, 2)
    assert len(arrays["A"]) == 1 and removed == 24         # 5 distributions x 5 jeux constants identiques


def test_unseen_tiers_are_test_only_and_use_the_right_distributions(tiny_cfg):
    table = [t["tag"] for t in distribution_table(tiny_cfg)]
    a, _ = build_shard(tiny_cfg, "unseen_dist", 2, 2)
    assert set(a["split"]) == {2} and {table[j] for j in a["dist_id"]} <= {"zero_sum", "coordination", "integer", "covariant_neg", "covariant_pos"}
    s, _ = build_shard(tiny_cfg, "seen", 2, 2)
    assert {table[j] for j in s["dist_id"]} <= {"uniform", "normal", "poisson", "covariant"}


def test_build_dataset_is_resumable_and_passes_quality_checks(tiny_cfg, tmp_path):
    log = []
    r1 = build_dataset(tiny_cfg, tmp_path, ["seen", "known"], max_seconds=0.0, log=log.append)   # budget nul -> rien
    assert r1["status"] == "partial" and list_sizes(tmp_path, "seen") == []
    r2 = build_dataset(tiny_cfg, tmp_path, list(tiny_cfg["dataset"]["tiers"]), max_seconds=200, log=log.append)
    assert r2["status"] == "complete" and (2, 2) in list_sizes(tmp_path, "seen") and (5, 5) in list_sizes(tmp_path, "unseen_interp")
    r3 = build_dataset(tiny_cfg, tmp_path, ["seen"], log=log.append)                            # rien à refaire
    assert r3["status"] == "complete"
    df, ok = validate_dataset(tmp_path, tiny_cfg)
    assert ok, df.to_string()
    assert set(df["tier"]) == set(tiny_cfg["dataset"]["tiers"])


def test_quality_check_detects_corrupted_equilibrium(tiny_cfg, tmp_path):
    arrays, _ = build_shard(tiny_cfg, "seen", 3, 3)
    arrays["eq_x"][0, 0] = np.array([1 / 3, 1 / 3, 1 / 3]) if not np.allclose(arrays["eq_x"][0, 0], 1 / 3) else np.array([1., 0, 0])
    save_shard(tmp_path, "seen", 3, 3, arrays)
    df, ok = validate_dataset(tmp_path, tiny_cfg, ["seen"])
    assert not ok and df.loc[0, "bad_equilibria"] >= 1


# ---------------------------------------------------------------- lots / augmentation
def test_normalize_batch_range():
    A, B = generate_game(4, 5, "poisson", seed=1)
    An, Bn = normalize_batch(A[None], B[None])
    assert An.min() == 0 and An.max() == 1 and Bn.min() == 0 and Bn.max() == 1
    z = normalize_batch(np.ones((1, 2, 2)), np.ones((1, 2, 2)))               # matrice constante : pas de NaN
    assert np.isfinite(z[0]).all()


def test_permutation_augmentation_preserves_equilibria(tiny_cfg, tmp_path):
    arrays, _ = build_shard(tiny_cfg, "seen", 3, 4)
    batches = list(iter_batches(arrays, 80, np.random.default_rng(0), augment=True, normalize=False))
    b = batches[0]
    assert len(b["A"]) == 80
    for i in range(0, 80, 7):
        for k in np.flatnonzero(b["eq_mask"][i]):
            assert nash_gap(b["A"][i], b["B"][i], b["eq_x"][i, k], b["eq_y"][i, k], normalized=True) < 1e-9
    assert not np.array_equal(permute_batch(arrays, np.random.default_rng(1))["A"], arrays["A"])


def test_build_known_matches_numerical_enumeration(tiny_cfg):
    shards = build_known(tiny_cfg)
    assert (2, 2) in shards and (6, 6) in shards
    for (m, n), d in shards.items():
        assert set(d["split"]) <= {0, 1, 2}
        for i in range(len(d["A"])):
            res = support_enumeration(d["A"][i], d["B"][i], method="direct").equilibria
            assert len(res) == d["n_eq"][i]
