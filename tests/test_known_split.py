from nashlab.data.builder import known_split_code
from nashlab.data.splits import TRAIN, VAL, TEST

KS = {"train_names": ["prisoners_dilemma", "stag_hunt"], "diag_prefix": "diag_coordination_",
      "train_draws": 4, "val_draws": 1, "held_out_sizes": [5]}


def test_known_split_rules():
    assert known_split_code("prisoners_dilemma", 2, 2, KS) == TRAIN
    assert known_split_code("tp_example_3x3", 3, 3, KS) == TEST          # exemple du TP : jamais en train
    assert known_split_code("diag_coordination_3_0", 3, 3, KS) == TRAIN
    assert known_split_code("diag_coordination_3_4", 3, 3, KS) == VAL
    assert known_split_code("diag_coordination_3_5", 3, 3, KS) == TEST
    assert known_split_code("diag_coordination_5_0", 5, 5, KS) == TEST   # taille 5 tenue à l'écart