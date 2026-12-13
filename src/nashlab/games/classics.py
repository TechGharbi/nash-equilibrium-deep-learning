"""Jeux classiques dont les équilibres sont connus (vérifiables à la main)."""
import itertools
import numpy as np


def _eq(x, y):
    return np.array(x, float), np.array(y, float)


def classic_games():
    """Retourne {nom: (A, B, [équilibres connus (x, y)])}. Liste vide = non listés ici."""
    g = {}
    g["matching_pennies"] = (np.array([[1., -1], [-1, 1]]), np.array([[-1., 1], [1, -1]]),
                             [_eq([.5, .5], [.5, .5])])
    g["prisoners_dilemma"] = (np.array([[-1., -3], [0, -2]]), np.array([[-1., 0], [-3, -2]]),
                              [_eq([0, 1], [0, 1])])
    g["battle_of_sexes"] = (np.array([[2., 0], [0, 1]]), np.array([[1., 0], [0, 2]]),
                            [_eq([1, 0], [1, 0]), _eq([0, 1], [0, 1]), _eq([2 / 3, 1 / 3], [1 / 3, 2 / 3])])
    g["chicken"] = (np.array([[6., 2], [7, 0]]), np.array([[6., 7], [2, 0]]),
                    [_eq([1, 0], [0, 1]), _eq([0, 1], [1, 0]), _eq([2 / 3, 1 / 3], [2 / 3, 1 / 3])])
    g["rock_paper_scissors"] = (np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]]),
                                np.array([[0., 1, -1], [-1, 0, 1], [1, -1, 0]]),
                                [_eq([1 / 3] * 3, [1 / 3] * 3)])
    coord = []
    for r in range(1, 4):
        for S in itertools.combinations(range(3), r):
            v = np.zeros(3); v[list(S)] = 1.0 / len(S)
            coord.append((v.copy(), v.copy()))
    g["coordination_3"] = (np.eye(3), np.eye(3), coord)               # 2^3 - 1 = 7 équilibres
    g["tp_example_3x3"] = (np.array([[1., 0, 0], [0, 5, 1], [0, 1, 2]]),
                           np.array([[1., 2, 4], [2, 0, 6], [2, 1, 1]]),
                           [_eq([.25, 0, .75], [2 / 3, 0, 1 / 3])])    # exemple du sujet de TP
    g["von_stengel_3x2"] = (np.array([[3., 3], [2, 5], [0, 6]]), np.array([[3., 2], [2, 6], [3, 1]]), [])
    return g
