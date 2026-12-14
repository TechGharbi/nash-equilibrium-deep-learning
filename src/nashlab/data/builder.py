"""Construction des shards du dataset (reproductible, résumable).

Chaque jeu a une graine propre : SeedSequence(seed, spawn_key=(palier, m, n, id_distribution, k)),
donc régénérable à l'identique. Les doublons (même jeu normalisé) sont supprimés AVANT le découpage
Training/Validation/Testing, ce qui exclut toute fuite entre ensembles.
"""
import itertools
import time
import numpy as np

from ..core.equilibrium import make_equilibrium
from ..games.generator import generate_game
from ..games.known import known_games
from ..solvers import support_enumeration
from .labeling import label_game, is_degenerate, sort_equilibria, PROVENANCE, SUPPORT_ENUM, ANALYTIC
from .splits import fingerprint, stratified_split, TEST, TRAIN, VAL
from .storage import save_shard, shard_path, write_manifest, read_manifest

TIER_IDS = {"seen": 0, "unseen_interp": 1, "unseen_extrap": 2, "unseen_large": 3, "unseen_dist": 4, "known": 5}


def distribution_table(cfg):
    """Liste ordonnée des distributions ; l'indice = dist_id stocké dans les shards."""
    ds = cfg["dataset"]
    table = [{"tag": n, "name": n, "params": None} for n in ds["train_distributions"]]
    table += [{"tag": d["tag"], "name": d["name"], "params": d.get("params")} for d in ds["unseen_distributions"]]
    table.append({"tag": "known", "name": "known", "params": None})
    return table


def tier_sizes(spec):
    if "grid" in spec:
        return [(m, n) for m in spec["grid"] for n in spec["grid"]]
    return [tuple(s) for s in spec.get("list", [])]


def _dist_ids(spec, table, cfg):
    n_train = len(cfg["dataset"]["train_distributions"])
    n_unseen = len(cfg["dataset"]["unseen_distributions"])
    return list(range(n_train)) if spec["distributions"] == "train" else list(range(n_train, n_train + n_unseen))


def _assemble(records, m, n, split):
    N = len(records)
    K = max(1, max(len(r["eqs"]) for r in records))
    eq_x, eq_y = np.zeros((N, K, m)), np.zeros((N, K, n))
    mask = np.zeros((N, K), dtype=bool)
    for i, r in enumerate(records):
        for k, (x, y) in enumerate(r["eqs"]):
            eq_x[i, k], eq_y[i, k], mask[i, k] = x, y, True
    return dict(
        A=np.stack([r["A"] for r in records]), B=np.stack([r["B"] for r in records]),
        dist_id=np.array([r["dist_id"] for r in records], dtype=np.int16),
        cell_idx=np.array([r["cell"] for r in records], dtype=np.int32),
        split=np.asarray(split, dtype=np.int8),
        n_eq=mask.sum(axis=1).astype(np.int16),
        complete=np.array([r["complete"] for r in records]), degenerate=np.array([r["degenerate"] for r in records]),
        provenance=np.array([r["prov"] for r in records], dtype=np.int8),
        gap_max=np.array([r["gap"] for r in records]),
        name=np.array([r.get("name", "") for r in records]),
        eq_x=eq_x, eq_y=eq_y, eq_mask=mask)


def _record(A, B, lab, dist_id, cell, name=""):
    return dict(A=A, B=B, dist_id=dist_id, cell=cell, name=name, complete=lab.complete,
                degenerate=lab.degenerate, prov=lab.provenance,
                gap=max(e.gap for e in lab.equilibria), eqs=[(e.x, e.y) for e in lab.equilibria])


def build_shard(cfg, tier, m, n):
    """Construit le shard (tier, m, n). Retourne (arrays, nb_doublons_supprimés)."""
    spec, table = cfg["dataset"]["tiers"][tier], distribution_table(cfg)
    records, seen, removed = [], set(), 0
    for did in _dist_ids(spec, table, cfg):
        for k in range(spec["games_per_cell"]):
            ss = np.random.SeedSequence(cfg["seed"], spawn_key=(TIER_IDS[tier], m, n, did, k))
            A, B = generate_game(m, n, table[did]["name"], np.random.default_rng(ss), table[did]["params"])
            fp = fingerprint(A, B)
            if fp in seen:
                removed += 1
                continue
            seen.add(fp)
            records.append(_record(A, B, label_game(A, B, cfg["dataset"]), did, k))
    cells = [r["dist_id"] for r in records]
    if spec["splits"] == "stratified":
        rng = np.random.default_rng(np.random.SeedSequence(cfg["seed"], spawn_key=(999, TIER_IDS[tier], m, n)))
        split = stratified_split(cells, cfg["dataset"]["fractions"], rng)
    else:
        split = np.full(len(records), TEST)
    return _assemble(records, m, n, split), removed


def known_split_code(name, m, n, ks):
    """Code de split (TRAIN/VAL/TEST) d'un jeu connu, selon cfg['dataset']['known_split'].
    Règle déterministe : les tailles tenues à l'écart et les classiques de démonstration restent en TEST."""
    if m in ks["held_out_sizes"] or n in ks["held_out_sizes"]:
        return TEST
    if name in ks["train_names"]:
        return TRAIN
    if name.startswith(ks["diag_prefix"]):
        k = int(name.rsplit("_", 1)[1])
        if k < ks["train_draws"]:
            return TRAIN
        if k < ks["train_draws"] + ks["val_draws"]:
            return VAL
    return TEST


def build_known(cfg):
    """Shards du palier 'known' (équilibres analytiques), un par taille. Retourne {(m,n): arrays}.
    Une partie des jeux connus va en train/val (exigence du sujet), le reste en test."""
    table = distribution_table(cfg)
    did = [t["tag"] for t in table].index("known")
    ks = cfg["dataset"]["known_split"]
    rng = np.random.default_rng(np.random.SeedSequence(cfg["seed"], spawn_key=(TIER_IDS["known"],)))
    by_size = {}
    for item in known_games(rng):
        A, B = item["A"], item["B"]
        if item["source"] == "analytic":
            eqs = [make_equilibrium(A, B, x, y) for x, y in item["equilibria"]]
            prov = ANALYTIC
        else:
            eqs, prov = support_enumeration(A, B, method="direct").equilibria, SUPPORT_ENUM
        eqs = sort_equilibria(eqs)[: cfg["dataset"]["max_equilibria"]]
        lab = type("L", (), dict(equilibria=eqs, complete=True, degenerate=is_degenerate(A, B, eqs), provenance=prov))
        by_size.setdefault(A.shape, []).append((A, B, lab, item["name"]))
    out = {}
    for (m, n), items in by_size.items():
        recs = [_record(A, B, lab, did, i, name) for i, (A, B, lab, name) in enumerate(items)]
        split = [known_split_code(name, m, n, ks) for (_, _, _, name) in items]
        out[(m, n)] = _assemble(recs, m, n, split)
    return out


def _update_manifest(cfg, root, entries):
    try:
        man = read_manifest(root)
    except FileNotFoundError:
        man = {"shards": {}}
    man.update(seed=cfg["seed"], distributions=distribution_table(cfg), provenance=list(PROVENANCE),
               split_names=["train", "val", "test"], fractions=cfg["dataset"]["fractions"])
    man["shards"].update(entries)
    write_manifest(root, man)


def build_dataset(cfg, root, tiers, max_seconds=240.0, log=print):
    """Construit les shards manquants ; s'arrête proprement après `max_seconds` (relancer pour continuer)."""
    t0, entries, status = time.time(), {}, "complete"
    for tier in tiers:
        spec = cfg["dataset"]["tiers"][tier]
        if time.time() - t0 >= max_seconds:
            status = "partial"; break
        if tier == "known":
            t = time.time()
            for (m, n), arrays in build_known(cfg).items():
                save_shard(root, tier, m, n, arrays)
                entries[f"known/{m}x{n}"] = {"games": len(arrays["A"]), "removed_duplicates": 0}
            log(f"  known : {sum(v['games'] for v in entries.values())} jeux ({time.time() - t:.1f}s)")
            continue
        for (m, n) in tier_sizes(spec):
            if shard_path(root, tier, m, n).exists():
                continue
            if time.time() - t0 >= max_seconds:
                status = "partial"; break
            t = time.time()
            arrays, removed = build_shard(cfg, tier, m, n)
            save_shard(root, tier, m, n, arrays)
            entries[f"{tier}/{m}x{n}"] = {"games": len(arrays["A"]), "removed_duplicates": removed}
            log(f"  {tier} {m}x{n} : {len(arrays['A'])} jeux, {removed} doublons ({time.time() - t:.1f}s)")
    _update_manifest(cfg, root, entries)
    return {"status": status, "elapsed_s": time.time() - t0}
