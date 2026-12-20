import pandas as pd
import pytest

from plant_seedlings.data.discovery import index_image_folder
from plant_seedlings.data.duplicate_review import active_edges, edges_digest
from plant_seedlings.data.group_split import compare_splits, crossing_groups, groups_from_edges, repair_split
from plant_seedlings.data.splits import SplitIntegrityError, make_split, split_fingerprint


def _edges(pairs, verdicts=None):
    df = pd.DataFrame(pairs, columns=["filepath_a", "filepath_b"])
    df["manual_verdict"] = verdicts or [""] * len(df)
    return df


@pytest.fixture
def base(train_dir):
    return make_split(index_image_folder(train_dir), val_size=0.2, seed=42)


def _pick(df, label, n):
    return df[df["label"] == label]["filepath"].tolist()[:n]


def test_groups_from_edges_components_and_stable_keys():
    files = ["a", "b", "c", "d", "e"]
    g1 = groups_from_edges(files, _edges([("c", "b"), ("b", "a"), ("d", "e")]))
    g2 = groups_from_edges(files, _edges([("d", "e"), ("a", "b"), ("b", "c")]))
    assert g1 == g2
    assert g1["a"] == g1["b"] == g1["c"] == "a"
    assert g1["d"] == g1["e"] == "d"


def test_groups_from_edges_unknown_file():
    with pytest.raises(SplitIntegrityError):
        groups_from_edges(["a"], _edges([("a", "zzz")]))


def test_repair_removes_crossing_and_keeps_class_counts(base):
    tr, va = base
    cls, other = "Maize", "Charlock"
    v = _pick(va, cls, 1)[0]
    t1, t2 = _pick(tr, cls, 2)
    conflict_v = _pick(va, other, 1)[0]  # label conflict: Charlock(val) ~ Maize(train)
    edges = _edges([(v, t1), (t1, t2), (conflict_v, t2)])
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], edges)
    assert crossing_groups(tr, va, group_of)

    ntr, nva, changes = repair_split(tr, va, group_of, seed=42)
    assert not crossing_groups(ntr, nva, group_of)
    assert len(ntr) == len(tr) and len(nva) == len(va)
    for old, new in ((tr, ntr), (va, nva)):
        pd.testing.assert_series_equal(old["label"].value_counts().sort_index(),
                                       new["label"].value_counts().sort_index())
    # group (3 train vs 2 val members) goes to the majority side: train
    assert {v, conflict_v} <= set(ntr["filepath"])
    moved = changes[changes["reason"] == "duplicate_group"]
    swaps = changes[changes["reason"] == "rebalance"]
    assert set(moved["filepath"]) == {v, conflict_v}
    # exactly one same-class singleton swapped back per moved image
    assert sorted(swaps["label"]) == sorted(moved["label"])
    assert (swaps["new_split"] == "val").all()
    # untouched images keep their side
    old_side = dict(zip(pd.concat([tr, va])["filepath"], pd.concat([tr, va])["split"]))
    new_side = dict(zip(pd.concat([ntr, nva])["filepath"], pd.concat([ntr, nva])["split"]))
    changed = {p for p in old_side if old_side[p] != new_side[p]}
    assert changed == set(changes["filepath"])

    comp = compare_splits(tr, va, ntr, nva).set_index("label")
    assert comp.loc[cls, "moved_to_train"] == 1 and comp.loc[cls, "moved_to_val"] == 1


def test_repair_majority_val_moves_group_to_val(base):
    tr, va = base
    v1, v2 = _pick(va, "Loose Silky-bent", 2)
    t = _pick(tr, "Loose Silky-bent", 1)[0]
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], _edges([(v1, t), (v2, t)]))
    ntr, nva, changes = repair_split(tr, va, group_of)
    assert {v1, v2, t} <= set(nva["filepath"])
    assert len(changes) == 2  # t -> val, one Loose Silky-bent singleton -> train


def test_repair_is_deterministic(base):
    tr, va = base
    edges = _edges([(_pick(va, "Maize", 1)[0], _pick(tr, "Maize", 1)[0])])
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], edges)
    a = repair_split(tr, va, group_of, seed=42)
    b = repair_split(tr, va, group_of, seed=42)
    assert split_fingerprint(a[0], a[1]) == split_fingerprint(b[0], b[1])


def test_repair_without_crossing_is_identity(base):
    tr, va = base
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], _edges([]))
    ntr, nva, changes = repair_split(tr, va, group_of)
    assert changes.empty and split_fingerprint(tr, va) == split_fingerprint(ntr, nva)


def test_repair_fails_without_singletons(base):
    tr, va = base
    cls = "Maize"
    tr_cls, va_cls = _pick(tr, cls, 100), _pick(va, cls, 100)
    # every train image of the class is in one big group with a val image -> no singleton left
    pairs = [(va_cls[0], t) for t in tr_cls] + [(va_cls[0], v) for v in va_cls[1:]]
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], _edges(pairs))
    # group spans the whole class -> moved completely, but the class has no singleton to swap
    with pytest.raises(SplitIntegrityError):
        repair_split(tr, va, group_of)


def test_manual_not_duplicate_is_excluded_and_changes_digest():
    edges = _edges([("a", "b"), ("c", "d")], ["", "not_duplicate"])
    assert len(active_edges(edges)) == 1
    edges2 = _edges([("a", "b"), ("c", "d")], ["duplicate", ""])
    assert edges_digest(edges) != edges_digest(edges2)


def test_repair_never_swaps_excluded_images(base):
    tr, va = base
    cls = "Loose Silky-bent"
    edges = _edges([(_pick(va, cls, 1)[0], _pick(tr, cls, 1)[0]), (_pick(tr, cls, 2)[1], _pick(tr, cls, 1)[0])])
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"], edges)
    _, _, plain = repair_split(tr, va, group_of, seed=42)
    first_choice = set(plain.loc[plain["reason"] == "rebalance", "filepath"])
    assert first_choice
    _, _, changes = repair_split(tr, va, group_of, seed=42, swap_exclusions=first_choice)
    swapped = set(changes.loc[changes["reason"] == "rebalance", "filepath"])
    assert swapped and not swapped & first_choice


def test_repair_fails_if_all_singletons_excluded(base):
    tr, va = base
    cls = "Maize"
    group_of = groups_from_edges(pd.concat([tr, va])["filepath"],
                                 _edges([(_pick(va, cls, 1)[0], _pick(tr, cls, 1)[0]),
                                         (_pick(tr, cls, 2)[1], _pick(tr, cls, 1)[0])]))
    everything = set(pd.concat([tr, va])["filepath"])
    with pytest.raises(SplitIntegrityError):
        repair_split(tr, va, group_of, swap_exclusions=everything)
