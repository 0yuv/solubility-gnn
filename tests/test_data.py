"""Tests for the data layer: loading, scaffold split, leakage audit."""

import numpy as np

import data


def test_load_shape_and_columns():
    df = data.load()
    assert len(df) == 1128
    assert list(df.columns) == ["smiles", "y"]
    assert df["y"].notna().all()
    assert df["smiles"].duplicated().sum() == 0


def test_scaffold_is_deterministic():
    assert data.scaffold("CCO") == data.scaffold("CCO")
    assert data.scaffold("c1ccccc1") == "c1ccccc1"
    # Acyclic molecules share the empty scaffold.
    assert data.scaffold("CC") == ""


def test_split_proportions_and_disjointness():
    df = data.load()
    tr, va, te = data.scaffold_split(df, seed=0)

    # Close to 80/10/10 and no index appears twice.
    n = len(df)
    assert 0.75 * n < len(tr) < 0.85 * n
    assert 0.06 * n < len(va) < 0.15 * n
    assert 0.06 * n < len(te) < 0.15 * n
    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) & set(te)) == 0
    assert len(set(va) & set(te)) == 0


def test_no_scaffold_leak_between_splits():
    df = data.load()
    splits = data.scaffold_split(df, seed=0)
    ov = data.scaffold_overlap(df, splits)
    assert len(ov["shared_train_val"]) == 0
    assert len(ov["shared_train_test"]) == 0
    assert len(ov["shared_val_test"]) == 0


def test_split_changes_with_seed():
    df = data.load()
    a = data.scaffold_split(df, seed=0)
    b = data.scaffold_split(df, seed=1)
    assert set(a[2]) != set(b[2])
