"""Tests for graph construction and the GIN forward pass."""

import numpy as np
import torch

import gin


def test_atom_feature_dim_matches_constant():
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CCO")
    for atom in mol.GetAtoms():
        feats = gin.atom_features(atom)
        assert len(feats) == gin.FEAT_DIM
        # One-hot blocks sum to 1 for the categorical features.
        assert sum(feats[: len(gin.ATOM_TYPES)]) == 1.0


def test_graph_adjacency_is_symmetric():
    g = gin.mol_to_graph("CC(=O)O")
    assert g is not None
    assert torch.allclose(g.adj, g.adj.T)


def test_collate_pads_to_max_atoms():
    graphs = [gin.mol_to_graph("CC"), gin.mol_to_graph("c1ccccc1O")]
    X, A, M = gin.collate(graphs)
    assert X.shape[0] == 2
    assert X.shape[1] == max(g.x.shape[0] for g in graphs)
    assert A.shape[1] == A.shape[2] == X.shape[1]
    assert M.shape == (2, X.shape[1])
    # Padding atoms are masked out.
    assert M.sum() == sum(g.x.shape[0] for g in graphs)


def test_gin_forward_shape():
    model = gin.GIN()
    graphs = [gin.mol_to_graph(s) for s in ["CCO", "c1ccccc1", "CCN(CC)CC"]]
    X, A, M = gin.collate(graphs)
    out = model(X, A, M)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_invalid_smiles_returns_none():
    assert gin.mol_to_graph("not-a-smiles") is None
