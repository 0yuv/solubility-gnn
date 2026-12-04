"""GIN graph neural network for ESOL solubility regression (run B-3).

Deliberately written in plain PyTorch with explicit message passing, so the
learning guide can walk through the matrix operations one at a time. Molecules
are small (tens of atoms), so dense adjacency per batch is fine.

Message passing for layer l:

    m_i = sum_j A_ij * h_j              (sum over neighbours)
    h_i = MLP( (1 + eps_l) * h_i + m_i ) (update)

with A the adjacency (plus self loops handled by the (1+eps) term) and a GIN
readout by sum pooling over atoms.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, scaffold_split  # noqa: E402

ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "other"]
FORMAL = [-1, 0, 1, 2]
HYBRID = ["SP", "SP2", "SP3", "other"]


def _one_hot(value, choices):
    v = [1.0 if value == c else 0.0 for c in choices]
    if value not in choices:
        v[-1] = 1.0
    return v


# Block sizes: atom type one-hot (12) + degree one-hot 0..5 (6) +
# formal charge one-hot (4) + hybridisation one-hot (4) + in-ring (1) +
# aromatic (1) = 28.
FEAT_DIM = len(ATOM_TYPES) + 6 + len(FORMAL) + len(HYBRID) + 1 + 1

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
BATCH = 32
LR = 1e-3
HIDDEN = 64
LAYERS = 5


def atom_features(atom) -> list[float]:
    v = _one_hot(atom.GetSymbol(), ATOM_TYPES)

    deg = min(atom.GetDegree(), 5)
    v += [1.0 if deg == k else 0.0 for k in range(6)]

    v += _one_hot(atom.GetFormalCharge(), FORMAL)

    h = str(atom.GetHybridization()).replace("HybridizationType.", "")
    v += _one_hot(h, HYBRID)

    v.append(1.0 if atom.IsInRing() else 0.0)
    v.append(1.0 if atom.GetIsAromatic() else 0.0)
    return v


@dataclass
class MolGraph:
    x: torch.Tensor      # (n_atoms, FEAT_DIM)
    adj: torch.Tensor    # (n_atoms, n_atoms) float adjacency


def mol_to_graph(smiles: str) -> MolGraph | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    n = x.shape[0]
    adj = torch.zeros((n, n), dtype=torch.float)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    return MolGraph(x=x, adj=adj)


def collate(graphs: list[MolGraph]):
    """Pad a batch of graphs to the largest atom count."""
    n_max = max(g.x.shape[0] for g in graphs)
    bs = len(graphs)
    X = torch.zeros((bs, n_max, FEAT_DIM))
    A = torch.zeros((bs, n_max, n_max))
    mask = torch.zeros((bs, n_max))
    for b, g in enumerate(graphs):
        n = g.x.shape[0]
        X[b, :n] = g.x
        A[b, :n, :n] = g.adj
        mask[b, :n] = 1.0
    return X, A, mask


class GINLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, h, adj, mask):
        # Aggregate neighbour messages with a masked adjacency multiply.
        neigh = torch.bmm(adj, h)
        h = (1.0 + self.eps) * h + neigh
        h = self.mlp(h)
        return h * mask.unsqueeze(-1)


class GIN(nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = HIDDEN,
                 layers: int = LAYERS):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([GINLayer(hidden) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, adj, mask):
        h = F.relu(self.inp(x)) * mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, adj, mask)
        # Sum pooling over atoms.
        h = (h * mask.unsqueeze(-1)).sum(dim=1)
        return self.head(h).squeeze(-1)


def build_dataset(df):
    graphs, keep = [], []
    for i, s in enumerate(df["smiles"]):
        g = mol_to_graph(s)
        if g is not None:
            graphs.append(g)
            keep.append(i)
    return graphs, keep


def train_one(seed: int, df, graphs, keep, y_all, tr, va, te, epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)

    idx_map = {orig: k for k, orig in enumerate(keep)}
    tr_g = [idx_map[i] for i in tr if i in idx_map]
    va_g = [idx_map[i] for i in va if i in idx_map]
    te_g = [idx_map[i] for i in te if i in idx_map]

    model = GIN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    rng = np.random.RandomState(seed)
    best_va = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        rng.shuffle(tr_g)
        for start in range(0, len(tr_g), BATCH):
            batch_idx = tr_g[start:start + BATCH]
            if not batch_idx:
                continue
            X, A, M = collate([graphs[k] for k in batch_idx])
            yb = torch.tensor([y_all[keep[k]] for k in batch_idx], dtype=torch.float)
            opt.zero_grad()
            pred = model(X, A, M)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            if va_g:
                X, A, M = collate([graphs[k] for k in va_g])
                yv = torch.tensor([y_all[keep[k]] for k in va_g], dtype=torch.float)
                pv = model(X, A, M)
                va_rmse = float(torch.sqrt(loss_fn(pv, yv)))
                if va_rmse < best_va:
                    best_va = va_rmse
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    out = {"best_val_rmse": best_va}
    for name, group in (("val", va_g), ("test", te_g)):
        if not group:
            continue
        with torch.no_grad():
            X, A, M = collate([graphs[k] for k in group])
            yt = np.array([y_all[keep[k]] for k in group])
            pred = model(X, A, M).numpy()
        out[name] = {
            "rmse": float(np.sqrt(mean_squared_error(yt, pred))),
            "mae": float(mean_absolute_error(yt, pred)),
            "r2": float(r2_score(yt, pred)),
        }
    return out


def y_randomization_check(df, graphs, keep, y_all, seed=0):
    """Shuffle labels and confirm the model cannot fit the test set.

    If a GIN trained on shuffled labels still scores well on held-out data,
    something is leaking. The shuffled-label RMSE should be clearly worse than
    the real-label RMSE.
    """
    perm = np.random.RandomState(seed + 99).permutation(len(y_all))
    y_shuf = y_all[perm]
    tr, va, te = scaffold_split(df, seed=seed)
    return train_one(seed, df, graphs, keep, y_shuf, tr, va, te, epochs=60)


def main() -> None:
    df = load()
    graphs, keep = build_dataset(df)
    y_all = df["y"].values
    print(f"graphs built: {len(graphs)} of {len(df)} molecules")

    results = {}
    for seed in SEEDS:
        tr, va, te = scaffold_split(df, seed=seed)
        res = train_one(seed, df, graphs, keep, y_all, tr, va, te)
        results[seed] = res
        t = res["test"]
        print(f"seed {seed}: test RMSE {t['rmse']:.3f} MAE {t['mae']:.3f} "
              f"R2 {t['r2']:.3f}")

    rmses = [results[s]["test"]["rmse"] for s in SEEDS]
    maes = [results[s]["test"]["mae"] for s in SEEDS]
    r2s = [results[s]["test"]["r2"] for s in SEEDS]
    print(f"\nGIN test RMSE: {np.mean(rmses):.3f} ± {np.std(rmses):.3f}")
    print(f"GIN test MAE:  {np.mean(maes):.3f} ± {np.std(maes):.3f}")
    print(f"GIN test R2:   {np.mean(r2s):.3f} ± {np.std(r2s):.3f}")

    print("\n=== B-3 y-randomization control (shuffled labels) ===")
    yr = y_randomization_check(df, graphs, keep, y_all)
    print(f"shuffled-label test RMSE: {yr['test']['rmse']:.3f} "
          f"(real-label RMSE {np.mean(rmses):.3f})")
    print("a much higher shuffled RMSE means the pipeline is not leaking")

    Path("results").mkdir(exist_ok=True)
    Path("results/gin.json").write_text(json.dumps(
        {"seeds": results, "y_randomization": yr}, indent=2))
    print("wrote results/gin.json")


if __name__ == "__main__":
    main()
