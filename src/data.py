"""Shared data loading and splitting for the ESOL experiments.

The split is a Murcko scaffold split: molecules are grouped by their Bemis-Murcko
scaffold and whole groups are assigned to train/val/test. This is the split that
tests generalization to new chemotypes rather than memorizing near-duplicates.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

CSV = Path(__file__).resolve().parent.parent / "data" / "delaney-processed.csv"
LABEL = "measured log solubility in mols per litre"
SMILES = "smiles"


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df = df[[SMILES, LABEL]].dropna()
    df = df.rename(columns={SMILES: "smiles", LABEL: "y"})
    df = df.reset_index(drop=True)
    return df


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return sc


def scaffold_split(df: pd.DataFrame, frac=(0.8, 0.1, 0.1), seed: int = 0):
    """Deterministic scaffold split. Returns (train_idx, val_idx, test_idx).

    Groups are ordered largest first and each group goes to the split whose
    current size is furthest below its target fraction. This keeps the split
    close to the requested proportions even when one scaffold (the empty one,
    for acyclic molecules) is very large.
    """
    rng = np.random.RandomState(seed)
    scafs = [scaffold(s) for s in df["smiles"]]
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scafs):
        groups.setdefault(s, []).append(i)

    keys = sorted(groups.keys(), key=lambda k: -len(groups[k]))
    tiers: dict[int, list[str]] = {}
    for k in keys:
        tiers.setdefault(len(groups[k]), []).append(k)
    ordered: list[str] = []
    for size in sorted(tiers, reverse=True):
        tier = tiers[size]
        rng.shuffle(tier)
        ordered.extend(tier)

    n = len(df)
    counts = [0, 0, 0]
    buckets: list[list[int]] = [[], [], []]

    for k in ordered:
        # Pick the split with the largest target-minus-current gap.
        gaps = [frac[i] * n - counts[i] for i in range(3)]
        place = int(np.argmax(gaps))
        buckets[place].extend(groups[k])
        counts[place] += len(groups[k])

    return tuple(sorted(b) for b in buckets)


def scaffold_overlap(df: pd.DataFrame, splits) -> dict:
    """Return scaffold sets per split and any shared scaffolds. Test helper."""
    sets = []
    for idx in splits:
        sets.append({scaffold(df["smiles"].iloc[i]) for i in idx})
    shared_01 = sets[0] & sets[1]
    shared_02 = sets[0] & sets[2]
    shared_12 = sets[1] & sets[2]
    return {
        "train": sets[0], "val": sets[1], "test": sets[2],
        "shared_train_val": shared_01 - {""},
        "shared_train_test": shared_02 - {""},
        "shared_val_test": shared_12 - {""},
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    df = load()
    print(f"molecules: {len(df)}")
    print(f"label range: {df['y'].min():.3f} .. {df['y'].max():.3f}")
    print(f"duplicates (smiles): {df['smiles'].duplicated().sum()}")
    print(f"sha256: {file_sha256(CSV)}")

    tr, va, te = scaffold_split(df, seed=0)
    print(f"split sizes: train={len(tr)} val={len(va)} test={len(te)}")
    ov = scaffold_overlap(df, (tr, va, te))
    print(f"shared scaffolds train/test: {len(ov['shared_train_test'])}")
    print(f"shared scaffolds train/val:  {len(ov['shared_train_val'])}")
    print(f"shared scaffolds val/test:   {len(ov['shared_val_test'])}")
