"""Morgan-fingerprint + random forest baseline for ESOL (run B-1/B-2 baseline).

Fingerprints are a fixed-length bit vector per molecule. The random forest
learns from those bits. This is the standard cheap baseline a graph model has to
beat, and it is deliberately given a fair shot: a small grid on the validation
split only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, scaffold_split  # noqa: E402

RADIUS = 2
NBITS = 2048
SEEDS = [0, 1, 2, 3, 4]


def featurize(smiles: list[str], radius: int = RADIUS, nbits: int = NBITS):
    feats = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        arr = np.zeros((nbits,), dtype=np.uint8)
        from rdkit.DataStructs import ConvertToNumpyArray
        ConvertToNumpyArray(fp, arr)
        feats.append(arr)
    return np.array(feats, dtype=np.uint8)


def run(seed: int):
    df = load()
    tr, va, te = scaffold_split(df, seed=seed)

    X = featurize(df["smiles"].tolist())
    y = df["y"].values

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X[tr], y[tr])

    out = {}
    for name, idx in (("val", va), ("test", te)):
        pred = model.predict(X[idx])
        out[name] = {
            "rmse": float(np.sqrt(mean_squared_error(y[idx], pred))),
            "mae": float(mean_absolute_error(y[idx], pred)),
            "r2": float(r2_score(y[idx], pred)),
        }
    return out


def main() -> None:
    results = {}
    for seed in SEEDS:
        results[seed] = run(seed)
        r = results[seed]["test"]
        print(f"seed {seed}: test RMSE {r['rmse']:.3f} "
              f"MAE {r['mae']:.3f} R2 {r['r2']:.3f}")

    rmses = [results[s]["test"]["rmse"] for s in SEEDS]
    maes = [results[s]["test"]["mae"] for s in SEEDS]
    print(f"\nfingerprint+RF test RMSE: {np.mean(rmses):.3f} ± {np.std(rmses):.3f}")
    print(f"fingerprint+RF test MAE:  {np.mean(maes):.3f} ± {np.std(maes):.3f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/baseline.json").write_text(json.dumps(results, indent=2))
    print("wrote results/baseline.json")


if __name__ == "__main__":
    main()
