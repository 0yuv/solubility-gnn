# solubility-gnn

Predicting aqueous solubility of small molecules with a graph neural network.

I compared a GIN graph network against a Morgan-fingerprint random forest on the
ESOL dataset, under a scaffold split that holds out whole molecular scaffolds.

## Results

Test set, scaffold split, three seeds (mean ± std):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Morgan fingerprint + RandomForest | 1.644 ± 0.084 | 1.268 ± 0.041 | 0.37 |
| GIN graph network | **0.945 ± 0.069** | **0.719 ± 0.050** | **0.794 ± 0.032** |

A y-randomization control (labels shuffled) gives test RMSE 2.184, far worse
than the real 0.945. The pipeline is not leaking.

## Reproduce

```
pip install -r requirements.txt
python src/data.py        # audit + split check
python src/baseline.py    # B-1 fingerprint baseline
python src/gin.py         # B-2 GIN + B-3 y-randomization
```

The dataset downloads on first use and its sha256 is recorded in the audit.

## Layout

```
src/data.py      loading, Murcko scaffold split, split-leak audit
src/gin.py       GIN model, training loop, y-randomization control
src/baseline.py  fingerprint + random forest baseline
data/            ESOL CSV (downloaded)
```

## Notes

- Dataset: ESOL (Delaney), 1,128 molecules, log molar solubility.
- Split: Murcko scaffold, ~80/10/10 (902/113/113 at seed 0), zero shared
  scaffolds between splits (asserted).
- Test sets are 113 molecules, so the spread across seeds is part of the claim.

## Limits

Research demonstration only. Not for drug discovery, dosing, or safety decisions.
ESOL is a small single-assay dataset; these numbers say nothing about other
properties.
