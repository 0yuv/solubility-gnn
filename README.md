# solubility-gnn

Predicting aqueous solubility of small molecules with a graph neural network.

I compared a GIN graph network against a Morgan-fingerprint random forest on the
ESOL dataset, under a scaffold split that holds out whole molecular scaffolds.

## Results

Test set, scaffold split, five seeds (mean ± std):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Morgan fingerprint + RandomForest | 1.603 ± 0.082 | 1.240 ± 0.048 | 0.395 ± 0.110 |
| GIN graph network | **0.909 ± 0.069** | **0.700 ± 0.045** | **0.806 ± 0.031** |

The GIN cuts test RMSE by 0.69 log units against the fingerprint baseline. A
y-randomization control (labels shuffled) gives test RMSE 2.18, far worse than the
real 0.91. The pipeline is not leaking.

## Reproduce

```
pip install -r requirements.txt
python src/data.py        # data audit + scaffold split check
python src/baseline.py    # Morgan fingerprint + random forest baseline
python src/gin.py         # GIN model + y-randomization control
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
  scaffolds between splits (asserted by a test).
- Test sets are 113 molecules, so the spread across seeds is part of the claim.
  Results are mean ± std over five seeds.
- `make test` runs the eleven-test suite: data split invariants, scaffold-leak
  audit, graph construction, and a GIN forward pass.

## Prior art and what is not new

GIN (Xu et al., 2019) and graph-based solubility prediction are established. The
Morgan-fingerprint random forest baseline is the standard cheap comparison, and
scaffold splits (Bemis-Murcko) are the standard honesty check. The contribution of
this repository is a compact, fully reproducible comparison on ESOL with a
y-randomization control; it makes no claim to a new architecture or a new result
on the method.

## Limits

Research demonstration only. Not for drug discovery, dosing, or safety decisions.
ESOL is a small single-assay dataset; these numbers say nothing about other
properties.
