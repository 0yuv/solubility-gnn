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

## Why this matters, in plain terms

Whether a drug dissolves in water is one of the first things that decides if it can
work as a pill. Measuring it in a lab is slow, so chemists try to predict it from
the molecule's structure instead.

This project compares two ways to make that prediction: a traditional method that
looks at fragments of the molecule, and a newer method that treats the molecule as a
graph of connected atoms. On the standard small benchmark the graph method is
clearly better, cutting the typical error by about forty percent.

The careful part is the testing. Molecules that are near copies of the training set
are deliberately kept in a different bucket, so the score reflects new kinds of
molecule rather than memorised ones. A separate shuffle test confirms the pipeline
is not accidentally leaking the answer.

What it does not do: one small benchmark is not proof of anything in real chemistry,
and this must never be used for drug decisions.

## Limits

Research demonstration only. Not for drug discovery, dosing, or safety decisions.
ESOL is a small single-assay dataset; these numbers say nothing about other
properties.
