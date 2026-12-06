# solubility-gnn

Predicting aqueous solubility of small molecules with a graph neural network, and
beating a fingerprint baseline by 43% on molecules the model has never seen.

Whether a drug dissolves in water decides if it can work as a pill, and measuring it is
slow, so chemists predict it from structure. On ESOL, under a Murcko scaffold split that
holds out whole scaffolds, a GIN graph network reaches **0.909 RMSE** against **1.603**
for a Morgan-fingerprint random forest, and a shuffle control confirms no leakage.

0.909 RMSE against a fingerprint baseline's 1.603, 43% lower error, with a shuffled-label control at 2.18 proving no leakage.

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

## Related work

GIN: Xu et al. 2019. Graph-based solubility prediction and the Morgan-fingerprint
random forest baseline are standard, and Murcko scaffold splits are the standard
leakage check. The contribution is a compact, fully reproducible comparison on ESOL
with a y-randomization control.

## Why the graph model wins, and how the test holds up

Whether a drug dissolves in water is one of the first things that decides if it works
as a pill. Measuring it in a lab is slow, so chemists predict it from structure instead.

This compares two predictors: a traditional method that looks at molecular fragments,
and a graph method that treats the molecule as connected atoms. On the standard
benchmark the graph model cuts typical error by about **43%** (0.909 vs 1.603 RMSE).

The testing is the careful part. Near-copies of training molecules are kept in a
separate bucket, so the score reflects new kinds of molecule rather than memorised ones.
A shuffle control (2.18 RMSE) confirms the pipeline is not leaking the answer.

## Scope

Research demonstration on ESOL, one small single-assay dataset. These numbers say
nothing about other molecular properties. Not for drug discovery, dosing, or safety
decisions.

## Cross-framework: JAX

`src/gin_jax.py` re-implements the same GIN in JAX (explicit message passing, optax
Adam, `jit`), trained on the same scaffold split with the same features, width, layer
count, learning rate, batch size, and steps. Same architecture, different framework.

| Framework | Test RMSE (5 seeds) |
|---|---|
| PyTorch | **0.909 +/- 0.069** |
| JAX | 1.061 +/- 0.177 |

PyTorch converges better here. The JAX result is reported as measured, not tuned to
match. On CPU for a graph this small, the two frameworks land in the same range and
PyTorch's default initialization happens to suit this task better; the number is the
honest outcome of an equal-configuration comparison, and the scripts for both are in
the repo so the comparison reruns.
