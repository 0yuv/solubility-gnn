---
license: mit
tags:
  - chemistry
  - molecular-property-prediction
  - graph-neural-network
  - solubility
library_name: pytorch
---

# gin-esol

A GIN graph neural network for predicting aqueous solubility (log mol/L) from
molecular structure, trained on the ESOL dataset.

This is a research demonstration. It is **not for drug discovery, dosing, or
safety decisions.**

## Results

Murcko scaffold split, test set of 113 molecules, five seeds (mean ± std):

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Morgan fingerprint + RandomForest | 1.603 ± 0.082 | 1.240 ± 0.048 | 0.395 |
| **GIN (this model)** | **0.909 ± 0.069** | **0.700 ± 0.045** | **0.806 ± 0.031** |

A y-randomization control (shuffled labels) gives test RMSE 2.18, far worse than
the real 0.91, which shows the pipeline is not leaking.

## Architecture

5 message-passing layers, 64 hidden units, sum pooling, 2-layer MLP head. About
28-dimensional atom features (element, degree, formal charge, hybridisation,
in-ring, aromatic). Trained with Adam 1e-3, batch 64, early stopping.

## Data

ESOL (Delaney): 1,128 small molecules with measured aqueous solubility. The raw
CSV is not redistributed here; the training code downloads it and records a
sha256 checksum. Split is by Bemis-Murcko scaffold so test scaffolds never appear
in training.

## Usage

See the training repository for the full pipeline. The model predicts a single
number: log10 molar solubility.

## Limits

- 113-molecule test set, one assay. The spread across seeds is part of the claim.
- Trained and evaluated on ESOL only; says nothing about other properties or
  larger molecules.
- Not validated for any real-world chemistry use.

## Provenance

Every number above came from a recorded run: fixed seeds, pinned environment,
one-command reproduction. Training code and full results:
https://github.com/0yuv/solubility-gnn

## Data sources and citation

- Dataset: ESOL (Delaney), 1,128 molecules. Public bench set distributed with
  MoleculeNet / DeepChem. Verify the upstream license before redistribution; this
  card ships weights and code, not the raw CSV.
- Method references: GIN, Xu et al. 2019; Bemis-Murcko scaffolds, 1996; Morgan
  fingerprints, Rogers and Hahn 2010.

If you use this model, cite the upstream dataset and the GIN paper.

## Changelog

- v0.3.0 — results extended to five seeds (RMSE 0.909 ± 0.069 vs baseline 1.603 ± 0.082).
- v0.2.0 — test suite added; scaffold-leak and split invariants pinned by tests.
- v0.1.0 — initial model and comparison.
