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

Murcko scaffold split, test set of 113 molecules, three seeds (mean ± std):

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Morgan fingerprint + RandomForest | 1.644 ± 0.084 | 1.268 ± 0.041 | 0.37 |
| **GIN (this model)** | **0.945 ± 0.069** | **0.719 ± 0.050** | **0.794 ± 0.032** |

A y-randomization control (shuffled labels) gives test RMSE 2.184, far worse than
the real 0.945, which shows the pipeline is not leaking.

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
