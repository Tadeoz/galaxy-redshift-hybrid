# Hybrid Quantum-Classical Galaxy Redshift Estimation

An exploratory implementation combining convolutional neural network
features with photonic quantum circuit simulation for photometric
redshift estimation.

## Contributions

- Extraction of features from a dual-input CNN.
- Integration of photonic circuit layers into a PyTorch regression model.
- Configurable circuit parameters and Gaussian boson sampling experiments.
- Model evaluation using RMSE and MAE.
- Adaptation of GPU configuration for an HPC environment.

## Usage

The notebook `hybrid_redshift.ipynb` contains the experimental workflow.

The classical CNN environment is described in `environment.yml`.
The hybrid model additionally requires PyTorch and a compatible
installation of ORCA Computing's `ptseries` with Gaussian boson sampling support. The local development package was version 2.12.3.

Set `GALAXY_DATA_DIR` to the directory containing the GalaxiesML datasets.
Optionally set `GALAXY_CHECKPOINT` to a compatible trained CNN checkpoint.

## Data

GalaxiesML: https://zenodo.org/records/11117528

Datasets, trained weights, cached features and experiment logs are
not distributed in this repository.

## Research status

This is an exploratory research implementation. The cleaned notebook
has not been fully rerun. No claim of quantum advantage is made.

## Attribution

The classical CNN pipeline originates from the UCLA Astrophysics
Datalab MLFlow-CNN project:

https://github.com/Jacob489/MLFlow-CNN

The original license and citation information are preserved alongside
the experimental extensions.
