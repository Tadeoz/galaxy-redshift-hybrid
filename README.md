# Photometric redshifts with a photonic layer

This repository tests whether a simulated photonic circuit helps a neural network
estimate galaxy redshifts from images. In this test it does not. A small classical
network on the CNN's features matches the CNN itself, and both photonic versions have
5 to 6% higher error.

![Errors of the four models](docs/comparison.png)

Open marks are single training seeds and filled marks are their means with one
standard deviation. The linear fit has no random seed. All errors are on the 40,914
test galaxies.

| Model | Seeds | RMSE | Scatter | Outliers |
|---|---:|---:|---:|---:|
| CNN output layer | 1 | 0.1837 | 0.0230 | 0.0441 |
| Linear fit | 1 | 0.1841 | 0.0231 | 0.0443 |
| Classical layer | 5 | 0.1832 ± 0.0004 | 0.0236 ± 0.0003 | 0.0385 ± 0.0004 |
| Photonic, single photons | 5 | 0.1931 ± 0.0020 | 0.0294 ± 0.0018 | 0.0421 ± 0.0009 |
| Photonic, squeezed light | 5 | 0.1945 ± 0.0014 | 0.0284 ± 0.0017 | 0.0441 ± 0.0021 |

RMSE is the root mean squared error of the redshift. Scatter is the normalized median
absolute deviation of (predicted − true) / (1 + true). Outliers are the share of
galaxies whose error exceeds 0.15 on that same scale. Lower is better for all three.

## How it works

The data are GalaxiesML [1], which pairs five-band (g, r, i, z, y) Hyper Suprime-Cam
images [2] of 64 × 64 pixels with magnitudes and spectroscopic redshifts. The splits
hold 204,573 training, 40,914 validation and 40,914 test galaxies.

1. **CNN.** A two-branch network reads the image and the five magnitudes and joins them
   into 232 features, followed by one linear output layer. The design follows the UCLA
   Astrophysics Data Lab's MLFlow-CNN [3], rewritten in PyTorch with batch
   normalization added. It trains for 40 epochs with random rotations and flips, and
   the epoch with the lowest validation error is kept.
2. **Frozen features.** The trained CNN turns every galaxy into its 232 features, and
   everything after this step works on those features alone.
3. **Small networks.** Each network maps the 232 features to 64 numbers, then to a
   middle layer that produces only 4 numbers, then to 64 numbers and a redshift. The
   middle layer is either a tanh layer (classical) or a simulated photonic circuit
   whose beam splitter angles are set by the layer before it. The circuit's outputs
   are the average photon counts in its four modes. Single photons enter as (1, 0, 1, 0)
   in one delay loop, and squeezed light enters with strengths (0.5, 1.7, 0.5, 1.7) in
   two loops. Each network trains for 10 epochs, with 50 photon samples per estimate
   during training and 1000 at test time, five times with different seeds.
4. **Linear fit.** A ridge regression from the 232 features gives a baseline with no
   training noise.

The classical and photonic networks share the same four-number bottleneck, so they
differ only in the middle layer.

## What the predictions look like

![Predicted against true redshift](docs/predictions.png)

Each panel shows the first seed of one network on the test galaxies, with counts on a
log scale. All three networks have a ceiling on their predictions, lower for the
photonic ones, because the four numbers in the middle can only take a limited range.
Few test galaxies lie above it.

![Example galaxies](docs/galaxies.png)

The brightest test galaxy in each of six redshift ranges, shown in the z, i and r bands,
with each network's prediction from its first seed.

## Reproduce

The scores and figures come from the saved predictions in `results/`. These two
commands need only NumPy and Matplotlib and no GPU.

```bash
pip install numpy matplotlib
python report.py            # rewrites results/scores.csv and the figures in docs/
python report.py --check    # rescores every saved prediction and compares
```

To retrain everything, download the three `5x64x64_*_with_morphology.hdf5` files of
GalaxiesML from Zenodo [1] into `data/`, then run

```bash
pip install -r requirements.txt
python train_cnn.py --data data       # one GPU, writes features to work/
python train_linear.py
python train_head.py --kind classical --seed 0
python train_head.py --kind single_photons --seed 0
python train_head.py --kind squeezed_light --seed 0
```

and repeat the last three lines for seeds 1 to 4. `slurm/` holds the batch jobs that
produced the recorded runs on an NVIDIA A40 GPU. `pytest` runs the tests.

## Limits

- The photonic circuit ran as a classical simulation. No photonic hardware was used,
  and the results do not predict how hardware would behave.
- The test covers one CNN, one bottleneck of four numbers and one training setting for
  the small networks. A different design might favour the photonic layer.
- The CNN was trained once, so its own row has no spread across seeds.

## Credits

The idea of putting a photonic layer into a redshift CNN comes from an earlier project
by Emily, a student in our group. This repository redesigns and reruns that comparison.

The photonic layer comes from ORCA Computing's PT-Series SDK (`ptseries`, version
2.12.3 here), which is not included and must be obtained from ORCA under its own terms.
Everything except `train_head.py` with a photonic `--kind` runs without it.

## Layout

| Path | Contents |
|---|---|
| `photoz/` | data loading, the CNN, the small networks and the error measures |
| `train_cnn.py`, `train_linear.py`, `train_head.py` | training scripts |
| `report.py` | scores, figures and the check |
| `results/` | saved test predictions, training logs and six example images |
| `docs/` | figures shown here |
| `tests/` | unit tests |
| `slurm/` | batch jobs |

The code is released under the MIT License. The example images in
`results/examples.npz` come from GalaxiesML, released under CC BY 4.0.

## References

[1] T. Do, B. Boscoe, E. Jones, Y. Q. Li and K. Alfaro. GalaxiesML: a dataset of galaxy
images, photometry, redshifts, and structural parameters for machine learning.
arXiv:2410.00271, 2024. Data at
[doi:10.5281/zenodo.11117528](https://doi.org/10.5281/zenodo.11117528). The spectroscopic
redshifts come from zCOSMOS, VIPERS and DEEP2, whose papers the dataset lists.

[2] H. Aihara et al. Second data release of the Hyper Suprime-Cam Subaru Strategic
Program. *Publications of the Astronomical Society of Japan* 71(6):114, 2019.
[doi:10.1093/pasj/psz103](https://doi.org/10.1093/pasj/psz103)

[3] UCLA Astrophysics Data Lab. MLFlow-CNN, MIT License.
[github.com/Jacob489/MLFlow-CNN](https://github.com/Jacob489/MLFlow-CNN)
