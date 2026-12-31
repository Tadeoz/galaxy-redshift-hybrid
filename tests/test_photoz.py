import numpy as np
import pytest

from photoz.metrics import scores


def test_perfect_predictions_have_no_error():
    z = np.linspace(0.1, 3, 50)
    assert scores(z, z) == {"rmse": 0, "scatter": 0, "outliers": 0}


def test_rmse_and_outliers():
    result = scores([1.0, 1.0, 2.0, 1.1], [1.0, 1.0, 1.0, 1.0])
    assert result["rmse"] == pytest.approx(np.sqrt(1.01 / 4))
    assert result["outliers"] == 0.25


def test_scatter_matches_the_width_of_gaussian_errors():
    z = np.full(200_000, 1.0)
    noise = np.random.default_rng(0).normal(0, 0.05, len(z))
    assert scores(z + noise * (1 + z), z)["scatter"] == pytest.approx(0.05, rel=0.02)


def test_scatter_ignores_a_few_large_misses():
    z = np.full(1000, 1.0)
    predicted = z + np.random.default_rng(1).normal(0, 0.02, 1000)
    wild = predicted.copy()
    wild[:20] = 4
    assert scores(wild, z)["scatter"] == pytest.approx(scores(predicted, z)["scatter"], rel=0.1)


def test_cnn_gives_232_features():
    torch = pytest.importorskip("torch")
    from photoz.cnn import RedshiftCNN
    model = RedshiftCNN().eval()
    images, mags = torch.zeros(2, 5, 64, 64), torch.zeros(2, 5)
    assert model.features(images, mags).shape == (2, 232)
    assert model(images, mags).shape == (2,)


def test_classical_head_has_four_numbers_in_the_middle():
    torch = pytest.importorskip("torch")
    from photoz.heads import build_head
    head = build_head("classical", shots=1)
    assert head[:4](torch.zeros(3, 232)).shape == (3, 4)
    assert head(torch.zeros(3, 232)).shape == (3, 1)


def test_scaling_handles_missing_values(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("torch")
    from photoz.data import BANDS, FILES, Scaling, load_split
    rng = np.random.default_rng(0)
    with h5py.File(tmp_path / FILES["train"], "w") as file:
        file["image"] = rng.normal(0, 3, (20, 5, 64, 64)).astype("f4")
        for band in BANDS:
            column = rng.normal(22, 1, 20)
            column[0] = np.nan
            file[f"{band}_cmodel_mag"] = column
        file["specz_redshift"] = rng.uniform(0, 4, 20)
    images, mags, z = load_split(tmp_path, "train", Scaling(tmp_path), "cpu")
    assert images.shape == (20, 5, 64, 64) and np.isfinite(mags.numpy()).all()
    assert mags[0].tolist() == [0] * 5 and len(z) == 20
