"""GalaxiesML images, magnitudes and spectroscopic redshifts."""
from pathlib import Path

import h5py
import numpy as np
import torch

BANDS = "grizy"
FILES = {"train": "5x64x64_training_with_morphology.hdf5",
         "valid": "5x64x64_validation_with_morphology.hdf5",
         "test": "5x64x64_testing_with_morphology.hdf5"}
BLOCK = 4096


def open_split(root, split):
    return h5py.File(Path(root) / FILES[split], "r")


def magnitudes(file):
    columns = [np.asarray(file[f"{band}_cmodel_mag"]).reshape(-1) for band in BANDS]
    return np.stack(columns, axis=1).astype(np.float32)


def redshifts(file):
    return np.asarray(file["specz_redshift"]).reshape(-1).astype(np.float32)


class Scaling:
    """Input scaling, measured on the training galaxies only."""

    def __init__(self, root):
        with open_split(root, "train") as file:
            sample = np.nan_to_num(file["image"][:BLOCK])
            mags = magnitudes(file)
        center = np.median(sample, axis=(0, 2, 3), keepdims=True)
        # typical background fluctuation of each band
        self.noise = 1.4826 * np.median(np.abs(sample - center), axis=(0, 2, 3), keepdims=True)
        self.noise = np.maximum(self.noise, 1e-6).astype(np.float32)
        self.mean = np.nanmean(np.where(np.isfinite(mags), mags, np.nan), axis=0)
        self.std = np.nanstd(np.where(np.isfinite(mags), mags, np.nan), axis=0) + 1e-6

    def images(self, block):
        """Linear near the background and logarithmic for bright pixels."""
        return np.arcsinh(np.nan_to_num(block) / self.noise)

    def magnitudes(self, mags):
        scaled = (mags - self.mean) / self.std
        return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=5.0, neginf=-5.0), -5, 5)


def load_split(root, split, scaling, device, limit=None):
    """Return images, magnitudes and redshifts as tensors on the device."""
    with open_split(root, split) as file:
        count = min(len(file["image"]), limit or len(file["image"]))
        images = torch.empty((count, 5, 64, 64), dtype=torch.float16, device=device)
        for start in range(0, count, BLOCK):
            stop = min(start + BLOCK, count)
            block = scaling.images(file["image"][start:stop]).astype(np.float16)
            images[start:stop] = torch.from_numpy(block).to(device)
        mags = scaling.magnitudes(magnitudes(file)[:count]).astype(np.float32)
        target = redshifts(file)[:count]
    return images, torch.from_numpy(mags).to(device), torch.from_numpy(target).to(device)
