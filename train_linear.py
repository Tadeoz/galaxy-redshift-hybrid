"""Fit a straight line from the CNN features to the redshift, by ridge regression."""
import argparse
from pathlib import Path

import numpy as np

from photoz.metrics import scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    x = {s: np.load(args.work / f"features_{s}.npy").astype(np.float64) for s in ("train", "test")}
    z = {s: np.load(args.work / f"redshift_{s}.npy").astype(np.float64) for s in x}
    mean, std = x["train"].mean(0), x["train"].std(0)
    std[std < 1e-6] = 1
    train, test = ((x[s] - mean) / std for s in ("train", "test"))
    offset = z["train"].mean()
    slope = np.linalg.solve(train.T @ train + np.eye(train.shape[1]), train.T @ (z["train"] - offset))
    predicted = test @ slope + offset
    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "linear.npz", predicted=predicted.astype(np.float32).round(4))
    print("linear fit on the test galaxies", scores(predicted, z["test"]))


if __name__ == "__main__":
    main()
