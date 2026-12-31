"""Accuracy measures for photometric redshifts."""
import numpy as np


def scores(predicted, true):
    """Return the error measures of a set of predictions. Lower is better for all of them.

    rmse      root mean squared error of the redshift
    scatter   typical error in dz / (1 + z), from the median absolute deviation
    outliers  share of galaxies with |dz| / (1 + z) above 0.15
    """
    predicted, true = np.asarray(predicted, float), np.asarray(true, float)
    error = predicted - true
    relative = error / (1 + true)
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "scatter": float(1.4826 * np.median(np.abs(relative - np.median(relative)))),
            "outliers": float(np.mean(np.abs(relative) > 0.15))}
