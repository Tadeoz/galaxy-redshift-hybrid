"""Score the saved predictions and draw the figures.

    python report.py            write results/scores.csv and the figures in docs
    python report.py --check    recompute every score and compare with results/scores.csv

Needs only NumPy and, for the figures, Matplotlib. No GPU, no data download and no
photonic library.
"""
import argparse
import csv
import io
import re
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from photoz.metrics import scores

RESULTS, DOCS = Path("results"), Path("docs")
MODELS = {"linear": "Linear fit", "classical": "Classical layer",
          "single_photons": "Photonic, single photons", "squeezed_light": "Photonic, squeezed light"}
COLORS = {"linear": "#6B6B6B", "classical": "#0072B2", "single_photons": "#C2570C",
          "squeezed_light": "#8A3FA0", "cnn": "#6B6B6B"}
MARKERS = {"linear": "D", "classical": "o", "single_photons": "s", "squeezed_light": "^"}
METRICS = {"rmse": "RMSE", "scatter": "Scatter", "outliers": "Outliers"}


def load():
    true = np.load(RESULTS / "test_redshifts.npz")["true"]
    runs = []
    for path in sorted((RESULTS / "predictions").glob("*.npz")):
        name, seed = re.fullmatch(r"(\w+?)(?:_seed(\d+))?", path.stem).groups()
        runs.append((name, seed or "", np.load(path)["predicted"]))
    order = ["cnn", *MODELS]
    return true, sorted(runs, key=lambda run: (order.index(run[0]), run[1]))


def as_csv(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def values(rows, model, metric):
    return [float(row[metric]) for row in rows if row["model"] == model]


def spread(found):
    return stdev(found) if len(found) > 1 else None


def print_table(rows):
    print("| Model | Seeds | " + " | ".join(METRICS.values()) + " |")
    print("|---|---:|" + "---:|" * len(METRICS))
    for model, name in {"cnn": "CNN output layer", **MODELS}.items():
        cells = []
        for metric in METRICS:
            found = values(rows, model, metric)
            if found:
                cells.append(f"{mean(found):.4f}" + (f" ± {stdev(found):.4f}" if len(found) > 1 else ""))
        if cells:
            print(f"| {name} | {len(found)} | " + " | ".join(cells) + " |")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    DOCS.mkdir(exist_ok=True)
    return plt


def draw_comparison(rows):
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for y, model in enumerate(MODELS):
            found = values(rows, model, metric)
            if not found:
                continue
            color, marker = COLORS[model], MARKERS[model]
            if len(found) > 1:
                ax.scatter(found, [y - 0.22 + 0.07 * i for i in range(len(found))], s=22,
                           marker=marker, facecolors="white", edgecolors=color, linewidths=1.3)
            ax.errorbar(mean(found), y + 0.26, xerr=spread(found), marker=marker, markersize=5,
                        color=color, capsize=4, linewidth=1.6)
        ax.set_title({"rmse": "RMSE of the redshift", "scatter": "Typical scatter",
                      "outliers": "Share of outliers"}[metric], loc="left")
        ax.margins(x=0.12)
        ax.locator_params(axis="x", nbins=4)
        if metric == "outliers":
            ax.xaxis.set_major_formatter(lambda value, _: f"{100 * value:g}%")
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(MODELS)), MODELS.values())
    axes[0].set_ylim(len(MODELS) - 0.4, -0.6)
    fig.savefig(DOCS / "comparison.png", dpi=200)
    plt.close(fig)


def first_seed(runs, model):
    return next((run[2] for run in runs if run[0] == model), None)


def draw_predictions(true, runs):
    plt = style()
    shown = [m for m in MODELS if m != "linear" and first_seed(runs, m) is not None]
    fig, axes = plt.subplots(1, len(shown), figsize=(9, 3.5), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, model in zip(axes[0], shown):
        mesh = ax.hist2d(true, np.clip(first_seed(runs, model), 0, 4), bins=80,
                         range=((0, 4), (0, 4)), cmap="viridis", cmin=1, norm="log", vmax=1000)[3]
        ax.plot([0, 4], [0, 4], color="black", linewidth=0.8)
        ax.set_title(MODELS[model], loc="left")
        ax.set_xlabel("Spectroscopic redshift")
        ax.set_aspect("equal")
    axes[0, 0].set_ylabel("Predicted redshift")
    fig.colorbar(mesh, ax=axes, label="Galaxies per bin", shrink=0.85)
    fig.savefig(DOCS / "predictions.png", dpi=200)
    plt.close(fig)


def color_image(bands):
    """Combine three bands, red to blue, with an arcsinh stretch that keeps the colors."""
    bands = np.nan_to_num(bands).astype(float)
    bands -= np.median(bands, axis=(1, 2), keepdims=True)
    light = np.clip(bands.mean(0), 1e-9, None)
    softening = max(np.percentile(light, 99.7) / 30, 1e-9)
    stretched = np.arcsinh(light / softening) / np.arcsinh(30)
    image = np.clip(bands, 0, None) / light * stretched
    return np.clip(np.moveaxis(image, 0, -1) / max(1.0, np.percentile(image, 99.9)), 0, 1)


def draw_galaxies(true, runs):
    plt = style()
    examples = np.load(RESULTS / "examples.npz")
    shown = {"classical": "Classical", "single_photons": "Single photons", "squeezed_light": "Squeezed light"}
    fig, axes = plt.subplots(1, len(examples["rows"]), figsize=(9, 2.5), layout="constrained")
    for ax, row, bands in zip(axes, examples["rows"], examples["images"]):
        ax.imshow(color_image(bands), origin="lower")
        lines = [f"True {true[row]:.2f}"]
        lines += [f"{name} {first_seed(runs, model)[row]:.2f}" for model, name in shown.items()
                  if first_seed(runs, model) is not None]
        ax.set_xlabel("\n".join(lines), fontsize=9, loc="left")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.savefig(DOCS / "galaxies.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    true, runs = load()
    rows = [{"model": model, "seed": seed,
             **{name: f"{value:.4f}" for name, value in scores(predicted, true).items()}}
            for model, seed, predicted in runs]
    if args.check:
        same = as_csv(rows) == (RESULTS / "scores.csv").read_text()
        print(f"{len(rows)} models rescored, " +
              ("every score matches results/scores.csv" if same else "scores DIFFER"))
        sys.exit(not same)
    (RESULTS / "scores.csv").write_text(as_csv(rows))
    draw_comparison(rows)
    draw_predictions(true, runs)
    draw_galaxies(true, runs)
    print_table(rows)


if __name__ == "__main__":
    main()
