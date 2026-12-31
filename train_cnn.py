"""Train the CNN and save its 232 features for every galaxy.

    python train_cnn.py --data data --work work

The features and the model go to the work folder. The predictions of the CNN itself, the
test redshifts and a few example images go to results.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from photoz.cnn import RedshiftCNN, augment
from photoz.data import BANDS, Scaling, load_split, magnitudes, open_split, redshifts
from photoz.metrics import scores

EPOCHS, BATCH, RATE, SEED = 40, 256, 1e-3, 0
EXAMPLE_EDGES = (0.05, 0.15, 0.3, 0.5, 0.8, 1.2, 2.5)


@torch.no_grad()
def run(model, images, mags, features=False):
    model.eval()
    call = model.features if features else model
    parts = [call(images[i:i + 1024].float(), mags[i:i + 1024]) for i in range(0, len(mags), 1024)]
    return torch.cat(parts)


def save_examples(root, target):
    """Keep the brightest test galaxy of each redshift range, for the figure."""
    with open_split(root, "test") as file:
        z, bright = redshifts(file), magnitudes(file)[:, BANDS.index("i")]
        rows = []
        for low, high in zip(EXAMPLE_EDGES, EXAMPLE_EDGES[1:]):
            inside = np.flatnonzero((z >= low) & (z < high) & np.isfinite(bright))
            if len(inside):
                rows.append(int(inside[np.argmin(bright[inside])]))
        images = np.stack([file["image"][row][[3, 2, 1]] for row in rows])
    np.savez_compressed(target, rows=rows, images=images.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--limit", type=int, help="use only the first galaxies, for a quick test")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    scaling = Scaling(args.data)
    data = {split: load_split(args.data, split, scaling, device, args.limit)
            for split in ("train", "valid", "test")}
    print(f"loaded {[len(d[2]) for d in data.values()]} galaxies "
          f"in {time.perf_counter() - start:.0f} s", flush=True)
    save_examples(args.data, args.out / "examples.npz")

    images, mags, z = data["train"]
    model = RedshiftCNN().to(device)
    model.output.bias.data.fill_(float(z.mean()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=1e-4)
    steps = len(z) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, RATE, total_steps=args.epochs * steps)
    best, history = float("inf"), []
    for epoch in range(args.epochs):
        model.train()
        order, total = torch.randperm(len(z), device=device), 0.0
        for step in range(steps):
            rows = order[step * BATCH:(step + 1) * BATCH]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                predicted = model(augment(images[rows].float()), mags[rows])
            loss = torch.nn.functional.mse_loss(predicted.float(), z[rows])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        valid = scores(run(model, *data["valid"][:2]).cpu(), data["valid"][2].cpu())
        history.append({"epoch": epoch + 1, "train_mse": total / steps, **valid})
        if valid["rmse"] < best:
            best = valid["rmse"]
            torch.save(model.state_dict(), args.work / "cnn.pt")
        print(f"epoch {epoch + 1}/{args.epochs}  train mse {total / steps:.4f}  "
              f"valid rmse {valid['rmse']:.4f}  {time.perf_counter() - start:.0f} s", flush=True)

    # The weights of the epoch with the lowest validation error.
    model.load_state_dict(torch.load(args.work / "cnn.pt", map_location=device))
    for split, (images, mags, z) in data.items():
        np.save(args.work / f"features_{split}.npy", run(model, images, mags, True).cpu().numpy())
        np.save(args.work / f"redshift_{split}.npy", z.cpu().numpy())
    predicted = run(model, *data["test"][:2]).cpu().numpy()
    true = data["test"][2].cpu().numpy()
    folder = args.out / "predictions"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "cnn.npz", predicted=predicted.round(4))
    np.savez_compressed(args.out / "test_redshifts.npz", true=true)
    record = {"epochs": args.epochs, "batch": BATCH, "rate": RATE, "seed": SEED,
              "galaxies": {split: len(d[2]) for split, d in data.items()},
              "seconds": round(time.perf_counter() - start), "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "history": history}
    (args.out / "cnn_training.json").write_text(json.dumps(record, indent=1) + "\n")
    print("CNN on the test galaxies", scores(predicted, true))


if __name__ == "__main__":
    main()
