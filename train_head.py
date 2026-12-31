"""Train one small network on the saved CNN features.

    python train_head.py --kind single_photons --seed 0 --work work
"""
import argparse
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from photoz.heads import KINDS, build_head
from photoz.metrics import scores

# The same settings for every kind of head.
CONFIG = {"epochs": 10, "batch": 256, "rate": 1e-3, "train_shots": 50, "test_shots": 1000}


@torch.no_grad()
def predict(head, features):
    head.eval()
    return torch.cat([head(part).float().reshape(-1) for part in features.split(256)]).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = {s: torch.from_numpy(np.load(args.work / f"features_{s}.npy")).float().to(device)
                for s in ("train", "valid", "test")}
    z = {s: np.load(args.work / f"redshift_{s}.npy") for s in features}
    mean, std = features["train"].mean(0), features["train"].std(0)
    # features that never change carry no information
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    features = {s: (x - mean) / std for s, x in features.items()}
    target = torch.from_numpy(z["train"]).float().to(device)

    start = time.perf_counter()
    head = build_head(args.kind, CONFIG["train_shots"]).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=CONFIG["rate"])
    best, state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        head.train()
        for rows in torch.randperm(len(target)).to(device).split(CONFIG["batch"]):
            loss = torch.nn.functional.mse_loss(head(features["train"][rows]).reshape(-1), target[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        valid = scores(predict(head, features["valid"]), z["valid"])
        history.append(valid)
        if valid["rmse"] < best:
            best = valid["rmse"]
            state = {name: value.detach().clone() for name, value in head.state_dict().items()}
        print(f"{args.kind} seed {args.seed} epoch {epoch + 1}/{args.epochs}  "
              f"valid rmse {valid['rmse']:.4f}  {time.perf_counter() - start:.0f} s", flush=True)

    head.load_state_dict(state)
    few_shots = predict(head, features["test"])
    # More shots at test time remove most of the sampling noise from the photonic layer.
    final = build_head(args.kind, CONFIG["test_shots"]).to(device)
    final.load_state_dict(state)
    predicted = predict(final, features["test"])

    folder = args.out / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{args.kind}_seed{args.seed}"
    np.savez_compressed(folder / f"{name}.npz", predicted=predicted.round(4), few_shots=few_shots.round(4))
    versions = {}
    for package in ("torch", "ptseries"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    record = {"kind": args.kind, "seed": args.seed, "config": {**CONFIG, "epochs": args.epochs},
              "parameters": sum(p.numel() for p in head.parameters() if p.requires_grad),
              "seconds": round(time.perf_counter() - start), "versions": versions,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "history": history}
    (folder / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"saved {name}", scores(predicted, z["test"]), flush=True)


if __name__ == "__main__":
    main()
