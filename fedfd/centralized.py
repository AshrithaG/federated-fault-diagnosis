"""Centralized baseline: everything pooled on one machine, the upper bound
the federated runs get compared against."""

import argparse
import json
from pathlib import Path

import torch

from fedfd.data import build_dataset
from fedfd.model import BearingCNN
from fedfd.train import evaluate, make_loader, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/centralized.json"))
    args = ap.parse_args()

    torch.manual_seed(0)
    cache = Path("data/processed.npz")
    x_train, y_train, x_test, y_test = build_dataset(args.data_dir, cache=cache)
    print(f"train {x_train.shape}, test {x_test.shape}")

    model = BearingCNN()
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True)
    test_loader = make_loader(x_test, y_test, 256, shuffle=False)

    history = []
    for epoch in range(1, args.epochs + 1):
        train(model, train_loader, epochs=1, lr=args.lr, device="cpu")
        loss, acc = evaluate(model, test_loader, "cpu")
        history.append({"epoch": epoch, "loss": loss, "accuracy": acc})
        print(f"epoch {epoch:3d}  loss {loss:.4f}  acc {acc:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    args.out.write_text(json.dumps({"config": config, "history": history}, indent=2))


if __name__ == "__main__":
    main()
