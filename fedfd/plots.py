"""Figures for the README: accuracy curves (mean +/- std over seeds) and the
partition heatmap."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fedfd.data import CLASS_NAMES

RESULTS = Path("results")
FIGURES = RESULTS / "figures"

PANELS = [
    ("light local work (1-5 epochs/round)", [
        ("fedavg_iid", "FedAvg, IID", "tab:green"),
        ("fedavg_noniid", "FedAvg, non-IID", "tab:red"),
        ("fedprox_noniid", "FedProx, non-IID", "tab:blue"),
    ]),
    ("heavy local work (1-20 epochs/round)", [
        ("fedavg_noniid_e20", "FedAvg, non-IID", "tab:red"),
        ("fedprox_noniid_e20", "FedProx, non-IID", "tab:blue"),
    ]),
]


def load_runs(prefix: str) -> np.ndarray | None:
    """Stack accuracy curves from every seed of one config, shape (seeds, rounds)."""
    paths = sorted(RESULTS.glob(f"{prefix}_s*.json"))
    curves = []
    for p in paths:
        rounds = json.loads(p.read_text())["rounds"]
        curves.append([r["accuracy"] for r in rounds])
    return np.array(curves) if curves else None


def accuracy_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    central_best = None
    central = RESULTS / "centralized.json"
    if central.exists():
        hist = json.loads(central.read_text())["history"]
        central_best = max(h["accuracy"] for h in hist)

    for ax, (title, curves) in zip(axes, PANELS):
        for prefix, label, color in curves:
            runs = load_runs(prefix)
            if runs is None:
                continue
            x = np.arange(runs.shape[1])
            mean = runs.mean(axis=0)
            ax.plot(x, mean, label=label, color=color, linewidth=1.8)
            if len(runs) > 1:
                std = runs.std(axis=0)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
        if central_best is not None:
            ax.axhline(central_best, color="gray", linestyle="--", linewidth=1.2,
                       label=f"centralized ({central_best:.1%})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("communication round")
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("global test accuracy")
    fig.suptitle("10 clients, 30% participation per round, stragglers; mean ± std over 3 seeds",
                 fontsize=10, y=0.99)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "accuracy.png", dpi=150)
    print("wrote", FIGURES / "accuracy.png")


def partition_plot():
    candidates = sorted(RESULTS.glob("fedavg_noniid_s*.json"))
    if not candidates:
        return
    run = json.loads(candidates[0].read_text())
    counts = np.array(run["partition_class_counts"])
    alpha = run["config"]["alpha"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(counts, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(counts.shape[0]), [f"client {i}" for i in range(counts.shape[0])])
    ax.set_title(f"windows per class per client (dirichlet, alpha={alpha})")
    fig.colorbar(im, ax=ax, label="windows")
    fig.tight_layout()
    fig.savefig(FIGURES / "partition.png", dpi=150)
    print("wrote", FIGURES / "partition.png")


def summary_table():
    for _, curves in PANELS:
        for prefix, label, _ in curves:
            runs = load_runs(prefix)
            if runs is None:
                continue
            final = runs[:, -5:].mean(axis=1)  # per-seed mean of last 5 rounds
            print(f"{prefix:22s} {label:20s} {final.mean():.4f} +/- {final.std():.4f}")


if __name__ == "__main__":
    accuracy_plot()
    partition_plot()
    summary_table()
