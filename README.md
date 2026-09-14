# Federated fault diagnosis on CWRU bearing data

Machine fault diagnosis is a natural fit for federated learning: every factory
has vibration data, nobody wants to ship it to a central server, and no single
site sees every failure mode. This repo simulates that setting on the
[CWRU bearing dataset](https://engineering.case.edu/bearingdatacenter) — 10
clients train a shared 1D CNN with [Flower](https://flower.ai) under realistic
conditions (skewed data, partial participation, stragglers). The experiments
quantify the communication cost of data heterogeneity, the compute-for-
communication tradeoff that buys it back, and put FedProx's claimed
robustness to a multi-seed test it does not pass.

![accuracy over communication rounds](results/figures/accuracy.png)

| setup (60 rounds) | accuracy (last-5-round mean ± std, 3 seeds) | rounds to 90% (mean) |
|---|---|---|
| centralized (upper bound) | 99.9% | — |
| FedAvg, IID clients | 95.7% ± 3.4 | 18 |
| FedAvg, non-IID (α=0.1), light local work | 89.4% ± 1.7 | 47 |
| FedProx (μ=1.0), non-IID, light local work | 87.7% ± 6.4 | 46 |
| FedAvg, non-IID (α=0.1), heavy local work | 96.5% ± 3.5 | 21 |
| FedProx (μ=1.0), non-IID, heavy local work | 95.7% ± 1.1 | 29 |

## The task

10-class classification of drive-end vibration signals: normal bearings plus
inner-race, ball, and outer-race faults at three severities (0.007", 0.014",
0.021"), across all four motor loads. Signals are cut into windows of 2048
samples (~0.17 s at 12 kHz) with 50% overlap and standardized per window.
The train/test split happens on the raw signal *before* windowing, so
overlapping windows never leak across the split. That yields ~3.2k training
and ~1.3k test windows, balanced across the 10 classes.

The model is a small 1D CNN (~90k parameters) in the spirit of WDCNN: a wide
first kernel (64 taps, stride 8) that acts as a learned filter bank, three more
conv blocks, and a two-layer head. One deliberate change for the federated
setting: **GroupNorm instead of BatchNorm**, because BN running statistics are
averaged along with the weights in FedAvg and become garbage when clients see
different label distributions.

## The federated setup

```mermaid
flowchart LR
    S[Flower server\nFedAvg / FedProx\nglobal eval each round] -->|global weights| C0[client 0]
    S -->|global weights| C1[client 1]
    S -->|...| Cn[client 9]
    C0 -->|local SGD, 1-5 epochs| S
    C1 -->|local SGD, 1-5 epochs| S
    Cn -->|local SGD, 1-5 epochs| S
```

Clients are simulated with Flower's Ray backend, under three deliberately
unfriendly conditions:

- **Label skew.** Data is partitioned with the standard per-class Dirichlet
  draw: α=1000 gives near-uniform (IID) clients, α=0.1 concentrates each fault
  class on a handful of clients — the realistic case, since a given plant
  mostly sees the failure modes of its own machines and duty cycles.
- **Partial participation.** Only 30% of clients are sampled each round, so
  every round the average is pulled toward whoever happened to show up.
- **Stragglers.** Each sampled client only completes a random fraction of the
  requested local epochs that round — the FedProx paper's
  systems-heterogeneity setting.

Every federated run shares the same participation and straggler setup, so the
variables are data heterogeneity (α), the local work budget (up to 5 vs. up to
20 epochs per round), and the aggregation strategy.

![class distribution per client](results/figures/partition.png)

After every round the server evaluates the aggregated model on the held-out
global test set; curves are averaged over 3 seeds (shaded band = ±1 std, and
the seed also reshuffles the partition, so the band covers partition luck too).

## What the experiments show

- **With IID data, the systems problems barely matter.** Even with 30%
  participation and stragglers, FedAvg reaches 90% in ~18 rounds when clients
  look alike: every update points the same way, so it doesn't matter whose
  you average.
- **Heterogeneity is a communication tax.** The same systems setup with α=0.1
  label skew needs ~47 rounds to hit 90% — a 2.6× communication overhead —
  because each round the average overshoots toward whichever clients (and
  fault classes) happened to be sampled.
- **Local compute buys the tax back.** Raising the local epoch budget from 5
  to 20 cuts rounds-to-90% from 47 to 21, nearly recovering the IID
  convergence rate at ~4× the client compute and identical communication.
  On easy, well-separated features, client drift from extra local work costs
  far less than it saves.
- **FedProx did not beat FedAvg here — and that's the finding.** Across both
  regimes and 3 seeds (with μ tuned by probe runs over {0.1, 1.0}), the
  proximal term never improved final accuracy or rounds-to-target. Its one
  consistent effect: a 3× smaller seed-to-seed standard deviation in the
  heavy-local-work regime (±1.1 vs ±3.5), where client drift is what it
  suppresses. Under light local work the dominant noise source is
  *participation sampling* — which client subset gets averaged — and shrinking
  local updates can't fix that. This replicates a pattern reported in several
  FL benchmark studies: FedAvg is more robust than the follow-up literature
  assumes, and FedProx's gains are regime- and tuning-sensitive.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and ~250 MB of disk for the dataset
(downloaded automatically from the CWRU site on first run).

```bash
uv sync

# everything: centralized baseline, 15 federated runs (5 configs x 3 seeds), figures
./scripts/run_all.sh

# or individual pieces
uv run python -m fedfd.centralized --epochs 30
uv run python -m fedfd.simulate --strategy fedavg  --alpha 0.1 --fraction-fit 0.3 --het-epochs
uv run python -m fedfd.simulate --strategy fedprox --alpha 0.1 --mu 1.0 --fraction-fit 0.3 \
    --het-epochs --local-epochs 20
uv run python -m fedfd.plots
```

Each simulate run writes `results/<run-name>.json` with the config, the
per-client class histogram, and per-round global test metrics.

```
fedfd/
  data.py         download, windowing, Dirichlet partitioning
  model.py        1D CNN (GroupNorm variant of WDCNN)
  train.py        local train/eval, FedProx proximal term
  centralized.py  pooled baseline
  simulate.py     Flower ClientApp/ServerApp + Ray simulation
  plots.py        README figures
tests/            partitioning, windowing, model, prox-term sanity checks
```

## References

- McMahan et al., [Communication-Efficient Learning of Deep Networks from
  Decentralized Data](https://arxiv.org/abs/1602.05629) (FedAvg)
- Li et al., [Federated Optimization in Heterogeneous
  Networks](https://arxiv.org/abs/1812.06127) (FedProx)
- Wang et al., [On the Unreasonable Effectiveness of Federated Averaging with
  Heterogeneous Data](https://arxiv.org/abs/2206.04723)
- Zhang et al., [Deep CNN with wide first-layer kernels (WDCNN)](https://www.mdpi.com/1424-8220/17/2/425)
- [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
