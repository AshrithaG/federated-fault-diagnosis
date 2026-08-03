#!/usr/bin/env bash
# Full experiment sweep, 3 seeds per federated config. A couple of hours on a
# laptop; grab lunch.
#
# All federated runs share the same systems setup (30% participation per
# round, straggler clients doing a random fraction of the requested local
# epochs), so the variables are data heterogeneity (alpha), how much local
# work clients do between rounds, and the aggregation strategy.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m fedfd.centralized --epochs 30

common="--fraction-fit 0.3 --het-epochs --rounds 60"
for seed in 0 1 2; do
  # light local work: participation noise dominates
  uv run python -m fedfd.simulate --strategy fedavg --alpha 1000 $common \
    --seed "$seed" --run-name "fedavg_iid_s$seed"
  uv run python -m fedfd.simulate --strategy fedavg --alpha 0.1 $common \
    --seed "$seed" --run-name "fedavg_noniid_s$seed"
  uv run python -m fedfd.simulate --strategy fedprox --mu 1.0 --alpha 0.1 $common \
    --seed "$seed" --run-name "fedprox_noniid_s$seed"

  # heavy local work: client drift dominates
  uv run python -m fedfd.simulate --strategy fedavg --alpha 0.1 $common --local-epochs 20 \
    --seed "$seed" --run-name "fedavg_noniid_e20_s$seed"
  uv run python -m fedfd.simulate --strategy fedprox --mu 1.0 --alpha 0.1 $common --local-epochs 20 \
    --seed "$seed" --run-name "fedprox_noniid_e20_s$seed"
done

uv run python -m fedfd.plots
