"""Flower simulation: N clients, label-skewed data, FedAvg or FedProx.

Each round the server evaluates the aggregated model on the held-out global
test set and appends to a jsonl log, which plots.py turns into figures.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg, FedAvgM, FedProx
from flwr.simulation import run_simulation

from fedfd.data import build_dataset, dirichlet_partition
from fedfd.model import BearingCNN
from fedfd.train import evaluate, get_params, make_loader, set_params, train


class BearingClient(NumPyClient):
    def __init__(self, cid, x, y, local_epochs, lr, batch_size, het_epochs, seed):
        self.cid = cid
        self.x, self.y = x, y
        self.local_epochs = local_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.het_epochs = het_epochs
        self.seed = seed
        self.model = BearingCNN()

    def fit(self, parameters, config):
        torch.set_num_threads(1)
        set_params(self.model, parameters)
        loader = make_loader(self.x, self.y, self.batch_size, shuffle=True)
        epochs = self.local_epochs
        if self.het_epochs:
            # simulate stragglers: this client only manages a fraction of the
            # requested local work this round (deterministic per seed/round/client)
            rnd = int(config.get("round", 0))
            rng = np.random.default_rng((self.seed, rnd, self.cid))
            epochs = int(rng.integers(1, self.local_epochs + 1))
        # FedProx sends proximal_mu; for plain FedAvg this stays 0
        train(self.model, loader, epochs, self.lr, "cpu",
              prox_mu=float(config.get("proximal_mu", 0.0)))
        return get_params(self.model), len(self.x), {"epochs": epochs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fedavg", "fedprox", "fedavgm"], default="fedavg")
    ap.add_argument("--alpha", type=float, default=0.1, help="dirichlet concentration; big = IID")
    ap.add_argument("--mu", type=float, default=0.1, help="fedprox proximal term weight")
    ap.add_argument("--server-momentum", type=float, default=0.9, help="fedavgm momentum")
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--fraction-fit", type=float, default=1.0,
                    help="fraction of clients sampled per round")
    ap.add_argument("--het-epochs", action="store_true",
                    help="stragglers: clients do a random 1..local_epochs of work per round")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    run_name = args.run_name or f"{args.strategy}_alpha{args.alpha}"
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    log_path = out_dir / f"{run_name}.jsonl"
    log_path.unlink(missing_ok=True)

    torch.manual_seed(args.seed)
    cache = Path("data/processed.npz")
    x_train, y_train, x_test, y_test = build_dataset(args.data_dir, cache=cache)
    parts = dirichlet_partition(y_train, args.clients, args.alpha, seed=args.seed)
    sizes = [len(p) for p in parts]
    print(f"client sizes: {sizes}")

    test_loader = make_loader(x_test, y_test, 256, shuffle=False)

    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        idx = parts[cid]
        return BearingClient(cid, x_train[idx], y_train[idx], args.local_epochs, args.lr,
                             args.batch_size, args.het_epochs, args.seed).to_client()

    def evaluate_fn(server_round, parameters, config):
        model = BearingCNN()
        set_params(model, parameters)
        loss, acc = evaluate(model, test_loader, "cpu")
        print(f"round {server_round:3d}  loss {loss:.4f}  acc {acc:.4f}")
        with log_path.open("a") as f:
            f.write(json.dumps({"round": server_round, "loss": loss, "accuracy": acc}) + "\n")
        return loss, {"accuracy": acc}

    initial = ndarrays_to_parameters(get_params(BearingCNN()))
    common = dict(
        fraction_fit=args.fraction_fit,
        fraction_evaluate=0.0,
        min_available_clients=args.clients,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=lambda rnd: {"round": rnd},
        initial_parameters=initial,
    )
    if args.strategy == "fedprox":
        strategy = FedProx(proximal_mu=args.mu, **common)
    elif args.strategy == "fedavgm":
        strategy = FedAvgM(server_momentum=args.server_momentum, **common)
    else:
        strategy = FedAvg(**common)

    def server_fn(context: Context):
        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=args.rounds))

    run_simulation(
        server_app=ServerApp(server_fn=server_fn),
        client_app=ClientApp(client_fn=client_fn),
        num_supernodes=args.clients,
        backend_config={"client_resources": {"num_cpus": 1}},
    )

    # assemble the jsonl log plus run metadata into one json
    rounds = [json.loads(line) for line in log_path.read_text().splitlines()]
    n_classes = int(y_train.max()) + 1
    counts = [np.bincount(y_train[p], minlength=n_classes).tolist() for p in parts]
    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "client_sizes": sizes,
        "partition_class_counts": counts,
        "rounds": rounds,
    }
    (out_dir / f"{run_name}.json").write_text(json.dumps(summary, indent=2))
    log_path.unlink()
    print(f"wrote results/{run_name}.json")


if __name__ == "__main__":
    main()
