"""Local training and evaluation, shared by the centralized baseline and clients."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train(model, loader, epochs: int, lr: float, device, prox_mu: float = 0.0):
    """SGD training. If prox_mu > 0, adds the FedProx proximal term pulling
    weights back toward the global model they started from."""
    # plain SGD: client-side momentum interacts badly with weight averaging
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    if prox_mu > 0:
        anchor = [p.detach().clone() for p in model.parameters()]
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if prox_mu > 0:
                prox = sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                loss = loss + 0.5 * prox_mu * prox
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    model.to(device).eval()
    loss_sum, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return loss_sum / n, correct / n


def get_params(model) -> list[np.ndarray]:
    return [p.detach().cpu().numpy() for p in model.state_dict().values()]


def set_params(model, params: list[np.ndarray]) -> None:
    state = {k: torch.from_numpy(np.copy(v)) for k, v in zip(model.state_dict().keys(), params)}
    model.load_state_dict(state)
