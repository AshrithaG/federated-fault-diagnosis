import numpy as np
import torch

from fedfd.model import BearingCNN
from fedfd.train import evaluate, get_params, make_loader, set_params, train


def test_forward_shape():
    model = BearingCNN()
    out = model(torch.randn(4, 1, 2048))
    assert out.shape == (4, 10)


def test_params_roundtrip():
    a, b = BearingCNN(), BearingCNN()
    set_params(b, get_params(a))
    for pa, pb in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(pa, pb)


def test_training_learns_separable_toy_data():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 1, 2048)).astype(np.float32)
    y = (np.arange(n) % 2).astype(np.int64)
    x[y == 1] += 2.0
    model = BearingCNN(n_classes=2)
    torch.manual_seed(0)
    loader = make_loader(x, y, batch_size=32, shuffle=True)
    train(model, loader, epochs=3, lr=0.01, device="cpu")
    _, acc = evaluate(model, loader, "cpu")
    assert acc > 0.9


def test_fedprox_term_pulls_toward_anchor():
    # with a huge mu the weights should barely move
    x = np.random.default_rng(1).normal(size=(64, 1, 2048)).astype(np.float32)
    y = np.zeros(64, dtype=np.int64)
    loader = make_loader(x, y, 32, shuffle=True)

    def drift(mu):
        torch.manual_seed(0)
        model = BearingCNN()
        before = [p.detach().clone() for p in model.parameters()]
        train(model, loader, epochs=1, lr=0.01, device="cpu", prox_mu=mu)
        return sum((p - b).norm().item() for p, b in zip(model.parameters(), before))

    assert drift(100.0) < drift(0.0)
