import numpy as np

from fedfd.data import dirichlet_partition, make_windows


def test_windows_shape_and_normalization():
    sig = np.random.default_rng(0).normal(size=10_000).astype(np.float32)
    w = make_windows(sig, window=2048, stride=1024)
    assert w.shape == ((10_000 - 2048) // 1024 + 1, 2048)
    assert np.allclose(w.mean(axis=1), 0, atol=1e-4)
    assert np.allclose(w.std(axis=1), 1, atol=1e-3)


def test_dirichlet_partition_covers_everything_once():
    labels = np.repeat(np.arange(10), 500)
    parts = dirichlet_partition(labels, n_clients=10, alpha=0.3, seed=1)
    joined = np.sort(np.concatenate(parts))
    assert np.array_equal(joined, np.arange(len(labels)))
    assert min(len(p) for p in parts) >= 20


def test_dirichlet_alpha_controls_skew():
    labels = np.repeat(np.arange(10), 500)
    def skew(alpha):
        parts = dirichlet_partition(labels, 10, alpha, seed=2)
        counts = np.stack([np.bincount(labels[p], minlength=10) for p in parts])
        props = counts / counts.sum(axis=1, keepdims=True)
        return props.std()
    assert skew(0.1) > skew(100.0)
