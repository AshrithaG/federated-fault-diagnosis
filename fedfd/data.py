"""CWRU bearing dataset: download, windowing, and client partitioning.

Uses the 12k drive-end fault data plus the normal baseline, across all four
motor loads (0-3 hp). This is the standard 10-class setup: normal + three
fault types (inner race, ball, outer race) at three severities each.
"""

import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate

BASE_URL = "https://engineering.case.edu/sites/default/files"

# file ids on the CWRU bearing data center site, one per motor load (0-3 hp)
CLASSES = {
    "normal": [97, 98, 99, 100],
    "ir_007": [105, 106, 107, 108],
    "ir_014": [169, 170, 171, 172],
    "ir_021": [209, 210, 211, 212],
    "ball_007": [118, 119, 120, 121],
    "ball_014": [185, 186, 187, 188],
    "ball_021": [222, 223, 224, 225],
    "or_007": [130, 131, 132, 133],
    "or_014": [197, 198, 199, 200],
    "or_021": [234, 235, 236, 237],
}

CLASS_NAMES = list(CLASSES.keys())

WINDOW = 2048
STRIDE = 1024
TRAIN_FRAC = 0.7


def _fetch(url: str, dest: Path, attempts: int = 5) -> None:
    for i in range(attempts):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception as e:
            dest.unlink(missing_ok=True)
            if i == attempts - 1:
                raise
            print(f"  retrying ({e})")
            time.sleep(2 * (i + 1))


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for ids in CLASSES.values():
        for fid in ids:
            dest = data_dir / f"{fid}.mat"
            if dest.exists():
                continue
            print(f"downloading {fid}.mat")
            _fetch(f"{BASE_URL}/{fid}.mat", dest)


def load_signal(path: Path) -> np.ndarray:
    """Pull the drive-end accelerometer channel out of a .mat file.

    The variable name usually matches the file id, but a few files carry
    stray channels from other recordings (99.mat also contains X098_DE_time),
    so prefer the key that matches the file id.
    """
    mat = loadmat(str(path))
    keys = [k for k in mat if k.endswith("_DE_time")]
    expected = f"X{int(path.stem):03d}_DE_time"
    if expected in keys:
        return mat[expected].ravel().astype(np.float32)
    if len(keys) == 1:
        return mat[keys[0]].ravel().astype(np.float32)
    raise ValueError(f"{path.name}: ambiguous DE channels {keys}")


def make_windows(signal: np.ndarray, window: int = WINDOW, stride: int = STRIDE) -> np.ndarray:
    n = (len(signal) - window) // stride + 1
    out = np.stack([signal[i * stride : i * stride + window] for i in range(n)])
    # per-window standardization
    out = (out - out.mean(axis=1, keepdims=True)) / (out.std(axis=1, keepdims=True) + 1e-8)
    return out.astype(np.float32)


def build_dataset(data_dir: Path, cache: Path | None = None):
    """Window every file into train/test arrays.

    The train/test split happens on the raw signal *before* windowing, so
    overlapping windows never leak across the split.

    Returns (x_train, y_train, x_test, y_test) with shapes (n, 1, WINDOW).
    """
    if cache is not None and cache.exists():
        z = np.load(cache)
        return z["x_train"], z["y_train"], z["x_test"], z["y_test"]

    download(data_dir)
    xtr, ytr, xte, yte = [], [], [], []
    for label, name in enumerate(CLASS_NAMES):
        for fid in CLASSES[name]:
            sig = load_signal(data_dir / f"{fid}.mat")
            if name == "normal":
                # normal baseline was recorded at 48 kHz, faults at 12 kHz
                sig = decimate(sig, 4).astype(np.float32)
            cut = int(len(sig) * TRAIN_FRAC)
            xtr.append(make_windows(sig[:cut]))
            xte.append(make_windows(sig[cut:]))
            ytr.append(np.full(len(xtr[-1]), label, dtype=np.int64))
            yte.append(np.full(len(xte[-1]), label, dtype=np.int64))

    x_train = np.concatenate(xtr)[:, None, :]
    y_train = np.concatenate(ytr)
    x_test = np.concatenate(xte)[:, None, :]
    y_test = np.concatenate(yte)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return x_train, y_train, x_test, y_test


def dirichlet_partition(labels: np.ndarray, n_clients: int, alpha: float, seed: int = 0,
                        min_size: int = 20) -> list[np.ndarray]:
    """Label-skewed partition via a per-class Dirichlet draw.

    Small alpha -> each class concentrates on a few clients (non-IID).
    Large alpha -> close to uniform (IID). Standard scheme from the
    FedAvg/FedProx literature.
    """
    rng = np.random.default_rng(seed)
    n_classes = labels.max() + 1
    while True:
        shares = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            props = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
            for client, part in enumerate(np.split(idx, cuts)):
                shares[client].append(part)
        parts = [np.concatenate(s) for s in shares]
        if min(len(p) for p in parts) >= min_size:
            return [rng.permutation(p) for p in parts]
