"""1D CNN for vibration windows, loosely based on WDCNN.

GroupNorm instead of BatchNorm on purpose: BN running statistics get averaged
across clients in FedAvg and fall apart when client data is non-IID.
"""

import torch.nn as nn


def _block(c_in: int, c_out: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=kernel // 2),
        nn.GroupNorm(4, c_out),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class BearingCNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            _block(1, 16, 64, stride=8),
            _block(16, 32, 3),
            _block(32, 64, 3),
            _block(64, 64, 3),
            nn.AdaptiveMaxPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 100),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(100, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
