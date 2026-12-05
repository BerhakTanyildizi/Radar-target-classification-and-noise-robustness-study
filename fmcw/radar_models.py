"""Model architectures for the SAAB SIRS 1600 dataset (the same code as in models.ipynb).

Import this module to rebuild a model and load its weights from fmcw/checkpoints/<name>.pt:
    build, input_name = MODELS[name]; model = build(); model.load_state_dict(torch.load(path))
"""
import torch
from torch import nn

N_CLASSES = 4          # Drone, Bird, Human, CR (the checkpoints were trained with 4 classes)


def conv1d_block(c_in, c_out, kernel=5):
    """Conv1d -> BatchNorm -> ReLU -> halve the length."""
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
    )


def conv2d_block(c_in, c_out, kernel=3):
    """Conv2d -> BatchNorm -> ReLU -> halve both sides (rounding up, so a 5-row map still works)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, ceil_mode=True),
    )


def classifier_head(n_in, n_classes, dropout=0.3):
    """Flatten -> dropout -> one score (logit) per class."""
    return nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_in, n_classes))


class MLP(nn.Module):
    """Two hidden layers on the 8 physical features (inputs must be z-scored)."""

    def __init__(self, n_in=8, n_classes=N_CLASSES, hidden=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):          # x: (B, 8)
        return self.net(x)


class CNN1D(nn.Module):
    """Four conv blocks along the 256-sample axis: 256 -> 128 -> 64 -> 32 -> 16 positions."""

    def __init__(self, in_channels=2, n_classes=N_CLASSES, widths=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        chans = (in_channels, *widths)
        self.features = nn.Sequential(*[conv1d_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = classifier_head(widths[-1] * 8, n_classes, dropout)

    def forward(self, x):          # x: (B, C, 256)
        return self.head(self.pool(self.features(x)))


class CNN2D(nn.Module):
    """Three conv blocks: STFT 64x49 -> 8x7, range-Doppler 5x256 -> 1x32, then pooled to 4x4."""

    def __init__(self, in_channels=1, n_classes=N_CLASSES, widths=(16, 32, 64), dropout=0.3):
        super().__init__()
        chans = (in_channels, *widths)
        self.features = nn.Sequential(*[conv2d_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = classifier_head(widths[-1] * 16, n_classes, dropout)

    def forward(self, x):          # x: (B, 1, H, W)
        return self.head(self.pool(self.features(x)))


class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus a shortcut: out = ReLU(F(x) + shortcut(x))."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        same_shape = stride == 1 and c_in == c_out
        self.shortcut = nn.Identity() if same_shape else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + self.shortcut(x))


class ResNet20(nn.Module):
    """Stem conv, 3 stages of BasicBlocks (the 2nd and 3rd halve the map), global average pooling."""

    def __init__(self, in_channels=1, n_classes=N_CLASSES, widths=(16, 32, 64), blocks=3, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        layers, c_in = [], widths[0]
        for stage, c_out in enumerate(widths):
            for b in range(blocks):
                layers.append(BasicBlock(c_in, c_out, stride=2 if stage > 0 and b == 0 else 1))
                c_in = c_out
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = classifier_head(c_in, n_classes, dropout)

    def forward(self, x):          # x: (B, 1, H, W)
        return self.head(self.pool(self.stages(self.stem(x))))


class BiLSTM(nn.Module):
    """Two-layer bidirectional LSTM over (B, T, D); classifies from the last forward and backward states."""

    def __init__(self, input_size, n_classes=N_CLASSES, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.head = classifier_head(2 * hidden, n_classes, dropout)

    def forward(self, x):          # x: (B, T, D)
        _, (h, _) = self.lstm(x)   # h: (layers * 2, B, hidden)
        return self.head(torch.cat([h[-2], h[-1]], dim=1))


INPUT_SHAPES = {                 # input name: per-sample shape
    "features":      (8,),
    "doppler":       (2, 256),
    "iq":            (10, 256),
    "iq_sequence":   (256, 10),
    "spectrogram":   (1, 64, 49),
    "range_doppler": (1, 5, 256),
    "scan_sequence": (8, 256),
}

MODELS = {                       # model name: (builder, input name)
    "mlp_features":  (lambda: MLP(n_in=8),            "features"),
    "cnn1d_doppler": (lambda: CNN1D(in_channels=2),   "doppler"),
    "cnn1d_iq":      (lambda: CNN1D(in_channels=10),  "iq"),
    "cnn2d_stft":    (lambda: CNN2D(),                "spectrogram"),
    "resnet20_stft": (lambda: ResNet20(),             "spectrogram"),
    "cnn2d_rd":      (lambda: CNN2D(),                "range_doppler"),
    "bilstm_sweeps": (lambda: BiLSTM(input_size=10),  "iq_sequence"),
    "bilstm_scans":  (lambda: BiLSTM(input_size=256), "scan_sequence"),
}
