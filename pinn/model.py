"""Dual-head PINN architecture: shared backbone with H(z) and fσ8(z) heads."""
import torch
import torch.nn as nn

ACTIVATIONS = {
    "elu": lambda: nn.ELU(alpha=1.0),
}


class Normalize(nn.Module):
    """Affine map of z from [z_min, z_max] to [-1, 1]."""

    def __init__(self, z_min, z_max):
        super().__init__()
        self.register_buffer("z_min", torch.tensor(float(z_min)))
        self.register_buffer("z_max", torch.tensor(float(z_max)))

    def forward(self, z):
        return 2.0 * (z - self.z_min) / (self.z_max - self.z_min) - 1.0


def _make_backbone(width, n_layers, activation):
    act_fn = ACTIVATIONS[activation]
    layers = [nn.Linear(1, width), act_fn()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(width, width), act_fn()]
    return nn.Sequential(*layers)


def _make_head(width, activation):
    act_fn = ACTIVATIONS[activation]
    half = width // 2
    return nn.Sequential(
        nn.Linear(width, half),
        act_fn(),
        nn.Linear(half, 1),
    )


class DualHeadPINN(nn.Module):
    """Shared backbone feeding two independent output heads for H(z) and fσ8(z)."""

    FS8_LO = 0.1
    FS8_HI = 0.9

    def __init__(self, config, z_min, z_max):
        super().__init__()
        width = config["model"]["width"]
        n_layers = config["model"]["backbone_layers"]
        activation = config["model"]["activation"]

        self.h0_fiducial = config["physics"]["h0_fiducial"]

        self.normalize = Normalize(z_min, z_max)
        self.backbone = _make_backbone(width, n_layers, activation)
        self.h_head = _make_head(width, activation)
        self.fs8_head = _make_head(width, activation)

    def scale_H(self, raw):
        return self.h0_fiducial * torch.nn.functional.softplus(raw)

    def scale_fs8(self, raw):
        return self.FS8_LO + (self.FS8_HI - self.FS8_LO) * torch.sigmoid(raw)

    def forward(self, z):
        """Return (H(z), fσ8(z)), each of shape [batch, 1]."""
        features = self.backbone(self.normalize(z))
        H = self.scale_H(self.h_head(features))
        fs8 = self.scale_fs8(self.fs8_head(features))
        return H, fs8
