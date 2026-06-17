"""Data loading and normalization for the dual-head PINN."""
import numpy as np
import torch

# Optional H0 anchor priors (km/s/Mpc)
H0_PRIORS = {
    "SH0ES": (73.04, 1.04),
    "H0dN": (73.5, 0.81),
}


def load_hz_data(path):
    """Load H(z) compilation. Columns: z, H, sigma_H (extra columns ignored)."""
    raw = np.genfromtxt(path, comments="#", usecols=(0, 1, 2), dtype=float)
    z, H, sigma_H = raw[:, 0], raw[:, 1], raw[:, 2]
    return z, H, sigma_H


def load_fsigma8_data(path):
    """Load fsigma8 RSD compilation. Columns 3,4,5 = z, fsigma8, sigma_fsigma8."""
    raw = np.genfromtxt(path, comments="#", usecols=(2, 3, 4), dtype=float)
    z, fs8, sigma_fs8 = raw[:, 0], raw[:, 1], raw[:, 2]
    return z, fs8, sigma_fs8


def get_h0_prior(name):
    """Return (H0, sigma_H0) for a named prior, or None if name is null/None."""
    if name is None:
        return None
    if name not in H0_PRIORS:
        raise ValueError(f"Unknown H0 prior '{name}'. Options: {list(H0_PRIORS)} or null")
    return H0_PRIORS[name]


class Dataset:
    """Holds H(z) and fsigma8(z) data as torch tensors, plus normalization range."""

    def __init__(self, config, device=None):
        device = device or torch.device("cpu")
        self.device = device

        z_h, H, sigma_H = load_hz_data(config["data"]["hz_file"])
        z_fs8, fs8, sigma_fs8 = load_fsigma8_data(config["data"]["fs8_file"])

        h0_prior = get_h0_prior(config["data"].get("h0_prior"))
        if h0_prior is not None:
            H0_val, H0_sigma = h0_prior
            z_h = np.concatenate([z_h, [0.0]])
            H = np.concatenate([H, [H0_val]])
            sigma_H = np.concatenate([sigma_H, [H0_sigma]])
        self.h0_prior = h0_prior

        self.z_h = torch.tensor(z_h, dtype=torch.float32, device=device).reshape(-1, 1)
        self.H = torch.tensor(H, dtype=torch.float32, device=device).reshape(-1, 1)
        self.sigma_H = torch.tensor(sigma_H, dtype=torch.float32, device=device).reshape(-1, 1)

        self.z_fs8 = torch.tensor(z_fs8, dtype=torch.float32, device=device).reshape(-1, 1)
        self.fs8 = torch.tensor(fs8, dtype=torch.float32, device=device).reshape(-1, 1)
        self.sigma_fs8 = torch.tensor(sigma_fs8, dtype=torch.float32, device=device).reshape(-1, 1)

        z_min = float(min(z_h.min(), z_fs8.min(), config["physics"]["z_min"]))
        z_max = float(max(z_h.max(), z_fs8.max(), config["physics"]["z_max"]))
        self.z_min = z_min
        self.z_max = z_max
