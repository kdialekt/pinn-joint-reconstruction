import torch

from pinn.model import DualHeadPINN
from _helpers import make_config


def test_output_shapes():
    config = make_config(width=32)
    model = DualHeadPINN(config, z_min=0.0, z_max=2.5)

    z = torch.linspace(0.0, 2.0, 10).reshape(-1, 1)
    H, fs8 = model(z)

    assert H.shape == (10, 1)
    assert fs8.shape == (10, 1)
