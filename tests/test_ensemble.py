import torch

from pinn.data_loader import Dataset
from pinn.model import DualHeadPINN
from pinn.train import train
from pinn.utils import set_all_seeds
from _helpers import make_config


def test_ensemble_seed_independence(tmp_path):
    """Two members trained from different seeds for a short run must end up different."""
    config = make_config(results_dir=tmp_path, width=16, n_epochs=100,
                         n_collocation=50, save_every=1000)
    data = Dataset(config)

    def train_member(member_id, seed):
        set_all_seeds(seed)
        model = DualHeadPINN(config, data.z_min, data.z_max)
        train(model, data, config, member_id=member_id, verbose=False)
        return torch.cat([p.detach().flatten().clone() for p in model.parameters()])

    weights_a = train_member(0, seed=42)
    weights_b = train_member(1, seed=43)

    assert not torch.allclose(weights_a, weights_b)
