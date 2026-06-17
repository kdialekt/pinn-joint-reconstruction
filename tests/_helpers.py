"""Shared test configuration helper (small/fast settings for unit tests)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_config(results_dir=".", width=16, n_epochs=100, n_collocation=100,
                n_members=2, save_every=1000, lambda_physics=0.1):
    return {
        "data": {
            "hz_file": os.path.join(ROOT, "data", "hz_data.txt"),
            "fs8_file": os.path.join(ROOT, "data", "fsigma8_data.txt"),
            "h0_prior": None,
        },
        "model": {"width": width, "backbone_layers": 3, "activation": "elu"},
        "physics": {
            "omega_m0": 0.3, "sigma8_0": 0.8, "h0_fiducial": 70.0,
            "n_collocation": n_collocation, "lambda_physics": lambda_physics,
            "z_min": 0.0, "z_max": 2.5,
        },
        "training": {
            "n_epochs": n_epochs, "lr": 1.0e-3, "lr_patience": 500,
            "lr_factor": 0.5, "batch_size": None, "log_every": 1000,
        },
        "ensemble": {"n_members": n_members, "base_seed": 42},
        "output": {"results_dir": str(results_dir), "save_every": save_every},
    }
