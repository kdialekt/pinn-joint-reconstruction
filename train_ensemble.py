#!/usr/bin/env python3
"""Main entry point: train an ensemble of dual-head PINNs and aggregate results.
Each member trains independently from a different random seed (no shared weights).
Members are trained in parallel using torch.multiprocessing to maximise GPU utilisation.
After all members finish, their reconstructions are evaluated on a common redshift
grid and aggregated into mean/std bands for plotting and the null-test notebook.
"""
import argparse
import os
import numpy as np
import torch
import torch.multiprocessing as mp

from pinn.data_loader import Dataset
from pinn.model import DualHeadPINN
from pinn.train import train
from pinn.utils import set_all_seeds, load_config, save_config, member_dir


def evaluate_on_grid(model, z_grid, device):
    model.eval()
    z = torch.tensor(z_grid, dtype=torch.float32, device=device).reshape(-1, 1)
    with torch.no_grad():
        H, fs8 = model(z)
    model.train()
    return H.cpu().numpy().flatten(), fs8.cpu().numpy().flatten()


def train_one_member(args):
    """Worker function: trains one ensemble member and saves grid predictions."""
    member_id, config, z_min, z_max, z_grid = args

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed = config["ensemble"]["base_seed"] + member_id
    set_all_seeds(seed)

    # each worker builds its own data object (small, fast)
    data = Dataset(config, device=device)

    model = DualHeadPINN(config, z_min, z_max).to(device)
    print(f"\n=== Training ensemble member {member_id} (seed={seed}) ===",
          flush=True)

    train(model, data, config, member_id, device=device)

    H_grid, fs8_grid = evaluate_on_grid(model, z_grid, device)

    out_path = os.path.join(
        member_dir(config["output"]["results_dir"], member_id),
        "grid_predictions.npz"
    )
    np.savez(out_path, z_grid=z_grid, H=H_grid, fs8=fs8_grid)

    return member_id, H_grid, fs8_grid


def main(config_path="config.yaml", config=None):
    if config is None:
        config = load_config(config_path)

    results_dir = config["output"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    save_config(config, os.path.join(results_dir, "config.yaml"))

    # build a temporary dataset just to get z_min, z_max
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp_data = Dataset(config, device=device)
    z_min, z_max = tmp_data.z_min, tmp_data.z_max
    del tmp_data

    eval_cfg = config["evaluation"]
    z_grid = np.linspace(
        eval_cfg["z_grid_min"], eval_cfg["z_grid_max"], eval_cfg["z_grid_n"]
    )

    n_members = config["ensemble"]["n_members"]
    n_workers = config["ensemble"].get("n_workers", 4)

    H_ensemble   = np.zeros((n_members, len(z_grid)))
    fs8_ensemble = np.zeros((n_members, len(z_grid)))

    # build argument list for each worker
    worker_args = [
        (member_id, config, z_min, z_max, z_grid)
        for member_id in range(n_members)
    ]

    print(f"Launching {n_members} members across {n_workers} parallel workers")
    print(f"Device: {device}")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        for member_id, H_grid, fs8_grid in pool.imap_unordered(
            train_one_member, worker_args
        ):
            H_ensemble[member_id]   = H_grid
            fs8_ensemble[member_id] = fs8_grid
            print(f"Member {member_id} done.", flush=True)

    H_mean   = H_ensemble.mean(axis=0)
    H_std    = H_ensemble.std(axis=0)
    fs8_mean = fs8_ensemble.mean(axis=0)
    fs8_std  = fs8_ensemble.std(axis=0)

    agg_path = os.path.join(results_dir, "ensemble_aggregate.npz")
    np.savez(
        agg_path,
        z_grid=z_grid,
        H_ensemble=H_ensemble, fs8_ensemble=fs8_ensemble,
        H_mean=H_mean, H_std=H_std,
        fs8_mean=fs8_mean, fs8_std=fs8_std,
    )
    print(f"\nSaved aggregated ensemble results to {agg_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train an ensemble of dual-head PINNs"
    )
    parser.add_argument("--config",         default="config.yaml")
    parser.add_argument("--lambda_physics", type=float, default=None)
    parser.add_argument("--results_dir",    type=str,   default=None)
    parser.add_argument("--n_members",      type=int,   default=None)
    parser.add_argument("--n_epochs",       type=int,   default=None)
    parser.add_argument("--n_workers",      type=int,   default=None)
    parser.add_argument("--h0_prior", type=str, default=None, help="H0 prior: SH0ES, H0dN, or null")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.lambda_physics is not None:
        config["physics"]["lambda_physics"] = args.lambda_physics
    if args.results_dir is not None:
        config["output"]["results_dir"] = args.results_dir
    if args.n_members is not None:
        config["ensemble"]["n_members"] = args.n_members
    if args.n_epochs is not None:
        config["training"]["n_epochs"] = args.n_epochs
    if args.n_workers is not None:
        config["ensemble"]["n_workers"] = args.n_workers
    if args.h0_prior is not None:
        config["data"]["h0_prior"] = args.h0_prior

    main(args.config, config=config)
