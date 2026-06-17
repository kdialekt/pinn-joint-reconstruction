#!/usr/bin/env python3
"""Generate publication-ready figures (JCAP style) from aggregated ensemble results."""
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from pinn.data_loader import load_hz_data, load_fsigma8_data
from pinn.physics import lcdm_H, LCDMGrowthReference, OMEGA_M0, H0_FID, SIGMA8_0
from pinn.utils import load_config, member_dir, load_checkpoint

# --- JCAP-style figure setup -------------------------------------------------
SINGLE_COL = 3.5   # inches
DOUBLE_COL = 7.1   # inches

COLOR_H = "tab:blue"
COLOR_FS8 = "tab:red"
BAND_1SIGMA_ALPHA = 0.6
BAND_2SIGMA_ALPHA = 0.4


def setup_style():
    try:
        matplotlib.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        })
        # Trigger a tiny render to confirm a working LaTeX toolchain.
        fig = plt.figure()
        fig.text(0.5, 0.5, r"$x$")
        fig.canvas.draw()
        plt.close(fig)
    except Exception:
        matplotlib.rcParams.update({"text.usetex": False, "mathtext.fontset": "cm",
                                    "font.family": "serif", "font.size": 9})


def plot_band(ax, z, mean, std, color, label):
    ax.fill_between(z, mean - 2 * std, mean + 2 * std, color=color, alpha=BAND_2SIGMA_ALPHA,
                    linewidth=0, label=rf"{label} $2\sigma$")
    ax.fill_between(z, mean - std, mean + std, color=color, alpha=BAND_1SIGMA_ALPHA,
                    linewidth=0, label=rf"{label} $1\sigma$")
    ax.plot(z, mean, color=color, lw=2.5, label=rf"{label} mean")


# --- Figure 1: H(z) reconstruction ------------------------------------------
def figure_h(agg, config, out_dir):
    z_grid, H_mean, H_std = agg["z_grid"], agg["H_mean"], agg["H_std"]
    z_obs, H_obs, sigma_H = load_hz_data(config["data"]["hz_file"])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))

    plot_band(ax, z_grid, H_mean, H_std, COLOR_H, r"$H(z)$ PINN")
    ax.errorbar(z_obs, H_obs, yerr=sigma_H, fmt="o", ms=3, color="k",
                ecolor="gray", elinewidth=0.8, capsize=1.5, label="CC + BAO data")

    z_lcdm = np.linspace(0.0, 2.5, 500)
    H_lcdm = lcdm_H(torch.tensor(z_lcdm, dtype=torch.float32),
                    H0=H0_FID, omega_m0=OMEGA_M0).numpy()
    ax.plot(z_lcdm, H_lcdm, "--", color="k", lw=1.2,
            label=r"$\Lambda$CDM ($\Omega_{m0}=0.3$, $H_0=70$)")

    ax.set_xlim(0.0, 2.5)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$H(z)\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    fig.tight_layout()

    path = os.path.join(out_dir, "fig1_Hz_reconstruction.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# --- Figure 2: fsigma8(z) reconstruction -------------------------------------
def figure_fs8(agg, config, out_dir):
    z_grid, fs8_mean, fs8_std = agg["z_grid"], agg["fs8_mean"], agg["fs8_std"]
    z_obs, fs8_obs, sigma_fs8 = load_fsigma8_data(config["data"]["fs8_file"])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))

    plot_band(ax, z_grid, fs8_mean, fs8_std, COLOR_FS8, r"$f\sigma_8(z)$ PINN")
    ax.errorbar(z_obs, fs8_obs, yerr=sigma_fs8, fmt="o", ms=3, color="k",
                ecolor="gray", elinewidth=0.8, capsize=1.5, label="RSD compilation (63 pts)")

    phys = config["physics"]
    ref = LCDMGrowthReference(z_min=0.0, z_max=2.0, omega_m0=phys["omega_m0"],
                              h0_fid=phys["h0_fiducial"], sigma8_0=phys["sigma8_0"])
    z_lcdm = np.linspace(0.0, 2.0, 500)
    with torch.no_grad():
        _, fs8_lcdm = ref(torch.tensor(z_lcdm, dtype=torch.float32).reshape(-1, 1))
    ax.plot(z_lcdm, fs8_lcdm.numpy().flatten(), "--", color="k", lw=1.2,
            label=r"$\Lambda$CDM+GR ($\Omega_{m0}=0.3$, $\sigma_{8,0}=0.8$)")

    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$f\sigma_8(z)$")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()

    path = os.path.join(out_dir, "fig2_fsigma8_reconstruction.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# --- Figure 3: physics loss convergence --------------------------------------
def figure_loss_convergence(config, out_dir, member_id=0):
    results_dir = config["output"]["results_dir"]
    final_ckpt = os.path.join(member_dir(results_dir, member_id), "final.pt")
    ckpt = torch.load(final_ckpt, map_location="cpu")
    history = ckpt["history"]

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.8))
    ax.plot(history["epoch"], history["L_data_H"], color=COLOR_H, lw=1.0, label=r"$L_{\rm data,H}$")
    ax.plot(history["epoch"], history["L_data_fs8"], color=COLOR_FS8, lw=1.0, label=r"$L_{\rm data,f\sigma_8}$")
    ax.plot(history["epoch"], history["L_physics"], color="tab:green", lw=1.0, label=r"$L_{\rm physics}$")

    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(rf"Loss convergence (member {member_id})", fontsize=9)
    ax.legend(frameon=False)
    fig.tight_layout()

    path = os.path.join(out_dir, "fig3_loss_convergence.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


# --- Figure 4: ensemble spread ------------------------------------------------
def figure_ensemble_spread(agg, out_dir):
    z_grid = agg["z_grid"]
    fs8_ensemble = agg["fs8_ensemble"]
    fs8_mean = agg["fs8_mean"]

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.8))
    for member in fs8_ensemble:
        ax.plot(z_grid, member, color=COLOR_FS8, lw=0.4, alpha=0.12)
    ax.plot(z_grid, fs8_mean, color="k", lw=1.5, label="Ensemble mean")

    ax.set_xlim(z_grid.min(), z_grid.max())
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$f\sigma_8(z)$")
    ax.legend(frameon=False)
    fig.tight_layout()

    path = os.path.join(out_dir, "fig4_ensemble_spread.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def main(config_path="config.yaml", config=None):
    if config is None:
        config = load_config(config_path)
    setup_style()

    results_dir = config["output"]["results_dir"]
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    agg = np.load(os.path.join(results_dir, "ensemble_aggregate.npz"))

    figure_h(agg, config, fig_dir)
    figure_fs8(agg, config, fig_dir)
    figure_loss_convergence(config, fig_dir, member_id=0)
    figure_ensemble_spread(agg, fig_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication figures from ensemble results")
    parser.add_argument("--config",         default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--results_dir",    type=str,   default=None)
    parser.add_argument("--lambda_physics", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.results_dir is not None:
        config["output"]["results_dir"] = args.results_dir
    if args.lambda_physics is not None:
        config["physics"]["lambda_physics"] = args.lambda_physics

    main(args.config, config=config)
