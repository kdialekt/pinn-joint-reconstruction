#!/usr/bin/env python3
"""Overlay fsigma8(z) reconstructions for the H0dN and SH0ES prior runs on one plot."""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from pinn.data_loader import load_fsigma8_data
from pinn.physics import LCDMGrowthReference, OMEGA_M0, H0_FID, SIGMA8_0

RESULTS_BASE = os.path.join(os.path.dirname(__file__), "results")
OUT_DIR      = os.path.join(RESULTS_BASE, "figures_combined")
DATA_FILE    = os.path.join(os.path.dirname(__file__), "data/fsigma8_data.txt")

DOUBLE_COL = 7.1

COLOR_H0DN  = "tab:blue"
COLOR_SH0ES = "tab:orange"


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
        fig = plt.figure()
        fig.text(0.5, 0.5, r"$x$")
        fig.canvas.draw()
        plt.close(fig)
    except Exception:
        matplotlib.rcParams.update({
            "text.usetex": False,
            "mathtext.fontset": "cm",
            "font.family": "serif",
            "font.size": 9,
        })


def plot_band_filled(ax, z, mean, std, color, label, alpha1=0.50, alpha2=0.25):
    ax.fill_between(z, mean - 2*std, mean + 2*std, color=color, alpha=alpha2, linewidth=0)
    ax.fill_between(z, mean - std,   mean + std,   color=color, alpha=alpha1, linewidth=0)
    ax.plot(z, mean, color=color, lw=2.0, label=label)


def plot_band_hatched(ax, z, mean, std, color, label, hatch="//"):
    ax.fill_between(z, mean - 2*std, mean + 2*std,
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch, alpha=0.6)
    ax.fill_between(z, mean - std, mean + std,
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch*2, alpha=0.8)
    ax.plot(z, mean, color=color, lw=2.0, linestyle="--", label=label)


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    agg_h0dn  = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_H0dN",  "ensemble_aggregate.npz"))
    agg_sh0es = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_SH0ES", "ensemble_aggregate.npz"))

    z_obs, fs8_obs, sigma_fs8 = load_fsigma8_data(DATA_FILE)

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))

    # H0dN prior: filled bands
    plot_band_filled(ax,
                     agg_h0dn["z_grid"],
                     agg_h0dn["fs8_mean"],
                     agg_h0dn["fs8_std"],
                     color=COLOR_H0DN,
                     label=r"H0dN prior")

    # SH0ES prior: hatched bands
    plot_band_hatched(ax,
                      agg_sh0es["z_grid"],
                      agg_sh0es["fs8_mean"],
                      agg_sh0es["fs8_std"],
                      color=COLOR_SH0ES,
                      label=r"SH0ES prior")

    # Data
    ax.errorbar(z_obs, fs8_obs, yerr=sigma_fs8,
                fmt="o", ms=3, color="k",
                ecolor="gray", elinewidth=0.8, capsize=1.5,
                label="RSD compilation", zorder=5)

    # LCDM+GR reference
    ref = LCDMGrowthReference(z_min=0.0, z_max=2.0,
                               omega_m0=OMEGA_M0, h0_fid=H0_FID, sigma8_0=SIGMA8_0)
    z_lcdm = np.linspace(0.0, 2.0, 500)
    with torch.no_grad():
        _, fs8_lcdm = ref(torch.tensor(z_lcdm, dtype=torch.float32).reshape(-1, 1))
    ax.plot(z_lcdm, fs8_lcdm.numpy().flatten(), ":", color="k", lw=1.2,
            label=r"$\Lambda$CDM+GR")

    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$f\sigma_8(z)$")
    ax.legend(bbox_to_anchor=(1.0, 0.9), loc="upper right", frameon=False)
    fig.tight_layout()

    path = os.path.join(OUT_DIR, "fig_fs8_prior_comparison.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
