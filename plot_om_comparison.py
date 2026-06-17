#!/usr/bin/env python3
"""Overlay Om(z) null test for H0dN and SH0ES prior runs on one plot."""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from null_tests import om_diagnostic

RESULTS_BASE = os.path.join(os.path.dirname(__file__), "results")
OUT_DIR      = os.path.join(RESULTS_BASE, "figures_combined")

DOUBLE_COL   = 7.1
OMEGA_M0_FID = 0.3
OMEGA_M0_PLANCK = 0.315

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


def compute_om(z_grid, H_ensemble):
    mask = z_grid > 1e-3
    Om_members = om_diagnostic(z_grid[None, :], H_ensemble)
    Om_mean = np.full(z_grid.shape, np.nan)
    Om_std  = np.full(z_grid.shape, np.nan)
    Om_mean[mask] = Om_members[:, mask].mean(axis=0)
    Om_std[mask]  = Om_members[:, mask].std(axis=0)
    return Om_mean, Om_std, mask


def plot_band_filled(ax, z, mean, std, mask, color, label, alpha1=0.35, alpha2=0.18):
    ax.fill_between(z[mask], mean[mask] - 2*std[mask], mean[mask] + 2*std[mask],
                    color=color, alpha=alpha2, linewidth=0)
    ax.fill_between(z[mask], mean[mask] - std[mask], mean[mask] + std[mask],
                    color=color, alpha=alpha1, linewidth=0)
    ax.plot(z[mask], mean[mask], color=color, lw=1.5, label=label)


def plot_band_hatched(ax, z, mean, std, mask, color, label, hatch="//"):
    ax.fill_between(z[mask], mean[mask] - 2*std[mask], mean[mask] + 2*std[mask],
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch, alpha=0.6)
    ax.fill_between(z[mask], mean[mask] - std[mask], mean[mask] + std[mask],
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch*2, alpha=0.8)
    ax.plot(z[mask], mean[mask], color=color, lw=1.5, linestyle="--", label=label)


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    agg_h0dn  = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_H0dN",  "ensemble_aggregate.npz"))
    agg_sh0es = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_SH0ES", "ensemble_aggregate.npz"))

    z_grid = agg_h0dn["z_grid"]

    Om_mean_h0dn,  Om_std_h0dn,  mask = compute_om(z_grid, agg_h0dn["H_ensemble"])
    Om_mean_sh0es, Om_std_sh0es, _    = compute_om(z_grid, agg_sh0es["H_ensemble"])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))

    plot_band_filled(ax, z_grid, Om_mean_h0dn,  Om_std_h0dn,  mask,
                     COLOR_H0DN,  r"H0dN prior")
    plot_band_hatched(ax, z_grid, Om_mean_sh0es, Om_std_sh0es, mask,
                      COLOR_SH0ES, r"SH0ES prior")

    ax.axhline(OMEGA_M0_PLANCK, color="k", ls="--", lw=1.2,
               label=rf"Planck 2018")

    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$\mathrm{Om}(z)$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()

    path = os.path.join(OUT_DIR, "fig_Om_prior_comparison.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
