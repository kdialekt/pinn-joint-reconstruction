#!/usr/bin/env python3
"""Overlay Om_fs8(z) null test for H0dN and SH0ES prior runs on one plot."""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from null_tests import (reconstruct_delta_m, om_fs8_diagnostic,
                        delta_m_lcdm, invert_om_fs8)

RESULTS_BASE    = os.path.join(os.path.dirname(__file__), "results")
OUT_DIR         = os.path.join(RESULTS_BASE, "figures_combined")

DOUBLE_COL      = 7.1
OMEGA_M0_FID    = 0.3
OMEGA_M0_PLANCK = 0.315
SIGMA8_0        = 0.8
W_PLANCK        = -1.028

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


def compute_omfs8(z_grid, fs8_ensemble, z_diag):
    Delta_m  = reconstruct_delta_m(z_grid, fs8_ensemble, SIGMA8_0)
    Delta_diag = np.stack(
        [np.interp(z_diag, z_grid, Delta_m[i]) for i in range(fs8_ensemble.shape[0])]
    )
    Om_members = om_fs8_diagnostic(z_diag, Delta_diag)
    Om_mean = np.nanmean(Om_members, axis=0)
    Om_std  = np.nanstd(Om_members,  axis=0)
    return Om_mean, Om_std


def plot_band_filled(ax, z, mean, std, color, label, alpha1=0.35, alpha2=0.18):
    ax.fill_between(z, mean - 2*std, mean + 2*std,
                    color=color, alpha=alpha2, linewidth=0)
    ax.fill_between(z, mean - std, mean + std,
                    color=color, alpha=alpha1, linewidth=0)
    ax.plot(z, mean, color=color, lw=1.5, label=label)


def plot_band_hatched(ax, z, mean, std, color, label, hatch="//"):
    ax.fill_between(z, mean - 2*std, mean + 2*std,
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch, alpha=0.6)
    ax.fill_between(z, mean - std, mean + std,
                    facecolor="none", edgecolor=color, linewidth=0.0,
                    hatch=hatch*2, alpha=0.8)
    ax.plot(z, mean, color=color, lw=1.5, linestyle="--", label=label)


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    agg_h0dn  = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_H0dN",  "ensemble_aggregate.npz"))
    agg_sh0es = np.load(os.path.join(RESULTS_BASE, "lambda_0.1_SH0ES", "ensemble_aggregate.npz"))

    z_grid = agg_h0dn["z_grid"]
    z_diag = np.linspace(0.05, 2.0, 60)

    print("Computing Om_fs8 for H0dN (root-finding, ~1 min)...")
    Om_mean_h0dn,  Om_std_h0dn  = compute_omfs8(z_grid, agg_h0dn["fs8_ensemble"],  z_diag)

    print("Computing Om_fs8 for SH0ES (root-finding, ~1 min)...")
    Om_mean_sh0es, Om_std_sh0es = compute_omfs8(z_grid, agg_sh0es["fs8_ensemble"], z_diag)

    # Reference curves
    a_ref      = 1.0 / (1.0 + z_diag)
    lcdm_curve = np.array([delta_m_lcdm(a, OMEGA_M0_FID) for a in a_ref])
    om_lcdm_ref = np.array([invert_om_fs8(z_diag[j], lcdm_curve[j]) for j in range(len(z_diag))])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))

    plot_band_filled(ax, z_diag, Om_mean_h0dn,  Om_std_h0dn,
                     COLOR_H0DN,  r"H0dN prior")
    plot_band_hatched(ax, z_diag, Om_mean_sh0es, Om_std_sh0es,
                      COLOR_SH0ES, r"SH0ES prior")

    ax.plot(z_diag, om_lcdm_ref, "k--", lw=1.2,
            label=rf"$\Lambda$CDM")

    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$\mathrm{Om}_{f\sigma_8}(z)$")
    ax.legend(loc="lower left",frameon=False, ncol=2)
    fig.tight_layout()

    path = os.path.join(OUT_DIR, "fig_Omfs8_prior_comparison.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
