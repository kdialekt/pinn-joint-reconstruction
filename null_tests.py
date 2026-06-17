#!/usr/bin/env python3
"""
Null tests: Om(z) and Om_{fsigma8}(z)

Computes the two model-independent null-test diagnostics from the aggregated
ensemble results, following Sec. 3.2 and 4.2 of arXiv:2111.11462.
Saves figures to results_dir/figures/.
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.special import hyp2f1
from scipy.optimize import brentq

sys.path.insert(0, os.path.abspath("."))
from pinn.utils import load_config

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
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

DOUBLE_COL = 7.1
SINGLE_COL = 3.5

# ---------------------------------------------------------------------------
# Om(z) diagnostic
# ---------------------------------------------------------------------------
def om_diagnostic(z, H):
    """Om(z) = [E(z)^2 - 1] / [(1+z)^3 - 1],  E(z) = H(z) / H(z=0)."""
    H0 = H[..., :1]
    E2 = (H / H0) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return (E2 - 1.0) / ((1.0 + z) ** 3 - 1.0)


def plot_om(z_grid, H_ensemble, omega_m0_fid, fig_dir, label=""):
    mask = z_grid > 1e-3
    Om_members = om_diagnostic(z_grid[None, :], H_ensemble)
    Om_mean = np.full(z_grid.shape, np.nan)
    Om_std  = np.full(z_grid.shape, np.nan)
    Om_mean[mask] = Om_members[:, mask].mean(axis=0)
    Om_std[mask]  = Om_members[:, mask].std(axis=0)

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))
    ax.fill_between(z_grid[mask],
                    Om_mean[mask] - 2 * Om_std[mask],
                    Om_mean[mask] + 2 * Om_std[mask],
                    color="tab:blue", alpha=0.18, linewidth=0, label=r"PINN $2\sigma$")
    ax.fill_between(z_grid[mask],
                    Om_mean[mask] - Om_std[mask],
                    Om_mean[mask] + Om_std[mask],
                    color="tab:blue", alpha=0.35, linewidth=0, label=r"PINN $1\sigma$")
    ax.plot(z_grid[mask], Om_mean[mask], color="tab:blue", lw=1.5, label="PINN mean")
    ax.axhline(omega_m0_fid, color="k", ls="--", lw=1.2,
               label=rf"$\Lambda$CDM ($\Omega_{{m0}}={omega_m0_fid}$)")

    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$\mathrm{Om}(z)$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()

    fname = f"fig5_Om_null_test{label}.pdf"
    path = os.path.join(fig_dir, fname)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")
    return Om_mean, Om_std


# ---------------------------------------------------------------------------
# Om_{fsigma8}(z) diagnostic
# ---------------------------------------------------------------------------
def delta_m_lcdm(a, omega_m0):
    """Eq. (4.6): flat ΛCDM linear growth factor, normalised to Delta_m(a=1)=1."""
    x = 1.0 - 1.0 / omega_m0
    num = a * hyp2f1(1.0 / 3.0, 1.0, 11.0 / 6.0, a ** 3 * x)
    den = hyp2f1(1.0 / 3.0, 1.0, 11.0 / 6.0, x)
    return num / den


def delta_m_wcdm(a, omega_m0, w):
    """Eq. (4.7): flat wCDM linear growth factor, normalised to Delta_m(a=1)=1."""
    x = 1.0 - 1.0 / omega_m0
    a1 = -1.0 / (3.0 * w)
    b1 = 0.5 - 1.0 / (2.0 * w)
    c1 = 1.0 - 5.0 / (6.0 * w)
    num = a * hyp2f1(a1, b1, c1, a ** (-3.0 * w) * x)
    den = hyp2f1(a1, b1, c1, x)
    return num / den


def reconstruct_delta_m(z, fs8, sigma8_0):
    """Integrate d(Delta_m)/d(ln a) = fsigma8/sigma8_0, Delta_m(z=0)=1."""
    a   = 1.0 / (1.0 + z)
    lna = np.log(a)
    integrand = fs8 / sigma8_0

    order    = np.argsort(lna)
    lna_s    = lna[order]
    integ_s  = integrand[..., order]

    step   = 0.5 * (integ_s[..., 1:] + integ_s[..., :-1]) * np.diff(lna_s)
    cumint = np.concatenate(
        [np.zeros(integ_s.shape[:-1] + (1,)), np.cumsum(step, axis=-1)], axis=-1
    )
    total    = cumint[..., -1:]
    delta_s  = 1.0 - (total - cumint)

    delta_m = np.empty_like(delta_s)
    delta_m[..., order] = delta_s
    return delta_m


def invert_om_fs8(z, delta_m_target, bracket=(0.02, 0.98)):
    """Root-find Omega_m0 s.t. delta_m_lcdm(a; Omega_m0) = delta_m_target."""
    a = 1.0 / (1.0 + z)
    lo, hi = bracket

    def root_fn(om0):
        return delta_m_lcdm(a, om0) - delta_m_target

    f_lo, f_hi = root_fn(lo), root_fn(hi)
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo * f_hi > 0:
        return np.nan
    return brentq(root_fn, lo, hi, xtol=1e-6)


def om_fs8_diagnostic(z, delta_m):
    flat = delta_m.reshape(-1, delta_m.shape[-1])
    out  = np.empty_like(flat)
    for i in range(flat.shape[0]):
        for j in range(flat.shape[-1]):
            out[i, j] = invert_om_fs8(z[j], flat[i, j])
    return out.reshape(delta_m.shape)


def plot_om_fs8(z_grid, fs8_ensemble, omega_m0_fid, sigma8_0,
                fig_dir, label="", w_planck=-1.028):
    Delta_m = reconstruct_delta_m(z_grid, fs8_ensemble, sigma8_0)

    z_diag     = np.linspace(0.05, 2.0, 60)
    Delta_diag = np.stack(
        [np.interp(z_diag, z_grid, Delta_m[i]) for i in range(fs8_ensemble.shape[0])]
    )

    print("  Running root-finding for Om_fs8 (may take ~1 min)...")
    Om_fs8_members = om_fs8_diagnostic(z_diag, Delta_diag)
    Om_fs8_mean = np.nanmean(Om_fs8_members, axis=0)
    Om_fs8_std  = np.nanstd(Om_fs8_members,  axis=0)

    # ΛCDM and wCDM reference curves
    a_ref      = 1.0 / (1.0 + z_diag)
    lcdm_curve = np.array([delta_m_lcdm(a, omega_m0_fid) for a in a_ref])
    wcdm_curve = np.array([delta_m_wcdm(a, omega_m0_fid, w_planck) for a in a_ref])
    # invert reference curves to get Om_fs8 for ΛCDM/wCDM
    om_lcdm_ref = np.array([invert_om_fs8(z_diag[j], lcdm_curve[j]) for j in range(len(z_diag))])
    om_wcdm_ref = np.array([invert_om_fs8(z_diag[j], wcdm_curve[j]) for j in range(len(z_diag))])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))
    ax.fill_between(z_diag,
                    Om_fs8_mean - 2 * Om_fs8_std,
                    Om_fs8_mean + 2 * Om_fs8_std,
                    color="tab:red", alpha=0.18, linewidth=0, label=r"PINN $2\sigma$")
    ax.fill_between(z_diag,
                    Om_fs8_mean - Om_fs8_std,
                    Om_fs8_mean + Om_fs8_std,
                    color="tab:red", alpha=0.35, linewidth=0, label=r"PINN $1\sigma$")
    ax.plot(z_diag, Om_fs8_mean, color="tab:red", lw=1.5, label="PINN mean")
    ax.plot(z_diag, om_lcdm_ref, "k--",  lw=1.2,
            label=rf"$\Lambda$CDM ($\Omega_{{m0}}={omega_m0_fid}$)")
    ax.plot(z_diag, om_wcdm_ref, "k:", lw=1.2,
            label=rf"$w$CDM ($w={w_planck}$)")

    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$\mathrm{Om}_{f\sigma_8}(z)$")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()

    fname = f"fig6_Omfs8_null_test{label}.pdf"
    path  = os.path.join(fig_dir, fname)
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")
    return Om_fs8_mean, Om_fs8_std


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(config_path="config.yaml", config=None):
    if config is None:
        config = load_config(config_path)

    setup_style()

    results_dir = config["output"]["results_dir"]
    fig_dir     = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    agg_path = os.path.join(results_dir, "ensemble_aggregate.npz")
    agg      = np.load(agg_path)
    z_grid        = agg["z_grid"]
    H_ensemble    = agg["H_ensemble"]
    fs8_ensemble  = agg["fs8_ensemble"]

    omega_m0 = config["physics"]["omega_m0"]
    sigma8_0 = config["physics"]["sigma8_0"]
    lam      = config["physics"]["lambda_physics"]
    prior    = config["data"].get("h0_prior") or "none"
    label    = f"_lam{lam}_prior{prior}"

    n = H_ensemble.shape[0]
    print(f"Loaded {n} ensemble members, z in [{z_grid[0]:.2f}, {z_grid[-1]:.2f}]")
    print(f"Lambda={lam}, H0 prior={prior}")

    print("Computing Om(z) null test...")
    plot_om(z_grid, H_ensemble, omega_m0, fig_dir, label=label)

    print("Computing Om_fs8(z) null test...")
    plot_om_fs8(z_grid, fs8_ensemble, omega_m0, sigma8_0, fig_dir, label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Null tests: Om(z) and Om_fs8(z)")
    parser.add_argument("--config",         default="config.yaml")
    parser.add_argument("--results_dir",    type=str,   default=None)
    parser.add_argument("--lambda_physics", type=float, default=None)
    parser.add_argument("--h0_prior",       type=str,   default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.results_dir is not None:
        config["output"]["results_dir"] = args.results_dir
    if args.lambda_physics is not None:
        config["physics"]["lambda_physics"] = args.lambda_physics
    if args.h0_prior is not None:
        config["data"]["h0_prior"] = args.h0_prior

    main(args.config, config=config)
