"""Linear growth ODE (GR, flat LambdaCDM background) and physics loss.

No cosmology libraries are used -- everything is implemented from scratch.
"""
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

# Fixed fiducial parameters (proof-of-concept)
OMEGA_M0 = 0.3
SIGMA8_0 = 0.8
H0_FID = 70.0


def lcdm_H(z, H0=H0_FID, omega_m0=OMEGA_M0):
    """Flat LambdaCDM Hubble parameter H(z) = H0 * sqrt(Om0 (1+z)^3 + (1 - Om0))."""
    return H0 * torch.sqrt(omega_m0 * (1.0 + z) ** 3 + (1.0 - omega_m0))


def lcdm_omega_m(a, omega_m0=OMEGA_M0):
    """Omega_m(a) = Om0 a^-3 / (Om0 a^-3 + (1 - Om0)) for a flat LCDM background."""
    inv_a3 = a ** -3
    return omega_m0 * inv_a3 / (omega_m0 * inv_a3 + (1.0 - omega_m0))


def dg_dlna(g, z):
    """
    d g / d(ln a) via autograd, for g = g(z) with z.requires_grad_(True).

    Chain rule:  a = 1/(1+z)  =>  ln a = -ln(1+z)
                 d(ln a)/dz = -1/(1+z) = -a
                 =>  dz/d(ln a) = -(1+z)
                 =>  dg/d(ln a) = (dg/dz) * dz/d(ln a) = -(1+z) * dg/dz
    """
    dg_dz = torch.autograd.grad(g.sum(), z, create_graph=True, retain_graph=True)[0]
    return dg_dz * (-(1.0 + z))


def growth_ode_residual(z, H, f, omega_m0=OMEGA_M0, h0_fid=H0_FID):
    """
    Residual of the linear growth ODE (GR, flat LCDM background) at redshifts z,
    given differentiable H(z) and f(z) = fsigma8(z) / sigma8_fiducial, with
    z.requires_grad_(True):

        df/d(ln a) + f^2 + [2 + (1/2) d(ln H^2)/d(ln a)] f - (3/2) Omega_m(a) = 0
    """
    lnH2 = 2.0 * torch.log(H)
    dlnH2_dlna = dg_dlna(lnH2, z)
    df_dlna = dg_dlna(f, z)

    Omega_m_a = omega_m0 * (1.0 + z) ** 3 * (h0_fid / H) ** 2

    return df_dlna + f ** 2 + (2.0 + 0.5 * dlnH2_dlna) * f - 1.5 * Omega_m_a


def physics_loss(model, z_coll, omega_m0=OMEGA_M0, sigma8_0=SIGMA8_0, h0_fid=H0_FID):
    """Mean squared growth-ODE residual at collocation points z_coll, shape [N, 1]."""
    z_coll = z_coll.clone().detach().requires_grad_(True)
    H_pred, fs8_pred = model(z_coll)
    f = fs8_pred / sigma8_0
    residual = growth_ode_residual(z_coll, H_pred, f, omega_m0=omega_m0, h0_fid=h0_fid)
    return torch.mean(residual ** 2)


def sample_collocation_points(n, z_min, z_max, device=None):
    """Uniformly resample n collocation redshifts in [z_min, z_max]."""
    return torch.rand(n, 1, device=device) * (z_max - z_min) + z_min


class _CubicSplineFn:
    """Cubic-spline evaluator, differentiable w.r.t. its (torch) input via Horner's method."""

    def __init__(self, x, y):
        cs = CubicSpline(x, y, bc_type="natural")
        self._x = torch.tensor(np.asarray(x), dtype=torch.float32)
        self._c = torch.tensor(np.asarray(cs.c), dtype=torch.float32)  # [4, n_intervals]

    def __call__(self, z):
        shape = z.shape
        zf = z.reshape(-1)
        idx = torch.searchsorted(self._x, zf.detach(), right=True) - 1
        idx = idx.clamp(0, self._x.numel() - 2)
        dx = zf - self._x[idx]
        c = self._c[:, idx]
        val = ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3]
        return val.reshape(shape)


class LCDMGrowthReference:
    """
    Numerically-exact GR+LambdaCDM solution of the growth ODE for the fiducial
    parameters, exposed as a callable z -> (H, fsigma8) so it can be passed
    directly to physics_loss() as a drop-in `model`.

    f(z) is obtained by integrating the growth ODE itself (in ln a) from deep
    matter domination -- where f -> 1 -- down to z = 0, using the exact LCDM
    identity d(ln H^2)/d(ln a) = -3 Omega_m(a). The numerical solution is then
    represented by a smooth cubic spline so it is differentiable in torch.

    This is also used to overlay the LambdaCDM+GR prediction on the fsigma8(z) figure.
    """

    def __init__(self, z_min=0.0, z_max=2.5, omega_m0=OMEGA_M0, h0_fid=H0_FID,
                 sigma8_0=SIGMA8_0, z_init=100.0, n_grid=4000):
        self.omega_m0 = omega_m0
        self.h0_fid = h0_fid
        self.sigma8_0 = sigma8_0

        a_init = 1.0 / (1.0 + z_init)
        lna_init, lna_final = np.log(a_init), 0.0

        def rhs(lna, f):
            a = np.exp(lna)
            Om_a = lcdm_omega_m(a, omega_m0)
            dlnH2_dlna = -3.0 * Om_a  # exact LCDM background identity
            return [-(f[0] ** 2 + (2.0 + 0.5 * dlnH2_dlna) * f[0] - 1.5 * Om_a)]

        sol = solve_ivp(
            rhs, [lna_init, lna_final], [1.0],
            method="RK45", rtol=1e-10, atol=1e-12, dense_output=True,
        )

        lna_grid = np.linspace(lna_init, lna_final, n_grid)
        f_grid = sol.sol(lna_grid)[0]
        z_grid = 1.0 / np.exp(lna_grid) - 1.0

        order = np.argsort(z_grid)
        z_sorted, f_sorted = z_grid[order], f_grid[order]

        lo = max(z_min - 0.05, float(z_sorted.min()))
        hi = min(z_max + 0.05, float(z_sorted.max()))
        mask = (z_sorted >= lo) & (z_sorted <= hi)
        self._f_spline = _CubicSplineFn(z_sorted[mask], f_sorted[mask])

    def f(self, z):
        """Growth rate f(z) = d ln D / d ln a (differentiable torch tensor)."""
        return self._f_spline(z)

    def __call__(self, z):
        H = lcdm_H(z, H0=self.h0_fid, omega_m0=self.omega_m0)
        fs8 = self.sigma8_0 * self.f(z)
        return H, fs8
