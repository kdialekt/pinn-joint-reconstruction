import torch

from pinn.physics import (
    LCDMGrowthReference,
    physics_loss,
    sample_collocation_points,
    lcdm_H,
    lcdm_omega_m,
    dg_dlna,
    OMEGA_M0,
    H0_FID,
)


def test_physics_loss_lcdm():
    """Exact GR+LCDM H(z), fsigma8(z) curves should give a near-zero physics residual."""
    ref = LCDMGrowthReference(z_min=0.0, z_max=2.5)
    torch.manual_seed(0)
    z_coll = sample_collocation_points(2000, 0.0, 2.5)

    loss = physics_loss(ref, z_coll)
    assert loss.item() < 1e-6


def test_autograd_chain_rule():
    """
    d(ln H^2)/d(ln a) computed via autograd must match the analytical derivative
    for H(z) = H0 * sqrt(Om0 (1+z)^3 + OmegaLambda): the exact LCDM background
    identity d(ln H^2)/d(ln a) = -3 * Omega_m(a).
    """
    z = torch.linspace(0.01, 2.5, 200).reshape(-1, 1).requires_grad_(True)
    H = lcdm_H(z, H0=H0_FID, omega_m0=OMEGA_M0)
    lnH2 = 2.0 * torch.log(H)

    dlnH2_dlna_autograd = dg_dlna(lnH2, z)

    with torch.no_grad():
        a = 1.0 / (1.0 + z)
        dlnH2_dlna_analytic = -3.0 * lcdm_omega_m(a, OMEGA_M0)

    assert torch.allclose(dlnH2_dlna_autograd.detach(), dlnH2_dlna_analytic, atol=1e-4)
