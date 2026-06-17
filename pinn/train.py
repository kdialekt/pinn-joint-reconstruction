"""Training loop for a single ensemble member."""
import os

import torch

from .physics import physics_loss, sample_collocation_points
from .utils import save_checkpoint, member_dir


def compute_data_losses(model, data):
    """
    Normalized-L1 data losses for both heads.

    The backbone is evaluated once on the concatenation of the H(z) and fsigma8(z)
    redshifts (features are then split and routed to their respective heads), and
    once more inside physics_loss() on the collocation points -- i.e. twice per
    training step, with no caching, so autograd always sees a fresh full graph.
    """
    z_combined = torch.cat([data.z_h, data.z_fs8], dim=0)
    features = model.backbone(model.normalize(z_combined))
    n_h = data.z_h.shape[0]

    H_pred = model.scale_H(model.h_head(features[:n_h]))
    fs8_pred = model.scale_fs8(model.fs8_head(features[n_h:]))

    L_data_H = torch.mean(torch.abs(H_pred - data.H) / data.sigma_H)
    L_data_fs8 = torch.mean(torch.abs(fs8_pred - data.fs8) / data.sigma_fs8)
    return L_data_H, L_data_fs8


def train(model, data, config, member_id, device=None, verbose=True):
    """Train a single PINN ensemble member. Returns the per-epoch loss history dict."""
    device = device or torch.device("cpu")
    model.to(device)

    train_cfg = config["training"]
    phys_cfg = config["physics"]
    out_cfg = config["output"]

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min",
        patience=train_cfg["lr_patience"], factor=train_cfg["lr_factor"],
    )

    lam = phys_cfg["lambda_physics"]
    n_coll = phys_cfg["n_collocation"]
    z_min, z_max = phys_cfg["z_min"], phys_cfg["z_max"]

    history = {"epoch": [], "L_data_H": [], "L_data_fs8": [], "L_physics": [], "L_total": [], "lr": []}

    out_dir = member_dir(out_cfg["results_dir"], member_id)
    os.makedirs(out_dir, exist_ok=True)

    log_every = train_cfg.get("log_every", 1000)
    save_every = out_cfg["save_every"]
    n_epochs = train_cfg["n_epochs"]

    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()

        L_data_H, L_data_fs8 = compute_data_losses(model, data)

        z_coll = sample_collocation_points(n_coll, z_min, z_max, device=device)
        L_physics = physics_loss(
            model, z_coll,
            omega_m0=phys_cfg["omega_m0"],
            sigma8_0=phys_cfg["sigma8_0"],
            h0_fid=phys_cfg["h0_fiducial"],
        )

        L_total = L_data_H + L_data_fs8 + lam * L_physics
        L_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        L_data_H_val = L_data_H.item()
        L_data_fs8_val = L_data_fs8.item()
        L_physics_val = L_physics.item()
        L_total_val = L_total.item()

        scheduler.step(L_total_val)

        current_lr = optimizer.param_groups[0]["lr"]
        history["epoch"].append(epoch)
        history["L_data_H"].append(L_data_H_val)
        history["L_data_fs8"].append(L_data_fs8_val)
        history["L_physics"].append(L_physics_val)
        history["L_total"].append(L_total_val)
        history["lr"].append(current_lr)

        if verbose and (epoch % log_every == 0 or epoch == 1):
            print(
                f"[member {member_id:03d}] epoch {epoch:6d}/{n_epochs} | "
                f"L_data_H={L_data_H_val:.5e}  L_data_fs8={L_data_fs8_val:.5e}  "
                f"L_physics={L_physics_val:.5e}  L_total={L_total_val:.5e}  "
                f"lr={current_lr:.2e}"
            )

        if epoch % save_every == 0 or epoch == n_epochs:
            ckpt_path = os.path.join(out_dir, f"checkpoint_epoch_{epoch:06d}.pt")
            save_checkpoint(model, optimizer, epoch, history, ckpt_path)

    final_path = os.path.join(out_dir, "final.pt")
    save_checkpoint(model, optimizer, n_epochs, history, final_path)
    return history
