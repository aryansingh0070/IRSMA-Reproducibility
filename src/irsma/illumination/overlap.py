"""Defect-subspace overlap diagnostic (Open Technical Question #5)."""

import numpy as np
import torch
import torch.nn.functional as F

from irsma.illumination.calibration import CalibrationState, apply_projection


def compute_defect_subspace_overlap(
    anom_feats: torch.Tensor,   # (N_anom, H, W, D) unprojected
    anom_masks: np.ndarray,     # (N_anom, H_in, W_in) binary
    state: CalibrationState,
) -> dict[str, float]:
    """Measure fraction of defect residual energy lying in the estimated illumination subspace."""
    if anom_feats.shape[0] == 0:
        return {"mean_overlap_ratio": float("nan"), "retained_energy_ratio": float("nan"), "n_defect_patches": 0}

    x = anom_feats.detach().cpu().float()
    n, h, w, d = x.shape
    gh, gw = state.basis_grid_h, state.basis_grid_w
    bh, bw = h // gh, w // gw

    # Downsample binary masks to patch grid (H, W)
    m_t = torch.from_numpy(anom_masks).float().unsqueeze(1)  # (N, 1, H_in, W_in)
    m_patch = F.adaptive_max_pool2d(m_t, (h, w)).squeeze(1) > 0.5  # (N, H, W)
    n_def = int(m_patch.sum().item())
    if n_def == 0:
        return {"mean_overlap_ratio": float("nan"), "retained_energy_ratio": float("nan"), "n_defect_patches": 0}

    delta_anom = x - state.f_bar.unsqueeze(0)  # (N, H, W, D)
    u_map = state.u_basis.reshape(gh, gw, d, state.rank)
    if gh != h or gw != w:
        u_map = u_map.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)

    coords = torch.einsum("nhwd,hwdr->nhwr", delta_anom, u_map)
    sub_energy = (coords ** 2).sum(dim=-1)  # (N, H, W)
    tot_energy = (delta_anom ** 2).sum(dim=-1).clamp_min(1e-12)  # (N, H, W)
    overlap = (sub_energy / tot_energy)[m_patch]

    # Retained energy after soft symmetric projection
    x_proj = apply_projection(x, state)
    f_bar_proj = apply_projection(state.f_bar.unsqueeze(0), state).squeeze(0)
    proj_delta = x_proj - f_bar_proj.unsqueeze(0)
    ret_energy = (proj_delta ** 2).sum(dim=-1)
    retained = (ret_energy / tot_energy)[m_patch]

    return {
        "mean_overlap_ratio": float(overlap.mean().item()),
        "std_overlap_ratio": float(overlap.std().item()) if n_def > 1 else 0.0,
        "retained_energy_ratio": float(retained.mean().item()),
        "n_defect_patches": n_def,
    }
