"""Controlled baselines and photometric normalization helpers for Phase 3."""

import numpy as np
from PIL import Image
import torch


def apply_clahe_batch(imgs: torch.Tensor) -> torch.Tensor:
    """Apply luminance histogram equalization (per-image) on (B, 3, H, W) in [0, 1] as naive baseline."""
    out = []
    for i in range(imgs.shape[0]):
        arr = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pil_ycbcr = Image.fromarray(arr, mode="RGB").convert("YCbCr")
        y, cb, cr = pil_ycbcr.split()
        y_np = np.asarray(y, dtype=np.uint8)
        hist, _ = np.histogram(y_np.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf_m = np.ma.masked_equal(cdf, 0)
        if cdf_m.max() > cdf_m.min():
            cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
            cdf_final = np.ma.filled(cdf_m, 0).astype(np.uint8)
            y_eq = Image.fromarray(cdf_final[y_np], mode="L")
        else:
            y_eq = y
        rgb_eq = Image.merge("YCbCr", (y_eq, cb, cr)).convert("RGB")
        t_eq = torch.from_numpy(np.asarray(rgb_eq, dtype=np.float32) / 255.0).permute(2, 0, 1)
        out.append(t_eq)
    return torch.stack(out, dim=0).to(imgs.device)


def fit_fastrecon_projector(support_bank: torch.Tensor, mu: float = 0.1) -> torch.Tensor:
    """FastRecon (Fang et al., ICCV 2023) closed-form ridge residual operator (D, D)."""
    # Residual = q - S^T (S S^T + mu I)^-1 S q = (I - S^T S (S^T S + mu I)^-1) q = mu (S^T S + mu I)^-1 q
    s = support_bank.detach().cpu().float()  # (N, D)
    d = s.shape[1]
    gram = s.t() @ s + mu * torch.eye(d, dtype=torch.float32)
    # P_res = mu * (S^T S + mu I)^-1 so ||P_res q||_2 == ||q - S^T w*||_2
    # Wait: q - S^T (S S^T + mu I)^-1 S q = mu (S^T S + mu I)^-1 q by Woodbury!
    p_res = mu * torch.linalg.solve(gram, torch.eye(d, dtype=torch.float32))
    return p_res  # (D, D)


def score_fastrecon_map(
    query_feat: torch.Tensor,   # (1, H, W, D)
    p_res: torch.Tensor,        # (D, D)
    input_size: int = 336,
    sigma_px: float = 4.0,
) -> tuple[float, torch.Tensor]:
    """Score query via FastRecon ridge reconstruction error."""
    import torch.nn.functional as F
    from scipy.ndimage import gaussian_filter

    q = query_feat.squeeze(0).detach().cpu().float()  # (H, W, D)
    res = torch.matmul(q, p_res.t())
    a_map = torch.linalg.norm(res, dim=-1)  # (H, W)
    a_up = F.interpolate(a_map.unsqueeze(0).unsqueeze(0), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze().numpy()
    a_smooth = torch.from_numpy(gaussian_filter(a_up, sigma=sigma_px))
    return float(a_smooth.max().item()), a_smooth


def fit_sparc_subspace(support_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SPARC (Han et al., 2026) per-cell cross-shot nuisance subspace (r = K - 1)."""
    sup = support_feats.detach().cpu().float()  # (K, H, W, D)
    k, h, w, d = sup.shape
    f_bar = sup.mean(dim=0)  # (H, W, D)
    if k < 2:
        return f_bar, torch.zeros((h * w, d, 0), dtype=torch.float32)
    delta = (sup - f_bar.unsqueeze(0)).permute(1, 2, 0, 3).reshape(h * w, k, d)
    _, _, vh = torch.linalg.svd(delta, full_matrices=False)
    r = k - 1
    u_sparc = vh[:, :r, :].transpose(-2, -1).contiguous()  # (H*W, D, r)
    return f_bar, u_sparc


def apply_sparc_projection(feats: torch.Tensor, f_bar: torch.Tensor, u_sparc: torch.Tensor) -> torch.Tensor:
    """Apply SPARC hard orthogonal projection (I - U U^T)(x - f_bar) + f_bar."""
    x = feats.detach().cpu().float()
    if u_sparc.shape[-1] == 0:
        return x
    b, h, w, d = x.shape
    u_map = u_sparc.reshape(h, w, d, -1)
    diff = x - f_bar.unsqueeze(0)
    coords = torch.einsum("bhwd,hwdr->bhwr", diff, u_map)
    proj = torch.einsum("bhwr,hwdr->bhwd", coords, u_map)
    return x - proj
