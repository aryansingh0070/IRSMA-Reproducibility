"""Query scoring, neighborhood matching, upsampling, Gaussian smoothing, and memory accounting."""

import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


def score_query_map(
    query_feat: torch.Tensor,          # (1, H, W, D) projected
    mem_grid: list[list[torch.Tensor]],
    input_size: int = 336,
    sigma_px: float = 4.0,
    neighborhood_radius: int = 1,
    pooling: str = "max",
) -> tuple[float, torch.Tensor]:
    """Compute image anomaly score and upsampled (H_in, W_in) anomaly map."""
    q = query_feat.squeeze(0)  # (H, W, D)
    h, w, d = q.shape
    gh, gw = len(mem_grid), len(mem_grid[0])

    # Global coreset fallback (gh=1, gw=1)
    if gh == 1 and gw == 1:
        bank = mem_grid[0][0]  # (B, D)
        dists = torch.cdist(q.reshape(-1, d), bank).min(dim=1).values
        a_map = dists.reshape(h, w)
    else:
        bh, bw = h // gh, w // gw
        a_map = torch.full((h, w), float("inf"), dtype=torch.float32)
        for r_idx in range(h):
            rg = r_idx // bh
            r0, r1 = max(0, rg - neighborhood_radius), min(gh - 1, rg + neighborhood_radius)
            for c_idx in range(w):
                cg = c_idx // bw
                c0, c1 = max(0, cg - neighborhood_radius), min(gw - 1, cg + neighborhood_radius)
                nbrs = [mem_grid[rr][cc] for rr in range(r0, r1 + 1) for cc in range(c0, c1 + 1) if mem_grid[rr][cc].shape[0] > 0]
                if not nbrs:
                    continue
                bank = torch.cat(nbrs, dim=0)
                dist = torch.cdist(q[r_idx, c_idx : c_idx + 1], bank).min().item()
                a_map[r_idx, c_idx] = dist
        # Handle any unpopulated region if budget was ultra-sparse
        if torch.isinf(a_map).any():
            all_banks = [mem_grid[rr][cc] for rr in range(gh) for cc in range(gw) if mem_grid[rr][cc].shape[0] > 0]
            fallback = torch.cat(all_banks, dim=0)
            inf_mask = torch.isinf(a_map)
            a_map[inf_mask] = torch.cdist(q[inf_mask], fallback).min(dim=1).values

    # Bilinear upsample + Gaussian smoothing in upsampled pixel units
    a_up = F.interpolate(
        a_map.unsqueeze(0).unsqueeze(0),
        size=(input_size, input_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze().numpy()
    a_smooth = torch.from_numpy(gaussian_filter(a_up, sigma=sigma_px))

    if pooling == "max":
        img_score = float(a_smooth.max().item())
    elif pooling == "top1pct":
        k_top = max(1, int(0.01 * a_smooth.numel()))
        img_score = float(a_smooth.reshape(-1).topk(k_top).values.mean().item())
    else:
        raise ValueError(f"Unknown pooling: {pooling}")

    return img_score, a_smooth


def compute_memory_bytes(
    b_effective: int,
    d: int,
    basis_grid_h: int,
    basis_grid_w: int,
    rank: int,
    grid_h: int,
    grid_w: int,
    dtype_bytes: int = 4,
    calib_dtype_bytes: int | None = None,
    f_bar_grid_h: int | None = None,
    f_bar_grid_w: int | None = None,
) -> dict[str, float]:
    """Exact byte accounting for prototypes + projection basis + mean/alpha metadata."""
    cb = calib_dtype_bytes if calib_dtype_bytes is not None else dtype_bytes
    fh = f_bar_grid_h if f_bar_grid_h is not None else grid_h
    fw = f_bar_grid_w if f_bar_grid_w is not None else grid_w
    proto_bytes = b_effective * d * dtype_bytes
    basis_bytes = (basis_grid_h * basis_grid_w * d * rank) * cb
    meta_bytes = (fh * fw * d + grid_h * grid_w) * cb  # f_bar + alpha
    total_bytes = proto_bytes + basis_bytes + meta_bytes
    return {
        "proto_mb": proto_bytes / (1024 ** 2),
        "basis_mb": basis_bytes / (1024 ** 2),
        "meta_mb": meta_bytes / (1024 ** 2),
        "total_mb": total_bytes / (1024 ** 2),
    }
