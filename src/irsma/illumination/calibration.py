"""Illumination-response SVD estimation and symmetric sensitivity-gated projection."""

from dataclasses import dataclass
import torch


@dataclass
class CalibrationState:
    f_bar: torch.Tensor          # (H, W, D) nominal support mean
    u_basis: torch.Tensor        # (G_basis, D, r) orthonormal illumination basis
    alpha: torch.Tensor          # (H, W) gating weights in (0, 1)
    s_raw: torch.Tensor          # (H, W) raw Frobenius sensitivity
    s_tilde: torch.Tensor        # (H, W) min-max normalized sensitivity in [0, 1]
    grid_h: int
    grid_w: int
    basis_grid_h: int
    basis_grid_w: int
    rank: int


def _pool_to_blocks(x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Average (..., H, W, D) tensor into (..., gh, gw, D) spatial blocks."""
    h, w = x.shape[-3], x.shape[-2]
    if gh == h and gw == w:
        return x
    assert h % gh == 0 and w % gw == 0, f"Grid ({h},{w}) not divisible by ({gh},{gw})"
    bh, bw = h // gh, w // gw
    prefix = x.shape[:-3]
    d = x.shape[-1]
    return x.reshape(*prefix, gh, bh, gw, bw, d).mean(dim=(-4, -2))


def fit_calibration(
    support_feats: torch.Tensor,      # (K, H, W, D)
    probe_feats: torch.Tensor,        # (K, M, H, W, D)
    rank: int = 2,
    tau_s: float = 1.0,
    basis_grid: tuple[int, int] | None = None,
    use_gating: bool = True,
) -> CalibrationState:
    """Estimate centered probe-response SVD and symmetric gating on CPU float32."""
    sup = support_feats.detach().cpu().float()
    prb = probe_feats.detach().cpu().float()
    k, m, h, w, d = prb.shape
    gh, gw = basis_grid if basis_grid is not None else (h, w)

    f_bar = sup.mean(dim=0)  # (H, W, D)
    # Residuals relative to unperturbed support image: (K, M, H, W, D)
    res_cell = prb - sup.unsqueeze(1)

    # Cell-level sensitivity s_p = (1 / KM) ||Delta_p||_F^2 (after centering across probes)
    res_cell_flat = res_cell.reshape(k * m, h, w, d)
    res_cell_centered = res_cell_flat - res_cell_flat.mean(dim=0, keepdim=True)
    s_raw = (res_cell_centered ** 2).sum(dim=-1).mean(dim=0)  # (H, W)

    # Robust support-only median/IQR normalization for gating alpha_p
    s_flat = s_raw.reshape(-1)
    med = torch.median(s_flat)
    q75 = torch.quantile(s_flat, 0.75)
    q25 = torch.quantile(s_flat, 0.25)
    iqr = q75 - q25
    s_hat = torch.clamp((s_raw - med) / (iqr + 1e-8), -3.0, 3.0)
    if use_gating:
        alpha = torch.sigmoid(s_hat / tau_s)
    else:
        alpha = torch.ones_like(s_raw)

    s_min, s_max = s_raw.min(), s_raw.max()
    s_tilde = (s_raw - s_min) / (s_max - s_min + 1e-8)

    # Compute SVD at either per-cell (gh=H, gw=W) or block-shared (gh<H, gw<W) granularity
    # Keep all samples in block if block-shared so sample count is (K*M*bh*bw)
    if gh == h and gw == w:
        delta = res_cell_centered.permute(1, 2, 0, 3).reshape(h * w, k * m, d)  # (G_b, KM, D)
    else:
        bh, bw = h // gh, w // gw
        # (K*M, gh, bh, gw, bw, D) -> (gh, gw, K*M*bh*bw, D)
        blk = res_cell_flat.reshape(k * m, gh, bh, gw, bw, d).permute(1, 3, 0, 2, 4, 5)
        blk = blk.reshape(gh * gw, k * m * bh * bw, d)
        delta = blk - blk.mean(dim=1, keepdim=True)

    n_samples = delta.shape[1]
    r_eff = min(rank, n_samples, d)
    # Thin SVD on CPU float32
    _, _, vh = torch.linalg.svd(delta, full_matrices=False)  # vh: (G_b, q, D)
    u_basis = vh[:, :r_eff, :].transpose(-2, -1).contiguous()  # (G_b, D, r_eff)

    return CalibrationState(
        f_bar=f_bar,
        u_basis=u_basis,
        alpha=alpha,
        s_raw=s_raw,
        s_tilde=s_tilde,
        grid_h=h,
        grid_w=w,
        basis_grid_h=gh,
        basis_grid_w=gw,
        rank=r_eff,
    )


def compress_calibration_state(
    state: CalibrationState,
    pool_f_bar: bool = True,
    use_fp16: bool = True,
) -> CalibrationState:
    """Optionally compress f_bar (to basis_grid) and cast basis/meta to float16 for storage."""
    f_bar = state.f_bar
    if pool_f_bar and (state.basis_grid_h != state.grid_h or state.basis_grid_w != state.grid_w):
        bh = state.grid_h // state.basis_grid_h
        bw = state.grid_w // state.basis_grid_w
        f_bar_blk = _pool_to_blocks(f_bar, state.basis_grid_h, state.basis_grid_w)
        f_bar = f_bar_blk.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
    if use_fp16:
        f_bar = f_bar.half().float()
        u_basis = state.u_basis.half().float()
        alpha = state.alpha.half().float()
    else:
        u_basis = state.u_basis
        alpha = state.alpha
    return CalibrationState(
        f_bar=f_bar,
        u_basis=u_basis,
        alpha=alpha,
        s_raw=state.s_raw,
        s_tilde=state.s_tilde,
        grid_h=state.grid_h,
        grid_w=state.grid_w,
        basis_grid_h=state.basis_grid_h,
        basis_grid_w=state.basis_grid_w,
        rank=state.rank,
    )


def apply_projection(feats: torch.Tensor, state: CalibrationState) -> torch.Tensor:
    """Apply identical symmetric operator P_p(x) = x - alpha_p U_{p,r} U_{p,r}^T (x - f_bar_p)."""
    x = feats.detach().cpu().float()
    b, h, w, d = x.shape
    gh, gw = state.basis_grid_h, state.basis_grid_w
    bh, bw = h // gh, w // gw

    diff = x - state.f_bar.unsqueeze(0)  # (B, H, W, D)
    # Map each cell to its basis index (gh, gw)
    u_map = state.u_basis.reshape(gh, gw, d, state.rank)
    if gh != h or gw != w:
        u_map = u_map.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)  # (H, W, D, r)

    # proj = U (U^T diff)
    coords = torch.einsum("bhwd,hwdr->bhwr", diff, u_map)
    proj = torch.einsum("bhwr,hwdr->bhwd", coords, u_map)
    return x - state.alpha.unsqueeze(0).unsqueeze(-1) * proj
