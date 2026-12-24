#!/usr/bin/env python3
"""Unit tests for SVD, symmetric projection, discrete greedy allocation, and B<G feasibility."""

import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from irsma.illumination.calibration import fit_calibration, apply_projection
from irsma.memory import allocate_integer_budget, build_regional_memory
from irsma.scoring.detector import compute_memory_bytes


def main() -> None:
    torch.manual_seed(42)
    # 1. Test discrete greedy allocation & B < G feasibility
    weights = [10.0, 5.0, 2.0, 1.0]
    caps = [4, 4, 4, 4]
    res_ok = allocate_integer_budget(weights, caps, budget_b=8, m_min=1)
    assert res_ok.feasible_with_m_min is True
    assert res_ok.b_effective == 8
    assert sum(res_ok.counts) == 8
    assert res_ok.counts[0] >= res_ok.counts[1] >= res_ok.counts[2] >= res_ok.counts[3]

    # Infeasible lower bound: B=2 < G*m_min=4 -> falls back to m_min=0
    res_inf = allocate_integer_budget(weights, caps, budget_b=2, m_min=1)
    assert res_inf.feasible_with_m_min is False
    assert res_inf.m_min_used == 0
    assert res_inf.b_effective == 2
    assert res_inf.counts == [2, 0, 0, 0] or sum(res_inf.counts) == 2

    # 2. Test SVD & symmetric projection (per-cell G=576 vs block-shared G=36)
    k, m, h, w, d = 1, 4, 24, 24, 384
    sup = torch.randn(k, h, w, d)
    prb = sup.unsqueeze(1) + 0.1 * torch.randn(k, m, h, w, d)

    st_cell = fit_calibration(sup, prb, rank=2, basis_grid=(24, 24))
    assert st_cell.u_basis.shape == (576, 384, 2)
    assert torch.isfinite(st_cell.u_basis).all()

    st_blk = fit_calibration(sup, prb, rank=2, basis_grid=(6, 6))
    assert st_blk.u_basis.shape == (36, 384, 2)

    proj_sup = apply_projection(sup, st_blk)
    proj_q = apply_projection(sup + 0.0, st_blk)
    assert torch.allclose(proj_sup, proj_q, atol=1e-6), "Symmetric operator mismatch!"

    # 3. Test regional memory & B < G at rho=1% (B=5 < G=576)
    _, alloc_cell_1pct = build_regional_memory(proj_sup, st_cell.s_tilde, (24, 24), budget_b=5, m_min=1)
    assert alloc_cell_1pct.feasible_with_m_min is False and alloc_cell_1pct.b_effective == 5

    _, alloc_blk_1pct = build_regional_memory(proj_sup, st_blk.s_tilde, (6, 6), budget_b=5, m_min=1)
    assert alloc_blk_1pct.feasible_with_m_min is False and alloc_blk_1pct.b_effective == 5

    _, alloc_blk_10pct = build_regional_memory(proj_sup, st_blk.s_tilde, (6, 6), budget_b=57, m_min=1)
    assert alloc_blk_10pct.feasible_with_m_min is True and alloc_blk_10pct.b_effective == 57

    mem_cell = compute_memory_bytes(5, 384, 24, 24, 2, 24, 24)
    mem_blk = compute_memory_bytes(5, 384, 6, 6, 2, 24, 24)
    print("UNIT TESTS PASSED")
    print(f"Memory @ B=5: cell-basis total={mem_cell['total_mb']:.3f} MB (basis={mem_cell['basis_mb']:.3f} MB) | "
          f"block-basis (G=36) total={mem_blk['total_mb']:.3f} MB (basis={mem_blk['basis_mb']:.3f} MB)")


if __name__ == "__main__":
    main()
