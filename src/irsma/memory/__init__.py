"""Discrete greedy marginal-utility spatial memory allocation and per-region coreset."""

import heapq
import math
from dataclasses import dataclass
import torch


@dataclass
class AllocationResult:
    counts: list[int]          # m_g per region
    capacities: list[int]      # n_g per region
    weights: list[float]       # w_g per region
    b_requested: int
    b_effective: int
    m_min_used: int
    feasible_with_m_min: bool


def greedy_coreset_indices(candidates: torch.Tensor, m: int, seed: int = 42) -> torch.Tensor:
    """Farthest-first greedy coreset selection on (N, D) candidates."""
    n = candidates.shape[0]
    if m <= 0:
        return torch.empty(0, dtype=torch.long)
    if m >= n:
        return torch.arange(n, dtype=torch.long)

    g = torch.Generator().manual_seed(seed)
    first = int(torch.randint(0, n, (1,), generator=g).item())
    selected = [first]
    min_dists = torch.cdist(candidates, candidates[first : first + 1]).squeeze(1)

    for _ in range(1, m):
        nxt = int(torch.argmax(min_dists).item())
        selected.append(nxt)
        d_new = torch.cdist(candidates, candidates[nxt : nxt + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, d_new)
    return torch.tensor(selected, dtype=torch.long)


def allocate_integer_budget(
    weights: list[float],
    capacities: list[int],
    budget_b: int,
    m_min: int = 1,
) -> AllocationResult:
    """Exact discrete greedy marginal-utility allocation for sum w_g log(1 + m_g)."""
    g_count = len(weights)
    total_cap = sum(capacities)
    b_eff = min(max(0, budget_b), total_cap)

    feasible = b_eff >= g_count * m_min and all(c >= m_min for c in capacities)
    m_min_used = m_min if feasible else 0

    counts = [m_min_used] * g_count
    remaining = b_eff - g_count * m_min_used

    # Max-heap via negative marginal utility: Delta_g(m) = w_g * log((m + 2) / (m + 1))
    heap: list[tuple[float, int]] = []
    for idx in range(g_count):
        if counts[idx] < capacities[idx]:
            delta = weights[idx] * math.log((counts[idx] + 2.0) / (counts[idx] + 1.0))
            heapq.heappush(heap, (-delta, idx))

    for _ in range(remaining):
        if not heap:
            break
        _, idx = heapq.heappop(heap)
        counts[idx] += 1
        if counts[idx] < capacities[idx]:
            delta = weights[idx] * math.log((counts[idx] + 2.0) / (counts[idx] + 1.0))
            heapq.heappush(heap, (-delta, idx))

    return AllocationResult(
        counts=counts,
        capacities=capacities,
        weights=weights,
        b_requested=budget_b,
        b_effective=sum(counts),
        m_min_used=m_min_used,
        feasible_with_m_min=feasible,
    )


def select_feasible_grid(h: int, w: int, budget_b: int, max_grid: tuple[int, int] = (6, 6), m_min: int = 1) -> tuple[int, int]:
    """Select finest divisor grid (gh, gw) <= max_grid such that gh * gw * m_min <= budget_b."""
    candidates = []
    for gh in range(1, max_grid[0] + 1):
        if h % gh != 0:
            continue
        for gw in range(1, max_grid[1] + 1):
            if w % gw != 0:
                continue
            if gh == gw and gh * gw * m_min <= budget_b:
                candidates.append((gh * gw, (gh, gw)))
    if not candidates:
        return (1, 1)
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def weighted_greedy_coreset_indices(
    candidates: torch.Tensor,
    weights: torch.Tensor,
    m: int,
    seed: int = 42,
) -> torch.Tensor:
    """Illumination-utility-weighted farthest-first greedy coreset on (N, D) candidates."""
    n = candidates.shape[0]
    if m <= 0:
        return torch.empty(0, dtype=torch.long)
    if m >= n:
        return torch.arange(n, dtype=torch.long)

    g = torch.Generator().manual_seed(seed)
    # Deterministic start: highest-weight candidate (or seeded tie-break)
    first = int(torch.argmax(weights).item()) if weights.numel() > 0 else int(torch.randint(0, n, (1,), generator=g).item())
    selected = [first]
    min_dists = torch.cdist(candidates, candidates[first : first + 1]).squeeze(1)

    for _ in range(1, m):
        weighted_dists = min_dists * weights
        nxt = int(torch.argmax(weighted_dists).item())
        selected.append(nxt)
        d_new = torch.cdist(candidates, candidates[nxt : nxt + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, d_new)
    return torch.tensor(selected, dtype=torch.long)


def build_regional_memory(
    projected_support: torch.Tensor,  # (K, H, W, D)
    s_tilde: torch.Tensor,            # (H, W)
    region_grid: tuple[int, int],     # (Gh, Gw)
    budget_b: int,
    m_min: int = 1,
    lambda_penalty: float = 1.0,
    mode: str = "adaptive",           # "adaptive", "adaptive_coarsen", "weighted_coreset", "uniform", "global_coreset"
    seed: int = 42,
    global_match: bool = False,
) -> tuple[list[list[torch.Tensor]], AllocationResult]:
    """Allocate prototypes across Gh x Gw regions and return 2D grid of memory tensors."""
    k, h, w, d = projected_support.shape
    gh, gw = region_grid
    if mode == "adaptive_coarsen":
        gh, gw = select_feasible_grid(h, w, budget_b, max_grid=region_grid, m_min=m_min)
    assert h % gh == 0 and w % gw == 0, f"Grid ({h},{w}) not divisible by ({gh},{gw})"
    bh, bw = h // gh, w // gw

    if mode == "global_coreset":
        flat = projected_support.reshape(-1, d)
        b_eff = min(budget_b, flat.shape[0])
        idx = greedy_coreset_indices(flat, b_eff, seed=seed)
        bank_global = flat[idx]
        alloc = AllocationResult([b_eff], [flat.shape[0]], [1.0], budget_b, b_eff, 0, True)
        return [[bank_global]], alloc

    if mode == "weighted_coreset":
        flat = projected_support.reshape(-1, d)
        s_flat = s_tilde.unsqueeze(0).expand(k, h, w).reshape(-1)
        patch_w = 1.0 / torch.sqrt(1.0 + lambda_penalty * s_flat)
        b_eff = min(budget_b, flat.shape[0])
        idx = weighted_greedy_coreset_indices(flat, patch_w, b_eff, seed=seed)
        bank_global = flat[idx]
        alloc = AllocationResult([b_eff], [flat.shape[0]], [1.0], budget_b, b_eff, 1 if b_eff >= 1 else 0, True)
        return [[bank_global]], alloc

    candidates_grid: list[torch.Tensor] = []
    weights: list[float] = []
    capacities: list[int] = []

    for r_idx in range(gh):
        for c_idx in range(gw):
            patch_blk = projected_support[:, r_idx * bh : (r_idx + 1) * bh, c_idx * bw : (c_idx + 1) * bw, :]
            cands = patch_blk.reshape(-1, d)  # (K * bh * bw, D)
            candidates_grid.append(cands)
            capacities.append(cands.shape[0])

            if mode == "uniform":
                weights.append(1.0)
            else:
                var_struct = float(((cands - cands.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item())
                s_reg = float(s_tilde[r_idx * bh : (r_idx + 1) * bh, c_idx * bw : (c_idx + 1) * bw].mean().item())
                weights.append((var_struct + 1e-4) / (1.0 + lambda_penalty * s_reg))

    alloc = allocate_integer_budget(weights, capacities, budget_b, m_min=m_min)

    if global_match:
        chosen = []
        for idx in range(gh * gw):
            sel = greedy_coreset_indices(candidates_grid[idx], alloc.counts[idx], seed=seed + idx)
            if sel.numel() > 0:
                chosen.append(candidates_grid[idx][sel])
        bank_global = torch.cat(chosen, dim=0) if chosen else torch.empty((0, d))
        return [[bank_global]], alloc

    mem_grid: list[list[torch.Tensor]] = [[None for _ in range(gw)] for _ in range(gh)]  # type: ignore
    for idx in range(gh * gw):
        r_idx, c_idx = divmod(idx, gw)
        sel = greedy_coreset_indices(candidates_grid[idx], alloc.counts[idx], seed=seed + idx)
        mem_grid[r_idx][c_idx] = candidates_grid[idx][sel]

    return mem_grid, alloc
