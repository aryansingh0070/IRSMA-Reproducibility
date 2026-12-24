#!/usr/bin/env python3
"""Phase 9 Full 12-Class Memory Optimization Study on Apple Silicon MPS.

Evaluates fp32_baseline, fp16_calib, fp16_all, and int8_fbar_fp16 across all
12 VisA categories, 3 seeds [42, 123, 456], 4 budgets [0.01, 0.05, 0.10, 0.25],
and 3 shifts [nominal, dark_gamma, directional_grad] at K=1.
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, label

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.illumination.calibration import CalibrationState, apply_projection, compress_calibration_state, fit_calibration
from irsma.datasets import list_visa_categories, load_image_tensor, load_mask_array, load_visa_category, normalize_imagenet, sample_support_items
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_image_auroc, compute_pixel_auroc
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def extract_features_batched(backbone, imgs_01, device, batch_size=16):
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        feats.append(backbone(normalize_imagenet(imgs_01[i : i + batch_size].to(device))).detach().cpu())
    if device.type == "mps":
        torch.mps.synchronize()
    return torch.cat(feats, dim=0)


def precompute_pro_regions(masks: np.ndarray):
    anom_idx = np.where(masks.sum(axis=(1, 2)) > 0)[0]
    regions = []
    for idx in anom_idx:
        comp, n_comp = label(masks[idx] > 0)
        for c_id in range(1, n_comp + 1):
            regions.append((int(idx), comp == c_id))
    neg_mask = masks == 0
    return regions, neg_mask, int(neg_mask.sum())


def fast_au_pro_and_pauc(maps: np.ndarray, regions, neg_mask: np.ndarray, total_neg: int, max_fpr: float = 0.3, num_thresholds: int = 100) -> tuple[float, float]:
    if not regions or total_neg == 0:
        return float("nan"), float("nan")
    neg_sorted = np.sort(maps[neg_mask])
    pos_vals = maps[~neg_mask]
    idx_l = np.searchsorted(neg_sorted, pos_vals, side="left")
    idx_r = np.searchsorted(neg_sorted, pos_vals, side="right")
    p_auroc = float((0.5 * (idx_l + idx_r)).mean() / total_neg)

    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return 0.0, p_auroc
    thresholds = np.linspace(hi, lo, num_thresholds)
    fprs_all = (total_neg - np.searchsorted(neg_sorted, thresholds, side="left")) / total_neg
    keep = fprs_all <= max_fpr
    ths_k = thresholds[keep]
    fprs_k = fprs_all[keep]
    if len(fprs_k) < 2:
        return 0.0, p_auroc
    pros_k = np.zeros(len(ths_k), dtype=np.float64)
    for idx, reg in regions:
        rv = maps[idx][reg]
        pros_k += (rv[:, None] >= ths_k[None, :]).mean(axis=0)
    pros_k /= len(regions)
    order = np.argsort(fprs_k)
    au_pro = float(np.trapezoid(pros_k[order], fprs_k[order]) / max_fpr)
    return au_pro, p_auroc


def quantize_fbar_int8_per_cell(state: CalibrationState) -> CalibrationState:
    """Simulate per-cell symmetric int8 quantization of f_bar + fp16 scales/basis/alpha."""
    f = state.f_bar.float()  # (H, W, D)
    max_abs = f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # (H, W, 1)
    scale = (max_abs / 127.0).half().float()
    q = torch.clamp(torch.round(f / scale), -127, 127).to(torch.int8)
    f_deq = q.float() * scale
    return CalibrationState(
        f_bar=f_deq,
        u_basis=state.u_basis.half().float(),
        alpha=state.alpha.half().float(),
        s_raw=state.s_raw,
        s_tilde=state.s_tilde,
        grid_h=state.grid_h,
        grid_w=state.grid_w,
        basis_grid_h=state.basis_grid_h,
        basis_grid_w=state.basis_grid_w,
        rank=state.rank,
    )


def compute_variant_memory_mb(variant: str, b_eff: int, d: int, gh: int, gw: int, rank: int, h: int, w: int) -> dict[str, float]:
    proto_b = 4 if variant in ("fp32_baseline", "fp16_calib") else 2
    basis_b = 4 if variant == "fp32_baseline" else 2
    proto_bytes = b_eff * d * proto_b
    basis_bytes = (gh * gw * d * rank) * basis_b
    if variant == "fp32_baseline":
        meta_bytes = (h * w * d + h * w) * 4
    elif variant in ("fp16_calib", "fp16_all"):
        meta_bytes = (h * w * d + h * w) * 2
    elif variant == "int8_fbar_fp16":
        # f_bar int8 (H*W*D*1) + per-cell fp16 scale (H*W*2) + alpha fp16 (H*W*2)
        meta_bytes = (h * w * d * 1) + (h * w * 2) + (h * w * 2)
    else:
        raise ValueError(variant)
    total_bytes = proto_bytes + basis_bytes + meta_bytes
    return {
        "proto_mb": proto_bytes / (1024 ** 2),
        "basis_mb": basis_bytes / (1024 ** 2),
        "meta_mb": meta_bytes / (1024 ** 2),
        "total_mb": total_bytes / (1024 ** 2),
    }


def score_maps(q_feats: torch.Tensor, bank: torch.Tensor, input_size: int = 336, sigma_px: float = 4.0) -> tuple[list[float], np.ndarray]:
    n, h, w, d = q_feats.shape
    dists = torch.cdist(q_feats.reshape(-1, d), bank).min(dim=1).values.reshape(n, h, w)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    maps = np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)
    scores = [float(maps[i].max()) for i in range(n)]
    return scores, maps


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Phase 9 Memory Study on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = ROOT / "data" / "visa"
    out_file = ROOT / "logs" / "phase9_memory_study.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    categories = list_visa_categories(visa_root)
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    seeds = [42, 123, 456]
    budgets = [0.01, 0.05, 0.10, 0.25]
    probes_ext6 = build_probe_suite("extended_6")
    variants = ["fp32_baseline", "fp16_calib", "fp16_all", "int8_fbar_fp16"]

    total = 0
    for cat in categories:
        train_items, test_items = load_visa_category(visa_root, cat)
        sub_test = [x for x in test_items if x.label == 0][:25] + [x for x in test_items if x.label == 1][:25]
        test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        labels = [x.label for x in sub_test]
        masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        regions, neg_mask, total_neg = precompute_pro_regions(masks)

        cached_q = {}
        t_bb_start = time.perf_counter()
        for s in shifts:
            cached_q[s] = extract_features_batched(backbone, apply_test_illumination_shift(test_imgs, s), device)
        bb_ms_per_img = ((time.perf_counter() - t_bb_start) * 1000.0) / (len(shifts) * len(sub_test))

        for seed in seeds:
            sup_items = sample_support_items(train_items, k_shot=1, seed=seed)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            sup_feats = extract_features_batched(backbone, sup_imgs, device)
            probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
            state_fp32 = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
            state_fp16 = compress_calibration_state(state_fp32, pool_f_bar=False, use_fp16=True)
            state_int8 = quantize_fbar_int8_per_cell(state_fp32)
            _, h, w, d = sup_feats.shape

            states = {
                "fp32_baseline": state_fp32,
                "fp16_calib": state_fp16,
                "fp16_all": state_fp16,
                "int8_fbar_fp16": state_int8,
            }

            for b_rat in budgets:
                budget_b = max(1, int(b_rat * h * w))
                eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
                for var in variants:
                    st = states[var]
                    sup_p = apply_projection(sup_feats, st)
                    mem_grid, alloc = build_regional_memory(
                        sup_p, st.s_tilde, eff_grid, budget_b, m_min=1,
                        lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=True,
                    )
                    bank = mem_grid[0][0]
                    if var in ("fp16_all", "int8_fbar_fp16"):
                        bank = bank.half().float()
                    mem_stats = compute_variant_memory_mb(var, alloc.b_effective, d, 6, 6, 2, h, w)

                    for s in shifts:
                        t_inf = time.perf_counter()
                        qp = apply_projection(cached_q[s], st)
                        scores, maps_arr = score_maps(qp, bank)
                        post_ms = ((time.perf_counter() - t_inf) * 1000.0) / len(sub_test)
                        au_pro_val, p_auroc_val = fast_au_pro_and_pauc(maps_arr, regions, neg_mask, total_neg, num_thresholds=100)
                        rec = {
                            "category": cat, "seed": seed, "budget_ratio": b_rat,
                            "variant": var, "shift": s, "b_effective": alloc.b_effective,
                            "au_pro": au_pro_val,
                            "i_auroc": compute_image_auroc(scores, labels),
                            "p_auroc": p_auroc_val,
                            "bb_ms_per_img": bb_ms_per_img,
                            "post_ms_per_img": post_ms,
                            "e2e_ms_per_img": bb_ms_per_img + post_ms,
                            **mem_stats,
                        }
                        with open(out_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        total += 1
        print(f"[{cat}] completed ({total} rows so far)", flush=True)

    print(f"DONE: {total} rows saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
