#!/usr/bin/env python3
"""Final Technical Validation: Joint IRSMA_v2_opt (int8_fbar_fp16 + val_adapt) & Precision-Matched Baselines."""

import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, label

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.baselines import fit_fastrecon_projector
from irsma.illumination.calibration import CalibrationState, apply_projection, fit_calibration
from irsma.datasets import list_visa_categories, load_image_tensor, load_mask_array, load_visa_category, normalize_imagenet, sample_support_items
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_image_auroc
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite

POOL_MODES = ["max", "top0.5pct", "top1pct", "top2pct", "top5pct"]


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
    ths_k, fprs_k = thresholds[keep], fprs_all[keep]
    if len(fprs_k) < 2:
        return 0.0, p_auroc
    pros_k = np.zeros(len(ths_k), dtype=np.float64)
    for idx, reg in regions:
        rv = maps[idx][reg]
        pros_k += (rv[:, None] >= ths_k[None, :]).mean(axis=0)
    pros_k /= len(regions)
    order = np.argsort(fprs_k)
    return float(np.trapezoid(pros_k[order], fprs_k[order]) / max_fpr), p_auroc


def quantize_fbar_int8_per_cell(state: CalibrationState) -> CalibrationState:
    f = state.f_bar.float()
    max_abs = f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).half().float()
    q = torch.clamp(torch.round(f / scale), -127, 127).to(torch.int8)
    return CalibrationState(
        f_bar=q.float() * scale,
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


def score_global_maps(q_feats: torch.Tensor, bank: torch.Tensor, device: torch.device, input_size: int = 336, sigma_px: float = 4.0) -> np.ndarray:
    n, h, w, d = q_feats.shape
    dists = torch.cdist(q_feats.reshape(-1, d).to(device), bank.to(device)).min(dim=1).values.reshape(n, h, w)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
    return np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)


def score_fastrecon_maps(q_feats: torch.Tensor, p_res: torch.Tensor, device: torch.device, input_size: int = 336, sigma_px: float = 4.0) -> np.ndarray:
    res = torch.matmul(q_feats.to(device), p_res.t().to(device))
    dists = torch.linalg.norm(res, dim=-1)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
    return np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(q_feats.shape[0])], axis=0)


def pool_scores(maps_arr: np.ndarray, mode: str) -> list[float]:
    n = maps_arr.shape[0]
    flat = maps_arr.reshape(n, -1)
    if mode == "max":
        return [float(flat[i].max()) for i in range(n)]
    pct_map = {"top0.5pct": 0.005, "top1pct": 0.01, "top2pct": 0.02, "top5pct": 0.05}
    k = max(1, int(pct_map[mode] * flat.shape[1]))
    return [float(np.sort(flat[i])[-k:].mean()) for i in range(n)]


def make_validation_set(rem_train_items, seed: int, n_val: int = 16):
    rng = random.Random(seed + 999)
    chosen = rng.sample(rem_train_items, min(n_val, len(rem_train_items)))
    norm_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in chosen], dim=0)
    anom_imgs = norm_imgs.clone()
    n = norm_imgs.shape[0]
    for i in range(n):
        src_idx = (i + 1) % n
        ph, pw = rng.randint(18, 42), rng.randint(18, 42)
        sy, sx = rng.randint(48, 336 - 48 - ph), rng.randint(48, 336 - 48 - pw)
        ty, tx = rng.randint(48, 336 - 48 - ph), rng.randint(48, 336 - 48 - pw)
        patch = norm_imgs[src_idx, :, sy : sy + ph, sx : sx + pw]
        anom_imgs[i, :, ty : ty + ph, tx : tx + pw] = patch if i % 2 == 0 else (1.0 - patch) * 0.7 + 0.15
    return torch.cat([norm_imgs, anom_imgs], dim=0), [0] * n + [1] * n


def memory_breakdown(method: str, b_eff: int, d: int, gh: int, gw: int, rank: int, h: int, w: int) -> dict[str, float]:
    if method == "PatchCore_fp16":
        proto_b, basis_b, meta_b = b_eff * d * 2, 0, 0
    elif method == "FastRecon_fp16":
        proto_b, basis_b, meta_b = 0, d * d * 2, 0  # D x D projector matrix
    elif method in ("proj_global_coreset_ext6_int8", "IRSMA_v2_opt"):
        proto_b = b_eff * d * 2
        basis_b = gh * gw * d * rank * 2
        meta_b = (h * w * d * 1) + (h * w * 2) + (h * w * 2)
    else:
        raise ValueError(method)
    mb = 1024 ** 2
    return {
        "proto_mb": proto_b / mb,
        "basis_mb": basis_b / mb,
        "meta_mb": meta_b / mb,
        "metadata_overhead_mb": (basis_b + meta_b) / mb,
        "total_mb": (proto_b + basis_b + meta_b) / mb,
    }


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Final Joint Verification on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = ROOT / "data" / "visa"
    out_file = ROOT / "logs" / "final_joint_verification.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    categories = list_visa_categories(visa_root)
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    seeds = [42, 123, 456]
    budgets = [0.01, 0.05, 0.10, 0.25]
    probes_ext6 = build_probe_suite("extended_6")
    methods = ["PatchCore_fp16", "FastRecon_fp16", "proj_global_coreset_ext6_int8", "IRSMA_v2_opt"]

    total = 0
    for cat in categories:
        train_items, test_items = load_visa_category(visa_root, cat)
        sub_test = [x for x in test_items if x.label == 0][:25] + [x for x in test_items if x.label == 1][:25]
        test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        labels = [x.label for x in sub_test]
        masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        regions, neg_mask, total_neg = precompute_pro_regions(masks)
        cached_q = {s: extract_features_batched(backbone, apply_test_illumination_shift(test_imgs, s), device) for s in shifts}

        for seed in seeds:
            sup_items = sample_support_items(train_items, k_shot=1, seed=seed)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            sup_feats = extract_features_batched(backbone, sup_imgs, device)
            probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
            st_fp32 = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
            st_int8 = quantize_fbar_int8_per_cell(st_fp32)
            sup_proj = apply_projection(sup_feats, st_int8)
            _, h, w, d = sup_feats.shape

            rem_train = [x for x in train_items if x.image_path != sup_items[0].image_path]
            val_imgs, val_labels = make_validation_set(rem_train, seed=seed, n_val=16)
            val_q_proj = apply_projection(extract_features_batched(backbone, val_imgs, device), st_int8)

            cached_q_proj = {s: apply_projection(cached_q[s], st_int8) for s in shifts}

            for b_rat in budgets:
                budget_b = max(1, int(b_rat * h * w))
                eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)

                pc_bank = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed)[0][0][0].half().float()
                fr_bank_fp32 = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed)[0][0][0]
                fr_pres = fit_fastrecon_projector(fr_bank_fp32, mu=0.1).half().float()
                pg_bank = build_regional_memory(sup_proj, st_int8.s_tilde, (1, 1), budget_b, mode="global_coreset", seed=seed)[0][0][0].half().float()
                ir_mem, alloc = build_regional_memory(
                    sup_proj, st_int8.s_tilde, eff_grid, budget_b, m_min=1,
                    lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=True,
                )
                ir_bank = ir_mem[0][0].half().float()

                # Train-only validation pooling selection for IRSMA_v2_opt
                val_maps_ir = score_global_maps(val_q_proj, ir_bank, device)
                val_iauc_ir = {pm: compute_image_auroc(pool_scores(val_maps_ir, pm), val_labels) for pm in POOL_MODES}
                best_pool_ir = max(POOL_MODES, key=lambda pm: (val_iauc_ir[pm], 1 if pm == "top1pct" else 0))

                for m in methods:
                    mem_stats = memory_breakdown(m, alloc.b_effective if m != "PatchCore_fp16" else budget_b, d, 6, 6, 2, h, w)
                    for s in shifts:
                        if m == "PatchCore_fp16":
                            maps_arr = score_global_maps(cached_q[s], pc_bank, device)
                            pool_used = "max"
                        elif m == "FastRecon_fp16":
                            maps_arr = score_fastrecon_maps(cached_q[s], fr_pres, device)
                            pool_used = "max"
                        elif m == "proj_global_coreset_ext6_int8":
                            maps_arr = score_global_maps(cached_q_proj[s], pg_bank, device)
                            pool_used = "max"
                        else:
                            maps_arr = score_global_maps(cached_q_proj[s], ir_bank, device)
                            pool_used = best_pool_ir

                        au_pro, p_auroc = fast_au_pro_and_pauc(maps_arr, regions, neg_mask, total_neg, num_thresholds=100)
                        i_auroc = compute_image_auroc(pool_scores(maps_arr, pool_used), labels)
                        rec = {
                            "category": cat, "seed": seed, "budget_ratio": b_rat,
                            "method": m, "shift": s, "b_effective": alloc.b_effective,
                            "pooling": pool_used,
                            "au_pro": au_pro, "i_auroc": i_auroc, "p_auroc": p_auroc,
                            **mem_stats,
                        }
                        if m == "IRSMA_v2_opt":
                            rec["i_auroc_max"] = compute_image_auroc(pool_scores(maps_arr, "max"), labels)
                        with open(out_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        total += 1
        print(f"[{cat}] completed ({total} rows so far)", flush=True)

    print(f"DONE: {total} rows saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
