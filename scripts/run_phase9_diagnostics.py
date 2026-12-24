#!/usr/bin/env python3
"""Phase 9 Diagnostics: (1) Unpooled fp16 calibration precision, (2) PCB image-pooling ablation."""

import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.illumination.calibration import apply_projection, compress_calibration_state, fit_calibration
from irsma.datasets import load_image_tensor, load_mask_array, load_visa_category, normalize_imagenet, sample_support_items
from irsma.scoring.detector import compute_memory_bytes
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_au_pro, compute_image_auroc, compute_pixel_auroc
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def extract_features_batched(backbone, imgs_01, device, batch_size=16):
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        feats.append(backbone(normalize_imagenet(imgs_01[i : i + batch_size].to(device))).detach().cpu())
    if device.type == "mps":
        torch.mps.synchronize()
    return torch.cat(feats, dim=0)


def score_maps_only(q_feats, bank, input_size=336, sigma_px=4.0):
    n, h, w, d = q_feats.shape
    dists = torch.cdist(q_feats.reshape(-1, d), bank).min(dim=1).values.reshape(n, h, w)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    return np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)


def pool_scores(maps_arr: np.ndarray, mode: str) -> list[float]:
    n = maps_arr.shape[0]
    flat = maps_arr.reshape(n, -1)
    if mode == "max":
        return [float(flat[i].max()) for i in range(n)]
    pct = 0.01 if mode == "top1pct" else 0.05
    k = max(1, int(pct * flat.shape[1]))
    return [float(np.sort(flat[i])[-k:].mean()) for i in range(n)]


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = ROOT / "data" / "visa"
    probes_ext6 = build_probe_suite("extended_6")
    shifts = ["nominal", "dark_gamma", "directional_grad"]

    # 1. Unpooled fp16 calibration ablation on candle, pcb1, pcb2, cashew (rho=0.01, 0.10)
    print("=== 1. UNPOOLED FP16 CALIBRATION PRECISION ABLATION (K=1, seed=42) ===")
    fp16_rows = []
    for cat in ["candle", "pcb1", "pcb2", "cashew"]:
        train_items, test_items = load_visa_category(visa_root, cat)
        sub_test = [x for x in test_items if x.label == 0][:25] + [x for x in test_items if x.label == 1][:25]
        test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        labels = [x.label for x in sub_test]
        masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        sup_items = sample_support_items(train_items, k_shot=1, seed=42)
        sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
        sup_feats = extract_features_batched(backbone, sup_imgs, device)
        probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
        state_fp32 = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
        state_fp16 = compress_calibration_state(state_fp32, pool_f_bar=False, use_fp16=True)

        cached_q = {s: extract_features_batched(backbone, apply_test_illumination_shift(test_imgs, s), device) for s in shifts}
        _, h, w, d = sup_feats.shape

        for b_rat in [0.01, 0.10]:
            budget_b = max(1, int(b_rat * h * w))
            eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
            for dtype_lbl, st, c_bytes in [("fp32", state_fp32, 4), ("fp16_unpooled", state_fp16, 2)]:
                sup_p = apply_projection(sup_feats, st)
                mem_grid, alloc = build_regional_memory(sup_p, st.s_tilde, eff_grid, budget_b, m_min=1, mode="adaptive_coarsen", seed=42, global_match=True)
                mem_info = compute_memory_bytes(alloc.b_effective, d, 6, 6, 2, h, w, dtype_bytes=4, calib_dtype_bytes=c_bytes, f_bar_grid_h=h, f_bar_grid_w=w)
                for s in shifts:
                    maps_arr = score_maps_only(apply_projection(cached_q[s], st), mem_grid[0][0])
                    fp16_rows.append({
                        "cat": cat, "rho": b_rat, "dtype": dtype_lbl, "shift": s,
                        "au_pro": compute_au_pro(maps_arr, masks),
                        "i_auroc": compute_image_auroc(pool_scores(maps_arr, "max"), labels),
                        "total_mb": mem_info["total_mb"], "basis_mb": mem_info["basis_mb"], "meta_mb": mem_info["meta_mb"],
                    })

    for b_rat in [0.01, 0.10]:
        for dtype_lbl in ["fp32", "fp16_unpooled"]:
            sub = [r for r in fp16_rows if r["rho"] == b_rat and r["dtype"] == dtype_lbl]
            nom = np.mean([r["au_pro"] for r in sub if r["shift"] == "nominal"])
            drk = np.mean([r["au_pro"] for r in sub if r["shift"] == "dark_gamma"])
            dirg = np.mean([r["au_pro"] for r in sub if r["shift"] == "directional_grad"])
            mb = sub[0]["total_mb"]
            print(f"rho={b_rat:.2f} {dtype_lbl:13s} | nomPRO={nom:.4f} darkPRO={drk:.4f} dirPRO={dirg:.4f} | totalMB={mb:.4f} (basis={sub[0]['basis_mb']:.4f}, meta={sub[0]['meta_mb']:.4f})")

    # 2. PCB + candle image-pooling ablation (max vs top1pct vs top5pct, K=1, rho=0.10, seed=42)
    print("\n=== 2. PCB + CANDLE IMAGE POOLING ABLATION (K=1, rho=0.10, seed=42) ===")
    for cat in ["pcb1", "pcb2", "pcb3", "pcb4", "candle"]:
        train_items, test_items = load_visa_category(visa_root, cat)
        sub_test = [x for x in test_items if x.label == 0][:25] + [x for x in test_items if x.label == 1][:25]
        test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        labels = [x.label for x in sub_test]
        sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sample_support_items(train_items, 1, 42)], dim=0)
        sup_feats = extract_features_batched(backbone, sup_imgs, device)
        probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
        st = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
        _, h, w, _ = sup_feats.shape
        budget_b = int(0.10 * h * w)
        q_nom = extract_features_batched(backbone, test_imgs, device)

        # PatchCore vs IRSMA_v2
        pc_bank = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=42)[0][0][0]
        ir_bank = build_regional_memory(apply_projection(sup_feats, st), st.s_tilde, (6, 6), budget_b, m_min=1, mode="adaptive_coarsen", seed=42, global_match=True)[0][0][0]
        pc_maps = score_maps_only(q_nom, pc_bank)
        ir_maps = score_maps_only(apply_projection(q_nom, st), ir_bank)
        pc_s = {p: compute_image_auroc(pool_scores(pc_maps, p), labels) for p in ["max", "top1pct", "top5pct"]}
        ir_s = {p: compute_image_auroc(pool_scores(ir_maps, p), labels) for p in ["max", "top1pct", "top5pct"]}
        print(f"{cat:7s} | PatchCore (max={pc_s['max']:.4f}, top1%={pc_s['top1pct']:.4f}, top5%={pc_s['top5pct']:.4f}) | "
              f"IRSMA_v2 (max={ir_s['max']:.4f}, top1%={ir_s['top1pct']:.4f}, top5%={ir_s['top5pct']:.4f})")


if __name__ == "__main__":
    main()
