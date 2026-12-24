#!/usr/bin/env python3
"""Phase 5 Publication Benchmark: Full 12-Class, 5-Seed VisA Evaluation on Apple Silicon MPS."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, label

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.path.join(ROOT, "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.baselines import apply_sparc_projection, fit_fastrecon_projector, fit_sparc_subspace
from irsma.illumination.calibration import apply_projection, fit_calibration
from irsma.datasets import (
    list_mvtec_ad2_categories,
    list_visa_categories,
    load_image_tensor,
    load_mask_array,
    load_mvtec_ad2_category,
    load_visa_category,
    normalize_imagenet,
    sample_support_items,
)
from irsma.scoring.detector import compute_memory_bytes
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_image_auroc, compute_pixel_auroc, compute_pixel_f1_max
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def extract_features_batched(backbone: DINOv2FeatureExtractor, imgs_01: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        batch = normalize_imagenet(imgs_01[i : i + batch_size].to(device))
        feats.append(backbone(batch).detach().cpu())
    if device.type == "mps":
        torch.mps.synchronize()
    return torch.cat(feats, dim=0)


def precompute_pro_regions(masks: np.ndarray) -> tuple[list[tuple[int, np.ndarray]], np.ndarray, int]:
    anom_idx = np.where(masks.sum(axis=(1, 2)) > 0)[0]
    regions = []
    for idx in anom_idx:
        comp, n_comp = label(masks[idx] > 0)
        for c_id in range(1, n_comp + 1):
            regions.append((int(idx), comp == c_id))
    neg_mask = masks == 0
    return regions, neg_mask, int(neg_mask.sum())


def fast_au_pro(maps: np.ndarray, regions: list[tuple[int, np.ndarray]], neg_mask: np.ndarray, total_neg: int, max_fpr: float = 0.3, num_thresholds: int = 200) -> float:
    if not regions or total_neg == 0:
        return float("nan")
    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return 0.0
    thresholds = np.linspace(hi, lo, num_thresholds)
    fprs, pros = [], []
    for th in thresholds:
        pred = maps >= th
        fpr = float(np.logical_and(pred, neg_mask).sum() / total_neg)
        if fpr > max_fpr:
            continue
        overlaps = [float(pred[idx][reg].mean()) for idx, reg in regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))
    if len(fprs) < 2:
        return 0.0
    order = np.argsort(fprs)
    return float(np.trapezoid(np.array(pros)[order], np.array(fprs)[order]) / max_fpr)


def score_global_batched(q_feats: torch.Tensor, bank: torch.Tensor, input_size: int = 336, sigma_px: float = 4.0) -> tuple[list[float], np.ndarray]:
    n, h, w, d = q_feats.shape
    dists = torch.cdist(q_feats.reshape(-1, d), bank).min(dim=1).values.reshape(n, h, w)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    maps = np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)
    scores = [float(maps[i].max()) for i in range(n)]
    return scores, maps


def score_fastrecon_batched(q_feats: torch.Tensor, p_res: torch.Tensor, input_size: int = 336, sigma_px: float = 4.0) -> tuple[list[float], np.ndarray]:
    n, h, w, d = q_feats.shape
    res = torch.matmul(q_feats, p_res.t())
    dists = torch.linalg.norm(res, dim=-1)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    maps = np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)
    scores = [float(maps[i].max()) for i in range(n)]
    return scores, maps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["visa", "mvtec_ad_2"], default="visa")
    parser.add_argument("--out-jsonl", default=os.path.join(ROOT, "logs", "phase5_visa_benchmark.jsonl"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Phase 5 Benchmark ({args.dataset}) on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    data_root = Path(ROOT) / "data" / args.dataset
    out_file = Path(args.out_jsonl)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    categories = list_visa_categories(data_root) if args.dataset == "visa" else list_mvtec_ad2_categories(data_root)
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    probes_ext6 = build_probe_suite("extended_6")

    total = 0
    for cat in categories:
        train_items, test_items = (
            load_visa_category(data_root, cat) if args.dataset == "visa" else load_mvtec_ad2_category(data_root, cat)
        )
        # 25 normal + 25 anomalous per category (600 total test images across 12 VisA classes)
        norm_t = [x for x in test_items if x.label == 0][:25]
        anom_t = [x for x in test_items if x.label == 1][:25]
        sub_test = norm_t + anom_t
        test_imgs_nom = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        test_labels = [x.label for x in sub_test]
        test_masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        regions, neg_mask, total_neg = precompute_pro_regions(test_masks)

        cached_q = {s: extract_features_batched(backbone, apply_test_illumination_shift(test_imgs_nom, s), device) for s in shifts}
        print(f"[{cat}] cached {len(sub_test)} test imgs x {len(shifts)} shifts", flush=True)

        # K=1 across all 4 budgets; K=2 at rho=0.10 (to include SPARC)
        run_plan = [(1, b) for b in [0.01, 0.05, 0.10, 0.25]] + [(2, 0.10)]
        for k_shot, b_rat in run_plan:
            methods = ["PatchCore", "FastRecon", "proj_global_coreset_ext6", "IRSMA_v2"]
            if k_shot >= 2:
                methods.append("SPARC")

            for seed in args.seeds:
                sup_items = sample_support_items(train_items, k_shot=k_shot, seed=seed)
                sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
                sup_feats = extract_features_batched(backbone, sup_imgs, device)
                _, h, w, d = sup_feats.shape
                budget_b = max(1, int(b_rat * k_shot * h * w))

                # Precompute IRSMA v2 / ext6 calibration once per (k_shot, seed)
                probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
                t_cal = time.perf_counter()
                state_v2 = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
                sup_proj = apply_projection(sup_feats, state_v2)
                cal_proj_ms = (time.perf_counter() - t_cal) * 1000.0

                for m in methods:
                    t0 = time.perf_counter()
                    state_used = None
                    sparc_f, sparc_u, p_res = None, None, None
                    bank = None

                    if m == "PatchCore":
                        mem_grid, alloc = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed)
                        bank = mem_grid[0][0]
                        calib_ms = (time.perf_counter() - t0) * 1000.0
                    elif m == "FastRecon":
                        mem_grid, alloc = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed)
                        p_res = fit_fastrecon_projector(mem_grid[0][0], mu=0.1)
                        calib_ms = (time.perf_counter() - t0) * 1000.0
                    elif m == "SPARC":
                        sparc_f, sparc_u = fit_sparc_subspace(sup_feats)
                        sup_sparc = apply_sparc_projection(sup_feats, sparc_f, sparc_u)
                        mem_grid, alloc = build_regional_memory(sup_sparc, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed)
                        bank = mem_grid[0][0]
                        calib_ms = (time.perf_counter() - t0) * 1000.0
                    elif m == "proj_global_coreset_ext6":
                        state_used = state_v2
                        mem_grid, alloc = build_regional_memory(sup_proj, state_v2.s_tilde, (1, 1), budget_b, mode="global_coreset", seed=seed)
                        bank = mem_grid[0][0]
                        calib_ms = cal_proj_ms + (time.perf_counter() - t0) * 1000.0
                    elif m == "IRSMA_v2":
                        state_used = state_v2
                        eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
                        mem_grid, alloc = build_regional_memory(
                            sup_proj, state_v2.s_tilde, eff_grid, budget_b,
                            m_min=1, lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=True,
                        )
                        bank = mem_grid[0][0]
                        calib_ms = cal_proj_ms + (time.perf_counter() - t0) * 1000.0

                    if m == "FastRecon":
                        mem_stats = {"proto_mb": (d * d * 4) / (1024 ** 2), "basis_mb": 0.0, "meta_mb": 0.0, "total_mb": (d * d * 4) / (1024 ** 2)}
                    elif m == "SPARC":
                        sp_basis_mb = (sparc_u.numel() * 4) / (1024 ** 2)
                        sp_meta_mb = (sparc_f.numel() * 4) / (1024 ** 2)
                        pr_mb = (alloc.b_effective * d * 4) / (1024 ** 2)
                        mem_stats = {"proto_mb": pr_mb, "basis_mb": sp_basis_mb, "meta_mb": sp_meta_mb, "total_mb": pr_mb + sp_basis_mb + sp_meta_mb}
                    else:
                        mem_stats = compute_memory_bytes(
                            b_effective=alloc.b_effective, d=d,
                            basis_grid_h=state_used.basis_grid_h if state_used else 0,
                            basis_grid_w=state_used.basis_grid_w if state_used else 0,
                            rank=state_used.rank if state_used else 0,
                            grid_h=h if state_used else 0, grid_w=w if state_used else 0,
                        )

                    for s in shifts:
                        t_inf = time.perf_counter()
                        qf = cached_q[s]
                        if m == "FastRecon":
                            scores, maps_arr = score_fastrecon_batched(qf, p_res)
                        elif m == "SPARC":
                            qp = apply_sparc_projection(qf, sparc_f, sparc_u)
                            scores, maps_arr = score_global_batched(qp, bank)
                        else:
                            qp = apply_projection(qf, state_used) if state_used is not None else qf
                            scores, maps_arr = score_global_batched(qp, bank)
                        inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, qf.shape[0])

                        rec = {
                            "dataset": args.dataset, "category": cat, "method": m, "shift": s,
                            "k_shot": k_shot, "seed": seed, "budget_ratio": b_rat,
                            "b_effective": alloc.b_effective,
                            "i_auroc": compute_image_auroc(scores, test_labels),
                            "p_auroc": compute_pixel_auroc(maps_arr, test_masks),
                            "f1_max": compute_pixel_f1_max(maps_arr, test_masks),
                            "au_pro": fast_au_pro(maps_arr, regions, neg_mask, total_neg, num_thresholds=100),
                            "calib_ms": calib_ms, "inf_ms_per_img": inf_ms,
                            **mem_stats,
                        }
                        with open(out_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        total += 1

    print(f"DONE: {total} Phase 5 benchmark evaluations saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
