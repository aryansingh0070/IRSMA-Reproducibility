#!/usr/bin/env python3
"""Phase 3.5 VisA Validation: Before/After Ablations on Identical Splits, Budgets & Seeds."""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.path.join(ROOT, "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.illumination.calibration import apply_projection, compress_calibration_state, fit_calibration
from irsma.datasets import (
    load_image_tensor,
    load_mask_array,
    load_visa_category,
    normalize_imagenet,
    sample_support_items,
)
from irsma.scoring.detector import compute_memory_bytes, score_query_map
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_au_pro, compute_image_auroc, compute_pixel_auroc, compute_pixel_f1_max
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def extract_features_batched(backbone: DINOv2FeatureExtractor, imgs_01: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        batch = normalize_imagenet(imgs_01[i : i + batch_size].to(device))
        feats.append(backbone(batch).detach().cpu())
    if device.type == "mps":
        torch.mps.synchronize()
    return torch.cat(feats, dim=0)


def eval_variant(
    study: str,
    category: str,
    backbone: DINOv2FeatureExtractor,
    device: torch.device,
    sup_imgs: torch.Tensor,
    cached_q: dict[str, torch.Tensor],
    test_labels: list[int],
    test_masks: np.ndarray,
    variant: str,
    budget_ratio: float,
    probe_suite_name: str,
    compress_calib: bool,
    seed: int,
    out_file: Path,
) -> int:
    t0 = time.perf_counter()
    k = sup_imgs.shape[0]
    sup_feats = extract_features_batched(backbone, sup_imgs, device)
    _, h, w, d = sup_feats.shape
    budget_b = max(1, int(budget_ratio * k * h * w))

    probes = build_probe_suite(probe_suite_name)
    probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes], dim=1)
    state = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
    if compress_calib:
        state = compress_calibration_state(state, pool_f_bar=True, use_fp16=True)
    sup_proj = apply_projection(sup_feats, state)

    if variant == "irsma_coarsen_local":
        eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
        mem_grid, alloc = build_regional_memory(
            sup_proj, state.s_tilde, region_grid=eff_grid, budget_b=budget_b,
            m_min=1, lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=False,
        )
    elif variant == "irsma_coarsen_global":
        eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
        mem_grid, alloc = build_regional_memory(
            sup_proj, state.s_tilde, region_grid=eff_grid, budget_b=budget_b,
            m_min=1, lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=True,
        )
    elif variant == "irsma_weighted_coreset":
        eff_grid = (1, 1)
        mem_grid, alloc = build_regional_memory(
            sup_proj, state.s_tilde, region_grid=(6, 6), budget_b=budget_b,
            m_min=1, lambda_penalty=1.0, mode="weighted_coreset", seed=seed,
        )
    elif variant == "proj_global_coreset_ext6":
        eff_grid = (1, 1)
        mem_grid, alloc = build_regional_memory(
            sup_proj, state.s_tilde, region_grid=(6, 6), budget_b=budget_b,
            m_min=1, lambda_penalty=1.0, mode="global_coreset", seed=seed,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    calib_ms = (time.perf_counter() - t0) * 1000.0
    mem_stats = compute_memory_bytes(
        b_effective=alloc.b_effective, d=d,
        basis_grid_h=state.basis_grid_h, basis_grid_w=state.basis_grid_w, rank=state.rank,
        grid_h=h, grid_w=w,
        dtype_bytes=4,
        calib_dtype_bytes=2 if compress_calib else 4,
        f_bar_grid_h=state.basis_grid_h if compress_calib else h,
        f_bar_grid_w=state.basis_grid_w if compress_calib else w,
    )

    count = 0
    for shift_name, q_feats in cached_q.items():
        t_inf0 = time.perf_counter()
        q_proj = apply_projection(q_feats, state)
        scores, maps = [], []
        for idx in range(q_proj.shape[0]):
            sc, amap = score_query_map(q_proj[idx : idx + 1], mem_grid=mem_grid, input_size=336, sigma_px=4.0, neighborhood_radius=1, pooling="max")
            scores.append(sc)
            maps.append(amap.numpy())
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, q_proj.shape[0])
        maps_arr = np.stack(maps, axis=0)

        rec = {
            "study": study,
            "category": category,
            "variant": variant,
            "shift": shift_name,
            "seed": seed,
            "budget_ratio": budget_ratio,
            "b_effective": alloc.b_effective,
            "eff_grid": f"{eff_grid[0]}x{eff_grid[1]}",
            "feasible_with_m_min": alloc.feasible_with_m_min,
            "probe_suite": probe_suite_name,
            "compress_calib": compress_calib,
            "i_auroc": compute_image_auroc(scores, test_labels),
            "p_auroc": compute_pixel_auroc(maps_arr, test_masks),
            "f1_max": compute_pixel_f1_max(maps_arr, test_masks),
            "au_pro": compute_au_pro(maps_arr, test_masks),
            "calib_ms": calib_ms,
            "inf_ms_per_img": inf_ms,
            "rss_mb": psutil.Process().memory_info().rss / (1024 ** 2),
            "mps_mb": torch.mps.current_allocated_memory() / (1024 ** 2) if device.type == "mps" else 0.0,
            **mem_stats,
        }
        with open(out_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
        count += 1
    return count


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Phase 3.5 VisA validation on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = Path(ROOT) / "data" / "visa"
    out_file = Path(ROOT) / "logs" / "visa_validation_v2.jsonl"
    if out_file.exists():
        out_file.unlink()

    categories = ["candle", "pcb1", "cashew"]
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    total = 0

    for cat in categories:
        train_items, test_items = load_visa_category(visa_root, cat)
        sub_test = [x for x in test_items if x.label == 0][:30] + [x for x in test_items if x.label == 1][:30]
        test_imgs_nom = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        test_labels = [x.label for x in sub_test]
        test_masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        cached_q = {s: extract_features_batched(backbone, apply_test_illumination_shift(test_imgs_nom, s), device) for s in shifts}

        for seed in [42, 123]:
            sup_items = sample_support_items(train_items, k_shot=1, seed=seed)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            for b_rat in [0.01, 0.05, 0.10, 0.25]:
                for var in ["irsma_coarsen_local", "irsma_coarsen_global", "irsma_weighted_coreset", "proj_global_coreset_ext6"]:
                    total += eval_variant(
                        "revision_v2", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                        variant=var, budget_ratio=b_rat, probe_suite_name="extended_6", compress_calib=False,
                        seed=seed, out_file=out_file,
                    )

        if cat in {"candle", "pcb1"}:
            sup_items = sample_support_items(train_items, k_shot=1, seed=42)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            for b_rat in [0.01, 0.10]:
                for comp in [False, True]:
                    total += eval_variant(
                        "compression_ablation", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                        variant="irsma_weighted_coreset", budget_ratio=b_rat, probe_suite_name="extended_6",
                        compress_calib=comp, seed=42, out_file=out_file,
                    )

    print(f"DONE: {total} validation evaluations saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
