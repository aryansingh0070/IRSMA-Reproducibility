#!/usr/bin/env python3
"""Controlled Phase 3 VisA Pilot Suite with feature caching on Apple Silicon MPS."""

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
from irsma.baselines import apply_clahe_batch
from irsma.illumination.calibration import apply_projection, fit_calibration
from irsma.datasets import (
    load_image_tensor,
    load_mask_array,
    load_visa_category,
    normalize_imagenet,
    sample_support_items,
)
from irsma.scoring.detector import compute_memory_bytes, score_query_map
from irsma.memory import build_regional_memory
from irsma.evaluation.metrics import compute_au_pro, compute_image_auroc, compute_pixel_auroc, compute_pixel_f1_max
from irsma.illumination.overlap import compute_defect_subspace_overlap
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def extract_features_batched(backbone: DINOv2FeatureExtractor, imgs_01: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        batch = normalize_imagenet(imgs_01[i : i + batch_size].to(device))
        feats.append(backbone(batch).detach().cpu())
    if device.type == "mps":
        torch.mps.synchronize()
    return torch.cat(feats, dim=0)


def eval_config(
    study: str,
    category: str,
    backbone: DINOv2FeatureExtractor,
    device: torch.device,
    sup_imgs: torch.Tensor,
    cached_q_feats: dict[str, dict[str, torch.Tensor]],  # {"raw": {shift: feats}, "clahe": {shift: feats}}
    test_labels: list[int],
    test_masks: np.ndarray,
    method: str,
    region_grid: tuple[int, int],
    basis_grid: tuple[int, int],
    budget_ratio: float,
    probe_suite_name: str,
    rank: int,
    tau_s: float,
    seed: int,
    out_file: Path,
) -> list[dict]:
    t0 = time.perf_counter()
    k = sup_imgs.shape[0]
    sup_proc = apply_clahe_batch(sup_imgs) if method == "clahe_norm" else sup_imgs
    sup_feats = extract_features_batched(backbone, sup_proc, device)
    _, h, w, d = sup_feats.shape
    total_patches = k * h * w
    budget_b = max(1, int(budget_ratio * total_patches))

    state = None
    if method in {"proj_uniform", "proj_global_coreset", "irsma_adaptive"}:
        probes = build_probe_suite(probe_suite_name)
        probe_list = [extract_features_batched(backbone, fn(sup_proc), device) for _, fn in probes]
        probe_feats = torch.stack(probe_list, dim=1)
        state = fit_calibration(sup_feats, probe_feats, rank=rank, tau_s=tau_s, basis_grid=basis_grid, use_gating=True)
        sup_proj = apply_projection(sup_feats, state)
        s_tilde = state.s_tilde
    else:
        sup_proj = sup_feats
        s_tilde = torch.zeros((h, w), dtype=torch.float32)

    if method in {"no_adapt", "clahe_norm", "proj_uniform"}:
        mem_mode, eff_grid = "uniform", region_grid
    elif method == "proj_global_coreset":
        mem_mode, eff_grid = "global_coreset", (1, 1)
    else:
        mem_mode, eff_grid = "adaptive", region_grid

    mem_grid, alloc = build_regional_memory(
        sup_proj, s_tilde=s_tilde, region_grid=eff_grid, budget_b=budget_b,
        m_min=1, lambda_penalty=1.0, mode=mem_mode, seed=seed,
    )
    calib_ms = (time.perf_counter() - t0) * 1000.0

    mem_stats = compute_memory_bytes(
        b_effective=alloc.b_effective, d=d,
        basis_grid_h=state.basis_grid_h if state else 0,
        basis_grid_w=state.basis_grid_w if state else 0,
        rank=state.rank if state else 0,
        grid_h=h if state else 0,
        grid_w=w if state else 0,
        dtype_bytes=4,
    )

    q_source = cached_q_feats["clahe"] if method == "clahe_norm" else cached_q_feats["raw"]
    records = []
    for shift_name, q_feats in q_source.items():
        t_inf0 = time.perf_counter()
        q_proj = apply_projection(q_feats, state) if state is not None else q_feats
        scores, maps = [], []
        for idx in range(q_proj.shape[0]):
            sc, amap = score_query_map(q_proj[idx : idx + 1], mem_grid=mem_grid, input_size=336, sigma_px=4.0, neighborhood_radius=1, pooling="max")
            scores.append(sc)
            maps.append(amap.numpy())
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, q_proj.shape[0])

        maps_arr = np.stack(maps, axis=0)
        overlap_info = {"mean_overlap_ratio": float("nan"), "retained_energy_ratio": float("nan"), "n_defect_patches": 0}
        if state is not None:
            anom_idx = [i for i, lbl in enumerate(test_labels) if lbl == 1]
            if anom_idx:
                overlap_info = compute_defect_subspace_overlap(q_feats[anom_idx], test_masks[anom_idx], state)

        rec = {
            "study": study,
            "dataset": "visa",
            "category": category,
            "method": method,
            "shift": shift_name,
            "seed": seed,
            "k_shot": k,
            "budget_ratio": budget_ratio,
            "b_requested": alloc.b_requested,
            "b_effective": alloc.b_effective,
            "feasible_with_m_min": alloc.feasible_with_m_min,
            "m_min_used": alloc.m_min_used,
            "region_grid": f"{region_grid[0]}x{region_grid[1]}",
            "basis_grid": f"{basis_grid[0]}x{basis_grid[1]}",
            "probe_suite": probe_suite_name,
            "rank": rank,
            "tau_s": tau_s,
            "i_auroc": compute_image_auroc(scores, test_labels),
            "p_auroc": compute_pixel_auroc(maps_arr, test_masks),
            "f1_max": compute_pixel_f1_max(maps_arr, test_masks),
            "au_pro": compute_au_pro(maps_arr, test_masks),
            "calib_ms": calib_ms,
            "inf_ms_per_img": inf_ms,
            "rss_mb": psutil.Process().memory_info().rss / (1024 ** 2),
            "mps_mb": torch.mps.current_allocated_memory() / (1024 ** 2) if device.type == "mps" else 0.0,
            **mem_stats,
            **overlap_info,
        }
        records.append(rec)
        with open(out_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return records


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running VisA pilot suite on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)

    visa_root = Path(ROOT) / "data" / "visa"
    out_file = Path(ROOT) / "logs" / "visa_pilot_results.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    categories = ["candle", "pcb1", "cashew"]
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    max_per_class = 30

    total_runs = 0
    for cat in categories:
        train_items, test_items = load_visa_category(visa_root, cat)
        norm_t = [x for x in test_items if x.label == 0][:max_per_class]
        anom_t = [x for x in test_items if x.label == 1][:max_per_class]
        sub_test = norm_t + anom_t
        test_imgs_nom = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        test_labels = [x.label for x in sub_test]
        test_masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)

        cached_q: dict[str, dict[str, torch.Tensor]] = {"raw": {}, "clahe": {}}
        for s in shifts:
            s_imgs = apply_test_illumination_shift(test_imgs_nom, s)
            cached_q["raw"][s] = extract_features_batched(backbone, s_imgs, device)
            cached_q["clahe"][s] = extract_features_batched(backbone, apply_clahe_batch(s_imgs), device)
        print(f"Cached features for {cat}: {len(sub_test)} test images x {len(shifts)} shifts", flush=True)

        # Study 1: Main 5-method + memory-budget comparison (K=1, seeds 42 & 123, G=6x6)
        for seed in [42, 123]:
            sup_items = sample_support_items(train_items, k_shot=1, seed=seed)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            for b_ratio in [0.01, 0.05, 0.10, 0.25]:
                for method in ["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"]:
                    recs = eval_config(
                        "main_5methods", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                        method=method, region_grid=(6, 6), basis_grid=(6, 6), budget_ratio=b_ratio,
                        probe_suite_name="standard_4", rank=2, tau_s=1.0, seed=seed, out_file=out_file,
                    )
                    total_runs += len(recs)

        # Studies 2 & 3 on pcb1 and candle (seed=42)
        if cat in {"pcb1", "candle"}:
            sup_items = sample_support_items(train_items, k_shot=1, seed=42)
            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)

            # Study 2: Configuration & basis-storage comparison (G=36 vs G=64 vs G=576, per-cell vs block-shared)
            for rg, bg in [((6, 6), (6, 6)), ((8, 8), (8, 8)), ((6, 6), (24, 24)), ((24, 24), (24, 24))]:
                for b_ratio in [0.01, 0.05, 0.10, 0.25]:
                    recs = eval_config(
                        "config_grid_basis", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                        method="irsma_adaptive", region_grid=rg, basis_grid=bg, budget_ratio=b_ratio,
                        probe_suite_name="standard_4", rank=2, tau_s=1.0, seed=42, out_file=out_file,
                    )
                    total_runs += len(recs)

            # Study 3a: Probe suite ablation
            for p_suite in ["gamma_only_2", "standard_4", "extended_6"]:
                recs = eval_config(
                    "ablation_probe", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                    method="irsma_adaptive", region_grid=(6, 6), basis_grid=(6, 6), budget_ratio=0.10,
                    probe_suite_name=p_suite, rank=2, tau_s=1.0, seed=42, out_file=out_file,
                )
                total_runs += len(recs)

            # Study 3b: Rank ablation
            for r_val in [1, 2, 3]:
                recs = eval_config(
                    "ablation_rank", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                    method="irsma_adaptive", region_grid=(6, 6), basis_grid=(6, 6), budget_ratio=0.10,
                    probe_suite_name="standard_4", rank=r_val, tau_s=1.0, seed=42, out_file=out_file,
                )
                total_runs += len(recs)

            # Study 3c: Temperature tau_s ablation
            for tau_val in [0.5, 1.0, 2.0]:
                recs = eval_config(
                    "ablation_tau", cat, backbone, device, sup_imgs, cached_q, test_labels, test_masks,
                    method="irsma_adaptive", region_grid=(6, 6), basis_grid=(6, 6), budget_ratio=0.10,
                    probe_suite_name="standard_4", rank=2, tau_s=tau_val, seed=42, out_file=out_file,
                )
                total_runs += len(recs)

    print(f"DONE: {total_runs} evaluations saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
