#!/usr/bin/env python3
"""Controlled Phase 3 Pilot Experiment Runner for IR-SMA."""

import argparse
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
from irsma.illumination.calibration import fit_calibration, apply_projection
from irsma.datasets import (
    load_image_tensor,
    load_mask_array,
    load_mvtec_ad2_category,
    load_visa_category,
    normalize_imagenet,
    sample_support_items,
    SampleItem,
)
from irsma.scoring.detector import compute_memory_bytes, score_query_map
from irsma.memory import build_regional_memory
from irsma.evaluation.metrics import compute_au_pro, compute_image_auroc, compute_pixel_auroc, compute_pixel_f1_max
from irsma.illumination.overlap import compute_defect_subspace_overlap
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite


def parse_grid(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    return int(parts[0]), int(parts[1])


def extract_features_batched(
    backbone: DINOv2FeatureExtractor,
    imgs_01: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """Apply ImageNet norm and extract (N, H, W, D) features on device."""
    feats = []
    for i in range(0, imgs_01.shape[0], batch_size):
        batch = normalize_imagenet(imgs_01[i : i + batch_size].to(device))
        f = backbone(batch).detach().cpu()
        feats.append(f)
    return torch.cat(feats, dim=0)


def build_synthetic_tensors(
    n_train: int = 4,
    n_test_norm: int = 4,
    n_test_anom: int = 4,
    input_size: int = 336,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[int], np.ndarray]:
    """Deterministic synthetic images & masks for end-to-end pipeline verification."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 3, input_size, input_size, generator=g) * 0.4 + 0.3
    train_imgs = (base + 0.02 * torch.randn(n_train, 3, input_size, input_size, generator=g)).clamp(0.0, 1.0)
    test_norm = (base + 0.02 * torch.randn(n_test_norm, 3, input_size, input_size, generator=g)).clamp(0.0, 1.0)

    test_anom = (base + 0.02 * torch.randn(n_test_anom, 3, input_size, input_size, generator=g)).clamp(0.0, 1.0)
    masks = np.zeros((n_test_norm + n_test_anom, input_size, input_size), dtype=np.uint8)
    for i in range(n_test_anom):
        y0, x0 = 120 + i * 10, 120 + i * 10
        test_anom[i, :, y0 : y0 + 28, x0 : x0 + 28] = 0.95
        masks[n_test_norm + i, y0 : y0 + 28, x0 : x0 + 28] = 1

    test_imgs = torch.cat([test_norm, test_anom], dim=0)
    labels = [0] * n_test_norm + [1] * n_test_anom
    return train_imgs, test_imgs, labels, masks


def evaluate_single_run(
    backbone: DINOv2FeatureExtractor,
    device: torch.device,
    support_imgs: torch.Tensor,
    test_imgs_by_shift: dict[str, torch.Tensor],
    test_labels: list[int],
    test_masks: np.ndarray,
    method: str,
    region_grid: tuple[int, int],
    basis_grid: tuple[int, int],
    budget_ratio: float,
    probe_suite_name: str,
    rank: int,
    tau_s: float,
    lambda_penalty: float,
    m_min: int,
    seed: int,
    input_size: int = 336,
) -> list[dict]:
    """Run calibration once and evaluate across all requested illumination shifts."""
    t0 = time.perf_counter()
    k, _, _, _ = support_imgs.shape

    if method == "clahe_norm":
        sup_proc = apply_clahe_batch(support_imgs)
    else:
        sup_proc = support_imgs

    sup_feats = extract_features_batched(backbone, sup_proc, device)  # (K, H, W, D)
    _, h, w, d = sup_feats.shape
    total_patches = k * h * w
    budget_b = max(1, int(budget_ratio * total_patches))

    state = None
    if method in {"proj_uniform", "proj_global_coreset", "irsma_adaptive"}:
        probes = build_probe_suite(probe_suite_name)
        probe_list = []
        for _, fn in probes:
            p_imgs = fn(sup_proc)
            p_feats = extract_features_batched(backbone, p_imgs, device)
            probe_list.append(p_feats)
        probe_feats = torch.stack(probe_list, dim=1)  # (K, M, H, W, D)
        state = fit_calibration(
            sup_feats,
            probe_feats,
            rank=rank,
            tau_s=tau_s,
            basis_grid=basis_grid,
            use_gating=True,
        )
        sup_proj = apply_projection(sup_feats, state)
        s_tilde = state.s_tilde
    else:
        sup_proj = sup_feats
        s_tilde = torch.zeros((h, w), dtype=torch.float32)

    if method in {"no_adapt", "clahe_norm", "proj_uniform"}:
        mem_mode = "uniform"
        eff_grid = region_grid
    elif method == "proj_global_coreset":
        mem_mode = "global_coreset"
        eff_grid = (1, 1)
    elif method == "irsma_adaptive":
        mem_mode = "adaptive"
        eff_grid = region_grid
    else:
        raise ValueError(f"Unknown method: {method}")

    mem_grid, alloc = build_regional_memory(
        sup_proj,
        s_tilde=s_tilde,
        region_grid=eff_grid,
        budget_b=budget_b,
        m_min=m_min,
        lambda_penalty=lambda_penalty,
        mode=mem_mode,
        seed=seed,
    )
    calib_ms = (time.perf_counter() - t0) * 1000.0

    mem_stats = compute_memory_bytes(
        b_effective=alloc.b_effective,
        d=d,
        basis_grid_h=state.basis_grid_h if state else 0,
        basis_grid_w=state.basis_grid_w if state else 0,
        rank=state.rank if state else 0,
        grid_h=h if state else 0,
        grid_w=w if state else 0,
        dtype_bytes=4,
    )

    records = []
    for shift_name, t_imgs in test_imgs_by_shift.items():
        t_inf0 = time.perf_counter()
        q_proc = apply_clahe_batch(t_imgs) if method == "clahe_norm" else t_imgs
        q_feats = extract_features_batched(backbone, q_proc, device)
        q_proj = apply_projection(q_feats, state) if state is not None else q_feats

        scores = []
        maps = []
        for idx in range(q_proj.shape[0]):
            sc, amap = score_query_map(
                q_proj[idx : idx + 1],
                mem_grid=mem_grid,
                input_size=input_size,
                sigma_px=4.0,
                neighborhood_radius=1,
                pooling="max",
            )
            scores.append(sc)
            maps.append(amap.numpy())
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, q_proj.shape[0])

        maps_arr = np.stack(maps, axis=0)
        i_auroc = compute_image_auroc(scores, test_labels)
        p_auroc = compute_pixel_auroc(maps_arr, test_masks)
        f1_max = compute_pixel_f1_max(maps_arr, test_masks)
        au_pro = compute_au_pro(maps_arr, test_masks)

        overlap_info = {"mean_overlap_ratio": float("nan"), "retained_energy_ratio": float("nan")}
        if state is not None:
            anom_idx = [i for i, lbl in enumerate(test_labels) if lbl == 1]
            if anom_idx:
                overlap_info = compute_defect_subspace_overlap(
                    q_feats[anom_idx], test_masks[anom_idx], state
                )

        proc = psutil.Process()
        rss_mb = proc.memory_info().rss / (1024 ** 2)
        mps_mb = torch.mps.current_allocated_memory() / (1024 ** 2) if device.type == "mps" else 0.0

        records.append({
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
            "i_auroc": i_auroc,
            "p_auroc": p_auroc,
            "f1_max": f1_max,
            "au_pro": au_pro,
            "calib_ms": calib_ms,
            "inf_ms_per_img": inf_ms,
            "rss_mb": rss_mb,
            "mps_mb": mps_mb,
            **mem_stats,
            **overlap_info,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "mvtec_ad_2", "visa"], default="synthetic")
    parser.add_argument("--data-root", default=os.path.join(ROOT, "data"))
    parser.add_argument("--categories", nargs="+", default=["demo"])
    parser.add_argument("--methods", nargs="+", default=["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"])
    parser.add_argument("--shots", nargs="+", type=int, default=[1])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.25])
    parser.add_argument("--region-grid", default="6x6")
    parser.add_argument("--basis-grid", default="6x6")
    parser.add_argument("--probe-suite", default="standard_4")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--tau-s", type=float, default=1.0)
    parser.add_argument("--lambda-penalty", type=float, default=1.0)
    parser.add_argument("--m-min", type=int, default=1)
    parser.add_argument("--shifts", nargs="+", default=["nominal", "dark_gamma", "directional_grad"])
    parser.add_argument("--max-test-per-class", type=int, default=0, help="Optional cap for fast pilot runs; 0=all")
    parser.add_argument("--out-jsonl", default=os.path.join(ROOT, "logs", "pilot_runs.jsonl"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    region_grid = parse_grid(args.region_grid)
    basis_grid = parse_grid(args.basis_grid)

    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    all_records = []

    for cat in args.categories:
        if args.dataset == "synthetic":
            train_imgs, test_imgs_nom, test_labels, test_masks = build_synthetic_tensors(seed=args.seeds[0])
            train_items: list[SampleItem] = []
        else:
            if args.dataset == "mvtec_ad_2":
                train_items, test_items = load_mvtec_ad2_category(Path(args.data_root) / "mvtec_ad_2", cat)
            else:
                train_items, test_items = load_visa_category(Path(args.data_root) / "visa", cat)

            if args.max_test_per_class > 0:
                norm_t = [x for x in test_items if x.label == 0][: args.max_test_per_class]
                anom_t = [x for x in test_items if x.label == 1][: args.max_test_per_class]
                test_items = norm_t + anom_t

            test_imgs_nom = torch.cat([load_image_tensor(x.image_path, 336) for x in test_items], dim=0)
            test_labels = [x.label for x in test_items]
            test_masks = np.stack([load_mask_array(x.mask_path, 336) for x in test_items], axis=0)

        test_imgs_by_shift = {
            s: apply_test_illumination_shift(test_imgs_nom, s) for s in args.shifts
        }

        for k_shot in args.shots:
            for seed in args.seeds:
                if args.dataset == "synthetic":
                    sup_imgs = train_imgs[:k_shot]
                else:
                    sup_items = sample_support_items(train_items, k_shot=k_shot, seed=seed)
                    sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)

                for b_ratio in args.budgets:
                    for method in args.methods:
                        recs = evaluate_single_run(
                            backbone=backbone,
                            device=device,
                            support_imgs=sup_imgs,
                            test_imgs_by_shift=test_imgs_by_shift,
                            test_labels=test_labels,
                            test_masks=test_masks,
                            method=method,
                            region_grid=region_grid,
                            basis_grid=basis_grid,
                            budget_ratio=b_ratio,
                            probe_suite_name=args.probe_suite,
                            rank=args.rank,
                            tau_s=args.tau_s,
                            lambda_penalty=args.lambda_penalty,
                            m_min=args.m_min,
                            seed=seed,
                        )
                        for r in recs:
                            r["dataset"] = args.dataset
                            r["category"] = cat
                            all_records.append(r)
                            with open(args.out_jsonl, "a") as f:
                                f.write(json.dumps(r) + "\n")

    print(f"Completed {len(all_records)} pilot evaluations on device={device}. Saved to {args.out_jsonl}")


if __name__ == "__main__":
    main()
