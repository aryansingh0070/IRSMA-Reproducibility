#!/usr/bin/env python3
"""Phase 9 Validation-Only Anomaly-Score Aggregation Study (All 12 VisA Classes).

Selects image-level anomaly-score pooling (max, top0.5pct, top1pct, top2pct, top5pct)
strictly on train-derived validation data (disjoint normal train images + CutPaste
synthetic defects, zero test-set access), and evaluates on test across all 12 VisA
categories, 3 seeds [42, 123, 456], 4 budgets [0.01, 0.05, 0.10, 0.25], and 3 shifts.
"""

import json
import random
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
from irsma.illumination.calibration import apply_projection, fit_calibration
from irsma.datasets import list_visa_categories, load_image_tensor, load_mask_array, load_visa_category, normalize_imagenet, sample_support_items
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_image_auroc, compute_pixel_auroc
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


def score_maps_only(q_feats: torch.Tensor, bank: torch.Tensor, input_size: int = 336, sigma_px: float = 4.0) -> np.ndarray:
    n, h, w, d = q_feats.shape
    dists = torch.cdist(q_feats.reshape(-1, d), bank).min(dim=1).values.reshape(n, h, w)
    a_up = F.interpolate(dists.unsqueeze(1), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    return np.stack([gaussian_filter(a_up[i], sigma=sigma_px) for i in range(n)], axis=0)


def pool_scores(maps_arr: np.ndarray, mode: str) -> list[float]:
    n = maps_arr.shape[0]
    flat = maps_arr.reshape(n, -1)
    if mode == "max":
        return [float(flat[i].max()) for i in range(n)]
    pct_map = {"top0.5pct": 0.005, "top1pct": 0.01, "top2pct": 0.02, "top5pct": 0.05}
    pct = pct_map[mode]
    k = max(1, int(pct * flat.shape[1]))
    return [float(np.sort(flat[i])[-k:].mean()) for i in range(n)]


def make_validation_set(rem_train_items, seed: int, n_val: int = 16):
    """Build disjoint train-only validation set: n_val normal + n_val CutPaste synthetic defects."""
    rng = random.Random(seed + 999)
    chosen = rng.sample(rem_train_items, min(n_val, len(rem_train_items)))
    norm_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in chosen], dim=0)
    anom_imgs = norm_imgs.clone()
    n = norm_imgs.shape[0]
    for i in range(n):
        src_idx = (i + 1) % n
        ph = rng.randint(18, 42)
        pw = rng.randint(18, 42)
        sy = rng.randint(48, 336 - 48 - ph)
        sx = rng.randint(48, 336 - 48 - pw)
        ty = rng.randint(48, 336 - 48 - ph)
        tx = rng.randint(48, 336 - 48 - pw)
        patch = norm_imgs[src_idx, :, sy : sy + ph, sx : sx + pw]
        # Blend or invert-tint slightly to ensure realistic local defect contrast
        if i % 2 == 0:
            anom_imgs[i, :, ty : ty + ph, tx : tx + pw] = patch
        else:
            anom_imgs[i, :, ty : ty + ph, tx : tx + pw] = (1.0 - patch) * 0.7 + 0.15
    val_imgs = torch.cat([norm_imgs, anom_imgs], dim=0)
    val_labels = [0] * n + [1] * n
    return val_imgs, val_labels


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Phase 9 Aggregation Study on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = ROOT / "data" / "visa"
    out_file = ROOT / "logs" / "phase9_aggregation_study.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    categories = list_visa_categories(visa_root)
    shifts = ["nominal", "dark_gamma", "directional_grad"]
    seeds = [42, 123, 456]
    budgets = [0.01, 0.05, 0.10, 0.25]
    probes_ext6 = build_probe_suite("extended_6")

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
            st = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
            sup_p = apply_projection(sup_feats, st)
            _, h, w, _ = sup_feats.shape

            # Train-only validation set (zero test leakage)
            rem_train = [x for x in train_items if x.image_path != sup_items[0].image_path]
            val_imgs, val_labels = make_validation_set(rem_train, seed=seed, n_val=16)
            val_q_nom = extract_features_batched(backbone, val_imgs, device)
            val_q_proj = apply_projection(val_q_nom, st)

            for b_rat in budgets:
                budget_b = max(1, int(b_rat * h * w))
                eff_grid = select_feasible_grid(h, w, budget_b, max_grid=(6, 6), m_min=1)
                mem_grid, alloc = build_regional_memory(
                    sup_p, st.s_tilde, eff_grid, budget_b, m_min=1,
                    lambda_penalty=1.0, mode="adaptive_coarsen", seed=seed, global_match=True,
                )
                ir_bank = mem_grid[0][0]
                pc_bank = build_regional_memory(
                    sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=seed
                )[0][0][0]

                # Validation scores (train-only!)
                val_maps_ir = score_maps_only(val_q_proj, ir_bank)
                val_iauc_ir = {m: compute_image_auroc(pool_scores(val_maps_ir, m), val_labels) for m in POOL_MODES}
                best_val_mode_ir = max(POOL_MODES, key=lambda m: (val_iauc_ir[m], 1 if m == "top1pct" else 0))

                val_maps_pc = score_maps_only(val_q_nom, pc_bank)
                val_iauc_pc = {m: compute_image_auroc(pool_scores(val_maps_pc, m), val_labels) for m in POOL_MODES}
                best_val_mode_pc = max(POOL_MODES, key=lambda m: (val_iauc_pc[m], 1 if m == "max" else 0))

                for s in shifts:
                    ir_maps = score_maps_only(apply_projection(cached_q[s], st), ir_bank)
                    pc_maps = score_maps_only(cached_q[s], pc_bank)

                    ir_pro, ir_pauc = fast_au_pro_and_pauc(ir_maps, regions, neg_mask, total_neg, num_thresholds=100)
                    pc_pro, pc_pauc = fast_au_pro_and_pauc(pc_maps, regions, neg_mask, total_neg, num_thresholds=100)

                    ir_test_iauc = {m: compute_image_auroc(pool_scores(ir_maps, m), labels) for m in POOL_MODES}
                    pc_test_iauc = {m: compute_image_auroc(pool_scores(pc_maps, m), labels) for m in POOL_MODES}

                    rec = {
                        "category": cat, "seed": seed, "budget_ratio": b_rat, "shift": s,
                        "ir_au_pro": ir_pro, "ir_p_auroc": ir_pauc,
                        "pc_au_pro": pc_pro, "pc_p_auroc": pc_pauc,
                        "ir_val_iauc": val_iauc_ir, "ir_val_selected": best_val_mode_ir,
                        "pc_val_iauc": val_iauc_pc, "pc_val_selected": best_val_mode_pc,
                        "ir_test_iauc": ir_test_iauc,
                        "pc_test_iauc": pc_test_iauc,
                        "ir_val_adaptive_test_iauc": ir_test_iauc[best_val_mode_ir],
                        "pc_val_adaptive_test_iauc": pc_test_iauc[best_val_mode_pc],
                    }
                    with open(out_file, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    total += 1
        print(f"[{cat}] completed ({total} rows so far)", flush=True)

    print(f"DONE: {total} rows saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
