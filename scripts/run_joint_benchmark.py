#!/usr/bin/env python3
"""Category-wise Joint Benchmark Runner for VisA and MVTec AD 2 (test_public).

Preserves all existing scripts/logs and adds:
- --dataset {visa,mvtec_ad_2}
- --categories <cat1> <cat2> ...
- --append with duplicate-record detection & interrupted-run recovery
- Separate per-category JSONL logs under --out-dir
- --dry-run mode to inspect categories, split counts, and disk space
- Train-only validation (val_adapt) and test_public-only evaluation assertions
"""

import argparse
import json
import random
import shutil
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
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.evaluation.metrics import compute_image_auroc
from irsma.illumination.probes import apply_test_illumination_shift, build_probe_suite

POOL_MODES = ["max", "top0.5pct", "top1pct", "top2pct", "top5pct"]
METHODS = ["PatchCore_fp16", "FastRecon_fp16", "proj_global_coreset_ext6_int8", "IRSMA_v2_opt"]


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 ** 2)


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
    if len(ths_k) < 2:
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
        proto_b, basis_b, meta_b = 0, d * d * 2, 0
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


def load_existing_keys(jsonl_path: Path) -> set[tuple]:
    keys: set[tuple] = set()
    dups = 0
    if not jsonl_path.exists():
        return keys
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["category"], r["seed"], float(r["budget_ratio"]), r["method"], r["shift"])
            if k in keys:
                dups += 1
            keys.add(k)
    if dups > 0:
        print(f"WARNING: Found {dups} duplicate records already in {jsonl_path.name}", flush=True)
    return keys


def load_category_items(dataset: str, data_root: Path, cat: str):
    if dataset == "visa":
        return load_visa_category(data_root, cat)
    return load_mvtec_ad2_category(data_root, cat, test_split="test_public")


def main() -> None:
    parser = argparse.ArgumentParser(description="Category-wise joint benchmark runner for VisA & MVTec AD 2.")
    parser.add_argument("--dataset", choices=["visa", "mvtec_ad_2"], required=True)
    parser.add_argument("--data-root", default=None, help="Override dataset root directory.")
    parser.add_argument("--categories", nargs="+", default=None, help="Specific categories to evaluate.")
    parser.add_argument("--out-dir", default=str(ROOT / "logs" / "per_category"), help="Directory for per-category JSONL logs.")
    parser.add_argument("--append", action="store_true", help="Resume/append without deleting existing per-category JSONL logs.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect categories, splits, and disk space without running models.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.25])
    parser.add_argument("--shifts", nargs="+", default=None, help="Defaults to [nominal] for mvtec_ad_2, [nominal, dark_gamma, directional_grad] for visa.")
    parser.add_argument("--max-test-per-class", type=int, default=25, help="Max normal/anomalous test images per category (0 = all).")
    args = parser.parse_args()

    data_root = Path(args.data_root) if args.data_root else (ROOT / "data" / args.dataset)
    shifts = args.shifts if args.shifts is not None else (["nominal"] if args.dataset == "mvtec_ad_2" else ["nominal", "dark_gamma", "directional_grad"])

    available = list_visa_categories(data_root) if args.dataset == "visa" else list_mvtec_ad2_categories(data_root)
    if not available:
        print(f"ERROR: No valid {args.dataset} categories found under {data_root}", file=sys.stderr)
        sys.exit(1)

    if args.categories:
        missing = [c for c in args.categories if c not in available]
        if missing:
            print(f"ERROR: Requested categories not found under {data_root}: {missing}. Available: {available}", file=sys.stderr)
            sys.exit(1)
        categories = args.categories
    else:
        categories = available

    out_dir = Path(args.out_dir)
    if args.dry_run:
        du = shutil.disk_usage(data_root)
        free_gb = du.free / (1024 ** 3)
        print(f"DRY RUN: dataset={args.dataset}, root={data_root}, free_disk={free_gb:.2f} GiB")
        print(f"Shifts={shifts}, Seeds={args.seeds}, Budgets={args.budgets}, Methods={METHODS}")
        for c in categories:
            tr, te = load_category_items(args.dataset, data_root, c)
            tr_paths = {x.image_path for x in tr}
            te_paths = {x.image_path for x in te}
            assert len(tr_paths & te_paths) == 0, f"Train/test overlap detected in {c}!"
            n0 = sum(1 for x in te if x.label == 0)
            n1 = sum(1 for x in te if x.label == 1)
            mb = dir_size_mb(data_root / c)
            exp_rows = len(args.seeds) * len(args.budgets) * len(METHODS) * len(shifts)
            print(f"  {c:16s} | disk={mb:7.1f} MB | train_good={len(tr):4d} | test_norm={n0:3d}, test_anom={n1:3d} | expected_rows={exp_rows}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Joint Benchmark ({args.dataset}) on device={device}, categories={categories}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    probes_ext6 = build_probe_suite("extended_6")

    for cat in categories:
        cat_log = out_dir / f"{args.dataset}_{cat}.jsonl"
        if not args.append and cat_log.exists():
            cat_log.unlink()
        completed_keys = load_existing_keys(cat_log) if args.append else set()

        train_items, test_items = load_category_items(args.dataset, data_root, cat)
        # Strict leakage guard: train and test must be disjoint
        assert len({x.image_path for x in train_items} & {x.image_path for x in test_items}) == 0, f"Overlap in {cat}"

        norm_t = [x for x in test_items if x.label == 0]
        anom_t = [x for x in test_items if x.label == 1]
        if args.max_test_per_class > 0:
            norm_t = norm_t[: args.max_test_per_class]
            anom_t = anom_t[: args.max_test_per_class]
        sub_test = norm_t + anom_t
        test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)
        labels = [x.label for x in sub_test]
        masks = np.stack([load_mask_array(x.mask_path, 336) for x in sub_test], axis=0)
        regions, neg_mask, total_neg = precompute_pro_regions(masks)
        cached_q = {s: extract_features_batched(backbone, apply_test_illumination_shift(test_imgs, s), device) for s in shifts}

        written = 0
        skipped = 0
        for seed in args.seeds:
            sup_items = sample_support_items(train_items, k_shot=1, seed=seed)
            rem_train = [x for x in train_items if x.image_path != sup_items[0].image_path]
            assert len(rem_train) >= 1, f"Insufficient remaining train images in {cat}"

            sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
            sup_feats = extract_features_batched(backbone, sup_imgs, device)
            probe_feats = torch.stack([extract_features_batched(backbone, fn(sup_imgs), device) for _, fn in probes_ext6], dim=1)
            st_fp32 = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
            st_int8 = quantize_fbar_int8_per_cell(st_fp32)
            sup_proj = apply_projection(sup_feats, st_int8)
            _, h, w, d = sup_feats.shape

            val_imgs, val_labels = make_validation_set(rem_train, seed=seed, n_val=min(16, len(rem_train)))
            val_q_proj = apply_projection(extract_features_batched(backbone, val_imgs, device), st_int8)
            cached_q_proj = {s: apply_projection(cached_q[s], st_int8) for s in shifts}

            for b_rat in args.budgets:
                # Check if all methods & shifts for this (cat, seed, b_rat) are already completed
                pending = [
                    (m, s) for m in METHODS for s in shifts
                    if (cat, seed, float(b_rat), m, s) not in completed_keys
                ]
                if not pending:
                    skipped += len(METHODS) * len(shifts)
                    continue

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

                val_maps_ir = score_global_maps(val_q_proj, ir_bank, device)
                val_iauc_ir = {pm: compute_image_auroc(pool_scores(val_maps_ir, pm), val_labels) for pm in POOL_MODES}
                best_pool_ir = max(POOL_MODES, key=lambda pm: (val_iauc_ir[pm], 1 if pm == "top1pct" else 0))

                for m in METHODS:
                    mem_stats = memory_breakdown(m, alloc.b_effective if m != "PatchCore_fp16" else budget_b, d, 6, 6, 2, h, w)
                    for s in shifts:
                        key = (cat, seed, float(b_rat), m, s)
                        if key in completed_keys:
                            skipped += 1
                            continue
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
                            "dataset": args.dataset, "category": cat, "seed": seed, "budget_ratio": float(b_rat),
                            "method": m, "shift": s, "b_effective": alloc.b_effective,
                            "pooling": pool_used,
                            "au_pro": au_pro, "i_auroc": i_auroc, "p_auroc": p_auroc,
                            **mem_stats,
                        }
                        if m == "IRSMA_v2_opt":
                            rec["i_auroc_max"] = compute_image_auroc(pool_scores(maps_arr, "max"), labels)
                        with open(cat_log, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        completed_keys.add(key)
                        written += 1

        print(f"[{cat}] done: wrote={written}, skipped_existing={skipped} -> {cat_log}", flush=True)


if __name__ == "__main__":
    main()
