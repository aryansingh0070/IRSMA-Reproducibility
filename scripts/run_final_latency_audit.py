#!/usr/bin/env python3
"""Task 3: Warmup-Controlled MPS Latency Audit (Preprocessing, Backbone, Scoring separated)."""

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.baselines import fit_fastrecon_projector
from irsma.calibration import apply_projection, fit_calibration
from irsma.datasets import load_image_tensor, load_visa_category, normalize_imagenet, sample_support_items
from irsma.memory import build_regional_memory, select_feasible_grid
from irsma.probes import apply_test_illumination_shift, build_probe_suite


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Latency Audit on device={device}", flush=True)
    backbone = DINOv2FeatureExtractor(input_size=336, aggregation="mean").to(device)
    visa_root = ROOT / "data" / "visa"
    tr, te = load_visa_category(visa_root, "pcb1")
    sub_test = [x for x in te if x.label == 0][:25] + [x for x in te if x.label == 1][:25]
    test_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sub_test], dim=0)  # (50, 3, 336, 336)
    n_imgs = test_imgs.shape[0]

    # One-time calibration (excluded from inference latency)
    sup_items = sample_support_items(tr, 1, 42)
    sup_imgs = torch.cat([load_image_tensor(x.image_path, 336) for x in sup_items], dim=0)
    sup_feats = backbone(normalize_imagenet(sup_imgs.to(device))).detach().cpu()
    probes = build_probe_suite("extended_6")
    probe_feats = torch.stack([backbone(normalize_imagenet(fn(sup_imgs).to(device))).detach().cpu() for _, fn in probes], dim=1)
    st = fit_calibration(sup_feats, probe_feats, rank=2, tau_s=1.0, basis_grid=(6, 6), use_gating=True)
    _, h, w, d = sup_feats.shape
    budget_b = int(0.10 * h * w)
    pc_bank = build_regional_memory(sup_feats, torch.zeros(h, w), (1, 1), budget_b, mode="global_coreset", seed=42)[0][0][0].to(device)
    fr_pres = fit_fastrecon_projector(pc_bank.cpu(), mu=0.1).to(device)
    ir_bank = build_regional_memory(apply_projection(sup_feats, st), st.s_tilde, (6, 6), budget_b, m_min=1, mode="adaptive_coarsen", seed=42, global_match=True)[0][0][0].to(device)

    # Pre-extract nominal features for scoring timing
    q_feats = backbone(normalize_imagenet(test_imgs[:16].to(device))).detach().cpu()
    sync(device)

    # Warmup (10 iterations)
    for _ in range(10):
        shifted = apply_test_illumination_shift(test_imgs[:16], "directional_grad")
        normed = normalize_imagenet(shifted.to(device))
        f = backbone(normed)
        _ = torch.cdist(f.reshape(-1, d), ir_bank)
    sync(device)

    n_reps = 30
    pre_ms, bb_ms = [], []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        shifted = apply_test_illumination_shift(test_imgs, "directional_grad")
        normed_batches = [normalize_imagenet(shifted[i : i + 16].to(device)) for i in range(0, n_imgs, 16)]
        sync(device)
        t1 = time.perf_counter()
        feats = [backbone(b) for b in normed_batches]
        sync(device)
        t2 = time.perf_counter()
        pre_ms.append(((t1 - t0) * 1000.0) / n_imgs)
        bb_ms.append(((t2 - t1) * 1000.0) / n_imgs)

    q_cpu = torch.cat(feats, dim=0).detach().cpu()

    def time_scoring(mode: str):
        vals = []
        for _ in range(n_reps):
            t0 = time.perf_counter()
            if mode == "PatchCore":
                dists = torch.cdist(q_cpu.reshape(-1, d).to(device), pc_bank).min(dim=1).values.reshape(n_imgs, h, w)
            elif mode == "FastRecon":
                res = torch.matmul(q_cpu.to(device), fr_pres.t())
                dists = torch.linalg.norm(res, dim=-1)
            else:
                qp = apply_projection(q_cpu, st)
                dists = torch.cdist(qp.reshape(-1, d).to(device), ir_bank).min(dim=1).values.reshape(n_imgs, h, w)
            a_up = F.interpolate(dists.unsqueeze(1), size=(336, 336), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
            maps = np.stack([gaussian_filter(a_up[i], sigma=4.0) for i in range(n_imgs)], axis=0)
            _ = [float(np.sort(maps[i].ravel())[-1128:].mean()) for i in range(n_imgs)]
            sync(device)
            vals.append(((time.perf_counter() - t0) * 1000.0) / n_imgs)
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    res = {
        "device": str(device),
        "n_reps": n_reps,
        "batch_size": 16,
        "n_imgs": n_imgs,
        "preprocessing_ms": {"mean": round(float(np.mean(pre_ms)), 3), "std": round(float(np.std(pre_ms, ddof=1)), 3)},
        "backbone_ms": {"mean": round(float(np.mean(bb_ms)), 3), "std": round(float(np.std(bb_ms, ddof=1)), 3)},
        "scoring_ms": {},
    }
    for m in ["PatchCore", "FastRecon", "IRSMA_v2_opt"]:
        mu, sd = time_scoring(m)
        e2e_mu = res["preprocessing_ms"]["mean"] + res["backbone_ms"]["mean"] + mu
        e2e_sd = float(np.sqrt(res["preprocessing_ms"]["std"]**2 + res["backbone_ms"]["std"]**2 + sd**2))
        res["scoring_ms"][m] = {"mean": round(mu, 3), "std": round(sd, 3), "e2e_mean": round(e2e_mu, 3), "e2e_std": round(e2e_sd, 3)}

    out_path = ROOT / "experiments" / "final_latency_audit.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
