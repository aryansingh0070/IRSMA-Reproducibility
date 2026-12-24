#!/usr/bin/env python3
"""Small feature-extraction smoke test for MacBook Air M3 (MPS + CPU)."""

import os
import sys
import time
import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.path.join(ROOT, "src"))

from irsma.backbone import DINOv2FeatureExtractor
from irsma.logging_utils import setup_logger, log_event


def main() -> None:
    with open(os.path.join(ROOT, "configs/default.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger, jsonl_path = setup_logger(cfg["logging"]["log_dir"], "smoke_test")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device} | PyTorch: {torch.__version__}")

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 ** 2)

    t0 = time.perf_counter()
    extractor = DINOv2FeatureExtractor(
        model_name=cfg["backbone"]["name"],
        input_size=cfg["backbone"]["input_size"],
        layers_1_indexed=cfg["backbone"]["layers_1_indexed"],
        aggregation=cfg["backbone"]["layer_aggregation"],
        pretrained=True,
    ).to(device)
    load_s = time.perf_counter() - t0
    logger.info(f"Loaded {cfg['backbone']['name']} in {load_s:.2f}s")

    torch.manual_seed(cfg["experiment"]["seed"])
    x = torch.randn(1, 3, cfg["backbone"]["input_size"], cfg["backbone"]["input_size"], device=device)

    # Warmup + timed forward
    _ = extractor(x)
    if device.type == "mps":
        torch.mps.synchronize()
    t1 = time.perf_counter()
    feat = extractor(x)
    if device.type == "mps":
        torch.mps.synchronize()
    fwd_ms = (time.perf_counter() - t1) * 1000.0

    # Stability & shape checks
    expected_hw = cfg["backbone"]["input_size"] // 14
    assert feat.shape == (1, expected_hw, expected_hw, cfg["backbone"]["feature_dim"]), f"Bad shape: {feat.shape}"
    assert torch.isfinite(feat).all(), "Non-finite values detected in features!"

    feat_cpu = feat.detach().cpu()
    norms = torch.linalg.norm(feat_cpu, dim=-1)
    rss_after = proc.memory_info().rss / (1024 ** 2)
    mps_alloc = torch.mps.current_allocated_memory() / (1024 ** 2) if device.type == "mps" else 0.0

    summary = {
        "event": "smoke_test_complete",
        "device": str(device),
        "output_shape": list(feat.shape),
        "finite": True,
        "patch_norm_mean": float(norms.mean()),
        "patch_norm_std": float(norms.std()),
        "forward_ms": round(fwd_ms, 2),
        "rss_before_mb": round(rss_before, 1),
        "rss_after_mb": round(rss_after, 1),
        "mps_allocated_mb": round(mps_alloc, 1),
    }
    log_event(jsonl_path, summary)
    logger.info(f"Smoke test PASSED: {summary}")


if __name__ == "__main__":
    main()
