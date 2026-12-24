#!/usr/bin/env python3
"""Compare Phase 3 vs Phase 3.5 VisA validation results."""

import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

v1 = [json.loads(l) for l in open(ROOT / "logs" / "visa_pilot_results.jsonl") if json.loads(l)["study"] == "main_5methods"]
v2 = [json.loads(l) for l in open(ROOT / "logs" / "visa_validation_v2.jsonl")]


def stats(rows):
    return {
        k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
        for k in ["i_auroc", "p_auroc", "f1_max", "au_pro", "calib_ms", "inf_ms_per_img", "total_mb", "meta_mb", "basis_mb"]
    }


print("=== OVERALL ACROSS ALL 4 BUDGETS (candle, pcb1, cashew; seeds 42,123) ===")
for sh in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {sh} --")
    for m in ["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"]:
        s = stats([r for r in v1 if r["shift"] == sh and r["method"] == m])
        ia, pa, f1, pr, mb, inf = s["i_auroc"], s["p_auroc"], s["f1_max"], s["au_pro"], s["total_mb"], s["inf_ms_per_img"]
        print(f"v1 {m:24s} | IAUC={ia[0]:.4f}±{ia[1]:.4f} | PAUC={pa[0]:.4f} | F1={f1[0]:.4f} | PRO={pr[0]:.4f}±{pr[1]:.4f} | MB={mb[0]:.3f} | Inf={inf[0]:.1f}ms")
    for var in ["irsma_coarsen_local", "irsma_coarsen_global", "irsma_weighted_coreset", "proj_global_coreset_ext6"]:
        s = stats([r for r in v2 if r["study"] == "revision_v2" and r["shift"] == sh and r["variant"] == var])
        ia, pa, f1, pr, mb, inf = s["i_auroc"], s["p_auroc"], s["f1_max"], s["au_pro"], s["total_mb"], s["inf_ms_per_img"]
        print(f"v2 {var:24s} | IAUC={ia[0]:.4f}±{ia[1]:.4f} | PAUC={pa[0]:.4f} | F1={f1[0]:.4f} | PRO={pr[0]:.4f}±{pr[1]:.4f} | MB={mb[0]:.3f} | Inf={inf[0]:.1f}ms")

print("\n=== BY BUDGET (AU-PRO: nominal / dark_gamma / directional_grad) ===")
for b in [0.01, 0.05, 0.10, 0.25]:
    print(f"\n-- rho={b:.2f} --")
    for label, src, key, val in [
        ("v1 irsma_adaptive", v1, "method", "irsma_adaptive"),
        ("v1 proj_global_coreset", v1, "method", "proj_global_coreset"),
        ("v2 irsma_coarsen_local", [r for r in v2 if r["study"] == "revision_v2"], "variant", "irsma_coarsen_local"),
        ("v2 irsma_coarsen_global", [r for r in v2 if r["study"] == "revision_v2"], "variant", "irsma_coarsen_global"),
        ("v2 irsma_weighted_coreset", [r for r in v2 if r["study"] == "revision_v2"], "variant", "irsma_weighted_coreset"),
        ("v2 proj_global_coreset_ext6", [r for r in v2 if r["study"] == "revision_v2"], "variant", "proj_global_coreset_ext6"),
    ]:
        p_nom = np.mean([r["au_pro"] for r in src if r[key] == val and r["budget_ratio"] == b and r["shift"] == "nominal"])
        p_drk = np.mean([r["au_pro"] for r in src if r[key] == val and r["budget_ratio"] == b and r["shift"] == "dark_gamma"])
        p_dir = np.mean([r["au_pro"] for r in src if r[key] == val and r["budget_ratio"] == b and r["shift"] == "directional_grad"])
        feas = np.mean([1.0 if r["feasible_with_m_min"] else 0.0 for r in src if r[key] == val and r["budget_ratio"] == b])
        print(f"{label:28s} | feas={feas:.2f} | nom={p_nom:.4f} | dark={p_drk:.4f} | dir={p_dir:.4f}")

print("\n=== COMPRESSION ABLATION (candle, pcb1; seed=42; irsma_weighted_coreset) ===")
comp_rows = [r for r in v2 if r["study"] == "compression_ablation"]
for b in [0.01, 0.10]:
    for comp in [False, True]:
        sub = [r for r in comp_rows if r["budget_ratio"] == b and r["compress_calib"] == comp]
        s = stats(sub)
        p_nom = np.mean([r["au_pro"] for r in sub if r["shift"] == "nominal"])
        p_drk = np.mean([r["au_pro"] for r in sub if r["shift"] == "dark_gamma"])
        p_dir = np.mean([r["au_pro"] for r in sub if r["shift"] == "directional_grad"])
        print(f"rho={b:.2f} comp={str(comp):5s} | nom={p_nom:.4f} dark={p_drk:.4f} dir={p_dir:.4f} | basisMB={s['basis_mb'][0]:.4f} metaMB={s['meta_mb'][0]:.4f} totalMB={s['total_mb'][0]:.4f}")
