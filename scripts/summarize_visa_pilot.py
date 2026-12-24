#!/usr/bin/env python3
"""Aggregate visa_pilot_results.jsonl into exact summary tables for Phase 3 deliverables."""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PATH = str(ROOT / "logs" / "visa_pilot_results.jsonl")
rows = [json.loads(line) for line in open(PATH)]
print(f"Total rows: {len(rows)}")

def agg(filtered):
    if not filtered:
        return {}
    keys = ["i_auroc", "p_auroc", "f1_max", "au_pro", "calib_ms", "inf_ms_per_img",
            "proto_mb", "basis_mb", "meta_mb", "total_mb", "rss_mb", "mps_mb",
            "mean_overlap_ratio", "retained_energy_ratio"]
    out = {"n": len(filtered)}
    for k in keys:
        vals = [r[k] for r in filtered if r.get(k) is not None and not np.isnan(r[k])]
        out[k] = (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))
    out["b_eff"] = float(np.mean([r["b_effective"] for r in filtered]))
    out["feas_rate"] = float(np.mean([1.0 if r["feasible_with_m_min"] else 0.0 for r in filtered]))
    return out

print("\n=== 1. MAIN 5-METHOD COMPARISON (averaged across candle, pcb1, cashew; seeds 42,123; all 4 budgets) ===")
main_rows = [r for r in rows if r["study"] == "main_5methods"]
for shift in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {shift} --")
    for m in ["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"]:
        s = agg([r for r in main_rows if r["shift"] == shift and r["method"] == m])
        print(f"{m:20s} | I-AUC={s['i_auroc'][0]:.4f}±{s['i_auroc'][1]:.4f} | P-AUC={s['p_auroc'][0]:.4f} | "
              f"F1={s['f1_max'][0]:.4f} | AU-PRO={s['au_pro'][0]:.4f}±{s['au_pro'][1]:.4f} | "
              f"TotalMB={s['total_mb'][0]:.3f} | CalibMS={s['calib_ms'][0]:.1f} | InfMS={s['inf_ms_per_img'][0]:.1f}")

print("\n=== 1b. MAIN 5-METHOD BY CATEGORY (averaged across seeds & budgets) ===")
for cat in ["candle", "pcb1", "cashew"]:
    print(f"\n-- Category: {cat} (nominal vs dark_gamma vs directional_grad AU-PRO / I-AUROC) --")
    for m in ["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"]:
        parts = []
        for sh in ["nominal", "dark_gamma", "directional_grad"]:
            s = agg([r for r in main_rows if r["category"] == cat and r["shift"] == sh and r["method"] == m])
            parts.append(f"{sh[:4]}: PRO={s['au_pro'][0]:.4f}/F1={s['f1_max'][0]:.4f}/IAUC={s['i_auroc'][0]:.4f}")
        print(f"{m:20s} | " + " | ".join(parts))

print("\n=== 2. MEMORY BUDGET SWEEP (main_5methods, averaged across categories & seeds) ===")
for b_rat in [0.01, 0.05, 0.10, 0.25]:
    print(f"\n-- Budget ratio={b_rat:.2f} --")
    for m in ["no_adapt", "clahe_norm", "proj_uniform", "proj_global_coreset", "irsma_adaptive"]:
        s_nom = agg([r for r in main_rows if r["budget_ratio"] == b_rat and r["shift"] == "nominal" and r["method"] == m])
        s_drk = agg([r for r in main_rows if r["budget_ratio"] == b_rat and r["shift"] == "dark_gamma" and r["method"] == m])
        s_dir = agg([r for r in main_rows if r["budget_ratio"] == b_rat and r["shift"] == "directional_grad" and r["method"] == m])
        print(f"{m:20s} | B_eff={s_nom['b_eff']:5.1f} feas={s_nom['feas_rate']:.2f} | "
              f"nomPRO={s_nom['au_pro'][0]:.4f} darkPRO={s_drk['au_pro'][0]:.4f} dirPRO={s_dir['au_pro'][0]:.4f} | "
              f"protoMB={s_nom['proto_mb'][0]:.4f} basisMB={s_nom['basis_mb'][0]:.4f} metaMB={s_nom['meta_mb'][0]:.4f} totalMB={s_nom['total_mb'][0]:.4f}")

print("\n=== 3. CONFIGURATION COMPARISON (config_grid_basis, pcb1 & candle, seed=42) ===")
cfg_rows = [r for r in rows if r["study"] == "config_grid_basis"]
for rg, bg in [("6x6", "6x6"), ("8x8", "8x8"), ("6x6", "24x24"), ("24x24", "24x24")]:
    for b_rat in [0.01, 0.05, 0.10, 0.25]:
        sub = [r for r in cfg_rows if r["region_grid"] == rg and r["basis_grid"] == bg and r["budget_ratio"] == b_rat]
        s_nom = agg([r for r in sub if r["shift"] == "nominal"])
        s_drk = agg([r for r in sub if r["shift"] == "dark_gamma"])
        s_dir = agg([r for r in sub if r["shift"] == "directional_grad"])
        print(f"G={rg:5s} Bgrid={bg:5s} rho={b_rat:.2f} | B={s_nom['b_eff']:5.1f} feas={s_nom['feas_rate']:.2f} | "
              f"nomPRO={s_nom['au_pro'][0]:.4f} darkPRO={s_drk['au_pro'][0]:.4f} dirPRO={s_dir['au_pro'][0]:.4f} | "
              f"totalMB={s_nom['total_mb'][0]:.3f} (basis={s_nom['basis_mb'][0]:.3f}) | infMS={s_nom['inf_ms_per_img'][0]:.1f}")

print("\n=== 4. ABLATIONS (pcb1 & candle, rho=0.10, G=6x6, seed=42) ===")
for study_name, key in [("ablation_probe", "probe_suite"), ("ablation_rank", "rank"), ("ablation_tau", "tau_s")]:
    print(f"\n-- {study_name} --")
    sub = [r for r in rows if r["study"] == study_name]
    vals = sorted(list(set(r[key] for r in sub)))
    for v in vals:
        s_nom = agg([r for r in sub if r[key] == v and r["shift"] == "nominal"])
        s_drk = agg([r for r in sub if r[key] == v and r["shift"] == "dark_gamma"])
        s_dir = agg([r for r in sub if r[key] == v and r["shift"] == "directional_grad"])
        print(f"{str(v):12s} | nomPRO={s_nom['au_pro'][0]:.4f} darkPRO={s_drk['au_pro'][0]:.4f} dirPRO={s_dir['au_pro'][0]:.4f} | "
              f"nomF1={s_nom['f1_max'][0]:.4f} | overlap={s_nom['mean_overlap_ratio'][0]:.4f} | retained={s_nom['retained_energy_ratio'][0]:.4f}")
