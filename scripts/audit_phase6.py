#!/usr/bin/env python3
"""Phase 6 Independent Audit & Statistical Analysis of 2,268 VisA Evaluations."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in open(ROOT / "logs" / "phase5_visa_benchmark.jsonl")]

print(f"1. ROW COUNT: {len(rows)} (expected 2268)")
print("   K-shot counts:", Counter(r["k_shot"] for r in rows))
print("   Methods:", Counter(r["method"] for r in rows))
print("   Shifts:", Counter(r["shift"] for r in rows))
print("   Categories:", len(Counter(r["category"] for r in rows)), sorted(Counter(r["category"] for r in rows).keys()))
print("   Seeds:", sorted(Counter(r["seed"] for r in rows).keys()))
print("   NaNs:", sum(1 for r in rows for k in ["i_auroc", "p_auroc", "f1_max", "au_pro"] if np.isnan(r[k])))

# 2. Paired statistical tests (K=1: 144 matched tuples per shift)
k1 = [r for r in rows if r["k_shot"] == 1]
idx_k1 = {(r["method"], r["category"], r["seed"], r["budget_ratio"], r["shift"]): r for r in k1}
cats = sorted(list(set(r["category"] for r in k1)))
seeds = sorted(list(set(r["seed"] for r in k1)))
budgets = sorted(list(set(r["budget_ratio"] for r in k1)))

print("\n2. K=1 PAIRED STATISTICAL COMPARISONS (IRSMA_v2 vs Baselines, n=144 per shift):")
for sh in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {sh} --")
    for base in ["PatchCore", "FastRecon", "proj_global_coreset_ext6"]:
        diffs_pro, diffs_pauc, diffs_iauc = [], [], []
        wins = 0
        for c in cats:
            for s in seeds:
                for b in budgets:
                    a = idx_k1[("IRSMA_v2", c, s, b, sh)]
                    ref = idx_k1[(base, c, s, b, sh)]
                    dp = a["au_pro"] - ref["au_pro"]
                    diffs_pro.append(dp)
                    diffs_pauc.append(a["p_auroc"] - ref["p_auroc"])
                    diffs_iauc.append(a["i_auroc"] - ref["i_auroc"])
                    if dp > 0:
                        wins += 1
        d_arr = np.array(diffs_pro)
        mean_d = float(d_arr.mean())
        se_d = float(d_arr.std(ddof=1) / np.sqrt(len(d_arr)))
        ci95 = 1.96 * se_d
        t_stat, p_val = stats.ttest_rel(
            [idx_k1[("IRSMA_v2", c, s, b, sh)]["au_pro"] for c in cats for s in seeds for b in budgets],
            [idx_k1[(base, c, s, b, sh)]["au_pro"] for c in cats for s in seeds for b in budgets],
        )
        w_stat, w_pval = stats.wilcoxon(d_arr)
        print(f"  vs {base:24s} | dAU-PRO={mean_d:+.4f} ± {ci95:.4f} (95% CI) | wins={wins}/144 | "
              f"t-p={p_val:.2e} | wilcoxon-p={w_pval:.2e} | dP-AUC={np.mean(diffs_pauc):+.4f} | dI-AUC={np.mean(diffs_iauc):+.4f}")

# 3. K=2 Paired statistical tests (n=36 per shift, rho=0.10)
k2 = [r for r in rows if r["k_shot"] == 2]
idx_k2 = {(r["method"], r["category"], r["seed"], r["shift"]): r for r in k2}
print("\n3. K=2 PAIRED STATISTICAL COMPARISONS (IRSMA_v2 vs Baselines, n=36 per shift, rho=0.10):")
for sh in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {sh} --")
    for base in ["PatchCore", "FastRecon", "SPARC", "proj_global_coreset_ext6"]:
        d_pro = np.array([idx_k2[("IRSMA_v2", c, s, sh)]["au_pro"] - idx_k2[(base, c, s, sh)]["au_pro"] for c in cats for s in seeds])
        d_iauc = np.array([idx_k2[("IRSMA_v2", c, s, sh)]["i_auroc"] - idx_k2[(base, c, s, sh)]["i_auroc"] for c in cats for s in seeds])
        ci95 = 1.96 * float(d_pro.std(ddof=1) / np.sqrt(len(d_pro)))
        _, w_p = stats.wilcoxon(d_pro)
        wins = int((d_pro > 0).sum())
        print(f"  vs {base:24s} | dAU-PRO={d_pro.mean():+.4f} ± {ci95:.4f} | wins={wins}/36 | wilcoxon-p={w_p:.2e} | dI-AUC={d_iauc.mean():+.4f}")
