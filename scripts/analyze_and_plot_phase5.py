#!/usr/bin/env python3
"""Analyze 2,268 Phase 5 VisA benchmark evaluations and generate publication-quality figures."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in open(ROOT / "logs" / "phase5_visa_benchmark.jsonl")]
fig_dir = ROOT / "experiments" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

print(f"Total Phase 5 rows: {len(rows)}")
nans = sum(1 for r in rows for k in ["i_auroc", "p_auroc", "f1_max", "au_pro"] if np.isnan(r[k]))
print(f"NaN entries: {nans}")

def ms(sub, k):
    vals = [r[k] for r in sub]
    return float(np.mean(vals)), float(np.std(vals))

# 1. K=1 Overall across 12 classes, 3 seeds, 4 budgets
k1 = [r for r in rows if r["k_shot"] == 1]
print("\n=== 1. K=1 OVERALL (12 VisA classes x 3 seeds x 4 budgets = 144 runs per method/shift) ===")
for sh in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {sh} --")
    for m in ["PatchCore", "FastRecon", "proj_global_coreset_ext6", "IRSMA_v2"]:
        sub = [r for r in k1 if r["shift"] == sh and r["method"] == m]
        ia = ms(sub, "i_auroc"); pa = ms(sub, "p_auroc"); pr = ms(sub, "au_pro"); f1 = ms(sub, "f1_max")
        mb = ms(sub, "total_mb"); inf = ms(sub, "inf_ms_per_img"); cal = ms(sub, "calib_ms")
        print(f"{m:24s} | I-AUC={ia[0]:.4f}±{ia[1]:.4f} | P-AUC={pa[0]:.4f}±{pa[1]:.4f} | "
              f"AU-PRO={pr[0]:.4f}±{pr[1]:.4f} | F1={f1[0]:.4f}±{f1[1]:.4f} | "
              f"MB={mb[0]:.3f} | Cal={cal[0]:.1f}ms | Inf={inf[0]:.2f}ms")

# 2. K=1 By Budget
print("\n=== 2. K=1 BY BUDGET (12 classes x 3 seeds = 36 runs per point) ===")
for b in [0.01, 0.05, 0.10, 0.25]:
    print(f"\n-- rho={b:.2f} --")
    for m in ["PatchCore", "FastRecon", "proj_global_coreset_ext6", "IRSMA_v2"]:
        s_n = ms([r for r in k1 if r["budget_ratio"] == b and r["method"] == m and r["shift"] == "nominal"], "au_pro")
        s_d = ms([r for r in k1 if r["budget_ratio"] == b and r["method"] == m and r["shift"] == "dark_gamma"], "au_pro")
        s_g = ms([r for r in k1 if r["budget_ratio"] == b and r["method"] == m and r["shift"] == "directional_grad"], "au_pro")
        mb = ms([r for r in k1 if r["budget_ratio"] == b and r["method"] == m and r["shift"] == "nominal"], "total_mb")[0]
        print(f"{m:24s} | nom={s_n[0]:.4f}±{s_n[1]:.4f} | dark={s_d[0]:.4f}±{s_d[1]:.4f} | dir={s_g[0]:.4f}±{s_g[1]:.4f} | MB={mb:.3f}")

# 3. K=2 at rho=0.10 (including SPARC)
k2 = [r for r in rows if r["k_shot"] == 2]
print("\n=== 3. K=2 AT rho=0.10 (12 classes x 3 seeds = 36 runs per method/shift) ===")
for sh in ["nominal", "dark_gamma", "directional_grad"]:
    print(f"\n-- Shift: {sh} --")
    for m in ["PatchCore", "FastRecon", "SPARC", "proj_global_coreset_ext6", "IRSMA_v2"]:
        sub = [r for r in k2 if r["shift"] == sh and r["method"] == m]
        ia = ms(sub, "i_auroc"); pa = ms(sub, "p_auroc"); pr = ms(sub, "au_pro"); f1 = ms(sub, "f1_max")
        mb = ms(sub, "total_mb")[0]
        print(f"{m:24s} | I-AUC={ia[0]:.4f}±{ia[1]:.4f} | P-AUC={pa[0]:.4f} | AU-PRO={pr[0]:.4f}±{pr[1]:.4f} | F1={f1[0]:.4f} | MB={mb:.3f}")

# 4. Category-wise at K=1, rho=0.10 under directional_grad
print("\n=== 4. CATEGORY-WISE AU-PRO (K=1, rho=0.10, directional_grad) ===")
cats = sorted(list(set(r["category"] for r in rows)))
for c in cats:
    vals = {m: ms([r for r in k1 if r["category"] == c and r["budget_ratio"] == 0.10 and r["shift"] == "directional_grad" and r["method"] == m], "au_pro")[0]
            for m in ["PatchCore", "FastRecon", "proj_global_coreset_ext6", "IRSMA_v2"]}
    print(f"{c:12s} | PatchCore={vals['PatchCore']:.4f} | FastRecon={vals['FastRecon']:.4f} | CoreExt6={vals['proj_global_coreset_ext6']:.4f} | IRSMA_v2={vals['IRSMA_v2']:.4f}")

# --- Generate Figures ---
plt.rcParams.update({"font.size": 10, "figure.dpi": 200})

# Figure 1: AU-PRO vs Budget across 3 shifts (K=1)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
budgets = [0.01, 0.05, 0.10, 0.25]
styles = {
    "PatchCore": ("--", "o", "#555555", "PatchCore"),
    "FastRecon": (":", "s", "#8c564b", "FastRecon"),
    "proj_global_coreset_ext6": ("-.", "^", "#1f77b4", "Proj + Global Coreset"),
    "IRSMA_v2": ("-", "D", "#d62728", "IRSMA v2 (Ours)"),
}
for ax, sh, title in zip(axes, ["nominal", "dark_gamma", "directional_grad"], ["Nominal Lighting", "Dark-Gamma Shift", "Directional Gradient Shift"]):
    for m, (ls, mk, col, lbl) in styles.items():
        ys = [ms([r for r in k1 if r["budget_ratio"] == b and r["method"] == m and r["shift"] == sh], "au_pro")[0] for b in budgets]
        ax.plot([b * 100 for b in budgets], ys, linestyle=ls, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Prototype Budget $\\rho$ (%)")
    ax.set_xticks([1, 5, 10, 25])
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("AU-PRO (12 VisA Classes, K=1)")
axes[-1].legend(loc="lower right", fontsize=8.5)
fig.tight_layout()
fig.savefig(fig_dir / "fig1_pareto_aupro_memory.png", bbox_inches="tight")
plt.close(fig)

# Figure 2: K=2 Shift Robustness (including SPARC)
fig, ax = plt.subplots(figsize=(8.0, 4.2))
methods_k2 = ["PatchCore", "FastRecon", "SPARC", "proj_global_coreset_ext6", "IRSMA_v2"]
labels_k2 = ["PatchCore", "FastRecon", "SPARC", "Proj+Coreset", "IRSMA v2 (Ours)"]
x = np.arange(len(methods_k2))
w = 0.25
for idx, (sh, col, lbl) in enumerate([("nominal", "#4c72b0", "Nominal"), ("dark_gamma", "#dd8452", "Dark-Gamma"), ("directional_grad", "#55a868", "Directional Grad")]):
    means = [ms([r for r in k2 if r["method"] == m and r["shift"] == sh], "au_pro")[0] for m in methods_k2]
    ax.bar(x + (idx - 1) * w, means, width=w, color=col, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(labels_k2)
ax.set_ylabel("AU-PRO (K=2, $\\rho=10\\%$, 12 VisA Classes)")
ax.set_title("2-Shot Shift Robustness Across Methods (Including SPARC)", fontweight="bold")
ax.set_ylim(0.55, 0.90)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(fig_dir / "fig2_shift_robustness_k2.png", bbox_inches="tight")
plt.close(fig)

# Figure 3: 12-Category Directional Gradient AU-PRO at K=1, rho=10%
fig, ax = plt.subplots(figsize=(11.5, 4.2))
x = np.arange(len(cats))
w = 0.20
for idx, (m, col, lbl) in enumerate([
    ("PatchCore", "#7f7f7f", "PatchCore"),
    ("FastRecon", "#8c564b", "FastRecon"),
    ("proj_global_coreset_ext6", "#1f77b4", "Proj+Coreset"),
    ("IRSMA_v2", "#d62728", "IRSMA v2 (Ours)"),
]):
    vals = [ms([r for r in k1 if r["category"] == c and r["budget_ratio"] == 0.10 and r["shift"] == "directional_grad" and r["method"] == m], "au_pro")[0] for c in cats]
    ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(cats, rotation=30, ha="right")
ax.set_ylabel("AU-PRO ($K=1, \\rho=10\\%$)")
ax.set_title("Per-Category Localization Under Directional Gradient Shift (VisA 12 Classes)", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.legend(ncol=4, loc="upper right", fontsize=8.5)
fig.tight_layout()
fig.savefig(fig_dir / "fig3_category_aupro_visa12.png", bbox_inches="tight")
plt.close(fig)

print(f"\nSaved 3 publication figures to {fig_dir}")
