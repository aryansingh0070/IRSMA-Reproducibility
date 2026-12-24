#!/usr/bin/env python3
"""Phase 4 Rigorous Audit of 312 VisA Validation Evaluations & Data Leakage Check."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
v2_path = ROOT / "logs" / "visa_validation_v2.jsonl"
v1_path = ROOT / "logs" / "visa_pilot_results.jsonl"

v2 = [json.loads(l) for l in open(v2_path)]
v1 = [json.loads(l) for l in open(v1_path) if json.loads(l)["study"] == "main_5methods"]

print(f"1. COMPLETENESS CHECK: v2_total={len(v2)} (expected 312)")
print("   By study:", Counter(r["study"] for r in v2))
print("   By category:", Counter(r["category"] for r in v2))
print("   By variant:", Counter(r["variant"] for r in v2))
nans = sum(1 for r in v2 for k in ["i_auroc", "p_auroc", "f1_max", "au_pro"] if np.isnan(r[k]))
print(f"   NaN metric entries: {nans}")

# 2. Category-wise breakdown for irsma_coarsen_global vs proj_global_coreset_ext6
rev = [r for r in v2 if r["study"] == "revision_v2"]
print("\n2. CATEGORY-WISE BREAKDOWN (irsma_coarsen_global vs proj_global_coreset_ext6, averaged over seeds & budgets):")
for cat in ["candle", "pcb1", "cashew"]:
    for sh in ["nominal", "dark_gamma", "directional_grad"]:
        a = [r for r in rev if r["category"] == cat and r["shift"] == sh and r["variant"] == "irsma_coarsen_global"]
        b = [r for r in rev if r["category"] == cat and r["shift"] == sh and r["variant"] == "proj_global_coreset_ext6"]
        print(f"   {cat:7s} | {sh:16s} | IRSMAv2: IAUC={np.mean([r['i_auroc'] for r in a]):.4f}±{np.std([r['i_auroc'] for r in a]):.4f}, "
              f"PRO={np.mean([r['au_pro'] for r in a]):.4f}±{np.std([r['au_pro'] for r in a]):.4f} | "
              f"CoreExt6: IAUC={np.mean([r['i_auroc'] for r in b]):.4f}±{np.std([r['i_auroc'] for r in b]):.4f}, "
              f"PRO={np.mean([r['au_pro'] for r in b]):.4f}±{np.std([r['au_pro'] for r in b]):.4f}")

# 3. Variance decomposition: category vs seed vs budget
print("\n3. VARIANCE SOURCE CHECK (irsma_coarsen_global, nominal):")
g_nom = [r for r in rev if r["variant"] == "irsma_coarsen_global" and r["shift"] == "nominal"]
for seed in [42, 123]:
    sub = [r for r in g_nom if r["seed"] == seed]
    print(f"   Seed {seed}: IAUC={np.mean([r['i_auroc'] for r in sub]):.4f}±{np.std([r['i_auroc'] for r in sub]):.4f}, "
          f"PRO={np.mean([r['au_pro'] for r in sub]):.4f}±{np.std([r['au_pro'] for r in sub]):.4f}")
for b_rat in [0.01, 0.05, 0.10, 0.25]:
    sub = [r for r in g_nom if r["budget_ratio"] == b_rat]
    print(f"   Budget {b_rat:.2f}: IAUC={np.mean([r['i_auroc'] for r in sub]):.4f}±{np.std([r['i_auroc'] for r in sub]):.4f}, "
          f"PRO={np.mean([r['au_pro'] for r in sub]):.4f}±{np.std([r['au_pro'] for r in sub]):.4f}")

# 4. Paired comparison: irsma_coarsen_global vs proj_global_coreset_ext6 & v1 proj_global_coreset
print("\n4. PAIRED COMPARISON (72 matched tuples: 3 cats x 2 seeds x 4 budgets x 3 shifts):")
idx_ext6 = {(r["category"], r["seed"], r["budget_ratio"], r["shift"]): r for r in rev if r["variant"] == "proj_global_coreset_ext6"}
idx_v1 = {(r["category"], r["seed"], r["budget_ratio"], r["shift"]): r for r in v1 if r["method"] == "proj_global_coreset"}
idx_irsma = {(r["category"], r["seed"], r["budget_ratio"], r["shift"]): r for r in rev if r["variant"] == "irsma_coarsen_global"}

for name, ref in [("proj_global_coreset_ext6", idx_ext6), ("v1_proj_global_coreset", idx_v1)]:
    diffs_pro, diffs_pauc, diffs_iauc = [], [], []
    wins_pro = 0
    for k, r_a in idx_irsma.items():
        r_b = ref[k]
        dp = r_a["au_pro"] - r_b["au_pro"]
        diffs_pro.append(dp)
        diffs_pauc.append(r_a["p_auroc"] - r_b["p_auroc"])
        diffs_iauc.append(r_a["i_auroc"] - r_b["i_auroc"])
        if dp > 0:
            wins_pro += 1
    print(f"   vs {name:24s}: PRO_diff={np.mean(diffs_pro):+.4f}±{np.std(diffs_pro):.4f} (wins={wins_pro}/72), "
          f"PAUC_diff={np.mean(diffs_pauc):+.4f}, IAUC_diff={np.mean(diffs_iauc):+.4f}")

# 5. Data Leakage Audit on VisA split_csv/1cls.csv
csv_path = ROOT / "data" / "visa" / "split_csv" / "1cls.csv"
train_imgs, test_imgs = set(), set()
train_anom = 0
with open(csv_path, newline="") as f:
    for row in csv.DictReader(f):
        if row["object"] in {"candle", "pcb1", "cashew"}:
            if row["split"] == "train":
                train_imgs.add(row["image"])
                if row["label"].lower() != "normal":
                    train_anom += 1
            else:
                test_imgs.add(row["image"])
overlap = train_imgs.intersection(test_imgs)
print(f"\n5. DATA LEAKAGE AUDIT (1cls.csv): train_count={len(train_imgs)}, test_count={len(test_imgs)}, "
      f"train_anomalies={train_anom}, train_test_overlap={len(overlap)}")
