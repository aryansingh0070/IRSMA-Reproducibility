# Experiment Protocol

## Evaluation Metrics

| Metric | Definition | Range |
|--------|-----------|-------|
| AU-PRO | Area under per-region overlap curve (FPR ≤ 0.30) | [0, 1] |
| I-AUROC | Image-level ROC-AUC | [0, 1] |
| P-AUROC | Pixel-level ROC-AUC | [0, 1] |
| F1-max | Maximum F1 over thresholds | [0, 1] |

## Methods Compared

| Method | Description |
|--------|-------------|
| PatchCore_fp16 | Global coreset, fp16 prototypes |
| FastRecon_fp16 | Ridge regression reconstruction, fp16 |
| proj_global_coreset_ext6_int8 | Projected global coreset, int8 f_bar |
| IRSMA_v2_opt | Full IRSMA pipeline (proposed) |

## Experimental Design

### VisA Evaluation

For each of 12 categories:
- 3 seeds (42, 123, 456)
- 4 budgets (0.01, 0.05, 0.10, 0.25)
- 3 shifts (nominal, dark_gamma, directional_grad)
- 4 methods
- 25 normal + 25 anomalous test images per category

Total: 12 × 3 × 4 × 3 × 4 = 1,728 records

### MVTec AD 2 Fruit Jelly

- 3 seeds × 4 budgets × 4 methods × 1 shift = 48 records

### Statistical Analysis

- Paired Wilcoxon signed-rank tests for pairwise comparisons
- TOST equivalence for quantization (±0.001 bounds)
- 95% confidence intervals over matched (category, seed, budget) tuples

## Output Format

All experiments write JSONL records to `logs/` directory. Each record contains:
- category, seed, budget_ratio, method, shift
- au_pro, i_auroc, p_auroc
- memory breakdown (proto_mb, basis_mb, meta_mb, total_mb)
- pooling mode used

## Reproduction Commands

```bash
# VisA joint verification
python scripts/run_final_joint_verification.py

# MVTec AD 2 Fruit Jelly
python scripts/run_joint_benchmark.py --dataset mvtec_ad_2 --categories fruit_jelly

# Unit tests
python scripts/test_pipeline_units.py

# Smoke test
python scripts/smoke_test_features.py
```

## Known Issues

- MPS device required for best performance on Apple Silicon
- CPU fallback supported but slower
- CUDA not explicitly tested
