# IRSMA Methodology

## Problem Formulation

Few-shot industrial anomaly localization with K defect-free reference images:
- Support set: S = {I_1^s, ..., I_K^s} where K ∈ {1, 2, 4}
- Query image: I^q from nominal or shifted illumination distribution
- Goal: Localize anomalies (produce anomaly map) under illumination shifts

## Method Components

### 1. DINOv2 Feature Extraction

Frozen DINOv2-ViT-S/14 backbone extracts spatial patch tokens:
- Input: 336×336 RGB images
- Patch size: 14×14
- Grid: 24×24 = 576 spatial cells
- Feature dimension: D = 384
- Layers: blocks [3, 6, 9, 12] (1-indexed), mean-aggregated

### 2. Illumination Response Estimation

Six deterministic 2D photometric transforms (extended_6):
- gamma_0.6, gamma_1.4, exp_0.7, exp_1.3, ramp_lr, ramp_tb

For each support image, probe features are extracted and centered residuals
relative to the unperturbed support image are computed. A rank-r=2 thin SVD
extracts the illumination-response subspace per 6×6 block (G_b = 36).

### 3. Symmetric Sensitivity-Gated Projection

Cell-level sensitivity s_p computed via Frobenius norm of centered residuals.
Median/IQR normalization produces gating weights alpha_p = sigmoid(s_hat / tau_s).
Symmetric projection: P_p(x) = x - alpha_p U_{p,r} U_{p,r}^T (x - f_bar_p)

### 4. Calibration Compression

Per-cell int8 quantization of f_bar (symmetric, scale = max_abs / 127).
Dequantized once to fp32 at calibration load. Basis and gating stored as fp16.

### 5. Spatial Memory Allocation

Region weights combine structural variance and illumination sensitivity.
Discrete greedy marginal-utility water-filling allocates prototypes across
Gh × Gw regions. Dynamic coarsening selects finest grid with G* ≤ B.
Guarantees feasibility for all B ≥ 1 via m_min = 1 fallback.

### 6. Scoring

Global nearest-neighbor over allocated memory bank.
Bilinear upsample to 336×336 + Gaussian smoothing (sigma = 4.0 px).
Image-level pooling: max or top-1% (selected via train-only validation).

### 7. Zero-Leakage Validation Pooling

CutPaste-generated pseudo-anomalies on nominal training images select
the image-level pooling operator without test-set leakage.

## Experimental Scope

| Dataset | Categories | Images | Shifts | Budgets | Seeds |
|---------|-----------|--------|--------|---------|-------|
| VisA | 12 | 600 (subset) | nominal, dark_gamma, directional_grad | 1%, 5%, 10%, 25% | 3 |
| MVTec AD 2 | Fruit Jelly only | 48 runs | nominal | 1%, 5%, 10%, 25% | 3 |

## Limitations

- VisA: 600-image subset, not full 2,162 split
- MVTec AD 2: Fruit Jelly only (1/8 categories)
- K=4: not experimentally evaluated
- 3 seeds per condition
