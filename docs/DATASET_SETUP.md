# Dataset Setup

## VisA (Visual Anomaly Dataset)

### Download

Official source: https://github.com/amazon-science/visa-dataset

### Expected Directory Structure

```
data/visa/
├── candle/
│   └── Data/
│       ├── Images/Normal/
│       ├── Images/Anomaly/
│       └── Masks/Anomaly/
├── capsules/
│   └── Data/
│       ├── Images/Normal/
│       ├── Images/Anomaly/
│       └── Masks/Anomaly/
├── cashew/
├── chewinggum/
├── fryum/
├── macaroni1/
├── macaroni2/
├── pcb1/
├── pcb2/
├── pcb3/
├── pcb4/
├── pipe_fryum/
└── split_csv/
    └── 1cls.csv
```

### Evaluation Scope

- 12 categories evaluated
- 600-image test subset (25 normal + 25 anomalous per class)
- 3 shifts: nominal, dark_gamma, directional_grad
- 4 budgets: 1%, 5%, 10%, 25%
- 3 seeds: 42, 123, 456
- Total: 1,728 prototype-precision-matched evaluations

## MVTec AD 2

### Download

Official portal: https://www.mvtec.com/company/research/datasets/mvtec-ad-2
License: CC BY-NC-SA 4.0 (manual registration required)

### Expected Directory Structure

```
data/mvtec_ad_2/
├── fruit_jelly/
│   ├── train/
│   │   └── good/
│   └── test_public/
│       ├── good/
│       ├── <defect_type>/
│       └── ground_truth/
```

### Evaluation Scope

- Fruit Jelly only (1 of 8 categories)
- 48 runs: 3 seeds × 4 budgets × 4 methods × 1 shift
- Remaining 7 categories NOT evaluated

## Dataset Notes

- Datasets are NOT included in this repository (copyright restrictions)
- Download from official sources only
- No dataset credentials or access keys required for VisA
- MVTec AD 2 requires manual portal registration
