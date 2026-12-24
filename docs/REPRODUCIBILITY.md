# IRSMA Reproducibility Documentation

This document explains how an independent reviewer can reproduce the experiments
reported in the IRSMA research paper.

## What Can Be Reproduced

| Experiment | Status | Evidence | Command |
|------------|--------|----------|---------|
| VisA K=1 joint verification | Performed | `logs/final_joint_verification.jsonl` (1,728 rows) | `python scripts/run_final_joint_verification.py` |
| VisA Phase 5 benchmark | Performed | `logs/phase5_visa_benchmark.jsonl` (2,268 rows) | `python scripts/run_phase5_benchmark.py` |
| Phase 9 memory study | Performed | `logs/phase9_memory_study.jsonl` (1,728 rows) | `python scripts/run_phase9_memory_study.py` |
| Phase 9 aggregation study | Performed | `logs/phase9_aggregation_study.jsonl` (432 rows) | `python scripts/run_phase9_aggregation_study.py` |
| MVTec AD 2 Fruit Jelly | Performed | `logs/per_category/mvtec_ad_2_fruit_jelly.jsonl` (48 rows) | `python scripts/run_joint_benchmark.py --dataset mvtec_ad_2 --categories fruit_jelly` |
| Unit tests (SVD, projection, allocation) | Performed | Source: `scripts/test_pipeline_units.py` | `python scripts/test_pipeline_units.py` |
| Feature extraction smoke test | Performed | Source: `scripts/smoke_test_features.py` | `python scripts/smoke_test_features.py` |

## What Cannot Be Reproduced Without External Resources

| Experiment | Missing Resource | Command |
|------------|-----------------|---------|
| VisA full 2,162-image test split | Complete VisA dataset download | Same as above (uses full split) |
| MVTec AD 2 remaining 7 categories | MVTec AD 2 portal registration + download | `python scripts/run_joint_benchmark.py --dataset mvtec_ad_2 --categories <cat>` |
| K=4 evaluation | Not implemented in code | N/A |
| SPARC shifted-domain calibration | Not implemented | N/A |

## Reproduction Steps

### Step 1: Install Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Download Datasets

- VisA: https://github.com/amazon-science/visa-dataset → `data/visa/`
- MVTec AD 2: https://www.mvtec.com/company/research/datasets/mvtec-ad-2 → `data/mvtec_ad_2/fruit_jelly/`

### Step 3: Run Unit Tests

```bash
python scripts/test_pipeline_units.py
```

### Step 4: Run Feature Smoke Test

```bash
python scripts/smoke_test_features.py
```

### Step 5: Run Full Joint Verification (VisA)

```bash
python scripts/run_final_joint_verification.py
```

Expected output: ~1,728 JSONL records in `logs/final_joint_verification.jsonl`

### Step 6: Run MVTec AD 2 Fruit Jelly

```bash
python scripts/run_joint_benchmark.py --dataset mvtec_ad_2 --categories fruit_jelly
```

Expected output: ~48 JSONL records in `logs/per_category/mvtec_ad_2_fruit_jelly.jsonl`

### Step 7: Verify Results

Compare the generated JSONL records against the archived result files included
in the paper appendix. The numerical values should match within floating-point
precision (same hardware, same seeds).

## Random Seeds

- Main seeds: [42, 123, 456]
- Support set sampling: seed-dependent via `random.Random(seed)`
- Coreset selection: seed 42 per region
- Validation set generation: seed + 999

## Hardware Dependency

The reported results were obtained on Apple Silicon M3 with MPS acceleration.
CPU-only execution will produce the same numerical results (within floating-point
precision) but may be slower. CUDA is not explicitly tested.

## Result Traceability

Every numerical value in the paper traces to specific rows in the JSONL logs.
The `scripts/test_pipeline_units.py` validates the core computational primitives
(SVD, symmetric projection, greedy allocation, B<G feasibility).

## Independent Reviewer Checklist

- [ ] Clone repository
- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Download VisA dataset to `data/visa/`
- [ ] Download MVTec AD 2 Fruit Jelly to `data/mvtec_ad_2/fruit_jelly/`
- [ ] Run unit tests (`python scripts/test_pipeline_units.py`)
- [ ] Run smoke test (`python scripts/smoke_test_features.py`)
- [ ] Run joint verification (`python scripts/run_final_joint_verification.py`)
- [ ] Compare generated JSONL against archived results
- [ ] Run MVTec AD 2 Fruit Jelly benchmark
- [ ] Verify AU-PRO, I-AUROC, P-AUROC, memory, and latency values match
