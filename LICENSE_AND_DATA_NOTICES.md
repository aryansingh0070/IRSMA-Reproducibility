# License and Data Notices

## Software License

MIT License. See LICENSE file for details.

## Dataset Licenses and Notices

### VisA (Visual Anomaly Dataset)

- **Source**: https://github.com/amazon-science/visa-dataset
- **License**: Subject to the VisA dataset license terms
- **Status**: NOT included in this repository
- **Download required**: Yes, from official source

### MVTec AD 2

- **Source**: https://www.mvtec.com/company/research/datasets/mvtec-ad-2
- **License**: CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
- **Status**: NOT included in this repository
- **Download required**: Yes, manual registration at official portal
- **Evaluation scope**: Fruit Jelly only (1 of 8 categories)

## Model Checkpoint Notices

### DINOv2-ViT-S/14

- **Source**: Downloaded automatically by `timm` from HuggingFace
- **Model**: `vit_small_patch14_dinov2.lvd142m`
- **License**: Subject to DINOv2 license terms (check HuggingFace model card)
- **Status**: NOT included in this repository
- **Download**: Automatic on first use via `timm.create_model(pretrained=True)`

## What Is NOT Included

- Copyrighted dataset files (VisA, MVTec AD 2)
- Large model checkpoints (DINOv2)
- Private data, credentials, API keys, tokens
- Personal information
- Virtual environments (.venv/)
- Cache files (__pycache__/, .cache/)
- Experiment log files (*.jsonl, *.log)
- Generated figures and tables

## Experimental Scope Disclosure

The following limitations apply to all experiments:

| Aspect | Scope |
|--------|-------|
| VisA evaluation | 600-image test subset (not full 2,162 split) |
| MVTec AD 2 evaluation | Fruit Jelly only (1 of 8 categories) |
| Remaining MVTec AD 2 categories | Not evaluated (7 pending) |
| K=4 | Not experimentally evaluated (problem-setting value only) |
| SPARC shifted-domain calibration | Not performed |
| AnomalyDINO / SubspaceAD | Conceptual comparisons only |
| Statistical power | 3 seeds per condition |

## Contact

For questions about this repository, contact the repository owner through GitHub.
