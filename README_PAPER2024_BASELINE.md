# Paper 2024-aligned experiment matrix

This folder contains experiment configurations aligned with the latest reference paper: `Addressing Imbalance for Class Incremental Learning in Medical Image Classification` (Hao et al., 2024).

All variants use the same base model setting: single `ResNet-18` feature extractor, cosine classifier, memory replay with 20 exemplars per class, and SGD training. No LO2LN/DER dynamic branch architecture is used in these paper2024 configurations.

## Methods

- `paper_baseline`: CE + KD. This is the paper-aligned baseline for ablation.
- `ldm_only`: CE + KD + distribution margin loss.
- `lcbc_only`: CIL-balanced classification loss + KD.
- `cbdm_full`: CIL-balanced classification loss + distribution margin loss + KD.

## Scenario matrix

Use `scenario_matrix_paper2024.csv` for paper-aligned testing. It covers:

- HAM10000: 3+2 and 3+1
- CCH5000/colorectal: 4+2 and 4+1
- EyePACS/diabetic: 3+1

Batch sizes follow the paper setting: 32 for CCH5000 and HAM10000, 128 for EyePACS.

## Example

```bash
python scripts/run_scenarios.py \
  --matrix scenario_matrix_paper2024.csv \
  --scenario ham10000_3plus2_cbdm_full \
  --data-root data \
  --device 0
```

Run all paper2024 scenarios:

```bash
python scripts/run_scenarios.py --matrix scenario_matrix_paper2024.csv --data-root data --device 0
```

Summarize with paper-style Acc/Fgt:

```bash
python scripts/summarize_paper_metrics.py results
```
