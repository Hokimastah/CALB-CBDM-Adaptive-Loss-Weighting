# Paper-aligned CBDM setup

This package contains a corrected CBDM implementation aligned with **Addressing Imbalance for Class Incremental Learning in Medical Image Classification**.

## What changed

1. Added `inclearn/models/cbdm.py`.
   - Uses a single `resnet18` feature extractor.
   - Uses a cosine classifier with learned scaling.
   - Does not use LO2LN/DER dynamic branch expansion.
   - Incremental loss is `L_cbc + lambda_d * L_dm + lambda_k * L_kd`.

2. Registered the model as:

```bash
model: cbdm
convnet: resnet18
```

3. Replaced `cbdm_fixed.yaml` for CCH5000/colorectal and HAM10000 so it uses the paper-aligned model, not `model: der` and not `convnet: dynaresnet18`.

4. Added EyePACS/diabetic scenario:

```text
options/calb_dml/diabetic/cbdm_fixed.yaml
options/calb_dml/settings/diabetic_3plus1.yaml
```

5. Updated `scenario_matrix.csv` with batch size and workers.
   - CCH5000/colorectal: batch size 32
   - HAM10000: batch size 32
   - EyePACS/diabetic: batch size 128

6. Updated `scripts/run_scenarios.py` so it always passes `--batch-size` and `--workers`.

7. Added `scripts/summarize_paper_metrics.py` to summarize Acc and Fgt using the paper-style incremental protocol.

## Run paper-aligned CBDM

HAM10000 3-2:

```bash
python scripts/run_scenarios.py \
  --scenario ham10000_3plus2_cbdm_fixed \
  --data-path data/ham10000 \
  --device 0
```

HAM10000 3-1:

```bash
python scripts/run_scenarios.py \
  --scenario ham10000_3plus1_cbdm_fixed \
  --data-path data/ham10000 \
  --device 0
```

CCH5000/colorectal 4-2:

```bash
python scripts/run_scenarios.py \
  --scenario colorectal_4plus2_cbdm_fixed \
  --data-path data/colorectal \
  --device 0
```

CCH5000/colorectal 4-1:

```bash
python scripts/run_scenarios.py \
  --scenario colorectal_4plus1_cbdm_fixed \
  --data-path data/colorectal \
  --device 0
```

EyePACS/diabetic 3-1:

```bash
python scripts/run_scenarios.py \
  --scenario diabetic_3plus1_cbdm_fixed \
  --data-path data/diabetic \
  --device 0
```

Run every CBDM scenario if your data folders are under `data/`:

```bash
python scripts/run_scenarios.py \
  --contains cbdm_fixed \
  --data-root data \
  --device 0
```

## Summarize results

```bash
python scripts/summarize_paper_metrics.py results
```

The output is:

```text
label,n,paper_acc,paper_fgt
```

Use this table for comparison with the paper, not only the raw `forgetting` field from the JSON.
