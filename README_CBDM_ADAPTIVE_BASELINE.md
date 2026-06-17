# CBDM Baseline + Adaptive Loss Repository

Repository ini disusun untuk eksperimen class-incremental learning pada citra medis dengan **CBDM fixed** sebagai baseline utama dan **Adaptive-CBDM** sebagai metode usulan.

## Posisi Metode

| Metode | Posisi | Rumus loss |
|---|---|---|
| `cbdm_fixed` | Baseline utama dari paper terbaru | `L = L_cbc + λd L_dm + λk L_kd` |
| `adaptive_alpha` | Ablation metode usulan | `L = L_cbc(αt) + λd L_dm + λk L_kd` |
| `adaptive_lambda` | Ablation metode usulan | `L = L_cbc + λd(t) L_dm + λk(t) L_kd` |
| `adaptive_full` | Metode usulan utama | `L = L_cbc(αt) + λd(t) L_dm + λk(t) L_kd` |

`paper_baseline` CE+KD tidak dijadikan baseline utama. File tersebut masih tersedia pada `scenario_matrix_extra_ablation.csv` hanya jika ingin melakukan ablation tambahan.

## Base Model

Semua eksperimen utama memakai base model yang sama dengan paper terbaru:

- `model: cbdm`
- `convnet: resnet18`
- cosine classifier
- learned post-scaling factor
- memory replay 20 exemplar per class
- CIL-balanced classification loss
- distribution margin loss
- knowledge distillation loss

Model CBDM berada pada:

```text
inclearn/models/cbdm.py
```

## Skenario Pengujian Utama

File utama:

```text
scenario_matrix.csv
scenario_matrix_cbdm_adaptive.csv
```

Isi skenario:

| Dataset | Setting | Batch size |
|---|---|---:|
| HAM10000 | 3+2 dan 3+1 | 32 |
| CCH5000 / colorectal | 4+2 dan 4+1 | 32 |
| EyePACS / diabetic | 3+1 | 128 |

## Cara Menjalankan

Jalankan satu skenario:

```bash
python scripts/run_scenarios.py \
  --scenario ham10000_3plus2_cbdm_fixed \
  --data-root data \
  --device 0
```

Jalankan semua CBDM baseline:

```bash
python scripts/run_scenarios.py \
  --contains cbdm_fixed \
  --data-root data \
  --device 0
```

Jalankan semua metode usulan adaptive full:

```bash
python scripts/run_scenarios.py \
  --contains adaptive_full \
  --data-root data \
  --device 0
```

Jalankan seluruh eksperimen utama:

```bash
python scripts/run_scenarios.py \
  --matrix scenario_matrix.csv \
  --data-root data \
  --device 0
```

## Ringkasan Hasil

Setelah training selesai:

```bash
python scripts/summarize_paper_metrics.py results
```

Script ini menghitung ulang `Acc` dan `Fgt` berdasarkan protokol average accuracy dan average forgetting dari paper, bukan hanya mengambil field raw dari JSON.

## Catatan Klaim Akademik

Klaim yang aman untuk laporan:

> Penelitian ini menggunakan CBDM fixed dari paper terbaru sebagai baseline utama. Kontribusi penelitian terletak pada adaptive loss weighting, yaitu membuat parameter pengimbang `α`, `λd`, dan `λk` berubah secara dinamis selama incremental learning, sementara arsitektur dasar tetap mengikuti base model paper terbaru.

