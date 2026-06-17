# CALB-CBDM: Adaptive Loss Weighting for Medical Class-Incremental Learning

Repository ini digunakan untuk eksperimen class-incremental learning pada medical image classification. Baseline utama yang digunakan adalah CBDM Fixed dari paper terbaru, sedangkan metode usulan adalah Adaptive CBDM atau CALB-CBDM.

## 1. Ringkasan Penelitian

Penelitian ini berfokus pada masalah class-incremental learning di citra medis. Model harus mampu mempelajari kelas penyakit baru secara bertahap tanpa melupakan kelas lama yang sudah dipelajari.

Permasalahan utama pada skenario ini adalah:

1. Catastrophic forgetting, yaitu performa pada kelas lama menurun setelah model belajar kelas baru.
2. Class imbalance, yaitu jumlah data kelas lama hanya berasal dari memory replay kecil, sedangkan kelas baru memiliki data training yang lebih banyak.
3. Bias classifier, yaitu model cenderung memprediksi kelas baru atau kelas mayoritas.
4. Overlap embedding, yaitu representasi fitur kelas lama dan kelas baru saling bertumpuk di feature space.

Baseline utama penelitian ini adalah CBDM Fixed, yaitu metode dari paper terbaru yang menggunakan CIL-balanced classification loss, distribution margin loss, dan knowledge distillation loss.

Metode usulan penelitian ini adalah CALB-CBDM, yaitu pengembangan dari CBDM Fixed dengan adaptive loss weighting. Berbeda dari CBDM Fixed yang menggunakan nilai alpha, lambda_d, dan lambda_k secara tetap, CALB-CBDM menyesuaikan bobot loss secara dinamis selama proses incremental learning.

## 2. Posisi Metode

| Nama Metode | Posisi | Keterangan |
|---|---|---|
| `cbdm_fixed` | Baseline utama | CBDM dari paper terbaru dengan fixed loss weighting |
| `adaptive_alpha` | Ablation | CBDM dengan alpha adaptif |
| `adaptive_lambda` | Ablation | CBDM dengan lambda_d dan lambda_k adaptif |
| `adaptive_full` | Metode usulan | CBDM dengan alpha, lambda_d, dan lambda_k adaptif |

Folder lama `options/calb_dml/` tidak digunakan untuk eksperimen utama karena masih dapat memuat konfigurasi hybrid lama. Eksperimen utama menggunakan folder `options/cbdm_adaptive/`.

## 3. Rumus Loss

### 3.1 CBDM Fixed sebagai baseline utama

```text
L = L_cbc + lambda_d L_dm + lambda_k L_kd
```

Keterangan:

- `L_cbc`: CIL-balanced classification loss.
- `L_dm`: Distribution margin loss.
- `L_kd`: Knowledge distillation loss.
- `lambda_d`: Bobot distribution margin loss yang bersifat tetap.
- `lambda_k`: Bobot knowledge distillation loss yang bersifat tetap.

### 3.2 CALB-CBDM sebagai metode usulan

```text
L = L_cbc(alpha_t) + lambda_d(t) L_dm + lambda_k(t) L_kd
```

Keterangan:

- `alpha_t`: Nilai alpha adaptif pada CIL-balanced classification loss.
- `lambda_d(t)`: Bobot adaptif untuk distribution margin loss.
- `lambda_k(t)`: Bobot adaptif untuk knowledge distillation loss.

Kontribusi utama penelitian ini bukan mengganti backbone, tetapi menambahkan adaptive loss balancing pada baseline CBDM.

## 4. Base Model

Semua eksperimen utama harus menggunakan base model yang sama:

```yaml
model: cbdm
convnet: resnet18
```

Konfigurasi yang tidak digunakan untuk eksperimen utama:

```yaml
model: der
convnet: dynaresnet18
```

Konfigurasi `der` dan `dynaresnet18` merupakan gaya arsitektur LO2LN atau DER dynamic branch, sehingga tidak digunakan sebagai baseline utama penelitian ini.

## 5. Struktur Folder Penting

```text
.
├── inclearn/
│   └── models/
│       └── cbdm.py
├── options/
│   ├── cbdm_adaptive/
│   │   ├── colorectal/
│   │   │   ├── cbdm_fixed.yaml
│   │   │   ├── adaptive_alpha.yaml
│   │   │   ├── adaptive_lambda.yaml
│   │   │   └── adaptive_full.yaml
│   │   ├── diabetic/
│   │   │   ├── cbdm_fixed.yaml
│   │   │   ├── adaptive_alpha.yaml
│   │   │   ├── adaptive_lambda.yaml
│   │   │   └── adaptive_full.yaml
│   │   └── ham10000/
│   │       ├── cbdm_fixed.yaml
│   │       ├── adaptive_alpha.yaml
│   │       ├── adaptive_lambda.yaml
│   │       └── adaptive_full.yaml
│   └── data/
│       ├── colorectal_3orders.yaml
│       ├── diabetic_3orders.yaml
│       └── ham10000_3orders.yaml
├── scripts/
│   ├── run_scenarios.py
│   └── summarize_paper_metrics.py
├── scenario_matrix.csv
└── README.md
```

## 6. Dataset dan Skenario Pengujian

Skenario pengujian mengikuti paper terbaru.

| Dataset | Nama Folder | Setting | Batch Size |
|---|---|---|---:|
| CCH5000 | `colorectal` | 4-1 dan 4-2 | 32 |
| HAM10000 | `ham10000` | 3-1 dan 3-2 | 32 |
| EyePACS | `diabetic` | 3-1 | 128 |

Penjelasan setting:

- `4-1`: model belajar 4 kelas awal, lalu bertambah 1 kelas pada setiap incremental step.
- `4-2`: model belajar 4 kelas awal, lalu bertambah 2 kelas pada setiap incremental step.
- `3-1`: model belajar 3 kelas awal, lalu bertambah 1 kelas pada setiap incremental step.
- `3-2`: model belajar 3 kelas awal, lalu bertambah 2 kelas pada setiap incremental step.

Memory replay menggunakan 20 exemplar per class.

## 7. Instalasi

Gunakan Python dan PyTorch sesuai environment yang mendukung GPU.

```bash
pip install -r requirements.txt
```

Jika tidak ada `requirements.txt`, dependency utama yang umum digunakan:

```bash
pip install torch torchvision numpy pandas scipy scikit-learn pyyaml tqdm matplotlib
```

## 8. Struktur Data

Letakkan dataset di folder `data/`.

Contoh struktur:

```text
data/
├── ham10000/
├── colorectal/
└── diabetic/
```

Pastikan path dataset sesuai dengan konfigurasi loader pada repository.

## 9. Menjalankan Eksperimen

### 9.1 Menjalankan baseline utama CBDM Fixed

```bash
python scripts/run_scenarios.py \
  --contains cbdm_fixed \
  --data-root data \
  --device 0
```

### 9.2 Menjalankan metode usulan Adaptive Full

```bash
python scripts/run_scenarios.py \
  --contains adaptive_full \
  --data-root data \
  --device 0
```

### 9.3 Menjalankan ablation Adaptive Alpha

```bash
python scripts/run_scenarios.py \
  --contains adaptive_alpha \
  --data-root data \
  --device 0
```

### 9.4 Menjalankan ablation Adaptive Lambda

```bash
python scripts/run_scenarios.py \
  --contains adaptive_lambda \
  --data-root data \
  --device 0
```

### 9.5 Menjalankan semua eksperimen utama

```bash
python scripts/run_scenarios.py \
  --matrix scenario_matrix.csv \
  --data-root data \
  --device 0
```

## 10. Menghitung Hasil

Setelah training selesai, hitung metrik dengan:

```bash
python scripts/summarize_paper_metrics.py results
```

Metrik utama:

- `Acc`: Average Accuracy.
- `Fgt`: Average Forgetting.

Hasil yang dibandingkan dalam laporan sebaiknya berupa mean dan standard deviation dari tiga class order.

## 11. Cara Membaca Hasil

Perbandingan utama:

```text
cbdm_fixed vs adaptive_full
```

Makna perbandingan:

- Jika `adaptive_full` memiliki Acc lebih tinggi, adaptive loss membantu performa klasifikasi rata-rata.
- Jika `adaptive_full` memiliki Fgt lebih rendah, adaptive loss membantu mengurangi catastrophic forgetting.
- Jika peningkatan hanya muncul pada dataset imbalanced seperti HAM10000 atau EyePACS, berarti adaptive loss lebih efektif pada distribusi kelas yang timpang.

Perbandingan ablation:

```text
cbdm_fixed vs adaptive_alpha
cbdm_fixed vs adaptive_lambda
adaptive_alpha vs adaptive_full
adaptive_lambda vs adaptive_full
```

Makna ablation:

- `adaptive_alpha` menunjukkan pengaruh adaptasi pada CIL-balanced classification loss.
- `adaptive_lambda` menunjukkan pengaruh adaptasi pada distribution margin loss dan knowledge distillation loss.
- `adaptive_full` menunjukkan pengaruh gabungan dari seluruh adaptive loss weighting.

## 12. Klaim Penelitian yang Aman

Klaim utama:

```text
Penelitian ini mengusulkan CALB-CBDM, yaitu pengembangan dari CBDM Fixed dengan menambahkan adaptive loss weighting pada alpha, lambda_d, dan lambda_k untuk meningkatkan stabilitas class-incremental learning pada citra medis.
```

Klaim yang perlu dihindari:

```text
Penelitian ini membuat backbone baru.
Penelitian ini mereproduksi seluruh hasil paper secara identik.
Penelitian ini menggunakan LO2LN sebagai baseline utama.
```

Klaim yang tepat:

```text
Penelitian ini menggunakan CBDM Fixed sebagai baseline utama dan mengembangkan mekanisme adaptive loss balancing tanpa mengganti backbone ResNet-18 maupun cosine classifier.
```

## 13. Checklist Validasi Konfigurasi

Sebelum menjalankan eksperimen, pastikan config utama memakai:

```bash
grep -R "model:" options/cbdm_adaptive
grep -R "convnet:" options/cbdm_adaptive
```

Output yang benar:

```text
model: cbdm
convnet: resnet18
```

Pastikan tidak ada konfigurasi berikut pada eksperimen utama:

```text
model: der
convnet: dynaresnet18
```

## 14. Troubleshooting

### 14.1 Hasil berbeda dari paper

Hasil bisa berbeda karena seed, class order, split dataset, preprocessing, versi PyTorch, GPU nondeterminism, dan detail training yang tidak selalu ditulis lengkap pada paper. Fokus utama penelitian ini adalah perbandingan fair antara `cbdm_fixed` dan metode adaptive pada environment yang sama.

### 14.2 Error CUDA out of memory

Kurangi batch size sementara untuk debugging. Untuk eksperimen final, gunakan batch size sesuai paper:

- CCH5000: 32
- HAM10000: 32
- EyePACS: 128

### 14.3 Baseline dan metode usulan memakai backbone berbeda

Gunakan hanya folder:

```text
options/cbdm_adaptive/
```

Jangan gunakan folder lama:

```text
options/calb_dml/
```

### 14.4 Forgetting terlihat aneh

Gunakan script:

```bash
python scripts/summarize_paper_metrics.py results
```

Jangan hanya membaca field `forgetting` mentah dari file JSON jika formatnya tidak sesuai dengan rumus paper.

## 15. Rekomendasi Tabel Laporan

Gunakan format tabel seperti berikut:

| Dataset | Setting | Method | Acc | Fgt |
|---|---|---|---:|---:|
| HAM10000 | 3-2 | CBDM Fixed | mean ± std | mean ± std |
| HAM10000 | 3-2 | Adaptive Alpha | mean ± std | mean ± std |
| HAM10000 | 3-2 | Adaptive Lambda | mean ± std | mean ± std |
| HAM10000 | 3-2 | Adaptive Full | mean ± std | mean ± std |

## 16. Nama Metode yang Digunakan di Laporan

Nama singkat:

```text
Adaptive CBDM
```

Nama lengkap:

```text
CALB-CBDM: Class-Adaptive Loss Balancing for CIL-Balanced Distribution Margin Learning
```

Baseline utama:

```text
CBDM Fixed
```

## 17. Sitasi Paper Rujukan

Gunakan paper terbaru sebagai rujukan utama:

```bibtex
@article{hao2024addressing,
  title={Addressing Imbalance for Class Incremental Learning in Medical Image Classification},
  author={Hao, Xuze and Ni, Wenqian and Jiang, Xuhao and Tan, Weimin and Yan, Bo},
  journal={arXiv preprint arXiv:2407.13768},
  year={2024}
}
```

LO2LN dapat disebut sebagai penelitian terdahulu atau pembanding tambahan, tetapi bukan baseline utama penelitian ini.
