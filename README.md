# Deteksi Audio Spoofing Menggunakan XLS-R dan LCNN

Proyek tugas akhir untuk mendeteksi **audio spoofing** pada dataset **ASVspoof 2019 Logical Access (LA)** menggunakan kombinasi **XLS-R (XLS-R 300M)** sebagai feature extractor dan **Lightweight Convolutional Neural Network (LCNN)** dengan **Max-Feature-Map (MFM)** sebagai classifier.

Penelitian ini berfokus pada perbandingan beberapa strategi **layer aggregation** dari representasi hidden states XLS-R untuk mengetahui strategi yang memberikan performa terbaik dalam membedakan audio **bonafide** dan **spoof**.

---

## 📌 Daftar Isi

* [Tentang Proyek](#-tentang-proyek)
* [Tujuan Penelitian](#-tujuan-penelitian)
* [Dataset](#-dataset)
* [Arsitektur Sistem](#-arsitektur-sistem)
* [Strategi Aggregation](#-strategi-aggregation)
* [Preprocessing Audio](#-preprocessing-audio)
* [RawBoost](#-rawboost)
* [XLS-R](#-xls-r)
* [LCNN dan MFM](#-lcnn-dan-mfm)
* [Konfigurasi Eksperimen](#-konfigurasi-eksperimen)
* [Struktur Folder](#-struktur-folder)
* [Persyaratan Sistem](#-persyaratan-sistem)
* [Instalasi](#-instalasi)
* [Persiapan Dataset](#-persiapan-dataset)
* [Training](#-training)
* [Evaluasi](#-evaluasi)
* [Metrik Evaluasi](#-metrik-evaluasi)
* [Hasil Eksperimen](#-hasil-eksperimen)
* [Catatan Implementasi](#-catatan-implementasi)
* [Status Penelitian](#-status-penelitian)

---

# 📖 Tentang Proyek

Audio spoofing merupakan teknik manipulasi atau sintesis suara yang dapat digunakan untuk meniru suara seseorang. Teknologi seperti **Text-to-Speech (TTS)** dan **Voice Conversion (VC)** dapat menghasilkan audio yang terdengar menyerupai suara manusia asli.

Proyek ini membangun sistem **anti-spoofing** untuk mengklasifikasikan audio menjadi dua kelas:

* `0` → **Bonafide**
* `1` → **Spoof**

Feature extraction dilakukan menggunakan model:

```text
facebook/wav2vec2-xls-r-300m
```

Model XLS-R digunakan dalam kondisi **frozen**, sehingga parameter XLS-R tidak diperbarui selama training. Representasi hidden states dari XLS-R kemudian diproses menggunakan strategi aggregation tertentu sebelum diberikan kepada LCNN.

---

# 🎯 Tujuan Penelitian

Tujuan utama proyek ini adalah:

1. Membangun sistem deteksi audio spoofing menggunakan XLS-R dan LCNN.
2. Mengevaluasi representasi dari berbagai layer Transformer XLS-R.
3. Membandingkan beberapa strategi layer aggregation.
4. Menentukan strategi aggregation yang menghasilkan performa terbaik.
5. Menggunakan **Equal Error Rate (EER)** sebagai metrik utama evaluasi.
6. Mengevaluasi kemampuan generalisasi model pada data development dan evaluation.

---

# 📊 Dataset

Dataset yang digunakan adalah:

**ASVspoof 2019 Logical Access (LA)**

Dataset terdiri dari audio:

* Bonafide → rekaman suara asli.
* Spoof → audio hasil manipulasi/sintesis, termasuk berbagai attack pada skenario Logical Access.

Dataset asli memiliki jumlah data yang jauh lebih besar. Dalam eksperimen penelitian ini digunakan subset untuk menjaga eksperimen tetap terkontrol.

### Dataset yang digunakan

| Subset      | Jumlah |
| ----------- | -----: |
| Training    |  1.000 |
| Development |  1.000 |
| Evaluation  |  2.000 |

Training menggunakan dataset yang diseimbangkan:

```text
500 Bonafide
500 Spoof
```

Development dan evaluation menggunakan distribusi data yang tersedia pada subset masing-masing.

### Distribusi

#### Training

```text
Bonafide : 500
Spoof    : 500
Total    : 1000
```

#### Development

```text
Bonafide : 103
Spoof    : 897
Total    : 1000
```

#### Evaluation

```text
Bonafide : 206
Spoof    : 1794
Total    : 2000
```

---

# 🏗️ Arsitektur Sistem

Pipeline utama sistem:

```text
Audio
  │
  ▼
Preprocessing
  │
  ├── Mono
  ├── 16 kHz
  └── 6 detik
  │
  ▼
XLS-R 300M
  │
  ├── Hidden State Layer 1
  ├── Hidden State Layer 2
  ├── ...
  └── Hidden State Layer 24
  │
  ▼
Layer Aggregation
  │
  ├── Last
  ├── Mean
  └── Weighted
  │
  ▼
LCNN
  │
  ├── Convolution
  ├── MFM
  ├── Pooling
  ├── Convolution
  ├── MFM
  ├── Pooling
  └── ...
  │
  ▼
2-Class Logits
  │
  ├── Bonafide
  └── Spoof
```

Secara umum:

```text
Audio
  ↓
Preprocessing
  ↓
XLS-R 300M (Frozen)
  ↓
Hidden States
  ↓
Layer Aggregation
  ↓
LCNN + MFM
  ↓
Bonafide / Spoof
```

---

# 🔬 Strategi Aggregation

XLS-R menghasilkan **25 hidden states**, yaitu:

```text
Layer 0
Layer 1
Layer 2
...
Layer 24
```

Layer 0 merupakan representasi sebelum Transformer layer, sedangkan layer 1–24 merupakan representasi dari Transformer.

Penelitian ini membandingkan sembilan konfigurasi.

| Eksperimen | Metode   | Layer |
| ---------- | -------- | ----- |
| E1         | Last     | 24    |
| E2         | Mean     | 6     |
| E3         | Mean     | 12    |
| E4         | Mean     | 18    |
| E5         | Mean     | 24    |
| E6         | Weighted | 6     |
| E7         | Weighted | 12    |
| E8         | Weighted | 18    |
| E9         | Weighted | 24    |

### E1 — Last 24

Menggunakan hidden representation dari layer terakhir:

```text
H24
```

### E2 — Mean 6

Rata-rata:

```text
H1 ... H6
```

### E3 — Mean 12

Rata-rata:

```text
H1 ... H12
```

### E4 — Mean 18

Rata-rata:

```text
H1 ... H18
```

### E5 — Mean 24

Rata-rata seluruh Transformer layer:

```text
H1 ... H24
```

### E6 — Weighted 6

Menggunakan weighted sum yang memiliki bobot layer yang dapat dipelajari:

```text
w1 H1 + w2 H2 + ... + w6 H6
```

Bobot dinormalisasi menggunakan softmax.

### E7 — Weighted 12

Weighted sum:

```text
H1 ... H12
```

### E8 — Weighted 18

Weighted sum:

```text
H1 ... H18
```

### E9 — Weighted 24

Weighted sum seluruh Transformer layer:

```text
H1 ... H24
```

Berbeda dengan Mean 24, setiap layer pada Weighted 24 memiliki bobot yang dapat dipelajari selama training.

---

# 🎧 Preprocessing Audio

Seluruh audio diproses dengan konfigurasi:

```text
Sample Rate : 16,000 Hz
Channel     : Mono
Duration    : 6 detik
Length      : 96,000 samples
```

Audio yang memiliki durasi lebih pendek dari 6 detik akan dilakukan **padding**, sedangkan audio yang lebih panjang akan dilakukan **truncation**.

Dengan demikian, input audio yang diberikan kepada XLS-R memiliki panjang yang konsisten:

```text
(96000,)
```

Contoh:

```text
Audio
↓
Mono
↓
16 kHz
↓
Pad / Truncate
↓
6 detik
↓
96,000 samples
```

---

# 🔊 RawBoost

RawBoost digunakan sebagai teknik augmentation untuk meningkatkan robustness model terhadap variasi dan gangguan pada audio.

Implementasi eksperimental dalam proyek mencakup beberapa jenis gangguan, antara lain:

* Convolutive noise
* Impulsive noise
* Stationary signal-independent noise

Namun, untuk eksperimen utama E1–E9 yang sedang digunakan dalam penelitian ini, **RawBoost dinonaktifkan** agar perbandingan antar-strategi aggregation dilakukan pada kondisi yang sama dan terkontrol.

Konfigurasi eksperimen utama:

```text
RawBoost = OFF
```

> Catatan: hasil eksperimen dengan RawBoost tidak digunakan sebagai dasar kesimpulan bahwa RawBoost secara umum buruk. Pengaruh augmentation dapat bergantung pada implementasi, parameter, dataset, dan konfigurasi training.

---

# 🤖 XLS-R

Feature extractor menggunakan:

```text
facebook/wav2vec2-xls-r-300m
```

Karakteristik model:

```text
Model              : XLS-R 300M
Transformer Layers : 24
Hidden Dimension   : 1024
Trainable          : Tidak
```

XLS-R digunakan sebagai feature extractor yang dibekukan:

```text
XLS-R parameters
↓
requires_grad = False
```

Sehingga selama training hanya classifier LCNN yang diperbarui.

Jumlah parameter:

```text
XLS-R total     : 315,438,720
XLS-R trainable : 0
```

Representasi hidden states memiliki bentuk:

```text
[B, T, 1024]
```

Untuk audio 6 detik pada 16 kHz, panjang temporal yang dihasilkan adalah sekitar:

```text
T = 299
```

sehingga representasi:

```text
[B, 299, 1024]
```

---

# 🧠 LCNN dan MFM

Setelah aggregation, feature diberikan kepada **Lightweight Convolutional Neural Network (LCNN)**.

LCNN menggunakan **Max-Feature-Map (MFM)**.

MFM mengambil nilai maksimum dari pasangan feature map:

```text
MFM(x1, x2) = max(x1, x2)
```

Contoh:

```text
Input:
[Batch, 256, T]

       ↓ MFM

Output:
[Batch, 128, T]
```

### Struktur LCNN

```text
Input
[B, 299, 1024]
       │
       ▼
Conv1d 1024 → 256
       │
       ▼
MFM
       │
       ▼
MaxPool
       │
       ▼
Conv1d 128 → 256
       │
       ▼
MFM
       │
       ▼
MaxPool
       │
       ▼
Conv1d 128 → 512
       │
       ▼
MFM
       │
       ▼
MaxPool
       │
       ▼
Conv1d 256 → 512
       │
       ▼
MFM
       │
       ▼
MaxPool
       │
       ▼
Adaptive Average Pooling
       │
       ▼
Linear 256 → 128
       │
       ▼
MFM
       │
       ▼
Linear 64 → 2
       │
       ▼
Output
```

Jumlah parameter trainable LCNN:

```text
1,509,122
```

---

# ⚙️ Konfigurasi Eksperimen

Konfigurasi utama E1–E9 dibuat sama kecuali metode aggregation.

| Parameter             | Nilai            |
| --------------------- | ---------------- |
| Dataset               | ASVspoof 2019 LA |
| Training              | 1.000            |
| Development           | 1.000            |
| Evaluation            | 2.000            |
| Training distribution | 500/500          |
| Sample rate           | 16 kHz           |
| Duration              | 6 detik          |
| Feature extractor     | XLS-R 300M       |
| XLS-R                 | Frozen           |
| Classifier            | LCNN             |
| MFM                   | Ya               |
| Optimizer             | Adam             |
| Learning rate         | 0.0001           |
| Batch size            | 8                |
| Epoch                 | 5                |
| Loss                  | CrossEntropyLoss |
| RawBoost              | OFF              |
| Number of classes     | 2                |
| Primary metric        | EER              |

---

# 📁 Struktur Folder

Struktur utama proyek:

```text
TugasAkhir/
│
├── ASVspoof2019/
│   └── LA/
│       └── LA/
│
├── dataset/
│   ├── train.csv
│   ├── train_balanced.csv
│   ├── dev.csv
│   └── eval.csv
│
├── checkpoints/
│   ├── best_last_24_balanced_no_rawboost.pt
│   ├── best_mean_24_balanced_no_rawboost.pt
│   └── ...
│
├── src/
│   ├── prepare_dataset.py
│   ├── prepare_balanced_train.py
│   ├── inspect_dataset.py
│   │
│   ├── preprocessing.py
│   ├── rawboost.py
│   │
│   ├── xlsr.py
│   ├── aggregation.py
│   │
│   ├── mfm.py
│   ├── lcnn.py
│   ├── model.py
│   │
│   ├── train.py
│   ├── train_balanced.py
│   ├── train_balanced_no_rawboost.py
│   │
│   ├── evaluate.py
│   ├── metrics.py
│   │
│   └── experiment_*.py
│
├── requirements.txt
└── README.md
```

---

# 💻 Persyaratan Sistem

Proyek dikembangkan dan diuji pada:

```text
OS       : Windows 11 Pro
Python   : 3.11.9
PyTorch  : 2.4.1+cpu
TorchAudio: 2.4.1+cpu
Transformers : 4.46.3
GPU      : AMD Radeon RX 6700 XT
```

Karena GPU yang digunakan adalah AMD pada Windows, DirectML tersedia sebagai alternatif backend.

Namun, pada eksperimen XLS-R, forward pass DirectML mengalami crash native sehingga **XLS-R dijalankan menggunakan CPU** untuk menjaga kestabilan eksperimen.

---

# 📦 Instalasi

## 1. Clone repository

```bash
git clone <URL_REPOSITORY>
cd TugasAkhir
```

## 2. Buat virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

Aktifkan:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika berhasil, terminal akan menampilkan:

```text
(.venv) PS C:\TugasAkhir>
```

## 3. Install dependencies

```powershell
pip install -r requirements.txt
```

Dependency utama yang digunakan:

```text
torch
torchaudio
transformers
numpy
pandas
scikit-learn
soundfile
```

---

# 📂 Persiapan Dataset

Pastikan dataset ASVspoof 2019 LA tersedia pada folder dataset.

Contoh:

```text
ASVspoof2019/
└── LA/
    └── LA/
        ├── ASVspoof2019_LA_train/
        ├── ASVspoof2019_LA_dev/
        └── ASVspoof2019_LA_eval/
```

Protocol file digunakan untuk menentukan label dan file audio yang digunakan.

Sebelum training, dataset dapat diperiksa menggunakan:

```powershell
python src/inspect_dataset.py
```

---

# ⚖️ Membuat Training Dataset Balanced

Training utama menggunakan 1.000 data dengan distribusi:

```text
500 Bonafide
500 Spoof
```

Untuk membuat dataset balanced:

```powershell
python src/prepare_balanced_train.py
```

Output:

```text
dataset/train_balanced.csv
```

Dataset tersebut kemudian digunakan untuk training E1–E9.

---

# 🏋️ Training

Training dilakukan dengan XLS-R dalam kondisi frozen dan LCNN sebagai classifier trainable.

Contoh konfigurasi E5:

```text
Aggregation : Mean
Layers      : 24
RawBoost    : OFF
Batch Size  : 8
Learning Rate: 0.0001
Epochs      : 5
```

Training dapat dijalankan menggunakan script eksperimen yang sesuai.

Contoh:

```powershell
python src/train_balanced_no_rawboost.py
```

Checkpoint terbaik disimpan berdasarkan performa development.

Contoh:

```text
checkpoints/
└── best_mean_24_balanced_no_rawboost.pt
```

---

# 🧪 Evaluasi

Evaluasi dilakukan menggunakan checkpoint terbaik.

Evaluasi menghasilkan:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* EER
* Confusion Matrix
* Distribusi spoof score

Contoh:

```powershell
python src/evaluate.py
```

Untuk eksperimen tertentu, gunakan script evaluasi sesuai konfigurasi checkpoint.

---

# 📈 Metrik Evaluasi

## Accuracy

Mengukur proporsi prediksi yang benar dari seluruh sampel.

```text
Accuracy =
(TP + TN) / (TP + TN + FP + FN)
```

## Precision

Mengukur proporsi prediksi spoof yang benar-benar spoof.

```text
Precision =
TP / (TP + FP)
```

## Recall

Mengukur proporsi spoof yang berhasil terdeteksi.

```text
Recall =
TP / (TP + FN)
```

## F1 Score

Harmonic mean antara precision dan recall.

```text
F1 =
2 × Precision × Recall
-----------------------
Precision + Recall
```

## ROC-AUC

Mengukur kemampuan model membedakan kedua kelas berdasarkan continuous score.

## EER

**Equal Error Rate (EER)** digunakan sebagai metrik utama penelitian.

EER mencari titik ketika:

```text
False Acceptance Rate ≈ False Rejection Rate
```

Semakin kecil EER, semakin baik performa sistem anti-spoofing.

> EER dihitung menggunakan **continuous spoof score**, bukan hanya hasil prediksi kelas.

---

# 🏆 Hasil Eksperimen Sementara

Eksperimen berikut telah selesai dievaluasi:

* E1 — Last 24
* E5 — Mean 24
* E9 — Weighted 24

## E1 — Last 24

| Metrik   |       DEV |      EVAL |
| -------- | --------: | --------: |
| Accuracy |    91.80% |    87.90% |
| F1       |  0.952159 |  0.927804 |
| ROC-AUC  |  0.991406 |  0.989525 |
| **EER**  | **3.78%** | **5.32%** |

---

## E5 — Mean 24

| Metrik   |       DEV |      EVAL |
| -------- | --------: | --------: |
| Accuracy |   100.00% |    98.05% |
| F1       |  1.000000 |  0.989017 |
| ROC-AUC  |  1.000000 |  0.999307 |
| **EER**  | **0.00%** | **1.40%** |

---

## E9 — Weighted 24

| Metrik   |       DEV |         EVAL |
| -------- | --------: | -----------: |
| Accuracy |    99.90% |   **98.50%** |
| F1       |  0.999442 | **0.991573** |
| ROC-AUC  |  0.999989 | **0.999686** |
| **EER**  | **0.06%** |    **0.90%** |

---

# 🥇 Ranking Sementara

Berdasarkan **EER pada Evaluation set**:

| Rank | Eksperimen | Aggregation |  Eval EER |
| ---: | ---------- | ----------- | --------: |
| 🥇 1 | E9         | Weighted 24 | **0.90%** |
| 🥈 2 | E5         | Mean 24     | **1.40%** |
| 🥉 3 | E1         | Last 24     | **5.32%** |

Hasil sementara menunjukkan bahwa penggunaan informasi dari beberapa Transformer layer dapat memberikan performa yang lebih baik dibandingkan hanya menggunakan representasi layer terakhir.

Pada eksperimen yang telah selesai, **Weighted 24 (E9)** menghasilkan EER evaluation terendah.

Namun, ranking akhir penelitian baru dapat ditentukan setelah seluruh eksperimen **E1–E9** selesai dievaluasi.

---

# 🔍 Interpretasi Hasil Sementara

Hasil E1 menunjukkan:

```text
Eval EER = 5.32%
```

Sementara E5 memberikan:

```text
Eval EER = 1.40%
```

dan E9:

```text
Eval EER = 0.90%
```

Hal ini menunjukkan adanya peningkatan performa ketika representasi dari beberapa layer XLS-R digunakan.

Perbandingan sementara:

```text
E1 Last 24
     │
     │ 5.32%
     ▼
E5 Mean 24
     │
     │ 1.40%
     ▼
E9 Weighted 24
     │
     │ 0.90%
     ▼
```

Weighted aggregation memungkinkan model menentukan kontribusi masing-masing layer melalui bobot yang dapat dipelajari.

---

# ⚠️ Catatan Mengenai Overfitting

Beberapa eksperimen menghasilkan training accuracy yang sangat tinggi, bahkan mencapai:

```text
Train Accuracy = 100%
```

Hal tersebut **tidak secara otomatis berarti model mengalami overfitting**.

Overfitting perlu dianalisis dengan membandingkan performa training terhadap data yang tidak digunakan untuk fitting, terutama:

```text
Development
Evaluation
```

Sebagai contoh, E5 mencapai:

```text
DEV EER  = 0.00%
EVAL EER = 1.40%
```

Sedangkan E9:

```text
DEV EER  = 0.06%
EVAL EER = 0.90%
```

Penurunan performa dari development ke evaluation tetap perlu diperhatikan, tetapi performa evaluation yang tinggi menunjukkan bahwa model masih memiliki kemampuan generalisasi yang baik pada subset evaluation yang digunakan.

---

# 🔒 Reproducibility

Agar perbandingan antar eksperimen adil, parameter berikut dijaga tetap sama:

```text
Dataset
Preprocessing
Jumlah training data
Jumlah development data
Jumlah evaluation data
XLS-R model
XLS-R frozen
LCNN architecture
Optimizer
Learning rate
Batch size
Epoch
Loss function
RawBoost
```

Perbedaan utama antar E1–E9 adalah:

```text
Layer Aggregation
```

Dengan demikian, perubahan performa diharapkan lebih dapat dikaitkan dengan strategi aggregation yang digunakan.

---

# 🧪 Daftar Eksperimen

Eksperimen lengkap:

```text
E1 → Last 24
E2 → Mean 6
E3 → Mean 12
E4 → Mean 18
E5 → Mean 24

E6 → Weighted 6
E7 → Weighted 12
E8 → Weighted 18
E9 → Weighted 24
```

Target akhir adalah membandingkan seluruh eksperimen berdasarkan:

1. **EER Evaluation**
2. ROC-AUC Evaluation
3. F1 Score Evaluation
4. Accuracy Evaluation

Prioritas utama diberikan kepada:

```text
EER ↓
```

karena EER merupakan metrik utama penelitian anti-spoofing ini.

---

# 👨‍💻 Penulis

**Hosea Stefan Winarto**

Proyek ini dikembangkan sebagai bagian dari penelitian tugas akhir pada bidang:

```text
Information Technology
Audio Deep Learning
Speech Anti-Spoofing
Automatic Speaker Verification
```

---

# 📚 Referensi Utama

Proyek ini menggunakan konsep dan model dari penelitian terkait:

* ASVspoof 2019 Logical Access
* XLS-R / wav2vec 2.0
* Light CNN (LCNN)
* Max-Feature-Map (MFM)
* RawBoost
* Equal Error Rate (EER)

Model XLS-R yang digunakan:

```text
facebook/wav2vec2-xls-r-300m
```

---

## 📜 Lisensi

```text
This project is developed for academic and research purposes.
```
