# Prediksi-Kecelakaan-Kendari

Sistem Prediksi Keparahan Kecelakaan Lalu Lintas & Penentuan Jalur Respons Darurat Kota Kendari

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://prediksi-keparahan-kecelakaan.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![OSMnx & NetworkX](https://img.shields.io/badge/OSMnx%20%26%20NetworkX-Graph-4C8EDA)](https://osmnx.readthedocs.io)

Aplikasi web interaktif berbasis kecerdasan buatan yang mengintegrasikan **klasifikasi tingkat keparahan kecelakaan lalu lintas** menggunakan algoritma *Decision Tree* dan *Random Forest* dengan **pencarian jalur respons darurat tercepat berbasis graf** menggunakan algoritma *A-Star* ($A^*$) pada jaringan jalan Kota Kendari.


## Latar Belakang & Tujuan Penelitian

Pertumbuhan volume kendaraan di Kota Kendari meningkatkan potensi insiden kecelakaan lalu lintas dengan tingkat keparahan yang beragam. Keterlambatan dalam mengidentifikasi tingkat kegawatdaruratan insiden serta pemilihan rute menuju fasilitas kesehatan dapat memperbesar risiko fatalitas korban.

Tujuan Utama Sistem:
1. Mengklasifikasikan tingkat keparahan kecelakaan lalu lintas (*Ringan/Minor*, *Sedang/Moderate*, dan *Berat/Severe*) berdasarkan karakteristik spasial, temporal, dan kondisi kejadian.
2. Membandingkan kinerja empiris algoritma **Decision Tree** dan **Random Forest** melalui skema adaptasi domain lokal Kota Kendari.
3. Mengintegrasikan keluaran tingkat keparahan model terbaik ke dalam fungsi biaya jalan algoritma **A-Star ($A^*$)** untuk merekomendasikan rumah sakit rujukan dan lintasan evakuasi darurat tercepat.

Kontribusi terhadap *Sustainable Development Goals* (SDGs)

- SDG 3 (Target 3.6): Menekan angka kematian dan cedera akibat kecelakaan lalu lintas jalan raya melalui estimasi cepat tingkat keparahan dan navigasi medis darurat.
- SDG 11 (Target 11.2): Mewujudkan sistem transportasi perkotaan yang aman, tanggap darurat, dan berbasis analisis data spasial di wilayah Kota Kendari.


## Sumber Data & Prapemrosesan (Preprocessing)

Penelitian ini menerapkan pendekatan **Global Baseline + Local Domain Adaptation**:
1. Dataset Global (Baseline)
   - Global Road Accidents Dataset (Kaggle) berjumlah 132.000 insiden dengan 30 atribut sebagai data latih pola umum kecelakaan.
2. Dataset Lokal (Satlantas Polres Kota Kendari)
   - Data historis kecelakaan lalu lintas periode Januari 2023 – Mei 2026 (digabungkan dari 1.370 entri catatan korban menjadi 904 insiden unik tervalidasi).
   - Validasi Spasial: 202 titik koordinat GPS valid di wilayah hukum Kota Kendari dan sekitarnya.
   - Kepatuhan Privasi Data (UU No. 27 Tahun 2022 tentang UU PDP): seluruh atribut identitas pelaporan (Nomor Laporan Polisi) telah dihapus dan dianonimkan menjadi `KDR-0001` hingga `KDR-0904`.
3. Penyelarasan Fitur (Feature Alignment)
   - Menggunakan 6 fitur utama bebas data leakage (`Time of Day`, `Day of Week`, `Urban/Rural`, `Road Type`, `Number of Vehicles Involved`, dan `Pedestrians Involved`) yang dikonversi melalui One-Hot Encoding menjadi 18 fitur numerik.


## Hasil Eksperimen Machine Learning

Pengujian dilakukan menggunakan pembagian data 80% Latih : 20% Uji serta optimasi hyperparameter menggunakan `GridSearchCV` dan `class_weight='balanced'` untuk mengatasi ketimpangan distribusi kelas (imbalanced data) pada data lapangan:

| Algoritma | Skenario Pengujian | Komposisi Data (Latih : Uji) | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | Sebelum Tuning (*Baseline*) | 80% Kaggle : 100% Kendari (904) | 29,65% | 79,00% | 29,65% | 38,00% |
| **Random Forest** | Sebelum Tuning (*Baseline*) | 80% Kaggle : 100% Kendari (904) | 28,54% | 77,00% | 28,54% | 37,00% |
| **Decision Tree** | Sesudah Tuning (*Tuned*) | 80% Gabungan (5.723) : 20% Kendari (181) | 74,59% | 84,12% | 74,59% | 78,15% |
| **Random Forest** | **Sesudah Tuning (Model Utama)** | **80% Gabungan (5.723) : 20% Kendari (181)** | **81,77%** | **83,45%** | **81,77%** | **82,24%** |

---

## Integrasi Graf Jalan Kota Kendari & Algoritma A\*

- **Pemodelan Jaringan Jalan (`OSMnx` & `NetworkX`):** graf berarah jalan raya Kota Kendari dan sekitarnya (radius 15 km) terdiri atas **15.813 simpul persimpangan (*nodes*)** dan **36.687 ruas jalan (*edges*)**.
- **Rumah Sakit Rujukan Terpetakan:**
  1. RSUD Bahteramas (Baruga)
  2. RSUD Kota Kendari (Kadia)
  3. RS Bhayangkara Kendari (Mandonga)
  4. RS Santa Anna (Kendari Barat)
  5. RS Hermina Kendari (Wua-Wua)
- **Fungsi Evaluasi:** `f(n) = g(n) + h(n)`
  - **Biaya aktual `g(n)`:** waktu tempuh ruas jalan dasar × faktor bobot prioritas hasil prediksi *Random Forest*:
    - `Severe` (**Berat/Fatal**): bobot **0.65** (simulasi sirene darurat mengurangi penalti hambatan lalu lintas sebesar **35%**) serta memprioritaskan RS rujukan dengan fasilitas IGD trauma lengkap (RSUD / RS Bhayangkara).
    - `Moderate` (**Sedang**): bobot **0.85** (pengurangan penalti hambatan sebesar **15%**).
    - `Minor` (**Ringan**): bobot **1.00** (rute lalu lintas normal menuju fasilitas kesehatan terdekat).
  - **Heuristik *admissible* `h(n)`:** jarak garis lurus permukaan bumi (**Haversine**) dibagi kecepatan maksimum (80 km/jam atau 22,2 m/s).

---

## 🗂️ Struktur Direktori Repositori

```text
Prediksi-Kecelakaan-Kendari/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema visual (Steel-Navy Palette)
├── app.py                         # Titik masuk utama aplikasi web & navigasi sidebar
├── halaman_data.py                # Modul ringkasan dataset & eksplorasi data (EDA)
├── halaman_ml.py                  # Modul prediksi keparahan (auto-geocoding) & evaluasi model
├── halaman_peta_astar.py          # Modul pemetaan spasial & simulasi rute darurat A*
├── halaman_akademik.py            # Modul metodologi penelitian & relevansi SDGs
├── kendari_accidents_clean.csv    # Dataset historis Kendari tervalidasi & teranonimkan (904 baris)
├── graf_jalan_kendari.graphml     # Graf jaringan jalan Kota Kendari (OpenStreetMap)
├── model_kecelakaan_kendari.pkl   # Artefak model Decision Tree & Random Forest terlatih
├── requirements.txt               # Daftar dependensi library Python untuk deployment
└── README.md                      # Dokumentasi proyek
```

---

## 💻 Cara Menjalankan Aplikasi Secara Lokal

1. **Kloning repositori ini:**

   ```bash
   git clone https://github.com/USERNAME_KAMU/Prediksi-Kecelakaan-Kendari.git
   cd Prediksi-Kecelakaan-Kendari
   ```

2. **Instal seluruh dependensi:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan server Streamlit:**

   ```bash
   streamlit run app.py
   ```

---

## 📜 Disclaimer Akademik

Seluruh data kecelakaan lalu lintas yang digunakan dalam sistem ini bersumber dari data historis Satlantas Polres Kota Kendari untuk keperluan penelitian akademik dan telah melalui proses anonimisasi sesuai **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)**. Keluaran prediksi dan estimasi rute merupakan simulasi pendukung keputusan dan bukan merupakan penetapan resmi di lapangan.
