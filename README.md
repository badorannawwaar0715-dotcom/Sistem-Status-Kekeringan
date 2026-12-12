# Prediksi Indeks Kekeringan Kelembapan Tanah Lahan Pertanian Sulawesi Tenggara Menggunakan HistGradientBoosting dan Perceptron dengan Forward Chaining serta Certainty Factor

> **Penting:** sistem ini memakai **curah hujan (indeks SPI)** dan variabel cuaca bulanan. Sistem **tidak mengukur kelembapan tanah secara langsung**, sehingga hasilnya adalah pendekatan (proksi) kekeringan, bukan peringatan resmi. Pada data uji, akurasinya masih rendah (lihat [Hasil evaluasi](#hasil-evaluasi)).

## Deskripsi masalah

Proyek ini mencoba menggolongkan status kekeringan bulanan di sekitar Kendari, Sulawesi Tenggara, menjadi **Kering**, **Normal**, atau **Basah**. Label dihitung dari SPI-1. Model menebak label tersebut dari variabel cuaca lain dan curah hujan bulan sebelumnya, tanpa melihat curah hujan bulan yang ditebak.

Data asli sangat sedikit (24 bulan per stasiun), sehingga model dilatih pada data sintetis.

## Arsitektur sistem

```
Data BMKG bulanan (2 stasiun)
        |
        |-- 6 bulan terakhir per stasiun --> data uji asli (disisihkan)
        v
18 bulan per stasiun --> data sintetis (Gaussian copula, gamma untuk RR, 30 tahun)
        v
Label SPI-1 (Kering / Normal / Basah)
        v
HistGradientBoosting  dan  Perceptron (terkalibrasi)
        v
Forward Chaining + Certainty Factor  (digabung dengan model terpilih)
        v
Aplikasi Streamlit (app.py)
```

Model terpilih ditentukan dari F1 makro validasi silang, bukan dari data uji. Saat ini yang terpilih adalah **HistGradientBoosting**. Perceptron ditampilkan sebagai pembanding.

### Konfigurasi model

| Model | Konfigurasi |
|---|---|
| HistGradientBoostingClassifier | `max_depth=3`, `learning_rate=0.05`, `max_iter=150`, `early_stopping=False`, `class_weight="balanced"`, `random_state=42` |
| Perceptron | Pipeline `StandardScaler` → `Perceptron(random_state=42, class_weight="balanced", max_iter=1000, tol=1e-3)`, dibungkus `CalibratedClassifierCV(method="sigmoid")` dengan `cv = min(5, jumlah kelas terkecil)` |

Validasi silang: `GroupKFold` 5 lipatan, dikelompokkan per tahun sintetis. Lipatan di dalam kalibrasi Perceptron tidak dikelompokkan per tahun.

**Fitur model:** `RH_AVG`, `TAVG`, `TX`, `TN`, `SS`, `FF_X`, `FF_AVG`, `RR_lag1`, `bulan_sin`, `bulan_cos`, `st_97150`.

## Ringkasan data

| Hal | Keterangan |
|---|---|
| Sumber | BMKG Data Online, data bulanan |
| Stasiun | 97144 (Meteorologi Maritim Kendari), 97150 (Klimatologi Sulawesi Tenggara) |
| Periode | 2024-12 s.d. 2026-11 (24 bulan per stasiun) |
| Data uji asli | 12 baris (2026-06 s.d. 2026-11, dua stasiun) |
| Data latih sintetis | 720 baris (30 tahun × 12 bulan × 2 stasiun) |

Rincian ada di [data/README.md](data/README.md).

## Struktur folder

| Lokasi | Isi |
|---|---|
| `README.md` | Dokumen ini |
| `requirements.txt` | Pustaka untuk aplikasi dan skrip sintesis |
| `app.py` | Aplikasi Streamlit |
| `data/` | Data sintetis latih, data asli uji, dan `mentah/` (unduhan BMKG) |
| `src/skrip_sintesis.py` | Pembersihan, data sintetis, dan label SPI |
| `notebooks/notebook_model.ipynb` | Alur lengkap: data, validasi, pelatihan, evaluasi, aturan, antarmuka Gradio |
| `models/` | `model_histgb.joblib`, `model_perceptron.joblib`, `sistem_pakar.joblib` |
| `hasil/` | Metrik, nilai CF aturan, uji KS, prediksi uji, data bersih (CSV) |
| `gambar/` | Histogram, heatmap korelasi, confusion matrix |

## Cara menjalankan

### Aplikasi Streamlit

Memakai Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

Di panel samping, pilihan **Isi otomatis dari data asli** mengisi stasiun, bulan, dan semua angka cuaca dari salah satu dari 46 bulan data asli (bulan pertama tiap stasiun tidak punya "curah hujan bulan lalu"), lengkap dengan label SPI-1 sebenarnya sebagai pembanding. Mengganti stasiun atau bulan secara manual **tidak** mengubah angka cuaca. Kolom curah hujan di aplikasi adalah curah hujan **bulan lalu**.

### Membuat ulang data

```bash
python src/skrip_sintesis.py
```

### Melatih ulang model (Google Colab)

1. Buka `notebooks/notebook_model.ipynb` di Colab.
2. Pilih **Runtime > Run all**.
3. Unggah dua file dari `data/mentah/` saat diminta.
4. Unduh `output_kekeringan.zip`, lalu salin file `.joblib` ke `models/`, `data_sintetis_latih.csv` ke `data/`, dan `metrik_cv.csv` serta `metrik_uji.csv` ke `hasil/`.

Versi pustaka di Colab bisa berbeda. File `.joblib` harus dimuat dengan versi scikit-learn yang sama dengan saat disimpan, jadi sesuaikan `requirements.txt`. Hanya muat file `.joblib` dari sumber yang Anda percaya.

### Deploy ke Streamlit Community Cloud

Di [share.streamlit.io](https://share.streamlit.io): **Create app** → pilih repositori dan `app.py` → **Advanced settings** → Python 3.13 → deploy.

Alamat aplikasi: [ISI: URL aplikasi, atau hapus baris ini bila tidak di-deploy]

## Hasil evaluasi

### Validasi silang (data sintetis, rata-rata ± simpangan baku 5 lipatan)

| Model | Akurasi | Presisi makro | Recall makro | F1 makro |
|---|---|---|---|---|
| Baseline (kelas terbanyak) | 0,703 ± 0,032 | 0,234 ± 0,011 | 0,333 ± 0,000 | 0,275 ± 0,007 |
| HistGradientBoosting | 0,569 ± 0,031 | 0,462 ± 0,038 | 0,493 ± 0,056 | 0,466 ± 0,042 |
| Perceptron | 0,703 ± 0,032 | 0,234 ± 0,011 | 0,333 ± 0,000 | 0,275 ± 0,007 |

### Uji akhir (data asli, 12 baris)

| Model | Akurasi | Presisi makro | Recall makro | F1 makro | Selang 95% akurasi |
|---|---|---|---|---|---|
| Baseline (kelas terbanyak) | 0,083 | 0,028 | 0,333 | 0,051 | 0,015–0,354 |
| HistGradientBoosting | 0,333 | 0,375 | 0,424 | 0,217 | 0,138–0,609 |
| Perceptron | 0,083 | 0,028 | 0,333 | 0,051 | 0,015–0,354 |
| HistGB, CF tanpa aturan | 0,250 | 0,250 | 0,091 | 0,133 | 0,089–0,532 |
| HistGB + aturan CF | 0,333 | 0,267 | 0,121 | 0,167 | 0,138–0,609 |

Cara membaca hasil ini:

- Data uji berisi 11 Kering, 1 Normal, dan 0 Basah. Menebak "selalu Kering" menghasilkan akurasi 0,917 dan F1 makro 0,319, **lebih tinggi daripada semua model di atas**.
- Perceptron terkalibrasi menebak Normal untuk semua baris, sehingga hasilnya sama dengan baseline.
- Aturan IF-THEN mengubah 1 dari 12 keputusan uji (97144, Juli 2026: dari Normal menjadi Kering, benar). F1 makro model gabungan (0,167) tetap lebih rendah daripada HistGB sendiri (0,217), karena konversi probabilitas ke CF membuat keputusan lebih sering berpindah kelas.
- Bobot kelas seimbang pada HistGB menaikkan F1 makro validasi silang (dari 0,395 menjadi 0,466) tetapi menurunkan akurasinya (dari 0,682 menjadi 0,569). Probabilitasnya tidak lagi mencerminkan proporsi kelas pada data, sehingga `CF_model` condong ke kelas yang jarang.
- Satu baris mengubah akurasi 8,3 poin persen, jadi data uji terlalu kecil untuk membandingkan model.

![Confusion matrix data uji](gambar/confusion_matrix_uji.png)

## Aturan AI klasik (Forward Chaining)

Ambang berupa kuantil data latih sintetis **per stasiun** (Q25, Q50, Q75).

| Kode | Jika | Maka | CF | Sumber CF |
|---|---|---|---|---|
| R1 | RH_AVG ≤ Q25 | udara_kering | 0,800 | pakar (asumsi) |
| R2 | SS ≥ Q75 | penyinaran_tinggi | 0,800 | pakar (asumsi) |
| R3 | TX ≥ Q75 dan TAVG ≥ Q50 | suhu_panas | 0,800 | pakar (asumsi) |
| R4 | FF_AVG ≥ Q75 | angin_kuat | 0,700 | pakar (asumsi) |
| R5 | RH_AVG ≥ Q75 dan SS ≤ Q25 | langit_basah | 0,800 | pakar (asumsi) |
| R6 | udara_kering dan penyinaran_tinggi | evaporasi_tinggi | 0,900 | pakar (asumsi) |
| R7 | suhu_panas dan angin_kuat | evaporasi_tinggi | 0,700 | pakar (asumsi) |
| R8 | evaporasi_tinggi | Kering | 0,073 | data latih |
| R9 | udara_kering dan RR_lag1 ≤ Q25 | Kering | 0,089 | data latih |
| R10 | penyinaran_tinggi dan angin_kuat | Kering | 0,095 | data latih |
| R11 | langit_basah | Basah | 0,090 | data latih |
| R12 | RH_AVG ≥ Q75 dan RR_lag1 ≥ Q75 | Basah | 0,042 | data latih |
| R13 | Q25 ≤ RH_AVG ≤ Q75 dan Q25 ≤ SS ≤ Q75 | Normal | 0,099 | data latih |

CF "pakar (asumsi)" **bukan** hasil wawancara pakar. Nilai itu diusulkan asisten AI saat penyusunan kode. [ISI: validasi pakar atau rujukan, bila ada]

CF R8–R13 yang kecil berarti data latih hanya sedikit mendukung aturan tersebut.

### Rumus Certainty Factor

**CF aturan menuju kelas** (dari data latih), dengan `p` = P(kelas | premis terpenuhi) dan `p0` = P(kelas):

```
CF = (p - p0) / (1 - p0)    jika p >= p0
CF = (p - p0) / p0          jika p <  p0
```

**CF kesimpulan satu aturan:** `CF = CF_aturan × min(CF premis)`. Kondisi pengamatan yang terpenuhi bernilai 1.

**Kombinasi dua CF** (gaya MYCIN):

```
keduanya >= 0 :  a + b(1 - a)
keduanya <  0 :  a + b(1 + a)
berbeda tanda :  (a + b) / (1 - min(|a|, |b|))
```

**Gabungan dengan model:** probabilitas model terpilih diubah menjadi `CF_model` memakai rumus pertama (`p` = probabilitas model, `p0` = proporsi kelas di data latih), lalu dikombinasikan dengan `CF_aturan`. Kelas dengan CF gabungan tertinggi menjadi status. Karena itu status bisa berbeda dari kelas dengan probabilitas tertinggi.

## Etika, bias, privasi, dan SDGs

- **Etika:** hasil sistem tidak boleh dipakai sebagai dasar keputusan tanam, irigasi, atau penanganan bencana. Untuk informasi resmi, rujuk BMKG.
- **Bias wilayah:** kedua stasiun berada di sekitar Kendari, sehingga tidak mewakili seluruh Sulawesi Tenggara atau semua lahan pertaniannya.
- **Bias data:** data latih tidak memiliki bulan tanpa hujan, sedangkan data uji memilikinya. Data latih sintetis didominasi kelas Normal.
- **Bias aturan:** CF antara merupakan asumsi, dan aturan yang saling berkaitan dapat memperbesar keyakinan secara berlebihan.
- **Privasi:** data hanya berisi pengukuran cuaca dan identitas stasiun, tanpa data pribadi.
- **SDGs:** [ISI: nomor dan nama SDG yang dipilih beserta alasannya]

## Percobaan yang tidak dipakai

Keduanya diukur hanya dengan validasi silang pada data sintetis, bukan dipilih dari data uji.

| Percobaan | Hasil |
|---|---|
| Fitur selisih terhadap rata-rata bulan itu (dihitung dari data latih sintetis) | F1 makro CV HistGB 0,389 (tanpa: 0,395), jadi tidak dipakai. Kodenya ada di notebook (`PAKAI_ANOMALI`). |
| Peluang bulan tanpa hujan di musim kemarau dinaikkan ke 0,10 (`P0_KEMARAU`) | F1 makro CV 0,382. Pada data uji hanya mengubah 1–2 baris. Nilai itu **asumsi**, dan gagasannya muncul setelah melihat data uji, sehingga tidak dipakai. |

## Keterbatasan

- Data asli hanya 24 bulan per stasiun, dan hanya 18 bulan yang dipakai untuk membuat data sintetis.
- Data sintetis meniru statistik data asli dan tidak menambah informasi baru.
- Tiap bulan sintetis dibangkitkan secara independen, sehingga persistensi antarbulan tidak dimodelkan.
- SPI dikalibrasi dari data sintetis, bukan dari klimatologi jangka panjang.
- Skor validasi silang mengukur kemampuan model mempelajari pembangkit data, bukan cuaca nyata.
- SPI hanya berdasarkan curah hujan, bukan kelembapan tanah.
- Model belum akurat pada data uji asli.

## Pernyataan penggunaan AI

Claude (asisten AI dari Anthropic) digunakan untuk membantu menulis dan menguji kode (skrip sintesis, notebook, `app.py`), mengusulkan aturan beserta CF antara.