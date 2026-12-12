# Data

Data untuk proyek prediksi status kekeringan bulanan di Sulawesi Tenggara.

> Status kekeringan di sini dihitung dari **curah hujan (SPI)** dan diprediksi dari variabel cuaca. Data ini **tidak memuat pengukuran kelembapan tanah**.

## Daftar berkas

| Berkas | Isi |
|---|---|
| `mentah/2024-12_2025-11.xlsx` | Unduhan BMKG, 2024-12 s.d. 2025-11, dua stasiun |
| `mentah/data_bmkg.csv` | Unduhan BMKG, 2025-12 s.d. 2026-11, dua stasiun (tiap baris muncul dua kali) |
| `data_sintetis_latih.csv` | Data buatan untuk melatih model, 720 baris |
| `data_asli_uji.csv` | Data asli yang disisihkan untuk evaluasi, 12 baris |

## Sumber data

BMKG Data Online, data bulanan, periode 2024-12 s.d. 2026-11.

| ID WMO | Stasiun | Lintang | Bujur | Elevasi |
|---|---|---|---|---|
| 97144 | Stasiun Meteorologi Maritim Kendari | -3,97010 | 122,58950 | 2 m |
| 97150 | Stasiun Klimatologi Sulawesi Tenggara | -4,05600 | 122,44900 | 30 m |

Tanggal unduh: [ISI]
Syarat penggunaan dan distribusi ulang data BMKG: [ISI]

## Kamus kolom

Berlaku untuk `data_sintetis_latih.csv` dan `data_asli_uji.csv`.

| Kolom | Nama di berkas BMKG | Arti |
|---|---|---|
| `stasiun` | ID stasiun | ID WMO (97144 atau 97150) |
| `tahun` | `Periode` | Tahun |
| `bulan` | `Periode` | Bulan (1–12) |
| `RR` | `rainfall` | Jumlah curah hujan dalam 1 bulan (mm) |
| `RH_AVG` | `hum_avg` | Kelembapan **udara** rata-rata (%) |
| `TAVG` | `temp_avg` | Suhu rata-rata (°C) |
| `TX` | `temp_max` | Suhu maksimum dalam 1 bulan (°C) |
| `TN` | `temp_min` | Suhu minimum dalam 1 bulan (°C) |
| `SS` | `sunshine` | Rata-rata lama penyinaran matahari (jam) |
| `FF_X` | `wind_speed` | Kecepatan angin maksimum dalam 1 bulan (m/s) |
| `FF_AVG` | `wind_avg` | Kecepatan angin rata-rata (m/s) |
| `RR_lag1` | turunan | Curah hujan bulan sebelumnya (mm) |
| `SPI1` | turunan | Indeks presipitasi terstandar 1 bulan |
| `SPI3` | turunan | Indeks presipitasi terstandar 3 bulan |
| `kelas` | turunan | Kering, Normal, atau Basah (dari SPI1) |

## Pembersihan data

1. Baris data diambil dari berkas BMKG, dengan kolom dicocokkan berdasarkan nama (posisi `wind_speed` berbeda antarblok).
2. Duplikat dibuang: 72 baris dibaca, 24 duplikat, tersisa 48.
3. Kode 8888 (tidak terukur) dan 9999 (tidak ada data) diubah menjadi NaN.
4. 6 bulan terakhir per stasiun dipisahkan sebagai data uji.
5. Nilai kosong diisi rata-rata bulan yang sama per stasiun dari data latih. Pada data ini **0 nilai** yang diisi.
6. Dicek bahwa tiap stasiun memiliki 24 bulan berurutan.

Hasil gabungan ada di `../hasil/data_bersih.csv`.

## Cara pembuatan data sintetis

Skrip: `../src/skrip_sintesis.py`

| Hal | Keterangan |
|---|---|
| Bahan | 18 bulan asli per stasiun (2024-12 s.d. 2026-05). Data uji tidak dipakai. |
| Musim | Kemarau Juli–November, hujan Desember–Juni (dipilih dari data latih) |
| RR | Distribusi gamma per stasiun dan musim, dengan peluang nol |
| Variabel lain | Distribusi normal per stasiun dan musim |
| Hubungan antarvariabel | Gaussian copula berbasis korelasi Spearman, per stasiun |
| Rentang fisik | RH 0–100, SS 0–12 jam, angin ≥ 0, FF_X ≥ FF_AVG, TN ≤ TAVG ≤ TX |
| Panjang | 30 tahun per stasiun |
| Seed | 42 |
| Tahun | 2101–2130 **hanya penanda data buatan**, bukan ramalan |

## Pelabelan SPI-1

- Distribusi gamma dengan peluang nol, per stasiun dan bulan kalender.
- Parameter dikalibrasi **hanya dari data sintetis**, lalu dipakai juga untuk data uji.
- Nilai SPI dibatasi sekitar -3,09 s.d. 3,09.

| Kelas | Syarat |
|---|---|
| Kering | SPI-1 ≤ -1 |
| Normal | -1 < SPI-1 < 1 |
| Basah | SPI-1 ≥ 1 |

SPI-3 dihitung dengan cara yang sama dari jumlah hujan 3 bulan, tetapi tidak dipakai sebagai label.

## Jumlah per kelas

| Berkas | Indeks | Kering | Normal | Basah |
|---|---|---|---|---|
| Sintetis latih | SPI-1 (label) | 110 | 506 | 104 |
| Sintetis latih | SPI-3 | 118 | 488 | 114 |
| Asli uji | SPI-1 (label) | 11 | 1 | 0 |
| Asli uji | SPI-3 | 8 | 4 | 0 |

## Validasi

Data sintetis dibandingkan dengan data asli latih.

- **Uji Kolmogorov-Smirnov** per stasiun, musim, dan variabel: 0 dari 32 uji memiliki p < 0,05 (`../hasil/hasil_uji_ks.csv`). Ini berarti perbedaan belum terbukti, **bukan** bahwa keduanya terbukti sama, karena tiap uji hanya memakai 5–13 titik asli.
- **Histogram:** `../gambar/histogram_perbandingan.png`
- **Heatmap korelasi:** `../gambar/heatmap_korelasi.png`

## Aturan pemakaian

- `RR`, `SPI1`, dan `SPI3` **tidak boleh** dijadikan fitur, karena label dihitung dari curah hujan.
- `RR_lag1` boleh dipakai untuk label SPI-1, tetapi tidak sepenuhnya aman bila label diganti ke SPI-3.
- Evaluasi akhir **hanya** pada `data_asli_uji.csv`.
- Data uji tidak boleh dipakai untuk membuat data sintetis, melatih, atau memilih model.

## Keterbatasan

- Data asli hanya 24 bulan per stasiun.
- Data sintetis tidak menambah informasi baru dan tidak mewakili variasi antartahun atau kejadian ekstrem secara memadai.
- Tidak ada bulan tanpa hujan di data latih, sedangkan data uji memilikinya.
- Tiap bulan sintetis independen.
- Hanya dua stasiun di sekitar Kendari.

## Privasi

Berkas hanya berisi pengukuran cuaca dan identitas stasiun. Tidak ada data pribadi.
