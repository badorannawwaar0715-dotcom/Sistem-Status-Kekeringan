# -*- coding: utf-8 -*-
"""Data sintetis dan label kekeringan SPI, Sulawesi Tenggara (stasiun 97144 dan 97150).
Jalankan di Google Colab: tempel seluruh isi ke satu sel, lalu unggah kedua file data saat diminta."""

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ---------------- PENGATURAN ----------------
FILE_DATA   = ["2024-12_2025-11.xlsx", "data_bmkg.csv"]  # nama file mentah BMKG
N_UJI       = 6        # bulan terakhir per stasiun untuk hold-out
N_TAHUN     = 30       # panjang data sintetis
SEED        = 42
LABEL_DARI  = "SPI1"   # kolom 'kelas' dibuat dari "SPI1" atau "SPI3"

FITUR = ["RR", "RH_avg", "Tavg", "Tx", "Tn", "ss", "ff_avg"]
BATAS = {"RH_avg": (0, 100), "ss": (0, 12), "ff_avg": (0, None)}  # ss = JAM penyinaran, bukan persen
NAMA_KOLOM = {"Periode": "date", "rainfall": "RR", "hum_avg": "RH_avg", "temp_avg": "Tavg",
              "temp_max": "Tx", "temp_min": "Tn", "sunshine": "ss", "wind_avg": "ff_avg"}
rng = np.random.default_rng(SEED)


# ---------------- 1a. BACA FILE MENTAH BMKG ----------------
# File BMKG berisi judul, data, dan keterangan. Kita cari baris judul ("Periode"),
# lalu ambil hanya baris yang diawali format tahun-bulan. Kolom dicocokkan lewat NAMA,
# karena posisi kolom wind_speed berbeda antar blok.
def baca_tabel(path):
    if path.lower().endswith(".csv"):
        return [pd.read_csv(path, header=None, dtype=str)]
    return list(pd.read_excel(path, sheet_name=None, header=None, dtype=str).values())

def urai(tabel):
    hasil, judul, stasiun = [], None, None
    for baris in tabel.itertuples(index=False):
        sel = [str(v).strip() if pd.notna(v) else "" for v in baris]
        # ID stasiun: dari "ID WMO" atau kolom "97150 - Stasiun ..."
        for i, s in enumerate(sel):
            m = re.match(r"^(\d{5}) - Stasiun", s)
            if m:
                stasiun = m.group(1)
            if s == "ID WMO" and i + 1 < len(sel):
                stasiun = re.sub(r"\D", "", sel[i + 1])
        if sel[0] == "Periode":
            judul = sel
        elif judul and re.match(r"^\d{4}-\d{2}$", sel[0]):
            rec = {NAMA_KOLOM[k]: v for k, v in zip(judul, sel) if k in NAMA_KOLOM}
            rec["station"] = stasiun
            hasil.append(rec)
    return hasil

if not all(os.path.exists(f) for f in FILE_DATA):
    from google.colab import files            # hanya berjalan di Colab
    print("Unggah file:", FILE_DATA)
    files.upload()

records = []
for f in FILE_DATA:
    for t in baca_tabel(f):
        records += urai(t)
df = pd.DataFrame(records)[["date", "station"] + FITUR]
df[FITUR] = df[FITUR].apply(pd.to_numeric, errors="coerce")
print("Kolom:", list(df.columns))

# Buang baris ganda; hentikan bila ada bulan sama dengan nilai berbeda
n_awal = len(df)
df = df.drop_duplicates()
assert not df.duplicated(["station", "date"]).any(), "Ada bulan sama dengan nilai berbeda!"
df = df.sort_values(["station", "date"]).reset_index(drop=True)
df["bulan"] = df["date"].str[5:].astype(int)
print(f"Baris dibaca {n_awal}, duplikat dibuang {n_awal - len(df)}, tersisa {len(df)}")
for st, g in df.groupby("station"):
    lengkap = pd.period_range(g.date.min(), g.date.max(), freq="M").astype(str)
    print(f"  {st}: {len(g)} bulan ({g.date.min()} s.d. {g.date.max()})")
    assert list(g.date) == list(lengkap) and len(g) == 24, f"{st}: harus 24 bulan berurutan"

# ---------------- 1b. KODE KOSONG -> NaN ----------------
df[FITUR] = df[FITUR].replace([8888, 9999], np.nan)

# ---------------- 2. PISAHKAN DATA UJI ----------------
# Dilakukan SEBELUM imputasi agar informasi data uji tidak bocor ke data latih.
uji = df.groupby("station").tail(N_UJI).copy()
latih = df.drop(uji.index).copy()

# ---------------- 1c. IMPUTASI (rata-rata bulan sama per stasiun, dari data latih) ----------------
rata_bulan = latih.groupby(["station", "bulan"])[FITUR].mean()
rata_stasiun = latih.groupby("station")[FITUR].mean()

def imputasi(d, nama):
    d = d.copy()
    n = int(d[FITUR].isna().sum().sum())
    for i, r in d[d[FITUR].isna().any(axis=1)].iterrows():
        for v in FITUR:
            if pd.isna(r[v]):
                kunci = (r.station, r.bulan)
                nilai = rata_bulan.loc[kunci, v] if kunci in rata_bulan.index else np.nan
                d.loc[i, v] = nilai if pd.notna(nilai) else rata_stasiun.loc[r.station, v]
    print(f"Imputasi data {nama}: {n} nilai")
    return d

latih, uji = imputasi(latih, "latih"), imputasi(uji, "uji")
print(f"Data latih asli: {len(latih)} baris | data uji: {len(uji)} baris "
      f"({uji.date.min()} s.d. {uji.date.max()})")

# ---------------- 3. TENTUKAN MUSIM (dari data latih saja) ----------------
# Dipilih dari tabel rata-rata RR di bawah: Juli-November adalah blok berurutan yang kering
# (Jul, Sep, Okt, Nov sekitar 80-120 mm; Agustus 2025 tinggi, 245 mm, tetapi diapit bulan kering).
KEMARAU = [7, 8, 9, 10, 11]
HUJAN = [b for b in range(1, 13) if b not in KEMARAU]
rr_bulan = latih.groupby("bulan")["RR"].mean()
print("\nRata-rata RR per bulan (latih):", rr_bulan.round(0).to_dict())
print(f"Musim kemarau (bulan): {KEMARAU}, rata-rata {latih[latih.bulan.isin(KEMARAU)].RR.mean():.0f} mm")
print(f"Musim hujan   (bulan): {HUJAN}, rata-rata {latih[latih.bulan.isin(HUJAN)].RR.mean():.0f} mm")

def musim(bulan):
    return np.where(np.isin(bulan, KEMARAU), "kemarau", "hujan")
latih["musim"] = musim(latih.bulan)

# ---------------- 3b. FIT DISTRIBUSI per musim dan stasiun ----------------
# RR: peluang nol (p0) + gamma untuk RR > 0. Variabel lain: normal (rata-rata, simpangan baku).
param = {}
print("\nParameter per stasiun dan musim:")
for (st, ms), g in latih.groupby(["station", "musim"]):
    positif = g.RR[g.RR > 0]
    p0 = (g.RR == 0).mean()
    a, _, skala = stats.gamma.fit(positif, floc=0)
    param[st, ms] = {"p0": p0, "a": a, "skala": skala,
                     **{v: (g[v].mean(), g[v].std()) for v in FITUR[1:]}}
    print(f"  {st} {ms:8s} n={len(g):2d}  p0={p0:.2f}  gamma bentuk={a:.2f} skala={skala:.1f}")

# ---------------- 3c. KORELASI untuk Gaussian copula ----------------
# Peringkat dihitung di dalam tiap musim, lalu digabung per stasiun (18 titik, lebih stabil).
def korelasi_copula(g):
    z = g.groupby("musim")[FITUR].transform(lambda x: stats.norm.ppf(x.rank() / (len(x) + 1)))
    rho = z.corr(method="spearman").fillna(0).values
    r = 2 * np.sin(np.pi * rho / 6)              # Spearman -> korelasi normal
    np.fill_diagonal(r, 1)
    w, V = np.linalg.eigh(r)                     # pastikan matriks korelasi valid
    r = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)

# ---------------- 4. BANGKITKAN DATA SINTETIS ----------------
# Langkah: ambil angka normal berkorelasi -> ubah ke peluang (0-1) -> ubah ke nilai tiap variabel.
# 2 bulan pemanasan (Nov, Des) dibuat agar RR_lag1 dan SPI-3 tidak kosong di awal.
# Tahun 2101-2130 hanya PENANDA data sintetis, bukan ramalan.
tanggal = pd.period_range("2100-11", periods=N_TAHUN * 12 + 2, freq="M")
bagian = []
for st, g in latih.groupby("station"):
    korel = korelasi_copula(g)
    z = rng.multivariate_normal(np.zeros(len(FITUR)), korel, size=len(tanggal))
    u = stats.norm.cdf(z)
    s = pd.DataFrame({"date": tanggal.astype(str), "station": st, "bulan": tanggal.month})
    s["musim"] = musim(s.bulan)
    for ms in ["hujan", "kemarau"]:
        idx = (s.musim == ms).values
        p = param[st, ms]
        uu = u[idx, 0]
        positif = np.clip((uu - p["p0"]) / (1 - p["p0"]), 1e-6, 1 - 1e-6)
        s.loc[idx, "RR"] = np.where(uu <= p["p0"], 0.0,
                                    stats.gamma.ppf(positif, p["a"], scale=p["skala"]))
        for j, v in enumerate(FITUR[1:], start=1):
            rata, sb = p[v]
            s.loc[idx, v] = rata + sb * z[idx, j]
    bagian.append(s)
sintetis = pd.concat(bagian, ignore_index=True)

# Batas wajar
for v, (lo, hi) in BATAS.items():
    sintetis[v] = sintetis[v].clip(lo, hi)
sintetis["Tn"] = np.minimum(sintetis.Tn, sintetis.Tavg)
sintetis["Tx"] = np.maximum(sintetis.Tx, sintetis.Tavg)
sintetis[FITUR] = sintetis[FITUR].round(2)

# ---------------- 6. FITUR RR BULAN SEBELUMNYA DAN JUMLAH 3 BULAN ----------------
def tambah_lag(d):
    d = d.sort_values(["station", "date"]).copy()
    d["RR_lag1"] = d.groupby("station")["RR"].shift(1)
    d["RR3"] = d.groupby("station")["RR"].transform(lambda x: x.rolling(3).sum())
    return d

sintetis = tambah_lag(sintetis)
sintetis = sintetis[sintetis.date >= "2101-01"].copy()
# Data uji memakai riwayat hujan asli (April-Mei sudah lampau, jadi bukan kebocoran)
semua_asli = tambah_lag(pd.concat([latih, uji]))
uji = semua_asli[semua_asli.index.isin(uji.index)].copy()

# ---------------- 5. SPI-1 dan SPI-3 ----------------
# Kalibrasi: per stasiun dan bulan kalender, HANYA dari data sintetis.
# SPI = posisi hujan pada distribusinya, diubah ke skala normal baku.
EPS = 0.001                                     # membatasi SPI sekitar -3,09 s.d. 3,09

def kalibrasi(d, kolom):
    hasil = {}
    for kunci, g in d.groupby(["station", "bulan"]):
        x = g[kolom].dropna()
        a, _, skala = stats.gamma.fit(x[x > 0], floc=0)
        hasil[kunci] = ((x == 0).mean(), a, skala)
    return hasil

def hitung_spi(d, kolom, par):
    nilai = []
    for st, b, x in zip(d.station, d.bulan, d[kolom]):
        p0, a, skala = par[st, b]
        h = p0 + (1 - p0) * stats.gamma.cdf(x, a, scale=skala)   # peluang nol ikut dihitung
        nilai.append(stats.norm.ppf(np.clip(h, EPS, 1 - EPS)))
    return np.round(nilai, 3)

for nama, kolom in [("SPI1", "RR"), ("SPI3", "RR3")]:
    par = kalibrasi(sintetis, kolom)
    sintetis[nama] = hitung_spi(sintetis, kolom, par)
    uji[nama] = hitung_spi(uji, kolom, par)

def beri_kelas(spi):
    return np.select([spi <= -1, spi >= 1], ["Kering", "Basah"], default="Normal")

print(f"\nJumlah kelas (kolom 'kelas' = {LABEL_DARI}):")
for nama, d in [("sintetis latih", sintetis), ("asli uji", uji)]:
    d["kelas"] = beri_kelas(d[LABEL_DARI])
    for spi in ["SPI1", "SPI3"]:
        jml = pd.Series(beri_kelas(d[spi])).value_counts().reindex(["Kering", "Normal", "Basah"], fill_value=0)
        print(f"  {nama:15s} {spi}: {jml.to_dict()}")
        for k in jml[jml == 0].index:
            print(f"    PERINGATAN: kelas '{k}' kosong pada data {nama} ({spi})")

# ---------------- 7. VALIDASI sintetis vs asli LATIH ----------------
# KS dilakukan per stasiun dan musim, sesuai cara datanya dibangkitkan.
# p > 0,05 artinya "belum terbukti berbeda", BUKAN "terbukti sama" (data asli sedikit).
baris = []
for (st, ms), g in latih.groupby(["station", "musim"]):
    s = sintetis[(sintetis.station == st) & (sintetis.musim == ms)]
    for v in FITUR:
        D, p = stats.ks_2samp(g[v], s[v])
        baris.append([st, ms, v, len(g), round(D, 3), round(p, 3)])
ks = pd.DataFrame(baris, columns=["station", "musim", "variabel", "n_asli", "KS_D", "p_value"])
ks.to_csv("hasil_uji_ks.csv", index=False)
print("\nUji Kolmogorov-Smirnov:\n", ks.to_string(index=False))
print(f"Jumlah uji dengan p < 0,05: {(ks.p_value < 0.05).sum()} dari {len(ks)}")

stasiun = sorted(latih.station.unique())

# Histogram
fig, ax = plt.subplots(len(stasiun), len(FITUR), figsize=(22, 7), squeeze=False)
for i, st in enumerate(stasiun):
    for j, v in enumerate(FITUR):
        a, s = latih[latih.station == st][v], sintetis[sintetis.station == st][v]
        tepi = np.histogram_bin_edges(np.concatenate([a, s]), bins=12)
        ax[i, j].hist(s, tepi, density=True, alpha=0.6, color="#2a78d6", label="sintetis")
        ax[i, j].hist(a, tepi, density=True, histtype="step", lw=2, color="#d1495b", label="asli latih")
        ax[i, j].set_title(f"{st} - {v}")
ax[0, 0].legend()
plt.tight_layout()
plt.savefig("histogram_perbandingan.png", dpi=150)
plt.show()

# Heatmap korelasi Spearman
fig, ax = plt.subplots(len(stasiun), 2, figsize=(11, 10), squeeze=False, layout="constrained")
for i, st in enumerate(stasiun):
    for j, (nama, d) in enumerate([("asli latih", latih), ("sintetis", sintetis)]):
        c = d[d.station == st][FITUR].corr(method="spearman")
        im = ax[i, j].imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax[i, j].set_xticks(range(len(FITUR)), FITUR, rotation=45)
        ax[i, j].set_yticks(range(len(FITUR)), FITUR)
        ax[i, j].set_title(f"{st} - {nama}")
        for y in range(len(FITUR)):
            for x in range(len(FITUR)):
                ax[i, j].text(x, y, f"{c.iat[y, x]:.1f}", ha="center", va="center", fontsize=8,
                              color="white" if abs(c.iat[y, x]) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.6)
plt.savefig("heatmap_korelasi.png", dpi=150)
plt.show()

# ---------------- 8. SIMPAN ----------------
KOLOM = ["date", "station"] + FITUR + ["RR_lag1", "SPI1", "SPI3", "kelas"]
sintetis[KOLOM].to_csv("data_sintetis_latih.csv", index=False)
uji[KOLOM].to_csv("data_asli_uji.csv", index=False)
print(f"\nTersimpan: data_sintetis_latih.csv ({len(sintetis)} baris), data_asli_uji.csv ({len(uji)} baris)")

# ---------------- CATATAN KEBOCORAN DATA ----------------
# 'kelas' dihitung langsung dari RR. Kalau RR dijadikan fitur, model cukup menghafal batas RR:
# akurasi tampak sangat tinggi padahal tidak belajar hubungan cuaca-kekeringan.
# RR3, SPI1, SPI3 juga turunan RR, jadi dilarang sebagai fitur.
# RR_lag1 aman untuk label SPI1, tetapi TIDAK sepenuhnya aman untuk SPI3 (termasuk dalam jumlah 3 bulan).
FITUR_MODEL = ["RH_avg", "Tavg", "Tx", "Tn", "ss", "ff_avg"] + (["RR_lag1"] if LABEL_DARI == "SPI1" else [])
print("Fitur yang boleh dipakai model:", FITUR_MODEL)

# ---------------- PARAGRAF UNTUK PAPER ----------------
KETERBATASAN = (
    "Keterbatasan data sintetis. Data asli hanya mencakup 24 bulan per stasiun, dan hanya 18 bulan "
    "di antaranya dipakai untuk membangkitkan data sintetis. Data sintetis meniru karakteristik "
    "statistik data asli tersebut dan tidak menambah informasi baru, sehingga variabilitas antartahun "
    "dan kejadian ekstrem tidak terwakili secara memadai. Setiap bulan sintetis dibangkitkan secara "
    "independen, sehingga persistensi antarbulan tidak dimodelkan. Parameter SPI dikalibrasi dari data "
    "sintetis, sehingga indeks bersifat relatif terhadap distribusi buatan, bukan klimatologi jangka "
    "panjang. Evaluasi akhir menggunakan data asli yang disisihkan (12 baris), yang didominasi kelas "
    "Kering, sehingga hasilnya perlu ditafsirkan secara hati-hati."
)
print("\n" + KETERBATASAN, f"\n({len(KETERBATASAN.split())} kata)")
