# -*- coding: utf-8 -*-
"""Pembangkit data sintetis (logika sama dengan Sel 1-7 notebook).
Jalankan dari mana saja: python src/skrip_sintesis.py
Masukan : data/mentah/
Keluaran: data/data_sintetis_latih.csv, data/data_asli_uji.csv, hasil/data_bersih.csv"""

# Sel 1. Instalasi, pustaka, dan pengaturan

import os, re
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])   # bekerja dari akar repositori
import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

FILE_DATA = ["data/mentah/2024-12_2025-11.xlsx", "data/mentah/data_bmkg.csv"]
OUT = "data"
os.makedirs(OUT, exist_ok=True)

N_UJI, N_TAHUN = 6, 30
KELAS = ["Kering", "Normal", "Basah"]
CUACA = ["RR", "RH_AVG", "TAVG", "TX", "TN", "SS", "FF_X", "FF_AVG"]
# nama kolom di file BMKG -> nama kolom proyek
PETA_KOLOM = {"rainfall": "RR", "hum_avg": "RH_AVG", "temp_avg": "TAVG", "temp_max": "TX",
              "temp_min": "TN", "sunshine": "SS", "wind_speed": "FF_X", "wind_avg": "FF_AVG"}


# Sel 2. Unggah file (hanya di Colab, bila file belum ada)
if not all(os.path.exists(f) for f in FILE_DATA):
    from google.colab import files
    print("Unggah file:", FILE_DATA)
    files.upload()
assert all(os.path.exists(f) for f in FILE_DATA), f"File belum lengkap: {FILE_DATA}"


# Sel 3. Muat, gabungkan, dan bersihkan data
def baca_tabel(path):
    """File BMKG punya judul dan keterangan, jadi dibaca mentah tanpa header."""
    if path.lower().endswith(".csv"):
        return [pd.read_csv(path, header=None, dtype=str)]
    return list(pd.read_excel(path, sheet_name=None, header=None, dtype=str).values())

def urai(tabel):
    """Ambil baris data (YYYY-MM). Kolom dicocokkan lewat nama karena posisinya bisa bergeser."""
    hasil, judul, stasiun = [], None, None
    for baris in tabel.itertuples(index=False):
        sel = [str(v).strip() if pd.notna(v) else "" for v in baris]
        for i, s in enumerate(sel):
            m = re.match(r"^(\d{5}) - Stasiun", s)
            if m:
                stasiun = m.group(1)
            if s == "ID WMO" and i + 1 < len(sel):
                stasiun = re.sub(r"\D", "", sel[i + 1])
        if sel[0] == "Periode":
            judul = sel
        elif judul and re.match(r"^\d{4}-\d{2}$", sel[0]):
            rec = {PETA_KOLOM[k]: v for k, v in zip(judul, sel) if k in PETA_KOLOM}
            rec.update(stasiun=int(stasiun), tahun=int(sel[0][:4]), bulan=int(sel[0][5:]))
            hasil.append(rec)
    return hasil

records = [r for f in FILE_DATA for t in baca_tabel(f) for r in urai(t)]
df = pd.DataFrame(records)[["stasiun", "tahun", "bulan"] + CUACA]
df[CUACA] = df[CUACA].apply(pd.to_numeric, errors="coerce").replace([8888, 9999], np.nan)

n_awal = len(df)
df = df.drop_duplicates()
assert not df.duplicated(["stasiun", "tahun", "bulan"]).any(), "Bulan sama tetapi nilainya beda!"
df = df.sort_values(["stasiun", "tahun", "bulan"]).reset_index(drop=True)
print(f"Baris dibaca {n_awal}, duplikat dibuang {n_awal - len(df)}, tersisa {len(df)}")

for st, g in df.groupby("stasiun"):
    urut = (g.tahun * 12 + g.bulan).diff().dropna()
    assert len(g) == 24 and (urut == 1).all(), f"Stasiun {st} harus punya 24 bulan berurutan"
    print(f"  {st}: 24 bulan berurutan")
print("Nilai kosong per kolom:", df[CUACA].isna().sum().to_dict())


# Sel 4. Pisahkan data uji asli, lalu imputasi
# Dipisah SEBELUM imputasi dan sebelum apa pun dihitung, agar data uji tidak bocor.
uji = df.groupby("stasiun").tail(N_UJI).copy()
latih = df.drop(uji.index).copy()

# Isi kosong dengan rata-rata bulan yang sama (cadangan: rata-rata stasiun), dari data latih saja
rata_bulan = latih.groupby(["stasiun", "bulan"])[CUACA].mean()
rata_stasiun = latih.groupby("stasiun")[CUACA].mean()

def imputasi(d, nama):
    d = d.copy()
    n = int(d[CUACA].isna().sum().sum())
    for i, r in d[d[CUACA].isna().any(axis=1)].iterrows():
        kunci = (r.stasiun, r.bulan)
        for v in CUACA:
            if pd.isna(r[v]):
                x = rata_bulan.loc[kunci, v] if kunci in rata_bulan.index else np.nan
                d.loc[i, v] = x if pd.notna(x) else rata_stasiun.loc[r.stasiun, v]
    print(f"Imputasi data {nama}: {n} nilai")
    return d

latih, uji = imputasi(latih, "latih"), imputasi(uji, "uji")
print(f"Latih asli: {len(latih)} baris | uji asli: {len(uji)} baris")
print(uji[["stasiun", "tahun", "bulan", "RR"]].to_string(index=False))
pd.concat([latih.assign(bagian="latih"), uji.assign(bagian="uji")]).to_csv("hasil/data_bersih.csv", index=False)


# Sel 5. Musim (ditentukan dari data latih) dan fit distribusi
print("Rata-rata RR per bulan (latih):", latih.groupby("bulan").RR.mean().round(0).to_dict())
# Juli-November: blok berurutan yang kering. Agustus 2025 tinggi, tetapi diapit bulan kering.
KEMARAU = [7, 8, 9, 10, 11]

def musim(bulan):
    return np.where(np.isin(bulan, KEMARAU), "kemarau", "hujan")

latih["musim"] = musim(latih.bulan)

# RR: peluang nol + gamma. Variabel lain: normal (rata-rata, simpangan baku).
param = {}
for (st, ms), g in latih.groupby(["stasiun", "musim"]):
    bentuk, _, skala = stats.gamma.fit(g.RR[g.RR > 0], floc=0)
    param[st, ms] = {"p0": (g.RR == 0).mean(), "bentuk": bentuk, "skala": skala,
                     **{v: (g[v].mean(), g[v].std()) for v in CUACA[1:]}}
    print(f"{st} {ms:8s} n={len(g):2d} p0={param[st, ms]['p0']:.2f} gamma({bentuk:.2f}, {skala:.1f})")


# Sel 6. Data sintetis dengan Gaussian copula
def korelasi_copula(g):
    """Korelasi Spearman di dalam musim, diubah ke korelasi normal dan dibuat valid."""
    z = g.groupby("musim")[CUACA].transform(lambda x: stats.norm.ppf(x.rank() / (len(x) + 1)))
    r = 2 * np.sin(np.pi * z.corr(method="spearman").fillna(0).values / 6)
    np.fill_diagonal(r, 1)
    w, V = np.linalg.eigh(r)
    r = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)

# 2 bulan pemanasan (2100-11, 2100-12) agar RR_lag1 dan SPI-3 tidak kosong.
# Tahun 2101-2130 hanya PENANDA data buatan, bukan ramalan.
waktu = pd.period_range("2100-11", periods=N_TAHUN * 12 + 2, freq="M")
bagian = []
for st, g in latih.groupby("stasiun"):
    z = rng.multivariate_normal(np.zeros(len(CUACA)), korelasi_copula(g), size=len(waktu))
    s = pd.DataFrame({"stasiun": st, "tahun": waktu.year, "bulan": waktu.month})
    s["musim"] = musim(s.bulan)
    for ms in ["hujan", "kemarau"]:
        idx, p = (s.musim == ms).values, param[st, ms]
        u = stats.norm.cdf(z[idx, 0])
        q = np.clip((u - p["p0"]) / (1 - p["p0"]), 1e-6, 1 - 1e-6)
        s.loc[idx, "RR"] = np.where(u <= p["p0"], 0.0, stats.gamma.ppf(q, p["bentuk"], scale=p["skala"]))
        for j, v in enumerate(CUACA[1:], start=1):
            s.loc[idx, v] = p[v][0] + p[v][1] * z[idx, j]
    bagian.append(s)
sintetis = pd.concat(bagian, ignore_index=True)

# Rentang fisik
sintetis["RH_AVG"] = sintetis.RH_AVG.clip(0, 100)
sintetis["SS"] = sintetis.SS.clip(0, 12)                     # SS dalam JAM per hari
sintetis["FF_AVG"] = sintetis.FF_AVG.clip(lower=0)
sintetis["FF_X"] = np.maximum(sintetis.FF_X, sintetis.FF_AVG)
sintetis["TN"] = np.minimum(sintetis.TN, sintetis.TAVG)
sintetis["TX"] = np.maximum(sintetis.TX, sintetis.TAVG)
sintetis[CUACA] = sintetis[CUACA].round(2)
print(f"Data sintetis (termasuk pemanasan): {len(sintetis)} baris")


# Sel 7. SPI-1, SPI-3, dan label
def tambah_lag(d):
    d = d.sort_values(["stasiun", "tahun", "bulan"]).copy()
    d["RR_lag1"] = d.groupby("stasiun").RR.shift(1)
    d["RR3"] = d.groupby("stasiun").RR.transform(lambda x: x.rolling(3).sum())
    return d

sintetis = tambah_lag(sintetis)
sintetis = sintetis[sintetis.tahun >= 2101].reset_index(drop=True)
asli = tambah_lag(pd.concat([latih, uji]))          # riwayat hujan lampau untuk data uji
uji = asli.loc[uji.index].sort_values(["stasiun", "tahun", "bulan"]).copy()

EPS = 0.001                                         # SPI dibatasi sekitar -3,09 s.d. 3,09

def kalibrasi(d, kolom):
    """Gamma + peluang nol per stasiun dan bulan, HANYA dari data sintetis."""
    par = {}
    for kunci, g in d.groupby(["stasiun", "bulan"]):
        x = g[kolom]
        bentuk, _, skala = stats.gamma.fit(x[x > 0], floc=0)
        par[kunci] = ((x == 0).mean(), bentuk, skala)
    return par

def hitung_spi(d, kolom, par):
    hasil = []
    for st, b, x in zip(d.stasiun, d.bulan, d[kolom]):
        p0, bentuk, skala = par[st, b]
        h = p0 + (1 - p0) * stats.gamma.cdf(x, bentuk, scale=skala)
        hasil.append(stats.norm.ppf(np.clip(h, EPS, 1 - EPS)))
    return np.round(hasil, 3)

def beri_kelas(spi):
    return np.select([spi <= -1, spi >= 1], ["Kering", "Basah"], default="Normal")

for nama, kolom in [("SPI1", "RR"), ("SPI3", "RR3")]:
    par = kalibrasi(sintetis, kolom)
    sintetis[nama] = hitung_spi(sintetis, kolom, par)
    uji[nama] = hitung_spi(uji, kolom, par)

# Label utama = SPI-1 (SPI-3 memuat RR_lag1, sehingga fitur itu akan membocorkan sebagian label)
sintetis["kelas"] = beri_kelas(sintetis.SPI1)
uji["kelas"] = beri_kelas(uji.SPI1)

for nama, d in [("sintetis", sintetis), ("uji asli", uji)]:
    for spi in ["SPI1", "SPI3"]:
        jml = pd.Series(beri_kelas(d[spi])).value_counts().reindex(KELAS, fill_value=0)
        print(f"{nama:9s} {spi}: {jml.to_dict()}")
        for k, n in jml.items():
            if n < max(5, 0.10 * len(d)):
                print(f"   PERINGATAN: kelas '{k}' sangat sedikit ({n} dari {len(d)})")

KOLOM = ["stasiun", "tahun", "bulan"] + CUACA + ["RR_lag1", "SPI1", "SPI3", "kelas"]
sintetis[KOLOM].to_csv(f"{OUT}/data_sintetis_latih.csv", index=False)
uji[KOLOM].to_csv(f"{OUT}/data_asli_uji.csv", index=False)
