"""Aplikasi Streamlit: status kekeringan bulanan Sulawesi Tenggara."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DIR = Path(__file__).parent
KELAS = ["Kering", "Normal", "Basah"]
LABEL = {"TN": "Suhu minimum (°C)", "TX": "Suhu maksimum (°C)", "TAVG": "Suhu rata-rata (°C)",
         "RH_AVG": "Kelembapan rata-rata (%)", "SS": "Lama penyinaran (jam/hari)",
         "FF_X": "Angin maksimum (m/s)", "FF_AVG": "Angin rata-rata (m/s)",
         "RR_lag1": "Curah hujan BULAN LALU (mm)"}
BATAS_FISIK = {"TN": (0.0, 45.0), "TX": (0.0, 50.0), "TAVG": (0.0, 45.0), "RH_AVG": (0.0, 100.0),
               "SS": (0.0, 12.0), "FF_X": (0.0, 50.0), "FF_AVG": (0.0, 30.0), "RR_lag1": (0.0, 2000.0)}
FITUR_OTOMATIS = {"bulan_sin", "bulan_cos", "st_97150"}   # dihitung dari pilihan stasiun dan bulan

st.set_page_config(page_title="Status Kekeringan Sultra", layout="wide")


def cari(*nama):
    """Cari file di folder repositori."""
    for folder in (DIR / "models", DIR / "data", DIR / "hasil", DIR):
        for n in nama:
            if (folder / n).exists():
                return folder / n
    return None


@st.cache_resource
def muat():
    berkas = {
        "HistGB": cari("model_hgb.joblib", "model_histgb.joblib"),
        "Perceptron": cari("model_perceptron.joblib"),
        "pakar": cari("sistem_pakar.joblib"),
        "latih": cari("data_sintetis_latih.csv"),
    }
    hilang = [k for k, v in berkas.items() if v is None]
    if hilang:
        st.error(f"File belum ada untuk: {hilang}. Periksa folder models/ dan data/.")
        st.stop()
    model = {n: joblib.load(berkas[n]) for n in ("HistGB", "Perceptron")}
    return model, joblib.load(berkas["pakar"]), pd.read_csv(berkas["latih"])


model, pakar, latih = muat()
ATURAN, CF_ATURAN, AMBANG, PRIOR = pakar["aturan"], pakar["cf"], pakar["ambang"], pakar["prior"]
FITUR_MODEL, TERPILIH = pakar["fitur"], pakar["model_terpilih"]
FITUR_INPUT = [f for f in FITUR_MODEL if f not in FITUR_OTOMATIS]


# ---------------- Fungsi aturan dan CF (sama dengan notebook) ----------------
def buat_fitur(obs):
    d = dict(obs)
    d["bulan_sin"] = np.sin(2 * np.pi * obs["bulan"] / 12)
    d["bulan_cos"] = np.cos(2 * np.pi * obs["bulan"] / 12)
    d["st_97150"] = int(obs["stasiun"] == 97150)
    return pd.DataFrame([d])[FITUR_MODEL]


def ukur_cf(p, prior):
    """CF positif bila peluang naik dari peluang awal, negatif bila turun."""
    return (p - prior) / (1 - prior) if p >= prior else (p - prior) / prior


def gabung_cf(a, b):
    """Kombinasi CF gaya MYCIN."""
    if a >= 0 and b >= 0:
        return a + b * (1 - a)
    if a < 0 and b < 0:
        return a + b * (1 + a)
    penyebut = 1 - min(abs(a), abs(b))
    return (a + b) / penyebut if penyebut > 1e-9 else 0.0


def teks_premis(p, stn):
    if isinstance(p, str):
        return p
    v, op, q = p
    return f"{v} {op} {AMBANG[stn][v, q]:.2f}"


def forward_chaining(obs, cf_aturan):
    """Jalankan aturan sampai habis. Aturan menunggu semua fakta premisnya selesai dibentuk."""
    stn = int(obs["stasiun"])
    fakta, hasil, aktif, antrean = {}, {k: 0.0 for k in KELAS}, [], list(ATURAN)
    while antrean:
        belum = {a[2] for a in antrean}
        siap = next(a for a in antrean if not any(isinstance(p, str) and p in belum for p in a[1]))
        antrean.remove(siap)
        kode, premis, simpulan, _ = siap
        cf_premis = []
        for p in premis:
            if isinstance(p, str):
                cf_premis.append(fakta.get(p, 0.0))
            else:
                v, op, q = p
                ok = obs[v] <= AMBANG[stn][v, q] if op == "<=" else obs[v] >= AMBANG[stn][v, q]
                cf_premis.append(1.0 if ok else 0.0)
        if min(cf_premis) <= 0:
            continue
        cf = cf_aturan[kode] * min(cf_premis)
        tujuan = hasil if simpulan in KELAS else fakta
        tujuan[simpulan] = gabung_cf(tujuan.get(simpulan, 0.0), cf)
        aktif.append({"aturan": kode, "jika": " DAN ".join(teks_premis(p, stn) for p in premis),
                      "maka": simpulan, "CF": round(cf, 3)})
    return hasil, aktif


def prediksi(obs):
    X = buat_fitur(obs)
    prob = {n: dict(zip(m.classes_, m.predict_proba(X)[0])) for n, m in model.items()}
    cf_rule, aktif = forward_chaining(obs, CF_ATURAN)
    rinci = []
    for k in KELAS:
        cf_model = ukur_cf(prob[TERPILIH].get(k, 0.0), PRIOR[k])
        rinci.append({"kelas": k, "CF_model": cf_model, "CF_aturan": cf_rule[k],
                      "CF_gabungan": gabung_cf(cf_model, cf_rule[k])})
    rinci = pd.DataFrame(rinci)
    status = rinci.kelas[rinci.CF_gabungan.idxmax()]
    tabel_prob = pd.DataFrame({n: [p.get(k, 0.0) for k in KELAS] for n, p in prob.items()}, index=KELAS)
    return status, tabel_prob, rinci, pd.DataFrame(aktif, columns=["aturan", "jika", "maka", "CF"])


# ---------------- Data asli untuk isi otomatis ----------------
@st.cache_data
def muat_asli():
    """Data asli 24 bulan per stasiun, lengkap dengan RR_lag1 dan label SPI-1 (kalibrasi dari data sintetis)."""
    from scipy import stats
    berkas = cari("data_bersih.csv")
    if berkas is None:
        return {}
    d = pd.read_csv(berkas).sort_values(["stasiun", "tahun", "bulan"])
    d["RR_lag1"] = d.groupby("stasiun").RR.shift(1)
    d = d.dropna(subset=["RR_lag1"])                       # bulan pertama tiap stasiun tidak punya bulan lalu
    par = {}
    for (stn, b), g in latih.groupby(["stasiun", "bulan"]):
        pos = g.RR[g.RR > 0]
        a, _, sk = stats.gamma.fit(pos, floc=0)
        par[stn, b] = ((g.RR == 0).mean(), a, sk)
    hasil = {}
    for _, r in d.iterrows():
        p0, a, sk = par[int(r.stasiun), int(r.bulan)]
        h = p0 + (1 - p0) * stats.gamma.cdf(r.RR, a, scale=sk)
        spi = float(stats.norm.ppf(min(max(h, 0.001), 0.999)))
        r = r.copy()
        r["SPI1"] = round(spi, 2)
        r["kelas"] = "Kering" if spi <= -1 else "Basah" if spi >= 1 else "Normal"
        hasil[f"{int(r.stasiun)} | {int(r.tahun)}-{int(r.bulan):02d} ({r.bagian})"] = r
    return hasil


ASLI = muat_asli()
MANUAL = "(isi manual)"


def isi_dari_data():
    """Dipanggil saat pilihan data asli diganti: semua isian di sidebar mengikuti data itu."""
    pil = st.session_state.get("contoh", MANUAL)
    if pil == MANUAL:
        return
    r = ASLI[pil]
    st.session_state["stasiun"], st.session_state["bulan"] = int(r.stasiun), int(r.bulan)
    nilai = {f: round(float(r[f]), 2) for f in FITUR_INPUT}
    luar = [f for f in FITUR_INPUT if not latih[f].min() <= nilai[f] <= latih[f].max()]
    if luar:                                              # slider tidak bisa menampung nilai di luar rentang
        st.session_state["bebas"] = True
    awalan = "n_" if st.session_state.get("bebas") else "s_"
    for f in FITUR_INPUT:
        st.session_state[awalan + f] = nilai[f]


# ---------------- Sidebar: masukan ----------------
st.sidebar.header("Data cuaca bulanan")
if ASLI:
    st.sidebar.selectbox("Isi otomatis dari data asli", [MANUAL] + list(ASLI), key="contoh",
                         on_change=isi_dari_data,
                         help="Memilih salah satu mengisi stasiun, bulan, dan semua angka cuaca di bawah. "
                              "'Curah hujan bulan lalu' diambil dari bulan sebelum bulan yang dipilih. "
                              "Angka tetap bisa Anda ubah.")
stasiun = st.sidebar.selectbox("Stasiun", sorted(int(s) for s in AMBANG), index=1, key="stasiun")
bulan = st.sidebar.selectbox("Bulan", range(1, 13), index=8, key="bulan")
bebas = st.sidebar.checkbox("Izinkan nilai di luar rentang data latih", key="bebas",
                            help="Slider diganti kotak angka. Hasil di luar rentang kurang dapat dipercaya.")
st.sidebar.caption("Mengganti stasiun atau bulan **tidak** mengubah angka cuaca. "
                   "Untuk mengisi dari data asli, pakai pilihan di atas.")

obs = {"stasiun": stasiun, "bulan": bulan}
for f in FITUR_INPUT:
    lo, hi = float(latih[f].min()), float(latih[f].max())
    awal = round(float(latih[f].median()), 2)
    if bebas:
        fmin, fmax = BATAS_FISIK.get(f, (None, None))
        obs[f] = st.sidebar.number_input(LABEL.get(f, f), fmin, fmax, awal, step=0.1, format="%.2f",
                                         key=f"n_{f}", help=f"Rentang data latih: {lo:.2f} - {hi:.2f}")
    else:
        obs[f] = st.sidebar.slider(LABEL.get(f, f), lo, hi, awal, step=0.01, key=f"s_{f}")
tombol = st.sidebar.button("Prediksi", type="primary")

# ---------------- Halaman utama ----------------
st.title("Status Kekeringan Bulanan, Sulawesi Tenggara")
st.caption("Proksi berbasis SPI-1 (curah hujan). Model dilatih pada data sintetis; bukan peringatan resmi.")

pil = st.session_state.get("contoh", MANUAL)
if pil != MANUAL and pil in ASLI:
    r = ASLI[pil]
    st.info(f"**Data asli terpilih: {pil}.** Curah hujan bulan itu {r.RR:.1f} mm "
            f"(bulan lalu {r.RR_lag1:.1f} mm), SPI-1 = {r.SPI1:+.2f}, status sebenarnya: **{r.kelas}**. "
            "Curah hujan bulan itu tidak dipakai model; label ini hanya pembanding.")

if tombol:
    salah = []
    if {"TN", "TAVG", "TX"} <= obs.keys() and not obs["TN"] <= obs["TAVG"] <= obs["TX"]:
        salah.append("Harus berlaku: suhu minimum <= rata-rata <= maksimum.")
    if {"FF_AVG", "FF_X"} <= obs.keys() and obs["FF_AVG"] > obs["FF_X"]:
        salah.append("Angin rata-rata tidak boleh melebihi angin maksimum.")
    if salah:
        for s in salah:
            st.error(s)
    else:
        status, tabel_prob, rinci, aktif = prediksi(obs)
        kotak = {"Kering": st.error, "Normal": st.info, "Basah": st.success}[status]
        kotak(f"### Status: {status}")
        luar = [f for f in FITUR_INPUT if not latih[f].min() <= obs[f] <= latih[f].max()]
        if luar:
            st.warning(f"Di luar rentang data latih: {', '.join(luar)}.")

        st.subheader("Probabilitas kedua model")
        st.dataframe(tabel_prob.style.format("{:.1%}"))
        st.caption(f"Keputusan akhir memakai {TERPILIH} (dipilih lewat validasi silang) ditambah aturan. "
                   "Status bisa berbeda dari kelas berprobabilitas tertinggi karena CF mengukur "
                   "kenaikan peluang dari peluang awal.")

        st.subheader("Aturan Forward Chaining yang aktif")
        if aktif.empty:
            st.write("Tidak ada aturan yang aktif; keputusan hanya dari model.")
        else:
            st.dataframe(aktif, hide_index=True)

        st.subheader("CF akhir gabungan")
        st.dataframe(rinci.style.format({c: "{:.3f}" for c in rinci.columns[1:]}), hide_index=True)
else:
    st.write("Isi data di panel samping, lalu klik **Prediksi**.")

# ---------------- Metrik evaluasi ----------------
st.divider()
st.subheader("Evaluasi model")
cv_file, uji_file = cari("metrik_cv.csv"), cari("metrik_uji.csv")
if cv_file:
    cv = pd.read_csv(cv_file)
    ringkas = cv.drop(columns="lipatan").groupby("model").mean()
    st.markdown("**Validasi silang pada data sintetis** (rata-rata antar lipatan)")
    st.dataframe(ringkas.style.format("{:.3f}"))
    dasar = [m for m in ringkas.index if m.startswith("Baseline")]
    if dasar and "Perceptron" in ringkas.index and \
            ringkas.loc["Perceptron", "f1_makro"] <= ringkas.loc[dasar[0], "f1_makro"] + 1e-9:
        st.warning("F1 makro Perceptron tidak lebih baik dari baseline: probabilitasnya "
                   "hanya sebagai pembanding.")
if uji_file:
    st.markdown("**Uji akhir pada data asli** (sampel sangat kecil, jangan disimpulkan berlebihan)")
    st.dataframe(pd.read_csv(uji_file).set_index("model").style.format("{:.3f}"))
if not (cv_file or uji_file):
    st.info("File metrik_cv.csv / metrik_uji.csv belum ada.")
