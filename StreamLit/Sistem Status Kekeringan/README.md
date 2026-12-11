# Status Kekeringan Sultra (Streamlit)

## Struktur
    app.py
    requirements.txt
    output/   -> model_histgb.joblib, model_perceptron.joblib, sistem_pakar.joblib,
                 data_sintetis_latih.csv, metrik_cv.csv, metrik_uji.csv

## Jalankan di komputer (Python 3.13)
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac/Linux
    pip install -r requirements.txt
    streamlit run app.py
Buka http://localhost:8501

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub, unggah app.py, requirements.txt, dan folder output/ (nama folder harus tetap).
2. Buka share.streamlit.io, masuk dengan GitHub, klik "Create app", lalu "Yup, I have an app".
3. Pilih repository, branch, dan file app.py.
4. Klik "Advanced settings", pilih Python 3.13, klik "Save", lalu deploy.

## Memakai model dari Colab Anda sendiri
Ganti isi output/ dengan hasil notebook Anda, lalu samakan versi pustaka.
Jalankan sel ini di Colab dan pakai file hasilnya sebagai requirements.txt:

    import sklearn, numpy, pandas, scipy, joblib, sys
    isi = ["streamlit==1.68.0", "jinja2"] + [f"{n}=={m.__version__}" for n, m in
           [("scikit-learn", sklearn), ("numpy", numpy), ("pandas", pandas), ("scipy", scipy), ("joblib", joblib)]]
    open("requirements.txt", "w").write("\n".join(isi))
    print(sys.version)   # pilih versi Python yang sama saat deploy

Hanya muat file .joblib buatan Anda sendiri: memuat joblib bisa menjalankan kode.
