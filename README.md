# Amba Forecast — Prediksi Curah Hujan Harian ($t+1$)

**Amba Forecast** adalah aplikasi web prediksi curah hujan berbasis **Logistic Regression** untuk tugas besar mata kuliah **Kecerdasan Buatan** (*Pembelajaran Mesin untuk Pengenalan Pola*). Aplikasi ini memprediksi peluang hujan besok (`RainTomorrow`) berdasarkan 6 fitur cuaca inti hari ini dari dataset Kaggle *Rain in Australia* (`weatherAUS.csv`).

## Fitur Model (6 Parameter Cuaca Inti)
1. `Rainfall` — Curah hujan hari ini (mm)
2. `Humidity3pm` — Kelembapan sore (%)
3. `Pressure3pm` — Tekanan udara sore (hPa)
4. `Cloud3pm` — Tutupan awan sore (skala 0–8 okta)
5. `Temp3pm` — Suhu sore (°C)
6. `WindSpeed3pm` — Kecepatan angin sore (km/h)

## Struktur Proyek
- `weatherAUS.csv` — Dataset *Rain in Australia* (letakkan di root folder proyek).
- `requirements.txt` — Daftar library Python yang dibutuhkan.
- `train_amba_forecast.py` — Skrip preprocessing, pelatihan model, evaluasi, verifikasi manual, dan penyimpanan artefak `amba_forecast_model.joblib`.
- `app.py` — Aplikasi web interaktif berbasis Streamlit dengan 3 tab (*Prediksi Besok*, *Bedah Rumus & Perhitungan Manual*, dan *Evaluasi Model & Parameter*).
- `amba_forecast_model.joblib` — File model terlatih (terbentuk otomatis setelah menjalankan skrip training).

## Cara Instalasi & Menjalankan

### 1. Install Dependencies
Pastikan Python 3.9+ sudah terpasang, lalu jalankan:
```bash
pip install -r requirements.txt
```

### 2. Latih Model (Training)
Pastikan file `weatherAUS.csv` tersedia di root folder proyek, kemudian jalankan:
```bash
python train_amba_forecast.py
```
Skrip akan menampilkan ringkasan dataset, metrik evaluasi test set, tabel parameter model ($\mu$, $\sigma$, $w$, $w_0$), verifikasi manual 1 baris data uji, serta menyimpan file `amba_forecast_model.joblib`.

### 3. Jalankan Aplikasi Web Streamlit
```bash
streamlit run app.py
```
Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`) di browser Anda.
