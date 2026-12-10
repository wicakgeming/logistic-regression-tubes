# Amba Forecast — Prediksi Hujan Harian ($t+1$) — Regresi Linear Sederhana

**Amba Forecast (Versi Regresi Linear Sederhana)** adalah aplikasi web prediksi status hujan besok (`RainTomorrow`) berbasis **Simple Linear Regression (Ordinary Least Squares / OLS)** dengan rumus klasik:

$$\hat{y} = a + b \cdot x$$

Aplikasi ini dibuat untuk tugas besar mata kuliah **Kecerdasan Buatan** (*Pembelajaran Mesin untuk Pengenalan Pola*) menggunakan dataset Kaggle *Rain in Australia* (`weatherAUS.csv`), sebagai pembanding langsung terhadap versi **Logistic Regression** pada branch `main` dengan jumlah data bersih dan pembagian data latih/uji yang identik (80% train / 20% test, stratified).

## Fitur Tunggal yang Dipilih
Dari 6 fitur cuaca inti, **`Humidity3pm` (Kelembapan Sore, %)** dipilih sebagai variabel independen $x$ karena memiliki korelasi Pearson tertinggi terhadap `RainTomorrow` ($r = +0.4588$).

## Rumus Biasa (Tanpa Z-Score & Tanpa Sigmoid)
- **Slope ($b$):**
  $$b = \frac{n \sum (x_i y_i) - (\sum x_i)(\sum y_i)}{n \sum (x_i^2) - (\sum x_i)^2} = 0.009331$$
- **Intercept ($a$):**
  $$a = \bar{y} - b \cdot \bar{x} = -0.242744$$
- **Persamaan Akhir:**
  $$\hat{y} = -0.242744 + 0.009331 \cdot \text{Humidity3pm}$$
- **Aturan Keputusan (Threshold = 0.50):**
  - Jika $\hat{y} \ge 0.50$ (`Humidity3pm ≥ 79.60%`) $\implies$ **Hujan (Kelas 1)**
  - Jika $\hat{y} < 0.50$ (`Humidity3pm < 79.60%`) $\implies$ **Tidak Hujan (Kelas 0)**

## Hasil Evaluasi (Test Set: 16.267 Data)
- **Metrik Regresi:** $R^2 = 0.2132$ | MSE $= 0.1418$ | RMSE $= 0.3765$ | MAE $= 0.3051$
- **Metrik Klasifikasi (Threshold 0.50):** Accuracy $= 82.07\%$ | Precision $= 80.21\%$ | Recall $= 31.81\%$ | F1-Score $= 45.56\%$

## Struktur Proyek
- `weatherAUS.csv` — Dataset *Rain in Australia* (letakkan di root folder proyek untuk melatih ulang).
- `requirements.txt` — Daftar library Python yang dibutuhkan.
- `train_amba_forecast.py` — Skrip preprocessing, pemilihan fitur berdasarkan korelasi, perhitungan manual OLS ($a$ dan $b$), verifikasi `scikit-learn`, evaluasi, dan penyimpanan artefak `amba_forecast_linear_model.json`.
- `app.py` — Aplikasi web interaktif berbasis Streamlit dengan 3 tab (*Prediksi Besok*, *Bedah Rumus & Perhitungan Manual*, dan *Evaluasi Model & Parameter*).
- `amba_forecast_linear_model.json` — File parameter & statistik model terlatih (lintas versi Python/scikit-learn).

## Cara Instalasi & Menjalankan

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Latih Model (Opsional, artefak JSON sudah tersedia)
```bash
python train_amba_forecast.py
```

### 3. Jalankan Aplikasi Web Streamlit
```bash
streamlit run app.py
```
Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`) di browser Anda.
