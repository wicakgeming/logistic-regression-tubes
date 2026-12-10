# Dokumentasi Lengkap Amba Forecast — Sistem Prediksi Hujan Harian (t+1)

## 1. Gambaran Umum Proyek

**Amba Forecast** adalah aplikasi pembelajaran mesin (*Machine Learning*) berbasis web (Streamlit) untuk memprediksi status hujan pada hari berikutnya (`RainTomorrow`, hari ke-*t+1*) berdasarkan kondisi cuaca yang diamati pada hari ini (hari ke-*t*). Proyek ini disusun untuk memenuhi Tugas Besar mata kuliah **Kecerdasan Buatan (Pembelajaran Mesin untuk Pengenalan Pola)** menggunakan dataset meteorologi publik *Rain in Australia* (`weatherAUS.csv`).

Repositori proyek (`wicakgeming/logistic-regression-tubes`) menyediakan **dua pendekatan pemodelan** pada dataset yang sama persis agar keduanya dapat dibandingkan secara adil (*apple-to-apple*):

| Aspek | Branch `linear_regression_amba_forecast` | Branch `main` |
| --- | --- | --- |
| Algoritma | Regresi Linear Sederhana (OLS) | Logistic Regression (`class_weight='balanced'`) |
| Bentuk Rumus | Rumus garis lurus biasa: `ŷ = a + b · x` | Z-Score + Logit (`z`) + Fungsi Sigmoid `1 / (1 + e⁻ᶻ)` |
| Jumlah Fitur | 1 fitur utama (`Humidity3pm`) | 6 fitur cuaca inti |
| Standardisasi Data | Tidak digunakan (nilai asli `%`) | Standardisasi Z-Score (`StandardScaler`) |
| Target Prediksi | `RainTomorrow` (0 = Tidak Hujan, 1 = Hujan) | `RainTomorrow` (0 = Tidak Hujan, 1 = Hujan) |
| Batas Keputusan | `ŷ ≥ 0,50` (setara `Humidity3pm ≥ 79,60%`) | `P(Hujan) ≥ 0,50` (setara `z ≥ 0,00`) |
| Artefak Model | `amba_forecast_linear_model.json` | `amba_forecast_model.joblib` |

---

## 2. Alur Kerja Forecast Hujan (Bagaimana Prediksi Bekerja)

Forecast hujan pada **Amba Forecast** mengikuti alur pemodelan *supervised learning* lintas-hari (*next-day forecasting*):

1. **Pengumpulan & Pembersihan Data (`weatherAUS.csv`)**
   - Dataset awal berisi **145.460 baris** pengamatan cuaca harian dari berbagai stasiun meteorologi di Australia.
   - Dipilih 6 parameter numerik inti (`Rainfall`, `Humidity3pm`, `Pressure3pm`, `Cloud3pm`, `Temp3pm`, `WindSpeed3pm`) beserta label target `RainTomorrow`.
   - Baris yang memiliki nilai kosong (*missing values*) dihapus (`dropna()`), menyisakan **81.334 baris data bersih**.
   - Label target dikodekan menjadi biner: `No = 0` (**Tidak Hujan**, curah hujan besok < 1 mm) sebanyak **62.159 baris (76,42%)**, dan `Yes = 1` (**Hujan**, curah hujan besok ≥ 1 mm) sebanyak **19.175 baris (23,58%)**.
2. **Pembagian Data Latih & Data Uji (80% / 20% Stratified)**
   - Data dibagi menggunakan `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`.
   - **Data Latih (Training Set):** **65.067 baris** (digunakan untuk menghitung parameter `a` dan `b` pada Regresi Linear, atau bobot `w₀..w₆` pada Logistic Regression).
   - **Data Uji (Test Set):** **16.267 baris** (disimpan terpisah dan tidak pernah dilihat selama pelatihan untuk mengukur performa evaluasi secara objektif).
3. **Mengapa Pengamatan Pukul 15.00 (`3pm`) Sangat Penting?**
   - Sebagian besar fitur inti diukur pada pukul 15.00 waktu setempat (`Humidity3pm`, `Cloud3pm`, `Pressure3pm`, `Temp3pm`, `WindSpeed3pm`).
   - Secara meteorologi, pukul 15.00 adalah puncak dinamika pemanasan harian (*diurnal peak*). Kondisi kelembapan, awan, dan penurunan tekanan udara pada sore hari merupakan sinyal paling kuat mengenai sistem massa udara atau front cuaca yang sedang masuk dan akan memicu hujan dalam 24 jam ke depan (hari *t+1*).
4. **Inferensi & Keputusan**
   - Pengguna memasukkan nilai cuaca hari ini (*t*) di aplikasi Streamlit (secara manual lewat slider atau memuat salah satu dari 10 sampel data uji).
   - Model menghitung nilai keluaran prediksi (`ŷ` pada Regresi Linear atau `P(Hujan)` pada Logistic Regression), lalu membandingkannya dengan ambang batas (*threshold*) **0,50** untuk memutuskan **BERPOTENSI HUJAN (Kelas 1)** atau **TIDAK HUJAN (Kelas 0)**.

---

## 3. Pengaruh Kelembapan (`Humidity3pm`) terhadap Hujan Besok

Kelembapan relatif sore (`Humidity3pm`, satuan `%`) adalah indikator tunggal paling kuat untuk meramalkan hujan besok pada dataset *Rain in Australia*.

### 3.1 Mekanisme Fisika & Meteorologi
- **Kandungan Uap Air & Titik Jenuh:** Kelembapan relatif mengukur seberapa dekat udara terhadap kondisi jenuh uap air (*100% saturation*). Udara dengan kelembapan sore tinggi mengandung cadangan uap air yang melimpah.
- **Pendinginan Malam & Kondensasi:** Menjelang malam hingga keesokan harinya, suhu atmosfer turun. Ketika udara lembap mendingin hingga mencapai titik embun (*dew point*) atau terangkat oleh arus konveksi/front cuaca, uap air segera mengalami kondensasi menjadi tetes-tetes air awan yang membesar dan jatuh sebagai hujan.
- **Perbedaan Kontras pada Data Aktual:** Pada 81.334 pengamatan bersih, rata-rata `Humidity3pm` pada hari yang besoknya **Tidak Hujan** adalah **45,95%**, sedangkan pada hari yang besoknya **Hujan** melonjak menjadi **68,47%** (selisih **+22,52 poin persentase**).

### 3.2 Bukti Empiris Peluang Hujan per Rentang Kelembapan (Test Set)

Tabel berikut memperlihatkan persentase kejadian hujan aktual pada hari berikutnya (`RainTomorrow = 1`) untuk setiap rentang 10% `Humidity3pm` pada 16.267 data uji, dibandingkan dengan nilai prediksi garis lurus `ŷ = -0,242744 + 0,009331 · x`:

| Rentang Humidity3pm | Jumlah Hari Uji | Peluang Hujan Aktual (%) | Prediksi Garis Linear `ŷ` (Titik Tengah) | Status Keputusan Linear (`ŷ ≥ 0,50`) |
| --- | --- | --- | --- | --- |
| 0–10% | 302 | 2,32% | -0,1961 | Tidak Hujan (0) |
| 10–20% | 1.131 | 3,27% | -0,1028 | Tidak Hujan (0) |
| 20–30% | 1.525 | 6,56% | -0,0095 | Tidak Hujan (0) |
| 30–40% | 1.957 | 8,38% | +0,0838 | Tidak Hujan (0) |
| 40–50% | 2.744 | 12,06% | +0,1771 | Tidak Hujan (0) |
| 50–60% | 3.201 | 18,34% | +0,2704 | Tidak Hujan (0) |
| 60–70% | 2.523 | 29,37% | +0,3637 | Tidak Hujan (0) |
| 70–80% | 1.479 | 48,55% | +0,4570 | Tidak Hujan (0) — mendekati batas 79,60% |
| 80–90% | 878 | 76,08% | +0,5504 | Hujan (1) |
| 90–100% | 527 | 91,46% | +0,6437 | Hujan (1) |

**Temuan Penting dari Tabel Empiris:**
- Kenaikan kelembapan di bawah 50% hanya meningkatkan peluang hujan secara perlahan (2,3% → 12,1%).
- Lonjakan tajam terjadi ketika kelembapan sore melampaui 60%: dari **29,37%** (60–70%) → **48,55%** (70–80%) → **76,08%** (80–90%) → **91,46%** (90–100%).
- Titik potong batas keputusan Regresi Linear (`Humidity3pm = 79,60%`) tepat berada di zona transisi saat peluang hujan aktual melampaui 50%.
- Terlihat pula bahwa hubungan aktual berbentuk sedikit melengkung (kurva-S), sehingga garis lurus Regresi Linear menghasilkan nilai negatif (`ŷ < 0`) pada kelembapan sangat rendah (< 26,0%). Inilah keterbatasan klasik Regresi Linear untuk target biner yang diatasi oleh fungsi Sigmoid pada Logistic Regression.

---

## 4. Analisis Lengkap Semua 6 Fitur Cuaca Inti

Meskipun Regresi Linear Sederhana hanya memakai 1 variabel bebas (`Humidity3pm`) agar mengikuti rumus klasik `y = a + b · x`, sistem Amba Forecast menganalisis **seluruh 6 fitur cuaca inti** untuk menjustifikasi pemilihan fitur tunggal sekaligus memberi informasi penuh pada versi Logistic Regression.

### 4.1 Ringkasan Statistik & Korelasi 6 Fitur (81.334 Data Bersih)

| Peringkat | Fitur | Satuan | Rentang (Min – Max) | Rata-rata (Tidak Hujan) | Rata-rata (Hujan) | Korelasi Pearson (`r`) | Koef. Determinasi (`r²`) | Bobot Logistic (`w`) | Arah Pengaruh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `Humidity3pm` | % | 0,0 – 100,0 | 45,95 | 68,47 | **+0,4588** | **0,2105** | +1,0292 | Positif (Sangat Kuat) |
| 2 | `Cloud3pm` | okta | 0,0 – 9,0 | 3,92 | 6,37 | **+0,3823** | **0,1461** | +0,6204 | Positif (Kuat) |
| 3 | `Pressure3pm` | hPa | 977,1 – 1038,9 | 1015,89 | 1012,05 | **-0,2332** | **0,0544** | -0,6839 | Negatif (Sedang) |
| 4 | `Rainfall` | mm | 0,0 – 371,0 | 1,38 | 6,47 | **+0,2324** | **0,0540** | +0,2671 | Positif (Sedang) |
| 5 | `Temp3pm` | °C | 1,7 – 46,7 | 22,83 | 19,73 | **-0,1889** | **0,0357** | -0,0990 | Negatif (Lemah-Sedang) |
| 6 | `WindSpeed3pm` | km/h | 0,0 – 76,0 | 19,06 | 20,87 | **+0,0890** | **0,0079** | +0,1350 | Positif (Lemah) |

### 4.2 Penjelasan Detail Pengaruh Setiap Fitur terhadap Hujan

1. **Kelembapan Sore — `Humidity3pm` (%)**
   - **Definisi:** Persentase kelembapan relatif udara pada pukul 15.00.
   - **Pengaruh ke Hujan:** Pendorong utama terjadinya hujan (`r = +0,4588`, bobot Logistic `+1,0292`). Semakin tinggi kelembapan sore, semakin besar cadangan uap air di lapisan atmosfer bawah yang siap mengembun menjadi awan hujan. Karena memiliki `|r|` terbesar di antara keenam fitur, `Humidity3pm` dipilih sebagai variabel `x` tunggal pada model **Regresi Linear Sederhana**.

2. **Tutupan Awan Sore — `Cloud3pm` (Skala 0–8 okta)**
   - **Definisi:** Fraksi langit yang tertutup awan pada pukul 15.00 dalam satuan **okta** (0 = langit cerah tanpa awan, 4 = berawan setengah, 8 = mendung penuh tertutup awan; nilai 9 pada data mentah menandakan langit tidak teramati karena kabut/halangan, sehingga pada UI slider dibatasi ke skala standar 0–8 okta).
   - **Pengaruh ke Hujan:** Korelasi positif terkuat kedua (`r = +0,3823`, bobot Logistic `+0,6204`). Rata-rata tutupan awan pada hari menjelang hujan adalah **6,37 okta**, jauh lebih mendung dibandingkan hari menjelang kering (**3,92 okta**). Awan yang sudah terbentuk tebal pada sore hari adalah bahan langsung presipitasi pada malam atau esok hari.

3. **Tekanan Udara Sore — `Pressure3pm` (hPa)**
   - **Definisi:** Tekanan atmosfer permukaan laut (*mean sea level pressure*) pada pukul 15.00 dalam satuan hektopaskal (`hPa`).
   - **Pengaruh ke Hujan:** Berkorelasi **negatif** (`r = -0,2332`, bobot Logistic `-0,6839` — bobot terbesar kedua setelah kelembapan saat dikombinasikan multivariat!). Secara fisika atmosfer:
     - **Tekanan rendah (*low pressure*, misal < 1012 hPa):** Udara di permukaan mengalir masuk dan terangkat ke atas (*updraft*). Saat naik, udara mengembang dan mendingin sehingga uap air berkondensasi membentuk awan badai dan hujan.
     - **Tekanan tinggi (*high pressure*, misal > 1016 hPa):** Udara turun dari lapisan atas (*subsidence*), memanas, dan menghambat pembentukan awan sehingga cuaca cenderung cerah dan kering.

4. **Curah Hujan Hari Ini — `Rainfall` (mm)**
   - **Definisi:** Total akumulasi curah hujan yang tercatat dalam 24 jam terakhir hingga hari ini dalam milimeter (`mm`).
   - **Pengaruh ke Hujan:** Berkorelasi **positif** (`r = +0,2324`, bobot Logistic `+0,2671`). Rata-rata curah hujan hari ini ketika besok hujan mencapai **6,47 mm**, hampir 5 kali lipat dibandingkan hari yang besoknya tidak hujan (**1,38 mm**). Fenomena ini dikenal sebagai **persistensi cuaca (*weather persistence*)**: sistem awan hujan atau palung tekanan rendah umumnya bergerak perlahan sehingga hujan hari ini meningkatkan peluang hujan berlanjut keesokan harinya.

5. **Suhu Udara Sore — `Temp3pm` (°C)**
   - **Definisi:** Temperatur udara permukaan pada pukul 15.00 dalam derajat Celsius (`°C`).
   - **Pengaruh ke Hujan:** Berkorelasi **negatif** (`r = -0,1889`, bobot Logistic `-0,0990`). Rata-rata suhu sore menjelang hujan lebih rendah (**19,73 °C**) dibandingkan menjelang kering (**22,83 °C**). Ada dua alasan utama: (a) tutupan awan tebal dan front dingin yang membawa hujan menghalangi radiasi matahari siang sehingga suhu sore lebih sejuk, dan (b) udara yang lebih dingin memiliki kapasitas menahan uap air lebih kecil sehingga lebih cepat jenuh dan memicu hujan. Pada model multivariat Logistic Regression, bobotnya mengecil (`-0,0990`) karena sebagian informasinya sudah diwakili oleh `Humidity3pm` dan `Cloud3pm`.

6. **Kecepatan Angin Sore — `WindSpeed3pm` (km/h)**
   - **Definisi:** Kecepatan angin rata-rata pada pukul 15.00 dalam kilometer per jam (`km/h`).
   - **Pengaruh ke Hujan:** Korelasi **positif lemah** (`r = +0,0890`, bobot Logistic `+0,1350`). Hari menjelang hujan memiliki rata-rata kecepatan angin sedikit lebih tinggi (**20,87 km/h**) dibandingkan hari menjelang kering (**19,06 km/h**). Angin kencang mengindikasikan gradien tekanan atmosfer yang lebih curam serta pergerakan cepat sistem front atau massa udara lembap dari lautan menuju daratan.

---

## 5. Bedah Rumus Matematis Lengkap

### 5.1 Model Utama Branch Ini: Regresi Linear Sederhana (Ordinary Least Squares / OLS)

Regresi Linear Sederhana memodelkan hubungan antara satu variabel input `x` (`Humidity3pm`) dan variabel target `y` (`RainTomorrow`) secara langsung menggunakan persamaan garis lurus **tanpa Z-Score dan tanpa Sigmoid**:

```text
Persamaan Garis Regresi:
    ŷ = a + b · x

Rumus Kemiringan (Slope, b):
    b = [ n · Σ(xᵢyᵢ) − (Σxᵢ)(Σyᵢ) ] / [ n · Σ(xᵢ²) − (Σxᵢ)² ]

Rumus Konstanta (Intercept, a):
    a = ȳ − b · x̄     dengan  x̄ = Σxᵢ / n   dan   ȳ = Σyᵢ / n

Aturan Keputusan (Threshold = 0,50):
    Jika ŷ ≥ 0,50  →  Prediksi Kelas 1 (Hujan)
    Jika ŷ < 0,50  →  Prediksi Kelas 0 (Tidak Hujan)
```

#### Hasil Penurunan Parameter dari Data Latih (`n = 65.067` baris)

| Komponen OLS | Simbol | Nilai Aktual pada Data Latih |
| --- | --- | --- |
| Jumlah Data Latih | `n` | `65.067` |
| Jumlah Nilai `Humidity3pm` | `Σx` | `3.336.852,00` |
| Jumlah Nilai `RainTomorrow` | `Σy` | `15.340,00` |
| Jumlah Perkalian `x · y` | `Σ(xy)` | `1.050.327,00` |
| Jumlah Kuadrat `x²` | `Σ(x²)` | `199.380.556,00` |
| Rata-rata `Humidity3pm` | `x̄` | `51,283323` |
| Rata-rata `RainTomorrow` | `ȳ` | `0,235757` |

**Substitusi Angka ke Rumus OLS:**

```text
1. Menghitung Slope (b):
   Pembilang = (65.067 × 1.050.327) − (3.336.852 × 15.340)
             = 68.341.626.909 − 51.187.309.680
             = 17.154.317.229

   Penyebut  = (65.067 × 199.380.556) − (3.336.852)²
             = 12.973.094.637.252 − 11.134.581.269.904
             = 1.838.513.367.348

   b = 17.154.317.229 / 1.838.513.367.348 = 0,00933054  (≈ 0,009331)

2. Menghitung Intercept (a):
   a = 0,235757 − (0,00933054 × 51,283323)
   a = 0,235757 − 0,478501 = -0,24274396  (≈ -0,242744)

3. Persamaan Regresi Akhir:
   ŷ = -0,242744 + 0,009331 × Humidity3pm

4. Menurunkan Batas Keputusan (Decision Boundary, saat ŷ = 0,50):
   0,50 = -0,242744 + 0,00933054 × x_batas
   x_batas = (0,50 + 0,242744) / 0,00933054 = 79,60%
```

**Interpretasi Parameter:**
- **Slope `b = +0,009331`:** Setiap kenaikan `Humidity3pm` sebesar **+1%** akan menaikkan skor prediksi hujan `ŷ` sebesar **+0,009331** (atau sekitar **+0,93 poin persentase**).
- **Intercept `a = -0,242744`:** Nilai titik potong sumbu-Y ketika `Humidity3pm = 0%`.
- **Verifikasi `scikit-learn`:** Hasil perhitungan rumus manual OLS di atas identik dengan `sklearn.linear_model.LinearRegression()` dengan selisih numerik hanya `1,17 × 10⁻¹⁵` untuk `a` dan `2,26 × 10⁻¹⁷` untuk `b`.

#### 3 Contoh Perhitungan Manual Langkah demi Langkah

| Skenario | Input `x` (`Humidity3pm`) | Substitusi `ŷ = -0,242744 + 0,009331 · x` | Nilai `ŷ` | Keputusan (`Threshold 0,50`) | Catatan |
| --- | --- | --- | --- | --- | --- |
| Kasus 1: Sore Kering | `15%` | `-0,242744 + (0,009331 × 15)` | `-0,1028` | **Tidak Hujan (0)** | Output `< 0` menunjukkan sifat tak terbatas garis lurus (pada UI di-clamp ke `0%`). |
| Kasus 2: Sore Normal | `56%` | `-0,242744 + (0,009331 × 56)` | `+0,2798` | **Tidak Hujan (0)** | Berada di bawah batas `0,50` (`56% < 79,60%`). |
| Kasus 3: Sore Sangat Lembap | `85%` | `-0,242744 + (0,009331 × 85)` | `+0,5504` | **Hujan (1)** | Melampaui batas `0,50` (`85% ≥ 79,60%`). |

---

### 5.2 Model Pembanding (Branch `main`): Logistic Regression (6 Fitur)

Sebagai perbandingan untuk laporan Tugas Besar, versi Logistic Regression memproses **seluruh 6 fitur sekaligus** melalui 4 langkah:

```text
1. Standardisasi Z-Score:
   x_scaled,i = (xᵢ − μᵢ) / σᵢ

2. Kombinasi Linear (Logit z):
   z = w₀ + Σ (wᵢ · x_scaled,i)     dengan w₀ = -0,580633

3. Fungsi Aktivasi Sigmoid:
   P(Hujan) = 1 / (1 + e⁻ᶻ)         (selalu berada dalam rentang 0 sampai 1)

4. Keputusan:
   Jika P(Hujan) ≥ 0,50  →  Hujan (1)
   Jika P(Hujan) < 0,50  →  Tidak Hujan (0)
```

| Fitur (`xᵢ`) | Mean (`μᵢ`) | Std (`σᵢ`) | Bobot Logistic (`wᵢ`) |
| --- | --- | --- | --- |
| `Rainfall` | 2,5807 | 9,1265 | +0,267137 |
| `Humidity3pm` | 51,2833 | 20,8388 | +1,029243 |
| `Pressure3pm` | 1014,9717 | 6,9898 | -0,683874 |
| `Cloud3pm` | 4,4927 | 2,7148 | +0,620364 |
| `Temp3pm` | 22,1114 | 6,9696 | -0,099001 |
| `WindSpeed3pm` | 19,4700 | 8,6728 | +0,135039 |

---

## 6. Evaluasi Performa Model & Perbandingan Head-to-Head

### 6.1 Metrik Evaluasi Regresi Linear Sederhana (Test Set: 16.267 Data)

| Metrik Regresi | Rumus | Nilai Test Set | Interpretasi |
| --- | --- | --- | --- |
| **R-Squared (`R²`)** | `1 − [Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²]` | **0,2132 (21,32%)** | Sekitar 21,32% variasi kejadian hujan besok dapat dijelaskan secara linear oleh satu fitur `Humidity3pm` saja. |
| **MSE** | `(1/n) · Σ(yᵢ − ŷᵢ)²` | **0,1418** | Rata-rata kuadrat galat prediksi terhadap label biner (0/1). |
| **RMSE** | `√MSE` | **0,3765** | Akar galat kuadrat rata-rata pada skala target 0–1. |
| **MAE** | `(1/n) · Σ|yᵢ − ŷᵢ|` | **0,3051** | Rata-rata selisih absolut antara `ŷ` dan label aktual `y`. |

### 6.2 Confusion Matrix & Perbandingan Klasifikasi (Threshold = 0,50)

**Confusion Matrix — Regresi Linear Sederhana (Test Set = 16.267):**

| Label Aktual \ Prediksi Model | Prediksi Tidak Hujan (0) | Prediksi Hujan (1) | Total Aktual |
| --- | --- | --- | --- |
| **Aktual Tidak Hujan (0)** | **TN = 12.131** (74,6%) | **FP = 301** (1,9%) | 12.432 |
| **Aktual Hujan (1)** | **FN = 2.615** (16,1%) | **TP = 1.220** (7,5%) | 3.835 |

**Perbandingan Langsung Regresi Linear Sederhana vs Logistic Regression:**

| Metrik Evaluasi | Regresi Linear Sederhana (1 Fitur: `Humidity3pm`) | Logistic Regression (6 Fitur, `balanced`) |
| --- | --- | --- |
| **Accuracy** | **82,07%** | 77,19% |
| **Precision (Kelas Hujan)** | **80,21%** | 51,08% |
| **Recall (Kelas Hujan)** | 31,81% | **76,30%** |
| **F1-Score (Kelas Hujan)** | 45,56% | **61,19%** |
| True Negative (TN) | 12.131 | 9.630 |
| False Positive (FP) | 301 | 2.802 |
| False Negative (FN) | 2.615 | 909 |
| True Positive (TP) | 1.220 | 2.926 |

### 6.3 Analisis Kritis (Bahan Pembahasan Laporan)
1. **Mengapa Accuracy Regresi Linear lebih tinggi (82,07% vs 77,19%)?**
   Dataset bersifat tidak seimbang (*imbalanced*): 76,42% hari tidak hujan. Model Regresi Linear Sederhana bersifat sangat **konservatif** — ia hanya memprediksi hujan bila kelembapan sangat tinggi (`≥ 79,60%`). Akibatnya, kesalahan alarm palsu sangat kecil (`FP = 301`, Precision **80,21%**) dan mayoritas hari kering ditebak tepat (`TN = 12.131`), mendongkrak Accuracy total.
2. **Mengapa Recall Regresi Linear rendah (31,81%)?**
   Banyak kejadian hujan yang terjadi pada kelembapan sore 60–79% (dipicu oleh tekanan udara rendah atau tutupan awan tebal) tidak tertangkap karena model hanya melihat 1 fitur dan tidak diberi pembobotan kelas (*class balancing*). Tercatat `FN = 2.615` hari hujan terlewat.
3. **Kelebihan Masing-Masing Model:**
   - **Regresi Linear Sederhana (`y = a + b · x`)** unggul dalam **kesederhanaan rumus, transparansi perhitungan manual, kecepatan komputasi, dan Precision tinggi (80,21%)** — jika model ini bilang hujan, peluang benarnya 4 dari 5 kali.
   - **Logistic Regression (6 fitur, `balanced`)** unggul dalam **deteksi dini hujan (Recall 76,30%, F1-Score 61,19%)** serta menghasilkan probabilitas murni yang selalu valid di rentang `0%–100%` berkat fungsi Sigmoid.

---

## 7. Panduan Fitur Aplikasi Web Streamlit (`app.py`)

Aplikasi web **Amba Forecast (Regresi Linear Sederhana)** dirancang interaktif dan edukatif untuk keperluan demo maupun penyusunan laporan:

1. **Panel Sidebar — Input Cuaca Hari Ini (*t*)**
   - **Muat Sampel Data Uji (Demo Cepat):** Berisi 10 sampel acak dari Test Set (5 hari Hujan dan 5 hari Tidak Hujan) lengkap dengan lokasi dan tanggal pengamatan Australia serta kotak informasi **Ground Truth** asli.
   - **Slider `Humidity3pm` (0% – 100%):** Mengatur kelembapan sore secara real-time; seluruh angka prediksi, rumus, dan titik pada grafik otomatis diperbarui.
   - **Indikator Batas Keputusan & Tombol Reset:** Menampilkan ambang batas `79,60%` serta tombol **Reset ke Nilai Median** (`52%`).
2. **Tab 1 — Prediksi Besok (*t+1*)**
   - **Banner Status Prediksi:** Biru untuk *Berpotensi Hujan (Kelas 1)*, hijau untuk *Tidak Hujan (Kelas 0)*.
   - **3 Kartu Metrik Utama:** Nilai mentah `ŷ`, Estimasi Skor Hujan (*clamped* `0%–100%`), serta posisi input `Humidity3pm` relatif terhadap batas `79,60%`.
   - **Catatan Edukatif Otomatis:** Muncul jika `ŷ < 0` atau `ŷ > 1` untuk menjelaskan sifat garis lurus Regresi Linear dibandingkan Sigmoid.
   - **Verifikasi Ground Truth:** Menampilkan badge **COCOK** atau **MELESET** saat menggunakan sampel uji.
   - **Grafik Garis Regresi Linear (`y = a + bx`):** Memvisualisasikan titik sampel aktual (0 dan 1), kurva proporsi hujan empiris per 10%, garis lurus OLS, garis batas keputusan `0,50` & `79,60%`, serta penanda posisi input pengguna saat ini.
3. **Tab 2 — Bedah Rumus & Perhitungan Manual**
   - Menampilkan 4 rumus inti OLS secara rapi.
   - Menampilkan tabel komponen data latih (`n`, `Σx`, `Σy`, `Σxy`, `Σx²`, `x̄`, `ȳ`) dan penurunan lengkap angka `b` dan `a`.
   - Melakukan **substitusi angka dinamis** mengikuti slider input pengguna secara langsung (`ŷ = a + b · x`), membandingkannya dengan `0,50`, dan memverifikasi hasilnya terhadap `sklearn.linear_model.LinearRegression.predict()` (selisih `0,00e+00`).
4. **Tab 3 — Evaluasi Model & Parameter**
   - Menampilkan 4 metrik regresi (`R²`, `MSE`, `RMSE`, `MAE`) dan 4 metrik klasifikasi (`Accuracy`, `Precision`, `Recall`, `F1-Score`).
   - Menampilkan visualisasi **Confusion Matrix 2×2**.
   - Menampilkan **Tabel Parameter Tetap Model** (`a`, `b`, `r`, batas keputusan `x`) dan **Tabel Justifikasi Korelasi 6 Fitur** yang siap disalin ke laporan Tugas Besar.

---

## 8. Struktur Berkas & Cara Menjalankan

| Berkas | Fungsi |
| --- | --- |
| `train_amba_forecast.py` | Skrip preprocessing, analisis korelasi 6 fitur, perhitungan manual OLS (`a`, `b`), verifikasi `scikit-learn`, evaluasi test set, dan ekspor model ke JSON. |
| `amba_forecast_linear_model.json` | Artefak parameter model, ringkasan OLS, statistik bin empiris, metrik evaluasi, dan 10 sampel demo uji (aman lintas versi Python & `scikit-learn`). |
| `app.py` | Kode aplikasi web interaktif Streamlit (3 tab utama + sidebar). |
| `requirements.txt` | Daftar pustaka Python (`pandas`, `numpy`, `scikit-learn`, `joblib`, `streamlit`, `matplotlib`). |
| `README.md` | Ringkasan singkat instalasi dan penggunaan repositori. |
| `DOCS.md` | Dokumentasi lengkap teori, rumus, analisis fitur, evaluasi, dan panduan aplikasi ini. |

**Cara Menjalankan Lokal:**

```bash
pip install -r requirements.txt
python train_amba_forecast.py   # opsional, artefak JSON sudah tersedia
streamlit run app.py
```
