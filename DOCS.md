# Panduan Mudah Amba Forecast — Ramalan Hujan Besok dengan Regresi Linear Biasa

## 1. Apa Itu Amba Forecast?

**Amba Forecast** adalah aplikasi web sederhana untuk **meramal apakah besok akan hujan atau tidak** berdasarkan kondisi cuaca hari ini.

Versi ini menggunakan metode **Regresi Linear Sederhana**, yaitu rumus garis lurus biasa yang sering dipelajari di sekolah:

```text
y = a + b × x
```

Aplikasi ini **tidak** menggunakan rumus rumit seperti *Z-Score* atau *Sigmoid*. Cukup masukkan satu angka saja — yaitu **Kelembapan Udara Sore hari ini (`Humidity3pm`)** — lalu kalikan dan jumlahkan dengan rumus garis lurus di atas, maka langsung keluar ramalan cuaca untuk besok!

---

## 2. Bagaimana Cara Aplikasi Ini Meramal Hujan?

Bayangkan kamu mencatat cuaca setiap hari selama bertahun-tahun, lalu mencari polanya. Itulah yang dilakukan aplikasi ini dalam 4 langkah sederhana:

1. **Belajar dari Catatan Cuaca Asli (`weatherAUS.csv`)**
   Aplikasi belajar dari **81.334 hari catatan cuaca bersih** di Australia (setelah membuang baris yang datanya kosong). Dari jumlah tersebut, sekitar **76%** adalah hari tidak hujan dan **24%** adalah hari hujan.
2. **Membagi Data Belajar dan Data Ujian**
   - **80% (65.067 hari)** dipakai komputer untuk "belajar" mencari angka rumus `a` dan `b`.
   - **20% (16.267 hari)** disimpan sebagai "soal ujian" untuk mengecek seberapa jitu ramalan rumusnya.
3. **Memilih 1 Faktor Cuaca Paling Berpengaruh**
   Karena rumus garis lurus biasa (`y = a + b × x`) hanya membutuhkan 1 input (`x`), aplikasi mengecek 6 kondisi cuaca sore hari (pukul 15.00) dan memilih yang pengaruhnya paling kuat terhadap hujan besok, yaitu **Kelembapan Sore (`Humidity3pm`)**.
4. **Menentukan Keputusan Hujan atau Tidak**
   - Setiap kali pengguna menggeser slider kelembapan sore hari ini, rumus menghitung nilai skor ramalan (`y`).
   - Jika **`y ≥ 0,50`**, aplikasi meramal **Besok Hujan**.
   - Jika **`y < 0,50`**, aplikasi meramal **Besok Tidak Hujan**.

---

## 3. Pengaruh Kelembapan (`Humidity3pm`) ke Hujan Besok

Kenapa kelembapan sore bisa dipakai untuk menebak hujan besok?

### Analogi Sederhana
Bayangkan **udara di langit itu seperti spons (busa) yang menyerap air**:
- Kalau kelembapan sore **rendah (misal 20%)**, berarti spons udaranya masih kering dan jarang ada uap air — besok hampir pasti cerah.
- Kalau kelembapan sore **tinggi (misal 85%–95%)**, berarti spons udaranya sudah penuh sesak oleh uap air. Begitu malam tiba dan udara menjadi sedikit lebih dingin, uap air langsung mengembun membentuk awan tebal dan turun sebagai hujan keesokan harinya.

Di catatan cuaca asli pun bedanya sangat terasa:
- Rata-rata kelembapan sore pada hari yang **besoknya cerah/tidak hujan** hanyalah **46%**.
- Rata-rata kelembapan sore pada hari yang **besoknya hujan** melonjak hingga **68,5%**.

### Bukti dari Data Asli (16.267 Hari Ujian)

Lihat bagaimana peluang hujan besok terus naik seiring makin lembapnya udara sore hari ini:

| Kelembapan Sore Hari Ini | Jumlah Hari | Kejadian Hujan Besok (Asli) | Ramalan Garis Lurus |
| --- | --- | --- | --- |
| 0% – 20% (Sangat Kering) | 1.433 hari | Sangat jarang (~3%) | Tidak Hujan |
| 20% – 40% (Kering) | 3.482 hari | Jarang (~7,5%) | Tidak Hujan |
| 40% – 60% (Sedang) | 5.945 hari | Mulai ada peluang (~15%) | Tidak Hujan |
| 60% – 70% (Cukup Lembap) | 2.523 hari | Sekitar 3 dari 10 hari hujan (29%) | Tidak Hujan |
| 70% – 80% (Lembap) | 1.479 hari | Hampir separuh hari hujan (49%) | Mendekati batas hujan (79,6%) |
| 80% – 90% (Sangat Lembap) | 878 hari | Sering hujan (76%) | **Hujan** |
| 90% – 100% (Basah / Penuh) | 527 hari | Hampir pasti hujan (91,5%) | **Hujan** |

Dari tabel di atas terlihat jelas: begitu kelembapan sore menembus **80% ke atas**, kemungkinan hujan besok langsung melompat drastis!

---

## 4. Penjelasan Semua 6 Fitur Cuaca di Dataset

Di dalam dataset `weatherAUS.csv`, ada **6 kondisi cuaca utama** yang diukur. Semuanya dianalisis oleh skrip pelatihan untuk melihat mana yang paling erat hubungannya dengan hujan besok.

### Tabel Ringkas Pengaruh 6 Kondisi Cuaca

| Peringkat | Nama Fitur | Arti dalam Bahasa Sehari-hari | Kekuatan Hubungan (`r`) | Arah Pengaruh ke Hujan Besok |
| --- | --- | --- | --- | --- |
| **1 (Dipakai)** | **`Humidity3pm`** | **Kelembapan udara jam 3 sore (%)** | **+0,4588 (Paling Kuat)** | **Makin tinggi → Makin besar peluang hujan** |
| 2 | `Cloud3pm` | Banyaknya awan di langit jam 3 sore (0–8 okta) | +0,3823 (Kuat) | Makin mendung → Makin besar peluang hujan |
| 3 | `Pressure3pm` | Tekanan udara jam 3 sore (hPa) | -0,2332 (Sedang) | Makin **rendah** tekanannya → Makin besar peluang hujan |
| 4 | `Rainfall` | Banyaknya air hujan hari ini (mm) | +0,2324 (Sedang) | Kalau hari ini hujan → Besok lebih mungkin hujan lagi |
| 5 | `Temp3pm` | Suhu udara jam 3 sore (°C) | -0,1889 (Cukup) | Makin **dingin/sejuk** sorenya → Makin besar peluang hujan |
| 6 | `WindSpeed3pm` | Kecepatan angin jam 3 sore (km/h) | +0,0890 (Lemah) | Makin kencang angin → Sedikit menaikkan peluang hujan |

### Penjelasan Sederhana Masing-Masing Fitur

1. **Kelembapan Sore — `Humidity3pm` (%) [Fitur Utama yang Dipakai Model]**
   Mengukur seberapa basah/lembap udara pada pukul 3 sore (skala 0% sampai 100%). Ini adalah petunjuk nomor 1 paling kuat: makin lembap sore hari, makin banyak uap air yang siap jatuh menjadi hujan besok.

2. **Tutupan Awan Sore — `Cloud3pm` (Skala 0–8 okta)**
   Mengukur seberapa penuh langit tertutup awan pada pukul 3 sore. Angka `0` berarti langit biru cerah tanpa awan, sedangkan `8` berarti langit mendung gelap sepenuhnya. Wajar jika langit sore sudah penuh awan (rata-rata 6,4 okta pada hari sebelum hujan), peluang hujan besok ikut naik.

3. **Tekanan Udara Sore — `Pressure3pm` (hPa)**
   Mengukur berat tekanan udara di permukaan. Uniknya, hubungan fitur ini **berlawanan arah (negatif)**:
   - Saat **tekanan udara turun (rendah)**, udara terdorong naik ke langit, mendingin, lalu membentuk awan hujan.
   - Saat **tekanan udara tinggi**, udara menekan ke bawah sehingga langit cenderung cerah dan kering.

4. **Curah Hujan Hari Ini — `Rainfall` (mm)**
   Mengukur berapa milimeter air hujan yang sudah turun hari ini. Cuaca punya sifat "berkelanjutan": jika hari ini sudah diguyur hujan deras (rata-rata 6,5 mm pada hari sebelum besok hujan lagi), awan hujannya sering kali masih bertahan hingga keesokan harinya.

5. **Suhu Udara Sore — `Temp3pm` (°C)**
   Mengukur panas atau sejuknya suhu pada pukul 3 sore. Hubungannya juga **berlawanan arah (negatif)**: sore hari yang terasa lebih sejuk (rata-rata 19,7 °C vs 22,8 °C saat kering) biasanya menandakan matahari terhalang awan mendung atau datangnya angin dingin pembawa hujan.

6. **Kecepatan Angin Sore — `WindSpeed3pm` (km/h)**
   Mengukur seberapa kencang angin bertiup pada pukul 3 sore. Pengaruhnya paling kecil dibandingkan 5 faktor lain, tetapi angin yang agak kencang biasanya ikut membawa kumpulan awan lembap dari lautan menuju daratan.

**Kenapa akhirnya hanya `Humidity3pm` yang dipakai di rumus?**
Karena Regresi Linear Sederhana dirancang memakai 1 variabel input (`x`) saja agar rumusnya super simpel dan gampang dihitung manual dengan kalkulator biasa. Oleh karena itu, dipilihlah faktor terkuat nomor 1, yaitu `Humidity3pm`.

---

## 5. Bedah Rumus Biasa (`y = a + b × x`) & Cara Hitung Manual

### 5.1 Arti Setiap Huruf di Rumus

```text
ŷ = a + b × x
```

- **`x`** = Angka kelembapan sore hari ini (`Humidity3pm`, dalam `%`).
- **`ŷ`** = Skor ramalan hujan untuk besok.
- **`a`** = Nilai dasar garis saat kelembapan `0%` (hasil hitungan: **`-0,242744`**).
- **`b`** = Besarnya kenaikan skor setiap kelembapan naik `1%` (hasil hitungan: **`+0,009331`**).

Jadi, rumus jadi yang dipakai oleh **Amba Forecast** adalah:

```text
ŷ = -0,242744 + (0,009331 × Kelembapan Sore)
```

### 5.2 Dari Mana Angka `a` dan `b` Didapat?

Komputer menghitung `a` dan `b` dari **65.067 data belajar** memakai rumus buku pelajaran standar (tanpa trik aneh-aneh):

```text
Langkah 1 — Hitung b (kemiringan garis):
    b = [ n · Σ(x·y) − (Σx)(Σy) ] / [ n · Σ(x²) − (Σx)² ]

Langkah 2 — Hitung a (titik awal garis):
    a = rata-rata y − (b × rata-rata x)
```

Hasil penjumlahan dari 65.067 data belajar tersebut adalah:

| Keterangan | Simbol | Angka dari Data Belajar |
| --- | --- | --- |
| Banyaknya data hari | `n` | `65.067` |
| Total semua angka kelembapan | `Σx` | `3.336.852` |
| Total hari hujan (`y = 1`) | `Σy` | `15.340` |
| Total perkalian `x × y` | `Σ(xy)` | `1.050.327` |
| Total kuadrat kelembapan | `Σ(x²)` | `199.380.556` |
| Rata-rata kelembapan | `x̄` | `51,2833%` |
| Rata-rata kejadian hujan | `ȳ` | `0,2358` (23,6%) |

Saat angka-angka itu dimasukkan ke rumus:
- Didapat **`b = 0,009331`** (artinya setiap kelembapan naik **1%**, skor hujan naik sekitar **0,93%**).
- Didapat **`a = -0,242744`**.

### 5.3 Aturan Praktis (Batas Hujan 79,6%)

Karena keputusan hujan dimulai saat `ŷ = 0,50`, kita bisa mencari angka kelembapan batasnya:

```text
0,50 = -0,242744 + (0,009331 × x)
x    = (0,50 + 0,242744) / 0,009331
x    = 79,60%
```

**Kesimpulan super gampang:**
- Kalau kelembapan sore **79,6% ke atas** → Ramalan: **HUJAN (Kelas 1)**
- Kalau kelembapan sore **di bawah 79,6%** → Ramalan: **TIDAK HUJAN (Kelas 0)**

### 5.4 Contoh Hitung Manual Pakai Kalkulator Biasa

| Contoh Kondisi Sore Hari | Kelembapan (`x`) | Hitungan Manual (`-0,242744 + 0,009331 × x`) | Hasil Skor (`ŷ`) | Ramalan Besok |
| --- | --- | --- | --- | --- |
| **1. Sore sangat kering** | `15%` | `-0,242744 + (0,009331 × 15)` | `-0,1028` | **Tidak Hujan** (karena `< 0,50`) |
| **2. Sore biasa saja** | `56%` | `-0,242744 + (0,009331 × 56)` | `+0,2798` | **Tidak Hujan** (karena `< 0,50`) |
| **3. Sore sangat lembap** | `85%` | `-0,242744 + (0,009331 × 85)` | `+0,5504` | **Hujan** (karena `≥ 0,50`) |

**Catatan Penting untuk Orang Awam:**
Pada contoh 1 (`15%`), hasilnya minus (`-0,1028`). Kenapa bisa minus? Karena rumus garis lurus terus memanjang ke bawah saat kelembapan sangat kecil. Di layar aplikasi, nilai minus tersebut otomatis ditampilkan sebagai **0%** pada bar persentase agar lebih nyaman dilihat, sementara angka aslinya tetap ditampilkan supaya transparan.

---

## 6. Seberapa Akurat Ramalan Aplikasi Ini?

Rumus di atas diuji pada **16.267 hari cuaca asli** yang belum pernah dilihat saat belajar. Berikut hasilnya dalam bahasa yang mudah dipahami:

### Hasil Tebakan pada 16.267 Hari Ujian

| Situasi | Jumlah Hari | Artinya |
| --- | --- | --- |
| Ramal **Tidak Hujan**, kenyataannya **Tidak Hujan** (Benar) | **12.131 hari** | Tebakan cerah sangat akurat! |
| Ramal **Hujan**, kenyataannya **Hujan** (Benar) | **1.220 hari** | Tebakan hujan tepat sasaran. |
| Ramal **Hujan**, kenyataannya **Tidak Hujan** (Meleset) | **301 hari** | Alarm palsu hujan tergolong sangat sedikit. |
| Ramal **Tidak Hujan**, kenyataannya **Hujan** (Meleset) | **2.615 hari** | Hujan yang datang saat kelembapan < 80% belum tertangkap. |

### Ringkasan Nilai Rapor Model

| Nama Nilai | Skor | Penjelasan Sederhana |
| --- | --- | --- |
| **Akurasi (Accuracy)** | **82,07%** | Dari 100 kali menebak cuaca besok, sekitar **82 kali tebakannya benar**. |
| **Ketepatan Hujan (Precision)** | **80,21%** | Saat aplikasi bilang "Besok Hujan", **4 dari 5 kali memang benar-benar turun hujan**. |
| **Daya Tangkap Hujan (Recall)** | **31,81%** | Dari semua hari hujan yang sebenarnya terjadi, baru sekitar 32% yang terdeteksi karena model hanya melihat kelembapan. |
| **F1-Score** | **45,56%** | Nilai gabungan antara Precision dan Recall. |
| **R-Squared (`R²`)** | **21,32%** | Satu faktor kelembapan saja sudah bisa menjelaskan ~21% pola perubahan hujan. |
| **Rata-rata Selisih Error (MAE)** | **0,3051** | Rata-rata jarak meleset skor `ŷ` terhadap angka asli (0 atau 1). |

**Kelebihan & Keterbatasan Model Regresi Linear Sederhana:**
- **Kelebihan:** Rumusnya sangat mudah dipahami, bisa dihitung manual dalam 5 detik, dan sangat jarang memberi "alarm palsu" hujan (Precision 80,2%).
- **Keterbatasan:** Karena hanya mengandalkan 1 angka (`Humidity3pm`) dan memakai garis lurus, hujan yang disebabkan faktor lain (misalnya tekanan udara drop mendadak saat kelembapan masih 65%) belum ikut terbaca.

---

## 7. Panduan Fitur-Fitur di Aplikasi Web (`app.py`)

Saat membuka aplikasi web **Amba Forecast**, tampilannya dibagi menjadi **1 Panel Samping (Sidebar)** dan **3 Tab Utama**:

1. **Panel Samping Kiri — Input Cuaca Hari Ini**
   - **Demo Cepat (10 Sampel Data Asli):** Tinggal pilih salah satu dari 10 contoh hari nyata di Australia (5 hari Hujan & 5 hari Tidak Hujan) untuk langsung menguji apakah tebakan aplikasi cocok dengan kenyataan aslinya.
   - **Slider Kelembapan Sore (`0% – 100%`):** Geser ke kiri atau kanan untuk simulasi bebas; angka ramalan, hitungan manual, dan titik pada grafik akan berubah seketika.
   - **Tombol Reset ke Nilai Median:** Mengembalikan slider ke angka tengah dataset (`52%`).

2. **Tab 1 — Prediksi Besok (t+1)**
   - **Kartu Status Besar:** Berwarna **Biru** jika diramal *Berpotensi Hujan*, dan **Hijau** jika *Tidak Hujan*.
   - **3 Angka Ringkasan:** Skor mentah `ŷ`, persentase indikator (0%–100%), dan jarak kelembapan Anda dari batas hujan (`79,6%`).
   - **Badge Cocok / Meleset:** Muncul saat memakai sampel demo untuk mencocokkan tebakan aplikasi dengan kejadian aslinya.
   - **Grafik Garis Lurus Interaktif:** Memperlihatkan di mana posisi kelembapan yang Anda masukkan pada garis lurus `y = a + b × x`.

3. **Tab 2 — Bedah Rumus & Perhitungan Manual**
   - Menampilkan rumus lengkap cara mencari `a` dan `b` dari data belajar.
   - Menampilkan **substitusi angka otomatis** sesuai posisi slider Anda saat ini (sehingga tinggal disalin untuk laporan atau dicek dengan kalkulator).
   - Membandingkan hasil hitungan manual dengan library `scikit-learn` (selisihnya `0,00`, membuktikan rumus manual 100% akurat).

4. **Tab 3 — Evaluasi Model & Parameter**
   - Menampilkan seluruh nilai rapor model (`R²`, `MSE`, `RMSE`, `MAE`, `Accuracy`, `Precision`, `Recall`, `F1-Score`).
   - Menampilkan gambar kotak **Confusion Matrix**.
   - Menampilkan tabel angka tetap (`a`, `b`, batas `79,60%`) dan tabel peringkat 6 faktor cuaca sebagai bukti kenapa `Humidity3pm` dipilih.
