# Amba Forecast

Pengenalan pola hari hujan dan tidak hujan dengan **regresi linear berganda + Ridge**. Aplikasi menerima kondisi cuaca jam 3 sore hari ini (kelembapan, tutupan awan, tekanan udara), lalu memperkirakan apakah besok hujan.

Tugas Besar Kecerdasan Buatan, topik Pengenalan Pola berbasis Pembelajaran Mesin. Nama repositori ini salah penamaan sejak awal: isinya regresi linear, bukan regresi logistik.

## Model

```text
z_j = (x_j - rata-rata_j) / simpangan baku_j
ŷ   = b0 + b1·z1 + b2·z2 + b3·z3
Hujan jika ŷ >= 0,40
```

Bobot dihitung dari sistem `(R + λI) b = c`, dengan `R` matriks korelasi antarfitur, `c` kovarians z dengan y, dan `b0` rata-rata y. Sistem 3 persamaan itu diselesaikan dengan eliminasi Gauss yang ditulis sendiri di `amba_model.py`. Jika λ = 0, modelnya sama dengan regresi linear berganda biasa.

| Fitur | Rata-rata | Simpangan baku | Bobot b |
|---|---|---|---|
| Humidity3pm (%) | 52,397222 | 19,907159 | +0,178950 |
| Cloud3pm (okta) | 4,627778 | 2,631604 | +0,043653 |
| Pressure3pm (hPa) | 1014,747778 | 7,202546 | −0,116841 |

`b0 = 0,236111`, `λ = 0,01`, ambang `0,40`. λ dan ambang dipilih dengan 5-fold cross-validation di data latih.

## Dataset

900 baris yang diambil acak terstratifikasi (seed 42) dari 81.334 baris bersih *Rain in Australia* (Kaggle): 720 data latih dan 180 data uji. Porsi hujan sekitar 23,6%. Berkasnya ada di `data/amba_forecast_900.csv`.

## Hasil

| Model | Akurasi | Presisi hujan | Recall hujan | F1 macro |
|---|---|---|---|---|
| Selalu tidak hujan | 76,67% | – | 0,00% | 0,4340 |
| Model lama (1 fitur, ambang 0,50) | 82,22% | 81,25% | 30,95% | 0,6712 |
| **Model akhir** | **83,33%** | **64,29%** | **64,29%** | **0,7671** |

Angka di atas dari 180 data uji. Pada 80.434 baris lain yang tidak ikut melatih model, model akhir mencapai akurasi 82,01%, recall hujan 59,87%, dan F1 macro 0,7469. Konsekuensinya, presisi turun: alarm palsu lebih banyak daripada model lama.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Melatih ulang dan memvalidasi (tidak perlu berkas Kaggle):

```bash
python train_amba_forecast.py
python validate_amba_forecast.py
python -m pytest        # perlu: pip install pytest
```

Membuat ulang dataset 900 baris, dan menguji pada baris di luar 900, memerlukan `weatherAUS.csv` dari Kaggle:

```bash
python buat_dataset.py --data weatherAUS.csv
python validate_amba_forecast.py --data weatherAUS.csv
```

## Isi repositori

| Berkas | Isi |
|---|---|
| `amba_model.py` | Inti model from scratch: z-score, matriks R dan c, eliminasi Gauss, metrik, cross-validation |
| `buat_dataset.py` | Mengambil 900 baris dari data Kaggle, membagi latih/uji, dan memilih contoh hitung manual |
| `train_amba_forecast.py` | Memilih λ dan ambang, melatih, menguji, mencocokkan dengan scikit-learn |
| `validate_amba_forecast.py` | Pembanding, 10 random seed, uji kronologis, uji di luar sampel |
| `app.py` | Aplikasi web Streamlit |
| `amba_forecast_model.json` | Parameter dan hasil yang dibaca aplikasi |
| `data/` | Dataset 900 baris, peringkat fitur, hasil validasi |
| `DOCS.md` | Penjelasan langkah demi langkah, termasuk hitung manual |
