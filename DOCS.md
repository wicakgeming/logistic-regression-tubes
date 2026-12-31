# Panduan Amba Forecast

Dokumen ini menjelaskan cara kerja model dari awal sampai prediksi, dengan contoh yang bisa dihitung sendiri memakai kalkulator.

## 1. Apa yang dilakukan aplikasi ini?

Amba Forecast mengenali pola cuaca sore yang biasanya diikuti hujan keesokan harinya. Masukannya tiga angka jam 3 sore:

| Simbol | Kolom dataset | Arti | Pengaruh ke hujan besok |
|---|---|---|---|
| x₁ | Humidity3pm | Kelembapan (%) | Makin lembap, skor naik |
| x₂ | Cloud3pm | Tutupan awan, 0 cerah sampai 8 mendung penuh (okta) | Makin mendung, skor naik |
| x₃ | Pressure3pm | Tekanan udara (hPa) | Makin tinggi tekanan, skor turun |

Keluarannya skor ŷ. Jika ŷ ≥ 0,40, aplikasi menulis "Berpotensi hujan".

## 2. Kenapa tiga fitur ini?

Enam fitur diurutkan menurut korelasinya dengan hujan besok pada 81.154 baris bersih, tanpa 180 data uji: Humidity3pm +0,4587, Cloud3pm +0,3821, Pressure3pm −0,2336, Rainfall +0,2323, Temp3pm −0,1889, WindSpeed3pm +0,0893. Tiga teratas dipakai.

Pressure3pm dan Rainfall hampir seri. Rainfall sangat miring (sebagian besar 0 mm, sedikit yang puluhan mm), sehingga kurang cocok untuk garis lurus. Pada 720 data latih, beberapa kombinasi tiga fitur lain punya kesalahan validasi yang hampir sama (selisih MSE di bawah 0,001), jadi pilihan ini masuk akal tetapi bukan satu-satunya.

## 3. Langkah model

1. **Z-score.** Kelembapan bernilai puluhan, tekanan bernilai seribuan. Supaya adil, tiap nilai diubah menjadi jarak dari rata-rata dalam satuan simpangan baku: `z = (x − rata-rata) / simpangan baku`.
2. **Matriks R.** Korelasi antarfitur, `R_ij = Σ(z_i · z_j) / n`. Diagonalnya selalu 1.
3. **Vektor c.** Hubungan tiap fitur dengan hujan, `c_j = Σ(z_j · y) / n`.
4. **Ridge.** Tambahkan λ ke diagonal: `(R + λI) b = c`. λ menahan bobot agar tidak terlalu besar ketika fitur saling berkaitan.
5. **Eliminasi Gauss.** Selesaikan 3 persamaan untuk memperoleh b₁, b₂, b₃. Lalu b₀ = rata-rata y.
6. **Prediksi.** `ŷ = b₀ + b₁z₁ + b₂z₂ + b₃z₃`, dibandingkan dengan ambang.

### Memilih λ dan ambang

720 data latih dibagi 5 bagian. Bergantian, 4 bagian melatih dan 1 bagian menguji. λ dipilih dari MSE validasi terkecil, ambang dari F1 macro validasi terbesar. Data uji tidak ikut.

| λ | 0 | **0,01** | 0,05 | 0,10 | 0,50 | 1,00 |
|---|---|---|---|---|---|---|
| MSE validasi | 0,125671 | **0,125658** | 0,125705 | 0,125934 | 0,130312 | 0,136490 |

Perbedaan λ = 0 dan λ = 0,01 sangat kecil. Artinya regresi berganda biasa sudah stabil pada data ini: hanya ada 3 fitur dan korelasi terbesar antarfitur 0,50. Ridge tetap dipakai sebagai pengaman, dan pengaruhnya dilaporkan apa adanya.

Ambang lebih berpengaruh. Pada ambang 0,50 recall validasi 44,71%, pada 0,40 menjadi 64,71%, dengan F1 macro tertinggi 0,7561.

## 4. Contoh hitung manual (12 data latih)

Data T1 sampai T12 adalah baris asli dari data latih: 9 tidak hujan dan 3 hujan. Kombinasi ini dipilih dari 20.000 kombinasi acak karena korelasinya paling mirip dengan 720 data latih.

| | x₁ | x₂ | x₃ | y |
|---|---|---|---|---|
| T1 | 2 | 5 | 1013,7 | 0 |
| T2 | 26 | 3 | 1013,4 | 0 |
| T3 | 42 | 7 | 1010,3 | 0 |
| T4 | 51 | 2 | 1016,6 | 0 |
| T5 | 52 | 7 | 1008,3 | 0 |
| T6 | 54 | 7 | 1022,6 | 0 |
| T7 | 54 | 7 | 1009,5 | 0 |
| T8 | 58 | 7 | 1018,3 | 0 |
| T9 | 68 | 6 | 1017,6 | 0 |
| T10 | 62 | 6 | 1013,1 | 1 |
| T11 | 63 | 7 | 996,9 | 1 |
| T12 | 72 | 8 | 1019,6 | 1 |

**Rata-rata dan simpangan baku**

- x₁: 604 / 12 = 50,333333 dan 18,629427
- x₂: 72 / 12 = 6 dan 1,732051
- x₃: 12.159,9 / 12 = 1013,325 dan 6,443100

**Matriks setelah ditambah λ = 0,01**

```text
[ 1,010000   0,472617   0,040267 |  0,205768 ]
[ 0,472617   1,010000  -0,113503 |  0,144338 ]
[ 0,040267  -0,113503   1,010000 | -0,134187 ]
```

**Setelah eliminasi Gauss**

```text
[ 1,010000   0,472617   0,040267 |  0,205768 ]
[ 0          0,788844  -0,132345 |  0,048051 ]
[ 0          0          0,986191 | -0,134330 ]
```

**Substitusi mundur**

```text
b3 = -0,134330 / 0,986191                                   = -0,136211
b2 = (0,048051 - (-0,132345)(-0,136211)) / 0,788844         =  0,038061
b1 = (0,205768 - 0,472617·0,038061 - 0,040267·(-0,136211)) / 1,01 = 0,191351
b0 = 3 / 12                                                 =  0,25
```

**Prediksi Q1 (SydneyAirport, 24 Agustus 2009: 61%, 8 okta, 1005,5 hPa)**

```text
z1 = (61 - 50,333333) / 18,629427   =  0,572571
z2 = (8 - 6) / 1,732051             =  1,154701
z3 = (1005,5 - 1013,325) / 6,443100 = -1,214477
ŷ  = 0,25 + 0,191351·0,572571 + 0,038061·1,154701 + (-0,136211)(-1,214477) = 0,568935
```

0,568935 ≥ 0,40, jadi prediksinya hujan. Data aslinya juga hujan. Model lama melewatkan hari ini karena kelembapannya di bawah batas 79,60%.

Spreadsheet, program, dan scikit-learn memberi angka yang sama. Model di web dilatih dari 720 baris, jadi bobot dan skornya sedikit berbeda (0,519400 untuk Q1).

## 5. Seberapa baik modelnya?

| | Diprediksi tidak hujan | Diprediksi hujan |
|---|---|---|
| Aktual tidak hujan | 123 | 15 |
| Aktual hujan | 15 | 27 |

- Akurasi (123 + 27) / 180 = 83,33%. Selalu menebak "tidak hujan" sudah mendapat 76,67%.
- Presisi hujan 27 / (27 + 15) = 64,29%.
- Recall hujan 27 / (27 + 15) = 64,29%.

180 baris tergolong sedikit, jadi satu tebakan mengubah akurasi 0,56 poin. Karena itu model juga diuji pada 80.434 baris yang tidak ikut melatih: akurasi 82,01%, presisi 62,33%, recall 59,87%.

## 6. Batasan

- Presisi lebih rendah daripada model lama (64,29% terhadap 81,25%). Model menangkap lebih banyak hujan, tetapi alarm palsunya juga bertambah.
- Pada uji kronologis (latih sampai 27 September 2015, uji sesudahnya), akurasi hanya sama dengan tebakan "selalu tidak hujan" (76,11%), walau recall hujannya 69,77%.
- ŷ adalah skor garis lurus, bukan peluang. Nilainya bisa di bawah 0 atau di atas 1.
- Data berasal dari Australia. Untuk Indonesia, model perlu dilatih ulang.
