"""
Amba Forecast - Skrip Pelatihan Model Logistic Regression
Tugas Besar Kecerdasan Buatan (Pembelajaran Mesin untuk Pengenalan Pola)
Prediksi Curah Hujan Harian (t+1) menggunakan dataset Rain in Australia (weatherAUS.csv).
"""

import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Pastikan output UTF-8 aman di terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "weatherAUS.csv"
MODEL_OUTPUT_PATH = BASE_DIR / "amba_forecast_model.joblib"

FEATURES = [
    "Rainfall",
    "Humidity3pm",
    "Pressure3pm",
    "Cloud3pm",
    "Temp3pm",
    "WindSpeed3pm",
]
TARGET = "RainTomorrow"
RANDOM_STATE = 42


def print_header(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print(f"  {title}")
    print(line)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset '{DATA_PATH.name}' tidak ditemukan di {BASE_DIR}. "
            "Pastikan file weatherAUS.csv berada di folder root proyek."
        )

    print_header("AMBA FORECAST — TRAINING MODEL LOGISTIC REGRESSION")

    # 1. Load dataset
    df_raw = pd.read_csv(DATA_PATH)
    total_raw = len(df_raw)

    # Simpan kolom konteks opsional (Date, Location) jika tersedia untuk info sampel demo
    meta_cols = [col for col in ["Date", "Location"] if col in df_raw.columns]

    # 2. Pembersihan data: pilih tepat 6 fitur numerik inti + target, lalu dropna()
    df_clean = df_raw[FEATURES + [TARGET]].dropna().copy()
    df_clean[TARGET] = df_clean[TARGET].map({"No": 0, "Yes": 1})
    df_clean = df_clean.dropna(subset=[TARGET]).copy()
    df_clean[TARGET] = df_clean[TARGET].astype(int)

    n_clean = len(df_clean)
    class_counts = df_clean[TARGET].value_counts().sort_index()
    count_no = int(class_counts.get(0, 0))
    count_yes = int(class_counts.get(1, 0))

    print_header("1. RINGKASAN DATASET & DISTRIBUSI KELAS")
    print(f"Total baris awal (weatherAUS.csv) : {total_raw:,}")
    print(f"Total data bersih (setelah dropna): {n_clean:,}")
    print(f"  - Kelas 0 (Tidak Hujan / No)    : {count_no:,} ({count_no / n_clean * 100:.2f}%)")
    print(f"  - Kelas 1 (Hujan / Yes)         : {count_yes:,} ({count_yes / n_clean * 100:.2f}%)")

    # 3. Split data 80% train, 20% test dengan stratify=y
    X = df_clean[FEATURES]
    y = df_clean[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nPembagian Data (80% Train / 20% Test, Stratified):")
    print(f"  - Data Latih (Train)            : {len(X_train):,}")
    print(f"  - Data Uji   (Test)             : {len(X_test):,}")

    # 4. Standardisasi Z-Score
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Pelatihan Model Logistic Regression
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_scaled, y_train)

    # 6. Evaluasi pada Test Set
    y_pred = model.predict(X_test_scaled)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)

    print_header("2. HASIL EVALUASI PADA TEST SET")
    print(f"Accuracy  : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision : {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Recall    : {rec:.4f} ({rec * 100:.2f}%)")
    print(f"F1-Score  : {f1:.4f} ({f1 * 100:.2f}%)")

    print("\nConfusion Matrix (Baris = Aktual, Kolom = Prediksi):")
    print(f"                  Pred Tidak Hujan (0)   Pred Hujan (1)")
    print(f"Aktual Tidak (0)  {cm[0, 0]:>20,}   {cm[0, 1]:>14,}")
    print(f"Aktual Hujan (1)  {cm[1, 0]:>20,}   {cm[1, 1]:>14,}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Tidak Hujan (0)", "Hujan (1)"],
            digits=4,
        )
    )

    # 7. Tabel Parameter Model untuk Laporan
    means = scaler.mean_
    stds = scaler.scale_
    weights = model.coef_[0]
    bias = float(model.intercept_[0])

    print_header("3. TABEL PARAMETER MODEL (UNTUK LAPORAN)")
    print(f"{'No':<4} {'Nama Fitur':<16} {'Mean (μ)':>14} {'Std (σ)':>14} {'Bobot (w)':>14}")
    print("-" * 66)
    for idx, feat in enumerate(FEATURES, start=1):
        print(
            f"{idx:<4} {feat:<16} {means[idx - 1]:>14.6f} "
            f"{stds[idx - 1]:>14.6f} {weights[idx - 1]:>14.6f}"
        )
    print("-" * 66)
    print(f"Intercept / Bias (w0) = {bias:.6f}")

    # 8. Verifikasi Manual 1 Baris Data Uji vs model.predict_proba()
    print_header("4. VERIFIKASI PERHITUNGAN MANUAL (1 BARIS DATA UJI)")
    sample_row_df = X_test.iloc[[0]]
    sample_values = sample_row_df.iloc[0].to_numpy(dtype=float)
    sample_true_label = int(y_test.iloc[0])

    print(
        f"Index Baris Data Uji: {sample_row_df.index[0]} | "
        f"Ground Truth (RainTomorrow): {sample_true_label} "
        f"({'Hujan' if sample_true_label == 1 else 'Tidak Hujan'})\n"
    )
    print(
        f"{'Fitur':<14} {'x':>10} {'μ':>11} {'σ':>10} "
        f"{'x_scaled':>11} {'w':>10} {'w*x_scaled':>12}"
    )
    print("-" * 84)

    z_manual = bias
    contributions = []
    for i, feat in enumerate(FEATURES):
        x_val = float(sample_values[i])
        mu = float(means[i])
        sigma = float(stds[i])
        x_scaled = (x_val - mu) / sigma
        w_i = float(weights[i])
        contrib = w_i * x_scaled
        contributions.append(contrib)
        z_manual += contrib
        print(
            f"{feat:<14} {x_val:>10.2f} {mu:>11.4f} {sigma:>10.4f} "
            f"{x_scaled:>11.6f} {w_i:>10.6f} {contrib:>12.6f}"
        )

    prob_manual = 1.0 / (1.0 + math.exp(-z_manual))
    pred_manual = 1 if prob_manual >= 0.5 else 0

    proba_sklearn = model.predict_proba(scaler.transform(sample_row_df))[0]
    prob_sklearn_rain = float(proba_sklearn[1])
    diff = abs(prob_manual - prob_sklearn_rain)

    print("-" * 84)
    contrib_sum = sum(contributions)
    print(f"Jumlah Kontribusi Fitur (Σ w_i * x_scaled,i) = {contrib_sum:.6f}")
    print(f"Logit (z) = w0 + Σ(w_i * x_scaled,i)         = {bias:.6f} + ({contrib_sum:.6f}) = {z_manual:.6f}")
    print(f"Sigmoid Manual  P(Hujan) = 1 / (1 + e^-z)    = {prob_manual:.10f} ({prob_manual * 100:.4f}%)")
    print(f"Sklearn predict_proba()  P(Hujan)            = {prob_sklearn_rain:.10f} ({prob_sklearn_rain * 100:.4f}%)")
    print(f"Selisih Absolut |Manual - Sklearn|           = {diff:.2e}")
    print(
        f"Keputusan Prediksi (threshold 0.5)           = Kelas {pred_manual} "
        f"({'Hujan' if pred_manual == 1 else 'Tidak Hujan'})"
    )

    # 9. Statistik Fitur untuk Rentang Slider/Input di Streamlit
    feature_stats = {}
    for feat in FEATURES:
        series = df_clean[feat]
        feature_stats[feat] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
        }

    # 10. Ambil 10 Sampel Acak Data Uji (5 Hujan, 5 Tidak Hujan)
    # Filter Cloud3pm <= 8 agar nilai sampel selalu berada dalam skala standar 0–8 okta
    test_combined = X_test.copy()
    test_combined[TARGET] = y_test
    valid_demo_pool = test_combined[test_combined["Cloud3pm"] <= 8]

    rain_samples = valid_demo_pool[valid_demo_pool[TARGET] == 1].sample(
        n=5, random_state=RANDOM_STATE
    )
    no_rain_samples = valid_demo_pool[valid_demo_pool[TARGET] == 0].sample(
        n=5, random_state=RANDOM_STATE
    )
    selected_samples = pd.concat([rain_samples, no_rain_samples])

    sample_tests = []
    for sample_num, (orig_idx, row) in enumerate(selected_samples.iterrows(), start=1):
        gt = int(row[TARGET])
        gt_text = "Hujan (Yes)" if gt == 1 else "Tidak Hujan (No)"
        meta_info = ""
        if meta_cols:
            loc = df_raw.loc[orig_idx, "Location"] if "Location" in meta_cols else ""
            dt = df_raw.loc[orig_idx, "Date"] if "Date" in meta_cols else ""
            meta_info = f" — {loc}, {dt}"

        sample_tests.append(
            {
                "id": sample_num,
                "label": f"Sampel #{sample_num} [{gt_text}]{meta_info}",
                "features": {feat: float(row[feat]) for feat in FEATURES},
                "ground_truth": gt,
                "ground_truth_text": "Hujan" if gt == 1 else "Tidak Hujan",
            }
        )

    # 11. Simpan Artefak Model ke amba_forecast_model.joblib
    artifact = {
        "model": model,
        "scaler": scaler,
        "features": FEATURES,
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_total_clean": int(n_clean),
            "class_distribution": {
                "tidak_hujan": count_no,
                "hujan": count_yes,
            },
        },
        "feature_stats": feature_stats,
        "sample_tests": sample_tests,
    }

    joblib.dump(artifact, MODEL_OUTPUT_PATH)

    print_header("5. PENYIMPANAN MODEL SELESAI")
    print(f"Model berhasil disimpan ke: {MODEL_OUTPUT_PATH}")
    print(f"Jumlah sampel demo uji    : {len(sample_tests)} (5 Hujan, 5 Tidak Hujan)")


if __name__ == "__main__":
    main()
