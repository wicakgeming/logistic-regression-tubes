"""
Amba Forecast - Skrip Pelatihan Model Regresi Linear Sederhana (OLS)
Tugas Besar Kecerdasan Buatan (Pembelajaran Mesin untuk Pengenalan Pola)
Prediksi Status Hujan Harian (t+1) menggunakan rumus klasik y = a + b*x
dengan fitur utama Humidity3pm dari dataset Rain in Australia (weatherAUS.csv).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Pastikan output UTF-8 aman di terminal Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "weatherAUS.csv"
MODEL_OUTPUT_PATH = BASE_DIR / "amba_forecast_linear_model.json"

CORE_FEATURES = [
    "Rainfall",
    "Humidity3pm",
    "Pressure3pm",
    "Cloud3pm",
    "Temp3pm",
    "WindSpeed3pm",
]
SELECTED_FEATURE = "Humidity3pm"
TARGET = "RainTomorrow"
THRESHOLD = 0.5
RANDOM_STATE = 42


def print_header(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print(f"  {title}")
    print(line)


def compute_ols_manual(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Menghitung parameter Regresi Linear Sederhana y = a + b*x
    menggunakan rumus klasik Ordinary Least Squares (OLS):
        b = (n * Σ(xy) - (Σx)(Σy)) / (n * Σ(x^2) - (Σx)^2)
        a = y_bar - b * x_bar
    """
    n = int(len(x))
    sum_x = float(np.sum(x))
    sum_y = float(np.sum(y))
    sum_xy = float(np.sum(x * y))
    sum_x2 = float(np.sum(x ** 2))
    sum_y2 = float(np.sum(y ** 2))

    mean_x = sum_x / n
    mean_y = sum_y / n

    numerator_b = n * sum_xy - sum_x * sum_y
    denominator_b = n * sum_x2 - (sum_x ** 2)
    b = numerator_b / denominator_b
    a = mean_y - b * mean_x

    # Korelasi Pearson r pada data latih
    denom_r = math.sqrt((n * sum_x2 - sum_x ** 2) * (n * sum_y2 - sum_y ** 2))
    r_train = numerator_b / denom_r if denom_r > 0 else 0.0

    # Nilai x batas keputusan (ketika y_hat = 0.5)
    threshold_x = (THRESHOLD - a) / b

    return {
        "n": n,
        "sum_x": sum_x,
        "sum_y": sum_y,
        "sum_xy": sum_xy,
        "sum_x2": sum_x2,
        "sum_y2": sum_y2,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "numerator_b": numerator_b,
        "denominator_b": denominator_b,
        "a": float(a),
        "b": float(b),
        "r_train": float(r_train),
        "r2_train": float(r_train ** 2),
        "threshold_y": float(THRESHOLD),
        "threshold_x": float(threshold_x),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih model Regresi Linear Sederhana (y = a + b*x) untuk Amba Forecast."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path ke file weatherAUS.csv (default: ./weatherAUS.csv)",
    )
    args = parser.parse_args()
    data_path: Path = args.data.resolve()

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset '{data_path.name}' tidak ditemukan di {data_path.parent}. "
            "Pastikan file weatherAUS.csv berada di folder root proyek atau berikan flag --data."
        )

    print_header("AMBA FORECAST — TRAINING MODEL REGRESI LINEAR SEDERHANA (y = a + bx)")

    # 1. Load dataset
    df_raw = pd.read_csv(data_path)
    total_raw = len(df_raw)
    meta_cols = [col for col in ["Date", "Location"] if col in df_raw.columns]

    # 2. Pembersihan data identik dengan versi Logistic Regression (6 fitur inti + target, dropna)
    #    agar perbandingan antar model benar-benar adil (apple-to-apple).
    df_clean = df_raw[CORE_FEATURES + [TARGET]].dropna().copy()
    df_clean[TARGET] = df_clean[TARGET].map({"No": 0, "Yes": 1})
    df_clean = df_clean.dropna(subset=[TARGET]).copy()
    df_clean[TARGET] = df_clean[TARGET].astype(int)

    n_clean = len(df_clean)
    class_counts = df_clean[TARGET].value_counts().sort_index()
    count_no = int(class_counts.get(0, 0))
    count_yes = int(class_counts.get(1, 0))

    print_header("1. RINGKASAN DATASET & PEMILIHAN FITUR TUNGGAL (x)")
    print(f"Total baris awal (weatherAUS.csv) : {total_raw:,}")
    print(f"Total data bersih (setelah dropna): {n_clean:,}")
    print(f"  - Kelas 0 (Tidak Hujan / No)    : {count_no:,} ({count_no / n_clean * 100:.2f}%)")
    print(f"  - Kelas 1 (Hujan / Yes)         : {count_yes:,} ({count_yes / n_clean * 100:.2f}%)")

    # Hitung korelasi Pearson untuk keenam fitur guna justifikasi pemilihan Humidity3pm
    feature_correlations = []
    for feat in CORE_FEATURES:
        r_val = float(df_clean[feat].corr(df_clean[TARGET]))
        feature_correlations.append(
            {
                "feature": feat,
                "r": r_val,
                "abs_r": abs(r_val),
                "r2": float(r_val ** 2),
                "selected": feat == SELECTED_FEATURE,
            }
        )
    feature_correlations.sort(key=lambda item: item["abs_r"], reverse=True)

    print("\nKorelasi Pearson (r) Tiap Fitur terhadap RainTomorrow:")
    print(f"{'Fitur':<16} {'Korelasi (r)':>14} {'r^2':>10}  {'Status'}")
    print("-" * 56)
    for item in feature_correlations:
        tag = "<- TERPILIH (Tertinggi)" if item["selected"] else ""
        print(f"{item['feature']:<16} {item['r']:>+14.6f} {item['r2']:>10.4f}  {tag}")

    # 3. Split data 80% train, 20% test (stratified, random_state=42 — sama persis)
    X_all = df_clean[[SELECTED_FEATURE]]
    y_all = df_clean[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    print("\nPembagian Data (80% Train / 20% Test, Stratified):")
    print(f"  - Data Latih (Train)            : {len(X_train):,}")
    print(f"  - Data Uji   (Test)             : {len(X_test):,}")

    # 4. Pelatihan Regresi Linear Sederhana dengan rumus manual OLS
    x_train_arr = X_train[SELECTED_FEATURE].to_numpy(dtype=float)
    y_train_arr = y_train.to_numpy(dtype=float)
    ols = compute_ols_manual(x_train_arr, y_train_arr)

    a = ols["a"]
    b = ols["b"]

    # Verifikasi dengan scikit-learn LinearRegression
    sk_model = LinearRegression()
    sk_model.fit(X_train, y_train)
    sk_a = float(sk_model.intercept_)
    sk_b = float(sk_model.coef_[0])
    diff_a = abs(a - sk_a)
    diff_b = abs(b - sk_b)

    print_header("2. PARAMETER MODEL REGRESI LINEAR SEDERHANA (y = a + b*x)")
    print(f"Fitur Independen (x)       : {SELECTED_FEATURE} (%)")
    print(f"Variabel Target (y)        : {TARGET} (0 = Tidak Hujan, 1 = Hujan)")
    print(f"Jumlah Data Latih (n)      : {ols['n']:,}")
    print(f"Σx                         : {ols['sum_x']:,.2f}")
    print(f"Σy                         : {ols['sum_y']:,.2f}")
    print(f"Σ(xy)                      : {ols['sum_xy']:,.2f}")
    print(f"Σ(x^2)                     : {ols['sum_x2']:,.2f}")
    print(f"Rata-rata x (x̄)            : {ols['mean_x']:.6f}")
    print(f"Rata-rata y (ȳ)            : {ols['mean_y']:.6f}")
    print("-" * 66)
    print(f"Slope     (b) [Manual OLS] : {b:.8f}")
    print(f"Slope     (b) [Sklearn]    : {sk_b:.8f} (selisih: {diff_b:.2e})")
    print(f"Intercept (a) [Manual OLS] : {a:.8f}")
    print(f"Intercept (a) [Sklearn]    : {sk_a:.8f} (selisih: {diff_a:.2e})")
    print("-" * 66)
    print(f"Persamaan Regresi          : y_hat = ({a:.6f}) + ({b:.6f}) * Humidity3pm")
    print(f"Batas Keputusan (y_hat=0.5): Humidity3pm >= {ols['threshold_x']:.2f}% -> Hujan (1)")

    # 5. Evaluasi pada Test Set (Metrik Regresi + Metrik Klasifikasi Threshold 0.5)
    x_test_arr = X_test[SELECTED_FEATURE].to_numpy(dtype=float)
    y_test_arr = y_test.to_numpy(dtype=float)

    y_hat_test = a + b * x_test_arr
    y_pred_class = (y_hat_test >= THRESHOLD).astype(int)

    r2 = float(r2_score(y_test_arr, y_hat_test))
    mse = float(mean_squared_error(y_test_arr, y_hat_test))
    rmse = float(math.sqrt(mse))
    mae = float(mean_absolute_error(y_test_arr, y_hat_test))

    acc = float(accuracy_score(y_test, y_pred_class))
    prec = float(precision_score(y_test, y_pred_class, zero_division=0))
    rec = float(recall_score(y_test, y_pred_class, zero_division=0))
    f1 = float(f1_score(y_test, y_pred_class, zero_division=0))
    cm = confusion_matrix(y_test, y_pred_class)

    print_header("3. HASIL EVALUASI PADA TEST SET")
    print("[Metrik Regresi Linear]")
    print(f"  R-Squared (R²) : {r2:.4f} ({r2 * 100:.2f}%)")
    print(f"  MSE            : {mse:.4f}")
    print(f"  RMSE           : {rmse:.4f}")
    print(f"  MAE            : {mae:.4f}")

    print("\n[Metrik Klasifikasi (Threshold y_hat >= 0.5)]")
    print(f"  Accuracy       : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  Precision      : {prec:.4f} ({prec * 100:.2f}%)")
    print(f"  Recall         : {rec:.4f} ({rec * 100:.2f}%)")
    print(f"  F1-Score       : {f1:.4f} ({f1 * 100:.2f}%)")

    print("\nConfusion Matrix (Baris = Aktual, Kolom = Prediksi):")
    print("                  Pred Tidak Hujan (0)   Pred Hujan (1)")
    print(f"Aktual Tidak (0)  {cm[0, 0]:>20,}   {cm[0, 1]:>14,}")
    print(f"Aktual Hujan (1)  {cm[1, 0]:>20,}   {cm[1, 1]:>14,}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred_class,
            target_names=["Tidak Hujan (0)", "Hujan (1)"],
            digits=4,
        )
    )

    # 6. Verifikasi Manual 1 Baris Data Uji vs sklearn.predict()
    print_header("4. VERIFIKASI PERHITUNGAN MANUAL (1 BARIS DATA UJI)")
    sample_row_df = X_test.iloc[[0]]
    sample_x = float(sample_row_df.iloc[0, 0])
    sample_true = int(y_test.iloc[0])

    y_hat_manual = a + b * sample_x
    y_hat_sklearn = float(sk_model.predict(sample_row_df)[0])
    pred_manual = 1 if y_hat_manual >= THRESHOLD else 0

    print(f"Index Baris Data Uji      : {sample_row_df.index[0]}")
    print(f"Humidity3pm (x)           : {sample_x:.2f}%")
    print(f"Ground Truth              : {sample_true} ({'Hujan' if sample_true == 1 else 'Tidak Hujan'})")
    print(f"Manual: y_hat = a + b*x   : ({a:.6f}) + ({b:.6f} * {sample_x:.2f}) = {y_hat_manual:.10f}")
    print(f"Sklearn predict()         : {y_hat_sklearn:.10f}")
    print(f"Selisih Absolut           : {abs(y_hat_manual - y_hat_sklearn):.2e}")
    print(f"Keputusan (threshold 0.5) : Kelas {pred_manual} ({'Hujan' if pred_manual == 1 else 'Tidak Hujan'})")

    # 7. Statistik Fitur untuk Rentang Slider di Streamlit
    series = df_clean[SELECTED_FEATURE]
    feature_stats = {
        "min": float(series.min()),
        "max": float(series.max()),
        "median": float(series.median()),
        "mean": float(series.mean()),
        "std": float(series.std(ddof=0)),
    }

    # 8. Ringkasan Empiris per Bin Humidity3pm (0-10%, 10-20%, ..., 90-100%) untuk grafik garis regresi
    bin_edges = list(range(0, 101, 10))
    test_df_plot = pd.DataFrame({"x": x_test_arr, "y": y_test_arr})
    test_df_plot["bin"] = pd.cut(
        test_df_plot["x"],
        bins=bin_edges,
        include_lowest=True,
        right=True,
    )
    bin_summary = []
    for interval, group in test_df_plot.groupby("bin", observed=False):
        if len(group) == 0:
            continue
        bin_summary.append(
            {
                "label": f"{int(interval.left)}–{int(interval.right)}%",
                "center": float((interval.left + interval.right) / 2.0),
                "rain_rate": float(group["y"].mean()),
                "count": int(len(group)),
            }
        )

    # Ambil 250 sampel acak dari data uji untuk titik scatter ringan di grafik
    rng = np.random.default_rng(RANDOM_STATE)
    scatter_idx = rng.choice(len(x_test_arr), size=min(250, len(x_test_arr)), replace=False)
    scatter_sample = {
        "x": [float(x_test_arr[i]) for i in scatter_idx],
        "y": [int(y_test_arr[i]) for i in scatter_idx],
    }

    # 9. Ambil 10 Sampel Acak Data Uji (5 Hujan, 5 Tidak Hujan) untuk Demo Cepat
    test_combined = X_test.copy()
    test_combined[TARGET] = y_test
    rain_samples = test_combined[test_combined[TARGET] == 1].sample(n=5, random_state=RANDOM_STATE)
    no_rain_samples = test_combined[test_combined[TARGET] == 0].sample(n=5, random_state=RANDOM_STATE)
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
                "humidity3pm": float(row[SELECTED_FEATURE]),
                "ground_truth": gt,
                "ground_truth_text": "Hujan" if gt == 1 else "Tidak Hujan",
            }
        )

    # 10. Simpan Artefak Model ke JSON (100% aman lintas versi Python/NumPy/Scikit-Learn)
    artifact = {
        "model_type": "Simple Linear Regression (OLS)",
        "formula": "y_hat = a + b * x",
        "feature": SELECTED_FEATURE,
        "target": TARGET,
        "ols": ols,
        "sklearn_verification": {
            "a_sklearn": sk_a,
            "b_sklearn": sk_b,
            "diff_a": float(diff_a),
            "diff_b": float(diff_b),
        },
        "feature_correlations": feature_correlations,
        "metrics": {
            "r2": r2,
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_total_clean": int(n_clean),
            "n_raw": int(total_raw),
            "class_distribution": {
                "tidak_hujan": count_no,
                "hujan": count_yes,
            },
        },
        "feature_stats": feature_stats,
        "bin_summary": bin_summary,
        "scatter_sample": scatter_sample,
        "sample_tests": sample_tests,
    }

    MODEL_OUTPUT_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    print_header("5. PENYIMPANAN MODEL SELESAI")
    print(f"Artefak model berhasil disimpan ke : {MODEL_OUTPUT_PATH}")
    print(f"Jumlah sampel demo uji             : {len(sample_tests)} (5 Hujan, 5 Tidak Hujan)")


if __name__ == "__main__":
    main()
