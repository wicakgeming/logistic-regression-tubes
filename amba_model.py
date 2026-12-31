"""
Amba Forecast - Inti model Regresi Linear Berganda + Ridge (from scratch)
Tugas Besar Kecerdasan Buatan (Pengenalan Pola berbasis Pembelajaran Mesin)

Model:
    z_j   = (x_j - mean_j) / std_j                        (standardisasi z-score)
    y_hat = b0 + b1*z1 + b2*z2 + b3*z3
    kelas = 1 (Hujan) jika y_hat >= ambang, selain itu 0 (Tidak Hujan)

Bobot b diperoleh dengan meminimalkan
    J(b) = (1/n) * Σ(y - y_hat)^2 + λ * Σ(b_j^2)
Turunannya = 0 menghasilkan sistem persamaan linear
    (R + λI) b = c        dan        b0 = rata-rata y
dengan R = matriks korelasi antarfitur dan c = kovarians z dengan y.
Jika λ = 0, model ini sama dengan regresi linear berganda biasa (OLS).

Tidak ada fungsi scikit-learn di berkas ini. Library hanya dipakai di
train_amba_forecast.py sebagai pembanding.
"""

import math

import numpy as np

FEATURES = ["Humidity3pm", "Cloud3pm", "Pressure3pm"]
TARGET = "RainTomorrow"
LAMBDA_GRID = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]
THRESHOLD_GRID = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def zscore_params(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rata-rata dan simpangan baku populasi (dibagi n) tiap kolom fitur."""
    n = X.shape[0]
    mean = X.sum(axis=0) / n
    std = np.sqrt(((X - mean) ** 2).sum(axis=0) / n)
    return mean, std


def normal_equation(X: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Menyusun sistem (R + λI) b = c dari data latih."""
    n, k = X.shape
    mean, std = zscore_params(X)
    Z = (X - mean) / std
    y_mean = y.sum() / n

    R = np.zeros((k, k))
    c = np.zeros(k)
    for i in range(k):
        for j in range(k):
            R[i, j] = (Z[:, i] * Z[:, j]).sum() / n
        c[i] = (Z[:, i] * y).sum() / n

    A = R.copy()
    for i in range(k):
        A[i, i] += lam
    return {"n": n, "mean": mean, "std": std, "y_mean": y_mean, "R": R, "c": c, "A": A}


def gauss_elimination(A: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Menyelesaikan A b = c dengan eliminasi Gauss dan substitusi mundur."""
    k = len(c)
    M = np.hstack([A.astype(float), c.astype(float).reshape(-1, 1)])
    steps = [{"operasi": "Matriks awal", "matriks": M.copy().tolist()}]

    for p in range(k):
        # Pivot parsial: hanya menukar baris bila perlu (tidak terjadi pada matriks R + λI kita)
        best = p + int(np.argmax(np.abs(M[p:, p])))
        if abs(M[best, p]) < 1e-12:
            raise ValueError("Matriks singular: fitur saling bergantung penuh, naikkan λ.")
        if best != p:
            M[[p, best]] = M[[best, p]]
            steps.append({"operasi": f"Tukar B{p + 1} dan B{best + 1}", "matriks": M.copy().tolist()})
        for r in range(p + 1, k):
            m = M[r, p] / M[p, p]
            M[r] = M[r] - m * M[p]
            steps.append(
                {
                    "operasi": f"B{r + 1} = B{r + 1} - ({m:.6f}) x B{p + 1}",
                    "pengali": float(m),
                    "matriks": M.copy().tolist(),
                }
            )

    b = np.zeros(k)
    for i in range(k - 1, -1, -1):
        b[i] = (M[i, k] - sum(M[i, j] * b[j] for j in range(i + 1, k))) / M[i, i]
    return b, steps


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Melatih model dan mengembalikan seluruh angka antara agar bisa ditelusuri."""
    eq = normal_equation(np.asarray(X, float), np.asarray(y, float), lam)
    b, steps = gauss_elimination(eq["A"], eq["c"])
    b0 = eq["y_mean"]
    # Bentuk satuan asli: y_hat = w0 + Σ w_j * x_j
    w = b / eq["std"]
    w0 = b0 - float((w * eq["mean"]).sum())
    return {**eq, "lam": lam, "b": b, "b0": b0, "w": w, "w0": w0, "gauss_steps": steps}


def predict_score(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, float) - model["mean"]) / model["std"]
    return model["b0"] + Z @ model["b"]


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Mengembalikan (TN, FP, FN, TP) dengan Hujan = 1 sebagai kelas positif."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return tn, fp, fn, tp


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion(y_true, y_pred)
    f1_rain = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    f1_dry = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.0
    return {
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1_rain": f1_rain,
        "f1_dry": f1_dry,
        "f1_macro": (f1_rain + f1_dry) / 2,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def regression_metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict:
    y_true, y_hat = np.asarray(y_true, float), np.asarray(y_hat, float)
    n = len(y_true)
    sse = float(((y_true - y_hat) ** 2).sum())
    sst = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "sse": sse,
        "mse": sse / n,
        "rmse": math.sqrt(sse / n),
        "mae": float(np.abs(y_true - y_hat).sum() / n),
        "r2": 1 - sse / sst,
    }


def out_of_fold_scores(X: np.ndarray, y: np.ndarray, folds: np.ndarray, lam: float) -> np.ndarray:
    """
    Skor prediksi 5-fold cross-validation. Rata-rata, simpangan baku, dan bobot
    dihitung ulang di tiap fold hanya dari 4 fold latihnya.
    """
    oof = np.zeros(len(y))
    for f in sorted(set(folds.tolist())):
        val = folds == f
        oof[val] = predict_score(fit_ridge(X[~val], y[~val], lam), X[val])
    return oof


def tune(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict:
    """
    Tahap 1: pilih λ dengan MSE validasi silang terkecil.
    Tahap 2: dengan λ itu, pilih ambang dengan F1 macro validasi silang terbesar.
    """
    lambda_table, scores = [], {}
    for lam in LAMBDA_GRID:
        scores[lam] = out_of_fold_scores(X, y, folds, lam)
        lambda_table.append({"lambda": lam, "cv_mse": float(((y - scores[lam]) ** 2).mean())})
    best_lam = min(lambda_table, key=lambda r: r["cv_mse"])["lambda"]

    threshold_table = []
    for t in THRESHOLD_GRID:
        m = classification_metrics(y, scores[best_lam] >= t)
        threshold_table.append(
            {
                "threshold": t,
                "cv_f1_macro": m["f1_macro"],
                "cv_accuracy": m["accuracy"],
                "cv_precision": m["precision"],
                "cv_recall": m["recall"],
            }
        )
    best_t = max(threshold_table, key=lambda r: r["cv_f1_macro"])["threshold"]
    return {
        "lambda": best_lam,
        "threshold": best_t,
        "lambda_table": lambda_table,
        "threshold_table": threshold_table,
    }
