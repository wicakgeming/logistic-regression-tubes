"""
Amba Forecast - Skrip pelatihan Regresi Linear Berganda + Ridge
Tugas Besar Kecerdasan Buatan (Pengenalan Pola berbasis Pembelajaran Mesin)

    python train_amba_forecast.py

Alur: baca 900 baris -> pilih λ dan ambang (5-fold CV di data latih)
      -> latih di 720 data latih -> uji sekali di 180 data uji
      -> cocokkan dengan scikit-learn -> simpan JSON untuk app.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from amba_model import (
    FEATURES,
    TARGET,
    classification_metrics,
    fit_ridge,
    predict_score,
    regression_metrics,
    tune,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "amba_forecast_900.csv"
SELECTION_PATH = BASE_DIR / "data" / "seleksi_fitur.json"
MODEL_PATH = BASE_DIR / "amba_forecast_model.json"


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["y"] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df


def header(title: str) -> None:
    print(f"\n{'=' * 74}\n  {title}\n{'=' * 74}")


def sklearn_scores(X_fit, y_fit, X_new, lam: float) -> tuple[np.ndarray, Ridge]:
    """Pembanding library. sklearn memakai penalti alpha = n * λ."""
    scaler = StandardScaler().fit(X_fit)
    ridge = Ridge(alpha=len(y_fit) * lam).fit(scaler.transform(X_fit), y_fit)
    return ridge.predict(scaler.transform(X_new)), ridge


def model_to_json(m: dict) -> dict:
    return {
        "n": int(m["n"]),
        "lambda": float(m["lam"]),
        "mean": m["mean"].tolist(),
        "std": m["std"].tolist(),
        "R": m["R"].tolist(),
        "A": m["A"].tolist(),
        "c": m["c"].tolist(),
        "gauss_steps": m["gauss_steps"],
        "b0": float(m["b0"]),
        "b": m["b"].tolist(),
        "w0": float(m["w0"]),
        "w": m["w"].tolist(),
    }


def main() -> None:
    df = load_dataset()
    train, test = df[df["Split"] == "latih"], df[df["Split"] == "uji"]
    X, y = train[FEATURES].to_numpy(float), train["y"].to_numpy(float)
    Xt, yt = test[FEATURES].to_numpy(float), test["y"].to_numpy(float)

    header("1. DATASET")
    print(f"Total {len(df)} baris | latih {len(train)} | uji {len(test)}")
    print(f"Hujan: latih {int(y.sum())} ({y.mean():.2%}) | uji {int(yt.sum())} ({yt.mean():.2%})")

    header("2. MEMILIH λ DAN AMBANG (5-FOLD CV, HANYA DATA LATIH)")
    tuning = tune(X, y, train["Fold"].to_numpy())
    lam, thr = tuning["lambda"], tuning["threshold"]
    for r in tuning["lambda_table"]:
        print(f"  λ = {r['lambda']:<5} MSE CV = {r['cv_mse']:.6f}{'  <- terpilih' if r['lambda'] == lam else ''}")
    print()
    for r in tuning["threshold_table"]:
        print(
            f"  ambang = {r['threshold']:.2f}  F1 macro CV = {r['cv_f1_macro']:.4f}"
            f"  recall = {r['cv_recall']:.4f}{'  <- terpilih' if r['threshold'] == thr else ''}"
        )

    header("3. MODEL AKHIR (720 DATA LATIH)")
    model = fit_ridge(X, y, lam)
    for j, f in enumerate(FEATURES):
        print(f"  {f:<12} mean = {model['mean'][j]:>11.6f}  std = {model['std'][j]:>9.6f}  b = {model['b'][j]:+.8f}")
    print(f"  b0 = {model['b0']:.8f}")
    print("  Satuan asli: y_hat = " + f"{model['w0']:.6f}" + "".join(f" {w:+.8f}*{f}" for w, f in zip(model["w"], FEATURES)))

    header("4. EVALUASI 180 DATA UJI")
    score = predict_score(model, Xt)
    metrics = {**classification_metrics(yt, score >= thr), **regression_metrics(yt, score)}
    baseline = classification_metrics(yt, np.zeros(len(yt)))
    for k in ["accuracy", "precision", "recall", "f1_rain", "f1_macro", "mse", "rmse", "mae", "r2"]:
        print(f"  {k:<10} {metrics[k]:.4f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}")
    print(f"  baseline selalu tidak hujan: akurasi {baseline['accuracy']:.4f}, F1 macro {baseline['f1_macro']:.4f}")

    header("5. COCOKKAN DENGAN SCIKIT-LEARN")
    sk_score, sk = sklearn_scores(X, y, Xt, lam)
    diff_b = float(np.abs(sk.coef_ - model["b"]).max())
    diff_score = float(np.abs(sk_score - score).max())
    print(f"  selisih bobot terbesar = {diff_b:.2e} | selisih skor uji terbesar = {diff_score:.2e}")

    # Subset hitung manual (T1-T12, Q1-Q5)
    order = lambda p: df[df["Manual"].str.startswith(p)].sort_values("Manual", key=lambda s: s.str[1:].astype(int))
    man_tr, man_q = order("T"), order("Q")
    X12, y12 = man_tr[FEATURES].to_numpy(float), man_tr["y"].to_numpy(float)
    XQ, yq = man_q[FEATURES].to_numpy(float), man_q["y"].to_numpy(float)
    m12 = fit_ridge(X12, y12, lam)
    s12, sfull = predict_score(m12, XQ), predict_score(model, XQ)
    sk12, _ = sklearn_scores(X12, y12, XQ, lam)
    header("6. SUBSET HITUNG MANUAL (12 LATIH, 5 UJI)")
    for i, (_, r) in enumerate(man_q.iterrows()):
        print(f"  {r['Manual']} {r['Location']:<14} aktual {int(yq[i])} | manual {s12[i]:.6f} | sklearn {sk12[i]:.6f} | model penuh {sfull[i]:.6f}")
    m12_reg = regression_metrics(yq, s12)
    print(f"  MSE = {m12_reg['mse']:.6f} | RMSE = {m12_reg['rmse']:.6f}")

    keep = ["No", "BarisSumber", "Date", "Location", *FEATURES, "y", "Manual"]
    samples = [
        {
            "label": f"{r['Manual'] + ' - ' if r['Manual'] else ''}{r['Location']}, {r['Date']} [{'Hujan' if r['y'] else 'Tidak hujan'}]",
            "values": {f: float(r[f]) for f in FEATURES},
            "y": int(r["y"]),
        }
        for _, r in pd.concat(
            [man_q, test[(test["Manual"] == "") & (test["y"] == 1)].sample(3, random_state=42),
             test[(test["Manual"] == "") & (test["y"] == 0)].sample(3, random_state=42)]
        ).iterrows()
    ]
    artifact = {
        "model_type": "Regresi Linear Berganda + Ridge",
        "features": FEATURES,
        "threshold": thr,
        "model": model_to_json(model),
        "tuning": tuning,
        "metrics": {**metrics, "n_train": len(train), "n_test": len(test), "baseline": baseline},
        "verification": {"diff_b": diff_b, "diff_score": diff_score, "sklearn_b": sk.coef_.tolist()},
        "feature_selection": json.loads(SELECTION_PATH.read_text(encoding="utf-8")),
        "feature_stats": {f: {k: float(getattr(df[f], k)()) for k in ("min", "max", "median")} for f in FEATURES},
        "manual": {
            "train": json.loads(man_tr[keep].to_json(orient="records")),
            "test": json.loads(man_q[keep].to_json(orient="records")),
            "model": model_to_json(m12),
            "score_subset": s12.tolist(),
            "score_full": sfull.tolist(),
            "metrics": m12_reg,
        },
        "samples": samples,
        "test_scores": {"score": score.tolist(), "y": [int(v) for v in yt]},
    }
    MODEL_PATH.write_text(json.dumps(artifact, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nModel disimpan ke {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
