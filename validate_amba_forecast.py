"""
Amba Forecast - Validasi tambahan untuk laporan

    python validate_amba_forecast.py                        # memakai 900 baris saja
    python validate_amba_forecast.py --data weatherAUS.csv  # + uji pada baris di luar 900

Isi: (1) pembanding model, (2) 10 random seed, (3) uji kronologis,
     (4) kombinasi 3 fitur lain, (5) uji pada puluhan ribu baris yang tidak dipakai.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from amba_model import FEATURES, TARGET, classification_metrics, fit_ridge, out_of_fold_scores, predict_score, regression_metrics, tune
from train_amba_forecast import BASE_DIR, load_dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OLD_FEATURE = ["Humidity3pm"]
CANDIDATES = ["Humidity3pm", "Cloud3pm", "Pressure3pm", "Rainfall", "Temp3pm", "WindSpeed3pm"]


def make_folds(y: np.ndarray, seed: int) -> np.ndarray:
    folds = np.zeros(len(y), int)
    for f, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y), 1):
        folds[val] = f
    return folds


def compare(train: pd.DataFrame, test: pd.DataFrame, folds: np.ndarray) -> dict:
    """Baseline, model lama, OLS berganda, dan model akhir pada pembagian data yang sama."""
    y, yt = train["y"].to_numpy(float), test["y"].to_numpy(float)

    def evaluate(features, lam, thr):
        m = fit_ridge(train[features].to_numpy(float), y, lam)
        s = predict_score(m, test[features].to_numpy(float))
        return {**classification_metrics(yt, s >= thr), **regression_metrics(yt, s), "lambda": lam, "threshold": thr}

    t = tune(train[FEATURES].to_numpy(float), y, folds)
    return {
        "baseline": {**classification_metrics(yt, np.zeros(len(yt))), **regression_metrics(yt, np.full(len(yt), y.mean()))},
        "lama_1_fitur": evaluate(OLD_FEATURE, 0.0, 0.5),
        "ols_3_fitur": evaluate(FEATURES, 0.0, 0.5),
        "akhir": evaluate(FEATURES, t["lambda"], t["threshold"]),
    }


def show(name: str, res: dict) -> None:
    print(f"\n{name}")
    for k, m in res.items():
        print(f"  {k:<13} akurasi {m['accuracy']:.4f}  presisi {m['precision']:.4f}  recall {m['recall']:.4f}  F1 macro {m['f1_macro']:.4f}  RMSE {m['rmse']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args()
    df = load_dataset()
    train, test = df[df["Split"] == "latih"], df[df["Split"] == "uji"]
    out = {}

    out["utama"] = compare(train, test, train["Fold"].to_numpy())
    show("1. Uji utama (180 data uji)", out["utama"])

    runs = []
    for seed in range(42, 52):
        a, b = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["y"])
        runs.append(compare(a, b, make_folds(a["y"].to_numpy(), seed)))
    out["seed"] = {
        k: {m: {"mean": float(np.mean([r[k][m] for r in runs])), "std": float(np.std([r[k][m] for r in runs]))}
            for m in ["accuracy", "precision", "recall", "f1_macro", "rmse"]}
        for k in runs[0]
    }
    out["seed_pilihan"] = [{"lambda": r["akhir"]["lambda"], "threshold": r["akhir"]["threshold"]} for r in runs]
    print("\n2. Sepuluh random seed (rata-rata ± simpangan baku)")
    for k, m in out["seed"].items():
        print(f"  {k:<13}" + "".join(f" {n} {v['mean']:.4f}±{v['std']:.4f}" for n, v in m.items()))
    print("  λ/ambang terpilih:", [(r["lambda"], r["threshold"]) for r in out["seed_pilihan"]])

    chrono = df.sort_values(["Date", "BarisSumber"])
    a, b = chrono.iloc[:720], chrono.iloc[720:]
    out["kronologis"] = compare(a, b, make_folds(a["y"].to_numpy(), 42))
    out["kronologis_tanggal"] = {"latih_akhir": a["Date"].max(), "uji_awal": b["Date"].min()}
    show(f"3. Uji kronologis (latih sampai {a['Date'].max()}, uji mulai {b['Date'].min()})", out["kronologis"])

    y, folds = train["y"].to_numpy(float), train["Fold"].to_numpy()
    combos = []
    for size in (1, 2, 3):
        for c in itertools.combinations(CANDIDATES, size):
            oof = out_of_fold_scores(train[list(c)].to_numpy(float), y, folds, 0.01)
            combos.append({"fitur": list(c), "cv_mse": float(((y - oof) ** 2).mean())})
    combos.sort(key=lambda r: r["cv_mse"])
    out["kombinasi_fitur"] = combos
    print("\n4. MSE CV kombinasi fitur di data latih (λ = 0,01)")
    for i, r in enumerate(combos):
        if i < 6 or r["fitur"] in (FEATURES, OLD_FEATURE):
            print(f"  #{i + 1:<3}{r['cv_mse']:.6f}  {' + '.join(r['fitur'])}")

    if args.data:
        raw = pd.read_csv(args.data)
        rest = raw.dropna(subset=CANDIDATES + [TARGET]).copy()
        rest["y"] = (rest[TARGET] == "Yes").astype(int)
        rest = rest[~(rest.index + 2).isin(df["BarisSumber"])]
        out["luar_sampel_n"] = len(rest)
        out["luar_sampel"] = compare(train, rest, folds)
        show(f"5. Uji pada {len(rest):,} baris di luar 900 (model tetap dilatih dari 720 baris)", out["luar_sampel"])

    (BASE_DIR / "data" / "hasil_validasi.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
