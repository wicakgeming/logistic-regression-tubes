"""
Amba Forecast - Membuat dataset 900 baris dari weatherAUS.csv (Kaggle)

Cukup dijalankan sekali. Hasilnya sudah disertakan di folder data/, jadi
train_amba_forecast.py dan app.py tidak memerlukan berkas Kaggle yang besar.

    python buat_dataset.py --data weatherAUS.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from amba_model import FEATURES, TARGET, normal_equation

BASE_DIR = Path(__file__).resolve().parent
OUT_CSV = BASE_DIR / "data" / "amba_forecast_900.csv"
OUT_SELECTION = BASE_DIR / "data" / "seleksi_fitur.json"

CANDIDATES = ["Humidity3pm", "Cloud3pm", "Pressure3pm", "Rainfall", "Temp3pm", "WindSpeed3pm"]
N_SAMPLE = 900
TEST_SIZE = 0.2
N_FOLDS = 5
SEED = 42
N_DRAWS = 20000
# 5 data uji contoh (BarisSumber): 2 hujan tertangkap, 1 hujan terlewat, 1 kering, 1 kasus batas
MANUAL_TEST_ROWS = {"Q1": 33757, "Q2": 10622, "Q3": 13814, "Q4": 22117, "Q5": 70087}


def pick_manual_subset(df: pd.DataFrame) -> pd.Series:
    """
    12 data latih untuk hitung manual (9 tidak hujan, 3 hujan, mirip 76:24).
    Dari N_DRAWS kombinasi acak data latih, diambil satu kombinasi yang matriks
    korelasi R dan vektor kovarians c-nya paling mirip dengan 720 data latih,
    supaya contoh hitung manual menggambarkan pola model penuh.
    Data uji tidak ikut dilihat.
    """
    train = df[df["Split"] == "latih"]
    X, y = train[FEATURES].to_numpy(float), train["y"].to_numpy(float)
    full = normal_equation(X, y, 0.0)
    dry, rain = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    rng = np.random.default_rng(SEED)
    best, best_gap = None, np.inf
    for _ in range(N_DRAWS):
        pick = np.concatenate([rng.choice(dry, 9, replace=False), rng.choice(rain, 3, replace=False)])
        if (X[pick].std(axis=0) == 0).any():
            continue
        eq = normal_equation(X[pick], y[pick], 0.0)
        gap = ((eq["R"] - full["R"]) ** 2).sum() + ((eq["c"] - full["c"]) ** 2).sum()
        if gap < best_gap:
            best, best_gap = pick, gap
    ordered = sorted(best, key=lambda i: (y[i], X[i, 0]))
    label = pd.Series("", index=df.index)
    for num, i in enumerate(ordered, start=1):
        label[train.index[i]] = f"T{num}"
    for q, row_number in MANUAL_TEST_ROWS.items():
        label[df.index[df["BarisSumber"] == row_number]] = q
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE_DIR / "weatherAUS.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    clean = raw.dropna(subset=CANDIDATES + [TARGET]).copy()
    clean["y"] = clean[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    clean["BarisSumber"] = clean.index + 2  # nomor baris bila CSV dibuka di Excel

    sample, _ = train_test_split(clean, train_size=N_SAMPLE, random_state=SEED, stratify=clean["y"])
    train, test = train_test_split(sample, test_size=TEST_SIZE, random_state=SEED, stratify=sample["y"])

    sample = sample.copy()
    sample["Split"] = "latih"
    sample.loc[test.index, "Split"] = "uji"
    sample["Fold"] = 0
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, val) in enumerate(skf.split(train, train["y"]), start=1):
        sample.loc[train.index[val], "Fold"] = f

    sample = sample.sort_values(["Split", "BarisSumber"])
    sample["Manual"] = pick_manual_subset(sample)
    sample.insert(0, "No", range(1, len(sample) + 1))

    OUT_CSV.parent.mkdir(exist_ok=True)
    cols = ["No", "BarisSumber", "Date", "Location"] + CANDIDATES + [TARGET, "Split", "Fold", "Manual"]
    sample[cols].to_csv(OUT_CSV, index=False)

    # Peringkat fitur dihitung tanpa 180 data uji supaya data uji tidak ikut memilih fitur.
    without_test = clean.drop(index=test.index)
    ranking = [
        {
            "feature": f,
            "r": float(without_test[f].corr(without_test["y"])),
            "skew": float(without_test[f].skew()),
            "selected": f in FEATURES,
        }
        for f in CANDIDATES
    ]
    ranking.sort(key=lambda r: abs(r["r"]), reverse=True)
    OUT_SELECTION.write_text(
        json.dumps(
            {
                "n_raw": len(raw),
                "n_clean": len(clean),
                "n_ranking": len(without_test),
                "n_sample": len(sample),
                "seed": SEED,
                "ranking": ranking,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Baris mentah {len(raw):,} -> bersih {len(clean):,} -> sampel {len(sample):,}")
    print(sample.groupby("Split")["y"].agg(["count", "sum", "mean"]))
    for r in ranking:
        print(f"  {r['feature']:<13} r = {r['r']:+.4f}{'  <- dipakai' if r['selected'] else ''}")


if __name__ == "__main__":
    main()
