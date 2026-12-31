"""Jalankan dari folder proyek: python -m pytest"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amba_model import FEATURES, fit_ridge, gauss_elimination, out_of_fold_scores, predict_score  # noqa: E402
from train_amba_forecast import load_dataset, sklearn_scores  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_dataset()


def test_gauss_sama_dengan_numpy():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A, c = rng.normal(size=(3, 3)), rng.normal(size=3)
        assert np.allclose(gauss_elimination(A, c)[0], np.linalg.solve(A, c))


def test_gauss_menolak_matriks_singular():
    with pytest.raises(ValueError):
        gauss_elimination(np.ones((3, 3)), np.ones(3))


@pytest.mark.parametrize("lam", [0.0, 0.01, 0.5])
def test_ridge_sama_dengan_sklearn(df, lam):
    tr, te = df[df["Split"] == "latih"], df[df["Split"] == "uji"]
    X, y, Xt = tr[FEATURES].to_numpy(float), tr["y"].to_numpy(float), te[FEATURES].to_numpy(float)
    ours = predict_score(fit_ridge(X, y, lam), Xt)
    assert np.allclose(ours, sklearn_scores(X, y, Xt, lam)[0], atol=1e-10)


def test_bentuk_satuan_asli_sama(df):
    X, y = df[FEATURES].to_numpy(float), df["y"].to_numpy(float)
    m = fit_ridge(X, y, 0.01)
    assert np.allclose(m["w0"] + X @ m["w"], predict_score(m, X))


def test_dataset(df):
    assert len(df) == 900 and not df.duplicated(["Date", "Location"]).any()
    assert df["Split"].value_counts().to_dict() == {"latih": 720, "uji": 180}
    assert (df.loc[df["Split"] == "uji", "Fold"] == 0).all()
    assert (df.loc[df["Manual"].str.startswith("T"), "Split"] == "latih").all()
    assert (df.loc[df["Manual"].str.startswith("Q"), "Split"] == "uji").all()


def test_cv_tidak_melihat_fold_validasi(df):
    """Mengubah label satu fold tidak boleh mengubah skor fold itu sendiri."""
    tr = df[df["Split"] == "latih"]
    X, y, folds = tr[FEATURES].to_numpy(float), tr["y"].to_numpy(float), tr["Fold"].to_numpy()
    flipped = y.copy()
    flipped[folds == 1] = 1 - flipped[folds == 1]
    a, b = out_of_fold_scores(X, y, folds, 0.01), out_of_fold_scores(X, flipped, folds, 0.01)
    assert np.allclose(a[folds == 1], b[folds == 1])
    assert not np.allclose(a[folds != 1], b[folds != 1])


def test_json_sesuai_kode(df):
    art = json.loads((ROOT / "amba_forecast_model.json").read_text(encoding="utf-8"))
    tr = df[df["Split"] == "latih"]
    m = fit_ridge(tr[FEATURES].to_numpy(float), tr["y"].to_numpy(float), art["model"]["lambda"])
    assert np.allclose(m["b"], art["model"]["b"]) and np.isclose(m["b0"], art["model"]["b0"])


def test_aplikasi_berjalan():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for i, wanted in [(1, "Berpotensi hujan"), (3, "Tidak hujan")]:
        at.selectbox(key="sample").select_index(i).run()
        assert not at.exception
        assert wanted in " ".join(e.value for e in [*at.info, *at.success])
