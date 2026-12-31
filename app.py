"""
Amba Forecast - Aplikasi web prediksi hujan besok (t+1)
Regresi Linear Berganda + Ridge, dihitung from scratch (amba_model.py)
Tugas Besar Kecerdasan Buatan (Pengenalan Pola berbasis Pembelajaran Mesin)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Amba Forecast - Prediksi Hujan Besok", page_icon="🌦️", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "amba_forecast_model.json"
VALIDATION_PATH = BASE_DIR / "data" / "hasil_validasi.json"

LABEL = {"Humidity3pm": "Kelembapan jam 3 sore", "Cloud3pm": "Tutupan awan jam 3 sore", "Pressure3pm": "Tekanan udara jam 3 sore"}
UNIT = {"Humidity3pm": "%", "Cloud3pm": "okta", "Pressure3pm": "hPa"}
STEP = {"Humidity3pm": 1.0, "Cloud3pm": 1.0, "Pressure3pm": 0.1}
DECIMALS = {"Humidity3pm": 0, "Cloud3pm": 0, "Pressure3pm": 1}
BLUE, ORANGE, INK, MUTED, GRID = "#2a6cb5", "#d9601a", "#1f2937", "#6b7280", "#e5e7eb"


def num(x: float, d: int = 4) -> str:
    """Angka dengan koma desimal, sama seperti di laporan dan spreadsheet."""
    s = f"{x:,.{d}f}"
    s = s.replace(",", "#").replace(".", ",").replace("#", ".")
    return s.replace("-", "−")


def tex(x: float, d: int = 4) -> str:
    return num(x, d).replace(",", "{,}").replace(".", "{.}").replace("−", "-")


def tex_par(x: float, d: int = 4) -> str:
    return f"({tex(x, d)})" if x < 0 else tex(x, d)


def stretch() -> dict:
    major, minor = (int(p) for p in st.__version__.split(".")[:2])
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


@st.cache_data
def load_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_axis(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9ca3af")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_contributions(features: list, contrib: np.ndarray, b0: float, y_hat: float, thr: float) -> plt.Figure:
    """Dari rata-rata (b0) menuju skor akhir: sumbangan b_j · z_j tiap fitur."""
    fig, ax = plt.subplots(figsize=(8.6, 3.0), dpi=130)
    names = ["Rata-rata (b₀)"] + [LABEL[f] for f in features] + ["Skor ŷ"]
    start = b0
    ax.barh(0, b0, color="#9ca3af", height=0.55)
    ends = [b0]
    for i, c in enumerate(contrib, start=1):
        ax.barh(i, c, left=start, color=BLUE if c >= 0 else ORANGE, height=0.55)
        start += c
        ends.append(start)
    ax.barh(4, y_hat, color=INK, height=0.55)
    texts = [num(b0, 3)] + [("+" if c >= 0 else "") + num(c, 3) for c in contrib] + [num(y_hat, 3)]
    lefts = [0, b0] + ends[1:-1] + [0]
    rights = [b0] + ends[1:] + [y_hat]
    for i, t in enumerate(texts):
        ax.text(max(lefts[i], rights[i], 0) + 0.012, i, t, va="center", fontsize=9, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=5)
    ax.axvline(thr, color=INK, lw=1, ls="--")
    ax.text(thr, -0.62, f"ambang {num(thr, 2)}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axvline(0, color="#9ca3af", lw=1)
    ax.set_yticks(range(5), names, fontsize=9)
    ax.invert_yaxis()
    clean_axis(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: num(v, 1))
    lo, hi = min(0, *ends, y_hat), max(thr, *ends, y_hat)
    ax.set_xlim(lo - 0.05, hi + 0.12)
    fig.tight_layout()
    return fig


def plot_threshold(table: list, best: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=130)
    x = [r["threshold"] for r in table]
    ax.plot(x, [r["cv_f1_macro"] for r in table], color=BLUE, lw=2, marker="o", ms=5)
    ax.plot(x, [r["cv_recall"] for r in table], color=ORANGE, lw=2, marker="o", ms=5)
    ax.text(x[-1] + 0.008, table[-1]["cv_f1_macro"], "F1 macro", color=INK, fontsize=9, va="center")
    ax.text(x[-1] + 0.008, table[-1]["cv_recall"], "Recall hujan", color=INK, fontsize=9, va="center")
    ax.axvline(best, color=INK, lw=1, ls="--")
    ax.text(best + 0.006, 0.12, f"terpilih {num(best, 2)}", fontsize=9, color=INK)
    ax.set_xlim(0.18, 0.72)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6], ["0,2", "0,3", "0,4", "0,5", "0,6"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,50", "0,75", "1"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Ambang keputusan", fontsize=9, color=MUTED)
    clean_axis(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    return fig


def plot_confusion(cm: list) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=130)
    arr = np.array(cm)
    ax.imshow(arr, cmap="Blues", vmin=0, vmax=arr.max() * 1.15)
    tags = [["benar", "alarm palsu"], ["hujan terlewat", "benar"]]
    for i in range(2):
        for j in range(2):
            color = "white" if arr[i, j] > arr.max() * 0.55 else INK
            ax.text(j, i, f"{arr[i, j]}\n{tags[i][j]}", ha="center", va="center", color=color, fontsize=11)
    ax.set_xticks([0, 1], ["Prediksi\ntidak hujan", "Prediksi\nhujan"], fontsize=9)
    ax.set_yticks([0, 1], ["Aktual\ntidak hujan", "Aktual\nhujan"], fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    return fig


def show(fig: plt.Figure) -> None:
    st.pyplot(fig)
    plt.close(fig)


def matrix_tex(rows: list, d: int = 6) -> str:
    body = r" \\ ".join(" & ".join(tex(v, d) for v in r[:3]) + " & " + tex(r[3], d) for r in rows)
    return r"\left[\begin{array}{rrr|r}" + body + r"\end{array}\right]"


def gauss_section(m: dict) -> None:
    """Menampilkan matriks awal, tiap operasi baris, dan substitusi mundur."""
    steps = m["gauss_steps"]
    st.markdown("**Matriks awal [R + λI | c]**")
    st.latex(matrix_tex(steps[0]["matriks"]))
    targets = [(2, 1), (3, 1), (3, 2)]
    for s, (r, p) in zip(steps[1:], targets):
        st.markdown(f"Baris {r} dikurangi **{num(s['pengali'], 6)}** × baris {p}")
        st.latex(matrix_tex(s["matriks"]))
    M, b = steps[-1]["matriks"], m["b"]
    st.markdown("**Substitusi mundur**")
    st.latex(rf"b_3 = \frac{{{tex(M[2][3], 6)}}}{{{tex(M[2][2], 6)}}} = {tex(b[2], 6)}")
    st.latex(rf"b_2 = \frac{{{tex(M[1][3], 6)} - {tex_par(M[1][2], 6)} \times {tex_par(b[2], 6)}}}{{{tex(M[1][1], 6)}}} = {tex(b[1], 6)}")
    st.latex(
        rf"b_1 = \frac{{{tex(M[0][3], 6)} - {tex_par(M[0][1], 6)} \times {tex_par(b[1], 6)} - {tex_par(M[0][2], 6)} \times {tex_par(b[2], 6)}}}"
        rf"{{{tex(M[0][0], 6)}}} = {tex(b[0], 6)}"
    )
    st.latex(rf"b_0 = \bar{{y}} = {tex(m['b0'], 6)}")


def main() -> None:
    st.title("Amba Forecast")
    st.caption(
        "Pengenalan pola hari hujan dan tidak hujan dengan regresi linear berganda + Ridge. "
        "Masukkan cuaca jam 3 sore hari ini, aplikasi memperkirakan apakah besok hujan."
    )
    if not MODEL_PATH.exists():
        st.error("File model belum ada. Jalankan `python train_amba_forecast.py` lebih dulu.")
        st.stop()

    art = load_json(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    val = load_json(str(VALIDATION_PATH), VALIDATION_PATH.stat().st_mtime) if VALIDATION_PATH.exists() else None
    feats, model, thr, stats = art["features"], art["model"], art["threshold"], art["feature_stats"]
    mean, std, b = (np.array(model[k]) for k in ("mean", "std", "b"))
    b0 = model["b0"]
    samples = {s["label"]: s for s in art["samples"]}

    def median(f: str) -> float:
        return round(stats[f]["median"], DECIMALS[f])

    for f in feats:
        st.session_state.setdefault(f"in_{f}", median(f))

    def load_sample() -> None:
        s = samples.get(st.session_state["sample"])
        if s:
            for f in feats:
                st.session_state[f"in_{f}"] = s["values"][f]

    def reset() -> None:
        st.session_state["sample"] = "Input manual"
        for f in feats:
            st.session_state[f"in_{f}"] = median(f)

    with st.sidebar:
        st.header("Cuaca hari ini")
        choice = st.selectbox("Pakai contoh data uji", ["Input manual", *samples], key="sample", on_change=load_sample)
        for f in feats:
            st.slider(
                f"{LABEL[f]} ({UNIT[f]})",
                min_value=float(stats[f]["min"]),
                max_value=float(stats[f]["max"]),
                step=STEP[f],
                format=f"%.{DECIMALS[f]}f",
                key=f"in_{f}",
            )
        st.button("Kembalikan ke nilai tengah", on_click=reset, **stretch())

    x = np.array([st.session_state[f"in_{f}"] for f in feats], float)
    z = (x - mean) / std
    contrib = b * z
    y_hat = float(b0 + contrib.sum())
    rain = y_hat >= thr

    tab1, tab2, tab3, tab4 = st.tabs(["Prediksi besok", "Bedah rumus", "Hitung manual 12 data", "Evaluasi model"])

    with tab1:
        if rain:
            st.info(f"### 🌧️ Berpotensi hujan\nSkor ŷ = {num(y_hat)}, sudah mencapai ambang {num(thr, 2)}.")
        else:
            st.success(f"### ☀️ Tidak hujan\nSkor ŷ = {num(y_hat)}, masih di bawah ambang {num(thr, 2)}.")

        s = samples.get(choice)
        if s:
            changed = any(abs(s["values"][f] - st.session_state[f"in_{f}"]) > 1e-9 for f in feats)
            actual = "hujan" if s["y"] else "tidak hujan"
            if changed:
                st.caption(f"Nilai contoh sudah diubah. Pada data aslinya, besoknya {actual}.")
            elif bool(s["y"]) == rain:
                st.caption(f"✅ Cocok dengan data asli: besoknya {actual}.")
            else:
                st.caption(f"⚠️ Meleset: pada data asli, besoknya {actual}.")

        st.subheader("Dari mana skornya?")
        st.caption("Mulai dari rata-rata kejadian hujan, lalu tiap fitur menaikkan (biru) atau menurunkan (oranye) skor.")
        show(plot_contributions(feats, contrib, b0, y_hat, thr))
        st.dataframe(
            pd.DataFrame(
                {
                    "Fitur": [LABEL[f] for f in feats],
                    "Nilai hari ini": [f"{num(v, DECIMALS[f])} {UNIT[f]}" for f, v in zip(feats, x)],
                    "z-score": [num(v) for v in z],
                    "Bobot b": [num(v) for v in b],
                    "Sumbangan b · z": [num(v) for v in contrib],
                }
            ),
            hide_index=True,
            **stretch(),
        )
        st.caption("ŷ adalah skor garis regresi, bukan peluang murni, sehingga nilainya bisa di bawah 0 atau di atas 1.")

    with tab2:
        st.subheader("Rumus model")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**1. Samakan skala tiap fitur (z-score)**")
            st.latex(r"z_j = \frac{x_j - \bar{x}_j}{\sigma_j}")
            st.markdown("**2. Skor regresi linear berganda**")
            st.latex(r"\hat{y} = b_0 + b_1 z_1 + b_2 z_2 + b_3 z_3")
        with c2:
            st.markdown("**3. Bobot dicari dengan Ridge**")
            st.latex(r"\min_b \; \frac{1}{n}\sum (y-\hat{y})^2 + \lambda \sum b_j^2")
            st.latex(r"(R + \lambda I)\, b = c, \qquad b_0 = \bar{y}")
            st.caption("R = korelasi antarfitur, c = kovarians z dengan y. Jika λ = 0, ini regresi linear berganda biasa.")

        st.subheader("Hitungan untuk input saat ini")
        for i, f in enumerate(feats):
            d = DECIMALS[f]
            st.latex(rf"z_{i + 1} = \frac{{{tex(x[i], d)} - {tex(mean[i], 6)}}}{{{tex(std[i], 6)}}} = {tex(z[i], 6)}")
        st.latex(rf"\hat{{y}} = {tex(b0, 6)} " + " ".join(rf"+ {tex_par(b[i], 6)} \times {tex_par(z[i], 6)}" for i in range(3)))
        sign = r"\ge" if rain else "<"
        st.latex(rf"\hat{{y}} = {tex(y_hat, 6)} {sign} {tex(thr, 2)} \;\Rightarrow\; \text{{{'Hujan' if rain else 'Tidak hujan'}}}")

        st.subheader(f"Asal bobot: eliminasi Gauss dari {model['n']} data latih")
        st.caption(f"λ = {num(model['lambda'], 2)} ditambahkan ke diagonal, jadi angka diagonalnya {num(1 + model['lambda'], 2)}.")
        gauss_section(model)
        v = art["verification"]
        st.success(f"Cocok dengan scikit-learn Ridge. Selisih bobot terbesar {v['diff_b']:.1e}.")

    with tab3:
        man = art["manual"]
        m12 = man["model"]
        st.subheader("Contoh kecil yang bisa dikerjakan dengan kalkulator")
        st.caption("12 data latih asli (9 tidak hujan, 3 hujan) dan 5 data uji. Langkahnya sama persis dengan spreadsheet dan slide.")
        tr = pd.DataFrame(man["train"])
        Z12 = (tr[feats].to_numpy(float) - np.array(m12["mean"])) / np.array(m12["std"])
        show12 = pd.DataFrame({"Data": tr["Manual"], "Lokasi": tr["Location"], "Tanggal": tr["Date"]})
        for j, f in enumerate(feats):
            show12[f] = [num(v, DECIMALS[f]) for v in tr[f]]
        show12["y"] = tr["y"]
        for j in range(3):
            show12[f"z{j + 1}"] = [num(v) for v in Z12[:, j]]
        st.markdown("**Langkah 1 dan 2. Data dan z-score**")
        st.dataframe(show12, hide_index=True, height=458, **stretch())
        st.dataframe(
            pd.DataFrame(
                {"Fitur": feats, "Rata-rata": [num(v, 6) for v in m12["mean"]], "Simpangan baku": [num(v, 6) for v in m12["std"]]}
            ),
            hide_index=True,
            **stretch(),
        )
        st.markdown("**Langkah 3 sampai 5. Matriks, λ, dan eliminasi Gauss**")
        gauss_section(m12)
        st.markdown("**Langkah 6. Prediksi 5 data uji**")
        q = pd.DataFrame(man["test"])
        pred = [v >= thr for v in man["score_subset"]]
        st.dataframe(
            pd.DataFrame(
                {
                    "Data": q["Manual"],
                    "Lokasi": q["Location"],
                    **{f: [num(v, DECIMALS[f]) for v in q[f]] for f in feats},
                    "ŷ (12 data)": [num(v, 6) for v in man["score_subset"]],
                    "ŷ (720 data)": [num(v, 6) for v in man["score_full"]],
                    "Prediksi": ["Hujan" if p else "Tidak hujan" for p in pred],
                    "Data asli": ["Hujan" if v else "Tidak hujan" for v in q["y"]],
                }
            ),
            hide_index=True,
            **stretch(),
        )
        ok = sum(bool(a) == bool(p) for a, p in zip(q["y"], pred))
        c1, c2, c3 = st.columns(3)
        c1.metric("Benar", f"{ok} dari 5")
        c2.metric("MSE", num(man["metrics"]["mse"], 6))
        c3.metric("RMSE", num(man["metrics"]["rmse"], 6))

    with tab4:
        m = art["metrics"]
        st.subheader(f"Hasil pada {m['n_test']} data uji")
        cols = st.columns(5)
        for col, (name, key) in zip(
            cols, [("Akurasi", "accuracy"), ("Presisi hujan", "precision"), ("Recall hujan", "recall"), ("F1 macro", "f1_macro"), ("RMSE", "rmse")]
        ):
            col.metric(name, num(m[key]) if key in ("f1_macro", "rmse") else num(m[key] * 100, 2) + "%")

        left, right = st.columns(2)
        with left:
            st.markdown("**Confusion matrix**")
            show(plot_confusion(m["confusion_matrix"]))
        with right:
            st.markdown("**Pemilihan ambang (5-fold CV, data latih)**")
            show(plot_threshold(art["tuning"]["threshold_table"], thr))

        if val:
            names = {
                "baseline": "Selalu tidak hujan",
                "lama_1_fitur": "Model lama: 1 fitur, ambang 0,50",
                "ols_3_fitur": "3 fitur tanpa Ridge, ambang 0,50",
                "akhir": "Model akhir: 3 fitur + Ridge + ambang CV",
            }

            def table(res: dict) -> pd.DataFrame:
                return pd.DataFrame(
                    [
                        {
                            "Model": names[k],
                            "Akurasi": num(r["accuracy"] * 100, 2) + "%",
                            "Presisi hujan": num(r["precision"] * 100, 2) + "%" if r["precision"] else "–",
                            "Recall hujan": num(r["recall"] * 100, 2) + "%",
                            "F1 macro": num(r["f1_macro"]),
                            "RMSE": num(r["rmse"]),
                        }
                        for k, r in res.items()
                    ]
                )

            st.markdown("**Perbandingan pada 180 data uji yang sama**")
            st.dataframe(table(val["utama"]), hide_index=True, **stretch())
            if "luar_sampel" in val:
                st.markdown(f"**Diuji lagi pada {num(val['luar_sampel_n'], 0)} baris Kaggle yang tidak ikut melatih model**")
                st.dataframe(table(val["luar_sampel"]), hide_index=True, **stretch())
                st.caption("Recall naik jelas, tetapi presisi turun: model lebih banyak menangkap hujan dengan alarm palsu yang juga lebih banyak.")

        st.markdown("**Pemilihan λ (5-fold CV, data latih)**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"λ": num(r["lambda"], 2), "MSE validasi": num(r["cv_mse"], 6), "": "terpilih" if r["lambda"] == model["lambda"] else ""}
                    for r in art["tuning"]["lambda_table"]
                ]
            ),
            hide_index=True,
            **stretch(),
        )
        st.markdown("**Pemilihan fitur (korelasi dengan hujan besok)**")
        fs = art["feature_selection"]
        st.dataframe(
            pd.DataFrame(
                [{"Fitur": r["feature"], "Korelasi r": num(r["r"]), "": "dipakai" if r["selected"] else ""} for r in fs["ranking"]]
            ),
            hide_index=True,
            **stretch(),
        )
        st.caption(f"Korelasi dihitung dari {num(fs['n_ranking'], 0)} baris bersih, tanpa 180 data uji.")


if __name__ == "__main__":
    main()
