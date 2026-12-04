"""
Amba Forecast - Aplikasi Web Prediksi Curah Hujan Harian (t+1)
Tugas Besar Kecerdasan Buatan (Pembelajaran Mesin untuk Pengenalan Pola)
"""

import math
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Konfigurasi halaman (wajib dipanggil paling awal)
st.set_page_config(
    page_title="Amba Forecast - Prediksi Curah Hujan",
    page_icon="🌧️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "amba_forecast_model.joblib"

FEATURE_META = {
    "Rainfall": {
        "label_id": "Curah Hujan Hari Ini",
        "unit": "mm",
        "short": "Curah Hujan (Rainfall)",
    },
    "Humidity3pm": {
        "label_id": "Kelembapan Sore",
        "unit": "%",
        "short": "Kelembapan Sore (Humidity3pm)",
    },
    "Pressure3pm": {
        "label_id": "Tekanan Udara Sore",
        "unit": "hPa",
        "short": "Tekanan Udara Sore (Pressure3pm)",
    },
    "Cloud3pm": {
        "label_id": "Tutupan Awan Sore",
        "unit": "okta",
        "short": "Tutupan Awan Sore (Cloud3pm)",
    },
    "Temp3pm": {
        "label_id": "Suhu Sore",
        "unit": "°C",
        "short": "Suhu Sore (Temp3pm)",
    },
    "WindSpeed3pm": {
        "label_id": "Kecepatan Angin Sore",
        "unit": "km/h",
        "short": "Kecepatan Angin Sore (WindSpeed3pm)",
    },
}


def get_stretch_kwargs() -> dict:
    """Kompatibilitas parameter lebar penuh tanpa menggunakan API deprecated."""
    parts = st.__version__.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        major, minor = 1, 50

    if (major, minor) >= (1, 50):
        return {"width": "stretch"}
    return {"use_container_width": True}


@st.cache_resource
def load_model_artifact(path: Path) -> dict:
    """Memuat model, scaler, metrik, statistik fitur, dan sampel uji."""
    return joblib.load(path)


def safe_sigmoid(z: float) -> float:
    """Menghitung fungsi sigmoid secara stabil secara numerik."""
    if z >= 0:
        exp_neg_z = math.exp(-z)
        return 1.0 / (1.0 + exp_neg_z)
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def compute_bounds(feature_stats: dict) -> dict:
    """Menghitung batas minimum dan maksimum input yang realistis dari feature_stats."""
    bounds = {}
    for feat, stats in feature_stats.items():
        if feat == "Cloud3pm":
            bounds[feat] = {"min": 0, "max": 8}
        elif feat == "Humidity3pm":
            bounds[feat] = {
                "min": max(0.0, float(math.floor(stats["min"]))),
                "max": min(100.0, float(math.ceil(stats["max"]))),
            }
        elif feat == "Rainfall":
            bounds[feat] = {
                "min": max(0.0, float(math.floor(stats["min"]))),
                "max": float(math.ceil(stats["max"])),
            }
        else:
            bounds[feat] = {
                "min": float(math.floor(stats["min"])),
                "max": float(math.ceil(stats["max"])),
            }
    return bounds


def clamp_feature_value(feat: str, value: float, bounds: dict):
    """Memastikan nilai berada di dalam rentang widget input."""
    lo = bounds[feat]["min"]
    hi = bounds[feat]["max"]
    if feat == "Cloud3pm":
        return int(min(max(round(value), lo), hi))
    return float(min(max(value, lo), hi))


def plot_feature_contributions(
    features: list,
    contributions: list,
    bias: float,
    logit_z: float,
) -> plt.Figure:
    """Grafik batang horizontal kontribusi tiap fitur terhadap nilai Logit (z)."""
    labels = [FEATURE_META[f]["short"] for f in features]
    order = np.argsort(np.abs(contributions))
    sorted_labels = [labels[i] for i in order]
    sorted_vals = [contributions[i] for i in order]
    colors = ["#2563EB" if v >= 0 else "#D97706" for v in sorted_vals]

    fig, ax = plt.subplots(figsize=(8.5, 4.3), dpi=120)
    y_pos = np.arange(len(sorted_labels))
    bars = ax.barh(y_pos, sorted_vals, color=colors, height=0.62, edgecolor="none")

    ax.axvline(0, color="#334155", linewidth=1.1, linestyle="-")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_labels, fontsize=10, color="#1E293B")
    ax.set_xlabel(r"Kontribusi terhadap Nilai Logit $z$ ($w_i \times x_{\mathrm{scaled}, i}$)", fontsize=10, color="#1E293B")
    ax.set_title(
        "Kontribusi Tiap Fitur terhadap Nilai Logit (z)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    max_abs = max((abs(v) for v in sorted_vals), default=1.0)
    margin = max(max_abs * 0.25, 0.25)
    ax.set_xlim(-max_abs - margin, max_abs + margin)

    for bar, val in zip(bars, sorted_vals):
        offset = max_abs * 0.03 + 0.02
        ha = "left" if val >= 0 else "right"
        x_text = val + offset if val >= 0 else val - offset
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )

    # Legenda warna
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2563EB", label="Mendorong ke Hujan (+)"),
        Patch(facecolor="#D97706", label="Mendorong ke Tidak Hujan (-)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.01,
        f"Catatan: Intercept/Bias ($w_0$) = {bias:+.4f} | Total Logit ($z$) = {logit_z:+.4f}",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Visualisasi Confusion Matrix 2x2 yang bersih dan informatif."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=120)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    class_names = ["Tidak Hujan", "Hujan"]
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=10.5, fontweight="bold")
    ax.set_yticklabels(class_names, fontsize=10.5, fontweight="bold")

    ax.set_xlabel("Prediksi Model", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Label Aktual (Dataset)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=12.5, fontweight="bold", pad=12)

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    total = cm.sum()
    thresh = cm.max() / 2.0

    for i in range(2):
        for j in range(2):
            count = int(cm[i, j])
            pct = (count / total * 100.0) if total > 0 else 0.0
            text_color = "white" if count > thresh else "#0F172A"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{count:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig


def main() -> None:
    stretch_kwargs = get_stretch_kwargs()

    # Header Aplikasi
    st.title("🌧️ Amba Forecast — Prediksi Curah Hujan Harian")
    st.caption(
        "Aplikasi Pembelajaran Mesin untuk Pengenalan Pola (Logistic Regression) — "
        "Memprediksi peluang hujan besok ($t+1$) dari 6 parameter cuaca hari ini ($t$)."
    )

    # Cek keberadaan file model terlatih
    if not MODEL_PATH.exists():
        st.error(
            f"File model `{MODEL_PATH.name}` belum ditemukan di folder proyek.\n\n"
            "Silakan jalankan perintah berikut di terminal terlebih dahulu untuk melatih model:\n\n"
            "```bash\npython train_amba_forecast.py\n```"
        )
        st.stop()

    artifact = load_model_artifact(MODEL_PATH)
    model = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["features"]
    metrics = artifact["metrics"]
    feature_stats = artifact["feature_stats"]
    sample_tests = artifact["sample_tests"]

    bounds = compute_bounds(feature_stats)

    # Inisialisasi session state input dengan nilai median dataset
    for feat in features:
        key = f"input_{feat}"
        if key not in st.session_state:
            st.session_state[key] = clamp_feature_value(
                feat, feature_stats[feat]["median"], bounds
            )

    if "demo_selector" not in st.session_state:
        st.session_state["demo_selector"] = "Input Manual"

    sample_map = {item["label"]: item for item in sample_tests}
    demo_options = ["Input Manual"] + list(sample_map.keys())

    def apply_selected_sample() -> None:
        selected_label = st.session_state["demo_selector"]
        if selected_label in sample_map:
            sample = sample_map[selected_label]
            for feat in features:
                st.session_state[f"input_{feat}"] = clamp_feature_value(
                    feat, sample["features"][feat], bounds
                )

    def reset_to_median() -> None:
        st.session_state["demo_selector"] = "Input Manual"
        for feat in features:
            st.session_state[f"input_{feat}"] = clamp_feature_value(
                feat, feature_stats[feat]["median"], bounds
            )

    # =========================================================================
    # SIDEBAR: INPUT CUACA HARI INI (t)
    # =========================================================================
    with st.sidebar:
        st.header("🌦️ Input Cuaca Hari Ini (t)")
        st.caption("Masukkan kondisi cuaca hari ini atau pilih sampel data uji untuk demo cepat.")

        selected_demo = st.selectbox(
            "Muat Sampel Data Uji (Demo Cepat)",
            options=demo_options,
            key="demo_selector",
            on_change=apply_selected_sample,
        )

        active_sample = sample_map.get(selected_demo)
        if active_sample is not None:
            gt_label = active_sample["ground_truth_text"]
            gt_code = active_sample["ground_truth"]
            st.info(
                f"**Label Asli Dataset (Ground Truth):**\n\n"
                f"{'🌧️ Hujan (Kelas 1 / Yes)' if gt_code == 1 else '☀️ Tidak Hujan (Kelas 0 / No)'}"
            )

        st.divider()
        st.subheader("Parameter 6 Fitur Inti")

        rainfall = st.number_input(
            "Curah Hujan Hari Ini (Rainfall, mm)",
            min_value=bounds["Rainfall"]["min"],
            max_value=bounds["Rainfall"]["max"],
            step=0.2,
            format="%.1f",
            key="input_Rainfall",
            help=f"Rentang dataset: {feature_stats['Rainfall']['min']:.1f} – {feature_stats['Rainfall']['max']:.1f} mm",
        )

        humidity3pm = st.slider(
            "Kelembapan Sore (Humidity3pm, %)",
            min_value=bounds["Humidity3pm"]["min"],
            max_value=bounds["Humidity3pm"]["max"],
            step=1.0,
            format="%.0f%%",
            key="input_Humidity3pm",
            help=f"Median dataset: {feature_stats['Humidity3pm']['median']:.1f}%",
        )

        pressure3pm = st.slider(
            "Tekanan Udara Sore (Pressure3pm, hPa)",
            min_value=bounds["Pressure3pm"]["min"],
            max_value=bounds["Pressure3pm"]["max"],
            step=0.5,
            format="%.1f hPa",
            key="input_Pressure3pm",
            help=f"Median dataset: {feature_stats['Pressure3pm']['median']:.1f} hPa",
        )

        cloud3pm = st.slider(
            "Tutupan Awan Sore (Cloud3pm, 0–8 okta)",
            min_value=bounds["Cloud3pm"]["min"],
            max_value=bounds["Cloud3pm"]["max"],
            step=1,
            format="%d okta",
            key="input_Cloud3pm",
            help="Skala okta: 0 = cerah tanpa awan, 8 = mendung penuh.",
        )

        temp3pm = st.slider(
            "Suhu Sore (Temp3pm, °C)",
            min_value=bounds["Temp3pm"]["min"],
            max_value=bounds["Temp3pm"]["max"],
            step=0.5,
            format="%.1f °C",
            key="input_Temp3pm",
            help=f"Median dataset: {feature_stats['Temp3pm']['median']:.1f} °C",
        )

        windspeed3pm = st.slider(
            "Kecepatan Angin Sore (WindSpeed3pm, km/h)",
            min_value=bounds["WindSpeed3pm"]["min"],
            max_value=bounds["WindSpeed3pm"]["max"],
            step=1.0,
            format="%.0f km/h",
            key="input_WindSpeed3pm",
            help=f"Median dataset: {feature_stats['WindSpeed3pm']['median']:.1f} km/h",
        )

        st.button(
            "Reset ke Nilai Median",
            on_click=reset_to_median,
            **stretch_kwargs,
        )

    # Susun vektor input sesuai urutan fitur model
    input_dict = {
        "Rainfall": float(rainfall),
        "Humidity3pm": float(humidity3pm),
        "Pressure3pm": float(pressure3pm),
        "Cloud3pm": float(cloud3pm),
        "Temp3pm": float(temp3pm),
        "WindSpeed3pm": float(windspeed3pm),
    }
    x_raw = np.array([input_dict[f] for f in features], dtype=float)
    input_df = pd.DataFrame([input_dict], columns=features)

    # Perhitungan manual lengkap (Z-score, logit z, sigmoid)
    means = scaler.mean_.astype(float)
    stds = scaler.scale_.astype(float)
    weights = model.coef_[0].astype(float)
    bias = float(model.intercept_[0])

    x_scaled = (x_raw - means) / stds
    contributions = weights * x_scaled
    contrib_sum = float(np.sum(contributions))
    logit_z = float(bias + contrib_sum)
    prob_rain_manual = safe_sigmoid(logit_z)
    prob_no_rain_manual = 1.0 - prob_rain_manual

    # Verifikasi menggunakan model.predict_proba()
    proba_sklearn = model.predict_proba(scaler.transform(input_df))[0]
    prob_rain = float(proba_sklearn[1])
    prob_no_rain = float(proba_sklearn[0])
    pred_class = 1 if prob_rain >= 0.5 else 0

    # Cek apakah user mengubah nilai input setelah memuat sampel demo
    sample_modified = False
    if active_sample is not None:
        for feat in features:
            expected_val = clamp_feature_value(feat, active_sample["features"][feat], bounds)
            if abs(input_dict[feat] - float(expected_val)) > 1e-6:
                sample_modified = True
                break

    # =========================================================================
    # AREA UTAMA: 3 TAB
    # =========================================================================
    tab1, tab2, tab3 = st.tabs(
        [
            "🌦️ Prediksi Besok (t+1)",
            "🧮 Bedah Rumus & Perhitungan Manual",
            "📊 Evaluasi Model & Parameter",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: PREDIKSI BESOK (t+1)
    # -------------------------------------------------------------------------
    with tab1:
        st.subheader("Hasil Prediksi Curah Hujan Besok (t+1)")

        if pred_class == 1:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
                    color: #FFFFFF;
                    padding: 20px 24px;
                    border-radius: 12px;
                    margin-bottom: 16px;
                    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
                ">
                    <div style="font-size: 0.9rem; opacity: 0.9; letter-spacing: 0.04em;">
                        STATUS PREDIKSI MODEL (THRESHOLD 0.50)
                    </div>
                    <div style="font-size: 1.75rem; font-weight: 800; margin-top: 4px;">
                        🌧️ BERPOTENSI HUJAN (Kelas 1)
                    </div>
                    <div style="font-size: 0.95rem; margin-top: 6px; opacity: 0.95;">
                        Model memprediksi wilayah ini berpeluang mengalami hujan pada hari berikutnya.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(135deg, #065F46 0%, #059669 100%);
                    color: #FFFFFF;
                    padding: 20px 24px;
                    border-radius: 12px;
                    margin-bottom: 16px;
                    box-shadow: 0 4px 12px rgba(5, 150, 105, 0.25);
                ">
                    <div style="font-size: 0.9rem; opacity: 0.9; letter-spacing: 0.04em;">
                        STATUS PREDIKSI MODEL (THRESHOLD 0.50)
                    </div>
                    <div style="font-size: 1.75rem; font-weight: 800; margin-top: 4px;">
                        ☀️ TIDAK HUJAN (Kelas 0)
                    </div>
                    <div style="font-size: 0.95rem; margin-top: 6px; opacity: 0.95;">
                        Model memprediksi cuaca cenderung kering / tidak hujan pada hari berikutnya.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Metrik utama
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Probabilitas Hujan (Kelas 1)", f"{prob_rain * 100:.2f}%")
        with col2:
            st.metric("Probabilitas Tidak Hujan (Kelas 0)", f"{prob_no_rain * 100:.2f}%")
        with col3:
            st.metric("Nilai Logit (z)", f"{logit_z:+.4f}")

        # Progress bar probabilitas hujan (0–100%)
        st.write("**Tingkat Probabilitas Hujan (0% – 100%)**")
        st.progress(
            min(max(prob_rain, 0.0), 1.0),
            text=f"P(Hujan) = {prob_rain * 100:.2f}% (Batas Keputusan / Threshold = 50.00%)",
        )

        # Perbandingan dengan Ground Truth bila menggunakan sampel data uji
        if active_sample is not None:
            gt_code = active_sample["ground_truth"]
            gt_text = active_sample["ground_truth_text"]
            pred_text = "Hujan" if pred_class == 1 else "Tidak Hujan"
            is_match = pred_class == gt_code

            if sample_modified:
                st.info(
                    f"Catatan: Anda telah mengubah sebagian nilai input dari sampel uji ini. "
                    f"Label asli sampel awal adalah **{gt_text} (Kelas {gt_code})**, "
                    f"sedangkan prediksi input saat ini adalah **{pred_text} (Kelas {pred_class})**."
                )
            elif is_match:
                st.success(
                    f"**Perbandingan dengan Ground Truth: COCOK ✅** — "
                    f"Prediksi Model: **{pred_text} (Kelas {pred_class})** | "
                    f"Label Asli Dataset: **{gt_text} (Kelas {gt_code})**."
                )
            else:
                st.warning(
                    f"**Perbandingan dengan Ground Truth: MELESET ⚠️** — "
                    f"Prediksi Model: **{pred_text} (Kelas {pred_class})** | "
                    f"Label Asli Dataset: **{gt_text} (Kelas {gt_code})**."
                )

        st.divider()

        # Grafik batang horizontal kontribusi tiap fitur terhadap z
        st.subheader("Interpretasi Model: Kontribusi Fitur terhadap Nilai Logit (z)")
        st.caption(
            "Nilai positif (biru) mendorong prediksi ke arah **Hujan (Kelas 1)**, "
            "sedangkan nilai negatif (oranye) mendorong prediksi ke arah **Tidak Hujan (Kelas 0)**."
        )
        fig_contrib = plot_feature_contributions(features, contributions.tolist(), bias, logit_z)
        st.pyplot(fig_contrib)
        plt.close(fig_contrib)

    # -------------------------------------------------------------------------
    # TAB 2: BEDAH RUMUS & PERHITUNGAN MANUAL
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Rumus Matematis Logistic Regression")
        st.markdown("Model **Amba Forecast** memprediksi probabilitas hujan besok melalui 4 tahapan matematis:")

        formula_col1, formula_col2 = st.columns(2)
        with formula_col1:
            st.markdown("**1. Standardisasi Z-Score**")
            st.latex(r"x_{\text{scaled}, i} = \frac{x_i - \mu_i}{\sigma_i}")

            st.markdown("**3. Fungsi Aktivasi Sigmoid**")
            st.latex(r"P(\text{Hujan}) = \frac{1}{1 + e^{-z}}")

        with formula_col2:
            st.markdown("**2. Kombinasi Linear (Logit)**")
            st.latex(r"z = w_0 + \sum_{i=1}^{6} w_i \cdot x_{\text{scaled}, i}")

            st.markdown("**4. Aturan Keputusan (Threshold = 0.5)**")
            st.latex(
                r"\hat{y} = \begin{cases} "
                r"1 \text{ (Hujan)}, & \text{jika } P(\text{Hujan}) \ge 0.5 \\ "
                r"0 \text{ (Tidak Hujan)}, & \text{jika } P(\text{Hujan}) < 0.5 "
                r"\end{cases}"
            )

        st.divider()

        # Tabel dinamis mengikuti input pengguna saat ini
        st.subheader("Tabel Perhitungan Dinamis (Sesuai Input Saat Ini)")
        calc_rows = []
        for i, feat in enumerate(features):
            calc_rows.append(
                {
                    "Fitur": f"{feat} ({FEATURE_META[feat]['unit']})",
                    "Input Asli (x)": round(float(x_raw[i]), 4),
                    "Mean (μ)": round(float(means[i]), 6),
                    "Std (σ)": round(float(stds[i]), 6),
                    "x_scaled": round(float(x_scaled[i]), 6),
                    "Bobot (w)": round(float(weights[i]), 6),
                    "Kontribusi (w × x_scaled)": round(float(contributions[i]), 6),
                }
            )
        calc_df = pd.DataFrame(calc_rows)
        st.dataframe(calc_df, hide_index=True, **stretch_kwargs)

        st.divider()

        # Substitusi angka langkah demi langkah secara eksplisit
        st.subheader("Substitusi Angka Langkah demi Langkah")

        st.markdown("**Langkah A — Menghitung Nilai Logit ($z$):**")
        terms_str = " ".join(
            [f"+ ({contributions[i]:.6f})" if contributions[i] >= 0 else f"- ({abs(contributions[i]):.6f})"
             for i in range(len(features))]
        )
        st.latex(
            rf"z = w_0 + \sum_{{i=1}}^{{6}} (w_i \cdot x_{{\text{{scaled}}, i}})"
        )
        st.latex(
            rf"z = ({bias:.6f}) {terms_str}"
        )
        st.latex(
            rf"z = ({bias:.6f}) + ({contrib_sum:.6f}) = {logit_z:.6f}"
        )

        st.markdown("**Langkah B — Substitusi ke Fungsi Aktivasi Sigmoid:**")
        neg_z = -logit_z
        if neg_z > 700:
            exp_display = r"\infty"
            denom_display = r"\infty"
        elif neg_z < -700:
            exp_display = "0.000000"
            denom_display = "1.000000"
        else:
            exp_val = math.exp(neg_z)
            exp_display = f"{exp_val:.6f}"
            denom_display = f"{1.0 + exp_val:.6f}"

        st.latex(
            rf"P(\text{{Hujan}}) = \frac{{1}}{{1 + e^{{-({logit_z:.6f})}}}} "
            rf"= \frac{{1}}{{1 + e^{{{neg_z:.6f}}}}} "
            rf"= \frac{{1}}{{1 + {exp_display}}} "
            rf"= \frac{{1}}{{{denom_display}}} "
            rf"= {prob_rain_manual:.6f} \;\; ({prob_rain_manual * 100:.2f}\%)"
        )

        st.markdown("**Langkah C — Keputusan Akhir & Verifikasi dengan `scikit-learn`:**")
        decision_word = "BERPOTENSI HUJAN (Kelas 1)" if prob_rain_manual >= 0.5 else "TIDAK HUJAN (Kelas 0)"
        comp_sign = r"\ge" if prob_rain_manual >= 0.5 else "<"
        st.latex(
            rf"P(\text{{Hujan}}) = {prob_rain_manual:.6f} {comp_sign} 0.50 \implies \text{{{decision_word}}}"
        )

        v_col1, v_col2, v_col3 = st.columns(3)
        with v_col1:
            st.metric("Probabilitas Manual", f"{prob_rain_manual * 100:.4f}%")
        with v_col2:
            st.metric("Probabilitas model.predict_proba()", f"{prob_rain * 100:.4f}%")
        with v_col3:
            st.metric("Selisih Absolut", f"{abs(prob_rain_manual - prob_rain):.2e}")

    # -------------------------------------------------------------------------
    # TAB 3: EVALUASI MODEL & PARAMETER
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader("Performa Evaluasi Model pada Test Set (20% Data)")

        n_train = metrics.get("n_train", 0)
        n_test = metrics.get("n_test", 0)
        n_total = metrics.get("n_total_clean", n_train + n_test)
        st.caption(
            f"Total data bersih: **{n_total:,}** baris | "
            f"Data Latih (80%): **{n_train:,}** baris | "
            f"Data Uji (20%): **{n_test:,}** baris | "
            f"Model: `LogisticRegression(class_weight='balanced')`"
        )

        # 4 kartu metrik evaluasi
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        with m_col2:
            st.metric("Precision (Kelas Hujan)", f"{metrics['precision'] * 100:.2f}%")
        with m_col3:
            st.metric("Recall (Kelas Hujan)", f"{metrics['recall'] * 100:.2f}%")
        with m_col4:
            st.metric("F1-Score (Kelas Hujan)", f"{metrics['f1_score'] * 100:.2f}%")

        st.divider()

        eval_left, eval_right = st.columns([1.05, 1.25], gap="large")

        with eval_left:
            st.subheader("Confusion Matrix")
            cm_array = np.array(metrics["confusion_matrix"], dtype=int)
            fig_cm = plot_confusion_matrix(cm_array)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with eval_right:
            st.subheader("Tabel Parameter Tetap Model (Untuk Laporan)")
            st.info(f"**Intercept / Bias ($w_0$):** `{bias:.6f}`")

            param_rows = []
            for idx, feat in enumerate(features, start=1):
                param_rows.append(
                    {
                        "Simbol": f"w{idx}",
                        "Nama Fitur": feat,
                        "Keterangan": f"{FEATURE_META[feat]['label_id']} ({FEATURE_META[feat]['unit']})",
                        "Mean (μ)": round(float(means[idx - 1]), 6),
                        "Std (σ)": round(float(stds[idx - 1]), 6),
                        "Bobot (w)": round(float(weights[idx - 1]), 6),
                    }
                )
            param_df = pd.DataFrame(param_rows)
            st.dataframe(param_df, hide_index=True, **stretch_kwargs)

            st.caption(
                "Tip: Bobot positif ($w_i > 0$) berarti kenaikan fitur meningkatkan peluang hujan; "
                "bobot negatif ($w_i < 0$) berarti kenaikan fitur menurunkan peluang hujan."
            )


if __name__ == "__main__":
    main()
