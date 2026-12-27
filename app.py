"""
Amba Forecast - Aplikasi Web Prediksi Hujan Harian (t+1)
Versi Regresi Linear Sederhana (y = a + b*x) — Tanpa Z-Score & Tanpa Sigmoid
Tugas Besar Kecerdasan Buatan (Pembelajaran Mesin untuk Pengenalan Pola)
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# Konfigurasi halaman (wajib dipanggil paling awal)
st.set_page_config(
    page_title="Amba Forecast - Regresi Linear Sederhana",
    page_icon="📈",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "amba_forecast_linear_model.json"

FEATURE_LABELS_ID = {
    "Humidity3pm": "Kelembapan Sore (%)",
    "Cloud3pm": "Tutupan Awan Sore (okta)",
    "Pressure3pm": "Tekanan Udara Sore (hPa)",
    "Rainfall": "Curah Hujan Hari Ini (mm)",
    "Temp3pm": "Suhu Sore (°C)",
    "WindSpeed3pm": "Kecepatan Angin Sore (km/h)",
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
    """Memuat artefak model regresi linear sederhana dari file JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_sklearn_verifier(a: float, b: float) -> LinearRegression:
    """Membangun objek LinearRegression scikit-learn untuk verifikasi predict()."""
    model = LinearRegression()
    model.intercept_ = np.float64(a)
    model.coef_ = np.array([b], dtype=np.float64)
    model.n_features_in_ = 1
    return model


def plot_linear_regression_line(
    a: float,
    b: float,
    threshold_x: float,
    current_x: float,
    current_y_hat: float,
    bin_summary: list,
    scatter_sample: dict,
) -> plt.Figure:
    """Grafik garis Regresi Linear Sederhana (y = a + b*x) beserta posisi input pengguna."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=120)

    # 1. Titik sampel data aktual (0 dan 1) dengan sedikit jitter vertikal agar tidak bertumpuk
    rng = np.random.default_rng(42)
    sx = np.array(scatter_sample["x"], dtype=float)
    sy = np.array(scatter_sample["y"], dtype=float)
    sy_jitter = sy + rng.uniform(-0.03, 0.03, size=len(sy))

    mask_rain = sy == 1
    mask_dry = sy == 0
    ax.scatter(
        sx[mask_dry],
        sy_jitter[mask_dry],
        color="#F59E0B",
        alpha=0.28,
        s=20,
        label="Sampel Aktual: Tidak Hujan (y = 0)",
        zorder=2,
    )
    ax.scatter(
        sx[mask_rain],
        sy_jitter[mask_rain],
        color="#3B82F6",
        alpha=0.28,
        s=20,
        label="Sampel Aktual: Hujan (y = 1)",
        zorder=2,
    )

    # 2. Proporsi hujan empiris per rentang 10% Humidity3pm
    bin_x = [item["center"] for item in bin_summary]
    bin_y = [item["rain_rate"] for item in bin_summary]
    ax.plot(
        bin_x,
        bin_y,
        marker="o",
        linestyle=":",
        linewidth=1.5,
        markersize=5.5,
        color="#64748B",
        label="Rata-rata Aktual per Rentang 10%",
        zorder=3,
    )

    # 3. Garis Regresi Linear y = a + b*x
    x_line = np.linspace(0.0, 100.0, 200)
    y_line = a + b * x_line
    ax.plot(
        x_line,
        y_line,
        color="#1D4ED8",
        linewidth=2.6,
        label=rf"Garis Regresi: $\hat{{y}} = {a:.4f} + {b:.4f}\,x$",
        zorder=4,
    )

    # 4. Garis batas keputusan (threshold y = 0.5 dan x = threshold_x)
    ax.axhline(
        0.5,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        label="Batas Keputusan (Threshold = 0.50)",
        zorder=3,
    )
    ax.axvline(
        threshold_x,
        color="#DC2626",
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=3,
    )
    ax.axhline(0.0, color="#94A3B8", linewidth=0.8, alpha=0.6, zorder=1)
    ax.axhline(1.0, color="#94A3B8", linewidth=0.8, alpha=0.6, zorder=1)

    # 5. Titik input pengguna saat ini
    point_color = "#1E40AF" if current_y_hat >= 0.5 else "#059669"
    ax.scatter(
        [current_x],
        [current_y_hat],
        color=point_color,
        edgecolors="#FFFFFF",
        linewidths=2.0,
        s=150,
        zorder=6,
        label=f"Input Anda (x={current_x:.0f}%, ŷ={current_y_hat:.3f})",
    )

    # Anotasi posisi input saat ini
    x_offset = -24 if current_x > 72 else 10
    y_offset = -18 if current_y_hat > 0.85 else 14
    ax.annotate(
        f"x = {current_x:.0f}%\nŷ = {current_y_hat:+.4f}",
        xy=(current_x, current_y_hat),
        xytext=(x_offset, y_offset),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=point_color, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=point_color, lw=1.2),
        zorder=7,
    )

    ax.text(
        min(threshold_x + 1.2, 83.0),
        -0.25,
        f"x batas ≈ {threshold_x:.1f}%",
        fontsize=8.8,
        color="#B91C1C",
        fontweight="bold",
    )

    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.32, 1.15)
    ax.set_xlabel("Kelembapan Sore — Humidity3pm (x, %)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_ylabel(r"Nilai Prediksi $\hat{y}$ (0 = Tidak Hujan, 1 = Hujan)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Grafik Regresi Linear Sederhana: Humidity3pm (x) vs Status Hujan Besok (y)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    """Visualisasi Confusion Matrix 2x2 yang bersih dan informatif."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=120)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    class_names = ["Tidak Hujan", "Hujan"]
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=10.5, fontweight="bold")
    ax.set_yticklabels(class_names, fontsize=10.5, fontweight="bold")

    ax.set_xlabel("Prediksi Model (Threshold 0.5)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Label Aktual (Dataset)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=12, fontweight="bold", pad=12)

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
    st.title("📈 Amba Forecast — Prediksi Hujan (Regresi Linear Sederhana)")
    st.caption(
        "Aplikasi Pembelajaran Mesin untuk Pengenalan Pola (**Simple Linear Regression / OLS**) — "
        "Memprediksi status hujan besok ($t+1$) dari **Kelembapan Sore (`Humidity3pm`)** hari ini "
        "menggunakan rumus biasa $y = a + b \\cdot x$ (tanpa Z-Score dan tanpa Sigmoid)."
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
    ols = artifact["ols"]
    metrics = artifact["metrics"]
    feature_stats = artifact["feature_stats"]
    feature_correlations = artifact["feature_correlations"]
    bin_summary = artifact["bin_summary"]
    scatter_sample = artifact["scatter_sample"]
    sample_tests = artifact["sample_tests"]

    a = float(ols["a"])
    b = float(ols["b"])
    threshold_y = float(ols["threshold_y"])
    threshold_x = float(ols["threshold_x"])

    min_hum = max(0.0, float(math.floor(feature_stats["min"])))
    max_hum = min(100.0, float(math.ceil(feature_stats["max"])))
    median_hum = float(min(max(feature_stats["median"], min_hum), max_hum))

    # Inisialisasi session state
    if "input_Humidity3pm" not in st.session_state:
        st.session_state["input_Humidity3pm"] = median_hum
    if "demo_selector" not in st.session_state:
        st.session_state["demo_selector"] = "Input Manual"

    sample_map = {item["label"]: item for item in sample_tests}
    demo_options = ["Input Manual"] + list(sample_map.keys())

    def apply_selected_sample() -> None:
        selected_label = st.session_state["demo_selector"]
        if selected_label in sample_map:
            val = float(sample_map[selected_label]["humidity3pm"])
            st.session_state["input_Humidity3pm"] = float(min(max(val, min_hum), max_hum))

    def reset_to_median() -> None:
        st.session_state["demo_selector"] = "Input Manual"
        st.session_state["input_Humidity3pm"] = median_hum

    # =========================================================================
    # SIDEBAR: INPUT KELEMBAPAN SORE HARI INI (x)
    # =========================================================================
    with st.sidebar:
        st.header("🌦️ Input Cuaca Hari Ini (t)")
        st.caption(
            "Model Regresi Linear Sederhana ($y = a + b \\cdot x$) menggunakan "
            "1 fitur utama dengan korelasi tertinggi terhadap hujan besok: **Humidity3pm**."
        )

        selected_demo = st.selectbox(
            "Muat Sampel Data Uji (Demo Cepat)",
            options=demo_options,
            key="demo_selector",
            on_change=apply_selected_sample,
        )

        active_sample = sample_map.get(selected_demo)
        if active_sample is not None:
            gt_code = active_sample["ground_truth"]
            st.info(
                f"**Label Asli Dataset (Ground Truth):**\n\n"
                f"{'🌧️ Hujan (Kelas 1 / Yes)' if gt_code == 1 else '☀️ Tidak Hujan (Kelas 0 / No)'}"
            )

        st.divider()
        st.subheader("Parameter Fitur Tunggal (x)")

        humidity3pm = st.slider(
            "Kelembapan Sore — Humidity3pm (%)",
            min_value=min_hum,
            max_value=max_hum,
            step=1.0,
            format="%.0f%%",
            key="input_Humidity3pm",
            help=(
                f"Rentang dataset: {feature_stats['min']:.0f}% – {feature_stats['max']:.0f}% | "
                f"Median: {feature_stats['median']:.1f}%"
            ),
        )

        st.caption(
            f"💡 **Batas Keputusan ($\\hat{{y}} = 0.50$):**\n\n"
            f"`Humidity3pm ≥ {threshold_x:.2f}%` → **Hujan (1)**\n\n"
            f"`Humidity3pm < {threshold_x:.2f}%` → **Tidak Hujan (0)**"
        )

        st.button(
            "Reset ke Nilai Median",
            on_click=reset_to_median,
            **stretch_kwargs,
        )

    # Perhitungan manual Regresi Linear Sederhana: y_hat = a + b * x
    x_val = float(humidity3pm)
    bx_term = b * x_val
    y_hat_manual = a + bx_term
    y_hat_clamped = min(max(y_hat_manual, 0.0), 1.0)
    pred_class = 1 if y_hat_manual >= threshold_y else 0

    # Verifikasi menggunakan scikit-learn LinearRegression
    sk_verifier = build_sklearn_verifier(a, b)
    y_hat_sklearn = float(sk_verifier.predict(np.array([[x_val]], dtype=float))[0])

    # Cek apakah user mengubah nilai input setelah memuat sampel demo
    sample_modified = False
    if active_sample is not None:
        expected_val = float(min(max(active_sample["humidity3pm"], min_hum), max_hum))
        if abs(x_val - expected_val) > 1e-6:
            sample_modified = True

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
        st.subheader("Hasil Prediksi Status Hujan Besok (t+1)")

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
                        STATUS PREDIKSI REGRESI LINEAR (THRESHOLD ŷ ≥ 0.50)
                    </div>
                    <div style="font-size: 1.75rem; font-weight: 800; margin-top: 4px;">
                        🌧️ BERPOTENSI HUJAN (Kelas 1)
                    </div>
                    <div style="font-size: 0.95rem; margin-top: 6px; opacity: 0.95;">
                        Nilai prediksi garis regresi (ŷ) telah mencapai atau melampaui batas keputusan 0.50.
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
                        STATUS PREDIKSI REGRESI LINEAR (THRESHOLD ŷ ≥ 0.50)
                    </div>
                    <div style="font-size: 1.75rem; font-weight: 800; margin-top: 4px;">
                        ☀️ TIDAK HUJAN (Kelas 0)
                    </div>
                    <div style="font-size: 0.95rem; margin-top: 6px; opacity: 0.95;">
                        Nilai prediksi garis regresi (ŷ) berada di bawah batas keputusan 0.50.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Metrik utama
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Nilai Prediksi Linear (ŷ)", f"{y_hat_manual:+.4f}")
        with col2:
            st.metric("Estimasi Skor Hujan (0%–100%)", f"{y_hat_clamped * 100:.2f}%")
        with col3:
            delta_x = x_val - threshold_x
            st.metric(
                "Input Humidity3pm (x)",
                f"{x_val:.0f}%",
                delta=f"{delta_x:+.2f}% dari batas {threshold_x:.1f}%",
            )

        # Catatan khusus bila output regresi linear keluar dari rentang [0, 1]
        if y_hat_manual < 0.0 or y_hat_manual > 1.0:
            st.info(
                f"ℹ️ **Karakteristik Regresi Linear Biasa:** Nilai mentah $\\hat{{y}} = {y_hat_manual:.4f}$ "
                f"berada di luar rentang $[0, 1]$ karena persamaan garis lurus $y = a + b \\cdot x$ tidak dibatasi "
                f"oleh fungsi Sigmoid seperti pada Logistic Regression. Untuk tampilan indikator di bawah, "
                f"nilai dibatasi (*clamped*) ke rentang 0%–100%."
            )

        # Progress bar
        st.write("**Indikator Skor Prediksi terhadap Batas Keputusan (Threshold = 0.50)**")
        st.progress(
            y_hat_clamped,
            text=f"ŷ = {y_hat_manual:.4f} (Clamped: {y_hat_clamped * 100:.2f}% | Batas Keputusan = 50.00%)",
        )

        # Perbandingan dengan Ground Truth bila menggunakan sampel data uji
        if active_sample is not None:
            gt_code = active_sample["ground_truth"]
            gt_text = active_sample["ground_truth_text"]
            pred_text = "Hujan" if pred_class == 1 else "Tidak Hujan"
            is_match = pred_class == gt_code

            if sample_modified:
                st.info(
                    f"Catatan: Anda telah mengubah nilai input dari sampel uji ini. "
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

        # Visualisasi Garis Regresi Linear Sederhana
        st.subheader("Visualisasi Garis Regresi Linear Sederhana (y = a + bx)")
        st.caption(
            "Garis biru menunjukkan persamaan lurus $\\hat{y} = a + b \\cdot x$. "
            "Titik besar menandai posisi input `Humidity3pm` Anda saat ini relatif terhadap batas keputusan $\\hat{y} = 0.50$."
        )
        fig_reg = plot_linear_regression_line(
            a=a,
            b=b,
            threshold_x=threshold_x,
            current_x=x_val,
            current_y_hat=y_hat_manual,
            bin_summary=bin_summary,
            scatter_sample=scatter_sample,
        )
        st.pyplot(fig_reg)
        plt.close(fig_reg)

    # -------------------------------------------------------------------------
    # TAB 2: BEDAH RUMUS & PERHITUNGAN MANUAL
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Rumus Klasik Regresi Linear Sederhana (Ordinary Least Squares)")
        st.markdown(
            "Berbeda dengan Logistic Regression yang memakai Z-Score dan fungsi Sigmoid, "
            "**Regresi Linear Sederhana** menggunakan persamaan garis lurus langsung terhadap nilai asli fitur $x$ (`Humidity3pm`):"
        )

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown("**1. Persamaan Garis Regresi Linear**")
            st.latex(r"\hat{y} = a + b \cdot x")

            st.markdown("**3. Mencari Intercept ($a$)**")
            st.latex(r"a = \bar{y} - b \cdot \bar{x}")

        with f_col2:
            st.markdown("**2. Mencari Kemiringan / Slope ($b$)**")
            st.latex(
                r"b = \frac{n \sum (x_i y_i) - (\sum x_i)(\sum y_i)}"
                r"{n \sum (x_i^2) - (\sum x_i)^2}"
            )

            st.markdown("**4. Aturan Keputusan (Threshold = 0.50)**")
            st.latex(
                r"\hat{y}_{\text{kelas}} = \begin{cases} "
                r"1 \text{ (Hujan)}, & \text{jika } \hat{y} \ge 0.50 \\ "
                r"0 \text{ (Tidak Hujan)}, & \text{jika } \hat{y} < 0.50 "
                r"\end{cases}"
            )

        st.divider()

        # Bagian Penurunan Nilai a dan b dari Data Latih
        st.subheader("Penurunan Parameter a dan b dari Data Latih (Training Set)")
        sum_df = pd.DataFrame(
            [
                {"Komponen": "Jumlah Data Latih (n)", "Simbol": "n", "Nilai": f"{ols['n']:,}"},
                {"Komponen": "Jumlah Nilai x (Humidity3pm)", "Simbol": "Σx", "Nilai": f"{ols['sum_x']:,.2f}"},
                {"Komponen": "Jumlah Nilai y (RainTomorrow)", "Simbol": "Σy", "Nilai": f"{ols['sum_y']:,.2f}"},
                {"Komponen": "Jumlah Perkalian x dan y", "Simbol": "Σ(xy)", "Nilai": f"{ols['sum_xy']:,.2f}"},
                {"Komponen": "Jumlah Kuadrat x", "Simbol": "Σ(x²)", "Nilai": f"{ols['sum_x2']:,.2f}"},
                {"Komponen": "Rata-rata x", "Simbol": "x̄ = Σx / n", "Nilai": f"{ols['mean_x']:.6f}"},
                {"Komponen": "Rata-rata y", "Simbol": "ȳ = Σy / n", "Nilai": f"{ols['mean_y']:.6f}"},
            ]
        )
        st.dataframe(sum_df, hide_index=True, **stretch_kwargs)

        st.markdown("**Substitusi untuk memperoleh Slope ($b$) dan Intercept ($a$):**")
        st.latex(
            rf"b = \frac{{({ols['n']:,})({ols['sum_xy']:,.0f}) - ({ols['sum_x']:,.0f})({ols['sum_y']:,.0f})}}"
            rf"{{({ols['n']:,})({ols['sum_x2']:,.0f}) - ({ols['sum_x']:,.0f})^2}} "
            rf"= \frac{{{ols['numerator_b']:,.2f}}}{{{ols['denominator_b']:,.2f}}} = {b:.6f}"
        )
        st.latex(
            rf"a = \bar{{y}} - b \cdot \bar{{x}} = {ols['mean_y']:.6f} - ({b:.6f} \times {ols['mean_x']:.6f}) = {a:.6f}"
        )
        st.latex(
            rf"\text{{Persamaan Akhir:}} \quad \hat{{y}} = ({a:.6f}) + ({b:.6f}) \cdot \text{{Humidity3pm}}"
        )

        st.divider()

        # Substitusi Input Pengguna Saat Ini
        st.subheader("Perhitungan Manual Dinamis (Sesuai Input Anda Saat Ini)")
        st.markdown(f"**Langkah A — Substitusi $x = {x_val:.2f}\\%$ ke persamaan $\\hat{{y}} = a + b \\cdot x$:**")
        st.latex(rf"\hat{{y}} = ({a:.6f}) + ({b:.6f} \times {x_val:.2f})")
        st.latex(rf"\hat{{y}} = ({a:.6f}) + ({bx_term:.6f}) = {y_hat_manual:.6f}")

        st.markdown("**Langkah B — Bandingkan dengan Batas Keputusan (Threshold = 0.50):**")
        decision_word = "BERPOTENSI HUJAN (Kelas 1)" if pred_class == 1 else "TIDAK HUJAN (Kelas 0)"
        comp_sign = r"\ge" if pred_class == 1 else "<"
        st.latex(rf"\hat{{y}} = {y_hat_manual:.6f} {comp_sign} 0.50 \implies \text{{{decision_word}}}")

        st.markdown("**Langkah C — Verifikasi Rumus Manual vs `sklearn.linear_model.LinearRegression`:**")
        v_col1, v_col2, v_col3 = st.columns(3)
        with v_col1:
            st.metric("ŷ Rumus Manual (a + b·x)", f"{y_hat_manual:.8f}")
        with v_col2:
            st.metric("ŷ sklearn model.predict()", f"{y_hat_sklearn:.8f}")
        with v_col3:
            st.metric("Selisih Absolut", f"{abs(y_hat_manual - y_hat_sklearn):.2e}")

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
            f"Model: `Simple Linear Regression (OLS)` pada fitur `Humidity3pm`"
        )

        st.markdown("**1. Metrik Evaluasi Regresi Linear**")
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        with r_col1:
            st.metric("R-Squared (R²)", f"{metrics['r2']:.4f}")
        with r_col2:
            st.metric("MSE", f"{metrics['mse']:.4f}")
        with r_col3:
            st.metric("RMSE", f"{metrics['rmse']:.4f}")
        with r_col4:
            st.metric("MAE", f"{metrics['mae']:.4f}")

        st.markdown("**2. Metrik Evaluasi Klasifikasi (Threshold $\\hat{y} \\ge 0.50$)**")
        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        with c_col1:
            st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        with c_col2:
            st.metric("Precision (Kelas Hujan)", f"{metrics['precision'] * 100:.2f}%")
        with c_col3:
            st.metric("Recall (Kelas Hujan)", f"{metrics['recall'] * 100:.2f}%")
        with c_col4:
            st.metric("F1-Score (Kelas Hujan)", f"{metrics['f1_score'] * 100:.2f}%")

        st.divider()

        eval_left, eval_right = st.columns([1.0, 1.25], gap="large")

        with eval_left:
            st.subheader("Confusion Matrix")
            cm_array = np.array(metrics["confusion_matrix"], dtype=int)
            fig_cm = plot_confusion_matrix(cm_array)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with eval_right:
            st.subheader("Ringkasan Parameter Tetap Model (Untuk Laporan)")
            param_summary_df = pd.DataFrame(
                [
                    {"Parameter": "Intercept (a)", "Nilai": f"{a:.6f}", "Keterangan": "Nilai ŷ saat Humidity3pm = 0%"},
                    {"Parameter": "Slope (b)", "Nilai": f"{b:.6f}", "Keterangan": "Kenaikan ŷ tiap +1% Humidity3pm"},
                    {"Parameter": "Korelasi Pearson (r)", "Nilai": f"{ols['r_train']:+.6f}", "Keterangan": "Kekuatan hubungan linear (data latih)"},
                    {"Parameter": "Batas Keputusan (x)", "Nilai": f"{threshold_x:.2f}%", "Keterangan": "Nilai Humidity3pm saat ŷ = 0.50"},
                ]
            )
            st.dataframe(param_summary_df, hide_index=True, **stretch_kwargs)

            st.subheader("Justifikasi Pemilihan Fitur Tunggal (Korelasi 6 Fitur)")
            corr_rows = []
            for rank, item in enumerate(feature_correlations, start=1):
                feat = item["feature"]
                corr_rows.append(
                    {
                        "Peringkat": rank,
                        "Fitur": feat,
                        "Keterangan": FEATURE_LABELS_ID.get(feat, feat),
                        "Korelasi (r)": round(float(item["r"]), 4),
                        "r²": round(float(item["r2"]), 4),
                        "Status": "✅ Terpilih" if item["selected"] else "—",
                    }
                )
            corr_df = pd.DataFrame(corr_rows)
            st.dataframe(corr_df, hide_index=True, **stretch_kwargs)
            st.caption(
                "Karena Regresi Linear Sederhana hanya menggunakan 1 variabel bebas (x), "
                "`Humidity3pm` dipilih karena memiliki nilai korelasi $|r|$ tertinggi terhadap `RainTomorrow`."
            )


if __name__ == "__main__":
    main()
