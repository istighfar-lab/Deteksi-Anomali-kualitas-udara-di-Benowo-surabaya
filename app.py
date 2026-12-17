from __future__ import annotations

import hashlib
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from backend import (
    FEATURES,
    DatasetError,
    check_manual_observation,
    dbscan,
    evaluate_dbscan,
    excel_sheet_names,
    preprocess_dataset,
    read_dataset,
    run_som_analysis,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "AirQuality_Benowo_xv6vmsv.xlsx"
BACKGROUND = ROOT / "assets" / "WhatsApp Image 2026-12-17 at 20.15.23.jpeg"
DEFAULT_SHEETS = ["2022", "2023", "2024", "2025"]

st.set_page_config(
    page_title="Benowo Air Quality",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def add_styles() -> None:
    background = ""
    if BACKGROUND.is_file():
        import base64

        encoded = base64.b64encode(BACKGROUND.read_bytes()).decode("ascii")
        background = (
            "background-image:linear-gradient(rgba(7, 17, 29, .72), "
            f"rgba(7, 17, 29, .84)),url('data:image/jpeg;base64,{encoded}');"
        )

    st.markdown(
        f"""
        <style>
        :root {{
            --panel: rgba(18, 33, 48, .88);
            --panel-light: rgba(34, 52, 68, .84);
            --line: rgba(181, 207, 225, .18);
            --accent: #27a9df;
            --muted: #a9bac8;
        }}
        .stApp {{
            {background}
            background-size: cover;
            background-position: center center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: rgba(6, 16, 28, .42); }}
        [data-testid="stSidebar"] {{
            background: rgba(11, 25, 38, .94);
            border-right: 1px solid var(--line);
        }}
        [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.1rem; }}
        .block-container {{
            max-width: 1680px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }}
        h1, h2, h3, h4, p, label, li {{ color: #eef5fa; }}
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] {{ color: #c3d0db; }}
        .brand {{
            padding: 1rem .75rem 1.25rem;
            margin-bottom: .75rem;
            border-bottom: 1px solid var(--line);
        }}
        .brand-title {{ font-size: 1.15rem; font-weight: 750; color: white; }}
        .brand-subtitle {{ font-size: .78rem; color: var(--muted); margin-top: .2rem; }}
        .eyebrow {{
            display: inline-block;
            padding: .3rem .6rem;
            border-radius: 999px;
            background: rgba(39, 169, 223, .16);
            border: 1px solid rgba(39, 169, 223, .32);
            color: #8fd8f5;
            font-size: .72rem;
            font-weight: 650;
            letter-spacing: .04em;
        }}
        .page-title {{ margin: .55rem 0 .1rem; font-size: 1.8rem; font-weight: 750; }}
        .page-subtitle {{ margin-bottom: 1rem; color: #c2d0db; }}
        .metric-card {{
            min-height: 100px;
            padding: .85rem .9rem;
            border: 1px solid var(--line);
            border-radius: 10px;
            background: var(--panel);
            box-shadow: 0 8px 26px rgba(0, 0, 0, .12);
        }}
        .metric-label {{ font-size: .76rem; color: #c1cfda; }}
        .metric-value {{ margin-top: .35rem; font-size: 1.24rem; font-weight: 740; color: #fff; }}
        .metric-help {{ margin-top: .2rem; font-size: .7rem; color: #83cde9; }}
        .section-title {{
            margin: 1.45rem 0 .7rem;
            padding-bottom: .4rem;
            border-bottom: 1px solid var(--line);
            font-size: 1.1rem;
            font-weight: 700;
        }}
        .panel {{
            padding: 1rem;
            border: 1px solid var(--line);
            border-radius: 10px;
            background: var(--panel);
        }}
        .small-note {{ color: #afbeca; font-size: .8rem; }}
        [data-testid="stForm"] {{
            border: 1px solid var(--line);
            border-radius: 10px;
            background: var(--panel);
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--line);
            border-radius: 8px;
        }}
        [data-testid="stMetric"] {{
            background: var(--panel);
            border: 1px solid var(--line);
            padding: .7rem;
            border-radius: 8px;
        }}
        .stButton > button, .stFormSubmitButton > button {{
            width: 100%;
            border: 0;
            border-radius: 7px;
            color: white;
            background: linear-gradient(90deg, #198fc4, #25a8dc);
            font-weight: 700;
        }}
        .stButton > button:hover, .stFormSubmitButton > button:hover {{
            color: white;
            border: 1px solid #8bdcff;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def show_figure(figure: plt.Figure) -> None:
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        '<div class="metric-card">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div>'
        f'<div class="metric-help">{html.escape(help_text)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def active_data() -> dict | None:
    return st.session_state.get("active_dataset")


def activate_dataset(
    contents: bytes, filename: str, sheets: list[str], display_name: str
) -> None:
    key_material = contents + "\0".join(sheets).encode("utf-8")
    dataset_key = hashlib.sha256(key_material).hexdigest()

    if st.session_state.get("active_key") == dataset_key:
        return

    st.session_state["active_key"] = dataset_key
    st.session_state["active_dataset"] = None
    st.session_state["active_error"] = None
    st.session_state["som_result"] = None
    st.session_state["dbscan_result"] = None
    st.session_state["manual_result"] = None

    try:
        raw = read_dataset(contents, filename, sheets)
        prepared = preprocess_dataset(raw)
        st.session_state["active_dataset"] = {
            "prepared": prepared,
            "name": display_name,
            "sheets": sheets,
            "key": dataset_key,
        }
    except (DatasetError, ValueError, OSError, ImportError) as error:
        st.session_state["active_error"] = str(error)


def initialize_default_dataset() -> None:
    if st.session_state.get("active_key") is not None:
        return
    if not DEFAULT_DATASET.is_file():
        st.session_state["active_key"] = "no-default-dataset"
        return

    contents = DEFAULT_DATASET.read_bytes()
    try:
        sheets = excel_sheet_names(contents)
        selected = [name for name in DEFAULT_SHEETS if name in sheets]
        if not selected:
            selected = [sheets[0]]
        activate_dataset(
            contents,
            DEFAULT_DATASET.name,
            selected,
            f"{DEFAULT_DATASET.name} ({', '.join(selected)})",
        )
    except (DatasetError, ValueError, OSError, ImportError) as error:
        st.session_state["active_key"] = "default-dataset-error"
        st.session_state["active_error"] = str(error)


def render_header() -> None:
    st.markdown(
        '<span class="eyebrow">SISTEM DETEKSI ANOMALI KUALITAS UDARA '
        "- KAWASAN BENOWO, SURABAYA</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="page-title">Dashboard Deteksi Anomali Kualitas Udara '
        "Kawasan Benowo, Surabaya</div>"
        '<div class="page-subtitle">Analisis Unsupervised Learning: Self-Organizing '
        "Map (SOM) & DBSCAN (Data 2022 - 2025)</div>",
        unsafe_allow_html=True,
    )


def render_dataset_page() -> None:
    render_header()
    section("Data Dataset")
    st.write(
        "Unggah dataset Excel atau CSV. Untuk workbook Benowo, pilih satu sheet "
        "atau gabungkan sheet tahun 2022-2025."
    )
    upload = st.file_uploader(
        "Pilih file dataset",
        type=["xlsx", "xls", "csv"],
        key="dataset_upload",
    )

    candidate_sheets: list[str] = []
    if upload is not None:
        content = upload.getvalue()
        is_excel = upload.name.lower().endswith((".xlsx", ".xls"))
        if is_excel:
            try:
                options = excel_sheet_names(content)
                defaults = [sheet for sheet in DEFAULT_SHEETS if sheet in options]
                if not defaults:
                    defaults = options[:1]
                candidate_sheets = st.multiselect(
                    "Sheet yang digunakan",
                    options=options,
                    default=defaults,
                    key=f"sheets_{hashlib.sha1(content).hexdigest()[:10]}",
                )
            except (DatasetError, ValueError, OSError, ImportError) as error:
                st.error(f"Workbook tidak dapat dibaca: {error}")
                options = []
        if st.button("Gunakan Dataset Ini", key="activate_upload"):
            if is_excel and not candidate_sheets:
                st.error("Pilih setidaknya satu sheet Excel.")
            else:
                try:
                    activate_dataset(
                        content,
                        upload.name,
                        candidate_sheets,
                        upload.name
                        + (
                            f" ({', '.join(candidate_sheets)})"
                            if candidate_sheets
                            else ""
                        ),
                    )
                except (DatasetError, ValueError, OSError, ImportError) as error:
                    st.session_state["active_error"] = str(error)
                    st.session_state["active_dataset"] = None
                st.rerun()

    active = active_data()
    if st.session_state.get("active_error"):
        st.error(st.session_state["active_error"])
    if active is None:
        st.info("Pilih dataset yang valid untuk menampilkan preview dan analisis.")
        return

    prepared = active["prepared"]
    st.markdown(
        f'<div class="panel"><b>Dataset aktif:</b> {html.escape(active["name"])}</div>',
        unsafe_allow_html=True,
    )
    section("Ringkasan dan Preprocessing")
    date_values = prepared["valid"]["Datetime_start"]
    period = (
        f"{date_values.min():%d %b %Y} - {date_values.max():%d %b %Y}"
        if len(date_values)
        else "Tidak tersedia"
    )
    metrics = st.columns(4)
    with metrics[0]:
        metric_card("Jumlah baris awal", f'{prepared["rows_before"]:,}')
    with metrics[1]:
        metric_card("Jumlah kolom", str(prepared["raw"].shape[1]))
    with metrics[2]:
        metric_card("Data valid setelah preprocessing", f'{prepared["rows_valid"]:,}')
    with metrics[3]:
        metric_card("Rentang tanggal", period)

    st.markdown(
        f'<div class="panel"><b>Jumlah data sebelum preprocessing:</b> '
        f'{prepared["rows_before"]:,} &nbsp; | &nbsp; '
        f'<b>Setelah timestamp valid:</b> {prepared["rows_with_dates"]:,} &nbsp; | &nbsp; '
        f'<b>Setelah hapus duplikat waktu:</b> '
        f'{prepared["rows_after_deduplication"]:,} &nbsp; | &nbsp; '
        f'<b>Setelah seluruh fitur valid:</b> {prepared["rows_valid"]:,}</div>',
        unsafe_allow_html=True,
    )

    section("Nama Kolom dan Fitur Analisis")
    st.caption(", ".join(str(column) for column in prepared["raw"].columns))
    st.caption("Sembilan fitur: " + ", ".join(FEATURES))

    section("Preview Dataset Valid")
    st.dataframe(
        prepared["valid"].head(20),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Dataset aktif ini digunakan bersama oleh SOM dan DBSCAN. "
        "Mengganti dataset akan menghapus hasil analisis sebelumnya."
    )


def get_dbscan_result(
    prepared: dict, eps: float, min_samples: int
) -> dict:
    labels = dbscan(prepared["standardized"], eps, min_samples)
    result = evaluate_dbscan(prepared["standardized"], labels)
    result.update(
        {
            "labels": labels,
            "eps": eps,
            "min_samples": min_samples,
        }
    )
    return result


def plot_dbscan(
    prepared: dict, labels: np.ndarray, manual: dict | None = None
) -> plt.Figure:
    values = prepared["values"]
    if len(values) > 6000:
        indices = np.random.RandomState(42).choice(len(values), 6000, replace=False)
    else:
        indices = np.arange(len(values))

    labels_for_legend = {
        int(label): ("Noise / Anomali" if label == -1 else f"Cluster {label}")
        for label in np.unique(labels)
    }
    plot_data = pd.DataFrame(
        {
            "PM2.5 (ug/m3)": values[indices, 0],
            "PM10 (ug/m3)": values[indices, 1],
            "Label": [labels_for_legend[int(label)] for label in labels[indices]],
        }
    )
    categories = sorted(
        labels_for_legend.values(),
        key=lambda label: (label != "Noise / Anomali", label),
    )
    palette = {
        labels_for_legend[label]: (
            "#f05c64" if label == -1 else sns.color_palette("tab10", 10)[label % 10]
        )
        for label in np.unique(labels)
    }
    figure, axis = plt.subplots(figsize=(8, 5), facecolor="#122130")
    axis.set_facecolor("#142738")
    sns.scatterplot(
        data=plot_data,
        x="PM2.5 (ug/m3)",
        y="PM10 (ug/m3)",
        hue="Label",
        hue_order=categories,
        palette=palette,
        s=18,
        alpha=0.62,
        linewidth=0,
        ax=axis,
    )
    if manual is not None:
        axis.scatter(
            manual["values"][0],
            manual["values"][1],
            color="#ff303f",
            marker="X",
            s=150,
            label="Data Manual",
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
        )
    axis.set_title("Persebaran Cluster DBSCAN", color="white")
    axis.set_xlabel("PM2.5 (ug/m3)", color="#e5edf3")
    axis.set_ylabel("PM10 (ug/m3)", color="#e5edf3")
    axis.tick_params(colors="#d0dbe3")
    axis.grid(alpha=0.15)
    legend = axis.legend(title="Cluster", fontsize=8, title_fontsize=8)
    if legend:
        legend.get_frame().set_facecolor("#203648")
        legend.get_frame().set_edgecolor("#506879")
        for text in legend.get_texts():
            text.set_color("white")
        legend.get_title().set_color("white")
    figure.tight_layout()
    return figure


def plot_som_heatmaps(
    som: dict, manual_bmu: tuple[int, int] | None = None
) -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor="#122130")
    for axis in axes:
        axis.set_facecolor("#142738")

    sns.heatmap(
        som["hit_map"],
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.3,
        linecolor="#7890a0",
        cbar_kws={"label": "Jumlah data"},
        ax=axes[0],
    )
    axes[0].set_title("Hit Map SOM (5x5)", color="white")
    axes[0].set_xlabel("Kolom Neuron", color="#e5edf3")
    axes[0].set_ylabel("Baris Neuron", color="#e5edf3")
    if manual_bmu is not None:
        axes[0].scatter(
            manual_bmu[1] + 0.5,
            manual_bmu[0] + 0.5,
            color="red",
            marker="X",
            s=140,
            edgecolor="white",
            linewidth=0.7,
            label="Data Manual",
        )
        axes[0].legend(loc="upper right", fontsize=8)

    sns.heatmap(
        som["u_matrix"],
        cmap="viridis",
        linewidths=0.3,
        linecolor="#7890a0",
        cbar_kws={"label": "Jarak antar-neuron"},
        ax=axes[1],
    )
    axes[1].set_title("U-Matrix", color="white")
    axes[1].set_xlabel("Kolom Neuron", color="#e5edf3")
    axes[1].set_ylabel("Baris Neuron", color="#e5edf3")
    figure.tight_layout()
    return figure


def plot_qe(som: dict) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(8, 3.6), facecolor="#122130")
    axis.set_facecolor("#142738")
    axis.hist(som["qe"], bins=35, color="#40a9d8", alpha=0.85)
    axis.axvline(
        som["threshold_95"],
        color="#ffb84d",
        linestyle="--",
        label=f'P95 = {som["threshold_95"]:.3f}',
    )
    axis.axvline(
        som["threshold_98"],
        color="#f05c64",
        linestyle="--",
        label=f'P98 = {som["threshold_98"]:.3f}',
    )
    axis.set_title("Distribusi Quantization Error (QE)", color="white")
    axis.set_xlabel("Nilai QE", color="#e5edf3")
    axis.set_ylabel("Jumlah pengamatan", color="#e5edf3")
    axis.tick_params(colors="#d0dbe3")
    axis.grid(alpha=0.15)
    legend = axis.legend()
    for text in legend.get_texts():
        text.set_color("white")
    figure.tight_layout()
    return figure


def plot_component_planes(weights: np.ndarray) -> plt.Figure:
    figure, axes = plt.subplots(3, 3, figsize=(11, 8), facecolor="#122130")
    for index, axis in enumerate(axes.flat):
        axis.set_facecolor("#142738")
        image = axis.imshow(weights[:, :, index], cmap="viridis")
        axis.set_title(FEATURES[index], color="white", fontsize=9)
        axis.set_xlabel("Kolom Neuron", color="#e5edf3", fontsize=8)
        axis.set_ylabel("Baris Neuron", color="#e5edf3", fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.tick_params(colors="#d0dbe3")
    figure.suptitle("Component Planes SOM (3x3)", color="white")
    figure.tight_layout()
    return figure


def render_dashboard() -> None:
    render_header()
    active = active_data()
    if st.session_state.get("active_error"):
        st.error(st.session_state["active_error"])
    if active is None:
        st.warning("Belum ada dataset aktif. Buka menu Data Dataset untuk mengunggah data.")
        return

    prepared = active["prepared"]
    st.markdown(
        f'<span class="eyebrow">Dataset Aktif: {html.escape(active["name"])} '
        f'| {prepared["rows_valid"]:,} Baris | 9 Fitur</span>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("som_result") is None:
        if prepared["rows_valid"] < 100:
            st.error(
                "Analisis SOM memerlukan minimal 100 baris valid agar grid "
                "pembanding 10x10 dapat diinisialisasi tanpa pengulangan."
            )
            return
        try:
            with st.spinner(
                "Melatih SOM grid 5x5 dan 10x10 pada seluruh data valid..."
            ):
                st.session_state["som_result"] = run_som_analysis(
                    prepared["standardized"]
                )
        except (ValueError, FloatingPointError) as error:
            st.error(f"Analisis SOM gagal: {error}")
            return

    if st.session_state.get("dbscan_result") is None:
        try:
            with st.spinner("Menjalankan analisis DBSCAN awal..."):
                st.session_state["dbscan_result"] = get_dbscan_result(
                    prepared,
                    float(st.session_state.get("eps", 0.35)),
                    int(st.session_state.get("min_samples", 15)),
                )
        except ValueError as error:
            st.error(f"Analisis DBSCAN gagal: {error}")
            return

    som = st.session_state["som_result"]["primary"]
    db = st.session_state["dbscan_result"]

    section("Ringkasan Dataset")
    dates = prepared["valid"]["Datetime_start"]
    period = (
        f"{dates.min():%b %Y} - {dates.max():%b %Y}" if len(dates) else "N/A"
    )
    cards = st.columns(7)
    values = [
        ("Total Data Valid", f'{prepared["rows_valid"]:,}', "Z-score standardisasi"),
        ("Jumlah Fitur", str(len(FEATURES)), "Fitur kualitas udara"),
        ("Periode Pengamatan", period, "Timestamp valid"),
        ("Anomali SOM (P95)", f'{som["anomalies_95"]:,}', f'QE > {som["threshold_95"]:.3f}'),
        ("Anomali SOM (P98)", f'{som["anomalies_98"]:,}', f'QE > {som["threshold_98"]:.3f}'),
        ("Cluster DBSCAN", str(db["cluster_count"]), "Cluster terbentuk"),
        ("Noise DBSCAN", f'{db["noise_count"]:,}', f'{db["noise_percent"]:.2f}% data'),
    ]
    for column, (label, value, note) in zip(cards, values):
        with column:
            metric_card(label, value, note)

    section("Pengaturan dan Analisis DBSCAN")
    with st.form("dbscan_parameters"):
        parameter_columns = st.columns([1, 1, 1.4])
        eps = parameter_columns[0].number_input(
            "eps",
            min_value=0.001,
            value=float(st.session_state.get("eps", 0.35)),
            step=0.05,
            format="%.3f",
        )
        min_samples = parameter_columns[1].number_input(
            "min_samples",
            min_value=1,
            value=int(st.session_state.get("min_samples", 15)),
            step=1,
        )
        submitted = parameter_columns[2].form_submit_button("Jalankan Analisis")

    if submitted:
        try:
            with st.spinner("Menjalankan DBSCAN manual dengan cKDTree..."):
                db = get_dbscan_result(prepared, float(eps), int(min_samples))
                st.session_state["dbscan_result"] = db
                st.session_state["eps"] = float(eps)
                st.session_state["min_samples"] = int(min_samples)
                st.session_state["manual_result"] = None
        except ValueError as error:
            st.error(str(error))

    last_parameters = (
        f'eps={db["eps"]:.3f}, min_samples={db["min_samples"]}'
    )
    st.caption(
        f"Jarak Euclidean pada sembilan fitur terstandardisasi; cKDTree. "
        f"Hasil saat ini menggunakan {last_parameters}."
    )

    section("Hasil Clustering DBSCAN")
    result_columns = st.columns([1.7, 1])
    with result_columns[0]:
        show_figure(plot_dbscan(prepared, db["labels"]))
    with result_columns[1]:
        st.metric("Jumlah cluster", f'{db["cluster_count"]}')
        st.metric("Jumlah noise", f'{db["noise_count"]:,}')
        st.metric("Persentase noise", f'{db["noise_percent"]:.2f}%')
        st.metric(
            "Silhouette Score",
            f'{db["silhouette"]:.4f}' if db["silhouette"] is not None else "Tidak tersedia",
        )
        if db["silhouette"] is None:
            st.caption("Silhouette memerlukan minimal dua cluster valid non-noise.")
        counts = pd.DataFrame(
            [
                {"Cluster": f"Cluster {label}", "Jumlah Data": count}
                for label, count in db["cluster_counts"].items()
            ]
            + ([{"Cluster": "Noise", "Jumlah Data": db["noise_count"]}] if db["noise_count"] else [])
        )
        st.dataframe(counts, width="stretch", hide_index=True)

    section("Analisis Self-Organizing Map (SOM)")
    st.caption(
        "Grid utama 5x5 | Epoch: 5 | Learning rate awal: 0.5 | "
        f'Rata-rata QE: {som["mean_qe"]:.4f} | '
        f'Topographic Error: {som["topographic_error"]:.4f}'
    )
    som_columns = st.columns(2)
    with som_columns[0]:
        show_figure(plot_som_heatmaps(som))
    with som_columns[1]:
        show_figure(plot_qe(som))
    st.markdown(
        f'<div class="panel">Rata-rata QE: <b>{som["mean_qe"]:.4f}</b> '
        f'&nbsp; | &nbsp; P95: <b>{som["threshold_95"]:.4f}</b> '
        f'({som["anomalies_95"]:,} kandidat) &nbsp; | &nbsp; '
        f'P98: <b>{som["threshold_98"]:.4f}</b> '
        f'({som["anomalies_98"]:,} kandidat) &nbsp; | &nbsp; '
        f'Topographic Error: <b>{som["topographic_error"]:.4f}</b></div>',
        unsafe_allow_html=True,
    )
    show_figure(plot_component_planes(som["weights"]))
    if st.checkbox("Tampilkan nilai QE setiap pengamatan", key="show_qe_values"):
        qe_table = pd.DataFrame(
            {
                "Datetime_start": prepared["valid"]["Datetime_start"].to_numpy(),
                "BMU baris": som["bmus"][:, 0] + 1,
                "BMU kolom": som["bmus"][:, 1] + 1,
                "QE": som["qe"],
                "Kandidat P95": som["qe"] > som["threshold_95"],
                "Kandidat P98": som["qe"] > som["threshold_98"],
            }
        )
        st.dataframe(qe_table, width="stretch", hide_index=True)

    section("Perbandingan Grid SOM")
    comparison = st.session_state["som_result"]["comparison"]
    grid_table = pd.DataFrame(
        [
            {
                "Metrik": "Rata-rata QE",
                "Grid 5 x 5": f'{som["mean_qe"]:.4f}',
                "Grid 10 x 10": f'{comparison["mean_qe"]:.4f}',
            },
            {
                "Metrik": "Topographic Error",
                "Grid 5 x 5": f'{som["topographic_error"]:.4f}',
                "Grid 10 x 10": f'{comparison["topographic_error"]:.4f}',
            },
        ]
    )
    st.dataframe(grid_table, width="stretch", hide_index=True)
    st.caption(
        "Kedua grid menggunakan data, epoch, learning rate, random seed, dan "
        "metode jarak yang sama. Grid 5x5 digunakan untuk deteksi utama."
    )

    section("Perbandingan SOM dan DBSCAN")
    comparison_table = pd.DataFrame(
        [
            ["Pendekatan", "Pemetaan neuron", "Density-based clustering"],
            ["Dasar deteksi", "Quantization Error > P95/P98", "Noise (-1)"],
            ["Parameter utama", "Grid 5x5 dan 5 epoch", f'eps={db["eps"]:.3f}, min_samples={db["min_samples"]}'],
            ["Evaluasi", f'QE {som["mean_qe"]:.4f}; TE {som["topographic_error"]:.4f}', f'Silhouette {db["silhouette"]:.4f}' if db["silhouette"] is not None else "Silhouette tidak tersedia"],
            ["Hasil anomali", f'{som["anomalies_95"]:,} (P95) / {som["anomalies_98"]:,} (P98)', f'{db["noise_count"]:,} noise'],
            ["Visualisasi", "Hit Map, U-Matrix, Component Planes", "Scatter plot cluster"],
        ],
        columns=["Aspek", "SOM", "DBSCAN"],
    )
    st.dataframe(comparison_table, width="stretch", hide_index=True)
    st.info(
        f"Jumlah kandidat SOM P95 ({som['anomalies_95']:,}) dan P98 "
        f"({som['anomalies_98']:,}) dibandingkan dengan noise DBSCAN "
        f"({db['noise_count']:,}). Hasil kedua algoritma dapat berbeda karena "
        "dasar deteksinya tidak sama."
    )

    section("Input Data Manual (Pengamatan Baru)")
    st.caption(
        "Data manual diperiksa menggunakan statistik dataset aktif dan tidak "
        "ditambahkan ke dataset, cluster, atau bobot SOM."
    )
    with st.form("manual_observation"):
        form_columns = st.columns(3)
        manual_values = []
        for index, feature in enumerate(FEATURES):
            with form_columns[index % 3]:
                manual_values.append(
                    st.number_input(
                        feature,
                        value=0.0,
                        step=0.1,
                        key=f"manual_{index}",
                    )
                )
        manual_submitted = st.form_submit_button("Periksa Data")

    if manual_submitted:
        try:
            observation = np.asarray(manual_values, dtype=np.float64)
            standardized = (
                observation - prepared["mean"]
            ) / prepared["standard_deviation"]
            check = check_manual_observation(
                standardized,
                prepared["standardized"],
                db["labels"],
                db["eps"],
                db["min_samples"],
                som["weights"],
                som["threshold_95"],
                som["threshold_98"],
            )
            st.session_state["manual_result"] = {
                **check,
                "values": observation,
                "dataset_key": active["key"],
                "dbscan_parameters": (db["eps"], db["min_samples"]),
            }
        except (ValueError, FloatingPointError) as error:
            st.error(f"Pemeriksaan data manual gagal: {error}")

    manual = st.session_state.get("manual_result")
    if manual is not None and (
        manual["dataset_key"] != active["key"]
        or manual["dbscan_parameters"] != (db["eps"], db["min_samples"])
    ):
        manual = None
        st.session_state["manual_result"] = None
    if manual is not None:
        status_columns = st.columns(3)
        status_columns[0].metric(
            "Hasil DBSCAN",
            f'Noise' if manual["cluster"] == -1 else f'Cluster {manual["cluster"]}',
        )
        status_columns[1].metric(
            "Hasil SOM", manual["status"]
        )
        status_columns[2].metric(
            "QE Data Baru",
            f'{manual["qe"]:.4f}',
            f'BMU: baris {manual["bmu"][0] + 1}, kolom {manual["bmu"][1] + 1}',
        )
        st.warning(
            "Penempatan data manual di DBSCAN adalah pendekatan berbasis core point, "
            "bukan fungsi predict resmi DBSCAN."
        )
        manual_columns = st.columns(2)
        with manual_columns[0]:
            show_figure(plot_dbscan(prepared, db["labels"], manual))
        with manual_columns[1]:
                show_figure(plot_som_heatmaps(som, manual["bmu"]))


def main() -> None:
    add_styles()
    initialize_default_dataset()

    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-title">BENOWO AIR QUALITY</div>'
            '<div class="brand-subtitle">Deteksi Anomali SOM & DBSCAN</div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigasi",
            ["Data Dataset", "Dashboard"],
            label_visibility="collapsed",
        )
        st.markdown(
            '<div class="small-note" style="position:fixed;bottom:1rem">'
            "Benowo, Surabaya</div>",
            unsafe_allow_html=True,
        )

    if page == "Data Dataset":
        render_dataset_page()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
