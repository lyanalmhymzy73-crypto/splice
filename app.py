import streamlit as st 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from io import BytesIO
from datetime import datetime

st.set_page_config(
    page_title="SPLICE-LENS",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 SPLICE-LENS")
st.subheader("Advanced Splicing Signal Analysis Platform")

st.info(
    "Research prototype for exploratory signal analysis. "
    "Candidate peaks do not establish splice isoform identity."
)

# Sidebar
st.sidebar.header("Analysis settings")

threshold = st.sidebar.slider(
    "Peak threshold (%)",
    1, 100, 20
)

smooth = st.sidebar.checkbox(
    "Apply Savitzky-Golay smoothing",
    value=True
)

baseline = st.sidebar.checkbox(
    "Apply baseline correction",
    value=True
)

min_distance = st.sidebar.slider(
    "Minimum peak distance",
    1, 100, 10
)

uploaded_file = st.file_uploader(
    "Upload CSV data",
    type=["csv"]
)

def analyze_signal(data, group_name):
    data = data.copy()

    data["position"] = pd.to_numeric(
        data["position"], errors="coerce"
    )
    data["signal"] = pd.to_numeric(
        data["signal"], errors="coerce"
    )

    data = data.dropna(
        subset=["position", "signal"]
    )

    data = data.groupby(
        "position", as_index=False
    )["signal"].mean()

    data = data.sort_values("position")

    x = data["position"].to_numpy()
    y = data["signal"].to_numpy()

    if len(y) < 3:
        raise ValueError(
            f"{group_name}: insufficient data points."
        )

    if baseline and len(y) >= 5:
        window = min(101, len(y))
        if window % 2 == 0:
            window -= 1

        corrected = y - pd.Series(y).rolling(
            window, center=True,
            min_periods=1
        ).quantile(0.10).to_numpy()

        corrected = np.maximum(corrected, 0)
    else:
        corrected = y - np.min(y)
        corrected = np.maximum(corrected, 0)

    if smooth and len(y) >= 5:
        window = min(11, len(y))
        if window % 2 == 0:
            window -= 1

        signal = savgol_filter(
            corrected, window, 2
        )
        signal = np.maximum(signal, 0)
    else:
        signal = corrected

    max_value = float(np.max(signal))

    if max_value <= 0:
        peaks = np.array([], dtype=int)
        properties = {}
    else:
        peaks, properties = find_peaks(
            signal,
            height=max_value * threshold / 100,
            distance=min_distance,
            prominence=max_value * 0.02
        )

    peak_table = pd.DataFrame({
        "Position": x[peaks],
        "Corrected intensity": signal[peaks],
        "Relative intensity (%)": (
            signal[peaks] / max_value * 100
        ) if max_value > 0 else []
    })

    return {
        "group": group_name,
        "x": x,
        "raw": y,
        "signal": signal,
        "peaks": peaks,
        "table": peak_table,
        "count": len(peaks),
        "maximum": max_value
    }


def create_pdf(results, threshold):
    from matplotlib.backends.backend_pdf import PdfPages

    output = BytesIO()

    with PdfPages(output) as pdf:
        fig, ax = plt.subplots(figsize=(10, 5))

        for result in results:
            ax.plot(
                result["x"],
                result["signal"],
                label=result["group"]
            )

            ax.scatter(
                result["x"][result["peaks"]],
                result["signal"][result["peaks"]]
            )

        ax.set_title("SPLICE-LENS Signal Comparison")
        ax.set_xlabel("Position")
        ax.set_ylabel("Corrected intensity")
        ax.legend()
        ax.grid(alpha=0.2)

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axis("off")

        report = [
            "SPLICE-LENS RESEARCH REPORT",
            "",
            f"Generated: {datetime.now().isoformat()}",
            f"Threshold: {threshold}%",
            "",
            "Peak summary:"
        ]

        for result in results:
            report.extend([
                "",
                f"Group: {result['group']}",
                f"Input points: {len(result['x'])}",
                f"Candidate peaks: {result['count']}",
                f"Maximum intensity: {result['maximum']:.3f}"
            ])

        report.extend([
            "",
            "Interpretation and limitations:",
            "Peak detection identifies signal features only.",
            "It does not establish splice isoform identity.",
            "Validated reference data and experimental",
            "evidence are required for biological conclusions.",
            "",
            "This prototype is not a clinical diagnostic tool."
        ])

        ax.text(
            0.05, 0.95,
            "\n".join(report),
            va="top",
            fontsize=10,
            family="monospace"
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    output.seek(0)
    return output.getvalue()


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        required = {"position", "signal"}

        if not required.issubset(df.columns):
            st.error(
                "CSV must contain position and signal columns."
            )
            st.stop()

        group_col = next(
            (c for c in [
                "condition", "group",
                "sample_type", "genotype"
            ] if c in df.columns),
            None
        )

        if group_col:
            groups = list(df[group_col].dropna().unique())
        else:
            groups = ["WT"]

        results = []

        for group in groups:
            subset = (
                df[df[group_col] == group]
                if group_col else df
            )

            result = analyze_signal(
                subset, str(group)
            )

            results.append(result)

        st.success("Analysis completed successfully.")

        st.header("Signal comparison")

        fig, ax = plt.subplots(figsize=(12, 5))

        for result in results:
            ax.plot(
                result["x"],
                result["signal"],
                label=result["group"]
            )

            ax.scatter(
                result["x"][result["peaks"]],
                result["signal"][result["peaks"]]
            )

        ax.set_xlabel("Position")
        ax.set_ylabel("Corrected intensity")
        ax.legend()
        ax.grid(alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        st.header("Peak analysis")

        for result in results:
            st.subheader(result["group"])

            col1, col2 = st.columns(2)

            col1.metric(
                "Candidate peaks",
                result["count"]
            )

            col2.metric(
                "Maximum intensity",
                f"{result['maximum']:.3f}"
            )

            st.dataframe(
                result["table"],
                use_container_width=True
            )

            csv = result["table"].to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                f"Download {result['group']} CSV",
                csv,
                file_name=f"{result['group']}_peaks.csv",
                mime="text/csv"
            )

        st.header("Research report")

        pdf_data = create_pdf(results, threshold)

        st.download_button(
            "📄 Download Research Report PDF",
            pdf_data,
            file_name="SPLICE_LENS_Report.pdf",
            mime="application/pdf"
        )

    except Exception as error:
        st.error(f"Analysis error: {error}")

else:
    st.markdown("""
    ### Getting started

    1. Upload your experimental CSV file.
    2. Select analysis parameters.
    3. Compare WT and Variant signals.
    4. Review candidate peak tables.
    5. Export your research report as PDF.

    **CSV format:**

    | position | signal | condition |
    |---|---|---|
    | 0 | 12.4 | WT |
    | 1 | 13.1 | WT |
    | 0 | 10.2 | Variant |
    | 1 | 11.5 | Variant |
    """)
