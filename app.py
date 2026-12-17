
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from datetime import datetime

st.set_page_config(page_title="SPLICE-LENS", page_icon="🧬", layout="wide")

st.markdown("""
<style>
.stApp {background: #081522; color: #eaf2f8;}
[data-testid="stSidebar"] {background: #102438;}
h1,h2,h3 {color: #72e0d2;}
div[data-testid="stMetric"] {background:#102438;padding:16px;border-radius:12px;border:1px solid #24445b;}
</style>
""", unsafe_allow_html=True)

st.title("🧬 SPLICE-LENS")
st.caption("An optical and computational research platform for exploratory analysis of RNA splicing patterns")
st.info("Research prototype • Synthetic/demo data only • Not for clinical diagnosis or treatment decisions")

with st.sidebar:
    st.header("Workspace")
    project = st.text_input("Project name", "Splicing pilot study")
    sample_group = st.selectbox("Sample group", ["WT vs Variant", "Control vs Treatment", "Exploratory dataset"])
    st.divider()
    st.markdown("**Expected CSV columns**")
    st.code("position,signal", language="text")
    st.caption("Optional column: sample (for multiple traces)")

st.header("1. Upload experimental data")
uploaded = st.file_uploader("Upload CSV file", type=["csv"])

def demo_data():
    x = np.linspace(0, 1000, 1001)
    y = 0.08 + 0.00003*x + 0.015*np.sin(x/24)
    for mu, amp, sig in [(180, .65, 17), (420, .38, 23), (720, .82, 20)]:
        y += amp*np.exp(-0.5*((x-mu)/sig)**2)
    y += np.random.default_rng(7).normal(0, .008, len(x))
    return pd.DataFrame({"position": x, "signal": y})

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()
else:
    st.warning("No file uploaded. Showing a clearly labelled synthetic example so you can explore the interface.")
    raw = demo_data()

if not {"position", "signal"}.issubset(raw.columns):
    st.error("CSV must contain numeric columns named 'position' and 'signal'.")
    st.stop()

raw["position"] = pd.to_numeric(raw["position"], errors="coerce")
raw["signal"] = pd.to_numeric(raw["signal"], errors="coerce")
raw = raw.dropna(subset=["position", "signal"]).sort_values("position")
if len(raw) < 5:
    st.error("At least five valid data points are required.")
    st.stop()

st.write(f"**Dataset:** {len(raw):,} valid points")
st.dataframe(raw.head(8), use_container_width=True)

st.header("2. Signal processing")
c1, c2, c3 = st.columns(3)
with c1:
    baseline_window = st.slider("Baseline window (points)", 5, min(101, max(5, len(raw)//2*2-1)), min(31, max(5, len(raw)//2*2-1)), step=2)
with c2:
    smooth_window = st.slider("Smoothing window (points)", 1, 31, 5, step=2)
with c3:
    threshold_pct = st.slider("Peak threshold (% of corrected max)", 5, 90, 20)

# Robust rolling-minimum baseline approximation; centered rolling quantile.
signal = raw["signal"].astype(float)
baseline = signal.rolling(window=baseline_window, center=True, min_periods=1).quantile(0.10)
corrected = (signal - baseline).clip(lower=0)
if smooth_window > 1:
    smoothed = corrected.rolling(window=smooth_window, center=True, min_periods=1).mean()
else:
    smoothed = corrected
max_signal = float(smoothed.max()) if len(smoothed) else 0.0
threshold = max_signal * threshold_pct / 100

# Local maxima above threshold, with a simple minimum-separation rule.
y = smoothed.to_numpy()
x = raw["position"].to_numpy()
candidates = [i for i in range(1, len(y)-1) if y[i] >= y[i-1] and y[i] > y[i+1] and y[i] >= threshold]
peaks = []
min_sep = max(3, smooth_window)
for idx in sorted(candidates, key=lambda i: y[i], reverse=True):
    if all(abs(idx-p) >= min_sep for p in peaks):
        peaks.append(idx)
peaks = sorted(peaks)

plot_df = pd.DataFrame({"position": x, "Raw signal": signal, "Corrected & smoothed": smoothed, "Estimated baseline": baseline})
fig = px.line(plot_df, x="position", y=["Raw signal", "Corrected & smoothed", "Estimated baseline"],
              title="Signal trace and baseline correction", template="plotly_dark")
for i in peaks:
    fig.add_scatter(x=[x[i]], y=[y[i]], mode="markers+text", text=[f"Peak {len([p for p in peaks if p<=i])}"],
                    textposition="top center", name="Detected peak", marker=dict(size=10))
st.plotly_chart(fig, use_container_width=True)

st.header("3. Detected features")
if peaks:
    peak_table = pd.DataFrame({
        "Peak": [f"P{i+1}" for i in range(len(peaks))],
        "Position": [float(x[i]) for i in peaks],
        "Corrected intensity": [float(y[i]) for i in peaks],
    })
    peak_table["Relative intensity (%)"] = 100*peak_table["Corrected intensity"]/max_signal if max_signal else 0
    st.dataframe(peak_table.round(4), use_container_width=True)
else:
    peak_table = pd.DataFrame(columns=["Peak", "Position", "Corrected intensity", "Relative intensity (%)"])
    st.warning("No peaks met the current threshold. Adjust the threshold or review the input data.")

st.header("4. Exploratory interpretation")
if len(peaks) > 0:
    st.write(f"The processing pipeline detected **{len(peaks)} candidate peak(s)** above the selected threshold.")
    st.write("Peak positions and relative intensities are descriptive signal features. They are not, by themselves, proof of a specific splice isoform.")
    if len(peaks) >= 2:
        st.write("Multiple peaks may indicate multiple signal components. Their biological identity must be assigned using the experiment's validated reference method.")
    else:
        st.write("A single dominant peak was detected in this trace. Confirm the result with replicate measurements and appropriate controls.")
else:
    st.write("No candidate peaks were detected under the current settings. This may reflect the threshold, signal quality, or the underlying sample.")

st.header("5. Export research report")
summary = [
    "# SPLICE-LENS exploratory analysis report",
    f"- Generated: {datetime.now().isoformat(timespec='minutes')}",
    f"- Project: {project}",
    f"- Comparison type: {sample_group}",
    f"- Input points: {len(raw)}",
    f"- Detected candidate peaks: {len(peaks)}",
    f"- Threshold: {threshold_pct}% of corrected maximum",
    "",
    "## Interpretation and limitations",
    "This report describes computational features extracted from an uploaded signal. Peak detection does not identify splice isoforms without validated biological reference data.",
    "This prototype is not a clinical diagnostic tool and must not be used for patient-care decisions.",
    "",
    "## Peak table",
    peak_table.to_markdown(index=False) if len(peak_table) else "No peaks detected."
]
report = "\n".join(summary)
st.download_button("Download analysis report (.md)", report, file_name="splice_lens_report.md", mime="text/markdown")

csv_out = peak_table.to_csv(index=False).encode("utf-8")
st.download_button("Download detected features (.csv)", csv_out, file_name="splice_lens_peaks.csv", mime="text/csv")

st.divider()
st.caption("SPLICE-LENS MVP | Prototype for research workflow development. Validate every analytical setting against reference measurements before scientific use.")
