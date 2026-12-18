import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from scipy.signal import find_peaks, savgol_filter
from matplotlib.backends.backend_pdf import PdfPages
from io import BytesIO
from datetime import datetime

# ---------------------------------------------------------
# SPLICE_LENS | Premium Dark Research Interface
# ---------------------------------------------------------
st.set_page_config(
    page_title="SPLICE_LENS | RNA Splicing Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Visual theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #061426;
    --panel: #0D2038;
    --panel2: #102943;
    --line: rgba(112, 170, 205, .20);
    --teal: #16D6C2;
    --blue: #39A9FF;
    --purple: #A879FF;
    --text: #ECF6FF;
    --muted: #9BB3C9;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    background:
      radial-gradient(circle at 78% 4%, rgba(24, 125, 190, .16), transparent 28%),
      radial-gradient(circle at 10% 30%, rgba(14, 190, 180, .08), transparent 25%),
      linear-gradient(135deg, #04101F 0%, #071A2E 55%, #061426 100%);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(4, 16, 31, .75); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071629 0%, #0A2037 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * { color: var(--text); }
.block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
h1, h2, h3 { color: var(--text) !important; letter-spacing: -.03em; }
p, label, .stMarkdown { color: #D6E6F3; }
small, .muted { color: var(--muted) !important; }
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(18, 48, 75, .96), rgba(8, 27, 47, .96));
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 17px 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,.16);
}
div[data-testid="stMetricLabel"] { color: #A9C1D5 !important; }
div[data-testid="stMetricValue"] { color: #F4FBFF !important; }
.stButton > button, .stDownloadButton > button {
    border: 1px solid rgba(22,214,194,.55);
    border-radius: 11px;
    background: linear-gradient(100deg, #0C9F9D, #087CB8);
    color: white;
    font-weight: 700;
    min-height: 2.7rem;
    box-shadow: 0 5px 18px rgba(0, 190, 190, .14);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #65F6E7;
    color: white;
    background: linear-gradient(100deg, #11BDB4, #168ED0);
}
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
.stFileUploader section {
    background: #0B2138 !important;
    color: var(--text) !important;
    border-color: var(--line) !important;
}
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #0B2036;
    border: 1px solid var(--line);
    border-radius: 10px 10px 0 0;
    color: #C8D9E8;
    padding: 9px 16px;
}
.stTabs [aria-selected="true"] {
    background: #10364A !important;
    color: #4CE8D8 !important;
    border-bottom: 2px solid var(--teal) !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: var(--line); }
.hero {
    padding: 28px 30px;
    border-radius: 22px;
    border: 1px solid rgba(67, 190, 218, .28);
    background:
      radial-gradient(circle at 80% 20%, rgba(35, 163, 225, .24), transparent 28%),
      linear-gradient(110deg, rgba(10, 37, 61, .98), rgba(8, 24, 45, .92));
    box-shadow: 0 18px 50px rgba(0,0,0,.22);
    margin-bottom: 22px;
}
.eyebrow {
    color: #49E4D6; font-size: .78rem; font-weight: 800;
    letter-spacing: .18em; text-transform: uppercase;
}
.hero-title {
    color: #F3FAFF; font-size: clamp(2.1rem, 4vw, 3.4rem);
    font-weight: 800; letter-spacing: -.055em; margin: 8px 0 4px;
}
.hero-title span { color: #19D6C5; }
.hero-sub { color: #B9D0E2; font-size: 1.05rem; }
.panel {
    background: linear-gradient(145deg, rgba(15, 40, 65, .95), rgba(8, 26, 46, .96));
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 18px 20px;
    min-height: 112px;
}
.panel-title { color: #F1F8FF; font-weight: 700; margin-bottom: 6px; }
.panel-copy { color: #AFC4D6; font-size: .9rem; }
.pill {
    display:inline-block; padding:5px 10px; border-radius:30px;
    color:#5CEBDD; background:rgba(22,214,194,.10);
    border:1px solid rgba(22,214,194,.25); font-size:.75rem; font-weight:700;
}
.brand { font-size: 1.25rem; font-weight: 800; letter-spacing: -.04em; }
.brand span { color: #18D6C5; }
[data-testid="stAlert"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# ---------- Helpers ----------
def style_axis(ax):
    ax.set_facecolor("#0C2036")
    ax.tick_params(colors="#B8CCDD", labelsize=9)
    ax.xaxis.label.set_color("#B8CCDD")
    ax.yaxis.label.set_color("#B8CCDD")
    ax.title.set_color("#F0F7FC")
    for spine in ax.spines.values():
        spine.set_color("#29445D")
    ax.grid(color="#29445D", alpha=.48, linewidth=.7)

def analyze_signal(data, group_name, threshold, smooth, baseline, min_distance):
    data = data.copy()
    data["position"] = pd.to_numeric(data["position"], errors="coerce")
    data["signal"] = pd.to_numeric(data["signal"], errors="coerce")
    data = data.dropna(subset=["position", "signal"])
    data = data.groupby("position", as_index=False)["signal"].mean()
    data = data.sort_values("position")

    x = data["position"].to_numpy()
    y = data["signal"].to_numpy(dtype=float)

    if len(y) < 3:
        raise ValueError(f"{group_name}: insufficient data points (minimum 3).")

    if baseline and len(y) >= 5:
        window = min(101, len(y))
        if window % 2 == 0:
            window -= 1
        corrected = y - pd.Series(y).rolling(
            window, center=True, min_periods=1
        ).quantile(0.10).to_numpy()
        corrected = np.maximum(corrected, 0)
    else:
        corrected = np.maximum(y - np.min(y), 0)

    if smooth and len(y) >= 5:
        window = min(11, len(y))
        if window % 2 == 0:
            window -= 1
        # Savitzky-Golay polynomial order must be smaller than window length.
        polyorder = min(2, window - 1)
        signal = savgol_filter(corrected, window, polyorder)
        signal = np.maximum(signal, 0)
    else:
        signal = corrected

    max_value = float(np.max(signal)) if len(signal) else 0.0
    if max_value <= 0:
        peaks = np.array([], dtype=int)
    else:
        peaks, _ = find_peaks(
            signal,
            height=max_value * threshold / 100,
            distance=min_distance,
            prominence=max_value * 0.02
        )

    peak_table = pd.DataFrame({
        "Position": x[peaks],
        "Corrected intensity": signal[peaks],
        "Relative intensity (%)": (
            signal[peaks] / max_value * 100 if max_value > 0 else []
        )
    })

    return {
        "group": str(group_name), "x": x, "raw": y,
        "signal": signal, "peaks": peaks, "table": peak_table,
        "count": len(peaks), "maximum": max_value,
        "input_points": len(x)
    }

def make_comparison_figure(results):
    fig, ax = plt.subplots(figsize=(14, 6.2))
    fig.patch.set_facecolor("#08182A")
    palette = ["#19D6C5", "#48A9FF", "#A879FF", "#F4B860"]
    for i, result in enumerate(results):
        color = palette[i % len(palette)]
        ax.plot(result["x"], result["signal"], color=color, linewidth=2.2,
                label=result["group"])
        if len(result["peaks"]):
            ax.scatter(result["x"][result["peaks"]],
                       result["signal"][result["peaks"]],
                       color=color, edgecolor="#F3FAFF", linewidth=.5,
                       s=48, zorder=4)
    ax.set_title("Splicing Signal Profile", loc="left", fontsize=14, pad=14)
    ax.set_xlabel("Position")
    ax.set_ylabel("Corrected intensity")
    style_axis(ax)
    ax.legend(facecolor="#102943", edgecolor="#29445D",
              labelcolor="#EAF5FF")
    fig.tight_layout()
    return fig

def style_dark_table(dataframe):
    """Apply a dark, high-contrast style to tables where Streamlit supports Styler."""
    return (dataframe.style
            .set_properties(**{
                "background-color": "#0D2038",
                "color": "#EAF5FF",
                "border-color": "#29445D",
                "text-align": "left"
            })
            .set_table_styles([
                {"selector": "th", "props": [
                    ("background-color", "#12334D"),
                    ("color", "#5CEBDD"),
                    ("border-color", "#29445D"),
                    ("font-weight", "700")
                ]},
                {"selector": "td", "props": [
                    ("border-color", "#29445D")
                ]}
            ]))

def match_candidate_peaks(results, tolerance):
    """
    Match peaks between two groups by nearest position, one-to-one.
    This is a signal-level proximity comparison, not splice-event annotation.
    """
    if len(results) != 2:
        return None, "Peak matching currently requires exactly two groups."

    # Prefer WT as the reference when labels are recognizable.
    labels = [str(r["group"]).strip().lower() for r in results]
    wt_idx = next((i for i, label in enumerate(labels)
                   if label in {"wt", "wildtype", "wild_type", "control"}), 0)
    other_idx = 1 - wt_idx
    reference, comparison = results[wt_idx], results[other_idx]

    ref_table = reference["table"].copy().reset_index(drop=True)
    cmp_table = comparison["table"].copy().reset_index(drop=True)

    if ref_table.empty and cmp_table.empty:
        return pd.DataFrame(), None

    # Generate all possible pairs within tolerance, then greedily select
    # the closest pairs without reusing either peak.
    candidate_pairs = []
    for i, ref_peak in ref_table.iterrows():
        for j, cmp_peak in cmp_table.iterrows():
            distance = abs(float(ref_peak["Position"]) -
                           float(cmp_peak["Position"]))
            if distance <= tolerance:
                candidate_pairs.append((distance, i, j))
    candidate_pairs.sort(key=lambda item: item[0])

    used_ref, used_cmp = set(), set()
    rows = []
    for distance, i, j in candidate_pairs:
        if i in used_ref or j in used_cmp:
            continue
        used_ref.add(i)
        used_cmp.add(j)
        ref_peak, cmp_peak = ref_table.iloc[i], cmp_table.iloc[j]
        ref_intensity = float(ref_peak["Corrected intensity"])
        cmp_intensity = float(cmp_peak["Corrected intensity"])
        delta = cmp_intensity - ref_intensity
        pct_change = (delta / ref_intensity * 100) if ref_intensity else np.nan
        rows.append({
            "Match status": "Matched by position",
            f"{reference['group']} position": float(ref_peak["Position"]),
            f"{comparison['group']} position": float(cmp_peak["Position"]),
            "Position difference": float(cmp_peak["Position"] - ref_peak["Position"]),
            f"{reference['group']} intensity": ref_intensity,
            f"{comparison['group']} intensity": cmp_intensity,
            "Intensity difference": delta,
            "Intensity change (%)": pct_change
        })

    for i, ref_peak in ref_table.iterrows():
        if i not in used_ref:
            rows.append({
                "Match status": f"{reference['group']} only",
                f"{reference['group']} position": float(ref_peak["Position"]),
                f"{comparison['group']} position": np.nan,
                "Position difference": np.nan,
                f"{reference['group']} intensity": float(ref_peak["Corrected intensity"]),
                f"{comparison['group']} intensity": np.nan,
                "Intensity difference": np.nan,
                "Intensity change (%)": np.nan
            })

    for j, cmp_peak in cmp_table.iterrows():
        if j not in used_cmp:
            rows.append({
                "Match status": f"{comparison['group']} only",
                f"{reference['group']} position": np.nan,
                f"{comparison['group']} position": float(cmp_peak["Position"]),
                "Position difference": np.nan,
                f"{reference['group']} intensity": np.nan,
                f"{comparison['group']} intensity": float(cmp_peak["Corrected intensity"]),
                "Intensity difference": np.nan,
                "Intensity change (%)": np.nan
            })

    matched = pd.DataFrame(rows)
    if not matched.empty:
        order = {"Matched by position": 0,
                 f"{reference['group']} only": 1,
                 f"{comparison['group']} only": 2}
        matched["_order"] = matched["Match status"].map(order).fillna(3)
        matched = matched.sort_values(
            ["_order", f"{reference['group']} position",
             f"{comparison['group']} position"],
            na_position="last"
        ).drop(columns="_order").reset_index(drop=True)
    return matched, None



def build_signal_interpretation(results, matched_table):
    """Create cautious, descriptive text from signal-level peak comparisons only."""
    if len(results) != 2 or matched_table is None or matched_table.empty:
        return None

    labels = [str(r["group"]).strip().lower() for r in results]
    ref_idx = next((i for i, label in enumerate(labels)
                    if label in {"wt", "wildtype", "wild_type", "control"}), 0)
    cmp_idx = 1 - ref_idx
    reference, comparison = results[ref_idx], results[cmp_idx]

    ref_pos_col = f"{reference['group']} position"
    cmp_pos_col = f"{comparison['group']} position"
    ref_int_col = f"{reference['group']} intensity"
    cmp_int_col = f"{comparison['group']} intensity"

    matched = matched_table[
        matched_table["Match status"] == "Matched by position"
    ].copy()
    ref_only = int((matched_table["Match status"] == f"{reference['group']} only").sum())
    cmp_only = int((matched_table["Match status"] == f"{comparison['group']} only").sum())

    summary = {
        "reference_group": reference["group"],
        "comparison_group": comparison["group"],
        "matched_count": len(matched),
        "reference_only": ref_only,
        "comparison_only": cmp_only,
        "median_intensity_change_pct": None,
        "largest_change": None,
        "matched_details": []
    }

    if not matched.empty:
        matched["__abs_change"] = matched["Intensity change (%)"].abs()
        valid_pct = matched["Intensity change (%)"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if not valid_pct.empty:
            summary["median_intensity_change_pct"] = float(valid_pct.median())

        largest = matched.loc[matched["__abs_change"].idxmax()]
        pct = largest["Intensity change (%)"]
        summary["largest_change"] = {
            "reference_position": float(largest[ref_pos_col]),
            "comparison_position": float(largest[cmp_pos_col]),
            "change_pct": float(pct) if pd.notna(pct) else None,
            "direction": "higher" if pd.notna(pct) and pct > 0
                         else "lower" if pd.notna(pct) and pct < 0
                         else "unchanged"
        }

        for _, row in matched.iterrows():
            pct = row["Intensity change (%)"]
            summary["matched_details"].append({
                "reference_position": float(row[ref_pos_col]),
                "comparison_position": float(row[cmp_pos_col]),
                "position_delta": float(row["Position difference"]),
                "intensity_change_pct": float(pct) if pd.notna(pct) else None
            })

    return summary


def pdf_safe_filename(filename):
    """Return a readable ASCII fallback for PDF fonts without Arabic shaping support."""
    raw = str(filename or "Uploaded CSV")
    # Keep common ASCII filename characters; avoid displaying broken glyphs.
    ascii_name = re.sub(r"[^A-Za-z0-9._() -]+", "_", raw).strip(" ._")
    return ascii_name if ascii_name else "Non-Latin filename (original CSV)"

def draw_dna_mark(fig, x=0.105, y=0.885, height=0.105):
    """Draw a small vector DNA helix mark; no emoji or external image required."""
    t = np.linspace(0, 4 * np.pi, 160)
    yy = y + (t / (4 * np.pi) - 0.5) * height
    xx1 = x + 0.022 * np.sin(t)
    xx2 = x - 0.022 * np.sin(t)
    fig.add_artist(plt.Line2D(xx1, yy, color="#087F8C", linewidth=2.0,
                              transform=fig.transFigure, solid_capstyle="round"))
    fig.add_artist(plt.Line2D(xx2, yy, color="#39A9FF", linewidth=2.0,
                              transform=fig.transFigure, solid_capstyle="round"))
    for k in range(0, len(t), 10):
        fig.add_artist(plt.Line2D([xx1[k], xx2[k]], [yy[k], yy[k]],
                                  color="#83C9D2", linewidth=0.8, alpha=0.8,
                                  transform=fig.transFigure))

def create_pdf(results, threshold, smooth, baseline, min_distance,
               match_tolerance=8, source_filename="Uploaded CSV"):
    """
    Create an illustrated academic-style report with plain-language explanations
    directly below each figure/table. Interpretation remains signal-level only.
    """
    output = BytesIO()
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    report_filename = pdf_safe_filename(source_filename)

    matched_table = None
    interpretation = None
    if len(results) == 2:
        matched_table, _ = match_candidate_peaks(results, match_tolerance)
        if matched_table is not None and not matched_table.empty:
            interpretation = build_signal_interpretation(results, matched_table)

    navy = "#10243A"
    teal = "#087F8C"
    muted = "#526579"
    pale = "#EAF3F7"
    line = "#D7E2EA"

    def add_page_title(fig, eyebrow, title, subtitle=None):
        fig.text(0.055, 0.955, eyebrow.upper(), fontsize=8, color=teal,
                 weight="bold", va="top")
        fig.text(0.055, 0.918, title, fontsize=19, color=navy,
                 weight="bold", va="top")
        if subtitle:
            fig.text(0.055, 0.875, subtitle, fontsize=9, color=muted, va="top")

    def add_footer(fig, page_no):
        fig.text(0.055, 0.025, "SPLICE_LENS  |  RESEARCH PROTOTYPE",
                 fontsize=7, color=muted)
        fig.text(0.945, 0.025, f"{page_no}",
                 fontsize=7, color=muted, ha="right")

    def add_explanation(fig, heading, paragraphs, y=0.20):
        fig.text(0.075, y, heading, fontsize=10, color=teal,
                 weight="bold", va="top")
        fig.text(0.075, y - 0.035, "\n\n".join(paragraphs),
                 fontsize=8.4, color=navy, va="top", linespacing=1.45,
                 wrap=True)

    with PdfPages(output) as pdf:
        page_no = 1

        # PAGE 1 — Cover and executive summary.
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        # Premium teal accent rail and custom vector DNA identity mark.
        fig.add_artist(plt.Rectangle((0, 0), 0.022, 1,
                                     transform=fig.transFigure,
                                     color=teal, zorder=0))
        draw_dna_mark(fig, x=0.105, y=0.895, height=0.085)
        fig.text(0.16, 0.905, "SPLICE_LENS", fontsize=27,
                 color=navy, weight="bold", va="center")
        fig.text(0.162, 0.866, "RNA SPLICING ANALYTICS",
                 fontsize=9, color=teal, weight="bold", va="center")
        fig.add_artist(plt.Line2D([0.07, 0.93], [0.825, 0.825],
                                  color=teal, linewidth=2))
        fig.text(0.07, 0.725, "RESEARCH ANALYSIS REPORT",
                 fontsize=17, color=navy, weight="bold")
        fig.text(0.07, 0.685, "Signal comparison and candidate peak assessment",
                 fontsize=10, color=muted)
        fig.text(0.07, 0.625, f"Input dataset: {report_filename}",
                 fontsize=9, color=navy)
        fig.text(0.07, 0.595, f"Generated: {generated_at}",
                 fontsize=9, color=navy)

        # Summary cards represented as clean text panels.
        y = 0.51
        fig.text(0.07, y, "EXECUTIVE SUMMARY", fontsize=11,
                 color=teal, weight="bold")
        summary_lines = []
        for result in results:
            summary_lines.append(
                f"{result['group']}: {result['count']} candidate peaks detected "
                f"from {result['input_points']} cleaned input points; "
                f"maximum corrected intensity = {result['maximum']:.3f}."
            )
        if interpretation:
            summary_lines.extend([
                f"Position-matched pairs: {interpretation['matched_count']}.",
                f"{interpretation['reference_group']}-only candidates: "
                f"{interpretation['reference_only']}; "
                f"{interpretation['comparison_group']}-only candidates: "
                f"{interpretation['comparison_only']}."
            ])
            median = interpretation["median_intensity_change_pct"]
            if median is not None:
                summary_lines.append(
                    f"Median intensity change ({interpretation['comparison_group']} vs "
                    f"{interpretation['reference_group']}): {median:+.2f}%."
                )
        fig.text(0.07, 0.465, "\n\n".join(summary_lines),
                 fontsize=9, color=navy, va="top", linespacing=1.5, wrap=True)

        fig.text(0.07, 0.245, "HOW TO READ THIS REPORT", fontsize=10,
                 color=teal, weight="bold")
        fig.text(
            0.07, 0.21,
            "The report describes processed signal profiles and algorithmically detected "
            "candidate peaks. Position-based matching is a numerical comparison only; "
            "it does not identify transcripts, splice junctions, or isoforms.",
            fontsize=8.5, color=muted, va="top", wrap=True, linespacing=1.5
        )
        fig.text(0.07, 0.115, "Research prototype • Not for clinical diagnosis",
                 fontsize=8, color=muted)
        add_footer(fig, page_no)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        page_no += 1

        # PAGE 2 — Contents and report navigation.
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        add_page_title(
            fig, "REPORT GUIDE", "Contents and analysis overview",
            "A quick guide to the sections included in this research report."
        )
        contents = [
            ("Executive summary", "1"),
            ("WT and Variant signal profiles", "3"),
        ]
        # Page 2 is this contents page; the signal plot follows on page 3.
        next_page = 4
        if matched_table is not None and not matched_table.empty:
            contents.append(("Candidate peak correspondence", str(next_page)))
            next_page += 1
        for result in results:
            contents.append((f"{result['group']} candidate peak details", str(next_page)))
            next_page += 1
        contents.append(("Analysis settings and scientific limitations", str(next_page)))

        y = 0.77
        for section_name, page_label in contents:
            fig.text(0.09, y, section_name, fontsize=11, color=navy, va="center")
            fig.add_artist(plt.Line2D([0.56, 0.87], [y, y],
                                      color=line, linewidth=0.8, linestyle=(0, (2, 2))))
            fig.text(0.91, y, page_label, fontsize=11, color=teal,
                     weight="bold", ha="right", va="center")
            y -= 0.075

        # Reproducibility snapshot.
        fig.add_artist(plt.Rectangle((0.08, 0.20), 0.84, 0.19,
                                     transform=fig.transFigure,
                                     facecolor=pale, edgecolor=line, linewidth=0.8))
        fig.text(0.11, 0.35, "ANALYSIS SETTINGS", fontsize=9,
                 color=teal, weight="bold")
        fig.text(
            0.11, 0.305,
            f"Peak threshold: {threshold}%    |    Smoothing: {'On' if smooth else 'Off'}    |    "
            f"Baseline correction: {'On' if baseline else 'Off'}",
            fontsize=8.2, color=navy
        )
        fig.text(0.11, 0.265,
                 f"Minimum peak distance: {min_distance}    |    Matching tolerance: ±{match_tolerance}",
                 fontsize=8.2, color=navy)
        fig.text(0.08, 0.12,
                 "Page numbering refers to this generated report. Sections may vary depending on the uploaded groups.",
                 fontsize=8, color=muted, wrap=True)
        add_footer(fig, page_no)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        page_no += 1

        # PAGE 3 — Signal plot with interpretation guide.
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
        add_page_title(
            fig, "01 / Signal visualization", "WT and Variant signal profiles",
            "Processed signal curves and detected candidate peak locations."
        )
        chart_fig = make_comparison_figure(results)
        chart_fig.canvas.draw()
        # Copy the plot as a high-resolution image into the report page.
        import io
        image_buffer = io.BytesIO()
        chart_fig.savefig(image_buffer, format="png", dpi=180,
                          bbox_inches="tight", facecolor=chart_fig.get_facecolor())
        image_buffer.seek(0)
        chart_image = plt.imread(image_buffer)
        plt.close(chart_fig)
        ax_img = fig.add_axes([0.055, 0.36, 0.89, 0.46])
        ax_img.imshow(chart_image)
        ax_img.axis("off")
        # Data-grounded figure notes: describe visible signal features without assigning splice identity.
        figure_notes = [
            "The horizontal axis represents the position coordinate in the uploaded CSV; the vertical axis represents corrected signal intensity. Each curve corresponds to one group, and markers indicate detected candidate local maxima."
        ]
        if len(results) == 2:
            ordered = results
            if interpretation:
                ref_label = interpretation["reference_group"]
                cmp_label = interpretation["comparison_group"]
                ref_result = next((r for r in results if str(r["group"]) == str(ref_label)), results[0])
                cmp_result = next((r for r in results if str(r["group"]) == str(cmp_label)), results[1])
                figure_notes.append(
                    f"In this analysis, {ref_label} has {ref_result['count']} candidate peaks and "
                    f"{cmp_label} has {cmp_result['count']}. The position-matching procedure paired "
                    f"{interpretation['matched_count']} candidate peak(s) within the selected tolerance; "
                    f"{interpretation['reference_only']} candidate(s) were found only in {ref_label} and "
                    f"{interpretation['comparison_only']} only in {cmp_label}."
                )
                if interpretation["largest_change"] is not None:
                    largest = interpretation["largest_change"]
                    if largest["change_pct"] is not None:
                        figure_notes.append(
                            f"The largest absolute intensity difference among matched candidates was "
                            f"{abs(largest['change_pct']):.1f}% at reference position "
                            f"{largest['reference_position']:.2f} and comparison position "
                            f"{largest['comparison_position']:.2f} ({largest['direction']} in "
                            f"{cmp_label} relative to {ref_label})."
                        )
        figure_notes.append(
            "Scientific interpretation: these are descriptive signal-level observations. "
            "A peak or a position match is not evidence by itself of an exon, splice junction, "
            "transcript, isoform, or causal biological effect. Biological conclusions require "
            "appropriate transcript/genome annotation and independent validation."
        )
        add_explanation(
            fig, "Figure interpretation and reading guide",
            figure_notes,
            y=0.29
        )
        add_footer(fig, page_no)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        page_no += 1

        # PAGE 3 — Matching table plus direct explanation.
        if matched_table is not None and not matched_table.empty:
            fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
            add_page_title(
                fig, "02 / Peak matching", "Candidate peak correspondence",
                f"One-to-one nearest-position matching with tolerance ±{match_tolerance} position units."
            )
            display_table = matched_table.copy().replace({np.nan: "—"}).round(3)
            ax = fig.add_axes([0.045, 0.47, 0.91, 0.30])
            ax.axis("off")
            table = ax.table(
                cellText=display_table.astype(str).values,
                colLabels=display_table.columns.tolist(),
                cellLoc="center", colLoc="center", loc="center"
            )
            table.auto_set_font_size(False)
            table.set_fontsize(6.8)
            table.scale(1, 1.65)
            for (r, c), cell in table.get_celld().items():
                cell.set_edgecolor(line)
                if r == 0:
                    cell.set_facecolor(navy)
                    cell.get_text().set_color("white")
                    cell.get_text().set_weight("bold")
                else:
                    cell.set_facecolor("#F2F7FA" if r % 2 == 0 else "white")
                    cell.get_text().set_color(navy)

            ref = interpretation["reference_group"] if interpretation else "Reference"
            comp = interpretation["comparison_group"] if interpretation else "Comparison"
            add_explanation(
                fig, "How to read the matching table",
                [
                    "'Matched by position' means that two detected peaks were paired because their positions were within the chosen tolerance. 'WT only' or 'Variant only' means no partner peak was found within that tolerance; it does not prove that a splice event was gained or lost.",
                    f"'Position difference' is the {comp} position minus the {ref} position. 'Intensity difference' is the {comp} corrected intensity minus the {ref} corrected intensity. 'Intensity change (%)' expresses that difference relative to the {ref} intensity. These are descriptive signal metrics, not statistical significance tests."
                ],
                y=0.39
            )
            add_footer(fig, page_no)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            page_no += 1

        # One page per group: candidate table plus column definitions.
        for result in results:
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            add_page_title(
                fig, "03 / Candidate peak details",
                f"{result['group']} candidate peak table",
                f"{result['count']} candidate peaks detected in this group."
            )
            peak_table = result["table"].copy().round(4)
            ax = fig.add_axes([0.08, 0.58, 0.84, 0.19])
            ax.axis("off")
            if peak_table.empty:
                ax.text(0.02, 0.5, "No candidate peaks met the selected detection settings.",
                        color=muted, fontsize=10)
            else:
                table = ax.table(
                    cellText=peak_table.astype(str).values,
                    colLabels=peak_table.columns.tolist(),
                    cellLoc="center", colLoc="center", loc="center"
                )
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                table.scale(1, 1.8)
                for (r, c), cell in table.get_celld().items():
                    cell.set_edgecolor(line)
                    if r == 0:
                        cell.set_facecolor(navy)
                        cell.get_text().set_color("white")
                        cell.get_text().set_weight("bold")
                    else:
                        cell.set_facecolor("#F2F7FA" if r % 2 == 0 else "white")
                        cell.get_text().set_color(navy)

            add_explanation(
                fig, "How to read the candidate peak table",
                [
                    "'Position' identifies the location of the detected local maximum along the uploaded signal axis. It is only a coordinate in the input data unless the dataset provides a validated biological mapping.",
                    "'Corrected intensity' is the signal value after the selected baseline correction and smoothing steps. 'Relative intensity (%)' expresses each peak relative to the largest corrected peak in the same group; the highest peak is therefore 100%.",
                    "A candidate peak is an algorithmic signal feature. It should not be interpreted as an exon, splice junction, transcript, or isoform without appropriate annotation and independent validation."
                ],
                y=0.48
            )
            add_footer(fig, page_no)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            page_no += 1

        # Final page — methods and limitations.
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        add_page_title(
            fig, "04 / Methods and transparency", "Analysis settings and scientific limitations",
            "Parameters used to generate the outputs in this report."
        )
        method_lines = [
            f"Peak threshold: {threshold}%",
            f"Savitzky-Golay smoothing: {'Enabled' if smooth else 'Disabled'}",
            f"Baseline correction: {'Enabled' if baseline else 'Disabled'}",
            f"Minimum peak distance: {min_distance} input position units",
            f"Peak matching tolerance: ±{match_tolerance} input position units",
            "",
            "Processing overview",
            "Input position and signal values are converted to numeric values; invalid rows are removed; duplicate positions are averaged; and data are sorted by position. Optional baseline correction and smoothing are applied before local-peak detection.",
            "",
            "Scientific limitations",
            "The outputs are exploratory signal-processing summaries. No transcript annotation, splice-junction identification, differential-expression model, replicate-aware statistical test, or multiple-testing correction is performed by this signal workflow.",
            "Peak proximity and intensity differences do not establish splice-event identity, biological causation, pathogenicity, or statistical significance. Interpretation requires suitable biological metadata, replicate samples, validated reference methods, and independent experimental evidence.",
            "",
            "Reproducibility",
            f"Input file: {report_filename}",
            f"Report generated: {generated_at}",
            "Retain the original input CSV and parameter settings when reproducing this analysis."
        ]
        fig.text(0.07, 0.79, "\n".join(method_lines), fontsize=9,
                 color=navy, va="top", linespacing=1.55, wrap=True)
        add_footer(fig, page_no)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    output.seek(0)
    return output.getvalue()

def section_header(kicker, title, subtitle=None):
    st.markdown(f"""
    <div style="margin: 8px 0 20px">
      <div class="eyebrow">{kicker}</div>
      <h1 style="margin:4px 0 2px">{title}</h1>
      {f'<div class="hero-sub">{subtitle}</div>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:12px 0 22px">
      <div style="font-size:2.8rem;filter:drop-shadow(0 0 12px #12D9D0)">🧬</div>
      <div class="brand">SPLICE<span>_LENS</span></div>
      <div style="font-size:.76rem;color:#91AFC7;margin-top:4px">RNA SPLICING ANALYTICS</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">WORKSPACE</div>', unsafe_allow_html=True)
    pages = ["Dashboard", "Analyze Data", "Comparison", "Research Reports", "About"]
    requested_page = st.session_state.pop("nav_target", "Dashboard")
    page = st.radio(
        "Navigation",
        pages,
        index=pages.index(requested_page) if requested_page in pages else 0,
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown('<div class="eyebrow">ANALYSIS PARAMETERS</div>', unsafe_allow_html=True)
    threshold = st.slider("Peak threshold (%)", 1, 100, 20)
    smooth = st.toggle("Savitzky-Golay smoothing", value=True)
    baseline = st.toggle("Baseline correction", value=True)
    min_distance = st.slider("Minimum peak distance", 1, 100, 10)
    match_tolerance = st.slider(
        "Peak matching tolerance (position units)", 1, 30, 8,
        help="Maximum position difference allowed for a one-to-one candidate-peak match."
    )
    st.markdown("---")
    st.caption("Research prototype • Exploratory signal analysis")

# ---------- Header ----------
top_left, top_right = st.columns([5, 1])
with top_left:
    st.markdown(
        '<div style="color:#9BB3C9;font-size:.82rem;letter-spacing:.08em">'
        'RESEARCH WORKSPACE&nbsp; / &nbsp;RNA SPLICING</div>',
        unsafe_allow_html=True
    )
with top_right:
    st.markdown('<div style="text-align:right"><span class="pill">● SYSTEM READY</span></div>',
                unsafe_allow_html=True)

# ---------- Dashboard ----------
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">ADVANCED RNA SPLICING ANALYTICS</div>
      <div class="hero-title">SPLICE<span>_LENS</span></div>
      <div class="hero-sub">Explore signal patterns. Compare conditions. Generate research-ready summaries.</div>
      <div style="margin-top:16px;color:#9FBBD0;font-size:.92rem">
        A focused workspace for exploratory splicing-signal analysis.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Workspace overview")
    a, b, c = st.columns(3)
    a.metric("Analysis mode", "Signal profiling")
    b.metric("Input format", "CSV")
    c.metric("Supported groups", "WT / Variant*")
    st.caption("*Group labels are read from the uploaded CSV. The platform does not assume biological identity beyond those labels.")

    st.markdown("### Quick actions")
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown('<div class="panel"><div class="panel-title">⬆ Upload data</div><div class="panel-copy">Import a CSV containing position and signal columns.</div></div>', unsafe_allow_html=True)
        if st.button("Open Analyze Data", key="go_analyze", use_container_width=True):
            st.session_state["nav_target"] = "Analyze Data"
            st.rerun()
    with q2:
        st.markdown('<div class="panel"><div class="panel-title">⚖ Compare conditions</div><div class="panel-copy">Review signal profiles and candidate peak summaries.</div></div>', unsafe_allow_html=True)
        if st.button("Open Comparison", key="go_compare", use_container_width=True):
            st.session_state["nav_target"] = "Comparison"
            st.rerun()
    with q3:
        st.markdown('<div class="panel"><div class="panel-title">▤ Research report</div><div class="panel-copy">Export analysis settings, plots, and peak summaries.</div></div>', unsafe_allow_html=True)
        if st.button("Open Reports", key="go_reports", use_container_width=True):
            st.session_state["nav_target"] = "Research Reports"
            st.rerun()

    st.info("To begin, open **Analyze Data** and upload your CSV file. No results or performance metrics are fabricated on this dashboard.")

# ---------- Analyze Data ----------
elif page == "Analyze Data":
    section_header("DATA INPUT", "Analyze your splicing signals",
                   "Upload a CSV file and configure the exploratory peak-detection workflow.")
    uploaded_file = st.file_uploader("Upload experimental CSV", type=["csv"],
                                     help="Required columns: position, signal. Optional group column: condition, group, sample_type, or genotype.")
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            required = {"position", "signal"}
            if not required.issubset(df.columns):
                st.error("CSV must contain columns named position and signal.")
                st.stop()

            group_col = next((c for c in ["condition", "group", "sample_type", "genotype"]
                              if c in df.columns), None)
            groups = list(df[group_col].dropna().unique()) if group_col else ["WT"]

            st.markdown("#### Data preview")
            st.dataframe(df.head(10), use_container_width=True, hide_index=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Rows imported", f"{len(df):,}")
            m2.metric("Groups detected", len(groups))
            m3.metric("Grouping column", group_col if group_col else "Not provided")

            if st.button("Run signal analysis", type="primary", use_container_width=True):
                results = []
                for group in groups:
                    subset = df[df[group_col] == group] if group_col else df
                    results.append(analyze_signal(
                        subset, str(group), threshold, smooth, baseline, min_distance
                    ))
                st.session_state["splice_results"] = results
                st.session_state["splice_settings"] = {
                    "threshold": threshold, "smooth": smooth,
                    "baseline": baseline, "min_distance": min_distance,
                    "match_tolerance": match_tolerance
                }
                st.session_state["splice_filename"] = uploaded_file.name
                st.success("Analysis completed. Open Comparison or Research Reports to review the output.")
        except Exception as error:
            st.error(f"Could not process this CSV: {error}")
    else:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Expected CSV structure</div>
          <div class="panel-copy">Use one row per position and signal measurement. An optional group column can identify conditions such as WT and Variant.</div>
        </div>
        """, unsafe_allow_html=True)
        st.code("position,signal,condition\n0,12.4,WT\n1,13.1,WT\n0,10.2,Variant\n1,11.5,Variant", language="csv")

# ---------- Comparison ----------
elif page == "Comparison":
    section_header("RESULTS EXPLORER", "Signal comparison",
                   "Compare processed signal profiles and inspect candidate peaks.")
    results = st.session_state.get("splice_results")
    if not results:
        st.warning("No analysis results yet. Upload a CSV and run the analysis first.")
    else:
        st.caption(f"Source file: {st.session_state.get('splice_filename', 'Uploaded CSV')}")
        fig = make_comparison_figure(results)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("### Group summaries")
        cols = st.columns(min(len(results), 4))
        for i, result in enumerate(results):
            with cols[i % len(cols)]:
                st.metric(f"{result['group']} · candidate peaks", result["count"])
                st.caption(f"Maximum corrected intensity: {result['maximum']:.3f}")

        st.markdown("### Peak matching analysis")
        st.caption(
            "Candidate peaks are paired one-to-one by nearest position within the selected tolerance. "
            "This is a signal-level comparison, not proof that two peaks represent the same splice event."
        )
        if len(results) == 2:
            matched_table, match_error = match_candidate_peaks(results, match_tolerance)
            if match_error:
                st.info(match_error)
            elif matched_table is not None and not matched_table.empty:
                matched_count = int((matched_table["Match status"] == "Matched by position").sum())
                left_only = int(matched_table["Match status"].str.endswith(" only").sum())
                mm1, mm2, mm3 = st.columns(3)
                mm1.metric("Position-matched pairs", matched_count)
                mm2.metric("Unmatched candidates", left_only)
                mm3.metric("Matching tolerance", f"±{match_tolerance}")
                st.dataframe(
                    style_dark_table(matched_table.round(3)),
                    use_container_width=True,
                    hide_index=True,
                    height=min(380, 42 * (len(matched_table) + 1))
                )
                st.download_button(
                    "Download peak matching results",
                    matched_table.to_csv(index=False).encode("utf-8"),
                    file_name="SPLICE_LENS_peak_matching.csv",
                    mime="text/csv",
                    key="download_peak_matching"
                )
            else:
                st.info("No candidate peaks were detected for matching.")
        else:
            st.info("Peak matching is available when exactly two groups are present.")

        st.markdown("### Automated signal interpretation")
        st.caption(
            "A descriptive summary of the detected signal features. "
            "It does not infer splice isoforms, splice events, pathogenicity, or biological causation."
        )
        if len(results) == 2 and matched_table is not None and not matched_table.empty:
            interpretation = build_signal_interpretation(results, matched_table)
            ref_name = interpretation["reference_group"]
            cmp_name = interpretation["comparison_group"]

            i1, i2, i3 = st.columns(3)
            i1.metric("Position-matched pairs", interpretation["matched_count"])
            i2.metric(f"{ref_name}-only peaks", interpretation["reference_only"])
            i3.metric(f"{cmp_name}-only peaks", interpretation["comparison_only"])

            if interpretation["median_intensity_change_pct"] is not None:
                st.metric(
                    f"Median intensity change ({cmp_name} vs {ref_name})",
                    f"{interpretation['median_intensity_change_pct']:+.1f}%"
                )
            else:
                st.info("No finite intensity-change values were available for the matched peaks.")

            largest = interpretation["largest_change"]
            if largest:
                direction = largest["direction"]
                pct = largest["change_pct"]
                if pct is not None:
                    st.write(
                        f"The largest absolute intensity change among position-matched pairs "
                        f"was **{abs(pct):.1f}% ({direction})**, comparing position "
                        f"**{largest['reference_position']:.0f}** in {ref_name} with "
                        f"**{largest['comparison_position']:.0f}** in {cmp_name}."
                    )

            if interpretation["reference_only"] or interpretation["comparison_only"]:
                st.write(
                    f"Unmatched detected candidates: **{interpretation['reference_only']}** "
                    f"found only in {ref_name}, and **{interpretation['comparison_only']}** "
                    f"found only in {cmp_name}, under the current peak-detection settings "
                    f"and matching tolerance."
                )
            else:
                st.write("All detected candidate peaks were paired within the selected tolerance.")

            with st.expander("Interpretation scope and limitations"):
                st.markdown(
                    "- Matching is based only on proximity of signal-peak positions.\\n"
                    "- Peak intensity differences are descriptive and depend on preprocessing and thresholds.\\n"
                    "- An unmatched peak is not proof of a newly created or lost splice event.\\n"
                    "- Biological interpretation requires transcript/event annotation, suitable controls, "
                    "replicates, and independent validation."
                )
        else:
            st.info("Automated interpretation requires exactly two groups and at least one detected candidate peak.")

        st.markdown("### Candidate peak overview")
        overview_parts = []
        for result in results:
            if not result["table"].empty:
                part = result["table"].copy()
                part.insert(0, "Group", result["group"])
                overview_parts.append(part)
        if overview_parts:
            overview = pd.concat(overview_parts, ignore_index=True)
            overview = overview.sort_values(["Group", "Position"])
            st.dataframe(style_dark_table(overview), use_container_width=True,
                         hide_index=True, height=min(360, 38 * (len(overview) + 1)))
        else:
            st.info("No candidate peaks were detected in the current groups.")

        st.markdown("### Candidate peak tables")
        for idx, result in enumerate(results):
            with st.expander(f"{result['group']} — {result['count']} candidate peaks", expanded=True):
                if result["table"].empty:
                    st.info("No candidate peaks met the current detection settings.")
                else:
                    st.dataframe(style_dark_table(result["table"]),
                                 use_container_width=True, hide_index=True)
                    st.download_button(
                        f"Download {result['group']} peak table",
                        result["table"].to_csv(index=False).encode("utf-8"),
                        file_name=f"{result['group']}_candidate_peaks.csv",
                        mime="text/csv",
                        key=f"download_{idx}_{result['group']}"
                    )

        st.warning("Candidate peaks are signal features only. They do not identify splice isoforms or prove a biological effect.")

# ---------- Reports ----------
elif page == "Research Reports":
    section_header("EXPORT CENTER", "Research reports",
                   "Generate a reproducible summary of the current exploratory analysis.")
    results = st.session_state.get("splice_results")
    if not results:
        st.warning("Run an analysis before generating a report.")
    else:
        settings = st.session_state.get("splice_settings", {})
        st.markdown("#### Report contents")
        st.markdown(
            "- Processed signal comparison plot\\n"
            "- Reproducibility metadata and analysis settings\\n"
            "- Candidate peak counts and maximum corrected intensities\\n"
            "- Peak-matching table and unmatched candidates (when two groups are available)\\n"
            "- Automated descriptive signal interpretation\\n"
            "- Candidate peak tables for each group\\n"
            "- Scientific scope and limitations"
        )
        st.markdown("#### Analysis settings")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Threshold", f"{settings.get('threshold', threshold)}%")
        s2.metric("Smoothing", "On" if settings.get("smooth", smooth) else "Off")
        s3.metric("Baseline correction", "On" if settings.get("baseline", baseline) else "Off")
        s4.metric("Minimum distance", settings.get("min_distance", min_distance))
        if len(results) == 2:
            report_matches, _ = match_candidate_peaks(
                results, settings.get("match_tolerance", match_tolerance)
            )
            if report_matches is not None and not report_matches.empty:
                st.markdown("#### Peak matching preview")
                st.dataframe(
                    style_dark_table(report_matches.round(3)),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "Download report matching table (CSV)",
                    report_matches.to_csv(index=False).encode("utf-8"),
                    file_name="SPLICE_LENS_report_peak_matching.csv",
                    mime="text/csv",
                    key="report_matching_csv"
                )

        pdf_data = create_pdf(
            results,
            settings.get("threshold", threshold),
            settings.get("smooth", smooth),
            settings.get("baseline", baseline),
            settings.get("min_distance", min_distance),
            settings.get("match_tolerance", match_tolerance),
            st.session_state.get("splice_filename", "Uploaded CSV")
        )
        st.download_button(
            "Download research report (PDF)",
            pdf_data,
            file_name="SPLICE_LENS_Research_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# ---------- About ----------
elif page == "About":
    section_header("ABOUT THE PLATFORM", "Built for exploratory splicing research",
                   "SPLICE_LENS is a research prototype for signal-level exploration.")
    st.markdown("""
    <div class="panel">
      <div class="panel-title">What SPLICE_LENS currently does</div>
      <div class="panel-copy">
        Imports CSV signal data, groups measurements by an optional condition column,
        applies optional baseline correction and Savitzky-Golay smoothing, detects
        candidate peaks, visualizes processed profiles, and exports summary reports.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Scientific scope")
    st.info("Peak detection identifies signal features only. It does not establish splice isoform identity, differential splicing significance, pathogenicity, or clinical meaning. Those conclusions require suitable biological annotations, validated methods, and experimental or reference evidence.")
    st.markdown("### Required CSV columns")
    st.code("position, signal\n0, 12.4\n1, 13.1", language="csv")
    st.caption("Optional grouping columns: condition, group, sample_type, genotype.")

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#7893AA;font-size:.78rem">'
    'SPLICE_LENS • RNA SPLICING ANALYTICS • RESEARCH PROTOTYPE'
    '</div>',
    unsafe_allow_html=True
)
