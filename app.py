import datetime as dt

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =================================================================
# Configuration
# =================================================================
st.set_page_config(
    page_title="MamaRisk · Maternal Health Risk",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_FILE = "maternal_health_model (2).pkl"
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
LABELS = {
    "Age": "Age",
    "SystolicBP": "Systolic BP",
    "DiastolicBP": "Diastolic BP",
    "BS": "Blood sugar",
    "BodyTemp": "Body temperature",
    "HeartRate": "Heart rate",
}
UNITS = {"Age": "yrs", "SystolicBP": "mmHg", "DiastolicBP": "mmHg", "BS": "mmol/L", "BodyTemp": "°F", "HeartRate": "bpm"}
CLASSES = ["Low risk", "Mid risk", "High risk"]
COLOURS = {"Low risk": "#22c55e", "Mid risk": "#f59e0b", "High risk": "#ef4444"}
ACCENT = "#a855f7"

# Typical antenatal reference ranges, used only for the vitals panel (not by the model)
RANGES = {
    "Age": (18, 34),
    "SystolicBP": (90, 139),
    "DiastolicBP": (60, 89),
    "BS": (6.0, 7.7),
    "BodyTemp": (97.0, 100.3),
    "HeartRate": (60, 100),
}

# =================================================================
# Styling
# =================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
.stApp, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, rgba(168,85,247,.18), transparent 60%),
                radial-gradient(900px 500px at 110% 10%, rgba(236,72,153,.14), transparent 60%),
                #0b0d17;
}
[data-testid="stSidebar"] {background: #0f1222; border-right: 1px solid rgba(255,255,255,.06);}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
h1, h2, h3, h4 {color: #f8fafc !important; letter-spacing: -.01em;}
.stMarkdown p, .stMarkdown li {color: #cbd5e1;}

.hero {
    position: relative; overflow: hidden;
    padding: 1.8rem 2rem; border-radius: 22px;
    background: linear-gradient(120deg, #6d28d9 0%, #a21caf 55%, #db2777 100%);
    box-shadow: 0 20px 50px -20px rgba(168,85,247,.6);
}
.hero:after {
    content: ""; position: absolute; right: -80px; top: -80px; width: 280px; height: 280px;
    border-radius: 50%; background: rgba(255,255,255,.08);
}
.hero .tag {display:inline-block; font-size:.75rem; font-weight:700; letter-spacing:.08em;
    text-transform:uppercase; color:#fde7ff; background:rgba(255,255,255,.16);
    padding:.25rem .7rem; border-radius:999px;}
.hero h1 {margin:.6rem 0 .3rem 0; font-size:2.3rem; font-weight:800; color:#fff !important;}
.hero p {margin:0; color:#fce7f3; font-size:1.02rem; max-width: 760px;}

.kpi {
    background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08);
    border-radius: 16px; padding: 1rem 1.2rem; height: 100%;
}
.kpi .k {font-size:.78rem; text-transform:uppercase; letter-spacing:.07em; color:#94a3b8;}
.kpi .v {font-size:1.9rem; font-weight:800; color:#f8fafc; line-height:1.2;}
.kpi .s {font-size:.8rem; color:#a78bfa;}

.card {
    background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08);
    border-radius: 18px; padding: 1.2rem 1.3rem; margin-bottom: 1rem;
}
.card h4 {margin: 0 0 .6rem 0; font-size: 1rem; color: #e2e8f0 !important;}

.risk {
    border-radius: 18px; padding: 1.3rem 1.4rem; margin-bottom: 1rem;
    border: 1px solid rgba(255,255,255,.1);
}
.risk .lbl {font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; opacity:.85; color:#fff;}
.risk .big {font-size:2.2rem; font-weight:800; color:#fff; line-height:1.15;}
.risk .sub {color:#fff; opacity:.92; margin-top:.2rem;}

.vital {display:flex; justify-content:space-between; align-items:center;
    padding:.55rem .2rem; border-bottom:1px dashed rgba(255,255,255,.08);}
.vital:last-child {border-bottom:none;}
.vital .n {color:#e2e8f0; font-weight:600;}
.vital .val {color:#f8fafc; font-weight:700;}
.chip {font-size:.72rem; font-weight:700; padding:.18rem .6rem; border-radius:999px; margin-left:.6rem;}
.ok {background:rgba(34,197,94,.15); color:#4ade80;}
.hi {background:rgba(239,68,68,.15); color:#f87171;}
.lo {background:rgba(59,130,246,.15); color:#60a5fa;}

.step {padding:.55rem .8rem; border-left:3px solid #a855f7; margin:.35rem 0;
    background:rgba(168,85,247,.08); border-radius:0 10px 10px 0; color:#e9d5ff;}
.step b {color:#fff;}

.stTabs [data-baseweb="tab-list"] {gap: .4rem;}
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,.04); border-radius: 12px; padding: .5rem 1rem;
    border: 1px solid rgba(255,255,255,.06);
}
.stTabs [aria-selected="true"] {background: rgba(168,85,247,.22) !important; border-color: rgba(168,85,247,.5) !important;}
div[data-testid="stForm"] {background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08); border-radius: 18px;}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 12px; font-weight: 700;
}
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #7c3aed, #db2777) !important; border: none !important; color: #fff !important;
    padding: .7rem 0;
}
.footer {text-align:center; color:#64748b; font-size:.8rem; margin-top:2rem;}
</style>
""",
    unsafe_allow_html=True,
)


# =================================================================
# Model and helpers
# =================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []


def classify(proba, threshold):
    pred = int(np.argmax(proba))
    if proba[2] >= threshold:
        pred = 2
    return pred


def vital_status(feature, value):
    low, high = RANGES[feature]
    if value > high:
        return "Above range", "hi"
    if value < low:
        return "Below range", "lo"
    return "Normal", "ok"


def decision_steps(patient):
    """Plain-English path the tree followed for this patient."""
    tree = model.tree_
    path = model.decision_path(patient).indices
    steps = []
    for node in path:
        f = tree.feature[node]
        if f < 0:
            continue
        name = FEATURES[f]
        thr = tree.threshold[node]
        val = patient.iloc[0][name]
        sign = "≤" if val <= thr else ">"
        steps.append(f"<b>{LABELS[name]}</b> is {val:g} {UNITS[name]} ({sign} {thr:.2f})")
    return steps


def gauge(p_high, threshold):
    colour = COLOURS["High risk"] if p_high >= threshold else (COLOURS["Mid risk"] if p_high >= threshold / 2 else COLOURS["Low risk"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p_high * 100,
            number={"suffix": "%", "font": {"size": 44, "color": "#f8fafc"}},
            title={"text": "Probability of high risk", "font": {"size": 14, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": colour, "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,0.04)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold * 50], "color": "rgba(34,197,94,0.15)"},
                    {"range": [threshold * 50, threshold * 100], "color": "rgba(245,158,11,0.15)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239,68,68,0.15)"},
                ],
                "threshold": {"line": {"color": "#f8fafc", "width": 3}, "thickness": 0.8, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def prob_bars(proba):
    fig = go.Figure(
        go.Bar(
            x=proba * 100,
            y=CLASSES,
            orientation="h",
            marker_color=[COLOURS[c] for c in CLASSES],
            text=[f"{p:.1%}" for p in proba],
            textposition="outside",
            textfont={"color": "#e2e8f0"},
        )
    )
    fig.update_layout(
        height=190,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis=dict(range=[0, 110], showgrid=False, visible=False),
        yaxis=dict(autorange="reversed", tickfont={"color": "#e2e8f0", "size": 13}),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def dark_layout(fig, height=320):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)")
    return fig


# =================================================================
# Sidebar
# =================================================================
with st.sidebar:
    st.markdown("### 🩺 MamaRisk")
    st.caption("Clinical decision support for antenatal screening")
    st.divider()
    st.markdown("**Referral threshold**")
    threshold = st.slider(
        "Flag as high risk when P(high risk) is at least",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="A lower threshold catches more high-risk mothers but sends more patients for review.",
    )
    st.caption(f"Patients with P(high risk) ≥ **{threshold:.0%}** are flagged for referral.")
    st.divider()
    st.markdown("**Model**")
    st.markdown(
        "Pruned decision tree  \n`ccp_alpha = 0.02` · depth 4 · 5 leaves  \n"
        "Trained on 360 patients, tested on 91"
    )
    st.divider()
    st.warning(
        "Decision support only. High-risk mothers **under 25** were missed more often in testing "
        "(recall 0.57 vs 0.87). Do not use this tool to rule out risk for younger patients.",
        icon="⚠️",
    )

# =================================================================
# Header and KPIs
# =================================================================
st.markdown(
    """
<div class="hero">
  <span class="tag">Antenatal risk screening</span>
  <h1>MamaRisk</h1>
  <p>Flags pregnant women at high risk from six routine vital signs, so scarce specialist
  care reaches them first. Built on the UCI Maternal Health Risk dataset.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.write("")

kpis = [
    ("High-risk recall (test)", "0.783", "18 of 23 high-risk caught"),
    ("High-risk recall (CV)", "0.798", "5-fold, training set"),
    ("Test accuracy", "0.714", "91 held-out patients"),
    ("Macro-F1 (test)", "0.636", "balanced across classes"),
]
cols = st.columns(4)
for col, (k, v, s) in zip(cols, kpis):
    col.markdown(f'<div class="kpi"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>', unsafe_allow_html=True)
st.write("")

tab_assess, tab_batch, tab_insights, tab_about = st.tabs(
    ["🩺  Assess a patient", "📋  Batch screening", "📊  Model insights", "ℹ️  About"]
)

# =================================================================
# Tab 1: single patient
# =================================================================
with tab_assess:
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        st.markdown("#### Patient details")
        with st.form("patient_form", border=True):
            patient_id = st.text_input("Patient ID (optional)", placeholder="e.g. ANC-0142")
            a, b = st.columns(2)
            age = a.number_input("Age (years)", 10, 70, 25)
            hr = b.number_input("Heart rate (bpm)", 40, 120, 76)
            sbp = a.number_input("Systolic BP (mmHg)", 70, 180, 120)
            dbp = b.number_input("Diastolic BP (mmHg)", 40, 120, 80)
            bs = a.number_input("Blood sugar (mmol/L)", 6.0, 20.0, 7.0, step=0.1)
            temp = b.number_input("Body temperature (°F)", 96.0, 104.0, 98.0, step=0.1)
            submitted = st.form_submit_button("Assess risk  →", width="stretch")

        values = {"Age": age, "SystolicBP": sbp, "DiastolicBP": dbp, "BS": bs, "BodyTemp": temp, "HeartRate": hr}
        rows = ""
        for f in FEATURES:
            text, cls = vital_status(f, values[f])
            rows += (
                f'<div class="vital"><span class="n">{LABELS[f]}</span>'
                f'<span><span class="val">{values[f]:g} {UNITS[f]}</span>'
                f'<span class="chip {cls}">{text}</span></span></div>'
            )
        st.markdown(f'<div class="card"><h4>Vitals check</h4>{rows}</div>', unsafe_allow_html=True)
        st.caption("Reference ranges are a general guide and are not used by the model.")

    with right:
        if not submitted:
            st.markdown(
                """
<div class="card" style="text-align:center; padding:3rem 1.5rem;">
  <div style="font-size:3rem;">🤰</div>
  <h4 style="margin-top:.6rem;">Ready to assess</h4>
  <p>Enter the patient's readings and click <b>Assess risk</b>. You'll see her risk level,
  the model's confidence, and the exact rules that led to the result.</p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            patient = pd.DataFrame([[age, sbp, dbp, bs, temp, hr]], columns=FEATURES)
            proba = model.predict_proba(patient)[0]
            pred = classify(proba, threshold)
            label = CLASSES[pred]
            colour = COLOURS[label]

            action = {
                "High risk": "Refer for specialist review at this visit.",
                "Mid risk": "Monitor closely and recheck readings at the next visit.",
                "Low risk": "Continue routine antenatal care.",
            }[label]

            st.markdown(
                f"""
<div class="risk" style="background: linear-gradient(120deg, {colour}cc, {colour}66);">
  <div class="lbl">Predicted risk level</div>
  <div class="big">{label}</div>
  <div class="sub">Model confidence <b>{proba[int(np.argmax(proba))]:.0%}</b> · {action}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            g1, g2 = st.columns([1.1, 1])
            with g1:
                st.plotly_chart(gauge(proba[2], threshold), width="stretch", config={"displayModeBar": False})
            with g2:
                st.markdown("<h4 style='margin:.6rem 0 0 0;font-size:1rem;'>Class probabilities</h4>", unsafe_allow_html=True)
                st.plotly_chart(prob_bars(proba), width="stretch", config={"displayModeBar": False})

            steps = decision_steps(patient)
            steps_html = "".join(f'<div class="step">{i + 1}. {s}</div>' for i, s in enumerate(steps))
            st.markdown(
                f'<div class="card"><h4>Why this result? The decision path</h4>{steps_html}'
                f'<p style="margin-top:.6rem;">→ Patients in this group were <b>{proba[0]:.0%}</b> low, '
                f'<b>{proba[1]:.0%}</b> mid and <b>{proba[2]:.0%}</b> high risk in the training data.</p></div>',
                unsafe_allow_html=True,
            )

            if age < 25 and pred != 2:
                st.warning(
                    "Patient is under 25. The model misses more high-risk cases in this age group, "
                    "so use clinical judgement before ruling out risk.",
                    icon="⚠️",
                )

            record = {
                "Time": dt.datetime.now().strftime("%H:%M:%S"),
                "Patient ID": patient_id or "—",
                **values,
                "Prediction": label,
                "P(high risk)": round(float(proba[2]), 3),
            }
            st.session_state.history.insert(0, record)

            summary = "\n".join(
                [
                    "MamaRisk assessment",
                    f"Date: {dt.date.today():%d %b %Y}",
                    f"Patient ID: {patient_id or '—'}",
                    "",
                    *[f"{LABELS[f]}: {values[f]:g} {UNITS[f]}" for f in FEATURES],
                    "",
                    f"Predicted: {label}",
                    f"P(low/mid/high): {proba[0]:.1%} / {proba[1]:.1%} / {proba[2]:.1%}",
                    f"Referral threshold: {threshold:.0%}",
                    f"Recommended action: {action}",
                    "",
                    "Decision support only. A clinician makes the final decision.",
                ]
            )
            st.download_button("⬇  Download assessment summary", summary, file_name="mamarisk_assessment.txt", width="stretch")

    if st.session_state.history:
        st.markdown("#### Assessments this session")
        st.dataframe(pd.DataFrame(st.session_state.history), width="stretch", hide_index=True)
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()

# =================================================================
# Tab 2: batch screening
# =================================================================
with tab_batch:
    st.markdown("#### Screen a whole clinic list")
    st.write("Upload a CSV with the columns " + ", ".join(f"`{f}`" for f in FEATURES) + ". Patients are ranked by P(high risk).")
    template = pd.DataFrame(
        [[25, 120, 80, 7.0, 98.0, 76], [35, 140, 90, 13.0, 98.0, 70], [19, 130, 85, 7.5, 100.0, 82]],
        columns=FEATURES,
    )
    c1, c2 = st.columns([1, 3])
    c1.download_button("⬇  Template CSV", template.to_csv(index=False), "patients_template.csv", "text/csv", width="stretch")
    upload = st.file_uploader("Upload patients CSV", type="csv", label_visibility="collapsed")

    if upload is not None:
        data = pd.read_csv(upload)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            probs = model.predict_proba(data[FEATURES])
            preds = probs.argmax(axis=1)
            preds[probs[:, 2] >= threshold] = 2
            out = data.copy()
            out["Prediction"] = [CLASSES[i] for i in preds]
            out["P(high risk)"] = probs[:, 2]
            out = out.sort_values("P(high risk)", ascending=False).reset_index(drop=True)

            n_high = int((out["Prediction"] == "High risk").sum())
            n_mid = int((out["Prediction"] == "Mid risk").sum())
            k = st.columns(4)
            for col, (lab, val) in zip(
                k,
                [("Patients screened", len(out)), ("High risk", n_high), ("Mid risk", n_mid), ("Low risk", len(out) - n_high - n_mid)],
            ):
                col.markdown(f'<div class="kpi"><div class="k">{lab}</div><div class="v">{val}</div></div>', unsafe_allow_html=True)
            st.write("")

            p1, p2 = st.columns(2)
            counts = out["Prediction"].value_counts().reindex(CLASSES, fill_value=0)
            pie = go.Figure(
                go.Pie(labels=CLASSES, values=counts.values, hole=0.6, marker_colors=[COLOURS[c] for c in CLASSES])
            )
            pie.update_layout(title="Risk mix")
            p1.plotly_chart(dark_layout(pie), width="stretch", config={"displayModeBar": False})
            hist = go.Figure(go.Histogram(x=out["P(high risk)"], nbinsx=10, marker_color=ACCENT))
            hist.add_vline(x=threshold, line_dash="dash", line_color="#f8fafc", annotation_text="threshold")
            hist.update_layout(title="Distribution of P(high risk)", xaxis_title="P(high risk)", yaxis_title="Patients")
            p2.plotly_chart(dark_layout(hist), width="stretch", config={"displayModeBar": False})

            st.dataframe(
                out,
                width="stretch",
                hide_index=True,
                column_config={
                    "P(high risk)": st.column_config.ProgressColumn("P(high risk)", min_value=0.0, max_value=1.0, format="%.2f")
                },
            )
            st.download_button("⬇  Download ranked results", out.to_csv(index=False), "mamarisk_results.csv", "text/csv")

# =================================================================
# Tab 3: model insights
# =================================================================
with tab_insights:
    i1, i2 = st.columns(2)
    with i1:
        comp = pd.DataFrame(
            {
                "Model": ["Pruned tree", "Linear SVM", "RBF SVM"],
                "CV high-risk recall": [0.798, 0.607, 0.730],
                "Test high-risk recall": [0.783, 0.478, 0.739],
                "Test macro-F1": [0.636, 0.514, 0.578],
            }
        )
        fig = go.Figure()
        palette = ["#a855f7", "#ec4899", "#38bdf8"]
        for metric, colr in zip(comp.columns[1:], palette):
            fig.add_bar(name=metric, x=comp["Model"], y=comp[metric], marker_color=colr, text=comp[metric], textposition="outside")
        fig.update_layout(title="Model comparison", barmode="group", yaxis=dict(range=[0, 1]))
        st.plotly_chart(dark_layout(fig, 360), width="stretch", config={"displayModeBar": False})
    with i2:
        fair = go.Figure(
            go.Bar(
                x=["Under 25", "25 and above"],
                y=[0.571, 0.868],
                marker_color=["#f59e0b", "#a855f7"],
                text=["0.571", "0.868"],
                textposition="outside",
            )
        )
        fair.update_layout(title="Fairness check: high-risk recall by age group", yaxis=dict(range=[0, 1]))
        st.plotly_chart(dark_layout(fair, 360), width="stretch", config={"displayModeBar": False})

    st.markdown("#### How the tree decides")
    st.markdown(
        """
<div class="card">
<div class="step">1. <b>Blood sugar &gt; 7.95 mmol/L</b> → high risk</div>
<div class="step">2. Otherwise, <b>systolic BP &gt; 132.5 mmHg</b> → high risk</div>
<div class="step">3. Otherwise, <b>body temperature &gt; 99.5 °F</b> → mid risk</div>
<div class="step">4. Otherwise, <b>systolic BP &gt; 129.5 mmHg</b> → mid risk, else low risk</div>
<p style="margin-top:.6rem;">Blood sugar and systolic blood pressure drive almost every high-risk prediction.</p>
</div>
""",
        unsafe_allow_html=True,
    )

# =================================================================
# Tab 4: about
# =================================================================
with tab_about:
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
<div class="card"><h4>Data & method</h4>
<ul>
<li>UCI Maternal Health Risk dataset: 1,014 rows; 562 duplicates and one impossible
heart-rate record removed, leaving <b>451 patients</b> (233 low, 106 mid, 112 high).</li>
<li>Stratified 80/20 train/test split; tuning with stratified 5-fold cross-validation.</li>
<li>Primary metric: <b>recall on the high-risk class</b>, because missing a high-risk mother
costs far more than an extra check-up.</li>
<li>Compared a pruned decision tree, a linear SVM and an RBF SVM; the tree was selected.</li>
</ul></div>
""",
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
<div class="card"><h4>Limitations & responsible use</h4>
<ul>
<li>Small dataset, so results carry real uncertainty.</li>
<li>Mid risk overlaps heavily with low risk and is hard for every model.</li>
<li>Lower recall for mothers under 25; use clinical judgement for this group.</li>
<li>The data's origin is not well documented. Validate on local Ghanaian clinic data before
real use.</li>
<li>The tool supports, and never replaces, a clinician's decision.</li>
</ul></div>
""",
            unsafe_allow_html=True,
        )

st.markdown('<div class="footer">MamaRisk · CS4232 Machine Learning project · For educational use</div>', unsafe_allow_html=True)
