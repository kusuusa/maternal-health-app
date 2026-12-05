import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------
st.set_page_config(page_title="MamaRisk | Maternal Health Risk", page_icon="🩺", layout="wide")

MODEL_FILE = "maternal_health_model (2).pkl"
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
CLASSES = ["Low risk", "Mid risk", "High risk"]
COLOURS = {"Low risk": "#2e9e5b", "Mid risk": "#e0a100", "High risk": "#d64545"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero {padding: 1.4rem 1.6rem; border-radius: 14px;
           background: linear-gradient(135deg, #7b2ff7 0%, #c2185b 100%); color: white;}
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    .result {padding: 1.2rem 1.4rem; border-radius: 12px; color: white; margin-bottom: .8rem;}
    .result h2 {margin: 0; color: white;}
    .result p {margin: .2rem 0 0 0; font-size: 1.05rem;}
    .flag {padding: .5rem .8rem; border-radius: 8px; margin: .25rem 0;
           background: rgba(214,69,69,.12); border-left: 4px solid #d64545;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


model = load_model()


def clinical_flags(age, sbp, dbp, bs, temp, hr):
    """Readings outside common antenatal reference ranges (for context only)."""
    flags = []
    if sbp >= 140 or dbp >= 90:
        flags.append(f"Raised blood pressure ({sbp}/{dbp} mmHg)")
    if bs >= 7.8:
        flags.append(f"High blood sugar ({bs:.1f} mmol/L)")
    if temp >= 100.4:
        flags.append(f"Fever ({temp:.1f} °F)")
    if hr > 100:
        flags.append(f"Fast heart rate ({hr} bpm)")
    if age < 18 or age >= 35:
        flags.append(f"Age outside 18–34 ({age} years)")
    return flags


# ---------------------------------------------------------------
# Sidebar: model card
# ---------------------------------------------------------------
with st.sidebar:
    st.header("Model card")
    st.write("**Model:** pruned decision tree (ccp_alpha = 0.02, 5 leaves)")
    st.write("**Data:** UCI Maternal Health Risk, 451 unique patients")
    st.write("**Primary metric:** recall on the high-risk class")
    c1, c2 = st.columns(2)
    c1.metric("CV high-risk recall", "0.798")
    c2.metric("Test high-risk recall", "0.783")
    c1.metric("Test accuracy", "0.714")
    c2.metric("Test macro-F1", "0.636")
    st.divider()
    threshold = st.slider(
        "Referral threshold: P(high risk) ≥",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Lowering this catches more high-risk women but sends more patients for review.",
    )
    st.divider()
    st.caption(
        "Decision support only. A clinician makes the final decision. "
        "In testing, high-risk mothers under 25 were missed more often (recall 0.57 vs 0.87), "
        "so do not use this tool to rule out risk for younger patients."
    )

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🩺 MamaRisk: Maternal Health Risk Predictor</h1>
      <p>Flags pregnant women at high risk from six routine antenatal vital signs,
      so scarce specialist care reaches them first.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

tab_single, tab_batch, tab_about = st.tabs(["👩 Single patient", "📋 Batch screening (CSV)", "ℹ️ About"])

# ---------------------------------------------------------------
# Tab 1: single patient
# ---------------------------------------------------------------
with tab_single:
    left, right = st.columns([1, 1.1], gap="large")

    with left:
        st.subheader("Patient vital signs")
        with st.form("patient_form"):
            a, b = st.columns(2)
            age = a.number_input("Age (years)", 10, 70, 25)
            hr = b.number_input("Heart rate (bpm)", 40, 120, 76)
            sbp = a.number_input("Systolic BP (mmHg)", 70, 180, 120)
            dbp = b.number_input("Diastolic BP (mmHg)", 40, 120, 80)
            bs = a.number_input("Blood sugar (mmol/L)", 6.0, 20.0, 7.0, step=0.1)
            temp = b.number_input("Body temperature (°F)", 96.0, 104.0, 98.0, step=0.1)
            submitted = st.form_submit_button("Assess risk", type="primary", width="stretch")

    with right:
        st.subheader("Assessment")
        if not submitted:
            st.info("Enter the patient's readings and click **Assess risk**.")
        else:
            patient = pd.DataFrame([[age, sbp, dbp, bs, temp, hr]], columns=FEATURES)
            proba = model.predict_proba(patient)[0]
            pred = int(proba.argmax())
            if proba[2] >= threshold:
                pred = 2
            label = CLASSES[pred]

            st.markdown(
                f"""
                <div class="result" style="background:{COLOURS[label]};">
                  <h2>{label}</h2>
                  <p>Model probability for this class: <b>{proba[pred]:.0%}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            for name, p in zip(CLASSES, proba):
                st.write(f"{name}: **{p:.1%}**")
                st.progress(float(p))

            if pred == 2:
                st.error("Refer this patient for specialist review.")
            elif pred == 1:
                st.warning("Monitor closely and recheck readings at the next visit.")
            else:
                st.success("Continue routine antenatal care.")

            flags = clinical_flags(age, sbp, dbp, bs, temp, hr)
            st.markdown("**Readings worth noting**")
            if flags:
                for f in flags:
                    st.markdown(f'<div class="flag">{f}</div>', unsafe_allow_html=True)
            else:
                st.caption("No readings outside common reference ranges.")

            if age < 25 and pred != 2:
                st.caption(
                    "⚠️ Patient is under 25. The model misses more high-risk cases in this group, "
                    "so use clinical judgement before ruling out risk."
                )

# ---------------------------------------------------------------
# Tab 2: batch screening
# ---------------------------------------------------------------
with tab_batch:
    st.subheader("Screen many patients at once")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{f}`" for f in FEATURES))
    template = pd.DataFrame([[25, 120, 80, 7.0, 98.0, 76], [35, 140, 90, 13.0, 98.0, 70]], columns=FEATURES)
    st.download_button("Download a template CSV", template.to_csv(index=False), "patients_template.csv", "text/csv")

    upload = st.file_uploader("Upload patients CSV", type="csv")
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
            out["Predicted"] = [CLASSES[i] for i in preds]
            out["P(high risk)"] = probs[:, 2].round(3)
            out = out.sort_values("P(high risk)", ascending=False)

            k1, k2, k3 = st.columns(3)
            k1.metric("Patients screened", len(out))
            k2.metric("Flagged high risk", int((out["Predicted"] == "High risk").sum()))
            k3.metric("Mid risk", int((out["Predicted"] == "Mid risk").sum()))

            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("Download results", out.to_csv(index=False), "risk_results.csv", "text/csv")

# ---------------------------------------------------------------
# Tab 3: about
# ---------------------------------------------------------------
with tab_about:
    st.subheader("How the model was built")
    st.markdown(
        """
- **Data:** UCI Maternal Health Risk dataset. 562 duplicate rows and one impossible heart-rate
  record were removed, leaving 451 patients (233 low, 106 mid, 112 high risk).
- **Split:** stratified 80/20 train/test; all tuning used stratified 5-fold cross-validation.
- **Models compared:** pruned decision tree, linear SVM, RBF SVM. The tree had the best
  high-risk recall and was selected.
- **What drives a prediction:** the tree's splits rely mainly on blood sugar and systolic
  blood pressure.
        """
    )
    results = pd.DataFrame(
        {
            "Model": ["Decision tree (pruned)", "Linear SVM", "RBF SVM"],
            "CV high-risk recall": [0.798, 0.607, 0.730],
            "Test high-risk recall": [0.783, 0.478, 0.739],
            "Test macro-F1": [0.636, 0.514, 0.578],
        }
    )
    st.dataframe(results, width="stretch", hide_index=True)
    st.subheader("Limitations")
    st.markdown(
        """
- Small dataset (451 patients), so results are uncertain.
- Mid risk is hard to separate from low risk for every model.
- The data's origin is not documented well enough to assume it matches Ghanaian clinics;
  local validation is needed before real use.
        """
    )
