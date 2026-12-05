import joblib
import pandas as pd
import streamlit as st

model = joblib.load("maternal_health_model (2).pkl")

st.title("Maternal Health Risk Predictor")
st.write("Enter the patient's vital signs to predict her risk level.")

age = st.number_input("Age", min_value=10, max_value=70, value=25)
sbp = st.number_input("Systolic BP", min_value=70, max_value=180, value=120)
dbp = st.number_input("Diastolic BP", min_value=40, max_value=120, value=80)
bs = st.number_input("Blood sugar", min_value=6.0, max_value=20.0, value=7.0)
temp = st.number_input("Body temperature", min_value=96.0, max_value=104.0, value=98.0)
hr = st.number_input("Heart rate", min_value=40, max_value=120, value=76)

if st.button("Predict"):
    patient = pd.DataFrame([[age, sbp, dbp, bs, temp, hr]],
        columns=["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"])

    proba = model.predict_proba(patient)[0]
    pred = proba.argmax()
    classes = ["Low risk", "Mid risk", "High risk"]

    st.subheader(f"Predicted: {classes[pred]}")
    st.write(f"Probability: {proba[pred]:.0%}")

    st.bar_chart(pd.DataFrame({"Probability": proba}, index=classes))

    if proba[2] > 0.5:
        st.error("High risk: refer this patient for specialist review.")
