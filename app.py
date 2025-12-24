import streamlit as st
import requests
import joblib

st.set_page_config(page_title="Credit Risk Scoring", layout="centered")
st.title("🏦 Credit Risk Scoring System")

st.write("Enter applicant details to assess default risk.")

# Load feature names from model bundle
bundle = joblib.load("model/credit_model.pkl")
FEATURES = bundle["features"]

inputs = []

st.subheader("Applicant Features")
for feature in FEATURES:
    value = st.number_input(
        label=feature,
        value=0.0
    )
    inputs.append(value)

if st.button("Assess Credit Risk"):
    payload = {"features": inputs}

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload,
            timeout=5
        )
        result = response.json()

        st.subheader("Result")
        st.metric(
            label="Probability of Default",
            value=f"{result['default_probability']:.2f}"
        )

        risk = result["risk_category"]
        if risk == "Low Risk":
            st.success("🟢 Low Risk Applicant")
        elif risk == "Medium Risk":
            st.warning("🟡 Medium Risk Applicant")
        else:
            st.error("🔴 High Risk Applicant")

    except Exception as e:
        st.error(f"API connection error: {e}")
