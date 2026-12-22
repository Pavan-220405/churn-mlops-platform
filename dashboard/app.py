"""Interactive customer churn dashboard backed by FastAPI."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Churn Insights", page_icon="📊", layout="wide")
st.markdown("""
<style>
.stApp { background: #f3f6fa; color: #18283b; }
.block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }
.hero { background: linear-gradient(115deg,#122943 0%,#164b59 65%,#087f80 100%);
  color: white; border-radius: 20px; padding: 30px 34px; margin-bottom: 24px;
  position: relative; overflow: hidden; box-shadow: 0 8px 24px #18354b18; }
.hero:after { content: ""; position: absolute; right: -35px; top: -105px;
  width: 250px; height: 250px; border: 32px solid #ffffff12; border-radius: 50%;
  box-shadow: 0 0 0 30px #ffffff0b, 0 0 0 60px #ffffff08; pointer-events: none; }
.eyebrow { font-size: 11px; font-weight: 700; letter-spacing: 2px; color: #9ce9df; }
.hero h1 { color: white; font-size: clamp(28px,4vw,44px); line-height: 1.12;
  margin: 9px 0 7px; font-weight: 750; }
.hero p { color: #d4e9ed; margin: 0; font-size: 16px; }
.result { border: 1px solid #dce5ed; border-left: 5px solid var(--accent);
  border-radius: 16px; background: white; padding: 22px 26px; margin: 0 0 20px;
  box-shadow: 0 3px 12px #18354b0a; }
.result .label { font-size: 12px; letter-spacing: 1.3px; font-weight: 700; color: #52677b; }
.result .score { font-size: 42px; font-weight: 750; color: #18283b; line-height: 1.3; }
.pill { display: inline-block; border-radius: 20px; padding: 5px 12px; font-weight: 650;
  font-size: 13px; color: var(--accent); background: var(--tint); }
.track { height: 12px; border-radius: 12px; background: #e8eef4; position: relative; margin: 14px 0 8px; }
.fill { height: 100%; border-radius: 12px; background: var(--accent); }
.marker { position: absolute; top: -4px; height: 20px; width: 2px; background: #18283b; }
.note { font-size: 13px; color: #52677b; }
div[data-testid="stForm"] { border: 1px solid #dce5ed; border-radius: 16px;
  background: white; padding: 22px 26px; box-shadow: 0 3px 12px #18354b0a; }
div[data-testid="stTabs"] [role="tab"] { font-weight: 650; padding: 10px 16px; }
div[data-testid="stFormSubmitButton"] button { background: #087f80; color: white;
  border: 0; border-radius: 9px; font-weight: 650; min-height: 44px; width: 100%; }
div[data-testid="stFormSubmitButton"] button:hover { background: #096668; color: white; }
</style>
<div class="hero">
  <div class="eyebrow">CUSTOMER INTELLIGENCE</div>
  <h1>Churn Insights</h1>
  <p>Estimate customer departure risk with the registered XGBoost model.</p>
</div>
""", unsafe_allow_html=True)

if "prediction" in st.session_state:
    result = st.session_state.prediction
    probability = float(result["churn_probability"])
    threshold = float(result["threshold"])
    churn = bool(result["churn_prediction"])
    accent, tint = ("#b45309", "#fff2dc") if churn else ("#087f80", "#e1f5f0")
    label = "Predicted churn" if churn else "Predicted retention"
    st.markdown(f"""
    <div class="result" style="--accent:{accent};--tint:{tint}">
      <div class="label">LATEST PREDICTION</div>
      <div class="score">{probability:.1%}</div>
      <span class="pill">{label}</span>
      <div class="track"><div class="fill" style="width:{probability*100:.2f}%"></div>
        <div class="marker" style="left:{threshold*100:.2f}%"></div></div>
      <div class="note">Estimated churn probability · Decision threshold {threshold:.1%}</div>
    </div>
    """, unsafe_allow_html=True)

st.subheader("Customer profile")
st.caption("Complete the three sections, then submit the profile for a prediction.")

with st.form("customer"):
    profile, services, billing = st.tabs(["01 · Profile", "02 · Services", "03 · Billing"])
    with profile:
        st.markdown("#### Customer details")
        a, b = st.columns(2)
        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
        with b:
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, value=12, step=1)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with services:
        st.markdown("#### Service subscriptions")
        a, b = st.columns(2)
        with a:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            options = ["No", "Yes", "No internet service"]
            security = st.selectbox("Online security", options)
            backup = st.selectbox("Online backup", options)
            protection = st.selectbox("Device protection", options)
        with b:
            support = st.selectbox("Tech support", options)
            tv = st.selectbox("Streaming TV", options)
            movies = st.selectbox("Streaming movies", options)
    with billing:
        st.markdown("#### Billing details")
        a, b = st.columns(2)
        with a:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)",
                "Credit card (automatic)",
            ])
        with b:
            monthly = st.number_input("Monthly charges", min_value=0.0, value=65.0)
            total = st.number_input("Total charges", min_value=0.0, value=780.0)
            missing_total = st.checkbox("Total charges unavailable")
    submitted = st.form_submit_button("Predict churn")

if submitted:
    payload = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": None if missing_total else total,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        response.raise_for_status()
        st.session_state.prediction = response.json()
        st.rerun()
    except (requests.RequestException, ValueError) as exc:
        st.error(f"Prediction failed. Check the API and input values. {exc}")
