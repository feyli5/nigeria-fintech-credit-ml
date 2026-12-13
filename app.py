
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Nigerian FinTech Loan Predictor", page_icon="💳")

st.title("💳 Nigerian FinTech Loan Approval Predictor")
st.write("Test instant working-capital loan eligibility across **OPay**, **PalmPay Flexi Cash**, **OKash**, and **FairMoney**.")

# 1. Train the Random Forest model cleanly in the background
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 2500
    lending_app = np.random.choice(("OPay_EaseMoni", "PalmPay_FlexiCash", "OKash", "FairMoney"), size=n, p=(0.35, 0.30, 0.20, 0.15))
    hub_location = np.random.choice(("Ado", "Maraba", "Ikeja"), size=n, p=(0.35, 0.40, 0.25))
    monthly_vol = np.round(np.random.lognormal(mean=13.8, sigma=0.8, size=n), -3)
    months_active = np.random.randint(1, 48, size=n)
    defaults = np.random.choice((0, 1, 2), size=n, p=(0.76, 0.19, 0.05))
    bvn_verified = np.random.choice((0, 1), size=n, p=(0.10, 0.90))

    app_bonus = np.select(
        (
            (lending_app == "OPay_EaseMoni") & (monthly_vol > 1000000),
            (lending_app == "PalmPay_FlexiCash") & (monthly_vol > 800000),
            (lending_app == "OKash") & (defaults == 0)
        ),
        (1.8, 1.5, 1.2), default=0.0
    )

    score = (
        (monthly_vol > 900000).astype(int) * 2.0
        + (months_active >= 6).astype(int) * 1.5
        + (bvn_verified == 1).astype(int) * 2.5
        - (defaults * 3.2) + app_bonus + np.random.normal(0, 0.7, size=n)
    )
    df = pd.DataFrame({
        "Lending_App": lending_app, "Hub_Location": hub_location,
        "Monthly_Wallet_Volume_NGN": monthly_vol, "Months_Active_On_App": months_active,
        "Previous_Defaults": defaults, "BVN_NIN_Verified": bvn_verified
    })
    X = pd.get_dummies(df, drop_first=True)
    y = (score >= 4.2).astype(int)
    clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    return clf, X.columns

model, feature_cols = train_model()

# 2. Interactive User Inputs on the Web Page
st.subheader("Enter Applicant / POS Merchant Details")
col1, col2 = st.columns(2)

with col1:
    app_choice = st.selectbox("FinTech Platform", ("OPay_EaseMoni", "PalmPay_FlexiCash", "OKash", "FairMoney"))
    hub_choice = st.selectbox("Business Hub", ("Ado", "Maraba", "Ikeja"))
    bvn_choice = st.radio("BVN & NIN Verified?", ("Yes", "No"))

with col2:
    vol_input = st.slider("Monthly Wallet / POS Turnover (₦)", 100000, 5000000, 1500000, step=100000)
    months_input = st.slider("Months Active on App", 1, 48, 12)
    defaults_input = st.selectbox("Previous Loan Defaults", (0, 1, 2))

# 3. Live Prediction Button
if st.button("Check Loan Eligibility 🚀"):
    user_df = pd.DataFrame({
        "Lending_App": (app_choice,), "Hub_Location": (hub_choice,),
        "Monthly_Wallet_Volume_NGN": (vol_input,), "Months_Active_On_App": (months_input,),
        "Previous_Defaults": (defaults_input,), "BVN_NIN_Verified": (1 if bvn_choice == "Yes" else 0,)
    })
    user_encoded = pd.get_dummies(user_df).reindex(columns=feature_cols, fill_value=0)
    pred = model.predict(user_encoded)[0]
    prob = model.predict_proba(user_encoded)[0][pred] * 100

    if pred == 1:
        st.success(f"### APPROVED ✅ ({prob:.1f}% AI Confidence)")
        st.balloons()
    else:
        st.error(f"### REJECTED ❌ ({prob:.1f}% AI Confidence)")
